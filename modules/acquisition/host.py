"""The acquisition process: a command loop around one :class:`AcquisitionEngine` (Phase 2B.1, child side).

``run_host`` is the ``spawn`` target. It owns the camera and the engine; the GUI process talks to it only through
the control messages of :mod:`modules.acquisition.ipc` (the supervising side is
:class:`modules.acquisition.host_process.AcquisitionProcess`).

Life of the process::

    spawn -> import -> send ``ready`` -> loop { heartbeat every interval; apply one command } -> ``bye`` -> exit

The loop **never blocks** on the engine: ``start`` creates the camera and the engine and runs them on a worker
thread, ``stop`` / ``shutdown`` only *ask* the worker to end and the answer is sent when it has (so the heartbeat
keeps running while a camera takes its time to close, and a heartbeat that stops really means a hung process).
A command pipe that reaches its end (the GUI died or closed it) is treated as ``shutdown``: the engine is stopped,
the camera closed and the process exits - an acquisition process never outlives its GUI holding the camera.

Heartbeat ``data``: ``seq``, ``t_ns`` (``perf_counter_ns``), ``state`` (``idle`` / ``running`` / ``stopping`` /
``failed``), ``frames`` (display frames the engine delivered, <= 30/s), ``uptime_s``.

Data conventions:
    The camera is built from ``HostSpec.backend``: ``{"kind": "synthetic", "args": {...}}`` (no hardware),
    ``{"kind": "config"}`` (``create_backend(spec.config)``) or ``{"kind": "factory", "target": "pkg.mod:callable",
    "args": {...}}`` (the callable returns a backend; used by tests and tools).

Threading:
    The loop thread owns the pipes' receive side; the engine worker thread only reads/writes counters and sends
    ``error`` events (``Channel.send`` is serialised).
"""
from __future__ import annotations

import importlib
import logging
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, field

from . import ipc
from .engine import AcquisitionEngine, AcquisitionSink
from .ipc import Channel, ChannelClosed, Message, ProtocolError

logger = logging.getLogger(__name__)

STOP_TIMEOUT_S = 8.0           # a worker that has not ended this long after "stop" is reported as stuck (< the GUI's shutdown wait)


@dataclass(frozen=True)
class HostSpec:
    """What the acquisition process is started with (pickled into the child by ``spawn``)."""

    backend: dict = field(default_factory=lambda: {"kind": "synthetic"})
    config: object = None                       # AppConfig (picklable), handed to the backend factory and the engine
    heartbeat_interval_s: float = 0.5
    allow_debug: bool = False                   # accept the test-only commands of ipc (debug_hang, debug_exit)
    name: str = "acquisition"


def build_backend(backend: dict, config=None):
    """The camera backend described by ``backend`` (see the module docstring)."""
    kind = str(backend.get("kind", "synthetic"))
    args = dict(backend.get("args", {}))
    if kind == "synthetic":
        from .synthetic_camera import SyntheticCamera
        return SyntheticCamera(**args)
    if kind == "config":
        from modules.camera import create_backend
        return create_backend(config)
    if kind == "factory":
        module_name, _, attribute = str(backend["target"]).partition(":")
        return getattr(importlib.import_module(module_name), attribute)(**args)
    raise ValueError(f"unknown backend kind {kind!r}")


class _HostSink(AcquisitionSink):
    """The engine's sink inside the process: counters, plus failures forwarded to the GUI as ``error`` events.

    Every other callback stays the base class's no-op until the display ring and the events of 2B.2 / 2B.3.
    """

    def __init__(self, host: "AcquisitionHost"):
        self._host = host
        self.frames = 0
        self.fps = 0.0

    def frame(self, frame, fps, timestamp):
        """Count the display frame (the frame itself stays in this process)."""
        self.frames += 1
        self.fps = float(fps)

    def error(self, message):
        """Forward an engine failure to the GUI as a fatal ``error`` event."""
        self._host.emit_error("camera", str(message), fatal=True)


class AcquisitionHost:
    """The command loop. ``serve()`` returns the process exit code."""

    def __init__(self, spec: HostSpec, commands: Channel, events: Channel):
        self.spec = spec
        self.commands = commands
        self.events = events
        self._t0 = time.perf_counter()
        self._seq = 0
        self._engine = None
        self._worker = None
        self._sink = None
        self._state = "idle"
        self._stop_waiters: list = []             # (message, deadline) awaiting the worker's end
        self._shutdown: Message | None = None
        self._done = False
        self._peer_gone = False
        self._stop_asked = 0.0

    # ── events ───────────────────────────────────────────────

    def emit(self, event: Message) -> bool:
        """Send an event; ``False`` when the GUI side is gone (then the engine is stopped and the process ends)."""
        if self._peer_gone:
            return False
        try:
            self.events.send(event)
            return True
        except ChannelClosed:
            self._peer_gone = True                # nobody to talk to: close the camera, then leave
            self._begin_shutdown()
            return False

    def _begin_shutdown(self, message: Message | None = None) -> None:
        """Start the end: ask the engine to stop; the loop leaves once its worker has ended."""
        if self._shutdown is None:
            self._shutdown = message if message is not None else Message(ipc.SHUTDOWN)
            self._ask_stop()

    def emit_error(self, kind: str, message: str, fatal: bool = False) -> None:
        """Send an ``error`` event (message cut to 1500 characters)."""
        self.emit(Message(ipc.ERROR, {"kind": kind, "message": message[:1500], "fatal": bool(fatal)}))

    def _heartbeat(self) -> None:
        self._seq += 1
        self.emit(Message(ipc.HEARTBEAT, {
            "seq": self._seq, "t_ns": time.perf_counter_ns(), "state": self._state,
            "frames": self._sink.frames if self._sink is not None else 0,
            "uptime_s": round(time.perf_counter() - self._t0, 3)}))

    # ── engine ───────────────────────────────────────────────

    def _start_engine(self) -> None:
        backend = build_backend(self.spec.backend, self.spec.config)
        self._sink = _HostSink(self)
        self._engine = AcquisitionEngine(backend, self.spec.config, sink=self._sink, profile=False)
        self._engine._prepare_start()             # here, not on the worker: a stop that arrives first must not be wiped
        self._worker = threading.Thread(target=self._engine.run, name="acquisition-engine", daemon=True)
        self._state = "running"
        self._worker.start()

    def _worker_alive(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _ask_stop(self) -> None:
        if self._worker_alive() and self._state != "stopping":
            self._state = "stopping"
            self._stop_asked = time.perf_counter()
            self._engine.request_stop()

    def _check_worker(self) -> None:
        """Answer what waits for the worker's end; notice a worker that ended by itself (a failed camera)."""
        if self._worker is not None and not self._worker.is_alive():
            ended_by_itself = self._state == "running"
            self._worker = None
            self._state = "failed" if ended_by_itself else "idle"
        stuck = self._state == "stopping" and time.perf_counter() - self._stop_asked > STOP_TIMEOUT_S
        if self._worker is None or stuck:
            waiters, self._stop_waiters = self._stop_waiters, []
            for message in waiters:
                self.emit(ipc.reply(message, ok=not stuck, state=self._state, frames=self._frames(),
                                    **({"error": "the engine did not stop"} if stuck else {})))
        if self._shutdown is not None and (self._worker is None or stuck):
            if self._shutdown.id is not None:
                self.emit(ipc.reply(self._shutdown, ok=True, state=self._state))
            self.emit(Message(ipc.BYE, {"reason": "peer gone" if self._peer_gone else "shutdown", "stuck": bool(stuck)}))
            self._done = True

    def _frames(self) -> int:
        return self._sink.frames if self._sink is not None else 0

    # ── commands ─────────────────────────────────────────────

    def _handle(self, message: Message) -> None:
        kind = message.type
        if kind == ipc.PING:
            self.emit(ipc.reply(message, t_ns=time.perf_counter_ns(), state=self._state))
        elif kind == ipc.START:
            if self._worker_alive() or self._shutdown is not None:
                self.emit(ipc.reply(message, ok=False, error="already running or shutting down", state=self._state))
                return
            try:
                self._start_engine()
            except Exception as exc:                                  # a backend that cannot even be built
                self._state = "failed"
                logger.exception("start failed")
                self.emit(ipc.reply(message, ok=False, error=f"{type(exc).__name__}: {exc}"[:500], state=self._state))
                return
            self.emit(ipc.reply(message, state=self._state))
        elif kind == ipc.STOP:
            if not self._worker_alive():
                self.emit(ipc.reply(message, state=self._state, frames=self._frames()))
                return
            self._stop_waiters.append(message)
            self._ask_stop()
        elif kind == ipc.SHUTDOWN:
            if self._shutdown is None:
                self._begin_shutdown(message)
            else:
                self.emit(ipc.reply(message, ok=False, error="already shutting down"))
        elif kind == ipc.DEBUG_HANG and self.spec.allow_debug:
            time.sleep(float(message.data.get("seconds", 5.0)))      # blocks the loop: no heartbeat meanwhile
            self.emit(ipc.reply(message))
        elif kind == ipc.DEBUG_EXIT and self.spec.allow_debug:
            os._exit(int(message.data.get("code", 7)))
        else:
            self.emit(ipc.reply(message, ok=False, error=f"unknown command {kind!r}"))

    # ── loop ─────────────────────────────────────────────────

    def serve(self) -> int:
        """Say ``ready``, then heartbeat and apply commands until shutdown. Returns the exit code."""
        self.emit(Message(ipc.READY, {"pid": os.getpid(), "protocol": ipc.PROTOCOL_VERSION, "name": self.spec.name,
                                      "python": sys.version.split()[0], "t_ns": time.perf_counter_ns(),
                                      "env": _blas_environment(), "blas_threads": _blas_threads()}))
        next_beat = 0.0
        while not self._done:
            now = time.perf_counter()
            if now >= next_beat:
                self._heartbeat()
                next_beat = now + max(0.05, self.spec.heartbeat_interval_s)
            self._check_worker()
            if self._done:
                break
            try:
                if self.commands.poll(0.05):
                    message = self.commands.recv()
                    try:
                        self._handle(message)
                    except Exception as exc:                          # a bad command must not take the host down
                        logger.exception("command %s failed", message.type)
                        self.emit(ipc.reply(message, ok=False, error=f"{type(exc).__name__}: {exc}"[:500]))
            except ChannelClosed:                                     # the GUI is gone: stop, close the camera, leave
                self._begin_shutdown()
                self.commands = _Closed()
            except ProtocolError as exc:
                self.emit_error("protocol", str(exc))
        return 0


def _blas_environment() -> dict:
    """The BLAS/OpenMP variables this process was started with (the policy of ``process_env``, as seen here)."""
    from .process_env import BLAS_VARS
    return {name: os.environ.get(name) for name in BLAS_VARS}


def _blas_threads() -> list:
    """The thread counts of the BLAS/OpenMP pools numpy really loaded (``[]`` without threadpoolctl)."""
    try:
        from threadpoolctl import threadpool_info
        return sorted({int(info["num_threads"]) for info in threadpool_info()})
    except Exception:
        return []


class _Closed:
    """Stands in for a command channel whose other end is gone."""

    def poll(self, timeout=0.0):
        """Never readable; sleeps ``timeout`` so the loop does not spin."""
        time.sleep(timeout)
        return False


def run_host(commands_connection, events_connection, spec: HostSpec) -> None:
    """``multiprocessing`` target: serve until shutdown, then end the process (a stuck worker cannot keep it alive)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)        # Ctrl-C in the GUI's console is the GUI's: we end by pipe EOF
    except (ValueError, OSError):
        pass
    host = AcquisitionHost(spec, Channel(commands_connection, "commands"), Channel(events_connection, "events"))
    code = 1
    try:
        code = host.serve()
    except BaseException:
        logger.exception("the acquisition host failed")
    finally:
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
    os._exit(code)


__all__ = ["AcquisitionHost", "HostSpec", "STOP_TIMEOUT_S", "build_backend", "run_host"]
