"""The GUI side of the acquisition process: spawn it, talk to it, watch it, end it (Phase 2B.1).

:class:`AcquisitionProcess` starts :func:`modules.acquisition.host.run_host` in a ``spawn`` child with two one-way
pipes (commands out, events in), waits for its ``ready`` handshake, and from then on

* answers ``call()`` (a command that has a reply) with a timeout, ``send()`` for the ones that do not;
* reads events on a reader thread and hands each to the listeners;
* **watches** the child: a closed event pipe, a dead ``Process`` or a heartbeat older than ``heartbeat_timeout`` (3 s)
  declares it dead - :attr:`dead_reason` says why, every pending ``call`` raises :class:`HostDied`, and a child that
  is merely hung is terminated (we started it; it holds the camera);
* ends it with :meth:`shutdown` (ask, wait, terminate, kill: never a process left behind).

The child's BLAS/OpenMP environment comes from :mod:`modules.acquisition.process_env` (not the GUI's cap).

Threading:
    Every method may be called from any thread except from a listener (it runs on the reader thread and must not
    ``call``). Qt code wraps listeners into queued signals (2B.2).

Example:
    >>> # with AcquisitionProcess(HostSpec()) as host:                   # doctest: +SKIP
    >>> #     host.call("start"); time.sleep(1); host.call("stop")
"""
from __future__ import annotations

import itertools
import logging
import multiprocessing
import threading
import time

from . import ipc
from .host import HostSpec, run_host
from .ipc import Channel, ChannelClosed, Message, ProtocolError
from .process_env import acquisition_environment, child_environment

logger = logging.getLogger(__name__)

HEARTBEAT_TIMEOUT_S = 3.0
START_TIMEOUT_S = 60.0           # spawn + the engine's imports (numba, cv2, scipy: ~8 s cold on a PC)
CALL_TIMEOUT_S = 2.0


class HostDied(RuntimeError):
    """The acquisition process is gone or no longer answers; ``reason`` says how it was noticed."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class AcquisitionProcess:
    """Supervisor of one acquisition process (see the module docstring)."""

    def __init__(self, spec: HostSpec | None = None, *, heartbeat_timeout: float = HEARTBEAT_TIMEOUT_S,
                 start_timeout: float = START_TIMEOUT_S, tap=None, environment: dict | None = None):
        self.spec = spec if spec is not None else HostSpec()
        self.heartbeat_timeout = float(heartbeat_timeout)
        self.start_timeout = float(start_timeout)
        self._tap = tap
        self._environment = environment            # None: the policy of process_env
        self._context = multiprocessing.get_context("spawn")
        self._process = None
        self._commands: Channel | None = None
        self._events: Channel | None = None
        self._reader = None
        self._listeners: list = []
        self._lock = threading.Lock()
        self._shutdown_lock = threading.Lock()      # one shutdown at a time; a second caller waits for it
        self._ids = itertools.count(1)
        self._pending: dict = {}                    # id -> [Event, reply or None]
        self._ready = threading.Event()
        self._finished = threading.Event()          # the reader has ended
        self._closing = False
        self.state = "created"                      # created, starting, ready, closing, closed, dead
        self.dead_reason: str | None = None
        self.hello: dict = {}                       # the ready message's data
        self.last_heartbeat: dict = {}
        self.heartbeats = 0
        self._beat_at = 0.0
        self.exitcode: int | None = None

    # ── life ─────────────────────────────────────────────────

    @property
    def pid(self) -> int | None:
        """The child's process id (``None`` before :meth:`launch`)."""
        return self._process.pid if self._process is not None else None

    @property
    def alive(self) -> bool:
        """Started, not closing for good, and the process exists."""
        return self.state in ("starting", "ready", "closing") and self._process is not None and self._process.is_alive()

    @property
    def heartbeat_age_s(self) -> float:
        """Seconds since the last heartbeat (``inf`` before the first)."""
        return time.perf_counter() - self._beat_at if self._beat_at else float("inf")

    def add_listener(self, listener) -> None:
        """``listener(message)`` for every event (``heartbeat``, ``error``, ``bye``... not replies), on the reader thread."""
        self._listeners.append(listener)

    def launch(self, timeout: float | None = None) -> "AcquisitionProcess":
        """Start the process and wait for its handshake.

        Raises:
            HostDied: it died or refused the protocol before saying ``ready``.
            TimeoutError: no ``ready`` within ``timeout`` (default ``start_timeout``); the child is terminated.
        """
        if self.state != "created":
            raise RuntimeError(f"already {self.state}")
        self.state = "starting"
        cmd_recv, cmd_send = self._context.Pipe(duplex=False)
        evt_recv, evt_send = self._context.Pipe(duplex=False)
        process = self._context.Process(target=run_host, args=(cmd_recv, evt_send, self.spec),
                                        name=self.spec.name, daemon=True)
        overrides = self._environment if self._environment is not None else acquisition_environment()
        try:
            with child_environment(overrides):
                process.start()
        except BaseException as exc:                # e.g. a spec that cannot be pickled: nothing was started
            for end in (cmd_recv, cmd_send, evt_recv, evt_send):
                end.close()
            self.state = "dead"
            self.dead_reason = f"could not start the process: {type(exc).__name__}: {exc}"
            raise
        self._process = process
        cmd_recv.close()                            # the child's ends: closing ours is what makes EOF visible
        evt_send.close()
        self._commands = Channel(cmd_send, "commands", self._tap)
        self._events = Channel(evt_recv, "events", self._tap)
        self._reader = threading.Thread(target=self._pump, name="acquisition-process-reader", daemon=True)
        self._reader.start()
        if not self._ready.wait(self.start_timeout if timeout is None else timeout):
            if self.state == "dead":
                raise HostDied(self.dead_reason or "died while starting")
            self._declare_dead("no handshake within the start timeout", terminate=True)
            raise TimeoutError(self.dead_reason)
        if self.state == "dead":
            raise HostDied(self.dead_reason or "died while starting")
        return self

    def __enter__(self):
        return self.launch()

    def __exit__(self, *exc):
        self.shutdown()

    # ── commands ─────────────────────────────────────────────

    def send(self, type: str, **data) -> None:
        """A command with no reply."""
        self._require_alive()
        try:
            self._commands.send(Message(type, data))
        except ChannelClosed as exc:
            self._declare_dead(f"command pipe closed ({exc})")
            raise HostDied(self.dead_reason) from exc

    def call(self, type: str, timeout: float = CALL_TIMEOUT_S, **data) -> Message:
        """A command and its reply (``reply.data['ok']``). Not for the GUI thread's hot paths (it waits).

        Raises:
            HostDied: the process is gone or dies while waiting.
            TimeoutError: no reply in ``timeout`` seconds (the process is still considered alive).
        """
        self._require_alive()
        message_id = next(self._ids)
        slot = [threading.Event(), None]
        with self._lock:
            self._pending[message_id] = slot
        try:
            try:
                self._commands.send(Message(type, data, id=message_id))
            except ChannelClosed as exc:
                self._declare_dead(f"command pipe closed ({exc})")
                raise HostDied(self.dead_reason) from exc
            if not slot[0].wait(timeout):
                raise TimeoutError(f"{type}: no reply within {timeout} s")
            if slot[1] is None:
                raise HostDied(self.dead_reason or "died while waiting")
            return slot[1]
        finally:
            with self._lock:
                self._pending.pop(message_id, None)

    def ping(self, timeout: float = CALL_TIMEOUT_S) -> float:
        """Round trip in seconds."""
        t0 = time.perf_counter()
        self.call(ipc.PING, timeout)
        return time.perf_counter() - t0

    def start_engine(self, timeout: float = 10.0) -> Message:
        """``start``: create the camera and run the engine (the reply says it is going, not that frames flow)."""
        return self.call(ipc.START, timeout)

    def stop_engine(self, timeout: float = 15.0) -> Message:
        """``stop``: the reply comes when the engine has ended and the camera is closed."""
        return self.call(ipc.STOP, timeout)

    def _require_alive(self) -> None:
        if self.state == "dead":
            raise HostDied(self.dead_reason or "dead")
        if self.state not in ("ready", "closing"):
            raise RuntimeError(f"not running ({self.state})")

    # ── end ──────────────────────────────────────────────────

    def shutdown(self, timeout: float = 10.0) -> int | None:
        """Ask the process to end, wait for it (``timeout`` in all), terminate then kill it if it does not.

        Idempotent and safe from two threads (the second waits for the first). Returns the exit code
        (``state`` stays ``dead`` when the process had died before).
        """
        with self._shutdown_lock:
            return self._shutdown(timeout)

    def _shutdown(self, timeout: float) -> int | None:
        if self._process is None or self.state == "closed":
            return self.exitcode
        deadline = time.perf_counter() + timeout
        graceful = self.state == "ready"
        if graceful:
            self.state = "closing"
        self._closing = True
        if graceful and self._commands is not None:
            try:
                self.call(ipc.SHUTDOWN, timeout=max(0.1, deadline - time.perf_counter()))
            except (HostDied, TimeoutError, ChannelClosed, RuntimeError):
                pass
        self._process.join(max(0.0, deadline - time.perf_counter()) if graceful else 0.0)
        if self._process.is_alive():
            logger.warning("acquisition process did not end in %.1f s: terminating", timeout)
            self._process.terminate()
            self._process.join(3.0)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(3.0)
        self.exitcode = self._process.exitcode
        self._closing = True
        self._finished.wait(3.0)
        for channel in (self._commands, self._events):
            if channel is not None:
                channel.close()
        if self.state != "dead":
            self.state = "closed"
        return self.exitcode

    def kill(self) -> None:
        """Test hook: kill the process the hard way (no goodbye). The watch notices."""
        if self._process is not None:
            self._process.kill()

    # ── reader and watch ─────────────────────────────────────

    def _declare_dead(self, reason: str, terminate: bool = False) -> None:
        with self._lock:
            if self.state in ("dead", "closed") or self._closing:
                return                              # already known, or an expected end (shutdown) and not a death
            self.state = "dead"
            self.dead_reason = reason
            pending = list(self._pending.values())
        logger.error("acquisition process: %s", reason)
        for slot in pending:                        # callers learn of it at once, not after the terminate below
            slot[0].set()
        self._ready.set()
        if terminate and self._process is not None and self._process.is_alive():
            self._process.terminate()
            self._process.join(2.0)
            if self._process.is_alive():
                self._process.kill()
        for listener in list(self._listeners):
            try:
                listener(Message(ipc.ERROR, {"kind": "host_died", "message": reason, "fatal": True}))
            except Exception:
                logger.exception("listener failed")

    def _dispatch(self, message: Message) -> None:
        if message.type == ipc.REPLY:
            with self._lock:
                slot = self._pending.get(message.reply_to)
            if slot is not None:
                slot[1] = message
                slot[0].set()
            return
        if message.type == ipc.READY:
            with self._lock:
                if self.state != "starting":
                    return                          # a late or duplicate hello changes nothing
                self.hello = dict(message.data)
                self._beat_at = time.perf_counter()
                self.state = "ready"
            self._ready.set()
        elif message.type == ipc.HEARTBEAT:
            self.last_heartbeat = dict(message.data)
            self.heartbeats += 1
            self._beat_at = time.perf_counter()
        for listener in list(self._listeners):
            try:
                listener(message)
            except Exception:
                logger.exception("listener failed")

    def _pump(self) -> None:
        try:
            while True:
                try:
                    if self._events.poll(0.1):
                        self._dispatch(self._events.recv())
                except ChannelClosed:
                    if self._closing:
                        return
                    code = self._wait_exit()
                    self._declare_dead(f"the process ended unexpectedly (exit code {code})")
                    return
                except ProtocolError as exc:
                    logger.error("bad event: %s", exc)
                    if self.state == "starting":    # most likely a child that speaks another protocol version
                        self._declare_dead(f"handshake refused: {exc}", terminate=True)
                        return
                if self._closing and not self._process.is_alive():
                    return
                if self.state in ("dead", "closed"):
                    return
                if not self._process.is_alive():
                    code = self._wait_exit()
                    if not self._closing:
                        self._declare_dead(f"the process ended unexpectedly (exit code {code})")
                    return
                if (self.state == "ready" and not self._closing
                        and self.heartbeat_age_s > self.heartbeat_timeout):
                    self._declare_dead(f"no heartbeat for {self.heartbeat_age_s:.1f} s", terminate=True)
                    return
        finally:
            with self._lock:                        # whatever ended the reader, nobody keeps waiting for a reply
                pending = list(self._pending.values())
            for slot in pending:
                slot[0].set()
            self._ready.set()
            self._finished.set()

    def _wait_exit(self) -> int | None:
        self._process.join(1.0)
        return self._process.exitcode


__all__ = ["AcquisitionProcess", "CALL_TIMEOUT_S", "HEARTBEAT_TIMEOUT_S", "HostDied", "START_TIMEOUT_S"]
