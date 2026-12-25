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
``failed``), ``frames`` (display frames the engine delivered, <= 30/s), ``uptime_s``, and the counters of the display
ring, the blob pool and the outbox.

**Nothing in this process ever waits for the GUI.** Events leave through :class:`~modules.acquisition.outbox.EventOutbox`
(its own thread, bounded, coalescing), display frames through the shared :mod:`display ring <modules.acquisition.display_ring>`
(newest wins, the writer drops a frame rather than wait) and large payloads through the :mod:`blob pool
<modules.acquisition.blob_pool>` (bounded, never blocks): a GUI that stops reading costs acquisition nothing.

The camera belongs to this process (2B.3): ``connect`` builds the backend and opens it (the *descriptor* goes back in
the reply), the engine is created once on it and runs on a worker thread per ``start``; ``disconnect`` stops the engine
and closes the camera. Whatever the GUI used to read from the backend and the engine on its own thread comes as the
coalesced ``status`` event (about 2 Hz, and at once after a bin or parameter change).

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

import numpy as np

from . import deferred_log, diagnostics, ipc, sink_codec
from .blob_pool import BlobError, BlobPoolFull, BlobReceiver, BlobSender
from .camera_status import CAMERA_READINGS, describe_backend, fit, status_of
from .display_ring import OVERSIZE, PUBLISHED, DisplayRingWriter, GenerationMismatch
from .engine import AcquisitionEngine, AcquisitionSink
from .ipc import Channel, ChannelClosed, Message, ProtocolError
from .journal import PublicationLock
from .outbox import EventOutbox
from .process_lookups import install_lookups
from .recording_host import RecordingHost
from .recording_wire import profile_from_dict, profile_summary
from .shared_blocks import BlockHandle, SharedBlockAllocator, attach_block

logger = logging.getLogger(__name__)

STOP_TIMEOUT_S = 8.0           # a worker that has not ended this long after "stop" is reported as stuck (< the GUI's shutdown wait)

# diagnostics (the files of modules.acquisition.diagnostics; the supervisor gives up on a heartbeat older than 3 s)
STALL_DUMP_S = 1.5             # no beat for this long: every thread's stack goes to the crash file
OPEN_STALL_DUMP_S = 10.0       # ... during a command that may open the camera (the fxo992: 2.8 s without a beat)
HEARTBEAT_LATE_S = 1.0         # a beat this late is logged, with the last command
SLOW_COMMAND_S = 0.5           # a command that took this long is logged
_FREQUENT_COMMANDS = (ipc.PING, ipc.BLOB_ACK, ipc.DISPLAY_ATTACH, ipc.REC_ACK, ipc.REC_RELEASE)


def _describe_command(message: Message) -> str:
    """A command for the log: its type, and its call and arguments when it has them."""
    parts = [str(message.type)]
    parts += [str(message.data[key]) for key in ("name", "args") if key in message.data]
    return " ".join(parts)[:200]


@dataclass(frozen=True)
class HostSpec:
    """What the acquisition process is started with (pickled into the child by ``spawn``)."""

    backend: dict = field(default_factory=lambda: {"kind": "synthetic"})
    config: object = None                       # AppConfig (picklable), handed to the backend factory and the engine
    heartbeat_interval_s: float = 0.5
    allow_debug: bool = False                   # accept the test-only commands of ipc (debug_hang, debug_exit)
    name: str = "acquisition"
    display: bool = True                        # publish display frames through the shared ring
    display_slots: int = 3
    display_slot_bytes: int = 0                 # 0: sized from the first frame (x1.5), grown (new generation) when needed
    display_check: bool = True                  # CRC of every display frame (the reader verifies it)
    blob_max_bytes: int = 256 * 1024 * 1024
    blob_ttl_s: float = 30.0
    store_factory: str = ""                     # "module:function" building the calibration store from the config ("" = off);
                                                # named by the application layer, which this module may not import (R2)


def _range(value):
    """``None`` or ``(low, high)`` of two floats."""
    if value is None:
        return None
    low, high = value
    return (float(low), float(high))


_CONVERTERS = {"int": int, "float": float, "bool": bool, "range": _range, "list": lambda v: [str(x) for x in v], "str": str}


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
    """The engine's sink inside the process (worker thread): display frames into the ring, everything else forwarded
    to the GUI as ``sink`` events or blobs (:mod:`modules.acquisition.sink_codec`). Never blocks."""

    def __init__(self, host: "AcquisitionHost"):
        self._host = host
        self.frames = 0
        self.fps = 0.0
        self._last_error = None
        self._last_error_at = 0.0
        self.errors_suppressed = 0

    def frame(self, frame, fps, timestamp):
        """Count the display frame and publish it in the ring (the frame itself stays in this process)."""
        self.frames += 1
        self.fps = float(fps)
        self._host.publish_display(frame, fps, timestamp)

    def error(self, message):
        """Forward an engine failure to the GUI as a fatal ``error`` event (the same text at most once a second: a
        camera that fails on every read must not flood the pipe)."""
        now = time.perf_counter()
        text = str(message)
        if text == self._last_error and now - self._last_error_at < 1.0:
            self.errors_suppressed += 1
            return
        self._last_error, self._last_error_at = text, now
        self._host.emit_error("camera", text, fatal=True)

    def saturation_ceiling(self, ceiling):
        """Forward (an array goes through a blob)."""
        self._host.forward("saturation_ceiling", (ceiling,))

    def correction_status(self, status):
        """Forward."""
        self._host.forward("correction_status", (status,))

    def sharpness(self, score):
        """Forward (only the newest waiting score is kept)."""
        self._host.forward("sharpness", (score,), key="sharpness")

    def snapshot(self, packet):
        """Forward through a blob."""
        self._host.forward("snapshot", (packet,))

    def frame_stages(self, packet):
        """Forward through a blob."""
        self._host.forward("frame_stages", (packet,))

    def bin_applied(self, bin_value):
        """Forward (after a fresh status, so the GUI reads the new geometry first)."""
        self._host.publish_status()
        self._host.forward("bin_applied", (bin_value,))

    def bin_failed(self, requested, message):
        """Forward."""
        self._host.forward("bin_failed", (requested, message))

    def params_applied(self):
        """Forward (after a fresh status)."""
        self._host.publish_status()
        self._host.forward("params_applied", ())

    def params_failed(self, message):
        """Forward."""
        self._host.forward("params_failed", (message,))

    def target_temperature_applied(self, temp_c):
        """Forward (after a fresh status)."""
        self._host.publish_status()
        self._host.forward("target_temperature_applied", (temp_c,))

    def target_temperature_failed(self, message):
        """Forward."""
        self._host.forward("target_temperature_failed", (message,))

    def frame_rate(self, hz):
        """Forward (after a fresh status)."""
        self._host.publish_status()
        self._host.forward("frame_rate", (hz,))

    def wavelength_range_applied(self, info):
        """Forward (after a fresh status)."""
        self._host.publish_status()
        self._host.forward("wavelength_range_applied", (info,))

    def wavelength_range_failed(self, requested, message):
        """Forward."""
        self._host.forward("wavelength_range_failed", (requested, message))

    def wavelength_applied(self, profile):
        """Forward the profile's numbers (the GUI keeps the object it sent), after a fresh status."""
        self._host.publish_status()
        self._host.forward("wavelength_applied", (profile_summary(profile),))

    def wavelength_failed(self, profile, message):
        """Forward."""
        self._host.forward("wavelength_failed", (profile_summary(profile), message))


class AcquisitionHost:
    """The command loop. ``serve()`` returns the process exit code."""

    def __init__(self, spec: HostSpec, commands: Channel, events: Channel, display_lock: PublicationLock | None = None,
                 recording_lock: PublicationLock | None = None):
        self.spec = spec
        self.commands = commands
        self.events = events
        self._display_lock = display_lock if display_lock is not None else PublicationLock()
        self.outbox = EventOutbox(events, on_failure=self._peer_lost)
        self._allocator = SharedBlockAllocator(session=f"a{os.getpid()}", readers=1)
        self._recording = RecordingHost(self, recording_lock if recording_lock is not None else PublicationLock())
        self._blobs = BlobSender(self._allocator, "gui", max_bytes=spec.blob_max_bytes, ttl_s=spec.blob_ttl_s)
        self._ring: DisplayRingWriter | None = None
        self._ring_lock = threading.Lock()
        self._ring_failures = 0
        self._t0 = time.perf_counter()
        self._seq = 0
        self._beat_sent = 0.0
        self._last_command = None
        self._backend = None
        self._descriptor: dict | None = None
        self._engine = None
        self._worker = None
        self._sink = None
        self._receiver = BlobReceiver()
        self._pending_disconnect: Message | None = None
        self._readings: dict = {}                     # the camera readings of the last status taken with the camera open
        self._status_lock = threading.Lock()
        self._camera_state = "disconnected"       # disconnected / connected / failed
        self._state = "idle"
        self._stop_waiters: list = []             # (message, deadline) awaiting the worker's end
        self._shutdown: Message | None = None
        self._done = False
        self._peer_gone = False
        self._stop_asked = 0.0

    def _peer_lost(self) -> None:
        self._peer_gone = True                    # (outbox thread) the event pipe broke: the GUI is gone

    # ── events ───────────────────────────────────────────────

    def emit(self, event: Message, key: str | None = None, force: bool = False) -> bool:
        """Queue an event for the GUI (never blocks; see :class:`~modules.acquisition.outbox.EventOutbox`).

        ``False`` when it was dropped: the GUI side is gone (the loop then stops the engine and ends the process) or
        the queue is full. ``key`` coalesces: a newer event with the same key replaces one still waiting.
        """
        return self.outbox.put(event, key=key, force=force)

    def reply(self, message: Message, ok: bool = True, **data) -> None:
        """Answer ``message`` (a command that asked: it has an id). A *failed* command nobody waits for (sent without an
        id) is reported as an ``error`` event instead: a refusal must not vanish."""
        if message.id is not None:
            self.emit(ipc.reply(message, ok=ok, **data), force=True)
        elif not ok:
            self.emit_error("command", f"{message.type}: {data.get('error', 'failed')}")

    def _begin_shutdown(self, message: Message | None = None) -> None:
        """Start the end: ask the engine to stop; the loop leaves once its worker has ended."""
        if self._shutdown is None:
            self._shutdown = message if message is not None else Message(ipc.SHUTDOWN)
            self._ask_stop()

    def emit_error(self, kind: str, message: str, fatal: bool = False) -> None:
        """Send an ``error`` event (message cut to 1500 characters)."""
        self.emit(Message(ipc.ERROR, {"kind": kind, "message": message[:1500], "fatal": bool(fatal)}), force=fatal)

    def _heartbeat(self) -> None:
        now = time.perf_counter()
        if self._beat_sent and now - self._beat_sent > HEARTBEAT_LATE_S:
            logger.warning("heartbeat %.2f s after the one before (last command: %s)", now - self._beat_sent,
                           self._last_command)
        self._beat_sent = now
        diagnostics.arm_stall_dump(STALL_DUMP_S)
        self._seq += 1
        self._blobs.expire()
        data = {"seq": self._seq, "t_ns": time.perf_counter_ns(), "state": self._state,
                "frames": self._sink.frames if self._sink is not None else 0,
                "uptime_s": round(time.perf_counter() - self._t0, 3),
                "outbox": self.outbox.counters(), "blobs": self._blobs.counters()}
        ring = self._ring
        if ring is not None:
            data["display"] = ring.counters()
        recording = getattr(self, "_recording", None)
        if recording is not None:
            data["recording"] = recording.counters()
        self.emit(Message(ipc.HEARTBEAT, data), key="heartbeat")

    # ── display ring, forwarded callbacks (worker thread) ────

    def _new_ring(self, nbytes: int) -> DisplayRingWriter:
        """A ring for frames of ``nbytes`` (a new generation), announced to the GUI; the old one is let go."""
        slot_bytes = max(int(self.spec.display_slot_bytes), int(nbytes) * 3 // 2, 1 << 16)
        ring = DisplayRingWriter.create(self._allocator, slot_bytes, self._display_lock, nslots=self.spec.display_slots,
                                        check=self.spec.display_check)
        with self._ring_lock:
            old, self._ring = self._ring, ring
        if old is not None:
            old.close()
        self.emit(Message(ipc.DISPLAY_RING, {"handle": ring.handle.encode(), "epoch": ring.epoch, "slots": ring.nslots,
                                             "slot_bytes": ring.slot_bytes}), force=True)
        return ring

    def publish_display(self, frame, fps: float, timestamp: float) -> None:
        """Put a display frame in the ring and tell the GUI there is a newer one (worker thread, never waits)."""
        if not self.spec.display or self._ring_failures > 3:
            return
        try:
            array = frame if isinstance(frame, np.ndarray) else (frame.get() if hasattr(frame, "get") else np.asarray(frame))
            ring = self._ring
            if ring is None:
                ring = self._new_ring(array.nbytes)
            result = ring.publish(array, fps, timestamp)
            if result == OVERSIZE:                                   # a bigger frame (bin / range changed): a new generation
                ring = self._new_ring(array.nbytes)
                result = ring.publish(array, fps, timestamp)
            if result == PUBLISHED:
                self.emit(Message(ipc.DISPLAY_READY, {"epoch": ring.epoch, "seq": ring.seq,
                                                      "publish_ns": time.perf_counter_ns()}), key="display_ready")
        except Exception as exc:                                     # the display must never take acquisition down
            self._ring_failures += 1
            logger.exception("display ring failed")
            self.emit_error("display", f"{type(exc).__name__}: {exc}")

    def forward(self, name: str, args: tuple, key: str | None = None) -> None:
        """Send engine callback ``name(*args)`` to the GUI: a ``sink`` event, or a blob for a large payload."""
        try:
            encoded = sink_codec.encode(name, args)
            if encoded[0] == "sink":
                self.emit(Message(ipc.SINK, {"name": name, "args": encoded[1]}), key=key)
                return
            _, kind, meta, arrays = encoded
            descriptor = self._blobs.send(kind, meta, arrays)
        except BlobPoolFull as exc:
            self.emit_error("blob", f"{name} dropped: {exc}")
            return
        except Exception as exc:
            logger.exception("callback %s could not be forwarded", name)
            self.emit_error("codec", f"{name}: {type(exc).__name__}: {exc}")
            return
        self.emit(Message(ipc.BLOB, {"blob": descriptor}), force=True)

    def send_blob(self, kind: str, meta: dict, arrays: dict | None = None) -> bool:
        """Send a payload of any size to the GUI as a blob (``False`` when the pool is full: the drop is reported)."""
        try:
            descriptor = self._blobs.send(kind, meta, arrays or {})
        except BlobPoolFull as exc:
            self.emit_error("blob", f"{kind} dropped: {exc}")
            return False
        self.emit(Message(ipc.BLOB, {"blob": descriptor}), force=True)
        return True

    def _close_resources(self) -> None:
        """At the end: the ring, the blobs and the names still in the namespace; flush the outbox last."""
        # each step is logged: a crash while closing then says how far it got
        logger.info("closing: display ring")
        with self._ring_lock:
            ring, self._ring = self._ring, None
        if ring is not None:
            ring.close()
        logger.info("closing: recording storage")
        self._recording.close()
        self._blobs.close()
        if not self._worker_alive():
            logger.info("closing: camera")
            self._release_camera()                # connected but never started, or stopped: close it here
        else:
            logger.warning("closing: the engine worker is still running; the camera is not closed here")
        logger.info("closing: shared names and events")
        self._allocator.unlink_all()
        self.outbox.close(1.0)
        logger.info("closing: done")

    # ── engine ───────────────────────────────────────────────

    def _ensure_camera(self) -> None:
        """The backend exists and is open, and the engine is made on it (once; it lives as long as the camera is connected).

        Raises whatever the backend raises when it cannot be built or opened; nothing is left half made then.
        """
        if self._backend is None:
            backend = build_backend(self.spec.backend, self.spec.config)
            try:
                backend.open()
                descriptor = describe_backend(backend, self.spec.config)
            except BaseException:
                try:
                    backend.close()
                except Exception:
                    pass
                self._camera_state = "failed"
                raise
            self._backend, self._descriptor = backend, descriptor
            self._set_camera_profile(backend)
            self._sink = _HostSink(self)
            self._engine = AcquisitionEngine(backend, self.spec.config, sink=self._sink, profile=False)
            try:
                install_lookups(self._engine, backend, self.spec.config, self.spec.store_factory)
            except Exception:
                logger.exception("calibration lookups not installed")
            self._camera_state = "connected"
        elif not self._worker_alive():
            self._backend.open()                  # idempotent; the engine closes the camera when it ends

    def _set_camera_profile(self, backend) -> None:
        """Give this process's copy of the config the open camera's profile folders (dark / smile / wavelength), as the
        GUI process does after it opens the camera: the engine reads them from ``config.camera_profile``. A config that
        already carries one is left as it is."""
        config = self.spec.config
        if config is None or getattr(config, "camera_profile", None) is not None:
            return
        folder, kind = getattr(config, "camera_profile_folder", None), getattr(config, "camera_backend", None)
        if not folder or not kind:
            return
        identity = []
        for name in ("model_name", "serial_number"):
            try:
                identity.append(getattr(backend, name)() or None)
            except Exception:
                identity.append(None)
        from modules.contracts import CameraProfile
        config.camera_profile = CameraProfile.for_camera(folder, kind, identity[0], identity[1])

    def _release_camera(self) -> None:
        """Close the camera and forget the engine (no worker may be running)."""
        backend, self._backend, self._engine = self._backend, None, None
        self._descriptor = None
        self._camera_state = "disconnected"
        if backend is not None:
            try:
                backend.close()
            except Exception:
                logger.exception("closing the camera failed")

    def _start_engine(self) -> None:
        self._ensure_camera()
        self._engine._prepare_start()             # here, not on the worker: a stop that arrives first must not be wiped
        self._worker = threading.Thread(target=self._engine.run, name="acquisition-engine", daemon=True)
        self._state = "running"
        self._worker.start()

    # ── status ───────────────────────────────────────────────

    def status(self) -> dict:
        """The current status record (see :mod:`modules.acquisition.camera_status`) plus the camera and engine states."""
        backend, engine = self._backend, self._engine
        is_open = backend is not None and bool(getattr(backend, "_is_open", True))
        data = status_of(backend, engine, camera_open=is_open)
        if is_open:
            self._readings = {k: data[k] for k in CAMERA_READINGS if k in data}
        else:                                       # a stopped engine closed the camera: what it last read still holds
            for key, value in self._readings.items():
                data.setdefault(key, value)
        data.update(camera=self._camera_state, engine_state=self._state)
        return fit(data)

    def publish_status(self) -> None:
        """Queue a fresh status for the GUI (any thread; a newer one replaces one still waiting)."""
        with self._status_lock:
            try:
                data = self.status()
            except Exception:
                logger.exception("status failed")
                return
            self.emit(Message(ipc.STATUS, data), key="status")        # inside the lock: statuses leave in the order built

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
            self.publish_status()
        stuck = self._state == "stopping" and time.perf_counter() - self._stop_asked > STOP_TIMEOUT_S
        if self._worker is None or stuck:
            waiters, self._stop_waiters = self._stop_waiters, []
            for message in waiters:
                self.reply(message, ok=not stuck, state=self._state, frames=self._frames(),
                           **({"error": "the engine did not stop"} if stuck else {}))
        if self._pending_disconnect is not None and (self._worker is None or stuck):
            message, self._pending_disconnect = self._pending_disconnect, None
            if stuck:
                self.reply(message, ok=False, error="the engine did not stop", state=self._state)
            else:
                self._release_camera()
                self.publish_status()
                self.reply(message, state=self._state)
        if self._shutdown is not None and (self._worker is None or stuck):
            self.reply(self._shutdown, state=self._state)
            self.emit(Message(ipc.BYE, {"reason": "peer gone" if self._peer_gone else "shutdown", "stuck": bool(stuck)}),
                      force=True)
            self._done = True

    def _frames(self) -> int:
        return self._sink.frames if self._sink is not None else 0

    # ── commands ─────────────────────────────────────────────

    def _attach_display(self, message: Message) -> None:
        """The GUI attached ring ``epoch`` and made its state block: honour its pin, drop the name, say so."""
        epoch = int(message.data.get("epoch", 0))
        with self._ring_lock:
            ring = self._ring
            if ring is None or ring.epoch != epoch or ring.reader_attached:
                # a newer ring was announced meanwhile (the GUI will answer that one), or a repeat: not an error
                if message.id is not None:
                    self.reply(message, ok=False, error="stale generation")
                return
            try:
                state_block = attach_block(BlockHandle.decode(str(message.data["state"])))
                ring.attach_reader(state_block)
            except (GenerationMismatch, KeyError, ValueError, OSError) as exc:
                self.emit_error("display", f"attach refused: {type(exc).__name__}: {exc}"[:300])
                return
            try:
                self._allocator.acknowledge([ring.handle], "gui")             # every planned reader attached: unlink
            except KeyError:
                pass
        self.emit(Message(ipc.DISPLAY_ATTACHED, {"epoch": epoch}), force=True)
        self.reply(message)

    def _request(self, message: Message) -> None:
        """An engine call from the allow-list (:data:`ipc.REQUESTS`), arguments converted and checked."""
        name = message.data.get("name")
        kinds = ipc.REQUESTS.get(name)
        args = message.data.get("args", [])
        if kinds is None or not isinstance(args, (list, tuple)) or len(args) != len(kinds):
            self.reply(message, ok=False, error=f"refused request {name!r}")
            return
        try:
            converted = [_CONVERTERS[kind](arg) for kind, arg in zip(kinds, args)]
        except (TypeError, ValueError) as exc:
            self.reply(message, ok=False, error=f"bad argument for {name}: {exc}"[:300])
            return
        if self._engine is None:
            self.reply(message, ok=False, error="no camera is connected")
            return
        getattr(self._engine, name)(*converted)
        self.reply(message)

    def _connect(self, message: Message) -> None:
        """Build and open the camera; the reply carries its descriptor."""
        if self._shutdown is not None or self._pending_disconnect is not None:
            self.reply(message, ok=False, error="shutting down or disconnecting")
            return
        try:
            self._ensure_camera()
        except Exception as exc:
            logger.exception("connect failed")
            self.reply(message, ok=False, error=f"{type(exc).__name__}: {exc}"[:500], camera=self._camera_state)
            self.publish_status()
            return
        self.publish_status()                     # before the reply: the GUI reads this status once the call returns
        self.reply(message, camera=self._camera_state, descriptor=self._descriptor, state=self._state)

    def _disconnect(self, message: Message) -> None:
        """Stop the engine if it runs, then close the camera (the reply is sent when that is done)."""
        if self._pending_disconnect is not None:
            self.reply(message, ok=False, error="already disconnecting")
            return
        if self._worker_alive():
            self._pending_disconnect = message
            self._ask_stop()
            return
        self._release_camera()
        self.publish_status()
        self.reply(message, camera=self._camera_state, state=self._state)

    def _camera_call(self, message: Message) -> None:
        """A call from :data:`ipc.CAMERA_CALLS` on the open camera."""
        name = message.data.get("name")
        kinds = ipc.CAMERA_CALLS.get(name)
        args = message.data.get("args", [])
        if kinds is None or not isinstance(args, (list, tuple)) or len(args) != len(kinds):
            self.reply(message, ok=False, error=f"refused camera call {name!r}")
            return
        if self._backend is None:
            self.reply(message, ok=False, error="no camera is connected")
            return
        if name == "set_bin" and self._worker_alive():
            self.reply(message, ok=False, error="the engine is running: use request_bin")
            return
        converted = [_CONVERTERS[kind](arg) for kind, arg in zip(kinds, args)]
        if name == "clear_dark_reference":
            self._backend.set_dark_reference(None, None)
        else:
            if name == "set_bin":
                self._backend.open()
            getattr(self._backend, name)(*converted)
        self.publish_status()
        self.reply(message)

    def _dark_reference(self, message: Message) -> None:
        """Apply a dark mean and hot-pixel map the GUI sent through a blob."""
        descriptor = message.data.get("blob")
        if self._backend is None:
            if isinstance(descriptor, dict):          # the sender's block is released either way
                self.emit(Message(ipc.BLOB_DONE, {"id": int(descriptor.get("id", 0))}), force=True)
            self.reply(message, ok=False, error="no camera is connected")
            return
        try:
            meta, arrays = self._receiver.take(descriptor)
            frame = (int(self._backend.info.height), int(self._backend.info.width))
            for name, array in arrays.items():
                if tuple(array.shape) != frame:
                    raise ValueError(f"the dark {name} is {array.shape[1]}x{array.shape[0]}, the camera frame is "
                                     f"{frame[1]}x{frame[0]}")
            self._backend.set_dark_reference(arrays.get("mean"), arrays.get("hot"))
        except (BlobError, KeyError, TypeError, ValueError) as exc:
            self.reply(message, ok=False, error=f"{type(exc).__name__}: {exc}"[:300])
            return
        finally:
            if isinstance(descriptor, dict):
                self.emit(Message(ipc.BLOB_DONE, {"id": int(descriptor.get("id", 0))}), force=True)   # released either way
        self.publish_status()
        self.reply(message)

    def _wavelength(self, message: Message) -> None:
        """``wavelength {action, profile, path}``: apply a calibration profile, or note the file it was stored as."""
        action = message.data.get("action")
        if self._engine is None:
            self.reply(message, ok=False, error="no camera is connected")
            return
        try:
            profile = profile_from_dict(message.data["profile"])
            if action == "apply":
                self._engine.request_wavelength(profile)                # validates; the result is an event
            elif action == "record_file":
                self._engine.record_wavelength_file(profile, str(message.data["path"]))
            else:
                raise ValueError(f"unknown wavelength action {action!r}")
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            self.reply(message, ok=False, error=f"{type(exc).__name__}: {exc}"[:300])
            return
        self.reply(message)

    def _handle(self, message: Message) -> None:
        kind = message.type
        if kind == ipc.PING:
            self.reply(message, t_ns=time.perf_counter_ns(), state=self._state)
        elif kind == ipc.START:
            if self._worker_alive() or self._shutdown is not None:
                self.reply(message, ok=False, error="already running or shutting down", state=self._state)
                return
            try:
                self._start_engine()
            except Exception as exc:                                  # a backend that cannot even be built
                self._state = "failed"
                logger.exception("start failed")
                self.reply(message, ok=False, error=f"{type(exc).__name__}: {exc}"[:500], state=self._state)
                return
            self.reply(message, state=self._state)
        elif kind == ipc.STOP:
            if not self._worker_alive():
                self.reply(message, state=self._state, frames=self._frames())
                return
            self._stop_waiters.append(message)
            self._ask_stop()
        elif kind == ipc.SHUTDOWN:
            if self._shutdown is None:
                self._begin_shutdown(message)
            else:
                self.reply(message, ok=False, error="already shutting down")
        elif kind == ipc.DISPLAY_ATTACH:
            self._attach_display(message)
        elif kind == ipc.BLOB_ACK:
            self.reply(message, released=self._blobs.ack(int(message.data.get("id", 0))))
        elif kind == ipc.REQUEST:
            self._request(message)
        elif kind == ipc.CONNECT:
            self._connect(message)
        elif kind == ipc.DISCONNECT:
            self._disconnect(message)
        elif kind == ipc.CAMERA:
            self._camera_call(message)
        elif kind == ipc.DARK_REFERENCE:
            self._dark_reference(message)
        elif kind == ipc.REC_PREPARE:
            self._recording.prepare(message)
        elif kind == ipc.REC_CANCEL:
            self._recording.cancel(message)
        elif kind == ipc.REC_ACK:
            self._recording.ack(message)
        elif kind == ipc.REC_RELEASE:
            self._recording.release(message)
        elif kind == ipc.REC_ARM:
            self._recording.arm(message)
        elif kind == ipc.REC_TAKE:
            self._recording.take(message)
        elif kind == ipc.WAVELENGTH:
            self._wavelength(message)
        elif kind == ipc.RAW_TAP:
            self._recording.start_tap(message)
        elif kind == ipc.RAW_TAP_STOP:
            self._recording.stop_tap(message)
        elif kind == ipc.DEBUG_HANG and self.spec.allow_debug:
            time.sleep(float(message.data.get("seconds", 5.0)))      # blocks the loop: no heartbeat meanwhile
            self.reply(message)
        elif kind == ipc.DEBUG_EXIT and self.spec.allow_debug:
            os._exit(int(message.data.get("code", 7)))
        else:
            self.reply(message, ok=False, error=f"unknown command {kind!r}")

    # ── loop ─────────────────────────────────────────────────

    def serve(self) -> int:
        """Say ``ready``, then heartbeat and apply commands until shutdown. Returns the exit code."""
        self.emit(Message(ipc.READY, {"pid": os.getpid(), "protocol": ipc.PROTOCOL_VERSION, "name": self.spec.name,
                                      "python": sys.version.split()[0], "t_ns": time.perf_counter_ns(),
                                      "env": _blas_environment(), "blas_threads": _blas_threads()}), force=True)
        next_beat = 0.0
        try:
            while not self._done:
                now = time.perf_counter()
                if now >= next_beat:
                    self._heartbeat()
                    if self._backend is not None:
                        self.publish_status()
                    next_beat = now + max(0.05, self.spec.heartbeat_interval_s)
                if self.outbox.failed:                                    # the event pipe broke: the GUI is gone
                    self._peer_gone = True
                    self._begin_shutdown()
                self._check_worker()
                if self._done:
                    break
                try:
                    self._recording.poll()
                except Exception:
                    logger.exception("recording poll failed")
                try:
                    if self.commands.poll(0.05):
                        message = self.commands.recv()
                        self._last_command = _describe_command(message)
                        if message.type not in _FREQUENT_COMMANDS:
                            logger.info("command %s", self._last_command)
                        began = time.perf_counter()
                        if ipc.opens_camera(message.type, message.data):
                            diagnostics.arm_stall_dump(OPEN_STALL_DUMP_S)       # until the next beat
                        try:
                            self._handle(message)
                        except Exception as exc:                          # a bad command must not take the host down
                            logger.exception("command %s failed", message.type)
                            self.reply(message, ok=False, error=f"{type(exc).__name__}: {exc}"[:500])
                        if time.perf_counter() - began > SLOW_COMMAND_S:
                            logger.warning("command %s took %.2f s", self._last_command, time.perf_counter() - began)
                except ChannelClosed:                                     # the GUI is gone: stop, close the camera, leave
                    self._begin_shutdown()
                    self.commands = _Closed()
                except ProtocolError as exc:
                    self.emit_error("protocol", str(exc))
        finally:
            self._close_resources()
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


def run_host(commands_connection, events_connection, spec: HostSpec, display_lock: PublicationLock | None = None,
             recording_lock: PublicationLock | None = None) -> None:
    """``multiprocessing`` target: serve until shutdown, then end the process (a stuck worker cannot keep it alive)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    diagnostics.install("acquisition")
    deferred_log.install()                                  # after the handlers: the engine must not wait for them
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)        # Ctrl-C in the GUI's console is the GUI's: we end by pipe EOF
    except (ValueError, OSError):
        pass
    host = AcquisitionHost(spec, Channel(commands_connection, "commands"), Channel(events_connection, "events"),
                           display_lock, recording_lock)
    code = 1
    try:
        code = host.serve()
    except BaseException:
        logger.exception("the acquisition host failed")
    finally:
        logger.info("the acquisition process ends with code %s", code)
        diagnostics.disarm_stall_dump()
        deferred_log.drain()
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
    os._exit(code)


__all__ = ["AcquisitionHost", "HostSpec", "STOP_TIMEOUT_S", "build_backend", "run_host"]
