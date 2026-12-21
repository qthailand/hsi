"""Qt adapter for an acquisition *process*: the same signals as :class:`~modules.acquisition.thread.CameraPreviewThread`
(Phase 2B.2).

``AcquisitionProxy`` owns an :class:`~modules.acquisition.host_process.AcquisitionProcess` and turns what comes from
it into the signals a ``CameraPreviewThread`` emits, so a window connects to either the same way:

* **display frames** are *pulled*: the process only says "a newer frame is in the ring"; when the GUI thread is ready
  it reads the newest one from the shared ring and emits ``frame_ready`` (then rests as long as handling took, like
  the thread's mailbox: a slow GUI shows fewer frames, never a queue). Frames are never repeated and never queued;
* every other engine callback arrives as a plain event or a blob (decoded packets) and becomes its signal, queued to
  the GUI thread by Qt;
* the process dying is reported as ``error`` (with its reason).

Only what 2B.2 bridges exists: the display and sink signals and ``request_params`` / ``request_bin`` /
``request_snapshot`` / ``request_frame_stages``; the rest of the engine API (wavelength, smile, recording...) follows in
2B.3 / 2B.4. ``wavelength_applied`` / ``wavelength_failed`` carry calibration objects and are not emitted yet.

Threading:
    Create on the GUI thread. ``launch``/``start``/``stop``/``shutdown`` block (a process start takes seconds on a cold
    start); call them from the GUI thread only where that is acceptable (application start-up and shutdown).
"""
from __future__ import annotations

import logging
import math
import threading
import time

from PyQt5.QtCore import QObject, Qt, QTimer, pyqtSignal

from . import ipc
from .engine import MIN_FRAME_INTERVAL
from .host import HostSpec
from .host_process import AcquisitionProcess, HostDied
from .thread import MAX_GUI_DUTY

logger = logging.getLogger(__name__)

#: forwarded callback name -> the signal that carries it
_SIGNALS = {
    "saturation_ceiling": "saturation_ceiling_ready", "correction_status": "correction_status",
    "sharpness": "sharpness_ready", "snapshot": "snapshot_ready", "frame_stages": "frame_stages_ready",
    "bin_applied": "bin_applied", "bin_failed": "bin_failed", "params_applied": "params_applied",
    "params_failed": "params_failed", "target_temperature_applied": "target_temperature_applied",
    "target_temperature_failed": "target_temperature_failed", "frame_rate": "frame_rate_ready",
    "wavelength_range_applied": "wavelength_range_applied", "wavelength_range_failed": "wavelength_range_failed",
}


class AcquisitionProxy(QObject):
    """See the module docstring. Signals have the names and arguments of ``CameraPreviewThread``'s."""

    frame_ready = pyqtSignal(object, float, float)
    saturation_ceiling_ready = pyqtSignal(object)
    correction_status = pyqtSignal(object)
    sharpness_ready = pyqtSignal(float)
    snapshot_ready = pyqtSignal(object)
    frame_stages_ready = pyqtSignal(object)
    error = pyqtSignal(str)
    bin_applied = pyqtSignal(int)
    bin_failed = pyqtSignal(int, str)
    params_applied = pyqtSignal()
    params_failed = pyqtSignal(str)
    target_temperature_applied = pyqtSignal(float)
    target_temperature_failed = pyqtSignal(str)
    frame_rate_ready = pyqtSignal(float)
    wavelength_range_applied = pyqtSignal(object)
    wavelength_range_failed = pyqtSignal(object, str)
    _display_frame_available = pyqtSignal()       # reader thread -> GUI wake-up; at most one is queued

    def __init__(self, spec: HostSpec | None = None, parent=None, **process_options):
        super().__init__(parent)
        self.spec = spec if spec is not None else HostSpec()
        self._options = process_options
        self.process: AcquisitionProcess | None = None
        self._display_lock = threading.Lock()
        self._display_wake_pending = False
        self._display_resting = False
        self._display_started = 0.0
        self.frames_delivered = 0
        self._display_stopped = False
        self._display_settle_timer = QTimer(self)
        self._display_settle_timer.setSingleShot(True)
        self._display_settle_timer.setInterval(0)
        self._display_settle_timer.timeout.connect(self._rest_after_display)
        self._display_rest_timer = QTimer(self)
        self._display_rest_timer.setSingleShot(True)
        self._display_rest_timer.timeout.connect(self._end_display_rest)
        self._display_frame_available.connect(self._deliver_display_frame, type=Qt.QueuedConnection)

    # ── life ─────────────────────────────────────────────────

    def launch(self, timeout: float | None = None) -> "AcquisitionProxy":
        """Start the acquisition process (blocks until it says ready). A proxy can be launched again after it ended."""
        if self.process is not None and self.process.state not in ("closed", "dead"):
            return self
        if self.process is not None:
            self.process.shutdown(0.0)               # a dead one: release its shared memory before a new one starts
        self.process = AcquisitionProcess(self.spec, **self._options)
        self.process.add_listener(self._on_event)
        self.process.add_sink_listener(self._on_sink)
        self.process.launch(timeout)
        return self

    def start(self, priority=None) -> None:
        """Launch the process if needed and start the engine (the camera opens on the process's worker)."""
        self.launch()
        self._display_stopped = False
        reply = self.process.start_engine()
        if not reply.data.get("ok"):
            self.error.emit(str(reply.data.get("error", "the engine did not start")))

    def stop(self, timeout_ms: int = 15000) -> bool:
        """Stop the engine and wait for it (the process stays up). An undelivered display frame is dropped."""
        ok = True
        if self.process is not None and self.process.alive:
            try:
                ok = bool(self.process.stop_engine(timeout_ms / 1000.0).data.get("ok"))
            except (HostDied, TimeoutError) as exc:
                logger.error("stop: %s", exc)
                ok = False
        self._display_settle_timer.stop()
        self._display_rest_timer.stop()
        with self._display_lock:
            self._display_wake_pending = False
        self._display_resting = False
        self._display_stopped = True
        return ok

    def shutdown(self, timeout: float = 10.0) -> int | None:
        """End the process (ask, wait, terminate, kill) and let go of its shared memory."""
        self.stop(int(timeout * 1000))
        return self.process.shutdown(timeout) if self.process is not None else None

    def isRunning(self) -> bool:
        """True while the engine runs (as of the process's last heartbeat)."""
        return (self.process is not None and self.process.alive
                and self.process.last_heartbeat.get("state") == "running")

    # ── requests (a subset of the engine API; the rest in 2B.3 / 2B.4) ────

    def request_params(self, gain: int, exposure_ms: float) -> None:
        """Ask for gain / exposure (answered by ``params_applied`` / ``params_failed``)."""
        self._request("request_params", int(gain), float(exposure_ms))

    def request_bin(self, bin_value: int) -> None:
        """Ask for a hardware bin (answered by ``bin_applied`` / ``bin_failed``)."""
        self._request("request_bin", int(bin_value))

    def request_snapshot(self, request_id: int) -> None:
        """Ask for one oriented frame (answered by ``snapshot_ready``)."""
        self._request("request_snapshot", int(request_id))

    def request_frame_stages(self, stages) -> None:
        """Ask for processing stages of the next frame (answered by ``frame_stages_ready``)."""
        self._request("request_frame_stages", [str(s) for s in stages])

    def _request(self, name: str, *args) -> None:
        try:
            self.process.request(name, *args)
        except (HostDied, RuntimeError, AttributeError) as exc:
            self.error.emit(f"{name}: {exc}")

    # ── from the process (reader thread) ─────────────────────

    def _on_event(self, message) -> None:
        if message.type in (ipc.DISPLAY_READY, ipc.DISPLAY_ATTACHED):      # (attached: a notice that came first found no reader)
            with self._display_lock:
                wake = not self._display_wake_pending
                self._display_wake_pending = True
            if wake:
                self._display_frame_available.emit()
        elif message.type == ipc.ERROR:
            self.error.emit(str(message.data.get("message", "error")))

    def _on_sink(self, name: str, args: tuple) -> None:
        signal = _SIGNALS.get(name)
        if signal is None:
            logger.debug("no signal for %s", name)
            return
        getattr(self, signal).emit(*args)

    # ── display frame: pulled by the GUI thread ──────────────

    def _deliver_display_frame(self) -> None:
        """GUI thread: read the newest frame from the ring, emit ``frame_ready``, then rest (see ``MAX_GUI_DUTY``)."""
        if self._display_resting or self._display_stopped:
            return                                    # _end_display_rest delivers the newest frame
        with self._display_lock:
            self._display_wake_pending = False
        frame = self.process.read_display() if self.process is not None else None
        if frame is None:
            return
        self._display_resting = True
        self._display_started = time.perf_counter()
        self.frames_delivered += 1
        try:
            self.frame_ready.emit(frame.image, frame.fps, frame.timestamp)
        finally:
            self._display_settle_timer.start()

    def _rest_after_display(self) -> None:
        busy = time.perf_counter() - self._display_started
        rest = max(MIN_FRAME_INTERVAL - busy, busy * (1.0 - MAX_GUI_DUTY) / MAX_GUI_DUTY)
        self._display_rest_timer.start(max(0, math.ceil(rest * 1000.0)))

    def _end_display_rest(self) -> None:
        self._display_resting = False
        self._deliver_display_frame()


__all__ = ["AcquisitionProxy"]
