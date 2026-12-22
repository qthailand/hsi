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

2B.3 makes it a drop-in for the preview part of ``CameraPreviewThread`` as ``ScanController`` uses it: the camera is
connected in the process (:meth:`connect_camera`; :attr:`backend` is the :class:`BackendProxy` that stands in for the
camera in the GUI), the engine's setters are commands, its readers (``saturation_tracking``, ``wavelength_range``,
``binner_lambda_out``, ``correction_info()`` ...) come from the process's status, ``finished`` is emitted when the engine
ends, and the process dying is an ``error`` plus ``finished``. What belongs to recording, dark capture and calibration
files (``prepare_recording``, ``set_recording``, ``take_recorded_*``, ``set_scanning``, ``request_wavelength`` ...) raises
:class:`ProcessModeUnavailable` (2B.4) - except the calls ``cleanup`` makes to release them, which are no-ops. The lookups
the thread mode passes as callables (``set_wavelength_lookup`` ...) are accepted and have no effect in the process yet;
``wavelength_applied`` / ``wavelength_failed`` carry calibration objects and are not emitted.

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
from .backend_proxy import BackendProxy, ProcessModeUnavailable
from .camera_status import lambda_axis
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
    wavelength_applied = pyqtSignal(object)           # (never emitted yet: calibration objects do not cross the pipe)
    wavelength_failed = pyqtSignal(object, str)
    saturation_ready = pyqtSignal(object)             # (reserved, as on the thread)
    finished = pyqtSignal()                           # the engine ended (stop, fatal error, or the process died)
    _display_frame_available = pyqtSignal()       # reader thread -> GUI wake-up; at most one is queued

    def __init__(self, spec: HostSpec | None = None, parent=None, **process_options):
        super().__init__(parent)
        self.spec = spec if spec is not None else HostSpec()
        self._options = process_options
        self.process: AcquisitionProcess | None = None
        self.backend: BackendProxy | None = None
        self._engine_running = False
        self._stopping = False
        self._mirror: dict = {}                       # settings sent, until the process's status says them back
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
        self.process.add_status_listener(self._on_status)
        self.backend = BackendProxy(self.process)
        self._engine_running = False
        self.process.launch(timeout)
        return self

    def _replay_settings(self) -> None:
        """A new engine (after a disconnect or a new process) starts from defaults: send what the GUI had chosen."""
        if "raw_inverted" in self._mirror:
            self.set_raw_inverted(self._mirror["raw_inverted"])
        if "geometry" in self._mirror:
            self.set_geometry(*self._mirror["geometry"])
        if "saturation_tracking" in self._mirror:
            self.set_saturation_tracking(self._mirror["saturation_tracking"])
        if "wavelength_range" in self._mirror:
            self.set_wavelength_range(self._mirror["wavelength_range"])

    def connect_camera(self) -> BackendProxy:
        """Launch the process if needed and connect the camera in it; returns the :class:`BackendProxy` that stands in
        for the camera in this process.

        Raises:
            RuntimeError: the camera could not be opened (the reason the process gives).
        """
        self.launch()
        fresh = self.process.descriptor is None
        self.backend.open()
        if fresh:
            self._replay_settings()
        return self.backend

    def disconnect_camera(self) -> None:
        """Stop the engine and close the camera in the process (the process stays up)."""
        if self.process is not None and self.process.alive:
            self._stopping = True
            self._stop_display()
            self.backend.close()
            self._set_engine_running(False)

    def reconnect_camera(self) -> BackendProxy:
        """Close and open the camera again (after the camera was lost or unplugged). The engine is left stopped:
        ``start()`` it. When the process itself is gone a new one is launched.

        Raises:
            RuntimeError: the camera could not be opened.
        """
        if self.process is not None and self.process.alive:
            try:
                self.disconnect_camera()
            except (RuntimeError, TimeoutError, HostDied) as exc:
                # a stuck engine or a refused disconnect: the process is replaced (its camera handle goes with it)
                logger.error("disconnect failed (%s): the acquisition process is replaced", exc)
                self.process.shutdown(3.0)
        return self.connect_camera()

    def start(self, priority=None) -> None:
        """Connect the camera if needed and start the engine."""
        self._display_stopped = False
        self._stopping = False
        try:
            self.connect_camera()
            reply = self.process.start_engine()
        except (RuntimeError, HostDied, TimeoutError) as exc:
            self.error.emit(str(exc))
            self.finished.emit()
            return
        if not reply.data.get("ok"):
            self.error.emit(str(reply.data.get("error", "the engine did not start")))
            self.finished.emit()
            return
        self._set_engine_running(True)

    def stop(self, timeout_ms: int = 15000) -> bool:
        """Stop the engine and wait for it (the process stays up). An undelivered display frame is dropped."""
        self._stopping = True                        # (the end that follows is asked for: no ``finished``)
        ok = True
        if self.process is not None and self.process.alive:
            try:
                ok = bool(self.process.stop_engine(timeout_ms / 1000.0).data.get("ok"))
            except (HostDied, TimeoutError) as exc:
                logger.error("stop: %s", exc)
                ok = False
        self._stop_display()
        self._set_engine_running(False)
        return ok

    def _stop_display(self) -> None:
        self._display_settle_timer.stop()
        self._display_rest_timer.stop()
        with self._display_lock:
            self._display_wake_pending = False
        self._display_resting = False
        self._display_stopped = True

    def shutdown(self, timeout: float = 10.0) -> int | None:
        """End the process (ask, wait, terminate, kill) and let go of its shared memory."""
        self.stop(int(timeout * 1000))
        return self.process.shutdown(timeout) if self.process is not None else None

    def isRunning(self) -> bool:
        """True while the engine runs."""
        return self._engine_running and self.process is not None and self.process.alive

    def _set_engine_running(self, running: bool) -> None:
        self._engine_running = running

    # ── settings sent to the process (the thread's setters) ──────

    def request_params(self, gain: int, exposure_ms: float) -> None:
        """Ask for gain / exposure (answered by ``params_applied`` / ``params_failed``)."""
        self._request("request_params", int(gain), float(exposure_ms))

    def request_bin(self, bin_value: int) -> None:
        """Ask for a hardware bin (answered by ``bin_applied`` / ``bin_failed``)."""
        self._request("request_bin", int(bin_value))

    def request_target_temperature(self, temp_c: float) -> None:
        """Ask for a cooler target (answered by ``target_temperature_applied`` / ``_failed``)."""
        self._request("request_target_temperature", float(temp_c))

    def request_snapshot(self, request_id: int) -> None:
        """Ask for one oriented frame (answered by ``snapshot_ready``)."""
        self._request("request_snapshot", int(request_id))

    def request_frame_stages(self, stages) -> None:
        """Ask for processing stages of the next frame (answered by ``frame_stages_ready``)."""
        self._request("request_frame_stages", [str(s) for s in stages])

    def set_wavelength_range(self, wavelength_range) -> None:
        """Set the wavelength range ``(lo, hi)`` nm or ``None`` for the full grid (applied from the first frame)."""
        self._mirror["wavelength_range"] = None if wavelength_range is None else tuple(float(v) for v in wavelength_range)
        self._request("set_wavelength_range", None if wavelength_range is None else [float(v) for v in wavelength_range])

    def request_wavelength_range(self, wavelength_range) -> None:
        """Ask for a new range (answered by ``wavelength_range_applied`` / ``_failed``)."""
        self._mirror["wavelength_range"] = None if wavelength_range is None else tuple(float(v) for v in wavelength_range)
        self._request("request_wavelength_range", None if wavelength_range is None else [float(v) for v in wavelength_range])

    def set_geometry(self, smile: bool = True, keystone: bool = True) -> None:
        """Choose which geometry corrections the engine applies."""
        self._mirror["geometry"] = (bool(smile), bool(keystone))
        self._request("set_geometry", bool(smile), bool(keystone))

    def set_raw_inverted(self, inverted: bool) -> None:
        """Flip the frames' orientation."""
        self._mirror["raw_inverted"] = bool(inverted)
        self._request("set_raw_inverted", bool(inverted))

    def set_saturation_tracking(self, enabled: bool) -> None:
        """Turn the saturation tracking on or off."""
        self._mirror["saturation_tracking"] = bool(enabled)
        self._request("set_saturation_tracking", bool(enabled))

    def reset_saturation_peak(self) -> None:
        """Start the peak clipped share again."""
        self._request("reset_saturation_peak")

    def _request(self, name: str, *args) -> None:
        try:
            self.process.request(name, *args)
        except (HostDied, RuntimeError, AttributeError) as exc:
            self.error.emit(f"{name}: {exc}")

    # ── what the thread's readers return, from the process's status ──────

    def _status(self) -> dict:
        return self.process.status if self.process is not None else {}

    @property
    def saturation_tracking(self) -> bool:
        """Whether the saturation tracking is on (the last choice until the process reports it)."""
        value = self._status().get("saturation_tracking")
        return bool(self._mirror.get("saturation_tracking", False)) if value is None else bool(value)

    @property
    def wavelength_range(self):
        """The wavelength range in use, ``(lo, hi)`` or ``None``."""
        status = self._status()
        if "wavelength_range" in status:
            return tuple(status["wavelength_range"])
        return self._mirror.get("wavelength_range")

    @property
    def wavelength_range_pending(self) -> bool:
        """A range change waits for the engine."""
        return bool(self._status().get("range_pending", False))

    @property
    def params_pending(self) -> bool:
        """Gain / exposure wait for the engine."""
        return bool(self._status().get("params_pending", False))

    @property
    def bin_pending(self) -> bool:
        """A bin change waits for the engine."""
        return bool(self._status().get("bin_pending", False))

    def geometry(self) -> tuple:
        """``(smile, keystone)`` corrections in use."""
        value = self._status().get("geometry")
        return tuple(value) if value is not None else self._mirror.get("geometry", (True, True))

    @property
    def binner_lambda_out(self):
        """Centre wavelengths (nm) of the output bins, or ``None`` before the first frame."""
        return lambda_axis(self._status().get("lambda_out"))

    @property
    def binner_n_bins(self) -> int:
        """Number of output wavelength bins (0 before the first frame)."""
        triple = self._status().get("lambda_out")
        return int(triple[2]) if triple else 0

    def correction_info(self) -> dict:
        """Corrections applied to the last processed frame (see ``AcquisitionEngine.correction_info``)."""
        return dict(self._status().get("correction") or {})

    def binning_info(self) -> dict:
        """Bin width in use and where it comes from."""
        return dict(self._status().get("binning") or {})

    def calibration_provenance(self) -> dict:
        """Where the wavelength axis came from and the calibration warnings."""
        return dict(self._status().get("provenance") or {})

    def wavelength_range_metadata(self) -> dict:
        """Scan provenance of the range."""
        return dict(self._status().get("range_metadata") or {})

    def line_rate_info(self) -> dict:
        """The line rate of the last recording (nothing is recorded in the process yet: empty)."""
        return {}

    def recorded_count(self) -> int:
        """Frames recorded (none yet in process mode)."""
        return 0

    def latest_saturation(self):
        """Per-frame saturation mailbox (not carried yet: ``None``)."""
        return None

    latest_raw_saturation = latest_saturation

    def saturation_live_info(self) -> dict:
        """Cost of the saturation tracking (not carried yet: empty)."""
        return {}

    saturation_scan_info = saturation_live_info

    # ── what the process does not do yet (2B.4): refused, or ignored where cleanup calls it ──────

    def _unavailable(self, what: str):
        raise ProcessModeUnavailable(f"{what} is not available in process mode yet (recording and calibration files: Phase 2B.4)")

    def prepare_recording(self, storage) -> None:
        """Releasing (``None``) is a no-op; preparing storage is refused."""
        if storage is not None:
            self._unavailable("recording")

    def set_recording(self, *args, **kwargs):
        """Refused."""
        self._unavailable("recording")

    take_recorded_frames = take_recorded_raw = take_recorded_saturation = take_recorded_raw_counts = live_recorded_frames = set_recording

    def set_scanning(self, active: bool) -> None:
        """Refused for ``True``; ``False`` is a no-op."""
        if active:
            self._unavailable("scanning")

    def set_keep_spectrogram(self, enabled: bool) -> None:
        """Refused for ``True``; ``False`` is a no-op."""
        if enabled:
            self._unavailable("keeping a spectrogram")

    def set_dark_capture_mode(self, active: bool) -> None:
        """Refused for ``True``; ``False`` is a no-op."""
        if active:
            self._unavailable("dark capture")

    def request_wavelength(self, profile):
        """Refused."""
        self._unavailable("applying a wavelength calibration")

    def record_wavelength_file(self, profile, path):
        """Refused."""
        self._unavailable("recording a wavelength calibration file")

    def request_smile_model(self, path):
        """Refused."""
        self._unavailable("loading a Smile model")

    def request_resolution_reload(self):
        """Refused."""
        self._unavailable("reloading the spectral resolution")

    def set_smile_setting_check(self, check) -> None:
        """Accepted and ignored: the check is a GUI-side callable, which cannot run in the process (2B.4)."""
        self._ignored_callable("set_smile_setting_check")

    def set_wavelength_lookup(self, lookup) -> None:
        """Accepted and ignored (see :meth:`set_smile_setting_check`)."""
        self._ignored_callable("set_wavelength_lookup")

    def set_resolution_lookup(self, lookup) -> None:
        """Accepted and ignored (see :meth:`set_smile_setting_check`)."""
        self._ignored_callable("set_resolution_lookup")

    def _ignored_callable(self, name: str) -> None:
        if name not in self._mirror.setdefault("ignored", set()):
            self._mirror["ignored"].add(name)
            logger.warning("%s ignored: a GUI callable cannot run in the acquisition process yet (2B.4)", name)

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
            if message.data.get("kind") == "host_died" and self._engine_running:
                self._engine_running = False
                self.finished.emit()                 # the process was the thread: its end is the thread's end

    def _on_status(self, status: dict) -> None:
        """The engine ended by itself (a fatal camera error): that is the thread's ``finished``."""
        if self._engine_running and not self._stopping and status.get("engine_state") in ("failed", "idle"):
            self._engine_running = False
            self.finished.emit()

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
