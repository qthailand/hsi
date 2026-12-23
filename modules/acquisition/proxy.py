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
ends, and the process dying is an ``error`` plus ``finished``.

2B.4 adds what a scan needs: the recording (:mod:`modules.acquisition.recording_proxy`: ``prepare_recording``,
``set_recording``, ``take_recorded_*``, ``live_recorded_frames`` ... over shared memory the process creates), dark capture
mode, the saturation measurement's raw tap, wavelength calibration profiles and Smile models as data, and the readers of the
scan (line rate, memory report, saturation cost). The lookups thread mode passes as callables (``set_wavelength_lookup``
...) are not needed: the process reads the same calibration files itself (:mod:`modules.acquisition.process_lookups`).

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
from .recording_proxy import RecordingClient
from .recording_wire import profile_to_dict, summary_matches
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
    wavelength_applied = pyqtSignal(object)           # the profile object that was sent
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
        self.recording = RecordingClient(self)
        self._profiles_sent: list = []                # wavelength profiles sent, to answer applied / failed with the object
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
        self.recording.stop_all_taps()
        self.stop(int(timeout * 1000))
        code = self.process.shutdown(timeout) if self.process is not None else None
        self.recording.close()
        return code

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
            if self.process is not None and self.process.state == "dead":
                logger.debug("%s not sent: the acquisition process is gone (%s)", name, exc)   # its death was reported once
                return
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

    # ── the recording (2B.4): see recording_proxy ──────────────

    @property
    def recorder(self):
        """What the controller reads of the recorder after a scan (``last_trim``, ``factor_error`` ...)."""
        return self.recording.recorder

    def line_rate_info(self) -> dict:
        """The line rate the frames of the last recording reached."""
        return self.recording.line_rate_info()

    def memory_report(self) -> dict:
        """The figures of the ``Scan memory`` line of the last recording."""
        return self.recording.memory_report()

    def saturation_scan_info(self) -> dict:
        """Cost and counts of the last recording's saturation tracking."""
        return self.recording.saturation_scan_info()

    def recorded_count(self) -> int:
        """Frames recorded so far."""
        return self.recording.recorded_count()

    def recording_layout(self):
        """What a recording of the current frames needs (``None`` before the first frame)."""
        layout = self._status().get("record_layout")
        if not layout:
            return None
        return {key: (tuple(value) if isinstance(value, list) else value) for key, value in layout.items()}

    def frame_rate_estimate(self):
        """``(hz, source)`` the camera reports or the process measured; ``(None, None)`` when unknown."""
        value = self._status().get("rate_estimate")
        return (value[0], value[1]) if value else (None, None)

    def recording_stop_reason(self):
        """Why the recording stopped itself (the storage was full), or ``None``."""
        return self.recording.stop_reason

    def memory_preparation(self, plan):
        """A ``MemoryPreparation`` that reserves ``plan`` in the acquisition process (same signals)."""
        return self.recording.preparation(plan)

    def held_bytes(self, kind: str | None = None) -> int:
        """Bytes of the process's shared memory this process still maps (``record`` / ``raw``), for the capacity check."""
        return self.recording.held.get(kind)

    def prepare_recording(self, storage) -> None:
        """The storage is with the recorder in the process; ``None`` releases storage that was never armed."""
        self.recording.prepare_recording(storage)

    def set_recording(self, active: bool, start_ns=None, factors=None) -> None:
        """Arm or disarm the recording (a failure is an ``error`` signal)."""
        self.recording.set_recording(active, start_ns, factors)

    def live_recorded_frames(self) -> list:
        """The list of this scan's frames so far, extended by :meth:`recorded_count`."""
        return self.recording.live_frames()

    def take_recorded_frames(self, motion_start_ns=None, motion_end_ns=None, reference_ns=None) -> list:
        """Disarm, trim to the motion window and hand over the kept frames (read-only views of shared memory)."""
        return self.recording.take_frames(motion_start_ns, motion_end_ns, reference_ns)

    def take_recorded_saturation(self) -> list:
        """The saturation record of each frame :meth:`take_recorded_frames` returned."""
        return self.recording.take_saturation()

    def take_recorded_raw_counts(self) -> list:
        """The basic detection of each frame :meth:`take_recorded_frames` returned."""
        return self.recording.take_raw_counts()

    def take_recorded_raw(self) -> list:
        """The raw frames Keep Spectrogram kept."""
        return self.recording.take_raw()

    def start_raw_tap(self, count: int, target=None, skip: int = 0):
        """The next ``count`` raw frames read with ``target`` ``(bin, gain, exposure_ms)``, copied by the process."""
        return self.recording.start_tap(count, target, skip)

    def stop_raw_tap(self, tap=None) -> None:
        """Stop a raw tap (the frames it has come back)."""
        self.recording.stop_tap(tap)

    def set_scanning(self, active: bool) -> None:
        """Tell the engine a scan is running (it refuses calibration and range changes meanwhile)."""
        self._request("set_scanning", bool(active))

    def set_keep_spectrogram(self, enabled: bool) -> None:
        """Also record the raw frame of every recorded frame."""
        self._request("set_keep_spectrogram", bool(enabled))

    def set_dark_capture_mode(self, active: bool) -> None:
        """While true the frames come raw (no corrections), for a dark capture."""
        self._request("set_dark_capture_mode", bool(active))

    def reload_saturation_profile(self) -> None:
        """Read the saturation level again from the next frame."""
        self._request("reload_saturation_profile")

    def latest_saturation(self):
        """Per-frame saturation mailbox (a mailbox of the process: not carried; ``None``)."""
        return None

    def latest_raw_saturation(self):
        """The Clipped tile's mailbox as of the last status (about twice a second)."""
        data = self._status().get("raw_saturation")
        if not data:
            return None
        from .saturation_tracking import RawSaturationStats
        try:
            return RawSaturationStats(**data)
        except TypeError:
            return None

    def saturation_live_info(self) -> dict:
        """Cost of the saturation tracking over the last seconds, as of the last status."""
        return dict(self._status().get("saturation_live") or {})

    # ── calibration as data (2B.4) ─────────────────────────────

    def request_wavelength(self, profile) -> None:
        """Queue a wavelength calibration (answered by ``wavelength_applied`` / ``wavelength_failed`` with ``profile`` itself).

        Raises:
            ValueError: the profile is invalid. RuntimeError: another change is pending, or the process is not reachable.
        """
        profile.validate()
        self._profiles_sent = (self._profiles_sent + [profile])[-8:]     # before the call: the answer can overtake it
        try:
            reply = self.process.call(ipc.WAVELENGTH, 5.0, action="apply", profile=profile_to_dict(profile))
        except (HostDied, TimeoutError, AttributeError) as exc:
            self._drop_sent(profile)
            raise RuntimeError(f"the acquisition process did not take the calibration: {exc}") from exc
        if not reply.data.get("ok", True):
            self._drop_sent(profile)
            raise RuntimeError(str(reply.data.get("error", "the calibration was refused")))

    def _drop_sent(self, profile) -> None:
        self._profiles_sent = [p for p in self._profiles_sent if p is not profile]

    def record_wavelength_file(self, profile, path) -> None:
        """The profile in use was stored as ``path``: the cubes name that file from now on."""
        try:
            self.process.call(ipc.WAVELENGTH, 5.0, action="record_file", profile=profile_to_dict(profile), path=str(path))
        except (HostDied, TimeoutError, AttributeError, RuntimeError) as exc:
            logger.error("the stored wavelength file could not be recorded in the process: %s", exc)

    def request_smile_model(self, path) -> None:
        """Queue loading a Smile model file (the process reads it from its own path)."""
        self._request("request_smile_model", str(path))

    def request_resolution_reload(self) -> None:
        """Read the stored FWHM again."""
        self._request("request_resolution_reload")

    def set_smile_setting_check(self, check) -> None:
        """Not needed: the process checks Smile models against its own camera setting."""

    def set_wavelength_lookup(self, lookup) -> None:
        """Not needed: the process reads the stored wavelength calibration itself."""

    def set_resolution_lookup(self, lookup) -> None:
        """Not needed: the process reads the stored FWHM itself."""

    # ── from the process (reader thread) ─────────────────────

    def _on_event(self, message) -> None:
        if message.type.startswith("rec_"):
            self.recording.on_event(message)
        elif message.type in (ipc.DISPLAY_READY, ipc.DISPLAY_ATTACHED):      # (attached: a notice that came first found no reader)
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
        """Mirror the calibration the engine changed into the GUI's config; the engine ended by itself (a fatal camera
        error): that is the thread's ``finished``."""
        base = status.get("wavelength_base")
        config = self.spec.config
        if base and config is not None and len(base) == 2:
            try:
                config.m, config.c = float(base[0]), float(base[1])
            except (TypeError, ValueError, AttributeError):
                logger.debug("wavelength_base not applied", exc_info=True)
        if self._engine_running and not self._stopping and status.get("engine_state") in ("failed", "idle"):
            self._engine_running = False
            self.finished.emit()

    def _on_sink(self, name: str, args: tuple) -> None:
        if name == "json":
            self.recording.on_json(*args)
            return
        if name == "raw_tap":
            self.recording.on_tap(*args)
            return
        if name in ("wavelength_applied", "wavelength_failed"):
            profile = next((p for p in reversed(self._profiles_sent) if summary_matches(args[0], p)), None)
            if profile is not None:
                getattr(self, name).emit(profile, *args[1:])
            else:
                logger.warning("%s for a calibration this window did not send (%s)", name, args[0])
            return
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
