# controllers/scan_controller.py
"""Scan controller — Orin-compatible, binning in worker thread.

Pipeline:
    Worker:  backend.read_frame() → orient → LambdaBin → emit(30fps)
    GUI:     display + spectrum + histogram + record (append only)

Dark capture:
    Worker:  backend.read_frame_raw() → emit(raw, no bin) — dark_capture_mode
    GUI:     add to dark library at raw resolution, with the last sensor temperature

Temperature:
    The sensor temperature is polled every ``_temp_interval`` s on the GUI thread. In preview
    the dark nearest that temperature is selected (and switched when another file becomes
    nearer); during a scan the dark stays fixed and the readings go into the scan metadata.
    Cameras with a settable target (TEC) get the configured target at start.

Settings:
    With ``persist_settings`` (set only by ``main.py``), the user's edits of gain, exposure,
    bin, target temperature and the stage scan values are written back to
    ``camera.json``/``scan.json`` (debounced) so the next start uses them. Start-up values
    are never written: the camera may have clamped them (e.g. a fake camera in tests).
    A wavelength range the user set (and the worker applied) is written to this camera
    backend's entry of ``processing.json`` ``wavelength_range_nm``.

Wavelength range:
    The worker bins (and records) only the bins inside the range; changes are applied at a
    frame boundary in preview, refused during a scan (the control is locked), and Start Scan
    waits for a change still being applied (the user presses Start again).
"""

from __future__ import annotations

import datetime
import logging
import os
import time
import gc

import numpy as np
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QMessageBox

from modules.acquisition import ScanSession, build_raw_metadata
from modules.acquisition import frame_store, memory_guard
from modules.acquisition.frame_sequence import FrameSequence
from modules.acquisition.thread import MemoryPreparation
from modules.dark import DarkFrameLibrary, select_dark, valid_temperature
from modules.stage import StageThread

from config import PROJECT_ROOT, AppConfig, calibration_store
from modules.contracts import CameraProfile, CameraSetting, sdk_pixel_pitch_um
from modules.spectral_processing.wavelength import spectrum_from_corrected_row
from modules.cube_io import create_pushbroom_cube_from_corrected
from modules.smile import SmileCorrector
from modules.reference_roi import select_rgb, compose_preview

HISTOGRAM_UPDATE_INTERVAL_SEC = 0.25
SETTINGS_SAVE_DELAY_MS = 1000       # write camera/stage settings once edits pause this long
#: scan.json keys of ``ScanWindow.stage_spins()``, in the same order.
STAGE_SETTING_KEYS = ("rotation_speed_dps", "rotation_degree", "linear_distance_mm", "linear_speed_um_s",
                      "free_duration_s")
#: processing.json key of the per-backend wavelength range.
RANGE_SETTING_KEY = "wavelength_range_nm"
#: Saved settings of the processing section (processing.json) the window edits.
PROCESSING_SETTING_KEYS = ("saturation_tracking",)
#: Seconds between two updates of the saturation-cost label.
SATURATION_COST_INTERVAL_S = 1.0

logger = logging.getLogger(__name__)

#: A dark captured further than this (°C) from the sensor's current temperature is flagged.
DARK_TEMPERATURE_WARN_C = 5.0


def _env_enabled(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", "disable", "disabled"}


#: ``flatfield_mode`` header value of a scan flat-fielded while recorded (no reflectance).
FLATFIELD_FRAME_MODE = "frame by frame (counts evened along the slit, no reflectance)"


class FlatFieldFrame:
    """A flat-field profile multiplied into every recorded frame as ``1 / profile`` (counts evened
    along the slit; ``counts_from_reflectance`` rebuilds the counts exactly)."""

    kind = "flatfield"

    def __init__(self, profile, factors):
        self.profile = profile                     # modules.flatfield.FlatFieldProfile
        factors = np.array(factors, dtype=np.float32, order="C")
        factors.setflags(write=False)
        self.factors = factors


def acquisition_mode(config=None) -> str:
    """``"thread"`` (default: the camera and engine run in this process) or ``"process"`` (in a separate acquisition
    process, Phase 2B): ``HSI_ACQUISITION_MODE``, else ``acquisition_mode`` of ``config`` (``config/camera.json``).
    Another value is logged and passed over."""
    for source, value in (("HSI_ACQUISITION_MODE", os.getenv("HSI_ACQUISITION_MODE")),
                          ("acquisition_mode in config/camera.json", getattr(config, "acquisition_mode", None))):
        mode = str(value or "").strip().lower()
        if mode in ("thread", "process"):
            return mode
        if mode:
            logger.warning("%s is %r; it must be 'thread' or 'process'", source, value)
    return "thread"


def _storage_mode(controller) -> str:
    """The ``record_storage`` setting of ``controller`` (``"dynamic"`` without a config). In process mode always
    ``"preallocated"``: the frames go through shared memory, there is no dynamic recording across processes."""
    if getattr(controller, "process_mode", False):
        return "preallocated"
    return str(getattr(getattr(controller, "config", None), "record_storage", "dynamic") or "dynamic")


def _memory_metadata(report: dict) -> dict:
    """Spectrogram-metadata keys of a recording's ``Scan memory`` figures (absent ones left out)."""
    if not report:
        return {}
    meta = {"record_storage": report.get("storage")}
    if report.get("storage") == "preallocated":
        meta.update(record_reserved_bytes=report.get("reserved_bytes"), record_lock_status=report.get("lock_status"),
                    record_locked_bytes=report.get("locked_bytes"), record_late_frames=report.get("late_frames"),
                    record_slot_policy=report.get("slot_policy"), record_stop_reason=report.get("stop_reason"))
    latency = report.get("recorder_us") or {}
    if latency:
        meta.update(recorder_p99_us=round(latency["p99"], 1), recorder_max_us=round(latency["max"], 1))
    counters = report.get("counters") or {}
    for key in ("major_faults", "swap_in", "swap_out"):
        if key in counters:
            meta[f"record_{key}"] = counters[key]
    return {k: v for k, v in meta.items() if v is not None}


class ScanController:
    """Glue between the scan window, the camera/stage and the GUI-free scan session.

    The controller owns *no* acquisition or scan logic of its own: frames are processed by
    ``modules.acquisition`` (:class:`CameraPreviewThread`), the scan state machine and
    recording hand-over live in :class:`ScanSession`, dark selection in
    :func:`modules.dark.select_dark`. What remains here is wiring: widgets <-> worker <->
    stage, plus the live-view throttling that only makes sense with a GUI.
    """

    PREVIEW = ScanSession.PREVIEW
    SCANNING = ScanSession.SCANNING
    ERROR = ScanSession.ERROR

    # Defaults for controllers built without __init__ (tests drive single slots).
    _settings_timer = None
    _dirty_settings = frozenset()       # setting keys edited since the last save
    _scan_temps = ()
    last_scan_header: dict = {}
    last_scan_saturation_ceiling = None
    last_scan_saturation = None
    _saturation_measuring = False       # a saturation-level measurement drives the camera
    _saturation_restore_problem = None  # why the camera / calibration state was not restored after one
    _saturation_dialog = None
    _saturation_cost_shown = 0.0
    _frame_calibration = None     # modules.radiometric.auto.FrameCalibration of the scan running
    dark_reference = None
    _closing = False                    # cleanup started: the worker's end is not a failure
    _last_preview_error = ""            # the worker's last error message, shown if it stops
    _scan_end_reason = ""               # why the last scan ended early; kept in "Stage returned home"
    _preparation = None                 # MemoryPreparation of the scan about to start (frame storage)
    _preparation_warnings = ()          # calibration warnings to show once that scan's stage starts
    _scan_incomplete = ""               # why the scan running stopped short (storage full); kept in its metadata
    _range_requested = None             # range last sent to the worker (or applied), (lo, hi) nm or None
    _range_applied = None               # range the worker reported in use
    _range_dirty = False                # a user edit is waiting for the worker's answer
    _range_saved = None                 # user range the worker applied, written by _save_settings
    _range_bands = ()                   # kept bins (k0, k1) or None, for the sharpness reset; () = none seen
    process_mode = False                # True when the camera and engine run in the acquisition process (see __init__)

    def __init__(self, win, config: AppConfig, persist_settings: bool = False):
        """Open the camera, wire the window and start the live preview.

        Args:
            win: The :class:`ScanWindow`.
            config: Application settings.
            persist_settings: Save the user's camera/stage edits to ``config/*.json`` (see
                ``_save_settings``). Off by default so tests and tools never write the user's files.
        """
        self.win = win
        self.viewer = win.viewer
        self.config = config
        self.session = ScanSession()
        self._camera_bin: int = 1

        self.backend = None
        self.preview_thread = None
        self.process_mode = acquisition_mode(config) == "process"
        logger.info("Acquisition mode: %s", "process" if self.process_mode else "thread")
        self.disable_camera = _env_enabled("HSI_DISABLE_CAMERA", False)
        self.disable_preview_thread = _env_enabled("HSI_DISABLE_PREVIEW_THREAD", False)

        # ── camera backend factory (config.camera_backend: poa | genicam | ximea) ──
        if self.process_mode:
            # The camera belongs to the acquisition process: the GUI holds a stand-in for it (BackendProxy) and the
            # engine's Qt face (AcquisitionProxy) - the same attributes and signals the rest of this class uses.
            from modules.acquisition import AcquisitionProxy
            from modules.acquisition.host import HostSpec
            # (``config._process_backend``: a tests/tools hook to run on a synthetic camera instead of ``camera_backend``)
            backend_spec = getattr(self.config, "_process_backend", None) or {"kind": "config"}
            self.preview_thread = AcquisitionProxy(HostSpec(config=self.config, backend=backend_spec,
                                                           store_factory="config:calibration_store"))
            try:
                self.backend = self.preview_thread.connect_camera()
            except BaseException:
                self.preview_thread.shutdown(5.0)         # no camera: do not leave an idle acquisition process behind
                raise
        else:
            from modules.camera import create_backend
            self.backend = create_backend(self.config)

            self.backend.open()

        # ── camera profile: this camera's dark / smile / wavelength folders (model + serial,
        #    known after open); the engine and the calibration windows read it from the config ──
        self.camera_profile = self._open_camera_profile()
        self.config.camera_profile = self.camera_profile
        self._migrate_camera_profile()
        self.dark_lib = self._open_dark_library()
        self.dark_reference: dict | None = None
        self._dark_path: str | None = None      # file of the active dark (to notice a nearer one)
        self._dark_provenance: dict = {}        # header keys of the active dark (file, temperature, frames)

        # ── preview thread ───────────────────────────────────────
        if not self.process_mode:
            from modules.acquisition import CameraPreviewThread

            self.preview_thread = CameraPreviewThread(self.backend, config=config,
                                                      profile=bool(getattr(config, "profile_timing", True)))
        self.preview_thread.saturation_ceiling_ready.connect(self._on_saturation_ceiling)
        self.preview_thread.frame_ready.connect(self.on_preview_frame)
        self.preview_thread.frame_stages_ready.connect(self.win.save_frame_stages)
        self.preview_thread.bin_applied.connect(self._on_bin_applied)
        self.preview_thread.bin_failed.connect(self._on_bin_failed)
        self.preview_thread.params_applied.connect(self._on_params_applied)
        self.preview_thread.params_failed.connect(self._on_params_failed)
        self.preview_thread.target_temperature_applied.connect(self._on_target_temperature_applied)
        self.preview_thread.target_temperature_failed.connect(self._on_target_temperature_failed)
        self.preview_thread.frame_rate_ready.connect(self.win.set_camera_frame_rate)
        self.preview_thread.sharpness_ready.connect(self._on_sharpness_ready)
        self.preview_thread.error.connect(self.on_preview_error)
        self.preview_thread.finished.connect(self._on_preview_thread_finished)
        self.preview_thread.correction_status.connect(self.win.correction_status.update_status)
        self.preview_thread.correction_status.connect(self.win.update_geometry)
        self.win.geometry_requested.connect(self.preview_thread.set_geometry)
        self.preview_thread.saturation_ready.connect(self._on_saturation)
        self.preview_thread.set_raw_inverted(self.config.raw_inverted)
        # Track Saturation: the engine starts with the saved choice; the box shows it.
        show_tracking = getattr(self.win.camera_controls, "set_saturation_tracking", None)
        if show_tracking is not None:
            show_tracking(self.preview_thread.saturation_tracking)
        # A Smile model measured at another camera setting is refused (worker thread).
        self.preview_thread.set_smile_setting_check(self._smile_setting_problems)
        # Wavelength calibrations stored per camera setting replace config m/c at start and on bin changes.
        store = getattr(self.config, '_config_store', None)
        self._wavelength_store = calibration_store(self.config) if store is not None else None
        if self._wavelength_store is not None:
            self.preview_thread.set_wavelength_lookup(self._stored_wavelength)
            # FWHM stored per setting sets the bin width when resolution_source is "fwhm".
            self.preview_thread.set_resolution_lookup(self._stored_fwhm_nm)
        # The configured range applies from the first frame (nothing pending, nothing saved).
        self.preview_thread.wavelength_range_applied.connect(self._on_wavelength_range_applied)
        self.preview_thread.wavelength_range_failed.connect(self._on_wavelength_range_failed)
        start_range = (getattr(self.config, RANGE_SETTING_KEY, None) or {}).get(self._range_backend())
        self.preview_thread.set_wavelength_range(start_range)
        self._range_requested = self._range_applied = self.preview_thread.wavelength_range
        self.win.set_wavelength_range(self._range_requested)

        self.stage: StageThread | None = None

        # ── reference ROI (visual selection bridge to MainWindow) ──
        self._reference_profile = None
        self._reference_overlay_key = None
        self._last_spatial_height = 0
        self.reference_preview_ready = None   # callable(request_id, image, context)
        self.reference_preview_failed = None  # callable(request_id, message)

        self.preview_frame_index = 0

        self.last_display_update = 0.0
        self.last_param_update = 0.0
        self.last_spectrum_update = 0.0
        self.last_histogram_update = 0.0
        self.saturation_ceiling: np.ndarray | None = None   # display-frame shape, see AcquisitionSink
        self.current_wavelengths: np.ndarray | None = None
        self.enable_live_image = _env_enabled("HSI_ENABLE_LIVE_IMAGE", True)
        self.enable_live_spectrum = _env_enabled("HSI_ENABLE_LIVE_SPECTRUM", True)
        self.enable_histogram = _env_enabled("HSI_ENABLE_HISTOGRAM", True)
        self.enable_cube_preview = _env_enabled("HSI_ENABLE_CUBE_PREVIEW", True)

        for env_name, attr in (
            ("HSI_DISABLE_LIVE_IMAGE", "enable_live_image"),
            ("HSI_DISABLE_LIVE_SPECTRUM", "enable_live_spectrum"),
            ("HSI_DISABLE_HISTOGRAM", "enable_histogram"),
            ("HSI_DISABLE_CUBE_PREVIEW", "enable_cube_preview"),
        ):
            if _env_enabled(env_name, False):
                setattr(self, attr, False)

        self.profile_frame_ms = float(os.getenv("HSI_PROFILE_FRAME_MS", "0") or 0)

        self.display_mapper = self.win.display_controls.current_mapper()

        # ★ temperature cache
        self._last_temp: float = -999.0
        self._last_temp_update: float = 0.0
        self._temp_interval: float = 3.0
        self._scan_temps: list[float] = []         # readings during the current scan
        self.last_scan_temperatures: dict = {}     # temperature metadata of the last cube
        self.last_scan_header: dict = {}           # everything the last cube's export header records
        self.last_scan_saturation_ceiling = None   # (lines, bands) saturated-pixel value of the last cube

        # Settings the user changes are saved once edits pause (see _save_settings).
        if persist_settings:
            self._settings_timer = QTimer(self.win)
            self._settings_timer.setSingleShot(True)
            self._settings_timer.setInterval(SETTINGS_SAVE_DELAY_MS)
            self._settings_timer.timeout.connect(self._save_settings)

        self._apply_backend_limits()
        # The spin boxes start at their minimum; start from the configured defaults
        # so the camera, dark lookup and UI all agree.
        self.win.camera_controls.set_values(
            self.config.default_gain, self.config.default_exposure_ms)
        logger.info("Start settings: gain %s, exposure %s ms (shown %s ms within the camera's range)",
                    self.config.default_gain, self.config.default_exposure_ms,
                    self.win.camera_controls.exposure_ms())
        self._apply_bin_options_and_initial_bin()
        profile = getattr(self.config, '_wavelength_profile', None)
        if profile is not None and profile.frame_shape:
            info = self.backend.info
            if tuple(profile.frame_shape) != (info.height, info.width):
                self.backend.close()
                if self.process_mode:
                    self.preview_thread.shutdown(5.0)
                raise ValueError("Default wavelength calibration geometry differs from camera; select a compatible profile/config")
        self._try_set_camera_bit_depth()
        self._setup_cooling()
        self._connect_ui()
        self._set_state(self.PREVIEW)

        self._poll_temperature(time.time())   # the first dark lookup uses the real temperature
        self.apply_params()  # also looks up the stored dark for these params
        self.preview_thread.start()
        self._refresh_saturation_card()

    # ══════════════════════════════════════════════════════════════
    #  Smile correction
    # ══════════════════════════════════════════════════════════════

    def apply_wavelength_calibration(self, profile):
        """Queue a preview-session calibration change at a worker frame boundary."""
        profile.validate()
        if self.state != self.PREVIEW or self.dark_lib.is_collecting:
            raise RuntimeError("Apply wavelength calibration only during normal preview")
        if profile.camera_bin != int(self.backend.current_bin):
            raise ValueError("Profile hardware bin differs from current camera bin")
        if profile.frame_shape:
            info = self.backend.info
            if tuple(profile.frame_shape) != (info.height, info.width):
                raise ValueError("Profile image shape differs from camera geometry")
        self.preview_thread.request_wavelength(profile)

    def _stored_wavelength(self):
        """Wavelength calibration stored for the camera's current setting, with its file and save
        time (``StoredWavelength``, so the cube records where its wavelengths came from); called
        on the worker thread.

        Raises:
            LookupError: No file for this bin, or it was measured at another setting
                (camera, index, orientation or frame size).
        """
        setting = self.camera_setting()
        stored = self._wavelength_store.load_wavelength(setting)
        if stored is None:
            raise LookupError(f"no {self._wavelength_store.wavelength_path(setting)}")
        if not stored.ok:
            raise LookupError(f"{stored.path} is for another setting: {'; '.join(stored.problems)}")
        return stored

    def _smile_setting_problems(self, saved: dict) -> list:
        """Mismatches between the camera setting a Smile model was measured at and the camera's
        current one (empty = it fits); called on the worker thread."""
        return self.camera_setting().mismatch(CameraSetting.from_dict(saved))

    def _stored_wavelength_profile(self):
        """Wavelength profile stored for the camera's current setting (see :meth:`_stored_wavelength`)."""
        return self._stored_wavelength().profile

    def _stored_fwhm_nm(self) -> float:
        """Median FWHM (nm) stored for the camera's current setting (called on the worker thread).

        Raises:
            LookupError: No file for this bin, or it was measured at another setting.
        """
        setting = self.camera_setting()
        stored = self._wavelength_store.load_resolution(setting)
        if stored is None:
            raise LookupError(f"no {self._wavelength_store.resolution_path(setting)}")
        if not stored.ok:
            raise LookupError(f"{stored.path} is for another setting: {'; '.join(stored.problems)}")
        return stored.fwhm_nm

    def reload_spectral_resolution(self) -> None:
        """Re-read the stored FWHM (after a new one was saved); applied once no scan is running."""
        self.preview_thread.request_resolution_reload()

    def load_smile_model(self, path: str) -> None:
        if self.state == self.SCANNING or self.dark_lib.is_collecting:
            raise RuntimeError("Stop scan/dark capture before changing smile model")
        self.preview_thread.request_smile_model(path)

    def calibrate_smile(self, frame=None, **params) -> bool:
        """Fit an explicitly supplied oriented, unbinned lamp frame."""
        if frame is None:
            raise ValueError("Supply an oriented sensor lamp frame; binned preview cannot calibrate smile")
        if self.state == self.SCANNING or self.dark_lib.is_collecting:
            raise RuntimeError("Stop scan/dark capture before calibration")
        model = SmileCorrector(**params).fit(frame)
        setting = self.camera_setting()
        store = calibration_store(self.config)
        path = store.smile_path(setting)
        path.parent.mkdir(parents=True, exist_ok=True)
        store.backup(path)                      # the model it replaces goes to history/
        model.save(str(path), setting.to_dict())
        self.load_smile_model(str(path))
        return True

    # ══════════════════════════════════════════════════════════════
    #  Reference ROI
    # ══════════════════════════════════════════════════════════════

    def camera_setting(self):
        """The camera configuration calibrations must match (``modules.contracts.CameraSetting``)."""
        info = self.backend.info
        return CameraSetting(str(self.config.camera_backend).lower(), int(self.config.camera_index),
                             int(self.backend.current_bin), bool(self.config.raw_inverted),
                             (int(info.height), int(info.width)))

    def reference_roi_context(self, spatial_height: int) -> dict:
        """Camera configuration a reference ROI profile is only valid for."""
        return {
            'camera_backend': self.config.camera_backend,
            'camera_id': self.config.camera_id,
            'camera_index': self.config.camera_index,
            'camera_bin': int(self.backend.current_bin),
            'raw_inverted': self.config.raw_inverted,
            'spatial_height': int(spatial_height),
        }

    def set_reference_roi_profile(self, profile) -> None:
        """Set (or clear with None) the active profile; overlay refreshes on next frame."""
        self._reference_profile = profile
        self._reference_overlay_key = ('unset',)
        self.viewer.image.set_reference_roi(None)

    def _refresh_reference_overlay(self, spatial_height: int) -> None:
        profile = self._reference_profile
        band = None
        if profile is not None and profile.matches(self.reference_roi_context(spatial_height)):
            band = (profile.y_start, profile.y_end, int(spatial_height))
        if band == self._reference_overlay_key:
            return
        self._reference_overlay_key = band
        self.viewer.image.set_reference_roi(band)

    def start_reference_preview(self, request_id: int) -> None:
        """Run a normal scan whose result is a spatial-y x scan-x RGB preview.

        No cube is published; the image is delivered through
        ``reference_preview_ready`` when the scan move ends.
        """
        if self.state != self.PREVIEW or self.dark_lib.is_collecting:
            raise RuntimeError("Reference preview needs normal preview (no scan/dark capture)")
        if self.stage is not None:
            raise RuntimeError("Stage is still stopping or returning home")
        self.session.start_reference_preview(request_id)
        self.start_scan()
        if self.state != self.SCANNING:
            self.session.cancel_reference_preview()
            raise RuntimeError("Scan could not be started")

    # ══════════════════════════════════════════════════════════════
    #  Properties
    # ══════════════════════════════════════════════════════════════

    @property
    def state(self) -> str:
        """``PREVIEW``, ``SCANNING`` or ``ERROR`` (held by the session)."""
        return self.session.state

    @state.setter
    def state(self, value: str):
        self.session.state = value

    @property
    def recording(self) -> bool:
        """True while the current scan is recording frames."""
        return self.session.recording

    @recording.setter
    def recording(self, value: bool):
        self.session.recording = bool(value)

    @property
    def images(self) -> list:
        """Binned frames of the last finished scan."""
        return self.session.images

    @property
    def camera_bin(self) -> int:
        """Hardware bin the camera is actually running at."""
        return int(self.backend.current_bin)

    @property
    def temperature(self) -> float:
        return self._last_temp

    # ══════════════════════════════════════════════════════════════
    #  UI wiring
    # ══════════════════════════════════════════════════════════════

    def _connect_ui(self):
        self.viewer.start_scan_requested.connect(self.start_scan)
        self.viewer.stop_scan_requested.connect(self.stop_scan_manually)
        self.viewer.line_y_changed.connect(self.on_line_y_changed)

        self.win.camera_controls.params_changed.connect(self.apply_params)
        self.win.camera_controls.bin_changed.connect(self.apply_bin)
        self.win.camera_controls.target_temperature_changed.connect(self.set_target_temperature)
        tracking_changed = getattr(self.win.camera_controls, "saturation_tracking_changed", None)
        if tracking_changed is not None:
            tracking_changed.connect(self.set_saturation_tracking)
        peak_reset = getattr(getattr(self.win, "histogram", None), "peak_reset", None)
        if peak_reset is not None:
            peak_reset.connect(self._reset_saturation_peak)
        # Only the settings the user edits are saved, each on its own: start-up values (possibly
        # clamped to the camera) are not, and another open copy of the app cannot overwrite them.
        controls = self.win.camera_controls
        controls.gain_spin.valueChanged.connect(lambda *_: self._schedule_settings_save("default_gain"))
        controls.exp_spin.valueChanged.connect(lambda *_: self._schedule_settings_save("default_exposure_ms"))
        for spin, key in zip(self.win.stage_spins(), STAGE_SETTING_KEYS):
            spin.valueChanged.connect(lambda *_, key=key: self._schedule_settings_save(key))
        for edited in self.win.wavelength_range_edits():
            edited.connect(self._on_wavelength_range_edited)

        self.win.focus_roi_height_spin.valueChanged.connect(
            self.on_focus_roi_height_changed
        )
        self.win.focus_roi_full_btn.clicked.connect(
            self.set_focus_roi_full_height
        )

        self.win.dark_panel.capture_requested.connect(self.start_dark_capture)
        self.win.dark_panel.cancel_requested.connect(self.cancel_dark_capture)
        self.win.dark_panel.reload_requested.connect(
            self._load_dark_reference_for_current_params
        )
        self.win.dark_panel.dark_toggled.connect(self.toggle_dark_subtraction)

        self.win.display_controls.mapper_changed.connect(
            self._on_display_mapper_changed
        )

    def _try_set_camera_bit_depth(self):
        try:
            bd = getattr(self.backend, "bit_depth", None)
            if bd is None:
                bd = self.backend.info.bit_depth
            if bd is not None:
                try:
                    sensor_bits = int(self.backend.sensor_bit_depth())
                except Exception:
                    sensor_bits = None
                self.win.display_controls.set_bit_depth(int(bd), sensor_bits)
                self._on_display_mapper_changed(self.win.display_controls.current_mapper())
                self.win.histogram.set_bit_depth(int(bd))
        except Exception as e:
            logger.debug("Could not query camera bit depth: %s", e)

    def _on_display_mapper_changed(self, mapper):
        self.display_mapper = mapper
        self.viewer.image.set_display_mapper(mapper)

    def _apply_backend_limits(self):
        try:
            self.win.camera_controls.set_camera_name(self.backend.model_name())
        except Exception as e:
            logger.debug("Could not query camera model: %s", e)
        try:
            gmin, gmax = self.backend.gain_range
            emin_us, emax_us = self.backend.exposure_range_us
            self.win.camera_controls.set_limits(            
                int(gmin), int(gmax),
                emin_us / 1000, emax_us / 1000
            )
        except Exception as e:
            logger.warning("Could not apply backend limits: %s", e)

    def _apply_bin_options_and_initial_bin(self):
        try:
            bins = tuple(int(b) for b in self.backend.get_bins())
            if bins and self.config.default_bin in bins:
                initial_bin = self.config.default_bin
            elif bins:
                initial_bin = bins[0]
            else:
                bins = (1,)
                initial_bin = 1
            self.win.set_bin_options(bins, initial_bin)
            self.backend.set_bin(initial_bin)
            self._camera_bin = int(initial_bin)
        except Exception as e:
            logger.warning("Could not apply/query camera bins: %s", e)
            self.win.set_bin_options((1,), 1)
            self._camera_bin = 1

    def _set_state(self, state: str):
        self.session.state = state
        self.win.set_status(state)
        if state != self.SCANNING and hasattr(self.win, "set_calibration_warning"):
            self.win.set_calibration_warning("")       # the warnings belonged to that scan

        if state == self.PREVIEW:
            self.viewer.set_scanning_ui(False)
            self.win.set_scanning(False)
            self.win.set_bin_enabled(True)
            self.win.set_wavelength_range_enabled(True)
            self.win.dark_panel.set_interactive(True)

        elif state == self.SCANNING:
            self.viewer.set_scanning_ui(True)
            self.win.set_scanning(True)          # camera/stage settings locked and folded away
            self.win.set_bin_enabled(False)
            self.win.set_wavelength_range_enabled(False)
            self.win.dark_panel.set_interactive(False)
            if self.enable_cube_preview:
                self.win.cube_preview.reset()
                self.win.cube_preview.setVisible(True)
            else:
                self.win.cube_preview.setVisible(False)
            self.win.open_cube_viewer_btn.setEnabled(False)
            self.win.open_cube_viewer_btn.setText("Open Cube Viewer")
            self.win.open_calibration_btn.setEnabled(False)
            self.win.open_calibration_btn.setText("Open Calibration")
            save_reference_btn = getattr(self.win, "save_reference_btn", None)   # absent on test windows
            if save_reference_btn is not None:
                save_reference_btn.setEnabled(False)
            save_flatfield_btn = getattr(self.win, "save_flatfield_btn", None)
            if save_flatfield_btn is not None:
                save_flatfield_btn.setEnabled(False)
            self.last_scan_saturation_ceiling = None    # belonged to the cube being replaced
            clear_calibration = getattr(self.win, "clear_scan_calibration", None)   # absent on test windows
            if clear_calibration is not None:
                clear_calibration()                     # its reflectance goes with it
            self.win._pending_cube = None
            self.win._pending_wavelengths = None
            self.win._pending_spectrogram = None
            self.win._pending_spectrogram_metadata = None
            self.win.open_spectrogram_btn.setEnabled(False)
            self.win.open_spectrogram_btn.setText("Spectrogram Viewer")

        elif state == self.ERROR:
            self.viewer.set_scanning_ui(False)
            self.win.set_scanning(False)
            self.win.set_bin_enabled(True)
            self.win.set_wavelength_range_enabled(True)
            self.win.dark_panel.set_interactive(True)

    # ══════════════════════════════════════════════════════════════
    #  Focus ROI
    # ══════════════════════════════════════════════════════════════

    def on_line_y_changed(self, y: int):
        self.win.set_selected_y_label(int(y))

    def on_focus_roi_height_changed(self, value: int):
        self.viewer.set_focus_roi_height(int(value))

    def set_focus_roi_full_height(self):
        self.viewer.full_focus_roi_height()
        y1, y2 = self.viewer.focus_roi_range()
        self.win.set_focus_roi_height_value(y2 - y1)

    # ══════════════════════════════════════════════════════════════
    #  Dark frame
    # ══════════════════════════════════════════════════════════════

    def _camera_identity(self) -> tuple[str | None, str | None]:
        """``(model, serial)`` the open camera reports; ``None`` for what it does not."""
        identity = []
        for name in ("model_name", "serial_number"):
            try:
                identity.append(getattr(self.backend, name)() or None)
            except Exception as e:
                logger.debug("Could not query camera %s: %s", name, e)
                identity.append(None)
        return identity[0], identity[1]

    def _open_camera_profile(self) -> CameraProfile:
        """The open camera's profile folder (``profile.json`` written/refreshed)."""
        model, serial = self._camera_identity()
        profile = CameraProfile.for_camera(self.config.camera_profile_folder, self.config.camera_backend,
                                           model, serial)
        try:
            info = self.backend.info
            profile.write_info(frame_width=int(info.width), frame_height=int(info.height),
                               camera_bin=int(self.backend.current_bin))
        except Exception as e:
            logger.warning("Could not write %s: %s", profile.info_path, e)
        logger.info("Camera profile: %s (model %s, serial %s)", profile.root,
                    model or "unknown", serial or "unknown")
        if profile.pixel_pitch_um is None:
            logger.warning("Sensor pixel pitch of %s is not set (File > Camera Pixel Pitch)", profile.root)
        try:
            sdk_pitch = sdk_pixel_pitch_um(self.backend.info.pixel_size)
        except Exception:
            sdk_pitch = None
        for warning in profile.pitch_warnings(sdk_pitch):
            logger.warning("Pixel pitch of %s: %s", profile.root, warning)
        return profile

    def _migrate_camera_profile(self) -> None:
        """Move this camera's files of the older folders into its profile and move what the
        profile no longer uses to ``history/`` (:mod:`modules.profile_migration`; nothing to do
        once done). Every calibration is then read from the profile only."""
        try:
            from modules.profile_migration import migrate_camera
            store = getattr(self.config, "_config_store", None)
            root = store.root if store is not None else PROJECT_ROOT
            moves = migrate_camera(root, self.camera_profile, store)
            if moves:
                logger.info("Camera profile %s: %d older or unused calibration file(s) moved:\n  %s",
                            self.camera_profile.root, len(moves), "\n  ".join(str(m) for m in moves))
        except Exception:                       # never stop the camera from opening
            logger.exception("Moving older calibration files into %s failed", self.camera_profile.root)

    def _open_dark_library(self) -> DarkFrameLibrary:
        """Dark library in the camera profile's ``dark`` folder (no other folder is read)."""
        profile = self.camera_profile
        return DarkFrameLibrary(folder=str(profile.dark_folder), n_frames=self.config.dark_frame_n_frames,
                                camera_model=profile.model, camera_serial=profile.serial)

    def _dark_file_label(self, path: str) -> str:
        """``dark reference`` header value: ``<camera>/dark/<file>`` (the profile's darks; any
        other path is named relative to its third parent folder)."""
        path = os.path.abspath(path)
        profile_root = os.path.abspath(str(self.camera_profile.root))
        inside = os.path.normcase(path).startswith(os.path.normcase(profile_root) + os.sep)
        base = os.path.dirname(profile_root) if inside else os.path.dirname(os.path.dirname(os.path.dirname(path)))
        return os.path.relpath(path, base).replace(os.sep, "/")

    # _current_dark_params
    def _current_dark_params(self) -> tuple[int, float, float]:
        return (
            self.win.selected_bin(),
            float(self.win.camera_controls.exposure_ms()),  
            float(self.win.camera_controls.gain()),        
        )

    def _load_dark_reference_for_current_params(self):
        self._dark_path = None
        self._dark_provenance = {}
        self._set_dark_viewable(False)
        try:
            bin_value, exposure_ms, gain = self._current_dark_params()
            info = self.backend.info
            selection = select_dark(self.dark_lib, bin_value, exposure_ms, gain,
                                    (info.height, info.width), temperature=self._last_temp)
            result = selection.result
            if selection.kind == "missing":
                self.dark_reference = None
                self.backend.set_dark_reference(None, None)
                self.win.dark_panel.set_idle()
                return

            dark_shape = selection.dark_shape
            if selection.kind == "mismatch":
                self.dark_reference = None
                self.backend.set_dark_reference(None, None)
                self.win.dark_panel.set_error(
                    f"Dark {dark_shape[1]}x{dark_shape[0]} ≠ camera {info.width}x{info.height}")
                logger.warning(
                    "Stored dark shape %s does not match camera frame %sx%s (bin=%d); "
                    "capture a dark for this camera", dark_shape, info.height, info.width, bin_value)
                return

            self.dark_reference = result
            self._dark_path = result["path"]
            dark_file = self._dark_file_label(result["path"])
            self._dark_provenance = {"dark_file": dark_file, "dark_frames": result["n_frames"]}
            if os.path.normcase(os.path.dirname(result["path"])) != os.path.normcase(self.dark_lib.folder):
                logger.warning("Using dark %s from the shared backend folder (camera unknown); "
                               "capture a dark for this camera", dark_file)
            if selection.dark_temperature is not None:
                self._dark_provenance["dark_temperature_c"] = float(selection.dark_temperature)
            self._dark_provenance["dark_captured"] = self._dark_capture_time(result)
            leak = self._stored_dark_leak(result)
            if leak is not None:
                self._dark_provenance["dark_light_leak"] = self._light_leak_text(leak)
            n_hot = selection.n_hot
            self.win.dark_panel.set_loaded(
                bin_value=bin_value,
                exposure_ms=exposure_ms,
                gain=gain,
                n_frames=result["n_frames"],
                n_hot=n_hot,
                temperature_c=selection.dark_temperature,
                current_temperature_c=self._last_temp,
            )
            self.backend.set_dark_reference(
                result["mean"], result["hot_pixel_map"],
            )
            logger.info(
                "Dark loaded: %s bin=%d exp=%.1f gain=%.1f "
                "frames=%d shape=%s hot=%d dark temp=%s camera temp=%s",
                dark_file, bin_value, exposure_ms, gain,
                result["n_frames"], result["mean"].shape, n_hot,
                selection.dark_temperature, selection.temperature,
            )
            self._set_dark_viewable(True, self._dark_provenance.get("dark_light_leak", ""))
            if leak is not None:
                text = self._light_leak_text(leak)
                logger.warning("Dark %s shows %s: light reached the sensor when it was captured", dark_file, text)
                self.win.set_status(f"Warning: dark {os.path.basename(result['path'])} shows {text} - light reached "
                                    "the sensor when it was captured. Capture it again with the lens capped.")
        except Exception as e:
            self.dark_reference = None
            self._dark_path = None
            self._dark_provenance = {}
            self.backend.set_dark_reference(None, None)
            self.win.dark_panel.set_error("Load failed")
            logger.exception("Failed to load dark frame: %s", e)

    def _set_dark_viewable(self, on: bool, warning: str = "") -> None:
        """Dark card clickable (``View ▸``) while a dark is loaded; a light leak goes into its tooltip."""
        setter = getattr(self.win, "set_dark_viewable", None)
        if setter is None:
            return
        try:
            setter(on, f"Light leak: {warning}" if warning else "")
        except Exception:
            logger.debug("Dark card state not updated", exc_info=True)

    def view_dark(self):
        """Dark card clicked: plot the dark in use (column profile, replaced darks, spectral
        structure along the slit, light-leak verdict) in a non-modal dialog. Returns it, or ``None``."""
        dark = getattr(self, "dark_reference", None)
        if not dark or dark.get("mean") is None:
            self.win.set_status("No dark reference loaded")
            return None
        try:
            from modules.dark.view import DarkViewDialog
            dialog = DarkViewDialog(dark, wavelength=self._dark_wavelength(dark), parent=self.win)
        except Exception as exc:
            logger.exception("Cannot show the dark reference")
            self.win.set_status(f"Cannot show the dark reference: {exc}")
            return None
        self._dark_view = dialog                    # kept alive while shown
        dialog.show()
        return dialog

    def view_smile(self, open_page=None):
        """Smile card clicked: plot the loaded Smile (or Smile + keystone) model - distortion grid and
        shift maps - in a non-modal dialog. ``open_page`` is called by its *Open Smile page* button.
        Returns the dialog, or ``None`` when no model is loaded (the caller then opens the Smile page)."""
        runtime = getattr(getattr(self, "preview_thread", None), "_smile", None)
        cal = getattr(runtime, "calibration", None)
        if cal is None:
            return None
        try:
            from modules.smile.model_view import SmileModelViewDialog
            dialog = SmileModelViewDialog(cal, str(getattr(runtime, "path", "") or ""), open_page=open_page,
                                          parent=self.win)
        except Exception as exc:
            logger.exception("Cannot show the Smile model")
            self.win.set_status(f"Cannot show the Smile model: {exc}")
            return None
        self._smile_view = dialog                   # kept alive while shown
        dialog.show()
        return dialog

    def _dark_wavelength(self, dark):
        """``(m, c)`` (nm = c + m * column) at the dark's bin, or ``None`` without a calibration."""
        try:
            camera_bin = int(dark.get("bin") or self.win.selected_bin())
            return float(self.config.m) * camera_bin, float(self.config.c)
        except Exception:
            logger.debug("No wavelength calibration for the dark view", exc_info=True)
            return None

    def dark_peek_data(self):
        """:class:`~modules.profile_peek.PeekData` of the dark in use (the Dark card's peek), or
        ``None`` without one."""
        dark = getattr(self, "dark_reference", None)
        if not dark or dark.get("mean") is None:
            return None
        from modules.profile_peek import dark_peek
        leak = None
        try:
            leak = self._stored_dark_leak(dark)
        except Exception:
            logger.debug("Light-leak check skipped for the dark peek", exc_info=True)
        return dark_peek(dark, wavelength=self._dark_wavelength(dark), leak=leak)

    def smile_peek_data(self):
        """:class:`~modules.profile_peek.PeekData` of the loaded Smile model (the Smile card's peek),
        or ``None`` without one (the card then opens the Smile page directly)."""
        runtime = getattr(getattr(self, "preview_thread", None), "_smile", None)
        cal = getattr(runtime, "calibration", None)
        if cal is None:
            return None
        from modules.profile_peek import smile_peek
        return smile_peek(cal, str(getattr(runtime, "path", "") or ""))

    def saturation_peek_data(self):
        """:class:`~modules.profile_peek.PeekData` of the saturation level (the Saturation level
        row's peek): the active setting's profile and every bin of this camera and format, or
        ``None`` without a camera profile (the row then opens the measurement window directly).

        Read-only: it reads the profile files and the backend's current setting (bin, gain, pixel
        format, bits); it sends nothing to the camera and writes nothing."""
        store = self._saturation_store()
        backend = getattr(self, "backend", None)
        if store is None or backend is None:
            return None
        from modules.profile_peek import saturation_peek
        from modules.saturation_mask import NEAR_RATIO
        from modules.saturation_profile.sources import identity_of, nominal_full_scale_of
        found = self.saturation_profile_lookup()
        identity = identity_of(backend, getattr(self.config, "camera_backend", ""))
        same_format = (identity.pixel_format, identity.delivered_bits, identity.sensor_bits)
        bins = []
        for path, record, _error in store.active():
            if record is None:
                stem = path.stem
                if stem.startswith(f"saturation_{identity.pixel_format}_d{identity.delivered_bits}"
                                   f"s{identity.sensor_bits}_bin"):
                    bins.append({"bin": int(stem.rsplit("bin", 1)[1]), "status": "invalid", "level": None})
                continue
            rid = record.identity
            if (rid.pixel_format, rid.delivered_bits, rid.sensor_bits) == same_format:
                bins.append({"bin": rid.bin, "status": record.status, "level": record.level})
        camera = {"model": identity.model, "serial": identity.serial, "pixel_format": identity.pixel_format,
                  "delivered_bits": identity.delivered_bits, "sensor_bits": identity.sensor_bits,
                  "bin": identity.bin, "gain": getattr(backend, "gain", None),
                  "nominal_full_scale": nominal_full_scale_of(backend)}
        state = found.state if found is not None else "missing"
        reason = "" if found is None or found.usable else found.reason
        return saturation_peek(camera, found.record if found is not None else None, bins, state, reason,
                               near_ratio=NEAR_RATIO)

    @staticmethod
    def _dark_capture_time(result: dict) -> str:
        """When the loaded dark was captured (its ``captured_at``), or for an older file without it
        ``modified <ISO time>`` of the file: either way it changes when the file is replaced."""
        captured = result.get("captured_at")
        if captured:
            return str(captured)
        try:
            stamp = datetime.datetime.fromtimestamp(os.path.getmtime(result["path"])).astimezone()
            return "modified " + stamp.isoformat(timespec="seconds")
        except (OSError, KeyError, TypeError, ValueError):
            return ""

    def _stored_dark_leak(self, result: dict):
        """:func:`~modules.dark.library.light_leak` of a loaded dark, cached per file and capture time
        (a dark is reloaded whenever the temperature moves to another file)."""
        from modules.dark.library import light_leak
        key = (result.get("path"), self._dark_capture_time(result))
        cache = getattr(self, "_dark_leak_cache", None)
        if cache is None or cache[0] != key:
            try:
                leak = light_leak(result["mean"])
            except Exception:
                logger.exception("Light-leak check of the dark failed")
                leak = None
            self._dark_leak_cache = cache = (key, leak)
        return cache[1]

    def _follow_dark_temperature(self):
        """In preview, switch to another stored dark once it is nearer the current temperature."""
        if (self.state != self.PREVIEW or self.dark_lib.is_collecting
                or self.dark_reference is None or self._dark_path is None):
            return
        try:
            bin_value, exposure_ms, gain = self._current_dark_params()
            nearest = self.dark_lib.find(bin_value, exposure_ms, gain, self._last_temp)
        except Exception as e:
            logger.debug("Dark lookup by temperature failed: %s", e)
            return
        if nearest is not None and os.path.normcase(nearest) != os.path.normcase(self._dark_path):
            logger.info("Sensor at %.1f C: switching dark %s -> %s", self._last_temp,
                        os.path.basename(self._dark_path), os.path.basename(nearest))
            self._load_dark_reference_for_current_params()

    # ══════════════════════════════════════════════════════════════
    #  Temperature / cooling
    # ══════════════════════════════════════════════════════════════

    def _poll_temperature(self, now: float):
        """Read the sensor temperature and cooler state every ``_temp_interval`` s (GUI thread)."""
        if now - self._last_temp_update < self._temp_interval:
            return
        self._last_temp_update = now
        try:
            state = self.backend.cooling_state()
        except Exception:
            state = None
        self.win.camera_controls.set_cooling_state(state)
        try:
            self._last_temp = self.backend.get_temperature()
        except Exception:
            return
        if self._last_temp > -900:
            self.win.set_temperature(self._last_temp)
        if self.state == self.SCANNING:
            temp = valid_temperature(self._last_temp)
            if temp is not None:
                self._scan_temps.append(temp)
        else:
            self._follow_dark_temperature()

    def _setup_cooling(self):
        """Show the temperature row as a target (TEC cameras) and apply the configured target."""
        controls = self.win.camera_controls
        try:
            supported = bool(self.backend.cooling_supported())
            value_range = self.backend.target_temperature_range() if supported else None
        except Exception as e:
            logger.warning("Could not query camera cooling: %s", e)
            supported, value_range = False, None
        controls.set_cooling_supported(supported, value_range)
        if not supported:
            return
        target = getattr(self.config, "target_temperature_c", None)
        if target is None:
            try:
                current = self.backend.get_target_temperature()
            except Exception:
                current = None
            if current is not None:
                controls.set_target_temperature(current)
            return
        controls.set_target_temperature(target)
        self.preview_thread.request_target_temperature(controls.target_temperature())

    def set_target_temperature(self, temp_c: float):
        """Switch the cooler on and regulate to ``temp_c`` °C (applied by the worker); remembered."""
        self.preview_thread.request_target_temperature(float(temp_c))
        self._schedule_settings_save("target_temperature_c")

    def _on_target_temperature_applied(self, temp_c: float):
        self.win.set_status(f"Cooler on, target {temp_c:.1f} °C")

    def _on_target_temperature_failed(self, message: str):
        self.win.set_status(f"Target temperature failed: {message}")

    def _scan_temperature_metadata(self) -> dict:
        """Sensor temperatures during the scan, the dark's temperature and the cooler target (°C)."""
        meta = {}
        temps = self._scan_temps
        if temps:
            meta.update(sensor_temperature_c_start=temps[0], sensor_temperature_c_end=temps[-1],
                        sensor_temperature_c_min=min(temps), sensor_temperature_c_max=max(temps))
        dark_temp = (self.dark_reference or {}).get("temperature")
        if dark_temp is not None:
            meta["dark_temperature_c"] = float(dark_temp)
        controls = getattr(self.win, "camera_controls", None)
        target = controls.target_temperature() if controls is not None else None
        if target is not None:
            meta["target_temperature_c"] = float(target)
        return meta

    #: Raw-metadata keys of a scan that also go into its cube's export header.
    #: camera_backend, raw_inverted and resolution_nm are part of a radiometric reference's key
    #: (modules.radiometric.ReferenceKey): a scan reopened from its file must still match.
    _HEADER_SCAN_KEYS = ("started_at", "camera_backend", "camera_model", "camera_serial",
                         "sensor_pixel_pitch_um", "raw_inverted", "exposure_ms", "gain", "camera_bin",
                         "resolution_nm", "stage_type",
                         "speed_um_s", "speed_um_s_achieved", "degree_per_second",
                         "degree_per_second_achieved", "duration_s", "duration_s_recorded",
                         "line_rate_hz", "line_rate_source", "frames_missing", "frames_missing_by_id",
                         "along_track_step_um", "scan_incomplete", "scan_incomplete_reason",
                         "saturation_level", "saturation_level_source", "saturation_profile_status",
                         "saturation_profile_id", "saturation_checked_frames", "saturation_unchecked_frames",
                         "saturation_clipped_frames", "saturation_peak_clipped_percent")

    def _scan_header_metadata(self) -> dict:
        """Export-header metadata of the scan that just ended (see ``HypercubeWriter``):
        start time, exposure, gain, bin, stage speeds, temperatures, the corrections the
        frames went through and the frame rate. Missing values are left out."""
        raw = getattr(self, '_raw_metadata', None) or {}
        meta = {key: raw[key] for key in self._HEADER_SCAN_KEYS if raw.get(key) is not None}
        meta.update(self.last_scan_temperatures)
        try:
            meta.update(self.preview_thread.correction_info())
        except Exception:
            logger.debug("Correction state unavailable for the export header", exc_info=True)
        if meta.get("dark_corrected"):
            meta.update(getattr(self, "_dark_provenance", {}))
        warnings = self.calibration_warnings()
        if warnings:
            meta["calibration_warnings"] = "; ".join(warnings)
        else:
            meta.pop("calibration_warnings", None)
        return meta

    def calibration_warnings(self) -> list:
        """Calibration problems in effect now: the worker's (wavelength fallback, Smile model of
        another or unknown camera setting) and the dark reference's (missing while dark
        subtraction is on, or captured more than ``DARK_TEMPERATURE_WARN_C`` from the sensor)."""
        warnings = []
        try:
            engine = self.preview_thread.calibration_provenance().get("calibration_warnings")
        except Exception:
            engine = None
        if engine:
            warnings.extend(engine.split("; "))
        dark_lib = getattr(self, "dark_lib", None)
        if (getattr(getattr(self, "backend", None), "_dark_enabled", False)
                and not getattr(dark_lib, "is_collecting", False)):
            if getattr(self, "dark_reference", None) is None:
                try:
                    bin_value, exposure_ms, gain = self._current_dark_params()
                    detail = f" for bin {bin_value}, {exposure_ms:g} ms, gain {gain:g}"
                except Exception:
                    detail = ""
                warnings.append(f"Dark subtraction is on but no dark reference is loaded{detail}")
            else:
                dark_t = getattr(self, "_dark_provenance", {}).get("dark_temperature_c")
                now_t = valid_temperature(getattr(self, "_last_temp", None))
                if dark_t is not None and now_t is not None and abs(now_t - dark_t) > DARK_TEMPERATURE_WARN_C:
                    warnings.append(f"Dark captured at {dark_t:.1f} C, sensor now {now_t:.1f} C")
        return warnings

    # ══════════════════════════════════════════════════════════════
    #  Saved settings
    # ══════════════════════════════════════════════════════════════

    def set_saturation_tracking(self, enabled: bool):
        """Track Saturation ticked / cleared: the engine checks frames from the next one; saved."""
        if self.preview_thread is not None:
            self.preview_thread.set_saturation_tracking(bool(enabled))
        self._saturation_cost_shown = 0.0
        self._schedule_settings_save("saturation_tracking")

    def _show_saturation_cost(self, now: float):
        """The Track Saturation cost label, once per :data:`SATURATION_COST_INTERVAL_S`."""
        if now - self._saturation_cost_shown < SATURATION_COST_INTERVAL_S:
            return
        self._saturation_cost_shown = now
        show = getattr(self.win.camera_controls, "show_saturation_cost", None)
        live = getattr(self.preview_thread, "saturation_live_info", None)
        if show is not None and live is not None:
            show(live())

    def _schedule_settings_save(self, key: str):
        """Mark one setting (a camera.json/scan.json key) as edited; it is written once edits pause."""
        if self._settings_timer is None:
            return
        self._dirty_settings = self._dirty_settings | {key}
        self._settings_timer.start()

    def _current_setting(self, key: str):
        """The value of one saved setting as the window shows it now."""
        controls = self.win.camera_controls
        if key == "default_gain":
            return int(controls.gain())
        if key == "default_exposure_ms":
            return float(controls.exposure_ms())
        if key == "default_bin":
            return int(self.backend.current_bin)
        if key == "target_temperature_c":
            return controls.target_temperature()
        if key == "saturation_tracking":
            return bool(controls.saturation_tracking())
        return float(dict(zip(STAGE_SETTING_KEYS, self.win.stage_spins()))[key].value())

    def _save_settings(self):
        """Write only the settings edited since the last save (camera.json / scan.json).

        Writing just those keys means another copy of the app that is open on the same
        config cannot put back its own values of settings the user did not touch there.
        """
        store = getattr(self.config, "_config_store", None)
        dirty, self._dirty_settings = self._dirty_settings, frozenset()
        if store is None or self.backend is None or not dirty:
            return
        save_range = RANGE_SETTING_KEY in dirty
        values = {key: self._current_setting(key) for key in dirty - {RANGE_SETTING_KEY}}
        values = {key: value for key, value in values.items() if value is not None}
        camera = {k: v for k, v in values.items()
                  if k not in STAGE_SETTING_KEYS and k not in PROCESSING_SETTING_KEYS}
        scan = {k: v for k, v in values.items() if k in STAGE_SETTING_KEYS}
        processing = {k: v for k, v in values.items() if k in PROCESSING_SETTING_KEYS}
        backend, saved = self._range_backend(), self._range_saved
        try:
            if camera:
                store.update_section("camera", camera)
            if scan:
                store.update_section("scan", scan)
            if processing:
                store.update_section("processing", processing)
            if save_range:
                # Only this camera's entry: the file keeps the other backends' ranges.
                store.update_section_entry("processing", RANGE_SETTING_KEY, backend,
                                           None if saved is None else [float(saved[0]), float(saved[1])])
        except Exception as e:
            logger.exception("Could not save camera/stage settings: %s", e)
            return
        if save_range:
            ranges = dict(getattr(self.config, RANGE_SETTING_KEY, None) or {})
            ranges.pop(backend, None)
            if saved is not None:
                ranges[backend] = tuple(saved)
            self.config.wavelength_range_nm = ranges
            values[RANGE_SETTING_KEY] = {backend: saved}
        logger.info("Settings saved for the next start: %s", values)
        for key, value in values.items():
            if key != RANGE_SETTING_KEY:
                setattr(self.config, key, value)

    def _refresh_dark_reference(self, collecting_message: str):
        """Look up the stored dark for the current bin/exposure/gain automatically.

        Falls back to clearing the reference while a dark capture is running.
        """
        if self.dark_lib.is_collecting:
            self.dark_reference = None
            self.backend.set_dark_reference(None, None)
            self.win.dark_panel.set_error(collecting_message)
            return
        self._load_dark_reference_for_current_params()

    # ══════════════════════════════════════════════════════════════
    #  Saturation level (modules.saturation_profile)
    # ══════════════════════════════════════════════════════════════

    def _saturation_store(self):
        from modules.saturation_profile import SaturationProfileStore
        profile = getattr(self, "camera_profile", None)
        return None if profile is None else SaturationProfileStore(profile.saturation_folder)

    def saturation_profile_lookup(self):
        """The saturation profile of the active camera setting (``ProfileLookup``), or ``None``."""
        store = self._saturation_store()
        if store is None or self.backend is None:
            return None
        from modules.saturation_profile.sources import identity_of
        try:
            identity = identity_of(self.backend, getattr(self.config, "camera_backend", ""))
            return store.lookup(identity, getattr(self.backend, "gain", None))
        except Exception:
            logger.debug("Saturation profile lookup failed", exc_info=True)
            return None

    def _refresh_saturation_card(self):
        """The Corrections row: Measured / Missing / Incompatible / Inconclusive for this setting."""
        show = getattr(self.win, "set_saturation_profile_status", None)
        if show is None:
            return
        if self._saturation_restore_problem:
            show("restore_failed", f"Camera not restored: {self._saturation_restore_problem}")
            return
        if self._saturation_measuring:
            show("measuring", "Measuring - scans are locked")
            return
        found = self.saturation_profile_lookup()
        if found is None:
            show("missing", "No camera profile")
            return
        record = found.record
        detail = found.reason
        if found.usable:
            low, high = record.gain_range
            detail = f"bin {record.identity.bin}: saturated pixels read {record.level} (gain {low:g}-{high:g})"
        show(found.state, detail, f"Profile: {found.path.name}" + (
            f"\nMeasured {record.measured_at}, software {record.software}" if record is not None else ""))

    def _calibration_state(self) -> dict:
        """What a bin change can reload (dark file, Smile / keystone model, wavelength profile and
        the corrections in effect) plus the setting shown in the window: compared after a
        saturation measurement put the camera back."""
        state = {"dark_path": getattr(self, "_dark_path", None),
                 "bin": self.win.selected_bin() if hasattr(self.win, "selected_bin") else None,
                 "gain": self.win.camera_controls.gain(), "exposure_ms": self.win.camera_controls.exposure_ms()}
        try:
            info = dict(self.preview_thread.correction_info())
        except Exception:
            info = {}
        info.pop("frame_rate_hz", None)
        state["corrections"] = info
        return state

    def open_saturation_measurement(self):
        """Open the saturation level calibration window (not while scanning or capturing a dark)."""
        if self.state != self.PREVIEW or self.preview_thread is None or self.dark_lib.is_collecting:
            self.win.set_status("Saturation level: measure while the live preview runs (no scan, no dark capture)")
            return None
        dialog = self._saturation_dialog
        if dialog is None:
            from PyQt5.QtWidgets import QDialog, QVBoxLayout
            from modules.saturation_profile import SaturationMeasureWidget
            dialog = QDialog(self.win)
            dialog.setWindowTitle("Saturation level")
            widget = SaturationMeasureWidget(dialog)
            layout = QVBoxLayout(dialog)
            layout.addWidget(widget)
            dialog.widget = widget
            widget.set_session_provider(self._saturation_session)
            widget.running_changed.connect(self._on_saturation_running)
            widget.measurement_finished.connect(self._on_saturation_finished)
            widget.profiles_saved.connect(self._on_saturation_saved)
            dialog.resize(1000, 640)
            self._saturation_dialog = dialog
        from modules.saturation_profile.sources import nominal_full_scale_of
        backend = self.backend
        low, high = backend.exposure_range_us
        dialog.widget.set_store(self._saturation_store())
        dialog.widget.set_camera(backend.get_bins(), int(backend.current_bin), float(backend.gain),
                                 backend.gain_range, float(backend.exposure_ms), (low / 1000.0, high / 1000.0),
                                 nominal_full_scale_of(backend),
                                 f"{backend.model_name() or 'Camera'} {backend.serial_number() or ''}: point it at a "
                                 f"bright, steady light, then Measure")
        dialog.show()
        dialog.raise_()
        return dialog

    def _saturation_session(self):
        """The measurement session (called by the window on Measure): the camera through the
        engine, its setting and the calibration state to put back."""
        if self.state != self.PREVIEW or self.dark_lib.is_collecting or self.stage is not None:
            raise RuntimeError("Not now: a scan, a dark capture or the stage is running")
        if self._saturation_restore_problem:
            raise RuntimeError(f"The last measurement did not restore the camera: {self._saturation_restore_problem}")
        from modules.acquisition.saturation_measure import EngineFrameSource
        from modules.saturation_profile import software_revision
        source = EngineFrameSource(self.preview_thread, getattr(self.config, "camera_backend", ""))
        controller = self

        class Session:
            def __init__(self):
                self.source = source
                self.camera = source.snapshot()
                self.software = software_revision()
                self.calibration = controller._calibration_state()

            def finish(self):
                return source.restore(self.camera)

        session = Session()
        self._saturation_session_state = session
        return session

    def _on_saturation_running(self, running: bool):
        """Lock scans, dark capture and the camera settings while the measurement drives the camera."""
        self._saturation_measuring = bool(running)
        self.win.camera_controls.set_settings_enabled(not running)
        self.win.set_status("Measuring the saturation level - scans are locked" if running else "")
        self._refresh_saturation_card()

    def _on_saturation_finished(self, records, problems):
        """The camera is back (or not): check the calibration state the bin changes may have
        reloaded, then unlock - or keep scans locked and say why."""
        if problems:
            self._saturation_restore_failed("; ".join(problems))
            return
        session = getattr(self, "_saturation_session_state", None)
        expected = session.calibration if session is not None else None
        self._verify_saturation_restore(expected, attempts=20)

    def _verify_saturation_restore(self, expected, attempts: int):
        """Compare the calibration state with ``expected`` (retrying while the bin reloads settle)."""
        if expected is None:
            return
        now = self._calibration_state()
        diff = sorted(key for key in set(expected) | set(now) if expected.get(key) != now.get(key))
        if not diff:
            self._saturation_restore_problem = None
            self._refresh_saturation_card()
            self.win.set_status("Saturation measurement done; camera and calibration state restored")
            return
        if attempts > 0:
            from PyQt5.QtCore import QTimer
            QTimer.singleShot(500, lambda: self._verify_saturation_restore(expected, attempts - 1))
            return
        details = ", ".join(f"{key}: {expected.get(key)!r} -> {now.get(key)!r}" for key in diff)
        self._saturation_restore_failed(f"calibration state differs ({details})")

    def _saturation_restore_failed(self, reason: str):
        logger.error("Saturation measurement: camera / calibration not restored: %s", reason)
        self._saturation_restore_problem = reason
        self.win.set_status(f"Camera NOT restored after the saturation measurement: {reason} - scans are locked")
        self._refresh_saturation_card()

    def _on_saturation_saved(self, results):
        """Profiles saved: the engine reads the level again, the Corrections row shows it."""
        reload = getattr(self.preview_thread, "reload_saturation_profile", None)
        if reload is not None:
            reload()
        self._refresh_saturation_card()

    def start_dark_capture(self):
        if self.state == self.SCANNING or self._saturation_measuring:
            return
        try:
            bin_value, exposure_ms, gain = self._current_dark_params()
            self.dark_lib.start_capture(
                bin=bin_value, exposure=exposure_ms, gain=gain,
            )
            self.dark_reference = None
            self.backend.set_dark_reference(None, None)
            self.preview_thread.set_dark_capture_mode(True)
            self.win.dark_panel.set_capturing(
                collected=0,
                total=self.dark_lib.n_frames,
                bin_value=bin_value,
                exposure_ms=exposure_ms,
                gain=gain,
            )
        except Exception as e:
            logger.exception("Failed to start dark capture: %s", e)
            self.win.dark_panel.set_error("Capture failed to start")

    def cancel_dark_capture(self):
        self.dark_lib.cancel()
        self.preview_thread.set_dark_capture_mode(False)
        self.win.dark_panel.set_idle()

    def _update_dark_capture(self, raw_frame: np.ndarray):
        if not self.dark_lib.is_collecting:
            return
        try:
            done = self.dark_lib.add_frame(raw_frame, temperature=self._last_temp)
            collected, target = self.dark_lib.progress
            self.win.dark_panel.update_progress(collected, target)
            if done:
                self._load_dark_reference_for_current_params()
                self.preview_thread.set_dark_capture_mode(False)
                outcome = getattr(self.dark_lib, "last_capture", None) or {}
                if outcome.get("saved") is None and outcome.get("light_leak"):
                    text = self._light_leak_text(outcome["light_leak"])
                    self.win.dark_panel.set_error("Dark not saved: light reached the sensor")
                    self.win.set_status(f"Dark capture refused - {text}. Cap the lens and switch off room "
                                        "lights, then capture again (the stored dark is unchanged).")
        except Exception as e:
            logger.exception("Dark capture failed: %s", e)
            self.dark_lib.cancel()
            self.preview_thread.set_dark_capture_mode(False)
            self.win.dark_panel.set_error("Capture failed")

    def _light_leak_text(self, leak: dict) -> str:
        """``spectral lines at ~912, 966 nm (1537 counts)`` for a :func:`light_leak` result; the
        columns are given in nm with the wavelength calibration of the current bin, else as columns."""
        cols = list(leak.get("columns") or [])[:4]
        try:
            camera_bin = int(self.win.selected_bin())
            m, c = float(self.config.m) * camera_bin, float(self.config.c)
            where = "~" + ", ".join(f"{c + m * col:.0f}" for col in cols) + " nm"
        except Exception:
            where = "columns " + ", ".join(str(col) for col in cols)
        return f"spectral lines at {where} ({float(leak.get('peak_counts', 0)):.0f} counts)"

    def toggle_dark_subtraction(self, enabled: bool):
        self.backend.set_dark_enabled(enabled)

    # ══════════════════════════════════════════════════════════════
    #  Camera params / bin
    # ══════════════════════════════════════════════════════════════

    def apply_params(self):
        now = time.time()
        if now - self.last_param_update < 0.2:
            return
        self.last_param_update = now
        self.preview_thread.request_params(
            self.win.camera_controls.gain(),                 
            self.win.camera_controls.exposure_ms(),
        )
        self._refresh_dark_reference("Camera params changed — dark cleared")

    def _on_bin_applied(self, bin_value: int):
        self._camera_bin = int(bin_value)
        self.win.camera_controls.set_selected_bin(bin_value)
        self.win.reset_sharpness_scale()
        self._refresh_dark_reference("Bin changed — dark cleared")
        if not self._saturation_measuring:               # the measurement's bins are not the user's
            self._schedule_settings_save("default_bin")      # bins change only on the user's request
        self._refresh_saturation_card()

    def _on_params_applied(self):
        # Sent by the worker before any sharpness score of the new frames.
        self.win.reset_sharpness_scale()
        self._refresh_saturation_card()

    def _on_bin_failed(self, requested: int, message: str):
        """The camera refused the bin: it keeps running on the previous one."""
        actual = int(self.backend.current_bin)
        logger.error("Bin %d not applied (still bin %d): %s", requested, actual, message)
        self._camera_bin = actual
        self.win.camera_controls.set_selected_bin(actual)
        self.win.set_status(f"Bin {requested} failed: {message}")
        self._refresh_dark_reference("Bin unchanged — dark cleared")

    def _on_params_failed(self, message: str):
        logger.error("Camera parameters not applied: %s", message)
        self.win.set_status(f"Camera parameters failed: {message}")

    def apply_bin(self, *_):
        if self.state == self.SCANNING:
            return
        try:
            new_bin = self.win.selected_bin()
            self.preview_thread.request_bin(new_bin)
            # The frame size changes only once the worker has applied the bin:
            # the matching dark is looked up in _on_bin_applied.
            self.dark_reference = None
            self.backend.set_dark_reference(None, None)
            self.win.dark_panel.set_error("Switching bin…")
        except Exception as e:
            logger.exception("Failed to request bin change: %s", e)

    # ══════════════════════════════════════════════════════════════
    #  Wavelength range
    # ══════════════════════════════════════════════════════════════

    def _range_backend(self) -> str:
        """Key of this camera in the per-backend ``wavelength_range_nm`` setting."""
        return str(self.config.camera_backend).lower()

    def _on_wavelength_range_edited(self, *_):
        """The user committed a range edit (toggle, Enter or focus leaving Start/End): queue it."""
        if self.preview_thread is None:
            return                              # window closing: cleanup already stopped the worker
        requested = self.win.requested_wavelength_range()
        if requested == self._range_requested:
            return                              # focus left without a change
        if self.state == self.SCANNING:
            self.win.set_wavelength_range(self._range_requested)
            return
        if requested is not None and not requested[0] < requested[1]:
            self.win.set_wavelength_range(self._range_requested)
            self.win.set_status("Wavelength range: Start must be below End")
            return
        self.preview_thread.request_wavelength_range(requested)
        self._range_requested = requested
        self._range_dirty = True

    def _on_wavelength_range_applied(self, info: dict):
        """The worker reports the bins in use (after a range change or any binner fit)."""
        self._range_applied = info["range_nm"]
        bands = info["bands"]                   # None without a range: full-grid refits change nothing here
        if bands != self._range_bands:
            if self._range_bands != ():
                self.win.reset_sharpness_scale()     # the score is a mean over the binned frame
            self._range_bands = bands
        if self._range_dirty:
            if info["range_nm"] == self._range_requested:
                self._range_dirty = False
                self._range_saved = info["range_nm"]
                self._schedule_settings_save(RANGE_SETTING_KEY)
            # else: an older range; the user's edit is still queued
        else:
            self._range_requested = info["range_nm"]
            if self.win.requested_wavelength_range() != info["range_nm"]:
                self.win.set_wavelength_range(info["range_nm"])
        self.win.set_wavelength_range_axis(info)     # after the check state: unchecked shows the full span

    def _on_wavelength_range_failed(self, requested, message: str):
        """A range was refused, or cleared because it no longer fits the camera setting."""
        self.win.set_status(f"Wavelength range not applied: {message}")
        if self._range_dirty and requested == self._range_requested:
            self._range_dirty = False
            self._range_requested = self._range_applied
            self.win.set_wavelength_range(self._range_applied)

    def _wavelength_range_metadata(self) -> dict:
        """Range provenance of the bins in use, for the scan metadata (empty without a range)."""
        reader = getattr(self.preview_thread, "wavelength_range_metadata", None)
        return reader() if reader is not None else {}

    # ══════════════════════════════════════════════════════════════
    #  Preview frame handling
    # ══════════════════════════════════════════════════════════════

    def on_preview_frame(
        self, frame_data: np.ndarray, fps: float, timestamp: float,
    ):
        if self.preview_thread is None:
            return

        now = time.time()
        self.preview_frame_index += 1

        if frame_data is None:
            return

        # Before the dark branch: dark capture records this temperature with its frames.
        self._poll_temperature(now)

        # ★ DARK 1st — raw frame เข้า dark_lib ตรง
        if self.dark_lib.is_collecting:
            self._update_dark_capture(frame_data)
            return

        # ── normal path ──

        h, w = frame_data.shape

        if self.win.focus_roi_height_spin.maximum() != h:
            self.win.focus_roi_height_spin.setMaximum(h)
            if self.win.focus_roi_height() > h:
                self.win.set_focus_roi_height_value(h)
                self.viewer.set_focus_roi_height(h)

        self._last_spatial_height = h
        self._refresh_reference_overlay(h)

        wl = self.preview_thread.binner_lambda_out
        if wl is not None and len(wl) == w:
            self.current_wavelengths = wl
        elif self.current_wavelengths is None or len(self.current_wavelengths) != w:
            self.current_wavelengths = np.arange(w, dtype=np.float32)

        if self.preview_frame_index == 1:
            logger.info(
                "Preview frame shape=%s dtype=%s min=%s max=%s",
                frame_data.shape, frame_data.dtype,
                frame_data.min(), frame_data.max(),
            )

        if self.enable_live_image and now - self.last_display_update > 0.03:
            self.viewer.set_image(frame_data)
            self.last_display_update = now

        self.win.set_fps(fps)
        self.win.set_frame_index(self.preview_frame_index)

        self._update_live_spectrum(frame_data, now)
        self._update_live_histogram(frame_data, now)
        self._show_saturation_cost(now)

        if self.recording:
            # Cube frames are recorded per camera frame in the worker thread;
            # this (throttled) path only drives the live count and preview.
            self.win.set_recorded_count(self.preview_thread.recorded_count())
            self._check_recording_stop()

        if self.profile_frame_ms > 0:
            elapsed_ms = (time.monotonic() - timestamp) * 1000.0
            if elapsed_ms >= self.profile_frame_ms:
                logger.warning(
                    "Slow GUI frame: %.1f ms state=%s recording=%s "
                    "frames=%d fps=%.1f shape=%s",
                    elapsed_ms, self.state, self.recording,
                    len(self.session.images), fps, frame_data.shape,
                )

    def _on_saturation_ceiling(self, ceiling):
        self.saturation_ceiling = ceiling

    def _ceiling_for(self, frame_data: np.ndarray):
        ceiling = self.saturation_ceiling
        if ceiling is None or ceiling.shape != frame_data.shape[:2]:
            return None
        return ceiling

    def _update_live_spectrum(self, frame_data: np.ndarray, now: float):
        if frame_data is None or frame_data.ndim != 2:
            return

        spatial_h, _ = frame_data.shape
        selected_y = max(0, min(spatial_h - 1, self.viewer.selected_y()))
        self.viewer.set_selected_y(selected_y)

        if self.enable_live_spectrum and now - self.last_spectrum_update > 0.03:
            spectrum = spectrum_from_corrected_row(frame_data, selected_y)
            ceiling = self._ceiling_for(frame_data)
            self.win.live_line_spectrum.update_spectrum(
                spectrum, wavelengths=self.current_wavelengths,
                ceiling=None if ceiling is None else ceiling[selected_y],
            )
            self.last_spectrum_update = now

        self.win.set_selected_y_label(selected_y)

    def _on_sharpness_ready(self, score: float):
        self.win.set_sharpness_score(score)

    def _update_live_histogram(self, frame_data: np.ndarray, now: float):
        """At most every ``HISTOGRAM_UPDATE_INTERVAL_SEC``: the Clipped numbers from the engine's
        basic detection (its mailbox: every raw frame, peak kept in the engine) and the
        histogram bars of the displayed frame."""
        if now - self.last_histogram_update < HISTOGRAM_UPDATE_INTERVAL_SEC:
            return
        self.last_histogram_update = now
        self._show_raw_saturation()
        if frame_data is None or frame_data.ndim != 2 or not self.enable_histogram:
            return
        try:
            self.win.histogram.update_histogram(frame_data, ceiling=self._ceiling_for(frame_data))
        except Exception as e:
            logger.warning("Histogram update failed: %s", e)

    def _show_raw_saturation(self):
        """Hand the newest basic-detection stats to the Clipped tile."""
        latest = getattr(self.preview_thread, "latest_raw_saturation", None)
        show = getattr(self.win.histogram, "set_raw_saturation", None)
        if latest is None or show is None:
            return
        try:
            show(latest())
        except Exception as e:
            logger.warning("Clipped update failed: %s", e)

    def _reset_saturation_peak(self):
        """The Clipped tile's max was reset (its button, Start scan): the engine's peak too."""
        reset = getattr(self.preview_thread, "reset_saturation_peak", None)
        if reset is not None:
            reset()

    def on_preview_error(self, msg: str):
        """A failure reported by the acquisition worker.

        Most are not fatal (one frame could not be read, a Smile model did not load): the
        live preview goes on, so the state is kept and the message goes to the status line.
        A scan running at that moment has lost a frame, so it is stopped like Stop does:
        the recorder is disarmed and the frames recorded so far become the cube. A fatal
        error also ends the worker thread; ``_on_preview_thread_finished`` handles that.
        """
        logger.error("Preview error: %s", msg)
        self._last_preview_error = msg
        if self.state == self.SCANNING:
            self.stop_scan_manually()
            self._scan_end_reason = f"Camera error - scan stopped, frames so far kept: {msg}"
            self.win.set_status(self._scan_end_reason)
        else:
            self.win.set_status(f"Camera error: {msg}")

    def _on_preview_thread_finished(self):
        """The acquisition worker ended without ``cleanup``: a fatal error stopped the camera.

        A running scan keeps the frames recorded before the failure; the state becomes
        ``ERROR`` (no new scan) until the Scan window is reopened.
        """
        if self._closing:
            return
        if self.state == self.SCANNING:
            self.stop_scan_manually()
        self._set_state(self.ERROR)
        reason = self._last_preview_error or "acquisition stopped"
        self.win.set_status(f"Camera stopped: {reason} - reopen the Scan window")

    # ══════════════════════════════════════════════════════════════
    #  Scan control
    # ══════════════════════════════════════════════════════════════

    def start_scan(self):
        """Begin a scan sequence.
        (Process mode: refused with a message - recording through the process follows in 2B.4.)

        Lifecycle:
            1. Guard — reject if dark capture is in progress
            2. Guard — reject unless currently in PREVIEW state, and while a
            wavelength range or bin change is still being applied (status message;
            also after a fatal camera error, state ERROR)
            3. Ask Save / Discard / Cancel if the last result was never exported
            (``ScanWindow.confirm_discard_result``)
            4. Clear previous recording buffers (binned frames, saturation,
            full-res spectrograms)
            5. Arm preview thread for scan mode — full-res spectrogram capture
            is gated by the user checkbox (keep_spectrogram)
            6. Transition to SCANNING and start the motion stage

        The recording flag stays *False* until ``on_stage_started`` fires;
        this prevents the first frames from being captured before the stage
        has actually begun moving.
        """
        if self.dark_lib.is_collecting:
            self.win.dark_panel.set_error("Finish dark capture first")
            return
        if self._saturation_measuring:
            self.win.set_status("Saturation level measurement running - finish or cancel it first")
            return
        if self._saturation_restore_problem:
            self.win.set_status(f"Camera not restored after the saturation measurement "
                                f"({self._saturation_restore_problem}) - reopen the Scan window")
            return
        if self.state == self.ERROR:
            self.win.set_status("Camera stopped - reopen the Scan window to scan again")
            return
        if self.state != self.PREVIEW:
            return
        if self.stage is not None:
            logger.warning("Stage is still stopping or returning home")
            return
        if getattr(self.preview_thread, "wavelength_range_pending", False):
            # Started now, the scan would record the previous range (changes are refused while scanning).
            self.win.set_status("Wavelength range is being applied - press Start again")
            return
        if getattr(self.preview_thread, "bin_pending", False):
            # Started now, the bin would be applied mid-scan (two frame widths in one cube).
            self.win.set_status("Bin change is being applied - press Start again")
            return
        if getattr(self.preview_thread, "params_pending", False):
            # Started now, the exposure would change mid-scan and the memory be planned for the old frame rate.
            self.win.set_status("Gain / exposure change is being applied - press Start again")
            return
        # A new scan replaces the last result; ask first if it was never exported.
        confirm = getattr(self.win, "confirm_discard_result", None)   # absent on test windows
        if confirm is not None and not confirm("Starting a new scan"):
            return
        # the last result goes now (as the question said), not when the new cube replaces it: its
        # cube and raw spectrogram would otherwise stay in RAM through the whole next scan
        release = getattr(self.win, "release_result", None)
        if release is not None:
            release()

        # ── reset buffers ─────────────────────────────────────
        self._raw_metadata = self._collect_raw_metadata()
        start_temp = valid_temperature(self._last_temp)
        self._scan_temps = [] if start_temp is None else [start_temp]
        self._scan_end_reason = ""
        self.session.begin()
        self._release_heap("Start")
        self.win.set_recorded_count(0)
        self.win.set_line_rate(None)            # the last scan's, until this one ends
        clear_clipping = getattr(self.win, "set_scan_clipping", None)
        if clear_clipping is not None:
            clear_clipping(None)                 # the last scan's raw clipping, until this one ends
        self._set_recording(False)
        # Frame-by-frame radiometric calibration: the reference is chosen now, for the whole scan,
        # and latched with the recording (all frames reflectance, or all counts).
        self._frame_calibration, calibration_note = self._plan_frame_calibration(start_temp)

        # ── arm preview thread ────────────────────────────────
        self.preview_thread.set_scanning(True)
        self.preview_thread.set_keep_spectrogram(
            self.win.camera_controls.keep_spectrogram()
        )

        # ── state transition + stage launch ───────────────────
        warnings = self.calibration_warnings()
        self._scan_incomplete = ""
        self._set_state(self.SCANNING)
        show_calibration = getattr(self.win, "set_scan_calibration", None)   # absent on test windows
        if show_calibration is not None and calibration_note is not None:
            show_calibration(*calibration_note)
        if self._begin_memory_preparation(warnings):
            return              # the stage starts once the frame storage is ready (_on_memory_ready)
        if self.state != self.SCANNING:
            return              # refused: not enough memory (back in PREVIEW, status says why)
        self._launch_stage(warnings)

    def _launch_stage(self, warnings):
        """Start the motion stage of the scan that ``start_scan`` set up (frame storage, when
        preallocated, is ready by now)."""
        self._create_and_start_stage()
        if warnings and self.state == self.SCANNING:   # not blocking; the cube header records them too
            logger.warning("Scan started with calibration warnings: %s", "; ".join(warnings))
            show = getattr(self.win, "set_calibration_warning", None)   # absent on test windows
            if show is not None:
                show(f"{len(warnings)} calibration warning{'s' if len(warnings) > 1 else ''}: "
                     + "; ".join(warnings))

    # ── frame storage (record_storage = "preallocated") ───────────────

    def _recording_plan(self, factors=None, keep_raw=None, reclaim=False):
        """``(plan, problem)`` for the scan about to start: the frame storage to reserve
        (``frame_store.RecordingPlan`` with its memory budget) or ``None`` (record dynamically:
        no frame or frame rate known yet), and why the scan must not start (``None`` = it may).

        Args:
            factors: The factors the recording is multiplied by (float32 frames), or ``None``.
            keep_raw: Keep Spectrogram; ``None`` = the checkbox.
            reclaim: Count the previous scan's record blocks still held (by the cube preview) as
                free: they are let go before the storage is allocated. Raw blocks still held
                (a save under way; Start has closed the viewers) stay counted as used.
        """
        layout_of = getattr(self.preview_thread, "recording_layout", None)
        layout = layout_of() if layout_of is not None else None
        rate = (self.preview_thread.correction_info() or {}).get("frame_rate_hz") if layout is not None else None
        estimate = getattr(self.preview_thread, "frame_rate_estimate", None)
        if layout is not None and not rate and estimate is not None:
            rate, source = estimate()          # a camera that does not report its rate (POA): measured
            if rate:
                logger.info("Frame storage: frame rate %.1f Hz %s between frames", rate, source)
        if layout is None or not rate:
            what = "no frame processed" if layout is None else "camera frame rate unknown"
            if self.process_mode:           # nothing records dynamically across processes: wait for the first frames
                return None, f"{what} yet (the acquisition process records into shared memory it prepares from them)"
            logger.warning("Frame storage: %s yet - this scan records dynamically", what)
            return None, None
        if keep_raw is None:
            keep_raw = bool(self.win.camera_controls.keep_spectrogram())
        seconds = float(self.win.expected_scan_seconds())
        height, bins = layout["binned_shape"]
        if factors is not None:
            record = frame_store.StreamLayout(tuple(np.shape(factors)), "float32")
        else:
            record = frame_store.StreamLayout((height, bins), "uint16", rows=tuple(layout["rows"]))
        raw = frame_store.StreamLayout(layout["raw_shape"], layout["raw_dtype"]) if keep_raw else None
        cfg = self.config
        max_locked_mib = float(getattr(cfg, "record_max_locked_mib", 0.0) or 0.0)
        plan = frame_store.make_plan(
            record, raw, seconds, float(rate),
            margin=float(getattr(cfg, "record_margin", frame_store.DEFAULT_MARGIN)),
            block_mib=float(getattr(cfg, "record_block_mib", frame_store.DEFAULT_BLOCK_MIB)),
            slot_policy=(frame_store.SLOT_STRICT if self.process_mode       # a late frame cannot leave shared memory
                         else str(getattr(cfg, "record_slot_policy", frame_store.SLOT_STRICT))),
            lock_policy=str(getattr(cfg, "record_lock_policy", frame_store.LOCK_PREFERRED)),
            max_locked_bytes=None if max_locked_mib <= 0 else int(max_locked_mib * 2 ** 20))
        if self.process_mode:
            # the previous scan's frames are mapped from the acquisition process's blocks: those still held here
            # (by the cube preview) come back when it lets them go, the raw ones (a viewer, a save) do not
            held = self.preview_thread.held_bytes
            snapshot = frame_store.REGISTRY.snapshot()
            estimate = frame_store.estimate_memory(plan, reclaim=reclaim,
                                                   outstanding=snapshot["mapped_bytes"] + held(),
                                                   reclaimable=held("record") + held("journal"))
        else:
            estimate = frame_store.estimate_memory(plan, reclaim=reclaim)
        problem = frame_store.capacity_problem(estimate)
        logger.info("Scan memory plan: %.1f s at %.1f Hz = %d frames + %d margin, %s; %s",
                    seconds, float(rate), plan.expected_frames, plan.reserve_frames - plan.expected_frames,
                    "reflectance" if factors is not None else "counts",
                    estimate.describe() + ("" if raw is None else " (Keep Spectrogram)"))
        if problem:
            longest = frame_store.max_seconds(plan, estimate)
            hint = "" if longest is None else f"; about {longest:.0f} s fits"
            if raw is not None:
                hint += " (less memory without Keep Spectrogram)"
            return None, f"{problem}{hint}"
        return frame_store.with_budget(plan, estimate), None

    def _begin_memory_preparation(self, warnings) -> bool:
        """Reserve the scan's frame storage in the background (preallocated recording); the stage
        starts when it is ready. Returns True when the preparation runs; False to start the stage
        now (dynamic recording) or when the scan was refused (state back to PREVIEW)."""
        if _storage_mode(self) != "preallocated" or self.preview_thread is None:
            return False
        if getattr(self.session, "reference_preview_id", None) is not None and not self.process_mode:
            return False        # a visual-selection scan keeps RGB columns only: recorded dynamically
        factors = getattr(self._frame_calibration, "factors", None)
        try:
            # first counting the last scan's frames as free: on refusal its preview stays
            plan, problem = self._recording_plan(factors, reclaim=True)
            if problem and self._offer_cancel_saves(problem):
                plan, problem = self._recording_plan(factors, reclaim=True)    # the save let its frames go
            if plan is not None and not problem:
                # the last scan's frames go now, before the new blocks (the viewer keeps its cube)
                self._show_in_cube_preview([])
                self._release_heap("last scan's frames let go")
                plan, problem = self._recording_plan(factors)
        except Exception as exc:
            logger.exception("Scan memory plan failed")
            plan, problem = None, None
            self.win.set_status(f"Frame storage unavailable ({exc}) - recording dynamically")
        if problem:
            self._abort_scan_start(f"Scan not started - {problem}")
            return False
        if plan is None:
            return False
        prep = self.preview_thread.memory_preparation(plan) if self.process_mode else MemoryPreparation(plan)
        prep.progress.connect(lambda done, total, p=prep: self._on_memory_progress(p, done, total))
        prep.ready.connect(lambda storage, p=prep: self._on_memory_ready(p, storage))
        prep.failed.connect(lambda message, p=prep: self._on_memory_failed(p, message))
        prep.cancelled.connect(lambda p=prep: self._on_memory_cancelled(p))
        self._preparation, self._preparation_warnings = prep, tuple(warnings or ())
        self.win.set_status(f"Preparing memory for the scan... ({plan.reserve_bytes / 1e9:.1f} GB)")
        prep.start()
        return True

    def _offer_cancel_saves(self, problem: str) -> bool:
        """The scan does not fit while a save of the last raw spectrogram still holds its blocks
        (the save goes on with its own reference unless cancelled): let the user choose to
        cancel it. True when it was cancelled and the scan may be planned again."""
        offer = getattr(self.win, "offer_cancel_saves", None)        # absent on test windows
        held = (self.preview_thread.held_bytes("raw") if self.process_mode
                else frame_store.REGISTRY.snapshot()["mapped_by_kind"].get("raw", 0))
        return bool(offer is not None and held > 0 and offer(problem, held))

    def _on_memory_progress(self, prep, done, total):
        if prep is self._preparation and total:
            self.win.set_status(f"Preparing memory for the scan... {100 * done / total:.0f} % "
                                f"({done / 1e9:.1f} of {total / 1e9:.1f} GB)")

    def _on_memory_ready(self, prep, storage):
        if prep is not self._preparation or self.state != self.SCANNING or self._closing:
            storage.close()                     # cancelled meanwhile: let the memory go
            return
        self._preparation = None
        try:
            logger.info("Scan memory prepared: %s", storage.describe())
            self.preview_thread.prepare_recording(storage)
        except Exception as exc:              # never let a slot raise: Qt would end the application
            logger.exception("Prepared frame storage could not be handed over")
            storage.close()
            self._abort_scan_start(f"Scan not started - frame storage: {exc}")
            return
        try:
            # provenance of the scan as its stage starts (the preparation may have taken seconds)
            self._raw_metadata = self._collect_raw_metadata()
            start_temp = valid_temperature(getattr(self, "_last_temp", None))
            if start_temp is not None:
                self._scan_temps = [start_temp]
        except Exception:
            logger.debug("Scan start metadata not refreshed", exc_info=True)
        warnings, self._preparation_warnings = self._preparation_warnings, ()
        reserved = storage.record.reserved_bytes + (storage.raw.reserved_bytes if storage.raw is not None else 0)
        if storage.locks.failures:
            self.win.set_status("Scan memory not fully locked against swap: " + "; ".join(storage.locks.failures))
        else:
            self.win.set_status(f"Scan memory ready ({reserved / 1e9:.1f} GB, {storage.locks.status(reserved)})")
        self._launch_stage(list(warnings))

    def _on_memory_failed(self, prep, message):
        if prep is not self._preparation:
            return
        self._preparation = None
        self._abort_scan_start(f"Scan not started - frame storage: {message}")

    def _on_memory_cancelled(self, prep):
        if prep is self._preparation:           # cancelled by someone else than Stop (cleanup)
            self._preparation = None
            self._abort_scan_start("Scan cancelled while preparing memory")

    def _cancel_memory_preparation(self, message="Scan cancelled while preparing memory") -> bool:
        """Stop a preparation that runs (Stop pressed, camera error): back to PREVIEW. Returns
        True when there was one."""
        prep, self._preparation = self._preparation, None
        if prep is None:
            return False
        prep.cancel()
        self._abort_scan_start(message)
        return True

    @staticmethod
    def _release_heap(reason: str) -> None:
        """Collect garbage, then give the C heap's free memory back to the OS (glibc malloc_trim):
        what an earlier scan freed then counts as free RAM when this one is planned."""
        gc.collect()
        before = memory_guard.available_bytes()
        if memory_guard.trim_heap():
            after = memory_guard.available_bytes()
            if before is not None and after is not None:
                logger.info("Memory released (%s): %.2f GB more free", reason, (after - before) / 1e9)

    def _abort_scan_start(self, message):
        """Undo ``start_scan`` before the stage moved (no frames recorded): back to PREVIEW."""
        logger.warning("%s", message)
        if self.preview_thread is not None:
            self.preview_thread.prepare_recording(None)
            self.preview_thread.set_scanning(False)
            self.preview_thread.set_keep_spectrogram(False)
        self._frame_calibration = None
        self._preparation_warnings = ()
        self._hide_scan_calibration_note()
        request_id = self.session.fail()
        if request_id is not None and self.reference_preview_failed is not None:
            self.reference_preview_failed(request_id, message)
        self._set_state(self.PREVIEW)
        self.win.set_status(message)

    def _check_recording_stop(self):
        """A preallocated recording that stopped itself (no free slot, strict policy): stop the
        scan like Stop does and keep its frames as an incomplete scan."""
        reason_of = getattr(self.preview_thread, "recording_stop_reason", None)
        reason = reason_of() if reason_of is not None else None
        if not reason or self.state != self.SCANNING or self._scan_incomplete:
            return
        self._scan_incomplete = reason
        self.stop_scan_manually()
        self._scan_end_reason = f"Scan stopped, incomplete: {reason} - frames so far kept"
        self.win.set_status(self._scan_end_reason)

    # ── radiometric calibration of the frames ───────────────────────

    def scan_reference_metadata(self, at_start=False, start_temperature_c=None) -> dict:
        """The metadata a radiometric reference key is built from (``ReferenceKey.from_scan``):
        the scan's raw metadata, its export-header metadata (corrections, Smile, wavelength
        calibration, temperatures) and the bit depth recorded at its start.

        Args:
            at_start: True for the scan that is starting: the corrections are the current ones and
                the only temperature is ``start_temperature_c`` (none when the camera gave no
                reading; the last scan's temperatures are always left out). False: the scan that
                has ended (``last_scan_header``).
            start_temperature_c: Sensor temperature at the start (``at_start`` only), or ``None``.
        """
        raw = dict(getattr(self, "_raw_metadata", None) or {})
        if not at_start:
            header = dict(self.last_scan_header)
        else:
            header = {k: v for k, v in self._scan_header_metadata().items()
                      if not k.startswith("sensor_temperature_c")}
            if start_temperature_c is not None:
                header["sensor_temperature_c_start"] = start_temperature_c
        meta = {**raw, **header}
        meta.update({k: raw[k] for k in ("bit_depth", "sensor_bit_depth", "full_scale") if raw.get(k) is not None})
        return meta

    def _plan_frame_calibration(self, start_temp):
        """The reference multiplied into every frame of the scan that is starting, while *Auto
        radiometric calibration* is ticked and an active reference of this camera fits the setting.

        Returns:
            ``(frame calibration or None, (state, text) for the scan window or None)``.
        """
        box = getattr(self.win, "auto_radiometric_box", None)
        profile = getattr(self, "camera_profile", None)
        flat_switch = getattr(self.win, "flatfield_enabled", None)       # absent: flat-field as before (in the reference)
        flat_on = True if flat_switch is None else bool(flat_switch())
        if profile is None or self.session.reference_preview_id is not None:   # a visual-selection scan stays in counts
            return None, None
        if box is None or not box.isChecked():
            # no reflectance: the flat-field profile alone evens the counts along the slit
            return self._plan_flatfield_frame(start_temp) if (flat_switch is not None and flat_on) else (None, None)
        try:
            from modules.radiometric import RadiometricReferenceStore
            from modules.radiometric.auto import plan_frame_calibration
            plan, frame = plan_frame_calibration(
                RadiometricReferenceStore(profile.radiometric_folder),
                self.scan_reference_metadata(at_start=True, start_temperature_c=start_temp),
                self.preview_thread.binner_lambda_out, self._last_spatial_height or None)
        except Exception as exc:
            logger.exception("Radiometric references cannot be read")
            return None, ("failed", f"This scan: recorded in counts - references cannot be read ({exc})")
        without_flat = ""
        if frame is not None and not flat_on:
            frame, without_flat = self._without_flatfield(frame)
        if frame is not None:
            problem = self._frame_calibration_memory_problem(frame.factors.shape)
            if problem:      # recorded in counts (half the memory); calibrated after it if that fits
                return None, ("not_applied", f"This scan: recorded in counts - {problem}")
            logger.info("Scan calibrated frame by frame with radiometric reference %s%s", frame.reference.id,
                        without_flat)
            return frame, ("working", f"This scan: calibrated frame by frame with {frame.reference.id}{without_flat}")
        if plan.ok:      # factors with NaN (bands outside the table): calibrated after the scan
            return None, ("working", f"This scan: recorded in counts, calibrated with {plan.reference.id} "
                                     "after it (its factors have bands without reflectance)")
        if plan.wanted:
            return None, ("not_applied", f"This scan: recorded in counts - {plan.summary()}")
        return None, None

    def _flatfield_store(self):
        profile = getattr(self, "camera_profile", None)
        if profile is None:
            return None
        from modules.flatfield import FlatFieldStore
        return FlatFieldStore(profile.flatfield_folder)

    def _plan_flatfield_frame(self, start_temp):
        """Flat-field switched on without radiometric calibration: every frame of the scan is
        divided by the newest flat-field profile that fits (counts evened along the slit; the counts
        are rebuilt exactly when asked for). Returns ``(frame or None, note or None)``."""
        try:
            from modules.flatfield import evening_factors
            from modules.radiometric import ReferenceKey
            store = self._flatfield_store()
            if store is None:
                return None, None
            key = ReferenceKey.from_scan(self.scan_reference_metadata(at_start=True, start_temperature_c=start_temp),
                                         self.preview_thread.binner_lambda_out, self._last_spatial_height or None)
            match = store.find(key)
            if not match.ok:
                return None, (("not_applied", f"This scan: counts, not flat-fielded - {match.reason()}")
                              if match.rejected else None)
            factors = evening_factors(match.profile.profile())
        except Exception as exc:
            logger.exception("Flat-field profiles cannot be read")
            return None, ("failed", f"This scan: counts, not flat-fielded - profiles cannot be read ({exc})")
        problem = self._frame_calibration_memory_problem(factors.shape)
        if problem:
            return None, ("not_applied", f"This scan: counts, not flat-fielded - {problem}")
        logger.info("Scan flat-fielded frame by frame with %s", match.profile.id)
        return (FlatFieldFrame(match.profile, factors),
                ("working", f"This scan: flat-fielded frame by frame with {match.profile.id} (counts evened, "
                            "no reflectance)"))

    def _without_flatfield(self, frame):
        """Flat-field switched off with radiometric calibration on: the reference's factors with its
        flat-field profile taken out, the same for every slit row. A reference made without a
        profile is returned as it is.

        The factors are ``scale / F`` with ``scale = R / mean_ROI(c / F)``, and ``F`` has median 1
        over the whole slit, not 1 at the reference target. ``factors x F`` alone (``scale``) would
        give ``R x F_ROI`` on the target itself; dividing by ``F_ROI``, the mean of ``F`` over the
        ROI pixels per band, keeps the target's rows at ``R`` (as a reference fitted without a
        profile: right on the target, the falloff along the slit left in).

        ``F`` is the copy kept with the reference (``flatfield.npy``); a reference stored before
        that has only its id, and ``F`` is read from the flat-field store, checked against the
        factors the same way."""
        flat_id = frame.reference.info.get("flatfield")
        if not flat_id:
            return frame, ""
        try:
            from modules.radiometric.reference import check_flatfield_fits
            kept = getattr(frame.reference, "flatfield", None)
            flat = kept() if kept is not None else None
            if flat is None:                                  # an older reference: the store's copy
                flat = check_flatfield_fits(frame.factors, self._flatfield_store().load(flat_id).profile())
            flat = np.asarray(flat, np.float64)
            per_row = frame.reference.roi_mask().sum(axis=1).astype(np.float64)   # ROI pixels per slit row
            if per_row.shape != (flat.shape[0],) or per_row.sum() <= 0:
                raise ValueError("the reference's ROI does not fit its factors")
            flat_at_roi = per_row @ flat / per_row.sum()                          # (bands,)
            factors = (np.asarray(frame.factors, np.float64) * flat / flat_at_roi[None, :]).astype(np.float32)
            if not np.all(np.isfinite(factors)) or np.any(factors <= 0):
                raise ValueError("the profile does not fit the reference")
        except Exception as exc:
            logger.warning("Flat-field %s cannot be taken out of %s: %s", flat_id, frame.reference.id, exc)
            return frame, f" (flat-field kept: {flat_id} unreadable)"
        from modules.radiometric.auto import FrameCalibration
        factors.setflags(write=False)
        return FrameCalibration(frame.plan, factors), f" without its flat-field {flat_id}"

    def _frame_calibration_memory_problem(self, factor_shape):
        """Why the expected scan should not be recorded as float32 reflectance (``None`` = it may):
        its frames and its cube then take twice the memory of counts. The frame count is estimated
        from the stage move and the camera frame rate; unknown -> no refusal (``finish_scan`` still
        falls back to counts when the cube does not fit)."""
        try:
            if _storage_mode(self) == "preallocated":
                # what the preallocated float32 recording would really take (blocks, cube, raw stack);
                # no frame layout known yet: the estimate below
                plan, problem = self._recording_plan(np.ones(tuple(factor_shape), np.float32), reclaim=True)
                if plan is not None or problem:
                    return problem
            from modules.radiometric.auto import memory_problem
            seconds = float(self.win.expected_scan_seconds())
            rate = (self.preview_thread.correction_info() or {}).get("frame_rate_hz")
            if not rate or seconds <= 0:
                return None
            frames = int(seconds * float(rate)) + 1
            lines, bands = factor_shape
            return memory_problem((lines, 2 * frames, bands))   # float32 frames + float32 cube
        except Exception:
            logger.debug("Scan memory estimate unavailable", exc_info=True)
            return None

    @staticmethod
    def _frames_to_counts(frames, factors):
        """Turn reflectance frames back into counts in place (exact), one frame at a time, so each
        float32 frame is freed as it is replaced (the list is shared with the session and preview)."""
        from modules.radiometric.auto import counts_from_reflectance
        for i, frame in enumerate(frames):
            if frame.dtype == np.float32:
                frames[i] = counts_from_reflectance(frame, factors)

    def _finish_frame_calibration(self, frames):
        """Check the frame-by-frame calibration of the scan that ended (final key, mean sensor
        temperature) and hand back ``(frames, calibration)``: the reflectance frames and the scan
        window's calibration, or ``None`` with the frames turned back into counts (exactly, in place)
        when the reference may not stay applied or a frame could not be multiplied."""
        frame_cal, self._frame_calibration = self._frame_calibration, None
        if frame_cal is None:
            return frames, None
        from modules.radiometric.auto import AUTO_FRAME_MODE, finish_frame_calibration
        recorder = getattr(self.preview_thread, "recorder", None)
        error = getattr(recorder, "factor_error", None)
        if isinstance(frame_cal, FlatFieldFrame):
            if error or any(f.dtype != np.float32 for f in frames):
                logger.warning("Frame-by-frame flat-field with %s dropped: %s", frame_cal.profile.id,
                               error or "some frames were recorded in counts")
                self._frames_to_counts(frames, frame_cal.factors)
                return frames, None
            header = {"flatfield_profile": frame_cal.profile.id, "flatfield_mode": FLATFIELD_FRAME_MODE}
            return frames, {"header": header, "factors": frame_cal.factors, "kind": "flatfield",
                            "text": f"Last scan: flat-fielded with {frame_cal.profile.id}, frame by frame "
                                    "(counts evened, no reflectance)"}
        try:
            plan, problems = finish_frame_calibration(frame_cal, self.scan_reference_metadata())
        except Exception as exc:                    # never leave reflectance frames unlabelled
            logger.exception("Frame-by-frame calibration check failed")
            plan, problems = None, [f"the check failed ({exc})"]
        if error or any(f.dtype != np.float32 for f in frames):
            problems = [error or "some frames were recorded in counts"]
        if problems:
            logger.warning("Frame-by-frame calibration with %s dropped: %s", frame_cal.reference.id,
                           "; ".join(problems))
            self._frames_to_counts(frames, frame_cal.factors)
            return frames, None
        header = plan.header_fields()
        header["reflectance_reference_mode"] = AUTO_FRAME_MODE
        return frames, {"header": header, "factors": frame_cal.factors,
                        "text": f"Last scan: {plan.summary()}, frame by frame"}

    def _hide_scan_calibration_note(self):
        """A scan ended without a cube: its "This scan: ..." line no longer applies."""
        show = getattr(self.win, "set_scan_calibration", None)   # absent on test windows
        if show is not None:
            show("off", "")

    def _collect_raw_metadata(self) -> dict:
        """Provenance of the scan that is starting (stored with the raw spectrogram)."""
        scan = {"stage_type": self.win.stage_type()}
        if scan["stage_type"] == "rotation":
            scan["degree"] = self.win.rotation_degree()
            scan["degree_per_second"] = self.win.rotation_speed_dps()
        elif scan["stage_type"] == "free":      # no stage: a timed scan
            scan["duration_s"] = self.win.free_duration_s()
        else:
            scan["distance_mm"] = self.win.linear_distance_mm()
            scan["speed_um_s"] = self.win.linear_speed_um_s()
        try:
            return build_raw_metadata(backend=self.backend, config=self.config, scan=scan,
                                      binning=self.preview_thread.binning_info(),
                                      pixel_pitch_um=self.camera_profile.pixel_pitch_um)
        except Exception:
            logger.exception("Could not collect scan metadata")
            return {}

    def _create_and_start_stage(self):
        try:
            stage_type = self.win.stage_type()
            self.stage = StageThread(stage_type=stage_type)
            self.stage.trim_extra_ms = float(getattr(self.config, "scan_trim_extra_ms", 0.0))
            self.stage.device = str(getattr(self.config, "stage_device", "") or "")

            if stage_type == "rotation":
                self.stage.degree_per_second = self.win.rotation_speed_dps()
                self.stage.degree = self.win.rotation_degree()
            elif stage_type == "linear":
                self.stage.distance_mm = self.win.linear_distance_mm()
                self.stage.speed_um_s = self.win.linear_speed_um_s()
            elif stage_type == "free":          # no stage: records for this many seconds
                self.stage.duration_s = self.win.free_duration_s()
            else:
                raise ValueError(f"Unsupported stage_type: {stage_type}")

            if hasattr(self.stage, "stagebefore"):
                self.stage.stagebefore.connect(self.on_stage_started)
            if hasattr(self.stage, "stageafter"):
                self.stage.stageafter.connect(self.on_stage_finished)

            self.stage.error.connect(self.on_stage_error)
            self.stage.returned_home.connect(self.on_stage_returned_home)
            self.stage.finished.connect(self.on_stage_thread_finished)

            if not hasattr(self.stage, "stagebefore"):
                self._set_recording(True)
                self.win.start_scan_clock()

            self.stage.start()

        except Exception as e:
            logger.exception("Failed to start stage: %s", e)
            self.on_stage_error(str(e))
            if self.stage is not None and not self.stage.isRunning():
                self.stage.deleteLater()
                self.stage = None

    def _set_recording(self, active: bool, start_ns=None):
        """Arm/disarm per-frame recording (GUI flag + worker buffer).

        ``start_ns``: host time before which the worker records no frame (the start of
        the stage's constant-speed window), or ``None``.
        """
        self.recording = bool(active)
        if self.preview_thread is not None:
            frame_cal = self._frame_calibration if self.recording else None
            if frame_cal is not None:
                # latched with the arming: every frame of this recording is multiplied
                self.preview_thread.set_recording(self.recording, start_ns=start_ns, factors=frame_cal.factors)
            else:
                self.preview_thread.set_recording(self.recording, start_ns=start_ns)
            if self.recording:
                # The live preview reads the recording's own list while it grows.
                self._show_in_cube_preview(self.preview_thread.live_recorded_frames())

    def _disarm_stage_recording(self):
        self._set_recording(False)
        self._frame_calibration = None          # the next scan chooses its own reference
        if self.preview_thread is not None:
            self.preview_thread.take_recorded_frames()  # discard
            self.preview_thread.take_recorded_raw()
        if self.preview_thread is not None:
            self.preview_thread.set_scanning(False)
            self.preview_thread.set_keep_spectrogram(False)

    def on_stage_started(self):
        if self.state == self.SCANNING:
            # The stage noted its move start before signalling, so frames taken while
            # it accelerates are not recorded at all (nor shown in the live preview).
            start_ns = self.stage.steady_window()[0] if self.stage is not None else None
            self._set_recording(True, start_ns)
            # status line: elapsed / expected move time, at the speed the stage runs
            self.win.start_scan_clock(self._note_achieved_speed())

    def _note_achieved_speed(self):
        """Store the scan speed the stage runs (read back from the controller once it set the
        scan speed) in the scan metadata next to the requested one, and return it (µm/s for
        the linear stage, deg/s for rotation), or ``None`` if the stage did not report it (and
        for a free scan, which has no stage)."""
        if self.stage is None or self.stage.stage_type == "free":
            return None
        key = "speed_um_s_achieved" if self.stage.stage_type == "linear" else "degree_per_second_achieved"
        achieved = getattr(self.stage, key, None)
        if achieved is not None and isinstance(getattr(self, '_raw_metadata', None), dict):
            self._raw_metadata[key] = achieved
        return achieved

    def _stage_returning_home(self) -> bool:
        """The stage thread is still running and will move a stage home (not a free scan,
        which has no stage: its thread ends right after the scan)."""
        stage = self.stage
        return stage is not None and stage.isRunning() and getattr(stage, "stage_type", None) != "free"

    def _free_scan_recorded_seconds(self):
        """Seconds a free scan (no stage) recorded: from its start to the end of its time, or to
        now when a Stop or a camera error ended it early (rounded to 1 ms); ``None`` for a stage
        scan or a free scan that never started."""
        stage = self.stage
        if stage is None or getattr(stage, "stage_type", None) != "free":
            return None
        start = getattr(stage, "motion_start_ns", None)
        if start is None:
            return None
        end = getattr(stage, "motion_end_ns", None) or time.perf_counter_ns()
        return round(max(0.0, (end - start) / 1e9), 3)

    def _take_line_rate(self):
        """The line rate the scan just taken reached, as ``(info, metadata)``.

        ``info`` is the acquisition thread's ``line_rate_info()`` (``{}`` when unknown), for the
        status bar. ``metadata`` are the scan-metadata / cube-header keys from it:
        ``line_rate_hz``, ``line_rate_source``, ``frames_missing`` (camera timestamps only) and,
        for a linear stage scan, ``along_track_step_um`` = stage speed (achieved, else set) /
        line rate: the along-track size of one line. A free scan has no known speed, so no step.
        """
        try:
            info = dict(self.preview_thread.line_rate_info() or {})
        except Exception:
            logger.debug("Line rate of the scan unavailable", exc_info=True)
            return {}, {}
        rate = info.get("line_rate_hz")
        if not rate:
            return {}, {}
        meta = {key: info[key] for key in ("line_rate_hz", "line_rate_source", "frames_missing",
                                           "frames_missing_by_id")
                if info.get(key) is not None}
        raw = getattr(self, "_raw_metadata", None) or {}
        if getattr(self.stage, "stage_type", None) == "linear":
            speed = raw.get("speed_um_s_achieved") or raw.get("speed_um_s")
            if speed:
                meta["along_track_step_um"] = float(speed) / float(rate)
        return info, meta

    def on_stage_finished(self):
        # v1 behavior: build the cube as soon as the scan move ends (endpoint or
        # manual stop). Return-home continues in the stage thread; start_scan
        # stays blocked until it has finished.
        self.finish_scan()
        if self._stage_returning_home():
            self.win.set_status("Cube ready — stage returning home")

    def on_stage_returned_home(self):
        reason, self._scan_end_reason = self._scan_end_reason, ""
        self.win.set_status(f"{reason} - stage returned home" if reason else "Stage returned home")

    def on_stage_error(self, message):
        logger.error("Stage failure: %s", message)
        if self.state == self.SCANNING:
            # Hardware failed before the scan move ended: motion is unknown,
            # so the partial recording is not published as a cube.
            self._disarm_stage_recording()
            self._set_state(self.PREVIEW)
            self._hide_scan_calibration_note()
            self.win.set_status(f"Stage error — scan discarded: {message}")
            request_id = self.session.fail()
            if request_id is not None and self.reference_preview_failed is not None:
                self.reference_preview_failed(request_id, message)
            QMessageBox.critical(self.win, "Stage Error", f"Scan discarded:\n{message}")
        else:
            # Failure after the cube was built (e.g. return-home): data stays.
            self.win.set_status(f"Stage error (scan data kept): {message}")
            QMessageBox.critical(self.win, "Stage Error", f"Scan data kept:\n{message}")

    def on_stage_thread_finished(self):
        stage = self.stage
        if stage is None:
            return
        logger.info("Stage thread finished: completed=%s failed=%s cancelled=%s",
                    stage.completed, stage.failed, stage.cancelled)
        if self.state == self.SCANNING:
            # Thread ended without stageafter (e.g. stopped while homing).
            if stage.failed:
                self.on_stage_error("Stage failed; partial scan was not published")
            else:
                self.finish_scan()
        self.stage = None
        stage.deleteLater()

    def stop_scan_manually(self):
        """v1 behavior: build the cube from the frames recorded so far, then
        let the stage return home in the background. While the scan's memory is still being
        prepared (the stage has not moved), the scan is cancelled instead."""
        if self._cancel_memory_preparation():
            return
        if self.state == self.SCANNING:
            if self.stage is not None:
                self.stage.request_stop()
            self.finish_scan()
            if self._stage_returning_home():
                self.win.set_status("Scan stopped — stage returning home")

    def _show_in_cube_preview(self, frames, shift=0):
        """Point the real-time cube preview at ``frames`` (read in place, never copied)."""
        if not self.enable_cube_preview:
            return
        wl = self.current_wavelengths
        preview = self.win.cube_preview
        preview.set_saturation_mask(None)       # a layer belongs to one finished scan only
        preview.set_frame_source(frames, wl.copy() if wl is not None else None, shift)

    def _offer_saturation_mask(self, frames):
        """Give the cube preview the finished scan's clipped pixels ("Show Mask"), line for line
        with ``frames`` (the cube's own list it now shows).

        Clipped lines: the button. Every line checked, none clipped: no button. Lines not checked
        and none clipped among the others: a greyed "Mask: not checked" with the reason (no
        verified saturation profile, ...), never taken for "nothing clipped". Tracking off: no
        button. Each outcome is logged (one line per scan).
        """
        if not self.enable_cube_preview or not frames:
            return
        saturation = self.last_scan_saturation
        if saturation is None:
            return                              # this acquisition thread does not track
        cost = saturation.get("cost") or {}
        if cost.get("tracking") is False:
            logger.info("Show Mask: Track Saturation was off for this scan")
            return
        records = saturation.get("records") or []
        preview = self.win.cube_preview
        total = len(frames)
        if len(records) != total:               # never pair a record with another line
            reason = f"{len(records)} saturation records for {total} lines"
            logger.warning("Show Mask: scan not checked - %s", reason)
            preview.set_saturation_not_checked(f"This scan was not checked for clipping\n{reason}")
            return
        from modules.saturation_mask import scan_clipped_map
        try:
            rows = int(np.shape(frames[0])[0])
            mask, unchecked = scan_clipped_map(records, rows)
        except Exception as exc:
            logger.exception("Saturation mask unavailable")
            preview.set_saturation_not_checked(f"This scan was not checked for clipping\n{exc}")
            return
        if mask.any():
            lines = int(np.count_nonzero(mask.any(axis=1)))
            pixels = int(np.count_nonzero(mask))
            tip = ("Clipped pixels of this scan in red (any band)\n"
                   f"{pixels:,} px ({100.0 * pixels / mask.size:.2f} %) on {lines:,} of {total:,} lines")
            if unchecked:
                tip += f"\n{unchecked:,} lines not checked (no mask there)"
            logger.info("Show Mask: %d px clipped on %d of %d lines (%d not checked)",
                        pixels, lines, total, unchecked)
            preview.set_saturation_mask(mask, tip)
            return
        if not unchecked:
            logger.info("Show Mask: no clipped pixel in %d checked lines", total)
            return
        reasons = cost.get("not_checked") or {}
        reason = max(reasons, key=reasons.get) if reasons else "no saturation record for these lines"
        logger.warning("Show Mask: %d of %d lines not checked - %s", unchecked, total, reason)
        checked = total - unchecked
        tip = f"{unchecked:,} of {total:,} lines not checked for clipping\n{reason}"
        if checked:
            tip += f"\nnone clipped in the {checked:,} lines checked"
        preview.set_saturation_not_checked(tip)

    def finish_scan(self):
        """Finalise a scan sequence and build the pushbroom cube.

        Lifecycle:
            1. Guard — only valid while in SCANNING state
            2. Disarm preview thread (stop spectrogram capture + recording)
            3. Transition back to PREVIEW
            4. Build the 3-D data cube from collected binned frames
            5. Attach wavelength axis (falls back to sequential indices
            if the LambdaBinner has not been fitted)
            6. Push saturation overlay and log any saturated frames

        The raw frames kept by Keep Spectrogram go to the scan window as a
        :class:`FrameSequence` over the recorded frames themselves (no stacked
        copy); the session lets go of its list. Start lets go of the result
        (``release_result``) before the next scan is planned.
        """
        if self.state != self.SCANNING:
            return

        # ── disarm preview thread ─────────────────────────────
        range_metadata = self._wavelength_range_metadata()     # the bins this scan recorded
        self.preview_thread.set_scanning(False)
        self.preview_thread.set_keep_spectrogram(False)
        # Keep only frames taken while the stage moved at constant speed (camera
        # timestamps, GenICam); a manual stop has no end time yet, so only the start
        # is trimmed then.
        window = self.stage.steady_window() if self.stage is not None else (None, None)
        images = self.preview_thread.take_recorded_frames(
            *window, reference_ns=getattr(self.stage, 'motion_start_ns', None))
        recorded_s = self._free_scan_recorded_seconds()     # the recorder has just been disarmed
        line_rate, line_rate_metadata = self._take_line_rate()     # of the kept frames
        self.last_scan_saturation = self._take_scan_saturation(len(images))
        saturation_metadata = self._take_scan_raw_saturation(len(images))
        raw = self.preview_thread.take_recorded_raw()
        memory_of = getattr(self.preview_thread, "memory_report", None)
        memory_report = memory_of() if memory_of is not None else {}
        memory_metadata = _memory_metadata(memory_report)
        if not self._scan_incomplete and memory_report.get("stop_reason"):
            # the recorder stopped itself before a display frame let _check_recording_stop see it
            self._scan_incomplete = memory_report["stop_reason"]
            self._scan_end_reason = f"Scan stopped, incomplete: {self._scan_incomplete} - frames so far kept"
            self.win.set_status(self._scan_end_reason)
        if self._scan_incomplete:
            memory_metadata.update(scan_incomplete=True, scan_incomplete_reason=self._scan_incomplete)
        self.win.set_recorded_count(len(images))     # the frames kept for the cube (after the trim)
        self.win.set_line_rate(line_rate)
        show_clipping = getattr(self.win, "set_scan_clipping", None)
        if show_clipping is not None:
            show_clipping(saturation_metadata)   # final scan statistics, apart from the live card

        # ── temperatures of this scan (cube header / spectrogram metadata) ──
        try:
            end_temp = valid_temperature(self.backend.get_temperature())
        except Exception:
            end_temp = None
        if end_temp is not None:
            self._scan_temps = [*self._scan_temps, end_temp]
        self.last_scan_temperatures = self._scan_temperature_metadata()
        if isinstance(getattr(self, '_raw_metadata', None), dict):
            self._raw_metadata.update(self.last_scan_temperatures)
            self._raw_metadata.update(range_metadata)
            if recorded_s is not None:
                self._raw_metadata["duration_s_recorded"] = recorded_s
            self._raw_metadata.update(line_rate_metadata)
            self._raw_metadata.update(saturation_metadata)
            self._raw_metadata.update(memory_metadata)
        self.last_scan_header = self._scan_header_metadata()
        # the saturation ceiling that applied to this scan (settings are locked while scanning; a
        # later dark / exposure / Smile change replaces the live one): a radiometric reference made
        # from this cube must use this one
        ceiling = getattr(self, "saturation_ceiling", None)
        self.last_scan_saturation_ceiling = None if ceiling is None else np.array(ceiling, copy=True)

        # ── state transition ──────────────────────────────────
        self._set_state(self.PREVIEW)
        if self.session.reference_preview_id is not None:
            # One column per recorded frame (the frames a cube would get), not per displayed frame.
            for frame in images:
                self.session.add_reference_column(select_rgb(frame, self.current_wavelengths))
        outcome = self.session.finish(images, raw)

        if outcome.kind in ("reference", "reference_failed"):
            # Visual-selection scan: publish a preview image, never a cube.
            self._frame_calibration = None
            self._hide_scan_calibration_note()
            self._publish_reference_outcome(outcome)
            return

        recorder = getattr(self.preview_thread, 'recorder', None)
        shift = recorder.last_trim[0] if recorder is not None else 0
        # Frames multiplied by a reference while recorded: checked again with the final metadata
        # (mean temperature) and against the free memory before the cube is shown or built; turned
        # back into counts (exactly, in place) when the reference may not stay or does not fit.
        calibration, note, units_changed = None, None, False
        if outcome.kind != "empty":
            had_frame_calibration = self._frame_calibration is not None
            images, calibration = self._finish_frame_calibration(images)
            if calibration is not None:
                problem = self._reflectance_cube_memory_problem(images, calibration["factors"])
                if problem:
                    self._frames_to_counts(images, calibration["factors"])
                    calibration, note = None, ("failed", f"Last scan: not calibrated - {problem}; "
                                                         "kept in counts (use Calibration)")
            units_changed = had_frame_calibration and calibration is None

        # The preview now shows the cube's own (trimmed) list; points and bands stay.
        self._show_in_cube_preview(images, shift)
        self._offer_saturation_mask(images)
        if units_changed:
            self._clear_preview_spectra()       # they were sampled from reflectance

        if outcome.kind == "empty":
            self._frame_calibration = None
            self._hide_scan_calibration_note()
            logger.warning("No frames recorded")
            return

        try:
            # ── build data cube ───────────────────────────────
            try:
                cube = create_pushbroom_cube_from_corrected(images)
            except MemoryError:
                if calibration is None:
                    raise
                # a float32 cube that does not fit: the scan survives in counts (half the size)
                self._frames_to_counts(images, calibration["factors"])
                calibration, note = None, ("failed", "Last scan: not calibrated - not enough memory for "
                                                     "the reflectance cube; kept in counts (use Calibration)")
                self._clear_preview_spectra()
                cube = create_pushbroom_cube_from_corrected(images)

            # ── wavelength axis ───────────────────────────────
            wavelengths = self.preview_thread.binner_lambda_out
            if wavelengths is None and self.current_wavelengths is not None:
                wavelengths = self.current_wavelengths.copy()

            if calibration is not None:
                self.win.set_cube_ready(cube, wavelengths, calibration=calibration)
            elif note is not None:
                self.win.set_cube_ready(cube, wavelengths, note=note)
            else:
                self.win.set_cube_ready(cube, wavelengths)

            if self.session.spectrograms:
                # the recorded frames themselves, not a stacked copy (FrameSequence): the
                # result, the viewer and a save worker hold them; nothing else does
                raw_frames = FrameSequence(self.session.spectrograms)
                self.session.spectrograms = []
                self.win.set_spectrogram_ready(raw_frames, getattr(self, '_raw_metadata', None))
            # ── saturation report ─────────────────────────────
            self._push_sat_overlay()
            n_sat = sum(1 for s in self.session.sat_per_frame if s.any())
            if n_sat > 0:
                logger.warning(
                    "Saturation: %d/%d frames affected",
                    n_sat, len(self.session.sat_per_frame),
                )

        except Exception as e:
            # The camera is fine: stay in PREVIEW so the next scan can start.
            logger.exception("Failed to create cube: %s", e)
            self._hide_scan_calibration_note()
            self.win.set_status(f"Cube could not be built: {e}")

    def _take_scan_raw_saturation(self, frames: int) -> dict:
        """Cube-header keys of the scan's raw clipping (basic detection of the kept frames, with
        the level and profile each was counted against); ``{}`` when the acquisition thread does
        not count."""
        take = getattr(self.preview_thread, "take_recorded_raw_counts", None)
        if take is None:
            return {}
        from modules.acquisition.saturation_tracking import scan_saturation_metadata
        try:
            return scan_saturation_metadata(take(), frames)
        except Exception:
            logger.exception("Scan saturation metadata unavailable")
            return {}

    def _take_scan_saturation(self, frames: int):
        """The saturation of the frames just taken: ``{'records', 'summary', 'cost'}`` (records
        index for index with the cube's lines, ``None`` = not checked; ``summary`` from
        :func:`modules.saturation_mask.scan_summary`; ``cost`` the tracker's scan totals), or
        ``None`` when the acquisition thread does not track saturation."""
        take = getattr(self.preview_thread, "take_recorded_saturation", None)
        if take is None:
            return None
        from modules.saturation_mask import scan_summary
        records = list(take())
        if len(records) != frames:          # never pair a record with another frame
            logger.error("Saturation records (%d) do not match the frames (%d); scan not checked",
                         len(records), frames)
            records = [None] * frames
        cost = getattr(self.preview_thread, "saturation_scan_info", None)
        return {"records": records, "summary": scan_summary(records), "cost": cost() if cost else {}}

    @staticmethod
    def _reflectance_cube_memory_problem(frames, factors):
        """Why the float32 cube of reflectance ``frames`` should not be built now (``None`` = it may)."""
        try:
            from modules.radiometric.auto import memory_problem
            lines, bands = np.shape(factors)
            return memory_problem((lines, len(frames), bands))
        except Exception:
            return None

    def _clear_preview_spectra(self):
        clear = getattr(getattr(self.win, "cube_preview", None), "clear_spectra", None)
        if clear is not None:
            clear()

    def _publish_reference_outcome(self, outcome):
        """Deliver a visual-selection scan result to the host callbacks."""
        if outcome.kind == "reference_failed":
            if self.reference_preview_failed is not None:
                self.reference_preview_failed(outcome.request_id, outcome.error)
            return
        try:
            image = compose_preview(outcome.reference_columns)
            context = self.reference_roi_context(outcome.reference_columns[0].shape[0])
        except Exception as e:
            if self.reference_preview_failed is not None:
                self.reference_preview_failed(outcome.request_id, str(e))
            return
        if self.reference_preview_ready is not None:
            self.reference_preview_ready(outcome.request_id, image, context)

    # ══════════════════════════════════════════════════════════════
    #  Saturation
    # ══════════════════════════════════════════════════════════════

    def _on_saturation(self, sat_line: np.ndarray):
        if not self.recording:
            return
        self.session.sat_per_frame.append(sat_line)
        self._push_sat_overlay()

    def _push_sat_overlay(self):
        if not self.session.sat_per_frame:
            return
        sat_map = np.stack(self.session.sat_per_frame, axis=0)
        self.win.cube_preview.set_saturation_mask(sat_map)

    # ══════════════════════════════════════════════════════════════
    #  Cleanup
    # ══════════════════════════════════════════════════════════════

    def reconnect_camera(self) -> None:
        """Process mode: close the camera and open it again (after it was lost or unplugged), restart the preview and
        re-apply the camera settings shown in the window. The acquisition process is reused, or replaced if it died.

        Raises:
            RuntimeError: not in process mode, a scan or dark capture is running, or the camera cannot be opened (the
                preview stays stopped; call again once it is back).
        """
        if not self.process_mode:
            raise RuntimeError("reconnect_camera is for process mode; the thread mode opens its camera once")
        if self.state == self.SCANNING or self.dark_lib.is_collecting:
            raise RuntimeError("Stop the scan or dark capture before reconnecting the camera")
        self.preview_thread.stop()
        self.backend = self.preview_thread.reconnect_camera()
        self.dark_reference = None
        self._apply_backend_limits()
        self._apply_bin_options_and_initial_bin()
        self._set_state(self.PREVIEW)
        self._poll_temperature(time.time())
        self.apply_params()
        self.preview_thread.start()

    def cleanup(self):
        logger.info("ScanController cleanup started")
        self._closing = True
        self.session.recording = False
        prep, self._preparation = self._preparation, None
        if prep is not None:
            prep.cancel()
            prep.wait(2.0)
        try:
            if self.preview_thread is not None:
                self.preview_thread.prepare_recording(None)     # storage prepared, never armed
        except Exception as e:
            logger.warning("Frame storage release error: %s", e)

        if self._settings_timer is not None and self._settings_timer.isActive():   # edits in the last second
            self._settings_timer.stop()
            self._save_settings()

        try:
            if self.dark_lib.is_collecting:
                self.dark_lib.cancel()
                self.preview_thread.set_dark_capture_mode(False)
        except Exception as e:
            logger.warning("Dark cancel error: %s", e)

        try:
            if self.stage is not None and self.stage.isRunning():
                # Shutdown: abort without return-home so the window can close.
                self.stage.request_stop(return_home=False)
                if not self.stage.wait(3000):
                    logger.error("Stage still running; window close deferred")
                    return False
                self.stage = None
        except Exception as e:
            logger.warning("Stage cleanup error: %s", e)

        try:
            if self.preview_thread is not None and self.process_mode:
                # The acquisition process owns the camera: end it (engine stop, camera close, process exit).
                self.preview_thread.shutdown(timeout=15.0)
                self.preview_thread = None
                self.backend = None
            elif self.preview_thread is not None:
                if not self.preview_thread.stop(timeout_ms=2000):
                    # Worker still owns the camera; its finally block closes it.
                    logger.error("Preview thread still running; window close deferred")
                    return False
                self.preview_thread = None
        except Exception as e:
            logger.warning("Preview thread cleanup error: %s", e)

        try:
            if self.backend is not None:
                self.backend.close()
                self.backend = None
        except Exception as e:
            logger.warning("Backend close error: %s", e)

        logger.info("ScanController cleanup done")
        return True
