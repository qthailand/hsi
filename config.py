from __future__ import annotations
import os
import json
import logging
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from modules.acquisition.config import ProcessingConfig, parse_wavelength_ranges
from modules.camera.config import CameraConfig
from modules.dark.config import DarkConfig
from modules.smile.config import SmileConfig
from modules.stage.config import FREE_SCAN_MAX_S, FREE_SCAN_MIN_S, STAGE_TYPES, StageConfig

logger = logging.getLogger("HSI")
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


@dataclass
class AppConfig(CameraConfig, StageConfig, ProcessingConfig, DarkConfig, SmileConfig):
    """All application settings as one flat object.

    Each group of settings is a dataclass owned by the module that uses it
    (:class:`CameraConfig`, :class:`StageConfig`, :class:`ProcessingConfig`,
    :class:`DarkConfig`, :class:`SmileConfig`); this class only composes them and fixes
    the default folders relative to the project.

    Every calibration (dark, smile, wavelength, FWHM, radiometric, flat-field, saturation,
    reference ROI) is stored in and read from the open camera's profile under
    ``camera_profile_folder`` only (:class:`modules.contracts.CameraProfile`).
    """

    camera_profile_folder: str = os.path.join(PROJECT_ROOT, "camera_profiles")


#: Settings-file sections -> the module-owned dataclass whose fields they store.
#: ``m``/``c`` live in the wavelength base file, not in a section.
SECTION_CLASSES = {
    "camera": CameraConfig,
    "scan": StageConfig,
    "processing": ProcessingConfig,
    "dark": DarkConfig,
    "smile": SmileConfig,
}


def config_sections() -> dict:
    """Section name -> tuple of setting names, derived from the module-owned dataclasses."""
    return {
        section: tuple(f.name for f in fields(cls) if f.name not in ("m", "c"))
        for section, cls in SECTION_CLASSES.items()
    }


def default_settings() -> dict:
    """Flat default settings used to recreate deleted settings files.

    The dataclass defaults, with the data folders written relative to the project (as the
    shipped ``config/*.json`` have them) and tuples as JSON lists.
    """
    data = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(AppConfig()).items()}
    data.update(camera_profile_folder="camera_profiles")
    return data


def load_app_config(path: str | None = None) -> AppConfig:
    """Read the split config directory.

    Deleted files (``app.json``, a section file, the wavelength base, the active wavelength
    profile) are recreated from :func:`default_settings` with a warning; the messages are kept
    in ``config._config_repairs`` for the window to show. Files that exist but are invalid
    still fail explicitly.
    """
    from modules.configuration import ConfigStore
    store = ConfigStore(path or str(Path(PROJECT_ROOT) / 'config'), sections=config_sections())
    repairs = store.repair_missing(default_settings())
    data = store.read()
    missing = set(AppConfig.__dataclass_fields__) - set(data) - {"preprocessing_backend", "sensor_pixel_size", "profile_timing", "saturation_tracking",
                                                                 "resolution_source", "fwhm_step_factor",
                                                                 "target_temperature_c", "rotation_degree",
                                                                 "rotation_speed_dps", "linear_distance_mm",
                                                                 "linear_speed_um_s", "free_duration_s", "scan_trim_extra_ms", "stage_device",
                                                                 "wavelength_range_nm", "camera_profile_folder", "acquisition_mode",
                                                                 "record_storage", "record_slot_policy",
                                                                 "record_lock_policy", "record_max_locked_mib",
                                                                 "record_block_mib", "record_margin"}
    target_temperature = data.get("target_temperature_c")
    stage_defaults = StageConfig()
    processing_defaults = ProcessingConfig()
    if missing:
        raise ValueError(f"Missing configuration fields: {sorted(missing)}")

    config = AppConfig(
        camera_backend=str(data.get("camera_backend", "poa")),
        camera_id=int(data.get("camera_id", 0)),
        camera_index=int(data.get("camera_index", data.get("camera_id", 0))),
        cti_path=data.get("cti_path"),
        default_gain=int(data.get("default_gain", 100)),
        default_exposure_ms=float(data.get("default_exposure_ms", 50.0)),
        default_bin=int(data.get("default_bin", 1)),
        sensor_pixel_size=int(data.get("sensor_pixel_size", 10)),
        target_temperature_c=None if target_temperature is None else float(target_temperature),
        stage_type=str(data.get("stage_type", "rotation")).lower(),
        rotation_degree=float(data.get("rotation_degree", stage_defaults.rotation_degree)),
        rotation_speed_dps=float(data.get("rotation_speed_dps", stage_defaults.rotation_speed_dps)),
        linear_distance_mm=float(data.get("linear_distance_mm", stage_defaults.linear_distance_mm)),
        linear_speed_um_s=float(data.get("linear_speed_um_s", stage_defaults.linear_speed_um_s)),
        free_duration_s=float(data.get("free_duration_s", stage_defaults.free_duration_s)),
        scan_trim_extra_ms=float(data.get("scan_trim_extra_ms", stage_defaults.scan_trim_extra_ms)),
        stage_device=str(data.get("stage_device") or ""),
        m=float(data.get("m", 0.2903)),
        c=float(data.get("c", 399.7910)),
        resolution=float(data.get("resolution", 2)),
        resolution_source=str(data.get("resolution_source", "config")).lower(),
        fwhm_step_factor=float(data.get("fwhm_step_factor", 1.0)),
        raw_inverted=bool(data.get("raw_inverted", True)),
        preprocessing_backend=str(data.get("preprocessing_backend", "auto")).lower(),
        dark_frame_n_frames=int(data.get("dark_frame_n_frames", 50)),
        camera_profile_folder=str(data.get("camera_profile_folder", "camera_profiles")),
        acquisition_mode=str(data.get("acquisition_mode", "thread")),
        rgb_target_wavelengths=tuple(float(v) for v in data.get("rgb_target_wavelengths", [645.0, 555.0, 465.0])),
        profile_timing=bool(data.get("profile_timing", True)),
        saturation_tracking=bool(data.get("saturation_tracking", False)),
        wavelength_range_nm=parse_wavelength_ranges(data.get("wavelength_range_nm")),
        record_storage=str(data.get("record_storage", processing_defaults.record_storage)).lower(),
        record_slot_policy=str(data.get("record_slot_policy", processing_defaults.record_slot_policy)).lower(),
        record_lock_policy=str(data.get("record_lock_policy", processing_defaults.record_lock_policy)).lower(),
        record_max_locked_mib=float(data.get("record_max_locked_mib", processing_defaults.record_max_locked_mib)),
        record_block_mib=float(data.get("record_block_mib", processing_defaults.record_block_mib)),
        record_margin=float(data.get("record_margin", processing_defaults.record_margin)),
    )

    profiles = Path(config.camera_profile_folder)
    config.camera_profile_folder = str(profiles if profiles.is_absolute() else store.root / profiles)
    if config.resolution_source not in ("config", "fwhm"):
        raise ValueError(f"resolution_source must be 'config' or 'fwhm', not {config.resolution_source!r}")
    for name in ("resolution", "fwhm_step_factor"):
        value = getattr(config, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive number, not {value}")
    if not math.isfinite(config.scan_trim_extra_ms) or config.scan_trim_extra_ms < 0:
        raise ValueError(f"scan_trim_extra_ms must be zero or more, not {config.scan_trim_extra_ms}")
    from modules.acquisition.frame_store import LOCK_POLICIES, SLOT_POLICIES, STORAGE_MODES
    for name, allowed in (("record_storage", STORAGE_MODES), ("record_slot_policy", SLOT_POLICIES),
                          ("record_lock_policy", LOCK_POLICIES)):
        if getattr(config, name) not in allowed:
            raise ValueError(f"{name} must be one of {', '.join(allowed)}, not {getattr(config, name)!r}")
    for name in ("record_max_locked_mib", "record_block_mib", "record_margin"):
        value = getattr(config, name)
        if not math.isfinite(value) or value < 0 or (name == "record_block_mib" and value <= 0):
            raise ValueError(f"{name} must be {'a positive' if name == 'record_block_mib' else 'zero or a'} "
                             f"number, not {value}")
    if config.stage_type not in STAGE_TYPES:
        raise ValueError(f"stage_type must be one of {', '.join(STAGE_TYPES)}, not {config.stage_type!r}")
    if not (math.isfinite(config.free_duration_s)
            and FREE_SCAN_MIN_S <= config.free_duration_s <= FREE_SCAN_MAX_S):
        raise ValueError(f"free_duration_s must be {FREE_SCAN_MIN_S:g} to {FREE_SCAN_MAX_S:g} seconds, "
                         f"not {config.free_duration_s}")
    config._config_store = store
    config._config_repairs = repairs
    config._wavelength_profile = data.get('_wavelength_profile')
    config.camera_profile = None      # set by the scan controller once the camera is open
    logger.info("Loaded config: %s", config)
    return config


#: Message of the calibration store while no camera (hence no camera profile) is open.
NO_CAMERA_PROFILE = "No camera is open: calibrations are stored in the open camera's profile (camera_profiles)"


class CameraCalibrationStore:
    """The ``CalibrationStore`` of whichever camera is open now (``config.camera_profile``).

    Smile, Wavelength and FWHM are saved to and read from that camera's profile only
    (``camera_profiles/<backend>/<model>_<serial>/wavelength`` and ``.../smile``). The profile is
    looked up on every call, so a window opened before the camera still uses the right folders.
    While no camera is open, ``find_*``/``load_*`` find nothing and every other call raises
    ``RuntimeError`` (nothing is ever written outside ``camera_profiles``).
    """

    def __init__(self, config):
        self._config = config

    def current(self):
        """The open camera's ``CalibrationStore``, or ``None`` while no camera is open."""
        from modules.contracts import CalibrationStore
        profile = getattr(self._config, "camera_profile", None)
        return None if profile is None else CalibrationStore(profile.wavelength_folder, profile.smile_folder)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        store = self.current()
        if store is None:
            if name.startswith(("find_", "load_")):
                return lambda *args, **kwargs: None
            raise RuntimeError(NO_CAMERA_PROFILE)
        return getattr(store, name)


def calibration_store(config) -> CameraCalibrationStore:
    """The calibration store of the open camera's profile (see :class:`CameraCalibrationStore`)."""
    return CameraCalibrationStore(config)