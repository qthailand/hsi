"""Calibration provenance: a cube records which dark, Smile model, wavelength calibration and
reflectance reference it used, and a missing or mismatched calibration is reported (status card,
scan warnings, header) instead of being used silently."""
import threading
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from modules.acquisition import AcquisitionEngine, AcquisitionSink
from modules.cube_io.envi import parse_envi_header, release_band_maps
from modules.cube_io.writers import HypercubeWriter, metadata_from_header, metadata_header_lines

FRAME = NS(shape=(10, 20))


@pytest.fixture(autouse=True)
def _release_maps():
    yield
    release_band_maps()


class Sink(AcquisitionSink):
    def __init__(self):
        self.status = []

    def correction_status(self, status):
        self.status.append(status)


def _engine(bin_value=2, lookup=None, check=None):
    """The real engine methods on a bare object (no camera, no thread)."""
    e = object.__new__(AcquisitionEngine)
    e.config = NS(m=0.5, c=400.0)
    e.backend = NS(current_bin=bin_value, _dark_mean=None, _dark_enabled=False, _hot_coords=None)
    e._smile = NS(calibration=None, path=None)
    e._wavelength_lookup = lookup
    e._smile_setting_check = check
    e._wavelength_provenance = {"wavelength_source": "config"}
    e._calibration_warnings = {}
    e._last_correction_status = None
    e._camera_hz = None
    e._lock = threading.Lock()
    e._binner_lock = threading.Lock()
    e._binner, e._binner_fitted = None, False
    e._scanning = e._dark_capture_mode = False
    e._pending_wavelength = None
    e.sink = Sink()
    return e


PROFILE = NS(camera_bin=2, base_m=0.6, c=410.0, rms_nm=0.3)


def _stored(profile=PROFILE):
    return NS(profile=profile, path="C:/cal/genicam/wavelength_bin2.json", saved_at=0.0)


def test_stored_wavelength_is_recorded_and_a_missing_one_is_reported_not_silent():
    engine = _engine(lookup=_stored)
    engine._select_wavelength_bin()
    assert (engine.config.m, engine.config.c) == (0.6, 410.0)
    info = engine.calibration_provenance()
    assert info["wavelength_source"] == "stored" and info["wavelength_profile"] == "wavelength_bin2.json"
    assert info["wavelength_rms_nm"] == 0.3 and "wavelength_profile_saved" in info
    assert (info["wavelength_m_nm_per_px"], info["wavelength_c_nm"]) == (0.6, 410.0)
    assert "calibration_warnings" not in info
    engine._report_corrections(FRAME)
    assert engine.sink.status[-1]["wavelength"] == ("Applied", "wavelength_bin2.json")

    def missing():
        raise LookupError("no wavelength_bin4.json")
    engine._wavelength_lookup = missing
    engine.backend.current_bin = 4
    engine._select_wavelength_bin()
    assert (engine.config.m, engine.config.c) == (0.6, 410.0)              # kept ...
    info = engine.calibration_provenance()
    assert info["wavelength_source"] == "fallback" and "wavelength_kept_from" not in info
    warning = info["calibration_warnings"]
    assert "bin 4" in warning and "wavelength_bin2.json" in warning        # ... but said so
    engine._report_corrections(FRAME)
    status = engine.sink.status[-1]
    assert status["wavelength"][0] == "Missing" and "wavelength_bin2.json" in status["wavelength"][1]
    assert status["warnings"] == (warning,)

    engine._select_wavelength_bin()                                        # still the original file
    assert "wavelength_bin2.json" in engine.calibration_provenance()["calibration_warnings"]
    engine._wavelength_lookup = _stored
    engine.backend.current_bin = 2
    engine._select_wavelength_bin()
    assert "calibration_warnings" not in engine.calibration_provenance()


def test_a_profile_applied_from_the_calibration_window_is_marked_as_such():
    engine = _engine(lookup=None)
    engine._calibration_warnings["wavelength"] = "old warning"
    engine._pending_wavelength = PROFILE
    engine._apply_pending_wavelength()
    info = engine.calibration_provenance()
    assert info["wavelength_source"] == "applied" and "calibration_warnings" not in info
    engine._report_corrections(FRAME)
    assert engine.sink.status[-1]["wavelength"][0] == "Applied"


SETTING = {"camera_backend": "genicam", "camera_index": 0, "camera_bin": 2, "raw_inverted": False,
           "frame_shape": [10, 20]}


def test_smile_models_of_another_or_an_unknown_camera_setting():
    model_path = "C:/maps/smile_model_bin2.npz"
    # matches the camera: applied, nothing to report
    engine = _engine(check=lambda saved: [])
    engine._smile = NS(calibration=NS(camera_setting=SETTING, created="2026-10-01T09:00:00"), path=model_path)
    engine._check_smile_setting()
    assert engine._smile.calibration is not None and not engine._calibration_warnings

    # saved without a setting (older file): applied, but flagged as unverified
    engine._smile.calibration = NS(camera_setting=None, created="2026-01-01T00:00:00")
    engine._check_smile_setting()
    assert engine._smile.calibration is not None
    assert "records no camera setting" in engine._calibration_warnings["smile"]
    engine._report_corrections(FRAME)
    assert engine.sink.status[-1]["smile"] == ("Applied", "smile_model_bin2.npz · setting unverified")

    # measured on a flipped camera: refused
    engine._smile_setting_check = lambda saved: ["orientation (raw_inverted) differs"]
    engine._smile.calibration = NS(camera_setting=SETTING, created="x")
    engine._check_smile_setting()
    assert engine._smile.calibration is None
    assert "orientation" in engine._calibration_warnings["smile"]
    engine._report_corrections(FRAME)
    assert engine.sink.status[-1]["smile"] == ("Missing", "Model for another setting")

    # a check that fails must not apply the model either
    def broken(saved):
        raise KeyError("camera_bin")
    engine._smile_setting_check = broken
    engine._smile.calibration = NS(camera_setting=SETTING, created="x")
    engine._check_smile_setting()
    assert engine._smile.calibration is None and "check failed" in engine._calibration_warnings["smile"]


def test_smile_model_files_keep_their_camera_setting(tmp_path):
    from modules.smile.calibration import SmileCalibration, load_calibration, save_calibration
    h, w = 8, 10
    base = dict(map_x=np.tile(np.arange(w, dtype=np.float32), (h, 1)), margin=(0, 0), image_shape=(h, w),
                deg_y=1, deg_x=1, surface_coef=np.zeros(4), y_rng=(0.0, h - 1.0), x_rng=(0.0, w - 1.0),
                interp="linear", fit_rms=0.0, cv_rms=0.0, rms_before=0.0, rms_after=0.0,
                n_lines_used=1, n_lines_total=1, created="2026-10-29T10:00:00")
    save_calibration(str(tmp_path / "with.npz"), SmileCalibration(**base, camera_setting=SETTING))
    save_calibration(str(tmp_path / "without.npz"), SmileCalibration(**base))
    assert load_calibration(str(tmp_path / "with.npz")).camera_setting == SETTING
    assert load_calibration(str(tmp_path / "without.npz")).camera_setting is None


def _controller(dark_enabled=True, dark_loaded=True, sensor_c=-9.0, engine_warnings=None):
    from controllers.scan_controller import ScanController
    c = object.__new__(ScanController)
    provenance = {} if engine_warnings is None else {"calibration_warnings": engine_warnings}
    c.preview_thread = NS(calibration_provenance=lambda: provenance,
                          correction_info=lambda: {"dark_corrected": dark_enabled and dark_loaded, **provenance})
    c.backend = NS(_dark_enabled=dark_enabled)
    c.dark_lib = NS(is_collecting=False)
    c.dark_reference = {"mean": np.zeros((2, 2))} if dark_loaded else None
    c._dark_provenance = ({"dark_file": "dark_bin2_exp12.5_gain100_t-10.npz", "dark_frames": 50,
                           "dark_temperature_c": -10.0} if dark_loaded else {})
    c._last_temp = sensor_c
    c._raw_metadata = {"started_at": "2026-10-29T10:00:00+07:00", "camera_bin": 2}
    c.last_scan_temperatures = {}
    return c


def test_the_scan_header_names_the_dark_and_lists_every_warning():
    meta = _controller()._scan_header_metadata()
    assert meta["dark_file"] == "dark_bin2_exp12.5_gain100_t-10.npz" and meta["dark_frames"] == 50
    assert meta["dark_temperature_c"] == -10.0 and "calibration_warnings" not in meta

    warm = _controller(sensor_c=-2.0, engine_warnings="No wavelength calibration for bin 4")
    assert warm.calibration_warnings() == ["No wavelength calibration for bin 4",
                                           "Dark captured at -10.0 C, sensor now -2.0 C"]
    meta = warm._scan_header_metadata()
    assert meta["calibration_warnings"] == ("No wavelength calibration for bin 4; "
                                            "Dark captured at -10.0 C, sensor now -2.0 C")

    missing = _controller(dark_loaded=False)
    assert "no dark reference" in missing.calibration_warnings()[0]
    assert "dark_file" not in missing._scan_header_metadata()
    assert _controller(dark_enabled=False, dark_loaded=False).calibration_warnings() == []


PROVENANCE = {
    "camera_model": "Uranus-C", "camera_serial": "A1B2C3",
    "dark_file": "Uranus-C_A1B2C3/dark_b2_e12.5_g100.0_t-10.npz", "dark_temperature_c": -10.0, "dark_frames": 50,
    "smile_corrected": True, "smile_model": "smile_model_bin2.npz", "smile_model_created": "2026-10-01T09:00:00",
    "wavelength_source": "stored", "wavelength_profile": "wavelength_bin2.json",
    "wavelength_profile_saved": "2026-10-12T14:10:24", "wavelength_rms_nm": 0.26,
    "wavelength_m_nm_per_px": 0.5512345, "wavelength_c_nm": 401.25,
    "reflectance_reference": "Spectralon_ref-040.xlsx", "reflectance_reference_cube": "white.bip",
    "reflectance_reference_rows": "12-530",
    "calibration_warnings": "Dark captured at -10.0 C, sensor now -2.0 C; Smile model x: unverified (setting)",
}


def test_provenance_fields_survive_an_envi_export_and_read_back(tmp_path):
    cube = np.arange(3 * 4 * 6, dtype=np.uint16).reshape(3, 4, 6)
    wl = np.array([400.0, 410.0, 420.0])
    path = tmp_path / "scan.bip"
    HypercubeWriter(save_path=str(path), config=dict(PROVENANCE), hypercube=cube, linear_spectrum=wl).run()
    meta = parse_envi_header(str(path))
    np.testing.assert_allclose(meta["wavelength"], wl)                    # the band list is untouched
    back = metadata_from_header(meta)
    for key, value in PROVENANCE.items():
        assert back[key] == pytest.approx(value) if isinstance(value, float) else back[key] == value, key
    assert len(metadata_header_lines(PROVENANCE)) == len(PROVENANCE)


def _bip(folder, name, wavelengths, extra_header=""):
    lines, samples = 6, 8
    cube = np.full((lines, samples, len(wavelengths)), 100.0, np.float32)
    path = str(folder / f"{name}.bip")
    cube.tofile(path)
    with open(path + ".hdr", "w", encoding="utf-8") as h:
        h.write(f"ENVI\nsamples = {samples}\nlines = {lines}\nbands = {len(wavelengths)}\ndata type = 4\n"
                "interleave = bip\nbyte order = 0\n" + extra_header
                + "wavelength = {" + ",".join(f"{v:.2f}" for v in wavelengths) + "}\n")
    return path, parse_envi_header(path)


def test_bands_outside_the_reference_table_are_nan_and_reported(tmp_path, monkeypatch):
    from modules.radiometric import core
    wl = [400.5, 401.5, 403.0, 404.5, 406.0]
    table = pd.DataFrame([[400.0, 0.5], [402.0, 0.5], [404.0, 0.5]])          # covers 400-404 nm only
    monkeypatch.setattr(core.pd, "read_excel", lambda *a, **k: table)
    ref, ref_meta = _bip(tmp_path, "white", wl)
    result = core.rowwise_calculation_heavy_logic(ref, ref_meta, "C:/tables/half.xlsx", 3,
                                                  np.ones((6, 8), bool))
    factors = result["factors"]
    assert np.isfinite(factors[:, :3]).all() and np.isnan(factors[:, 3:]).all()
    assert result["out_of_range_bands"] == 2 and result["table_range_nm"] == (400.0, 404.0)
    reference = result["reference"]
    assert reference["reflectance_reference"] == "half.xlsx"
    assert reference["reflectance_reference_cube"] == "white.bip" and reference["reflectance_reference_rows"] == "0-5"
    assert "2 bands outside the reference table (400-404 nm)" in reference["calibration_warnings"]

    raw, raw_meta = _bip(tmp_path, "scan", wl, "calibration warnings = Smile model unverified\n")
    out = str(tmp_path / "refl.bip")
    core.create_datacube_logic({"raw_filepath": raw, "raw_meta": raw_meta, "save_path": out,
                                "crop_coords": (0, 8, 0, 6), "is_wavelength": True, "band_count": 5,
                                "factors": None, "rowwise_factors": factors, "factor_wavelengths": None,
                                "reference_info": reference, "binning_factor": 1})
    written = np.fromfile(out, dtype=np.float32).reshape(6, 8, 5)
    assert np.isfinite(written[:, :, :3]).all() and np.isnan(written[:, :, 3:]).all()
    back = metadata_from_header(parse_envi_header(out))
    assert back["reflectance_reference"] == "half.xlsx" and back["reflectance_reference_rows"] == "0-5"
    assert back["calibration_warnings"].startswith("Smile model unverified; 2 bands outside")


# ── review fixes ────────────────────────────────────────────────────────────

MISMATCH = "smile_model_bin2.npz is for another camera setting (camera index 1 ≠ 0; frame 800×600 ≠ 804×600)"


def test_mismatch_text_survives_radiometric_export_under_the_windows_codec(tmp_path, monkeypatch):
    import locale
    from modules.radiometric import core
    monkeypatch.setattr(locale, "getpreferredencoding", lambda *a, **k: "cp1252")
    wl = [400.5, 401.5, 403.0]
    raw, raw_meta = _bip(tmp_path, "scan", wl, f"calibration warnings = {MISMATCH}\n")
    out = str(tmp_path / "refl.bip")
    core.create_datacube_logic({"raw_filepath": raw, "raw_meta": raw_meta, "save_path": out,
                                "crop_coords": (0, 8, 0, 6), "is_wavelength": True, "band_count": 3,
                                "factors": np.ones(3, np.float32), "rowwise_factors": None,
                                "factor_wavelengths": None,
                                "reference_info": {"reflectance_reference": "Spectralon_ref-040.xlsx"},
                                "binning_factor": 1})
    text = open(out + ".hdr", "rb").read()
    assert text.isascii() and b"camera index 1 != 0; frame 800x600 != 804x600" in text


def test_a_derived_cube_drops_the_old_reference_and_repeats_no_warning():
    from modules.cube_io.writers import carried_header_lines
    meta = {"reflectance reference": "old.xlsx", "reflectance reference cube": "white_0901.bip",
            "reflectance reference rows": "10-200", "calibration warnings": "A; B"}
    lines = carried_header_lines(meta, calibrated=True,
                                 extra={"reflectance_reference": "factor profile p.npy", "calibration_warnings": "B; C"})
    back = metadata_from_header({line.split(" = ")[0]: line.split(" = ", 1)[1] for line in lines})
    assert back["reflectance_reference"] == "factor profile p.npy"
    assert "reflectance_reference_cube" not in back and "reflectance_reference_rows" not in back
    assert back["calibration_warnings"] == "A; B; C"
    kept = metadata_from_header({line.split(" = ")[0]: line.split(" = ", 1)[1]
                                 for line in carried_header_lines(meta, calibrated=True)})
    assert kept["reflectance_reference_cube"] == "white_0901.bip"     # no new reference: carried as is


def test_warning_tooltips_follow_the_current_warnings():
    from PyQt5.QtWidgets import QApplication
    from modules.acquisition.widget import CorrectionStatusDisplay
    app = QApplication.instance() or QApplication([])
    display = CorrectionStatusDisplay()
    status = {"dark": ("Applied", "d"), "smile": ("Applied", "s"), "wavelength": ("Missing", "w"),
              "warnings": ("No wavelength calibration for bin 1",)}
    display.update_status(status)
    display.update_status(status)
    assert display.smile.toolTip().count("Calibration warnings") == 1
    display.update_status({"dark": ("Applied", "d"), "smile": ("Applied", "s"), "wavelength": ("Applied", "f.json")})
    assert all("Calibration warnings" not in card.toolTip()
               for card in (display.dark, display.smile, display.wavelength))
    app.processEvents()


def test_an_applied_profile_that_gets_stored_is_named_in_the_cubes():
    engine = _engine()
    engine._pending_wavelength = PROFILE
    engine._apply_pending_wavelength()
    engine.record_wavelength_file(NS(base_m=0.7, c=410.0, rms_nm=0.3), "C:/cal/other.json")   # not in use
    assert engine.calibration_provenance()["wavelength_source"] == "applied"
    engine.record_wavelength_file(PROFILE, "C:/cal/genicam/wavelength_bin2.json")
    info = engine.calibration_provenance()
    assert info["wavelength_source"] == "stored" and info["wavelength_profile"] == "wavelength_bin2.json"


def test_a_loaded_profile_with_empty_bands_is_a_warning():
    from modules.radiometric.widget import CalibrationWindow
    factors = np.ones((6, 4), np.float32)
    factors[:, 2:] = np.nan
    info = CalibrationWindow._loaded_profile_info("factor profile p.npy", factors)
    assert info["calibration_warnings"] == "2 bands have no factor (NaN) in factor profile p.npy"
    assert "calibration_warnings" not in CalibrationWindow._loaded_profile_info("x", np.ones(4))
