"""Calibrations kept per physical camera (camera_profiles/<backend>/<model>_<serial>/) and read
from there only; replaced files go to history/."""
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from modules.contracts import CalibrationStore, CameraProfile, CameraSetting, profile_name
from modules.dark import DarkFrameLibrary, select_dark
from modules.wavelength_calibration import fit_wavelength

SETTING = CameraSetting("poa", 0, 2, True, (4, 6))


def capture(lib, value, temperature=25.0, shape=(4, 6)):
    lib.start_capture(bin=1, exposure=10.0, gain=1.0)
    for _ in range(lib.n_frames):
        done = lib.add_frame(np.full(shape, value, np.uint16), temperature=temperature)
    assert done


# ── profile folders ─────────────────────────────────────────────────────────

def test_profile_names_the_camera_safely(tmp_path):
    assert profile_name("Apollo-M MAX", "CAMP7161A470A1209000") == "Apollo-M_MAX_CAMP7161A470A1209000"
    assert profile_name(" MQ022 HG/IM ", "12:34") == "MQ022_HG_IM_12_34"
    assert profile_name("Uranus-C", None) == "Uranus-C"
    assert profile_name(None, "77") == "SN77"
    assert profile_name("..", "  ") == "unknown"                 # never climbs out of the root

    profile = CameraProfile.for_camera(tmp_path, "POA", "Apollo-M MAX", "A1")
    root = tmp_path / "poa" / "Apollo-M_MAX_A1"
    assert (profile.root, profile.dark_folder, profile.smile_folder, profile.wavelength_folder) == (
        root, root / "dark", root / "smile", root / "wavelength")
    assert profile.known and not CameraProfile.for_camera(tmp_path, "poa", None, None).known


def test_profile_json_records_the_camera_and_keeps_its_creation_time(tmp_path):
    profile = CameraProfile.for_camera(tmp_path, "poa", "Apollo-M MAX", "A1")
    profile.write_info(frame_width=6)
    first = json.loads(profile.info_path.read_text(encoding="utf-8"))
    assert (first["backend"], first["model"], first["serial"], first["frame_width"]) == (
        "poa", "Apollo-M MAX", "A1", 6)
    first_created = first["created_at"]
    data = dict(first, created_at="2020-01-01T00:00:00")
    profile.info_path.write_text(json.dumps(data), encoding="utf-8")
    profile.write_info()
    again = json.loads(profile.info_path.read_text(encoding="utf-8"))
    assert again["created_at"] == "2020-01-01T00:00:00" and first_created


# ── dark ────────────────────────────────────────────────────────────────────

def test_darks_are_read_from_the_profile_only(tmp_path):
    legacy = str(tmp_path / "dark_frames" / "poa")
    capture(DarkFrameLibrary(legacy, n_frames=2), 5)                        # an older folder
    profile = CameraProfile.for_camera(tmp_path / "camera_profiles", "poa", "Apollo-M MAX", "A1")
    lib = DarkFrameLibrary(str(profile.dark_folder), n_frames=2, camera_model="Apollo-M MAX", camera_serial="A1")
    assert lib.load(1, 10.0, 1.0, temperature=25.0) is None and not lib.exists(1, 10.0, 1.0)

    capture(lib, 9, temperature=40.0)
    new = lib.load(1, 10.0, 1.0, temperature=25.0)
    assert new["mean"][0, 0] == 9 and (new["camera_model"], new["camera_serial"]) == ("Apollo-M MAX", "A1")
    assert sorted(os.listdir(profile.dark_folder)) == ["dark_b1_e10.0_g1.0_t+40.npz"]


def test_a_dark_with_a_temperature_moves_the_one_without_to_history(tmp_path):
    folder = tmp_path / "dark"
    lib = DarkFrameLibrary(str(folder), n_frames=2)
    lib.start_capture(bin=1, exposure=10.0, gain=1.0)
    for _ in range(2):
        lib.add_frame(np.full((4, 6), 3, np.uint16))                        # no temperature
    assert sorted(os.listdir(folder)) == ["dark_b1_e10.0_g1.0.npz"]
    capture(lib, 9, temperature=31.0)
    assert sorted(p.name for p in folder.iterdir() if p.is_file()) == ["dark_b1_e10.0_g1.0_t+31.npz"]
    assert [p.name.split(".")[0] for p in (folder / "history").iterdir()] == ["dark_b1_e10"]
    capture(lib, 7, temperature=31.0)                                       # same name: old one to history
    assert len(list((folder / "history").iterdir())) == 2
    assert lib.load(1, 10.0, 1.0, temperature=31.0)["mean"][0, 0] == 7


def test_another_cameras_darks_are_never_used(tmp_path):
    profiles = tmp_path / "camera_profiles"
    capture(DarkFrameLibrary(str(CameraProfile.for_camera(profiles, "poa", "M", "A1").dark_folder), n_frames=2), 9)
    other = DarkFrameLibrary(str(CameraProfile.for_camera(profiles, "poa", "M", "B2").dark_folder), n_frames=2)
    assert select_dark(other, 1, 10.0, 1.0, (4, 6), temperature=25.0).kind == "missing"


# ── smile / wavelength / FWHM ───────────────────────────────────────────────

def test_calibration_store_saves_to_and_reads_from_its_folders_only(tmp_path):
    profile = CameraProfile.for_camera(tmp_path / "camera_profiles", "poa", "M", "A1")
    store = CalibrationStore(profile.wavelength_folder, profile.smile_folder)
    old = CalibrationStore(tmp_path / "calibration" / "wavelength" / "poa", tmp_path / "smile_maps" / "poa")
    wl = fit_wavelength([0, 5], [500.0, 510.0], 2, (4, 6), 2)
    old.save_wavelength(wl, SETTING)
    old.save_resolution(3.5, SETTING)
    for find in (store.find_wavelength, store.find_resolution, store.find_smile):
        assert find(SETTING) is None                                         # another folder is never read

    path = store.save_wavelength(wl, SETTING)
    assert path.parent == store.wavelength_folder and store.load_wavelength(SETTING).path == path
    again = store.save_wavelength(fit_wavelength([0, 5], [501.0, 511.0], 2, (4, 6), 2), SETTING)
    assert again == path and [p.name.split(".")[0] for p in (path.parent / "history").iterdir()] == ["wavelength_bin2"]


def test_smile_runtime_reads_its_folder_only(tmp_path, monkeypatch):
    from modules.smile.runtime import SmileRuntime
    loaded = []
    monkeypatch.setattr(SmileRuntime, "load", lambda self, path, b: loaded.append(Path(path)))
    own = tmp_path / "smile"
    own.mkdir()
    (own / "smile_model_bin2.npz").write_bytes(b"x")
    runtime = SmileRuntime(own)
    assert runtime.set_bin(2) and not runtime.set_bin(1)
    assert loaded == [own / "smile_model_bin2.npz"]
    assert not SmileRuntime(None).set_bin(2)                                # no camera profile: no model


def test_config_calibration_store_follows_the_open_camera(tmp_path):
    import pytest
    from config import calibration_store
    config = NS(camera_backend="poa", camera_profile=None)
    store = calibration_store(config)                   # e.g. a window opened before the camera
    assert store.current() is None
    assert store.find_smile(SETTING) is None and store.load_wavelength(SETTING) is None
    with pytest.raises(RuntimeError, match="camera_profiles"):
        store.save_resolution(2.0, SETTING)              # nothing is written outside camera_profiles
    config.camera_profile = CameraProfile.for_camera(tmp_path / "camera_profiles", "poa", "M", "A1")
    assert store.wavelength_folder == config.camera_profile.wavelength_folder
    assert store.smile_folder == config.camera_profile.smile_folder
    assert store.save_resolution(2.0, SETTING).parent == config.camera_profile.wavelength_folder


def test_load_app_config_resolves_the_profile_folder(tmp_path):
    from dataclasses import asdict
    from config import AppConfig, load_app_config
    from modules.configuration import ConfigStore
    data = asdict(AppConfig())
    data.update(m=.29, c=400)
    data.pop("camera_profile_folder")                       # older camera.json lacks it
    directory = tmp_path / "config"
    ConfigStore(directory).initialize(data)
    config = load_app_config(str(directory))
    assert Path(config.camera_profile_folder) == tmp_path.resolve() / "camera_profiles"
    assert config.camera_profile is None


# ── scan controller ─────────────────────────────────────────────────────────

def _controller(tmp_path, model, serial):
    from controllers.scan_controller import ScanController
    c = object.__new__(ScanController)
    c.config = NS(camera_profile_folder=str(tmp_path / "camera_profiles"), camera_backend="poa",
                  dark_frame_n_frames=2,
                  camera_index=0, raw_inverted=True, resolution_source="config")
    c.backend = NS(model_name=lambda: model, serial_number=lambda: serial, _dark_enabled=True,
                   info=NS(height=4, width=6), current_bin=1, set_dark_reference=lambda *a: None)
    c.camera_profile = c._open_camera_profile()
    c.dark_lib = c._open_dark_library()
    c.win = NS(dark_panel=NS(set_loaded=lambda **k: None, set_idle=lambda: None, set_error=lambda m: None),
               selected_bin=lambda: 1, camera_controls=NS(exposure_ms=lambda: 10.0, gain=lambda: 1.0))
    c.preview_thread = NS(calibration_provenance=lambda: {}, correction_info=lambda: {})
    c._last_temp = 25.0
    return c


def test_controller_opens_the_cameras_profile(tmp_path):
    c = _controller(tmp_path, "Apollo-M MAX", "A1")
    root = tmp_path / "camera_profiles" / "poa" / "Apollo-M_MAX_A1"
    assert c.camera_profile.root == root
    assert json.loads((root / "profile.json").read_text(encoding="utf-8"))["frame_height"] == 4
    assert c.dark_lib.folder == str(root / "dark")
    assert (c.dark_lib.camera_model, c.dark_lib.camera_serial) == ("Apollo-M MAX", "A1")
    assert _controller(tmp_path, None, None).camera_profile.name == "unknown"


def test_the_header_names_the_profiles_dark(tmp_path):
    c = _controller(tmp_path, "Apollo-M MAX", "A1")
    capture(c.dark_lib, 9)
    c._load_dark_reference_for_current_params()
    assert c._dark_provenance["dark_file"] == "Apollo-M_MAX_A1/dark/dark_b1_e10.0_g1.0_t+25.npz"
    assert c.calibration_warnings() == []


def test_raw_metadata_names_the_camera():
    from modules.acquisition import build_raw_metadata
    info = NS(camera_id=0, bit_depth=16, pixel_size=3.75, width=6, height=4)
    config = NS(camera_backend="poa", camera_index=0, raw_inverted=False, m=0.3, c=400.0, resolution=2)
    backend = NS(info=info, current_bin=1, model_name=lambda: "Apollo-M MAX", serial_number=lambda: "A1")
    meta = build_raw_metadata(backend=backend, config=config)
    assert (meta["camera_model"], meta["camera_serial"]) == ("Apollo-M MAX", "A1")
    meta = build_raw_metadata(backend=NS(info=info, current_bin=1), config=config)
    assert "camera_model" not in meta and "camera_serial" not in meta


# ── sensor pixel pitch ──────────────────────────────────────────────────────

def test_reopening_the_camera_keeps_the_entered_pixel_pitch(tmp_path):
    from modules.contracts import SensorInfo
    profile = CameraProfile.for_camera(tmp_path, "ximea", "MQ013RG-E2-S7", "QVDAA2534001")
    profile.write_info(frame_width=1280)
    assert profile.pixel_pitch_um is None and profile.sensor is None
    saved = profile.set_pixel_pitch(5.3, " datasheet ")
    assert isinstance(saved, SensorInfo)
    assert (saved.pixel_pitch_um, saved.note, saved.model, saved.serial) == (
        5.3, "datasheet", "MQ013RG-E2-S7", "QVDAA2534001")
    profile.write_info(frame_width=640, camera_bin=2)          # what every camera open does
    data = json.loads(profile.info_path.read_text(encoding="utf-8"))
    assert data["sensor"]["pixel_pitch_um"] == 5.3 and data["frame_width"] == 640
    assert CameraProfile.for_camera(tmp_path, "ximea", "MQ013RG-E2-S7", "QVDAA2534001").pixel_pitch_um == 5.3


def test_changing_the_pixel_pitch_keeps_the_old_entry(tmp_path):
    profile = CameraProfile.for_camera(tmp_path, "genicam", "fxo992MXGE-T", "151498")
    profile.set_pixel_pitch(3.0)                                # no write_info yet: folder is created
    profile.set_pixel_pitch(3.45, "datasheet")
    data = profile.read_info()
    assert data["sensor"]["pixel_pitch_um"] == 3.45
    assert [entry["pixel_pitch_um"] for entry in data["sensor_history"]] == [3.0]
    assert (data["backend"], data["model"], data["serial"]) == ("genicam", "fxo992MXGE-T", "151498")


def test_pixel_pitch_out_of_range_is_refused(tmp_path):
    import pytest
    profile = CameraProfile.for_camera(tmp_path, "poa", "Apollo-M MAX", "A1")
    for bad in (0, 0.4, 51, float("nan"), "nine", None):
        with pytest.raises(ValueError):
            profile.set_pixel_pitch(bad)
    assert not profile.info_path.exists()
    profile.info_path.parent.mkdir(parents=True)
    profile.info_path.write_text('{"sensor": {"pixel_pitch_um": 1000}}', encoding="utf-8")   # edited by hand
    assert profile.pixel_pitch_um is None
    profile.info_path.write_text("not json", encoding="utf-8")
    assert profile.read_info() == {} and profile.pixel_pitch_um is None


def test_sdk_pitch_placeholder_means_unknown():
    from modules.contracts import sdk_pixel_pitch_um
    assert sdk_pixel_pitch_um(9.0) == 9.0 and sdk_pixel_pitch_um("3.45") == 3.45
    for unknown in (1.0, None, 0, -2, float("nan"), float("inf"), "x", 200):
        assert sdk_pixel_pitch_um(unknown) is None


def test_pitch_warnings(tmp_path):
    identified = CameraProfile.for_camera(tmp_path, "poa", "Apollo-M MAX", "A1")
    assert identified.pitch_warnings() == []
    identified.set_pixel_pitch(9.0)
    assert identified.pitch_warnings(sdk_pitch_um=9.05) == []                     # within 1 %
    assert identified.pitch_warnings(sdk_pitch_um=4.5) == [
        "the camera reports 4.5 µm, the profile has 9 µm"]
    model_only = CameraProfile.for_camera(tmp_path, "genicam", "Uranus-C", None)
    assert model_only.pitch_warnings() == ["the camera reports no serial: every Uranus-C shares this profile"]
    unknown = CameraProfile.for_camera(tmp_path, "ximea", None, None)
    assert unknown.pitch_warnings() == [
        "the camera reports neither model nor serial: every such camera shares this profile"]
    copied = CameraProfile.for_camera(tmp_path, "poa", "Apollo-M MAX", "B2")    # profile.json copied by hand
    copied.root.mkdir(parents=True)
    copied.info_path.write_text(identified.info_path.read_text(encoding="utf-8"), encoding="utf-8")
    assert copied.pitch_warnings() == ["the pixel pitch was entered for Apollo-M MAX #A1, not for this camera"]


def test_raw_metadata_and_header_carry_the_entered_pixel_pitch():
    from modules.acquisition import build_raw_metadata
    from modules.cube_io.writers import metadata_from_header, metadata_header_lines
    info = NS(camera_id=0, bit_depth=16, pixel_size=1.0, width=6, height=4)
    config = NS(camera_backend="ximea", camera_index=0, raw_inverted=False, m=0.3, c=400.0, resolution=2)
    backend = NS(info=info, current_bin=2)
    meta = build_raw_metadata(backend=backend, config=config, pixel_pitch_um=5.3)
    assert (meta["sensor_pixel_pitch_um"], meta["pixel_size"]) == (5.3, 1.0)
    assert "sensor_pixel_pitch_um" not in build_raw_metadata(backend=backend, config=config)
    lines = metadata_header_lines({"sensor_pixel_pitch_um": 5.3})
    assert lines == ["sensor pixel pitch (um, bin 1) = 5.3"]
    assert metadata_from_header({"sensor pixel pitch (um, bin 1)": "5.3"})["sensor_pixel_pitch_um"] == 5.3


def test_profile_json_with_a_byte_order_mark_keeps_its_pitch(tmp_path):
    profile = CameraProfile.for_camera(tmp_path, "poa", "Apollo-M MAX", "A1")
    profile.set_pixel_pitch(9.0)
    text = profile.info_path.read_text(encoding="utf-8")
    profile.info_path.write_text(text, encoding="utf-8-sig")     # saved by Notepad / PowerShell 5.1
    assert profile.pixel_pitch_um == 9.0
    profile.write_info(frame_width=804)
    assert profile.pixel_pitch_um == 9.0 and profile.read_info()["frame_width"] == 804


def test_unparsable_profile_json_is_backed_up_before_it_is_rewritten(tmp_path):
    profile = CameraProfile.for_camera(tmp_path, "poa", "Apollo-M MAX", "A1")
    profile.set_pixel_pitch(9.0)
    broken = profile.info_path.read_text(encoding="utf-8").rstrip().rstrip("}") + ',}'   # trailing comma
    profile.info_path.write_text(broken, encoding="utf-8")
    assert profile.pixel_pitch_um is None
    profile.write_info(frame_width=804)
    backups = list(profile.root.glob("profile.json.unreadable-*"))
    assert len(backups) == 1 and backups[0].read_text(encoding="utf-8") == broken
    assert profile.read_info()["frame_width"] == 804


def test_locked_profile_json_is_not_overwritten(tmp_path, monkeypatch):
    import pytest
    profile = CameraProfile.for_camera(tmp_path, "poa", "Apollo-M MAX", "A1")
    profile.set_pixel_pitch(9.0)
    before = profile.info_path.read_bytes()
    real_read_text = Path.read_text

    def locked(self, *args, **kwargs):
        if self == profile.info_path:
            raise PermissionError("in use by another process")
        return real_read_text(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", locked)
    with pytest.raises(PermissionError):
        profile.write_info(frame_width=1)
    with pytest.raises(PermissionError):
        profile.set_pixel_pitch(5.0)
    monkeypatch.undo()
    assert profile.info_path.read_bytes() == before


def test_pitch_warnings_without_the_sharing_reasons(tmp_path):
    model_only = CameraProfile.for_camera(tmp_path, "genicam", "Uranus-C", None)
    model_only.set_pixel_pitch(3.45)
    assert model_only.pitch_warnings(sharing=False) == []
    assert model_only.pitch_warnings(sdk_pitch_um=5.0, sharing=False) == [
        "the camera reports 5 µm, the profile has 3.45 µm"]
