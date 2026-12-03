"""Every calibration lives in its camera profile only: older folders are moved in once, and each
profile folder keeps only what is in use (the rest is in its history/)."""
import datetime
import json
from types import SimpleNamespace as NS

import numpy as np

from modules.configuration import ConfigStore
from modules.contracts import CalibrationStore, CameraProfile, CameraSetting
from modules.flatfield import FlatFieldStore
from modules.profile_migration import migrate_camera, migrate_project
from modules.radiometric.reference import RadiometricReferenceStore, ReferenceKey
from modules.wavelength_calibration import fit_wavelength

SETTING = CameraSetting("poa", 0, 2, True, (4, 6))
META = {"camera_backend": "poa", "camera_model": "M", "camera_serial": "A1", "camera_bin": 2,
        "raw_inverted": True, "exposure_ms": 10.0, "gain": 100.0, "resolution_nm": 2.0,
        "dark_corrected": True, "hot_pixel_corrected": True, "smile_corrected": False, "stage_type": "linear"}
KEY = ReferenceKey.from_scan(META, wavelengths=[400.0, 402.0, 404.0], lines=4)


def _write(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _profile(root, model="M", serial="A1"):
    profile = CameraProfile.for_camera(root / "camera_profiles", "poa", model, serial)
    profile.write_info()
    return profile


def _files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def test_older_files_move_into_the_only_profile_of_their_backend(tmp_path):
    profile = _profile(tmp_path)
    _write(profile.smile_folder / "smile_model_bin2.npz", b"own")
    _write(profile.dark_folder / "dark_b2_e10.0_g1.0_t+30.npz", b"own")
    _write(tmp_path / "smile_maps/poa/smile_model_bin1.npz", b"older1")          # profile lacks it
    _write(tmp_path / "smile_maps/poa/smile_model_bin2.npz", b"older2")          # profile has it
    _write(tmp_path / "smile_maps/poa/history/smile_model_bin2.20261001-100000.npz")
    _write(tmp_path / "dark_frames/poa/dark_b2_e10.0_g1.0.npz")                 # superseded (no temperature)
    _write(tmp_path / "dark_frames/poa/dark_b1_e5.0_g1.0.npz", b"dark")
    old = CalibrationStore(tmp_path / "calibration/wavelength/poa", tmp_path / "smile_maps/poa")
    old.save_wavelength(fit_wavelength([0, 5], [500.0, 510.0], 2, (4, 6), 2), SETTING)

    moves = migrate_camera(tmp_path, profile)

    assert (profile.smile_folder / "smile_model_bin1.npz").read_bytes() == b"older1"        # adopted
    assert (profile.smile_folder / "smile_model_bin2.npz").read_bytes() == b"own"           # kept
    assert (profile.dark_folder / "dark_b1_e5.0_g1.0.npz").read_bytes() == b"dark"
    assert (profile.wavelength_folder / "wavelength_bin2.json").exists()
    assert sorted(p.name for p in (profile.smile_folder / "history").iterdir())[0].startswith("smile_model_bin2.2026")
    assert len(list((profile.smile_folder / "history").iterdir())) == 2
    assert [p.name.split(".")[0] for p in (profile.dark_folder / "history").iterdir()] == ["dark_b2_e10"]
    for older in ("smile_maps", "dark_frames", "calibration"):
        assert not (tmp_path / older).exists()                                   # empty older folders removed
    assert len(moves) == 6
    assert migrate_camera(tmp_path, profile) == []                               # nothing left to do


def test_files_of_an_unknown_camera_go_to_the_backend_history(tmp_path):
    first, second = _profile(tmp_path, serial="A1"), _profile(tmp_path, serial="B2")
    _write(tmp_path / "smile_maps/poa/smile_model_bin1.npz")
    migrate_camera(tmp_path, first)
    assert not (first.smile_folder / "smile_model_bin1.npz").exists()
    assert not (second.smile_folder / "smile_model_bin1.npz").exists()
    assert (tmp_path / "camera_profiles/poa/history/smile_maps/smile_model_bin1.npz").exists()


def test_older_default_copies_go_to_history_and_the_default_names_the_profiles_file(tmp_path):
    config_dir = tmp_path / "config"
    ConfigStore(config_dir).initialize({"m": 0.29, "c": 400.0, "camera_backend": "poa", "camera_id": 0,
                                       "camera_index": 0, "raw_inverted": True, "default_bin": 2})
    store = ConfigStore(config_dir)
    profile = _profile(tmp_path)
    own = CalibrationStore(profile.wavelength_folder, profile.smile_folder).save_wavelength(
        fit_wavelength([0, 5], [500.0, 510.0], 2, (4, 6), 2), SETTING)
    copy = {**json.loads(own.read_text(encoding="utf-8")),
            "compatibility": {"camera_backend": "poa", "camera_id": 0, "camera_index": 0,
                              "raw_inverted": True, "camera_bin": 2}}
    active = _write(tmp_path / ("calibration/wavelength/profile_" + "a" * 32 + ".json"), json.dumps(copy).encode())
    _write(tmp_path / ("calibration/wavelength/profile_" + "b" * 32 + ".json"), json.dumps(copy).encode())
    store.set_active_wavelength(active)

    migrate_camera(tmp_path, profile, store)

    manifest = json.loads(store.manifest.read_text(encoding="utf-8"))
    assert manifest["active_wavelength"] == "camera_profiles/poa/M_A1/wavelength/wavelength_bin2.json"
    assert len(list((profile.wavelength_folder / "history").glob("profile_*.json"))) == 2
    assert not (tmp_path / "calibration").exists()
    assert abs(store.read()["c"] - 500.0) < 1e-6


def test_the_tool_lists_without_moving(tmp_path):
    _profile(tmp_path)
    older = _write(tmp_path / "smile_maps/poa/smile_model_bin3.npz")
    _write(tmp_path / "dark_frames/ximea/dark_b1_e1.0_g1.0.npz")                # no ximea profile
    planned = migrate_project(tmp_path, tmp_path / "camera_profiles", dry_run=True)
    assert len(planned) == 2 and older.exists()
    migrate_project(tmp_path, tmp_path / "camera_profiles")
    assert (tmp_path / "camera_profiles/ximea/history/dark_frames/dark_b1_e1.0_g1.0.npz").exists()
    assert not (tmp_path / "dark_frames").exists() and not (tmp_path / "smile_maps").exists()


def test_activating_a_radiometric_reference_moves_the_inactive_ones_to_history(tmp_path):
    store = RadiometricReferenceStore(tmp_path / "radiometric")
    t0 = datetime.datetime(2026, 12, 1, 10, 0, tzinfo=datetime.timezone.utc)
    save = dict(reflectance_profile="Spectralon.xlsx", avg_window_size=2, mask=np.ones((4, 6), bool))
    first = store.save(np.ones((4, 3), np.float32), KEY, created_at=t0, activate=True, **save)
    unused = store.save(np.ones((4, 3), np.float32), KEY, created_at=t0 + datetime.timedelta(minutes=1), **save)
    assert {r.id for r in store.references()} == {first.id, unused.id}        # saved, not activated yet
    second = store.save(np.full((4, 3), 2, np.float32), KEY, created_at=t0 + datetime.timedelta(minutes=2),
                        activate=True, **save)
    assert [r.id for r in store.references()] == [second.id] and store.active_ids() == [second.id]
    assert sorted(p.name for p in store.history_folder.iterdir()) == sorted([first.id, unused.id])
    assert store.load(first.id).factors()[0, 0] == 1.0                         # cubes naming it still find it
    store.deactivate(second.id)
    assert store.references() == [] and len(list(store.history_folder.iterdir())) == 3


def test_a_newer_flatfield_of_the_same_setting_moves_the_older_to_history(tmp_path):
    store = FlatFieldStore(tmp_path / "flatfield")
    t0 = datetime.datetime(2026, 12, 1, 10, 0, tzinfo=datetime.timezone.utc)
    mask = np.ones((4, 6), bool)
    first = store.save(np.ones((4, 3), np.float32), KEY, mask=mask, created_at=t0)
    other_bin = ReferenceKey.from_scan({**META, "camera_bin": 1}, wavelengths=[400.0, 402.0, 404.0], lines=4)
    kept = store.save(np.ones((4, 3), np.float32), other_bin, mask=mask, created_at=t0)
    second = store.save(np.full((4, 3), 1.1, np.float32), KEY, mask=mask,
                        created_at=t0 + datetime.timedelta(minutes=5))
    assert sorted(p.id for p in store.profiles()) == sorted([kept.id, second.id])
    assert [p.name for p in store.history_folder.iterdir()] == [first.id]
    assert store.load(first.id).profile()[0, 0] == 1.0                        # still combinable
    assert store.scans_of(first)[0].folder == store.history_folder / first.id
    assert store.find(KEY).profile.id == second.id


def test_scan_controller_runs_the_migration_when_the_camera_opens(tmp_path):
    from controllers.scan_controller import ScanController
    profile = _profile(tmp_path)
    _write(tmp_path / "smile_maps/poa/smile_model_bin4.npz")
    c = object.__new__(ScanController)
    c.config = NS(_config_store=NS(root=tmp_path))
    c.camera_profile = profile
    c._migrate_camera_profile()
    assert (profile.smile_folder / "smile_model_bin4.npz").exists()
