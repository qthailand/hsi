"""Automatic radiometric calibration of a finished scan (Phase 3).

* T1: a scan whose setting matches the active reference is calibrated with exactly the values the
  Calibration window writes with the same factors, whatever its length and speed.
* T6: a scan of another setting (exposure, gain, bin, bands), an old reference or another sensor
  temperature is left in counts, with the reason.
* The calibrated cube's export header names the reference (mode, scan time, age, dT, ROI tool) and
  drops the raw-count fields.
* Scan window: the *Auto radiometric calibration* box decides per scan; the raw cube stays; a
  result for a scan already replaced, or unticked meanwhile, is dropped.
"""
import datetime
import gc
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtWidgets import QApplication  # noqa: E402

from modules.cube_io.envi import parse_envi_header, release_band_maps  # noqa: E402
from modules.cube_io.writers import HypercubeWriter, metadata_from_header  # noqa: E402
from modules.radiometric import (RadiometricReferenceStore, apply_reference, apply_rowwise_factors,  # noqa: E402
                                 compute_rowwise_factors_array, create_datacube_logic, plan_auto_calibration,
                                 reflectance_export_metadata)
from modules.radiometric.auto import memory_problem, scan_start_time  # noqa: E402
from test_radiometric_reference import B, L, META, S, T0, TABLE, WL, counts_cube, key, roi  # noqa: E402

REF_T = 25.0


def scan_meta(**changes):
    """Metadata of a later scan: same setting, other length and speed, 1 h after the reference."""
    meta = {**META, "speed_um_s": 1500.0, "distance_mm": 90.0,
            "started_at": (T0 + datetime.timedelta(hours=1)).isoformat(),
            "sensor_temperature_c_start": REF_T + 0.4, "sensor_temperature_c_end": REF_T + 0.6}
    meta.update(changes)
    return meta


def make_store(folder, activate=True, **key_changes):
    store = RadiometricReferenceStore(folder)
    white = counts_cube(np.uint16, seed=1)
    result = compute_rowwise_factors_array(white, WL, str(TABLE), 2, roi(), source_name="scan 10:00",
                                           window_fit="linear")
    ref = store.save(result["factors"], key(**key_changes), reflectance_profile=TABLE.name, avg_window_size=2,
                     mask=roi(), roi_mean_spectrum=result["roi_mean_spectrum"], sensor_temperature_c=REF_T,
                     info={"source": "scan 10:00", "roi": {"tool": "detect"}, "out_of_range_bands": 0,
                           "table_range_nm": [250.0, 2500.0]},
                     acquired_at=T0.isoformat(), created_at=T0, activate=activate)
    return store, ref


def long_scan(samples=23, seed=5):
    """A scan of the same rows and bands, longer than the reference scan."""
    rng = np.random.default_rng(seed)
    return (rng.uniform(500, 30000, (L, samples, B))).astype(np.uint16)


@pytest.fixture(autouse=True)
def _release_maps():
    yield
    release_band_maps()


# ── matching and applying ───────────────────────────────────────────────────

def test_T1_a_matching_scan_gets_exactly_the_manual_calibration(tmp_path):
    store, ref = make_store(tmp_path / "refs")
    scan = long_scan()
    plan = plan_auto_calibration(store, scan_meta(), WL, scan.shape[0])
    assert plan.ok and plan.reference.id == ref.id
    auto = apply_reference(scan, plan.reference, WL)

    # the Calibration window's path: the same factors applied to the scan written as ENVI
    path = str(tmp_path / "scan.bip")
    scan.tofile(path)
    with open(path + ".hdr", "w") as h:
        h.write(f"ENVI\nsamples = {scan.shape[1]}\nlines = {L}\nbands = {B}\ndata type = 12\n"
                "interleave = bip\nbyte order = 0\nwavelength = {" + ",".join(f"{v:.2f}" for v in WL) + "}\n")
    meta = parse_envi_header(path)
    out = str(tmp_path / "scan_cal.bip")
    create_datacube_logic({"raw_filepath": path, "raw_meta": meta, "save_path": out,
                           "crop_coords": (0, scan.shape[1], 0, L), "is_wavelength": True, "band_count": B,
                           "factors": None, "rowwise_factors": ref.factors(), "binning_factor": 1,
                           "factor_wavelengths": WL})
    manual = np.fromfile(out, dtype=np.float32).reshape(scan.shape)
    assert auto.dtype == np.float32 and auto.shape == scan.shape
    np.testing.assert_array_equal(auto, manual)
    np.testing.assert_array_equal(auto, apply_rowwise_factors(scan, ref.factors(), WL, WL))
    assert scan.dtype == np.uint16                     # the raw cube is untouched


@pytest.mark.parametrize("change,needle", [
    ({"exposure_ms": 12.0}, "exposure"),
    ({"gain": 200.0}, "gain"),
    ({"camera_bin": 1}, "bin"),
    ({"resolution_nm": 4.0}, "bin width"),
    ({"smile_corrected": False}, "smile"),
])
def test_T6_another_setting_is_not_applied_and_says_why(tmp_path, change, needle):
    store, ref = make_store(tmp_path / "refs")
    plan = plan_auto_calibration(store, scan_meta(**change), WL, L)
    assert not plan.ok and plan.wanted
    assert ref.id in plan.summary() and needle in plan.summary().lower()
    assert plan.header_fields() == {}


def test_T6_other_bands_or_rows_are_not_applied(tmp_path):
    store, _ref = make_store(tmp_path / "refs")
    assert plan_auto_calibration(store, scan_meta(), WL + 1.5, L).ok       # within a quarter band
    assert not plan_auto_calibration(store, scan_meta(), WL + 30.0, L).ok  # another wavelength range
    assert not plan_auto_calibration(store, scan_meta(), WL[:-1], L).ok
    assert not plan_auto_calibration(store, scan_meta(), WL, L - 1).ok


def test_age_and_temperature_limits(tmp_path):
    store, _ref = make_store(tmp_path / "refs")
    old = plan_auto_calibration(store, scan_meta(started_at=(T0 + datetime.timedelta(hours=5)).isoformat()), WL, L)
    assert not old.ok and "old" in old.summary()
    warm = plan_auto_calibration(store, scan_meta(sensor_temperature_c_start=REF_T + 3,
                                                  sensor_temperature_c_end=REF_T + 3), WL, L)
    assert not warm.ok and "temperature" in warm.summary()
    ok = plan_auto_calibration(store, scan_meta(), WL, L)
    assert ok.ok
    assert ok.age_hours() == pytest.approx(1.0) and ok.delta_t_c() == pytest.approx(0.5)
    assert "1.0 h" in ok.summary() and "+0.5 C" in ok.summary()


def test_no_active_reference_needs_no_message(tmp_path):
    store, _ref = make_store(tmp_path / "refs", activate=False)
    plan = plan_auto_calibration(store, scan_meta(), WL, L)
    assert not plan.ok and not plan.wanted
    empty = plan_auto_calibration(RadiometricReferenceStore(tmp_path / "none"), scan_meta(), WL, L)
    assert not empty.ok and not empty.wanted


def test_scan_start_time_reads_iso_and_z():
    assert scan_start_time({"started_at": "2026-11-04T03:00:00Z"}) == T0
    assert scan_start_time({"started_at": "not a time"}) is None
    assert scan_start_time({}) is None


def test_memory_check():
    assert memory_problem((100, 100, 100), available=10 ** 9) is None
    assert "not enough free memory" in memory_problem((1000, 1000, 300), available=10 ** 9)


# ── the export header of the reflectance ────────────────────────────────────

def test_header_names_the_reference_and_drops_the_count_fields(tmp_path):
    store, ref = make_store(tmp_path / "refs")
    plan = plan_auto_calibration(store, scan_meta(), WL, L)
    fields = plan.header_fields()
    assert fields["reflectance_reference"] == TABLE.name
    assert fields["reflectance_reference_cube"] == f"{ref.id} (scan 10:00)"
    assert fields["reflectance_reference_mode"] == "automatic"
    assert fields["reflectance_reference_scanned"] == T0.isoformat()
    assert fields["reflectance_reference_age_h"] == pytest.approx(1.0)
    assert fields["reflectance_reference_delta_t_c"] == pytest.approx(0.5)
    assert fields["reflectance_reference_roi"] == "detect"

    scan_export = {**scan_meta(), "bit_depth": 16, "sensor_bit_depth": 12, "full_scale": 65520,
                   "calibration_warnings": "wavelength rms high"}
    meta = reflectance_export_metadata(scan_export, {**fields, "calibration_warnings": "2 bands outside"})
    assert not {"bit_depth", "sensor_bit_depth", "full_scale"} & set(meta)
    assert meta["calibration_warnings"] == "wavelength rms high; 2 bands outside"
    assert meta["exposure_ms"] == 10.0                 # the scan's own metadata stays

    cube = apply_reference(long_scan(), ref, WL)
    out = str(tmp_path / "refl.bip")
    HypercubeWriter(save_path=out, config=meta, hypercube=cube.transpose(2, 0, 1), linear_spectrum=WL).run()
    text = open(out + ".hdr", encoding="utf-8").read()
    assert "reflectance reference mode = automatic" in text
    assert f"reflectance reference cube = {ref.id} (scan 10:00)" in text
    assert "reflectance reference age (h) = 1" in text
    assert "data full scale" not in text and "data bit depth" not in text
    back = metadata_from_header(parse_envi_header(out))
    assert back["reflectance_reference_delta_t_c"] == pytest.approx(0.5)
    assert back["reflectance_reference_roi"] == "detect"


def test_warning_for_bands_outside_the_table(tmp_path):
    store, ref = make_store(tmp_path / "refs")
    ref.info["out_of_range_bands"] = 3
    plan = plan_auto_calibration(store, scan_meta(), WL, L)
    object.__setattr__(plan.match, "reference", ref)
    assert "3 bands outside the reference table (250-2500 nm)" in plan.header_fields()["calibration_warnings"]


# ── scan window + integration ───────────────────────────────────────────────

@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def setup(app, tmp_path):
    import config as app_config
    from windows.integrations import RadiometricIntegration
    from windows.scan_window import ScanWindow

    store, ref = make_store(tmp_path / "profile" / "radiometric")
    win = ScanWindow(app_config.AppConfig())
    status = []
    controller = NS(win=win, camera_profile=NS(radiometric_folder=store.folder))
    host = NS(scan_controller=controller, show_status=status.append, parent_widget=None)
    integration = RadiometricIntegration(host)
    state = {"meta": scan_meta()}
    win.auto_calibration_requested.connect(
        lambda cube, wl: integration.auto_calibrate(cube, wl, metadata=state["meta"]))
    yield NS(win=win, integration=integration, ref=ref, status=status, state=state, app=app)
    integration.wait_auto_calibration(10)
    win.auto_calibration_requested.disconnect()
    win._result_at_risk = False
    win.close()
    # destroyed here, on the GUI thread: left to the cycle collector, the window could be freed by
    # whichever thread happens to trigger a collection
    from PyQt5 import sip
    sip.delete(win)
    gc.collect()


def settle(s):
    assert s.integration.wait_auto_calibration(10)
    for _ in range(5):
        s.app.processEvents()


def test_a_finished_scan_is_calibrated_and_the_raw_cube_stays(setup):
    s = setup
    scan = long_scan()
    s.win.set_cube_ready(scan, WL)
    assert s.win.scan_calibration_label.text().startswith("Last scan: calibrating with")
    settle(s)
    reflectance = s.win.calibrated_cube()
    np.testing.assert_array_equal(reflectance, apply_rowwise_factors(scan, s.ref.factors(), WL, WL))
    assert s.win._pending_cube is scan                 # Open Cube Viewer / Calibration keep the counts
    assert s.win.open_reflectance_btn.isVisibleTo(s.win)
    assert s.win.scan_calibration_label.text() == f"Last scan: calibrated with {s.ref.id} " \
                                                  "(reference scanned 1.0 h before, dT +0.5 C)"
    assert s.win.calibration_header(reflectance)["reflectance_reference_mode"] == "automatic"
    assert s.win.calibration_header(scan) is None
    assert any(s.ref.id in text for text in s.status)
    s.win.mark_result_saved(reflectance)               # exporting the reflectance saves the result
    assert not s.win.has_unsaved_result()


def test_a_mismatch_is_shown_and_nothing_is_calibrated(setup):
    s = setup
    s.state["meta"] = scan_meta(exposure_ms=12.0)
    s.win.set_cube_ready(long_scan(), WL)
    settle(s)
    assert s.win.calibrated_cube() is None
    assert not s.win.open_reflectance_btn.isVisibleTo(s.win)
    text = s.win.scan_calibration_label.text()
    assert text.startswith(f"Last scan: not calibrated - {s.ref.id} not applied") and "exposure" in text


def test_the_box_decides_per_scan(setup):
    s = setup
    s.win.auto_radiometric_box.setChecked(False)
    scan = long_scan()
    s.win.set_cube_ready(scan, WL)
    settle(s)
    assert s.win.calibrated_cube() is None and not s.win.scan_calibration_label.isVisibleTo(s.win)
    s.win.auto_radiometric_box.setChecked(True)        # ticked after the scan: that scan is calibrated
    settle(s)
    assert s.win.calibrated_cube() is not None
    s.win.auto_radiometric_box.setChecked(False)       # unticked: it is back in counts only
    assert s.win.calibrated_cube() is None and not s.win.open_reflectance_btn.isVisibleTo(s.win)


def test_unticking_while_it_runs_drops_the_result(setup):
    s = setup
    s.win.set_cube_ready(long_scan(), WL)
    s.win.auto_radiometric_box.setChecked(False)
    settle(s)
    assert s.win.calibrated_cube() is None


def test_a_result_for_a_replaced_scan_is_dropped(setup):
    s = setup
    first, second = long_scan(seed=1), long_scan(seed=2)
    s.win.set_cube_ready(first, WL)
    s.win.set_cube_ready(second, WL)                   # the next scan finished before the first result
    settle(s)
    np.testing.assert_array_equal(s.win.calibrated_cube(),
                                  apply_rowwise_factors(second, s.ref.factors(), WL, WL))


def test_a_new_scan_clears_the_reflectance(setup):
    s = setup
    s.win.set_cube_ready(long_scan(), WL)
    settle(s)
    s.win.clear_scan_calibration()                     # what ScanController does when a scan starts
    assert s.win.calibrated_cube() is None and not s.win.open_reflectance_btn.isVisibleTo(s.win)
    assert not s.win.scan_calibration_label.isVisibleTo(s.win)


def test_a_failure_keeps_the_counts_and_says_so(setup, monkeypatch):
    s = setup
    import modules.radiometric.auto as auto

    def boom(*a, **k):
        raise MemoryError("no room")
    monkeypatch.setattr(auto, "apply_reference", boom)
    s.win.set_cube_ready(long_scan(), WL)
    settle(s)
    assert s.win.calibrated_cube() is None
    assert "failed (no room)" in s.win.scan_calibration_label.text()


def test_save_on_the_unsaved_question_exports_the_reflectance(setup, monkeypatch):
    s = setup
    from PyQt5.QtWidgets import QMessageBox
    scan = long_scan()
    s.win.set_cube_ready(scan, WL)
    settle(s)
    sent = []
    s.win.save_result_requested.connect(lambda cube, wl: sent.append(cube))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Save))
    assert not s.win.confirm_discard_result("Closing")
    assert sent and sent[0] is s.win.calibrated_cube()


def test_the_viewer_of_the_reflectance_gets_the_reference_header(setup):
    s = setup
    from windows.main_window import MainWindow
    scan = long_scan()
    s.win.set_cube_ready(scan, WL)
    settle(s)
    opened = []
    fake = NS(scan_window=s.win, _scan_export_metadata=lambda: {**scan_meta(), "full_scale": 65520, "bit_depth": 16},
              create_cube_viewer=lambda cube, wl, title=None, camera_bits=None: opened.append((cube, title, camera_bits)))
    MainWindow._create_scan_cube_viewer(fake, s.win.calibrated_cube(), WL)
    MainWindow._create_scan_cube_viewer(fake, scan, WL)
    (_c1, title1, meta1), (_c2, title2, meta2) = opened
    assert "Reflectance Viewer" in title1 and s.ref.id in title1
    assert meta1["reflectance_reference_mode"] == "automatic" and "full_scale" not in meta1
    assert title2 is None and meta2["full_scale"] == 65520 and "reflectance_reference" not in meta2


# ── frame by frame (the recorder multiplies every recorded frame) ───────────

def frame_factors(rows=L, bands=B, seed=3):
    return np.random.default_rng(seed).uniform(1e-5, 4e-5, (rows, bands)).astype(np.float32)


def test_the_recorder_multiplies_every_recorded_frame_and_leaves_the_offered_one():
    from modules.acquisition.recorder import ScanRecorder
    from modules.cube_io.core import create_pushbroom_cube_from_corrected
    scan, F = long_scan(), frame_factors()
    rec = ScanRecorder()
    rec.set_recording(True, factors=F)
    offered = [np.ascontiguousarray(scan[:, i, :]) for i in range(scan.shape[1])]
    for frame in offered:
        assert rec.offer(frame, frame, keep_raw=False)
    assert all(f.dtype == np.uint16 for f in offered)          # the displayed frames stay counts
    frames = rec.take_frames()
    assert all(f.dtype == np.float32 for f in frames) and rec.factor_error is None
    cube = create_pushbroom_cube_from_corrected(frames)
    # T1 for the frame path: the same values as the cube calibrated after the scan
    np.testing.assert_array_equal(cube, apply_rowwise_factors(scan, F, WL, WL))
    rec.set_recording(True)                                    # the next recording without factors
    rec.offer(offered[0], offered[0], keep_raw=False)
    assert rec.take_frames()[0].dtype == np.uint16 and rec.factors is None


def test_factors_are_latched_with_the_arming_and_a_misfit_frame_is_flagged():
    from modules.acquisition.recorder import ScanRecorder
    F = frame_factors()
    rec = ScanRecorder()
    rec.set_recording(True, factors=F)
    F[:] = 1.0                                                  # the caller's array: copied at arming
    assert not np.array_equal(rec.factors, F) and not rec.factors.flags.writeable
    rec.set_recording(True, factors=None)                       # already armed: kept
    assert rec.factors is not None
    misfit = np.ones((L, B + 1), np.uint16)
    rec.offer(misfit, misfit, keep_raw=False)
    assert "does not fit" in rec.factor_error
    assert rec.take_frames()[0].dtype == np.uint16              # recorded in counts, flagged


def test_the_engine_hands_the_factors_to_the_recorder():
    import threading
    from modules.acquisition.engine import AcquisitionEngine
    from modules.acquisition.recorder import ScanRecorder
    fake = NS(_lock=threading.Lock(), recorder=ScanRecorder(), _armed_ns=0, _record_start_ns=None,
              _clock_sync_pending=False)
    AcquisitionEngine.set_recording(fake, True, start_ns=5, factors=frame_factors())
    assert fake.recorder.enabled and fake.recorder.factors is not None and fake._clock_sync_pending


def test_counts_are_rebuilt_exactly_from_the_reflectance():
    from modules.radiometric import counts_from_reflectance
    rng = np.random.default_rng(9)
    counts = rng.integers(0, 65536, (L, 31, B), dtype=np.uint16)
    F = rng.uniform(1e-6, 2.0, (L, B)).astype(np.float32)       # far wider than real factors
    reflectance = apply_rowwise_factors(counts, F, WL, WL)
    np.testing.assert_array_equal(counts_from_reflectance(reflectance, F, rows_per_chunk=5), counts)
    np.testing.assert_array_equal(counts_from_reflectance(reflectance[:, 4, :], F), counts[:, 4, :])
    with pytest.raises(ValueError):
        counts_from_reflectance(reflectance, F[:-1])


def test_plan_at_start_and_check_at_the_end(tmp_path):
    from modules.radiometric import finish_frame_calibration, plan_frame_calibration
    store, ref = make_store(tmp_path / "refs")
    start = scan_meta(sensor_temperature_c_end=None)              # only the start temperature known
    plan, frame = plan_frame_calibration(store, start, WL, L)
    assert plan.ok and frame is not None and frame.reference.id == ref.id
    assert frame.factors.dtype == np.float32 and not frame.factors.flags.writeable
    np.testing.assert_array_equal(frame.factors, ref.factors())

    final, problems = finish_frame_calibration(frame, scan_meta())   # start 25.4, end 25.6
    assert not problems and final.ok
    assert final.header_fields()["reflectance_reference_delta_t_c"] == pytest.approx(0.5)
    warm, problems = finish_frame_calibration(frame, scan_meta(sensor_temperature_c_end=REF_T + 6))
    assert not warm.ok and any("temperature" in p for p in problems)

    other, none = plan_frame_calibration(store, scan_meta(gain=200.0), WL, L)
    assert not other.ok and none is None and "gain" in other.summary()


def test_factors_with_nan_bands_are_left_to_the_after_scan_path(tmp_path):
    from modules.radiometric import plan_frame_calibration
    store, ref = make_store(tmp_path / "refs")
    bad = ref.factors().copy()
    bad[:, 0] = np.nan                                           # a band outside the table
    np.save(ref.folder / "factors.npy", bad)
    plan, frame = plan_frame_calibration(store, scan_meta(), WL, L)
    assert plan.ok and frame is None


# ── the controller's start and end ──────────────────────────────────────────

def fake_controller(store, box_checked=True, preview_id=None, meta=None, scan_seconds=2.0, frame_rate=50.0):
    from controllers.scan_controller import ScanController
    win = NS(auto_radiometric_box=NS(isChecked=lambda: box_checked), expected_scan_seconds=lambda: scan_seconds)
    fake = NS(win=win, camera_profile=NS(radiometric_folder=store.folder),
              session=NS(reference_preview_id=preview_id),
              preview_thread=NS(binner_lambda_out=WL, recorder=NS(factor_error=None),
                                correction_info=lambda: {"frame_rate_hz": frame_rate}),
              _last_spatial_height=L, _frame_calibration=None)
    fake._frames_to_counts = ScanController._frames_to_counts
    fake._frame_calibration_memory_problem = (
        lambda shape: ScanController._frame_calibration_memory_problem(fake, shape))
    def metadata(at_start=False, start_temperature_c=None):
        end = dict(meta or scan_meta())
        if not at_start:
            return end                                         # the scan that has ended
        return {**end, "sensor_temperature_c_start": start_temperature_c, "sensor_temperature_c_end": None}
    fake.scan_reference_metadata = metadata
    fake._plan_frame_calibration = lambda t: ScanController._plan_frame_calibration(fake, t)
    fake._finish_frame_calibration = lambda frames: ScanController._finish_frame_calibration(fake, frames)
    return fake


def frames_of(scan, factors):
    return [np.multiply(np.ascontiguousarray(scan[:, i, :]), factors, dtype=np.float32)
            for i in range(scan.shape[1])]


def test_the_controller_chooses_at_start_and_keeps_the_reflectance_at_the_end(tmp_path):
    store, ref = make_store(tmp_path / "refs")
    fake = fake_controller(store)
    frame, note = fake._plan_frame_calibration(REF_T + 0.4)
    assert frame is not None and note == ("working", f"This scan: calibrated frame by frame with {ref.id}")
    fake._frame_calibration = frame
    frames = frames_of(long_scan(), frame.factors)
    kept, calibration = fake._finish_frame_calibration(frames)
    assert kept is frames and fake._frame_calibration is None
    assert calibration["header"]["reflectance_reference_mode"] == "automatic, frame by frame"
    assert calibration["text"].startswith(f"Last scan: calibrated with {ref.id}")
    assert calibration["text"].endswith("frame by frame")


def test_the_controller_turns_the_frames_back_into_counts_when_the_check_fails(tmp_path):
    store, _ref = make_store(tmp_path / "refs")
    fake = fake_controller(store, meta=scan_meta(sensor_temperature_c_end=REF_T + 8))
    fake._frame_calibration, _note = fake._plan_frame_calibration(REF_T)
    scan = long_scan()
    frames = frames_of(scan, fake._frame_calibration.factors)
    counts, calibration = fake._finish_frame_calibration(frames)
    assert calibration is None
    assert counts is frames                                    # in place: each float32 frame freed
    np.testing.assert_array_equal(np.stack(counts, axis=1), scan)


def test_a_scan_too_large_for_reflectance_is_recorded_in_counts(tmp_path):
    store, _ref = make_store(tmp_path / "refs")
    frame, (state, text) = fake_controller(store, scan_seconds=1e9)._plan_frame_calibration(REF_T)
    assert frame is None and state == "not_applied" and "not enough free memory" in text
    frame, _note = fake_controller(store, frame_rate=None)._plan_frame_calibration(REF_T)
    assert frame is not None                                  # frame rate unknown: no refusal at Start


def test_no_frame_calibration_unticked_for_a_visual_selection_or_without_a_match(tmp_path):
    store, _ref = make_store(tmp_path / "refs")
    assert fake_controller(store, box_checked=False)._plan_frame_calibration(REF_T) == (None, None)
    assert fake_controller(store, preview_id=3)._plan_frame_calibration(REF_T) == (None, None)
    frame, (state, text) = fake_controller(store, meta=scan_meta(exposure_ms=12.0))._plan_frame_calibration(REF_T)
    assert frame is None and state == "not_applied" and "exposure" in text
    inactive, _ = make_store(tmp_path / "inactive", activate=False)
    assert fake_controller(inactive)._plan_frame_calibration(REF_T) == (None, None)


def test_the_start_metadata_leaves_out_the_last_scans_temperatures():
    from controllers.scan_controller import ScanController
    fake = NS(_raw_metadata={"exposure_ms": 10.0, "full_scale": 65520}, state="SCANNING", SCANNING="SCANNING",
              last_scan_header={"sensor_temperature_c_end": 30.0},
              _scan_header_metadata=lambda: {"dark_corrected": True, "sensor_temperature_c_start": 31.0,
                                             "sensor_temperature_c_end": 32.0, "full_scale": 4095})
    fake.state = "PREVIEW"                                     # Start: the plan is made before SCANNING
    meta = ScanController.scan_reference_metadata(fake, at_start=True, start_temperature_c=24.5)
    assert meta["sensor_temperature_c_start"] == 24.5 and "sensor_temperature_c_end" not in meta
    assert meta["dark_corrected"] and meta["full_scale"] == 65520     # the bit depth of the scan start
    # no temperature reading at the start: still the current corrections, never the last scan's header
    blind = ScanController.scan_reference_metadata(fake, at_start=True, start_temperature_c=None)
    assert blind["dark_corrected"] and not any(k.startswith("sensor_temperature_c") for k in blind)
    assert ScanController.scan_reference_metadata(fake)["sensor_temperature_c_end"] == 30.0   # ended


# ── the scan window with a cube calibrated while recorded ───────────────────

def test_the_window_holds_the_reflectance_and_gives_the_counts_back(setup):
    s = setup
    scan, F = long_scan(), frame_factors()
    reflectance = apply_rowwise_factors(scan, F, WL, WL)
    sent = []
    s.win.radiometric_reference_requested.connect(lambda cube, wl: sent.append(cube))
    s.win.set_cube_ready(reflectance, WL, calibration={
        "header": {"reflectance_reference_mode": "automatic, frame by frame"}, "factors": F,
        "text": "Last scan: calibrated with ref_x, frame by frame"})
    settle(s)
    assert s.win._pending_cube is None and s.win.calibrated_cube() is reflectance
    assert s.win.open_reflectance_btn.isVisibleTo(s.win)
    assert s.win.scan_calibration_label.text() == "Last scan: calibrated with ref_x, frame by frame"
    assert s.win.has_unsaved_result()
    assert s.win.calibration_header(reflectance)["reflectance_reference_mode"] == "automatic, frame by frame"
    s.win._on_save_reference()                                 # a reference is fitted on counts
    np.testing.assert_array_equal(sent[0], scan)
    assert s.win.counts_cube() is sent[0]                      # rebuilt once, then kept
    s.win.mark_result_saved(reflectance)
    assert not s.win.has_unsaved_result()


def test_unticking_after_a_frame_by_frame_scan_keeps_its_counts(setup):
    s = setup
    scan, F = long_scan(), frame_factors()
    s.win.set_cube_ready(apply_rowwise_factors(scan, F, WL, WL), WL,
                         calibration={"header": {}, "factors": F, "text": "Last scan: calibrated"})
    s.win.auto_radiometric_box.setChecked(False)
    assert s.win.calibrated_cube() is None and not s.win.open_reflectance_btn.isVisibleTo(s.win)
    np.testing.assert_array_equal(s.win.counts_cube(), scan)


def test_a_new_reference_recalibrates_a_scan_calibrated_with_an_older_one(setup):
    s = setup
    scan, F_old = long_scan(), frame_factors()                  # frames calibrated with an older reference
    s.win.set_cube_ready(apply_rowwise_factors(scan, F_old, WL, WL), WL,
                         calibration={"header": {}, "factors": F_old, "text": "Last scan: calibrated with ref_old"})
    old_token = s.win.calibration_token()
    assert s.win.recalibrate()                                  # what saving + activating a reference does
    settle(s)
    np.testing.assert_array_equal(s.win.counts_cube(), scan)
    np.testing.assert_array_equal(s.win.calibrated_cube(), apply_rowwise_factors(scan, s.ref.factors(), WL, WL))
    assert s.win.scan_calibration_label.text().startswith(f"Last scan: calibrated with {s.ref.id}")
    # a result of a request made before (another reference) is refused
    assert not s.win.set_calibrated_cube(s.win.counts_cube(), np.zeros(1), {}, "stale", token=old_token)


def test_the_integration_recalibrates_after_a_reference_is_saved(setup):
    s = setup
    scan, F_old = long_scan(), frame_factors()
    s.win.set_cube_ready(apply_rowwise_factors(scan, F_old, WL, WL), WL,
                         calibration={"header": {}, "factors": F_old, "text": "Last scan: calibrated with ref_old"})
    s.integration._on_reference_saved(s.ref, s.integration.host.scan_controller)
    settle(s)
    np.testing.assert_array_equal(s.win.calibrated_cube(), apply_rowwise_factors(scan, s.ref.factors(), WL, WL))


def test_a_note_replaces_the_calibration_after_the_scan(setup):
    s = setup
    s.win.set_cube_ready(long_scan(), WL, note=("failed", "Last scan: not calibrated - not enough memory"))
    settle(s)
    assert s.win.calibrated_cube() is None and s.win._calibrating_cube is None
    assert s.win.scan_calibration_label.text() == "Last scan: not calibrated - not enough memory"


def test_the_box_is_locked_during_a_scan(setup):
    s = setup
    s.win.set_scanning(True)
    assert not s.win.auto_radiometric_box.isEnabled()
    s.win.set_scanning(False)
    assert s.win.auto_radiometric_box.isEnabled()


def _with_flatfield(fake, folder, switch_on=True):
    """``fake`` plus a flat-field store holding one profile of the test setting, and the Flat-field switch."""
    from controllers.scan_controller import ScanController
    from modules.flatfield import FlatFieldStore
    store = FlatFieldStore(folder)
    prof = (np.linspace(0.6, 1.2, L)[:, None] * np.linspace(0.9, 1.1, B)[None, :]).astype(np.float32)
    saved = store.save(prof, key(), mask=np.ones((L, 8), bool), acquired_at=T0.isoformat(), created_at=T0)
    fake.camera_profile.flatfield_folder = folder
    fake.win.flatfield_enabled = lambda: switch_on
    fake._flatfield_store = lambda: ScanController._flatfield_store(fake)
    fake._plan_flatfield_frame = lambda t: ScanController._plan_flatfield_frame(fake, t)
    fake._without_flatfield = lambda frame: ScanController._without_flatfield(fake, frame)
    return saved, prof


def test_flatfield_alone_evens_the_counts_frame_by_frame(tmp_path):
    store, _ref = make_store(tmp_path / "refs")
    fake = fake_controller(store, box_checked=False)
    saved, prof = _with_flatfield(fake, tmp_path / "flat")
    frame, (state, text) = fake._plan_frame_calibration(REF_T)
    assert frame is not None and frame.kind == "flatfield" and state == "working" and saved.id in text
    np.testing.assert_allclose(frame.factors, 1.0 / prof, rtol=1e-6)
    fake._frame_calibration = frame
    scan = long_scan()
    frames = frames_of(scan, frame.factors)
    kept, calibration = fake._finish_frame_calibration(frames)
    assert calibration["kind"] == "flatfield" and calibration["header"]["flatfield_profile"] == saved.id
    assert "reflectance_reference" not in calibration["header"]
    fake._frames_to_counts(kept, calibration["factors"])         # the counts come back exactly
    np.testing.assert_array_equal(np.stack(kept, axis=1), scan)


def test_flatfield_switched_off_leaves_counts_or_takes_it_out_of_the_reflectance(tmp_path):
    store, _ref = make_store(tmp_path / "refs")
    fake = fake_controller(store, box_checked=False)
    _with_flatfield(fake, tmp_path / "flat", switch_on=False)
    assert fake._plan_frame_calibration(REF_T) == (None, None)    # neither flat nor reflectance: counts
    plain, _ = fake_controller(store)._plan_frame_calibration(REF_T)
    same, note = fake._without_flatfield(plain)                    # made without a profile: unchanged
    assert same is plain and note == ""


def _flat_reference(folder, prof, flat_id, keep):
    """A store whose active reference was fitted with the profile ``prof`` (``info.flatfield`` =
    ``flat_id``); ``keep``: ``prof`` is stored with it (``flatfield.npy``), else only its id."""
    from modules.radiometric import compute_flatfield_factors_array
    store = RadiometricReferenceStore(folder)
    result = compute_flatfield_factors_array(counts_cube(np.uint16, seed=1), WL, str(TABLE), roi(), prof)
    ref = store.save(result["factors"], key(), reflectance_profile=TABLE.name, avg_window_size=2, mask=roi(),
                     flatfield=prof if keep else None, sensor_temperature_c=REF_T,
                     info={"flatfield": flat_id}, acquired_at=T0.isoformat(), created_at=T0, activate=True)
    return store, ref


@pytest.mark.parametrize("keep", [True, False])
def test_flatfield_switched_off_takes_the_profile_out_of_the_reflectance(tmp_path, keep):
    """Switched off, a reference fitted with a profile gets ``factors x F / F_ROI``: one factor per band,
    the reference target's rows at their own factors (R there, not R x F_ROI). ``F`` is the copy kept
    with the reference, or for an older reference the store's profile its id names."""
    from modules.radiometric.auto import FrameCalibration
    fake = fake_controller(RadiometricReferenceStore(tmp_path / "unused"))
    saved, prof = _with_flatfield(fake, tmp_path / "flat", switch_on=False)
    store, ref = _flat_reference(tmp_path / "refs", prof, saved.id, keep)
    assert (ref.folder / "flatfield.npy").is_file() == keep
    if keep:
        np.testing.assert_array_equal(ref.flatfield(), prof)
        for path in (tmp_path / "flat").rglob("*.npy"):           # the store's copy is not needed
            path.unlink()
    else:
        assert ref.flatfield() is None
    frame, _ = fake_controller(store)._plan_frame_calibration(REF_T)
    out, note = fake._without_flatfield(frame)
    assert isinstance(out, FrameCalibration) and note == f" without its flat-field {saved.id}"
    per_row = roi().sum(axis=1).astype(np.float64)
    flat_at_roi = per_row @ prof.astype(np.float64) / per_row.sum()
    assert not np.allclose(flat_at_roi, 1.0)                       # the test profile is not 1 at the ROI
    np.testing.assert_allclose(out.factors, frame.factors * prof / flat_at_roi, rtol=1e-5)
    np.testing.assert_allclose(out.factors / out.factors[0], 1.0, rtol=1e-5)


def test_a_profile_the_factors_were_not_fitted_with_is_refused(tmp_path):
    """The store's profile of that id no longer fits the factors (or a wrong copy is given): the
    reference is not stored with it, and switched off it keeps its flat-field (told so)."""
    fake = fake_controller(RadiometricReferenceStore(tmp_path / "unused"))
    saved, prof = _with_flatfield(fake, tmp_path / "flat", switch_on=False)
    other = prof[::-1].copy()                                       # not the profile the factors hold
    with pytest.raises(ValueError, match="not fitted with this flat-field profile"):
        RadiometricReferenceStore(tmp_path / "refused").save(
            (0.5 / prof).astype(np.float32), key(), reflectance_profile=TABLE.name, avg_window_size=2,
            mask=roi(), flatfield=other, info={"flatfield": saved.id})
    assert not any((tmp_path / "refused").glob("ref_*"))
    store, _ref = _flat_reference(tmp_path / "refs", other, saved.id, keep=False)   # fitted with ``other``
    frame, _ = fake_controller(store)._plan_frame_calibration(REF_T)
    out, note = fake._without_flatfield(frame)                      # the store holds ``prof`` under that id
    assert out is frame and note == f" (flat-field kept: {saved.id} unreadable)"
