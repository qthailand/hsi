"""Wavelength range: a contiguous subset of the binner's grid, kept for preview and recording.

Covers the binner (bit-identity, the pixel rule, NumPy 1.x promotion), the CPU and emulated
GPU backends, the engine (start-up range, requests, refusals, re-resolution, fallbacks), the
controller slots and Start guard, the settings file, the Scan Window control and a full scan.
"""
import json
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtCore import QPoint, QPointF, Qt
from PyQt5.QtGui import QWheelEvent
from PyQt5.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as app_config
import modules.camera as camera_package
import modules.camera.factory as factory
import windows.main_window as main_window_module
import windows.scan_window as scan_window_module
from cuda_emulation import fake_cupy, fake_cv2
from hsi_fakes import FakeCamera, H, W
from test_app_smoke import isolated_config, main_window, pump, unsaved_answers  # noqa: F401  (pytest fixtures)
from test_preprocessing import Calibration, CPU_CAPS, fixture, reference
from test_reference_roi import controller as reference_controller
from controllers.scan_controller import ScanController
from modules.acquisition import AcquisitionEngine, AcquisitionSink, ScanSession
from modules.configuration import ConfigStore
from modules.wavelength_calibration import fit_wavelength
from modules.acquisition.config import parse_wavelength_ranges
from modules.acquisition.engine import MIN_RANGE_BANDS
from modules.preprocessing import PreprocessingRuntime, cupy_cuda, opencv_cuda
from modules.spectral_processing.binning import LambdaBinner, _bin_average_uint16_numba

#: calibration/wavelength/genicam/wavelength_bin2.json (GenICam SWIR at bin 2), 1280 px.
GENICAM = dict(m=0.7277153368701845, c=842.1014795620235)
GRIDS = [
    (GENICAM['m'], GENICAM['c'], 2.0, 1280),
    (GENICAM['m'], GENICAM['c'], 5.0, 1280),
    (1.62, 850.123, 3.7, 640),          # SWIR-like, odd calibration
    (0.2903, 399.791, 2.0, 1280),       # VIS (POA)
    (0.5806, 399.791, 2.0, 640),        # VIS at bin 2
]


def pixel_wavelength(binner, pixel):
    return binner.m * float(pixel) + binner.c


# ── binner ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize('m, c, step, width', GRIDS)
def test_subset_bins_equal_the_full_grid_bit_for_bit(m, c, step, width):
    full = LambdaBinner(m, c, step).fit(width)
    n = full.n_bins
    lam = full.lambda_out
    span = lam[-1] - lam[0]
    slices = [(0, 3), (n - 3, n), (1, n - 1), (n // 3, 2 * n // 3),
              full.range_bins(lam[0] + 0.1 * span, lam[-1] - 0.1 * span)]
    frames = np.random.default_rng(width).integers(0, 65536, (2, 16, width), dtype=np.uint16)
    want = full.transform(frames)
    for k0, k1 in slices:
        part = full.subset(k0, k1)
        assert part is not full and part.v_ == full.v_ and part.n_bins == k1 - k0
        assert part.source_bins == (k0, k1, n)
        np.testing.assert_array_equal(part.transform(frames), want[..., k0:k1])
        assert part.lambda_out.dtype == np.float32
        assert part.lambda_out.astype('str').tolist() == lam[k0:k1].astype('str').tolist()   # ENVI text
        for table in (part.iL, part.iR, part.w):
            assert table.dtype == np.int32 and table.flags.c_contiguous


@pytest.mark.parametrize('m, c, step, width', GRIDS)
def test_range_keeps_exactly_the_bins_whose_pixels_are_all_inside(m, c, step, width):
    full = LambdaBinner(m, c, step).fit(width)
    lam = full.lambda_out
    rng = np.random.default_rng(int(step * 10))
    bounds = [(lam[0], lam[-1]), (c, m * (width - 1) + c), (c - 50, c + 1e4)]
    bounds += [tuple(sorted(rng.uniform(c - 5, m * width + c + 5, 2))) for _ in range(40)]
    bounds += [(pixel_wavelength(full, 37), pixel_wavelength(full, width - 41))]   # bounds on pixels
    for lo, hi in bounds:
        k0, k1 = full.range_bins(lo, hi)
        inside = [all(lo - 1e-6 <= pixel_wavelength(full, p) <= hi + 1e-6 for p in range(a, b))
                  for a, b in zip(full.iL.tolist(), full.iR.tolist())]
        want = [k for k, ok in enumerate(inside) if ok]
        assert (k0, k1) == ((want[0], want[-1] + 1) if want else (0, 0))
        assert k1 - k0 == len(want)                                          # one contiguous run


def test_genicam_900_to_1650_nm():
    full = LambdaBinner(GENICAM['m'], GENICAM['c'], 2.0).fit(1280)
    assert full.n_bins == 465 and full.range_bins(900.0, 1650.0) == (29, 403)
    part = full.subset(29, 403)
    assert part.lambda_out[0] == pytest.approx(901.149, abs=1e-3)
    assert part.lambda_out[-1] == pytest.approx(1647.749, abs=1e-3)
    assert pixel_wavelength(full, part.iL[0]) >= 900.0 and pixel_wavelength(full, part.iR[-1] - 1) <= 1650.0
    assert full.range_bins(0.0, 1e9) == (0, 465) and full.range_bins(900.0, 901.0) == (0, 0)


def test_range_bins_is_the_same_under_numpy1_promotion():
    if not hasattr(np, '_set_promotion_state'):
        pytest.skip('NumPy without legacy promotion emulation')
    full = LambdaBinner(GENICAM['m'], GENICAM['c'], 2.0).fit(1280)
    bounds = [(900.0, 1650.0), (np.float32(901.1489), np.float64(1647.7488)), (842.1, 1772.9), (1000.25, 1400.75)]
    want = [full.range_bins(lo, hi) for lo, hi in bounds]
    result = []

    def legacy():                                    # the state is per thread: the Orin's NumPy 1.x rules
        np._set_promotion_state('legacy')
        try:
            refit = LambdaBinner(GENICAM['m'], GENICAM['c'], 2.0).fit(1280)
            result.extend(refit.range_bins(lo, hi) for lo, hi in bounds)
        finally:
            np._set_promotion_state('weak')
    thread = threading.Thread(target=legacy)
    thread.start(); thread.join()
    assert result == want


def test_subset_checks_its_slice_and_composes():
    full = LambdaBinner(0.5, 400.0, 2.0).fit(120)
    for k0, k1 in ((5, 5), (-1, 3), (0, full.n_bins + 1), (7, 2)):
        with pytest.raises(ValueError):
            full.subset(k0, k1)
    assert full.subset(5, 20).subset(2, 6).source_bins == (7, 11, full.n_bins)
    assert full.source_bins is None


def test_subset_compiles_no_new_numba_signature():
    full = LambdaBinner(0.5, 400.0, 2.0).fit(120)
    full.transform(np.zeros((1, 2, 120), np.uint16))
    before = len(_bin_average_uint16_numba.signatures)
    full.subset(3, 17).transform(np.zeros((1, 2, 120), np.uint16))
    assert len(_bin_average_uint16_numba.signatures) == before


# ── preprocessing backends ──────────────────────────────────────────────

@pytest.fixture
def emulated(monkeypatch):
    monkeypatch.setattr(opencv_cuda, 'cv2', fake_cv2())
    monkeypatch.setattr(cupy_cuda, 'cp', fake_cupy())


@pytest.mark.parametrize('backend', ['cpu', 'cupy_cuda', 'opencv_cuda'])
@pytest.mark.parametrize('interp', [None, 'cubic'])
def test_backends_bin_a_subset_like_the_full_grid(emulated, backend, interp):
    frame, processor = fixture(); processor.set_dark_enabled(True)
    model = Calibration(frame.shape, interp) if interp else None
    full = LambdaBinner(m=0.71, c=400.0, step=2.0).fit(frame.shape[1])        # widths 2 and 3
    k0, k1 = 3, full.n_bins - 4
    output, _ = reference(frame, processor, model, True)
    want = full.transform(output[None])[0][:, k0:k1]
    if backend == 'cpu':
        runtime = PreprocessingRuntime('cpu', CPU_CAPS)
        binned, _, _ = runtime.process_binned(frame, processor, full.subset(k0, k1), model, True)
    else:
        gpu = (cupy_cuda.CuPyCUDABackend if backend == 'cupy_cuda' else opencv_cuda.OpenCVCUDABackend)(0)
        args = (frame, processor._dark_mean, processor, True, True, model, False)
        gpu.process_binned(*args, full, False, _Silent())                     # cached full tables first
        binned, _, _ = gpu.process_binned(*args, full.subset(k0, k1), False, _Silent())
    np.testing.assert_array_equal(binned, want)


class _Silent:
    class Span:
        def __enter__(self): return self
        def __exit__(self, *args): return False
    def time(self, name): return self.Span()


# ── engine (fake camera, CPU) ───────────────────────────────────────────

class Collector(AcquisitionSink):
    def __init__(self):
        self.frames, self.errors, self.bins, self.applied, self.failed, self.wavelength = [], [], [], [], [], []

    def frame(self, frame, fps, timestamp): self.frames.append(frame)
    def error(self, message): self.errors.append(message)
    def bin_applied(self, bin_value): self.bins.append(bin_value)
    def wavelength_applied(self, profile): self.wavelength.append(profile)
    def wavelength_range_applied(self, info): self.applied.append(info)
    def wavelength_range_failed(self, requested, message): self.failed.append((requested, message))


def full_grid(bin_value=1):
    return LambdaBinner(0.5 * bin_value, 400.0, 2.0).fit(W // bin_value)


def run_engine(tmp_path, start_range=None):
    camera = FakeCamera()
    config = SimpleNamespace(smile_map_folder=str(tmp_path), preprocessing_backend='cpu', m=.5, c=400., resolution=2)
    sink = Collector()
    eng = AcquisitionEngine(camera, config, sink=sink, profile=False)
    eng.set_wavelength_range(start_range)
    thread = threading.Thread(target=eng.run_until_stopped, daemon=True)
    thread.start()
    return eng, camera, sink, thread


@pytest.fixture
def engine(tmp_path):
    eng, camera, sink, thread = run_engine(tmp_path)
    yield eng, camera, sink
    eng.request_stop(); thread.join(5)


@pytest.fixture
def ranged_engine(tmp_path):
    eng, camera, sink, thread = run_engine(tmp_path, (410.0, 450.0))
    yield eng, camera, sink
    eng.request_stop(); thread.join(5)


def wait_for(condition, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.005)
    return False


def test_without_a_range_the_engine_is_unchanged(engine):
    eng, camera, sink = engine
    assert wait_for(lambda: sink.frames and sink.applied)
    full = full_grid()
    assert sink.frames[-1].shape == (H, full.n_bins)
    np.testing.assert_array_equal(eng.binner_lambda_out, full.lambda_out)
    assert eng._binner.source_bins is None and eng.wavelength_range is None
    assert eng.wavelength_range_metadata() == {} and set(eng.binning_info()) == {'resolution_nm', 'resolution_source'}
    info = sink.applied[0]
    assert info['range_nm'] is None and info['bands'] is None and info['full_bands'] == full.n_bins
    assert info['calibrated_nm'] == (400.0, pytest.approx(459.5)) and info['step_nm'] == 2.0
    assert not sink.failed and not eng.wavelength_range_pending


def test_start_up_range_trims_the_first_frame(ranged_engine):
    eng, camera, sink = ranged_engine
    assert wait_for(lambda: sink.frames)
    full = full_grid()
    k0, k1 = full.range_bins(410.0, 450.0)
    assert (k0, k1) == (5, 25) and all(f.shape == (H, k1 - k0) for f in sink.frames)
    np.testing.assert_array_equal(eng.binner_lambda_out, full.lambda_out[k0:k1])
    assert len(sink.applied) == 1 and sink.applied[0]['range_nm'] == (410.0, 450.0)
    assert sink.applied[0]['bands'] == (5, 25)
    assert eng.wavelength_range_metadata() == {'wavelength_range_requested_nm': [410.0, 450.0],
                                               'wavelength_range_bands': [5, 25, full.n_bins]}
    eng.set_recording(True)
    assert wait_for(lambda: eng.recorded_count() > 5)
    assert all(f.shape == (H, 20) for f in eng.take_recorded_frames())       # recorded trimmed


def test_requests_apply_in_preview_and_reuse_unchanged_bins(engine):
    eng, camera, sink = engine
    assert wait_for(lambda: sink.applied)
    eng.request_wavelength_range((410.0, 450.0))
    assert eng.wavelength_range_pending
    assert wait_for(lambda: sink.applied[-1]['range_nm'] == (410.0, 450.0))
    assert wait_for(lambda: not eng.wavelength_range_pending)
    assert wait_for(lambda: sink.frames[-1].shape == (H, 20))
    binner = eng._binner
    assert full_grid().range_bins(409.6, 450.4) == full_grid().range_bins(410.0, 450.0)
    eng.request_wavelength_range((409.6, 450.4))                         # the same bins
    assert wait_for(lambda: sink.applied[-1]['range_nm'] == (409.6, 450.4))
    assert eng._binner is binner                                         # no new tables, caches stay
    eng.request_wavelength_range(None)
    assert wait_for(lambda: sink.applied[-1]['range_nm'] is None)
    assert eng._binner is eng._binner_full and eng.wavelength_range_metadata() == {}
    assert not sink.failed


def test_range_changes_are_refused_while_scanning(ranged_engine):
    eng, camera, sink = ranged_engine
    assert wait_for(lambda: sink.applied)
    binner = eng._binner
    eng.set_scanning(True)
    eng.request_wavelength_range((420.0, 440.0))
    assert wait_for(lambda: sink.failed)
    assert sink.failed[0][0] == (420.0, 440.0) and 'Stop the scan' in sink.failed[0][1]
    assert not eng.wavelength_range_pending
    eng.set_scanning(False)
    seen = len(sink.frames)
    assert wait_for(lambda: len(sink.frames) > seen + 3)
    assert eng._binner is binner and eng.wavelength_range == (410.0, 450.0)   # never applied later


def test_too_narrow_a_range_is_refused_and_the_previous_one_kept(ranged_engine):
    eng, camera, sink = ranged_engine
    assert wait_for(lambda: sink.applied)
    eng.request_wavelength_range((420.0, 423.0))                          # fewer than 3 bins
    assert wait_for(lambda: sink.failed)
    assert sink.failed[0][0] == (420.0, 423.0) and 'keeps' in sink.failed[0][1]
    assert wait_for(lambda: sink.applied[-1]['range_nm'] == (410.0, 450.0) and len(sink.applied) >= 2)
    assert eng.wavelength_range == (410.0, 450.0) and not sink.errors
    seen = len(sink.frames)
    assert wait_for(lambda: len(sink.frames) > seen and sink.frames[-1].shape == (H, 20))
    assert MIN_RANGE_BANDS == 3


def test_a_bin_change_resolves_the_range_again(ranged_engine):
    eng, camera, sink = ranged_engine
    assert wait_for(lambda: sink.applied)
    eng.request_bin(2)
    assert wait_for(lambda: sink.bins == [2] and len(sink.applied) >= 2)
    full = full_grid(2)
    k0, k1 = full.range_bins(410.0, 450.0)
    info = sink.applied[-1]
    assert info['range_nm'] == (410.0, 450.0) and info['bands'] == (k0, k1)
    part = eng._binner
    assert pixel_wavelength(full, part.iL[0]) >= 410.0 and pixel_wavelength(full, part.iR[-1] - 1) <= 450.0
    assert wait_for(lambda: sink.frames[-1].shape == (H, k1 - k0))


def test_a_calibration_that_no_longer_covers_the_range_clears_it(ranged_engine):
    eng, camera, sink = ranged_engine
    assert wait_for(lambda: sink.applied)
    eng.request_wavelength(fit_wavelength([0, 100], [500, 550], camera.current_bin))   # 500-560 nm
    assert wait_for(lambda: sink.failed)
    assert sink.failed[0][0] == (410.0, 450.0) and 'full range in use' in sink.failed[0][1]
    assert wait_for(lambda: sink.applied[-1]['range_nm'] is None)
    assert eng.wavelength_range is None and eng._binner is eng._binner_full and not sink.errors


def test_a_failing_range_never_stops_the_camera(ranged_engine, monkeypatch):
    eng, camera, sink = ranged_engine
    assert wait_for(lambda: sink.applied)
    def broken(self, lo, hi):
        raise RuntimeError('broken rule')
    monkeypatch.setattr(LambdaBinner, 'range_bins', broken)
    eng.request_wavelength_range((420.0, 440.0))
    assert wait_for(lambda: sink.failed)
    assert 'broken rule' in sink.failed[0][1] and not sink.errors
    assert wait_for(lambda: sink.applied[-1]['range_nm'] is None)
    seen = len(sink.frames)
    assert wait_for(lambda: len(sink.frames) > seen and sink.frames[-1].shape == (H, full_grid().n_bins))


def test_invalid_ranges_are_rejected_by_the_request():
    eng = AcquisitionEngine.__new__(AcquisitionEngine)
    for bad in ((450.0, 410.0), (410.0, 410.0), (float('nan'), 450.0), (410.0, float('inf'))):
        with pytest.raises(ValueError):
            eng.set_wavelength_range(bad)


# ── settings ────────────────────────────────────────────────────────────

def test_parse_wavelength_ranges():
    assert parse_wavelength_ranges(None) == {}
    assert parse_wavelength_ranges({'GenICam': [900, 1650.04], 'poa': None}) == {'genicam': (900.0, 1650.0)}
    for bad in ([900, 1650], {'poa': [1650, 900]}, {'poa': [900]}, {'poa': ['a', 1]}, {'poa': [900, float('nan')]}):
        with pytest.raises(ValueError):
            parse_wavelength_ranges(bad)


def test_config_without_the_key_loads_no_range(tmp_path):
    assert 'wavelength_range_nm' not in repr(app_config.AppConfig())      # 'Loaded config' log as before
    data = asdict(app_config.AppConfig()); data.update(m=.29, c=400)
    directory = tmp_path / 'config'
    ConfigStore(directory).initialize(data)
    processing = directory / 'processing.json'
    values = json.loads(processing.read_text()); values.pop('wavelength_range_nm', None)
    processing.write_text(json.dumps(values))
    assert app_config.load_app_config(str(directory)).wavelength_range_nm == {}
    values['wavelength_range_nm'] = {'poa': [500, 400]}
    processing.write_text(json.dumps(values))
    with pytest.raises(ValueError):
        app_config.load_app_config(str(directory))


def test_update_section_entry_keeps_the_other_entries(tmp_path):
    data = asdict(app_config.AppConfig()); data.update(m=.29, c=400)
    store = ConfigStore(tmp_path / 'config')
    store.initialize(data)
    processing = tmp_path / 'config' / 'processing.json'
    values = json.loads(processing.read_text())
    values['wavelength_range_nm'] = {'ximea': [470.0, 880.0]}              # edited by hand after start
    processing.write_text(json.dumps(values))
    assert store.update_section_entry('processing', 'wavelength_range_nm', 'genicam', [900.0, 1650.0])
    assert json.loads(processing.read_text())['wavelength_range_nm'] == {'ximea': [470.0, 880.0], 'genicam': [900.0, 1650.0]}
    store.update_section_entry('processing', 'wavelength_range_nm', 'ximea', None)
    after = json.loads(processing.read_text())
    assert after['wavelength_range_nm'] == {'genicam': [900.0, 1650.0]} and after['resolution'] == values['resolution']
    values['wavelength_range_nm'] = {'POA': [410.0, 450.0], 'genicam': [900.0, 1650.0]}   # hand-written case
    processing.write_text(json.dumps(values))
    store.update_section_entry('processing', 'wavelength_range_nm', 'poa', None)
    assert json.loads(processing.read_text())['wavelength_range_nm'] == {'genicam': [900.0, 1650.0]}
    values['wavelength_range_nm'] = {'POA': [410.0, 450.0]}
    processing.write_text(json.dumps(values))
    store.update_section_entry('processing', 'wavelength_range_nm', 'poa', [420.0, 440.0])
    assert json.loads(processing.read_text())['wavelength_range_nm'] == {'poa': [420.0, 440.0]}


# ── controller slots and the Start guard ────────────────────────────────

class FakeWindow:
    def __init__(self):
        self.shown, self.axes, self.statuses, self.requested, self.resets, self.calls = [], [], [], None, 0, []

    def requested_wavelength_range(self): return self.requested
    def set_wavelength_range(self, value): self.shown.append(value); self.requested = value; self.calls.append('range')
    def set_wavelength_range_axis(self, info): self.axes.append(info); self.calls.append('axis')
    def set_status(self, text): self.statuses.append(text)
    def reset_sharpness_scale(self): self.resets += 1


def slot_controller():
    c = ScanController.__new__(ScanController)
    c.session = ScanSession()
    c.win = FakeWindow()
    c.requests = []
    c.preview_thread = SimpleNamespace(request_wavelength_range=c.requests.append)
    c.saves = []
    c._settings_timer = SimpleNamespace(start=lambda: c.saves.append(set(c._dirty_settings)))
    return c


def info(range_nm, bands=None, full=30):
    return {'range_nm': range_nm, 'bands': bands, 'full_bands': full, 'centres_nm': (401.0, 458.5),
            'calibrated_nm': (400.0, 459.5), 'step_nm': 2.0}


def test_an_edit_is_saved_only_when_the_worker_applied_it():
    c = slot_controller()
    c._on_wavelength_range_applied(info(None))                  # start-up fit: not saved
    assert c.saves == [] and c.win.shown == [] and c.win.calls == ['axis']
    c.win.requested = (410.0, 450.0); c._on_wavelength_range_edited(True)
    assert c.requests == [(410.0, 450.0)] and c._range_dirty
    c._on_wavelength_range_edited()                             # focus left without a change
    assert c.requests == [(410.0, 450.0)]
    c._on_wavelength_range_applied(info(None))                  # an older fit (e.g. a bin change)
    assert c._range_dirty and c.saves == []
    c._on_wavelength_range_applied(info((410.0, 450.0), (5, 25)))
    assert not c._range_dirty and c.saves == [{'wavelength_range_nm'}] and c._range_saved == (410.0, 450.0)
    assert c.win.resets == 1                                    # the band set changed
    c._on_wavelength_range_applied(info(None))                  # a refit fallback: shown, never saved
    assert c.win.shown[-1] is None and len(c.saves) == 1
    assert c.win.calls[-2:] == ['range', 'axis']                # unchecked first, so the full span is shown


def test_full_grid_refits_without_a_range_keep_the_sharpness_peak():
    c = slot_controller()
    c._on_wavelength_range_applied(info(None, full=30))
    c._on_wavelength_range_applied(info(None, full=42))         # e.g. a calibration apply
    assert c.win.resets == 0 and c.saves == []


def test_an_edit_after_cleanup_is_ignored():
    c = slot_controller()
    c.preview_thread = None                                     # the window is closing
    c.win.requested = (410.0, 450.0)
    c._on_wavelength_range_edited()
    assert not c._range_dirty


def test_a_refused_edit_reverts_the_control():
    c = slot_controller()
    c._on_wavelength_range_applied(info((410.0, 450.0), (5, 25)))
    c.win.requested = (420.0, 423.0); c._on_wavelength_range_edited()
    c._on_wavelength_range_failed((420.0, 423.0), '420-423 nm keeps 1 bands')
    assert c.win.shown[-1] == (410.0, 450.0) and not c._range_dirty and c.saves == []
    assert 'keeps 1 bands' in c.win.statuses[-1]
    c.win.requested = (450.0, 410.0); c._on_wavelength_range_edited()
    assert c.requests == [(420.0, 423.0)] and 'Start must be below End' in c.win.statuses[-1]


def test_start_scan_waits_for_a_range_still_being_applied(monkeypatch):
    c = reference_controller()
    statuses = []
    c.win = SimpleNamespace(set_status=statuses.append)
    c.preview_thread.wavelength_range_pending = True
    c.start_scan()
    assert c.state == c.PREVIEW and 'press Start again' in statuses[-1]
    with pytest.raises(RuntimeError, match='could not be started'):
        c.start_reference_preview(4)                            # the caller learns at once
    assert c.session.reference_preview_id is None


# ── Scan Window control ─────────────────────────────────────────────────

def test_the_control_ignores_the_wheel_unless_focused():
    app = QApplication.instance() or QApplication([])
    spin = scan_window_module._NoWheelUnlessFocusedSpinBox()
    spin.setRange(0, 2000); spin.setValue(900)
    event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, 120),
                        Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(spin, event)
    app.processEvents()
    assert spin.value() == 900 and not event.isAccepted() and spin.focusPolicy() == Qt.StrongFocus


def test_the_control_waits_for_the_camera_axis_and_commits_start_end_as_one_edit(monkeypatch):
    app = QApplication.instance() or QApplication([])
    win = scan_window_module.ScanWindow(app_config.AppConfig())
    group = win.wavelength_range_group
    win.set_wavelength_range_enabled(True)
    assert not group.isEnabled()                                # no axis yet: placeholder limits
    win.set_wavelength_range_axis(info(None))
    assert group.isEnabled() and not group.isChecked()
    assert (win.wavelength_start_spin.value(), win.wavelength_end_spin.value()) == (400.0, 459.5)
    win.set_wavelength_range_enabled(False)
    assert not group.isEnabled()
    commits = []
    win.wavelength_range_committed.connect(lambda: commits.append(1))
    monkeypatch.setattr(scan_window_module.QApplication, 'focusWidget', staticmethod(lambda: win.wavelength_end_spin))
    win.wavelength_start_spin.editingFinished.emit()            # Tab from Start to End: not yet
    assert commits == []
    monkeypatch.setattr(scan_window_module.QApplication, 'focusWidget', staticmethod(lambda: None))
    win.wavelength_end_spin.editingFinished.emit()              # focus left the pair
    assert commits == [1]
    win.close()


# ── the application (fake camera and stage) ─────────────────────────────

def test_a_scan_records_only_the_range(main_window):
    app, window = main_window
    scan = window.scan_window
    controller = scan.controller
    assert pump(app, lambda: controller.preview_frame_index > 3 and scan.wavelength_range_group.isEnabled())
    if scan.wavelength_range_group.isChecked():                # a range saved in the real config
        scan.wavelength_range_group.setChecked(False)
        assert pump(app, lambda: controller._range_applied is None and not controller._range_dirty)
    full = controller.preview_thread._binner_full
    assert scan.wavelength_start_spin.value() == pytest.approx(np.floor(full.c * 10) / 10)   # full span shown
    lam = full.lambda_out
    lo, hi = round(lam[0] + 0.25 * (lam[-1] - lam[0]), 1), round(lam[0] + 0.75 * (lam[-1] - lam[0]), 1)
    k0, k1 = full.range_bins(lo, hi)
    assert k1 - k0 >= 3 and k1 - k0 < full.n_bins
    scan.wavelength_range_group.setChecked(True)               # full span: every band kept
    scan.wavelength_start_spin.setValue(lo); scan.wavelength_start_spin.editingFinished.emit()
    scan.wavelength_end_spin.setValue(hi); scan.wavelength_end_spin.editingFinished.emit()
    assert pump(app, lambda: controller._range_applied == (lo, hi) and not controller._range_dirty)
    assert pump(app, lambda: controller.current_wavelengths is not None and len(controller.current_wavelengths) == k1 - k0)
    assert 'Recording' in scan.wavelength_range_group.toolTip()
    controller.start_scan()
    assert controller.state == controller.SCANNING and not scan.wavelength_range_group.isEnabled()
    assert pump(app, lambda: scan._pending_cube is not None)
    assert scan._pending_cube.shape[2] == k1 - k0
    np.testing.assert_array_equal(scan._pending_wavelengths, full.lambda_out[k0:k1])
    assert controller._raw_metadata['wavelength_range_bands'] == [k0, k1, full.n_bins]
    assert controller._raw_metadata['wavelength_range_requested_nm'] == [lo, hi]
    assert scan.wavelength_range_group.isEnabled()


def test_the_range_is_saved_per_backend_and_only_after_an_edit(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    data = asdict(app_config.AppConfig())
    data.update(m=.5, c=400, default_exposure_ms=1.0, default_bin=2)   # no Smile model for bin 2
    data.update(smile_map_folder=str(tmp_path / 'smile_maps'), dark_frame_folder=str(tmp_path / 'dark_frames'),
                camera_profile_folder=str(tmp_path / 'camera_profiles'))   # never the project's files
    directory = tmp_path / 'config'
    ConfigStore(directory).initialize(data)
    processing = directory / 'processing.json'
    values = json.loads(processing.read_text())
    values['wavelength_range_nm'] = {'genicam': [900.0, 1650.0]}
    processing.write_text(json.dumps(values))
    monkeypatch.setattr(main_window_module, 'load_app_config', lambda: app_config.load_app_config(str(directory)))
    monkeypatch.setattr(factory, 'create_backend', lambda config: FakeCamera())
    monkeypatch.setattr(camera_package, 'create_backend', lambda config: FakeCamera())
    window = main_window_module.MainWindow(persist_settings=True)
    scan = window.scan_window
    try:
        controller = scan.controller
        before = processing.read_bytes()
        assert pump(app, lambda: controller.preview_frame_index > 3)
        pump(app, lambda: False, 1.3)
        assert processing.read_bytes() == before                         # start-up never writes
        assert not scan.wavelength_range_group.isChecked()               # poa has no range
        scan.wavelength_range_group.setChecked(True)
        scan.wavelength_start_spin.setValue(410.0); scan.wavelength_start_spin.editingFinished.emit()
        scan.wavelength_end_spin.setValue(450.0); scan.wavelength_end_spin.editingFinished.emit()
        assert pump(app, lambda: json.loads(processing.read_text())['wavelength_range_nm'].get('poa') == [410.0, 450.0])
        assert json.loads(processing.read_text())['wavelength_range_nm']['genicam'] == [900.0, 1650.0]
        scan.wavelength_range_group.setChecked(False)                     # off: this entry is removed
        assert pump(app, lambda: 'poa' not in json.loads(processing.read_text())['wavelength_range_nm'])
        assert json.loads(processing.read_text())['wavelength_range_nm'] == {'genicam': [900.0, 1650.0]}
        scan.wavelength_range_group.setChecked(True)                      # closed before the save delay
        assert pump(app, lambda: controller._range_saved is not None)
    finally:
        scan.controller.cleanup()
        window.close()
        app.processEvents()
    saved = json.loads(processing.read_text())['wavelength_range_nm']
    assert saved['genicam'] == [900.0, 1650.0] and saved['poa'][0] < saved['poa'][1]   # flushed on close
    reopened = main_window_module.MainWindow(persist_settings=True)
    try:
        assert reopened.scan_window.requested_wavelength_range() == tuple(saved['poa'])
        assert reopened.scan_window.controller.preview_thread.wavelength_range == tuple(saved['poa'])
    finally:
        reopened.scan_window.controller.cleanup()
        reopened.close()
        app.processEvents()
