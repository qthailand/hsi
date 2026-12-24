"""Recording through the acquisition process (Phase 2B.4): the storage plan and profile wire forms, the cross-process
ScanRecorder (journal, RecordingReader, ownership and lifetime), a scan / dark capture / saturation measurement /
wavelength calibration through ScanController, data parity with the thread mode, HDF5 / ENVI BIP export, a save that
outlives a new scan, and recovery when the acquisition process dies mid-scan.

Real child processes with the synthetic camera (no hardware); the real-camera run is ``tools/process_recording_check.py``.
Run this file on its own (see docs/phase2_architecture.md §8.2).
"""
from __future__ import annotations

import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtCore import QEvent
from PyQt5.QtWidgets import QApplication, QMessageBox

from modules.acquisition import frame_store as fs
from modules.acquisition import ipc, sink_codec
from modules.acquisition.host import HostSpec
from modules.acquisition.proxy import AcquisitionProxy
from modules.acquisition.recording_wire import (plan_from_dict, plan_to_dict, profile_from_dict, profile_summary,
                                                profile_to_dict, summary_matches)
from modules.acquisition.synthetic_camera import SyntheticCamera
from config import AppConfig

CONFIG = AppConfig()
APP = QApplication.instance() or QApplication([])
ARGS = {"rate_hz": 100, "cooling": True, "rows": 552, "columns": 1608}


def pump(predicate, timeout):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        APP.processEvents()
        if predicate():
            return True
        time.sleep(0.003)
    APP.processEvents()
    return predicate()


# ── wire forms (no process) ──────────────────────────────────────────

def _plan(raw=True):
    record = fs.StreamLayout((552, 233), "<u2", (0, 552))
    return fs.RecordingPlan(record=record, raw=fs.StreamLayout((552, 1608), "<u2", None) if raw else None,
                            frame_rate_hz=100.0, seconds=3.0, expected_frames=300, reserve_frames=320,
                            record_frames_per_block=260, raw_frames_per_block=100, low_water_frames=40,
                            slot_policy=fs.SLOT_STRICT, lock_policy="off", max_locked_bytes=0, budget_bytes=10 ** 9)


@pytest.mark.parametrize("raw", [True, False])
def test_a_storage_plan_survives_the_wire_unchanged(raw):
    plan = _plan(raw)
    data = plan_to_dict(plan)
    ipc.validate(ipc.Message(ipc.REC_PREPARE, {"plan": data}))                         # plain values only, within the message limits
    assert plan_from_dict(data) == plan


def test_a_profile_survives_the_wire_and_its_summary_matches():
    from modules.contracts import WavelengthCalibration
    pix = tuple(float(x) for x in range(100, 1500, 200))
    profile = WavelengthCalibration(m=0.29, c=400.0, r2=0.9999, rms_nm=0.1, pixels=pix,
                                    wavelengths=tuple(400.0 + 0.29 * p for p in pix), camera_bin=2,
                                    frame_shape=(552, 1608), selected_row=3)
    again = profile_from_dict(profile_to_dict(profile))
    assert again == profile
    assert summary_matches(profile_summary(profile), profile)
    other = WavelengthCalibration(m=0.30, c=400.0, r2=0.9999, rms_nm=0.1, pixels=pix, wavelengths=profile.wavelengths,
                                  camera_bin=2, frame_shape=(552, 1608), selected_row=3)
    assert not summary_matches(profile_summary(profile), other)


def test_the_new_commands_and_events_are_known_to_the_protocol():
    for name in ("REC_PREPARE", "REC_CANCEL", "REC_ACK", "REC_RELEASE", "REC_ARM", "REC_TAKE", "WAVELENGTH", "RAW_TAP",
                 "RAW_TAP_STOP"):
        assert getattr(ipc, name) in ipc.COMMANDS
    for name in ("REC_PROGRESS", "REC_READY", "REC_FAILED", "REC_CANCELLED", "REC_STOPPED"):
        assert getattr(ipc, name) in ipc.EVENTS
    for request in ("set_scanning", "set_keep_spectrogram", "set_dark_capture_mode", "request_resolution_reload",
                    "request_smile_model", "reload_saturation_profile"):
        assert request in ipc.REQUESTS


def test_json_and_raw_tap_blobs_are_decoded_by_the_sink_codec():
    frames = np.stack([np.full((4, 6), i, np.uint16) for i in range(3)])
    kind, payload = sink_codec.decode_blob("json", {"what": "recording_report", "data": {"a": 1}}, {})
    assert kind == "json" and payload[0] == "recording_report" and payload[1] == {"a": 1}
    kind, payload = sink_codec.decode_blob("raw_tap", {"id": 7, "frames": 3}, {"frames": frames})
    assert kind == "raw_tap" and payload[0] == 7 and len(payload[1]) == 3


# ── client-side rules that need no process ───────────────────────────

class _FakeJournal:
    def __init__(self, slots):
        self.slots = slots

    def column(self, name, a, b):
        assert name == "raw_slot"
        return np.asarray(self.slots[a:b])


class _FakeReader:
    def __init__(self, slots):
        self.raw = object()
        self.reader = _FakeJournal(slots)
        self.readable = len(slots)

    def raw_frame(self, row):
        return ("raw", row)


def _client():
    from modules.acquisition.recording_proxy import RecordingClient
    return RecordingClient(type("Proxy", (), {"process": None, "error": None})())


def test_raw_frames_follow_the_kept_rows_when_the_trim_drops_leading_frames():
    """The journal's rows are the untrimmed recording: 10 rows, the trim keeps 2..7, every row has a raw frame."""
    from modules.acquisition.recording_proxy import RecordedScan
    client = _client()
    scan = RecordedScan(1)
    scan.reader = _FakeReader(list(range(10)))
    scan.rows, scan.total_rows, scan.summary = [2, 3, 4, 5, 6, 7], 6, {"raw": 6}
    client._last = scan
    assert [row for _, row in client.take_raw()] == [2, 3, 4, 5, 6, 7]
    assert client._last is None


def test_waiting_for_a_preparation_ends_with_its_answer_or_the_timeout():
    from modules.acquisition.recording_proxy import ProcessMemoryPreparation
    prep = ProcessMemoryPreparation(_client(), plan=None)
    t0 = time.monotonic()                        # the clock wait() counts with: another one can read 16 ms short on Windows
    assert prep.wait(0.2) is False and time.monotonic() - t0 >= 0.2
    prep.done = True
    assert prep.wait(5.0) is True


def test_a_block_that_cannot_be_attached_leaves_nothing_in_the_ledger():
    from modules.acquisition import scan_journal as sj
    from modules.acquisition.recording_proxy import HeldBytes
    held = HeldBytes()
    manifest = {"version": sj.MANIFEST_VERSION, "journal": "hsi_no_such_block_zz:4096", "record": {"blocks": []}}
    with pytest.raises(Exception):
        sj.RecordingReader.attach(manifest, None, ledger=held.ledger)
    assert held.get() == 0


# ── the recording of one proxy, step by step ─────────────────────────

@pytest.fixture(scope="module")
def proxy():
    p = AcquisitionProxy(HostSpec(config=CONFIG, backend={"kind": "synthetic", "args": dict(ARGS)},
                                  heartbeat_interval_s=0.2))
    p.got = {}
    p.error.connect(lambda m: p.got.setdefault("errors", []).append(m))
    p.connect_camera()
    p.start()
    assert pump(lambda: p.recording_layout() is not None and p.frame_rate_estimate()[0], 90)
    yield p
    p.shutdown()


def record(proxy, seconds=2.0, raw=False, block=260, reserve=None, low_water=40, arm=True, factors=None):
    layout = proxy.recording_layout()
    rate = proxy.frame_rate_estimate()[0]
    record = fs.StreamLayout(tuple(layout["binned_shape"]), "<f4" if factors is not None else "<u2", tuple(layout["rows"]))
    plan = fs.RecordingPlan(record=record, raw=fs.StreamLayout(tuple(layout["raw_shape"]), layout["raw_dtype"], None)
                            if raw else None, frame_rate_hz=rate, seconds=seconds, expected_frames=int(rate * seconds),
                            reserve_frames=int(rate * seconds * 1.3) if reserve is None else reserve, record_frames_per_block=block,
                            raw_frames_per_block=min(block, 100), low_water_frames=low_water, slot_policy=fs.SLOT_STRICT,
                            lock_policy="off", max_locked_bytes=0, budget_bytes=4 * 10 ** 9)
    proxy.set_keep_spectrogram(raw)
    if hasattr(proxy, "memory_preparation"):                # the process facade
        prep = proxy.memory_preparation(plan)
    else:                                                   # a thread-mode preview thread: the controller's own path
        from modules.acquisition.thread import MemoryPreparation
        prep = MemoryPreparation(plan)
    got = {}
    prep.ready.connect(lambda storage: got.__setitem__("ready", storage))
    prep.failed.connect(lambda msg: got.__setitem__("failed", msg))
    prep.start()
    assert pump(lambda: got, 60) and "ready" in got, got
    proxy.prepare_recording(got["ready"])
    proxy.set_scanning(True)
    if arm:
        proxy.set_recording(True, factors=factors)
    live = proxy.live_recorded_frames()                   # the list the cube preview reads while it grows
    time.sleep(seconds)
    APP.processEvents()
    proxy.recorded_count()                                # extends it
    if arm:
        proxy.set_recording(False)
    frames = proxy.take_recorded_frames()
    saturation = proxy.take_recorded_saturation()
    counts = proxy.take_recorded_raw_counts()
    return got["ready"], live, frames, saturation, counts, proxy.take_recorded_raw()    # (the order the controller takes them)


def test_frames_are_recorded_in_order_and_read_back_from_shared_memory(proxy):
    storage, live, frames, saturation, counts, raw = record(proxy, 2.0)
    assert len(frames) > 150 and raw == []
    values = [int(f[0, 0]) for f in frames]
    assert all(b - a == 1 for a, b in zip(values, values[1:]))          # ordered, none lost, none repeated
    assert frames[0].dtype == np.uint16 and not frames[0].flags.writeable    # a read-only view of the journal's rows
    assert 150 < len(live) <= len(frames) and all(a is b for a, b in zip(live, frames))   # the live list is the final list's start
    assert len(saturation) == len(frames) and len(counts) == len(frames)
    assert proxy.recorded_count() == 0 or proxy.recorded_count() >= len(frames)
    assert proxy.recorder.stop_reason is None and proxy.recorder.last_trim == (0, 0)
    assert proxy.line_rate_info()["line_rate_hz"] == pytest.approx(100.0, rel=0.05)
    assert proxy.memory_report()["storage"] == "preallocated"
    assert proxy.got.get("errors") is None


def test_the_memory_is_held_until_the_last_frame_is_let_go(proxy):
    storage, live, frames, saturation, counts, raw = record(proxy, 1.5)
    assert proxy.held_bytes() > 0
    del storage, live, frames, saturation, counts, raw
    import gc
    gc.collect()
    assert pump(lambda: proxy.held_bytes() == 0, 10)


def test_keep_spectrogram_records_the_raw_frames_too(proxy):
    storage, live, frames, saturation, counts, raw = record(proxy, 1.5, raw=True)
    assert len(raw) == len(frames) and raw[0].shape == (552, 1608) and raw[0].dtype == np.uint16
    values = [int(f[0, 0]) for f in raw]
    assert all(b - a == 1 for a, b in zip(values, values[1:]))
    assert len(counts) == len(frames)
    assert proxy.held_bytes("raw") > 0
    proxy.set_keep_spectrogram(False)


def heartbeat(proxy):
    return dict(proxy.process.last_heartbeat.get("recording") or {})


def settled(proxy, timeout=10):
    """The process holds no allocator and no name for a scan that is over."""
    return pump(lambda: heartbeat(proxy).get("active") == 0 and heartbeat(proxy).get("pending") == 0, timeout)


@pytest.mark.parametrize("seconds", [1.55, 1.7, 1.83])
def test_blocks_added_just_before_the_take_are_all_readable(proxy, seconds):
    """20-frame blocks and a small reserve: the grower adds a block every ~0.15 s, so a take lands right after one.
    Every frame published must be readable, in order, and no name or mapping may be left behind."""
    storage, live, frames, saturation, counts, raw = record(proxy, seconds, raw=True, block=20, reserve=40, low_water=10)
    assert len(frames) >= int(100 * seconds) - 25, len(frames)
    values = [int(f[0, 0]) for f in frames]
    assert all(b - a == 1 for a, b in zip(values, values[1:]))
    rawv = [int(f[0, 0]) for f in raw]
    assert len(raw) == len(frames) and all(b - a == 1 for a, b in zip(rawv, rawv[1:]))
    assert proxy.memory_report()["storage"] == "preallocated" and proxy.recorder.stop_reason is None
    del storage, live, frames, saturation, counts, raw
    import gc
    gc.collect()
    assert pump(lambda: proxy.held_bytes() == 0, 10), (proxy.held_bytes(), proxy.recording.held._bytes)
    assert settled(proxy), heartbeat(proxy)
    proxy.set_keep_spectrogram(False)


def test_take_boundaries_leave_nothing_behind(proxy):
    # prepared but never armed, then taken
    storage, live, frames, *_ = record(proxy, 0.3, arm=False)
    assert frames == []
    del storage, live, frames
    # armed and disarmed at once, then taken
    # (room for a few frames: with none, a frame that arrives between the arm and its answer has the arm refused)
    storage, live, frames, saturation, counts, raw = record(proxy, 0.0, reserve=40)
    assert len(frames) <= 3
    del storage, live, frames, saturation, counts, raw
    # a second take of the same scan, and a take with nothing prepared at all
    assert proxy.take_recorded_frames() == [] and proxy.take_recorded_raw() == []
    import gc
    gc.collect()
    assert pump(lambda: proxy.held_bytes() == 0, 10)
    assert settled(proxy), heartbeat(proxy)
    # a scan prepared and released
    layout = proxy.recording_layout()
    storage, live, frames, *_ = record(proxy, 0.2, arm=False)
    storage.close()
    del storage, live, frames
    gc.collect()
    assert settled(proxy) and pump(lambda: proxy.held_bytes() == 0, 10)
    assert not proxy.got.get("errors")


def test_a_lost_final_acknowledge_is_cleaned_up_by_the_next_scan(proxy):
    client = proxy.recording
    original = client._ack
    client._ack = lambda scan, final=False: None if final else original(scan, final)
    try:
        record(proxy, 0.6)
        assert pump(lambda: heartbeat(proxy).get("active") == 1, 5), heartbeat(proxy)   # the child still holds that scan
    finally:
        client._ack = original
    record(proxy, 0.6)                                    # the next preparation removes what the lost ack left
    import gc
    gc.collect()
    assert settled(proxy), heartbeat(proxy)
    assert pump(lambda: proxy.held_bytes() == 0, 10)


# ── ScanController: thread and process modes side by side ────────────

BANDS = 233                                     # of the configuration make_controller pins


def make_controller(monkeypatch, mode, seconds=2.5, raw=False, camera_args=None):
    monkeypatch.setenv("HSI_ACQUISITION_MODE", mode)
    for name in ("critical", "warning", "information", "question"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Yes))
    from controllers.scan_controller import ScanController
    from windows.scan_window import ScanWindow
    from config import load_app_config
    cfg = load_app_config()
    cfg.camera_profile_folder = tempfile.mkdtemp(prefix="hsi_profiles_")      # never the user's profile folders
    cfg.stage_type = "free"                                                   # no stage: records for a few seconds
    cfg.record_storage = "preallocated"
    # the band count and the data depend on these: pinned, so that the machine's own camera and calibration cannot
    # change a result (804 px at bin 2 with this m / c and 2 nm: BANDS bands)
    cfg.m, cfg.c, cfg._wavelength_profile = 0.2903, 399.791, None
    cfg.resolution, cfg.resolution_source, cfg.wavelength_range_nm = 2, "config", {}
    cfg.default_bin, cfg.raw_inverted, cfg.saturation_tracking = 2, True, True
    args = dict(ARGS, **(camera_args or {}))
    if mode == "process":
        cfg._process_backend = {"kind": "synthetic", "args": args}
    else:
        import modules.camera as cameras
        monkeypatch.setattr(cameras, "create_backend", lambda config: SyntheticCamera(**args))
    win = ScanWindow(cfg)
    win.free_duration_spin.setValue(seconds)
    win.camera_controls.keep_spectrogram_check.setChecked(raw)
    c = ScanController(win, cfg, persist_settings=False)
    win.controller = c
    assert pump(lambda: c.preview_frame_index >= 10, 90)
    assert pump(lambda: c.preview_thread.recording_layout() is not None, 30)
    pump(lambda: False, 1.0)
    return c, win


def close_window(win):
    try:
        win._pending_cube = None
        win._pending_spectrogram = None
        win._close_confirmed = True
        win.close()
        win.deleteLater()
    except RuntimeError:
        pass
    APP.sendPostedEvents(None, QEvent.DeferredDelete)
    APP.processEvents()


def scan(c, win):
    win.start_scan_discarding()
    assert pump(lambda: c.state == c.PREVIEW and win._pending_cube is not None, 90), "the scan did not finish"


@pytest.fixture(params=["thread", "process"])
def mode(request):
    return request.param


@pytest.fixture
def scanned(monkeypatch, mode):
    c, win = make_controller(monkeypatch, mode, raw=True)
    scan(c, win)
    yield mode, c, win
    close_window(win)


def test_a_scan_gives_the_same_result_in_both_modes(scanned):
    mode, c, win = scanned
    cube, sp = win._pending_cube, win._pending_spectrogram
    assert cube.shape[0] == 552 and cube.shape[2] == BANDS and 200 < cube.shape[1] < 300
    assert sp is not None and tuple(sp.shape) == (cube.shape[1], 552, 804) and sp.dtype == np.uint16
    values = [int(sp[i][0, 0]) for i in range(len(sp))]
    assert all(b - a == 1 for a, b in zip(values, values[1:]))
    lines = cube[:, :, 0].mean(axis=0)
    assert len(np.unique(np.round(np.diff(lines), 3))) <= 3          # the synthetic camera's ramp, line by line
    assert c._scan_incomplete in (None, "")
    meta = c._raw_metadata
    for key in ("line_rate_hz", "line_rate_source", "record_storage", "record_slot_policy", "m_nm_per_px", "camera_bin"):
        assert key in meta, key
    assert meta["record_storage"] == "preallocated" and meta["record_slot_policy"] == "strict"
    assert 95 < meta["line_rate_hz"] < 105


def test_the_metadata_of_a_scan_has_the_same_keys_in_both_modes(monkeypatch):
    keys = {}
    for mode in ("thread", "process"):
        c, win = make_controller(monkeypatch, mode, seconds=2.0)
        try:
            scan(c, win)
            keys[mode] = (set(c._raw_metadata), set(c.last_scan_saturation or {}))
        finally:
            close_window(win)
    assert keys["thread"][0] == keys["process"][0]
    assert keys["thread"][1] == keys["process"][1]


def test_the_scan_exports_to_hdf5_and_envi_bip(scanned, tmp_path):
    h5py = pytest.importorskip("h5py")
    from modules.cube_io import HypercubeWriter, parse_envi_header, save_hdf5
    mode, c, win = scanned
    cube, sp = win._pending_cube, win._pending_spectrogram
    path = str(tmp_path / "scan.h5")
    save_hdf5(path, sp, metadata=win._pending_spectrogram_metadata)
    with h5py.File(path, "r") as f:
        data = f["spectrogram"]
        assert data.shape == tuple(sp.shape) and data.dtype == np.uint16
        assert [int(data[i][0, 0]) for i in range(0, data.shape[0], 25)] == [int(sp[i][0, 0]) for i in range(0, len(sp), 25)]
    bip = str(tmp_path / "scan.bip")
    HypercubeWriter(save_path=bip, config=dict(c._raw_metadata), hypercube=np.transpose(cube, (2, 0, 1)),
                    linear_spectrum=np.asarray(win._pending_wavelengths, float), camera_bin=2).run()
    header = parse_envi_header(bip)
    assert (int(header["samples"]), int(header["lines"]), int(header["bands"])) == (cube.shape[1], 552, BANDS)
    assert header["interleave"].upper() == "BIP"
    assert os.path.getsize(bip) == cube.size * cube.itemsize


def test_a_save_goes_on_through_a_new_scan_and_the_memory_comes_back(monkeypatch, tmp_path):
    h5py = pytest.importorskip("h5py")
    from modules.cube_io.hdf5_worker import HDF5SaveWorker
    c, win = make_controller(monkeypatch, "process", seconds=2.0, raw=True)
    try:
        scan(c, win)
        sp = win._pending_spectrogram
        first, n = int(sp[0][0, 0]), len(sp)

        class Slow:                                       # reads slowly: the save is still running during the next scan
            def __init__(self, base):
                self.base, self.shape, self.dtype = base, base.shape, base.dtype

            def __len__(self):
                return len(self.base)

            def __getitem__(self, i):
                time.sleep(0.04)
                return self.base[i]

        done = {}
        worker = HDF5SaveWorker(str(tmp_path / "slow.h5"), Slow(sp))
        worker.finished.connect(lambda p: done.setdefault("ok", p))
        worker.failed.connect(lambda m: done.setdefault("failed", m))
        worker.start()
        sp = None
        win._pending_spectrogram = win._pending_cube = None
        win._result_at_risk = False
        scan(c, win)                                      # a new scan while the old save holds the old raw blocks
        assert "ok" not in done                           # (the save outlived the scan: 10 s against ~3 s)
        assert pump(lambda: done, 60) and "ok" in done, done
        with h5py.File(done["ok"], "r") as f:
            data = f["spectrogram"]
            assert data.shape[0] == n and int(data[0][0, 0]) == first
            values = [int(data[i][0, 0]) for i in range(n)]
            assert all(b - a == 1 for a, b in zip(values, values[1:]))
        win._pending_spectrogram = win._pending_cube = None
        c._recorded_frames = None
        import gc
        gc.collect()
        assert pump(lambda: c.preview_thread.held_bytes("raw") == 0, 20)
    finally:
        close_window(win)


def test_a_scan_that_does_not_fit_asks_about_the_save_that_holds_the_memory(monkeypatch):
    c, win = make_controller(monkeypatch, "process", seconds=1.5, raw=True)
    try:
        scan(c, win)
        assert c.preview_thread.held_bytes("raw") > 0
        asked = {}
        win.offer_cancel_saves = lambda problem, held: asked.setdefault("held", held) and False
        assert c._offer_cancel_saves("not enough memory") is False
        assert asked["held"] == c.preview_thread.held_bytes("raw")
    finally:
        close_window(win)


# ── dark capture, saturation measurement, calibration ────────────────

def test_dark_capture_saturation_measurement_and_wavelength_work_through_the_process(monkeypatch):
    from modules.acquisition.saturation_measure import EngineFrameSource
    from modules.contracts import WavelengthCalibration
    c, win = make_controller(monkeypatch, "process")
    try:
        c.dark_lib.n_frames = 5
        c.start_dark_capture()
        assert pump(lambda: not c.dark_lib.is_collecting, 60)
        assert c.dark_reference is not None and c.dark_reference["n_frames"] == 5

        source = EngineFrameSource(c.preview_thread, "synthetic")
        snap = source.snapshot()
        source.apply(snap["bin"], snap["gain"], snap["exposure_ms"] + 1.0)
        frames = source.grab(4, 10)
        assert len(frames) == 4 and frames[0].shape == (552, 804) and frames[0].dtype == np.uint16
        assert source.restore(snap) == []
        assert source.nominal_full_scale() == 4095

        info = c.backend.info
        pix = tuple(float(x) for x in range(100, 1500, 200))
        profile = WavelengthCalibration(m=0.29, c=400.0, r2=0.9999, rms_nm=0.1, pixels=pix,
                                        wavelengths=tuple(400.0 + 0.29 * p for p in pix),
                                        camera_bin=int(c.backend.current_bin), frame_shape=(info.height, info.width),
                                        selected_row=3)
        got = []
        c.preview_thread.wavelength_applied.connect(lambda p: got.append(p))
        c.apply_wavelength_calibration(profile)
        assert pump(lambda: got, 15)
        assert got[0] is profile                                  # the object the window knows, not a copy
        c.preview_thread.record_wavelength_file(profile, "wavelength_bin1.json")
        errors = []
        c.preview_thread.error.connect(errors.append)
        c.load_smile_model(os.path.join(tempfile.gettempdir(), "no_such_smile.npz"))
        c.reload_spectral_resolution()
        pump(lambda: False, 1.5)
        assert any("Smile model load failed" in e for e in errors)
        assert c.preview_thread.calibration_provenance()["wavelength_profile"] == "wavelength_bin1.json"
    finally:
        close_window(win)


# ── the acquisition process dies ─────────────────────────────────────

def test_the_scan_is_kept_when_the_process_dies_and_a_new_scan_works_after_reconnecting(monkeypatch):
    c, win = make_controller(monkeypatch, "process", seconds=8.0)
    try:
        win.start_scan_discarding()
        assert pump(lambda: c.state == c.SCANNING and c.preview_thread.recorded_count() > 100, 90)
        pid = c.preview_thread.process.pid
        c.preview_thread.process.kill()
        # the cube is there before the dead process's "finished" has been handled
        assert pump(lambda: win._pending_cube is not None and c.state == c.ERROR, 30), c.state
        cube = win._pending_cube
        assert cube.shape[1] > 100                                 # what was published before the death is readable
        assert "acquisition process was lost" in c._scan_incomplete
        assert c._raw_metadata.get("scan_incomplete")
        assert c.state == c.ERROR
        assert cube[:, 0, :].shape == (552, BANDS) and float(cube[:, -1, :].mean()) > float(cube[:, 0, :].mean())

        c.reconnect_camera()
        assert c.state == c.PREVIEW and c.preview_thread.process.pid != pid
        assert pump(lambda: c.preview_thread.recording_layout() is not None, 90)
        pump(lambda: False, 1.0)
        win.free_duration_spin.setValue(2.0)
        win._pending_cube = None
        win._result_at_risk = False
        scan(c, win)
        assert win._pending_cube.shape[1] > 150 and not c._scan_incomplete
    finally:
        close_window(win)


# ── repeated scans, a busy GUI, a death while the memory is being prepared (Phase 2B.5) ──

def _clean(c):
    """What a finished scan must leave behind: nothing held by the GUI, no name or allocator in the process."""
    from modules.acquisition import frame_store
    beat = c.preview_thread.process.last_heartbeat
    rec, blobs = beat.get("recording") or {}, beat.get("blobs") or {}
    snapshot = frame_store.REGISTRY.snapshot()
    # (the display ring and its reader state stay mapped: a few MiB; nothing of the scan's record / raw / journal)
    return (c.preview_thread.held_bytes() == 0 and rec.get("active") == 0 and rec.get("pending") == 0
            and blobs.get("outstanding") == 0 and snapshot["attached_bytes"] < 8 << 20 and snapshot["remote_held_bytes"] == 0)


def test_repeated_scans_leave_no_memory_behind(monkeypatch):
    import gc
    c, win = make_controller(monkeypatch, "process", seconds=1.5, raw=True)
    try:
        pid = c.preview_thread.process.pid
        for k in range(4):
            win._pending_cube = win._pending_spectrogram = None
            win._result_at_risk = False
            scan(c, win)
            assert win._pending_cube.shape[1] > 100 and not c._scan_incomplete, k
            sp = win._pending_spectrogram
            assert sp is not None and len(sp) == win._pending_cube.shape[1]
            sp = None
            win._pending_cube = win._pending_spectrogram = None
            c._recorded_frames = None
            c.session.images, c.session.spectrograms = [], []       # (the next scan does it: the last scan stays shown until then)
            c._show_in_cube_preview([])
            c._release_heap("test")
            gc.collect()
            assert pump(lambda: _clean(c), 15), (k, c.preview_thread.held_bytes(), c.preview_thread.process.last_heartbeat)
        assert c.preview_thread.process.pid == pid and c.preview_thread.process.alive
        beat = c.preview_thread.process.last_heartbeat
        assert beat["recording"]["taken"] >= 4 and beat["display"]["published"] > 100
    finally:
        close_window(win)


def test_a_scan_keeps_every_line_while_the_gui_is_busy(monkeypatch):
    """The GUI blocks its event loop for 150 ms at a time (a long paint, a save dialog): the acquisition process goes on,
    nothing is lost, and the display only skips frames."""
    from PyQt5.QtCore import QTimer
    c, win = make_controller(monkeypatch, "process", seconds=3.0)
    busy = QTimer()
    busy.setInterval(250)
    busy.timeout.connect(lambda: time.sleep(0.15))
    try:
        busy.start()
        scan(c, win)
        busy.stop()
        cube = win._pending_cube
        assert cube.shape[1] > 270 and not c._scan_incomplete, cube.shape
        assert c._raw_metadata["line_rate_hz"] == pytest.approx(100.0, rel=0.05)
        beat = c.preview_thread.process.last_heartbeat
        assert beat["display"]["dropped_busy"] >= 0 and beat["outbox"]["dropped"] == 0
    finally:
        busy.stop()
        close_window(win)


def test_the_process_dies_while_the_memory_is_being_prepared(monkeypatch):
    """A death in the preparation (child holds the allocator, GUI waits for the manifest): the GUI recovers, the names
    the dead process left are gone with it, and the next scan works after reconnecting."""
    c, win = make_controller(monkeypatch, "process", seconds=2.0, raw=True)
    try:
        client = c.preview_thread.recording
        original = client.prepare_recording
        killed = {}

        def die(storage):
            if storage is not None and not killed:
                killed["pid"] = c.preview_thread.process.pid
                c.preview_thread.process.kill()
            return original(storage)
        client.prepare_recording = die
        win.start_scan_discarding()
        pump(lambda: killed, 60)
        assert killed, "the preparation never reached the GUI"
        assert pump(lambda: c.state in (c.ERROR, c.PREVIEW), 60)
        client.prepare_recording = original
        assert not c.preview_thread.process.alive
        c.reconnect_camera()
        assert pump(lambda: c.preview_thread.recording_layout() is not None, 90)
        pump(lambda: False, 1.0)
        win._pending_cube = win._pending_spectrogram = None
        win._result_at_risk = False
        scan(c, win)
        assert win._pending_cube.shape[1] > 100 and not c._scan_incomplete
    finally:
        close_window(win)
