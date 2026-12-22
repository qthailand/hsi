"""Phase 1.5: the raw spectrogram (Keep Spectrogram) as a FrameSequence over the recorded frames.

Checked in both recording modes (dynamic = the A/B baseline, preallocated = slot views of RAM
blocks): every frame is the recorded one; the HDF5 file is the one the stacked array gave; no
consumer stacks the frames; the blocks stay unlocked after the scan and mapped exactly while the
result, a viewer or a save worker holds them; Save, Discard and Cancel let them go; a save still
running when the next scan is planned keeps its blocks and the plan sees them as used.
"""
import gc
import sys
import threading
import time
import weakref
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from modules.acquisition import FrameSequence
from modules.acquisition import frame_store as fs
from test_frame_store import (PIXELS, ROWS, frame_data, record_dynamic, record_preallocated,
                              small_plan, take_all)

h5py = pytest.importorskip("h5py")
N = 40


def mapped():
    gc.collect()
    return fs.REGISTRY.snapshot()["mapped_bytes"]


@pytest.fixture(autouse=True)
def no_leaks():
    """Every test lets go of all frame-storage memory it mapped."""
    before = mapped()
    yield
    assert mapped() == before


_APP = []


def qapp():
    from PyQt5.QtWidgets import QApplication
    if not _APP:
        _APP.append(QApplication.instance() or QApplication([]))     # kept: it must outlive the widgets
    return _APP[0]


def pump(condition, timeout=20.0):
    app = qapp()
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.005)
    return False


def recorded_raw(mode, n=N, window=None, stamps=None):
    """The raw frames of a scan of ``n`` frames, as the recorder hands them over, and the
    raw blocks of a preallocated recording (to check their lock)."""
    if mode == "dynamic":
        rec = record_dynamic(n, stamps=stamps)
        blocks = []
    else:
        storage = fs.prepare_storage(small_plan())
        blocks = list(storage.raw._blocks)
        rec = record_preallocated(n, storage, stamps=stamps)
        del storage
    frames, raws, *_ = take_all(rec, window)
    del frames, rec
    return raws, blocks


# ── the sequence itself ───────────────────────────────────────────────

def test_a_sequence_is_its_frames_shape_and_dtype_without_a_copy():
    frames = [np.full((3, 4), i, np.uint16) for i in range(5)]
    seq = FrameSequence(frames)
    assert seq.shape == (5, 3, 4) and seq.dtype == np.uint16 and seq.ndim == 3 and len(seq) == 5
    assert seq.size == 60 and seq.nbytes == 120
    assert np.shares_memory(seq[2], frames[2]) and int(seq[-1][0, 0]) == 4
    assert not seq[0].flags.writeable and frames[0].flags.writeable    # handed out read-only
    assert [int(f[0, 0]) for f in seq] == [0, 1, 2, 3, 4]
    part = seq[1:4]
    assert isinstance(part, FrameSequence) and part.shape == (3, 3, 4) and int(part[0][0, 0]) == 1
    assert seq[1:1].shape == (0, 3, 4)
    assert int(seq[3, 0, 0]) == 3 and seq[3, 1].shape == (4,)
    frames.append(np.zeros((3, 4), np.uint16))                         # its own list
    assert len(seq) == 5
    with pytest.raises(IndexError):
        seq[5]


def test_a_sequence_never_becomes_one_array_implicitly():
    seq = FrameSequence([np.zeros((3, 4), np.uint16)] * 3)
    for make in (np.asarray, np.array, lambda s: np.ascontiguousarray(s), lambda s: s[()]):
        with pytest.raises(TypeError):
            make(seq)
    with pytest.raises(TypeError):
        seq[:, 0]                                                      # a column across all frames
    assert np.stack(list(seq)).shape == (3, 3, 4)                     # an explicit copy still works


def test_a_sequence_refuses_frames_that_do_not_match():
    with pytest.raises(ValueError):
        FrameSequence([np.zeros((3, 4), np.uint16), np.zeros((3, 5), np.uint16)])
    with pytest.raises(ValueError):
        FrameSequence([np.zeros((3, 4), np.uint16), np.zeros((3, 4), np.float32)])
    with pytest.raises(ValueError):
        FrameSequence([np.zeros((2, 3, 4), np.uint16)])
    with pytest.raises(ValueError):
        FrameSequence([])
    assert FrameSequence([], frame_shape=(3, 4)).shape == (0, 3, 4)


# ── 1. every frame, both modes ──────────────────────────────────────────

@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_every_raw_frame_is_the_recorded_one(mode):
    raws, blocks = recorded_raw(mode)
    seq = FrameSequence(raws)
    assert seq.shape == (N, ROWS, PIXELS) and seq.dtype == np.uint16
    for i in range(N):
        np.testing.assert_array_equal(seq[i], frame_data(i)[1])
    if mode == "preallocated":
        assert blocks and not any(b.locked for b in blocks)           # unlocked when the scan ended
    del seq, raws, blocks


@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_the_raw_frames_follow_the_motion_trim(mode):
    stamps = [100 * (i + 1) for i in range(N)]
    raws, blocks = recorded_raw(mode, window=(500, 2000), stamps=stamps)
    seq = FrameSequence(raws)
    kept = [i for i, s in enumerate(stamps) if 500 <= s <= 2000]
    assert len(seq) == len(kept)
    for j, i in enumerate(kept):
        np.testing.assert_array_equal(seq[j], frame_data(i)[1])
    del seq, raws, blocks


def test_preallocated_raw_frames_are_views_of_the_blocks_not_copies():
    storage = fs.prepare_storage(small_plan())
    blocks = list(storage.raw._blocks)
    spans = [(b.address, b.address + b.nbytes) for b in blocks]
    rec = record_preallocated(N, storage)
    del storage
    frames, raws, *_ = take_all(rec)
    del frames, rec
    seq = FrameSequence(raws)
    for frame in seq:
        address = frame.__array_interface__["data"][0]
        assert any(lo <= address < hi for lo, hi in spans)             # inside a block: no copy
    held = mapped()
    assert held > 0
    del seq, raws, blocks, frame
    assert mapped() < held


# ── 2. the HDF5 file is the one the stacked array gave ───────────────────

def h5_content(path):
    with h5py.File(path, "r") as f:
        ds = f["spectrogram"]
        return (ds[()], ds.dtype, ds.shape, ds.chunks, ds.compression, ds.compression_opts,
                {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in f.attrs.items()})


@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_hdf5_from_the_sequence_equals_hdf5_from_the_stacked_array(mode, tmp_path):
    from modules.cube_io.hdf5 import save_hdf5
    raws, blocks = recorded_raw(mode)
    metadata = {"camera_bin": 2, "exposure_ms": 8.0, "raw_inverted": False, "m": 0.5, "skip": None,
                "record_storage": mode}
    old, new = tmp_path / "stacked.h5", tmp_path / "sequence.h5"
    progress_old, progress_new = [], []
    save_hdf5(str(old), np.stack(raws, axis=0), progress_old.append, metadata)   # the old path
    save_hdf5(str(new), FrameSequence(raws), progress_new.append, metadata)
    a, b = h5_content(old), h5_content(new)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1:] == b[1:]
    assert progress_old == progress_new and progress_new[-1] == 100
    assert old.read_bytes() == new.read_bytes()                       # byte for byte the same file
    del raws, blocks


def test_a_cancelled_save_leaves_no_file(tmp_path):
    from modules.cube_io.hdf5 import SaveCancelled, save_hdf5
    seq = FrameSequence([np.full((3, 4), i, np.uint16) for i in range(10)])
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > 3
    path = tmp_path / "s.h5"
    with pytest.raises(SaveCancelled):
        save_hdf5(str(path), seq, cancelled=cancelled)
    assert not path.exists() and len(calls) == 4


# ── 3. no consumer stacks the frames ──────────────────────────────────

def test_the_viewer_and_the_save_read_frame_by_frame(tmp_path, monkeypatch):
    """A sequence whose __array__ raises is shown, browsed and saved: nothing stacks it."""
    from modules.spectrogram_viewer.window import SpectrogramViewer
    from modules.cube_io.hdf5_worker import HDF5SaveWorker
    qapp()
    seq = FrameSequence([np.full((ROWS, PIXELS), 10 * i, np.uint16) for i in range(8)])
    viewer = SpectrogramViewer()
    viewer.load(seq, {"camera_bin": 1})
    viewer.show()
    for _ in range(9):
        viewer._go(1)
    assert viewer._index == 7 and "Frame 8 / 8" in viewer._info_label.text()
    done = []
    worker = HDF5SaveWorker(str(tmp_path / "v.h5"), seq, metadata={"camera_bin": 1})
    worker.finished.connect(done.append)
    worker.start()
    assert pump(lambda: done)
    assert h5_content(done[0])[0].shape == (8, ROWS, PIXELS)
    viewer.close()


# ── 5. memory let go after Save / Discard / Cancel ─────────────────────────

class Held:
    """Whether the raw frames of one scan are still alive, in either mode: weak references to
    every frame (dynamic copies are plain arrays, which the block registry does not see) and the
    frame-storage mappings (preallocated)."""

    def __init__(self, raws, base):
        self.refs = [weakref.ref(r) for r in raws]
        self.base = base

    def alive(self) -> bool:
        gc.collect()
        return any(r() is not None for r in self.refs) or mapped() != self.base


def scan_raw(mode):
    """A scan's raw frames and their :class:`Held` probe (taken before anything holds them)."""
    base = mapped()
    raws, blocks = recorded_raw(mode)
    del blocks
    return raws, Held(raws, base)


class Slow(FrameSequence):
    """A sequence whose frames, read off the GUI thread, wait for ``gate`` (a save in progress)."""
    __slots__ = ()
    gate = None
    entered = None          # set once a worker thread is inside a frame read (blocked on the gate)

    def __getitem__(self, index):
        if Slow.gate is not None and threading.current_thread() is not threading.main_thread():
            if Slow.entered is not None:
                Slow.entered.set()
            Slow.gate.wait(5)
        return super().__getitem__(index)


@pytest.fixture
def slow():
    Slow.gate, Slow.entered = threading.Event(), threading.Event()
    yield Slow
    Slow.gate.set()
    Slow.gate = Slow.entered = None


def quiet_boxes(monkeypatch):
    import modules.spectrogram_viewer.window as viewer_module
    boxes = []
    monkeypatch.setattr(viewer_module.QMessageBox, "information", staticmethod(lambda *a: boxes.append(("ok", a))))
    monkeypatch.setattr(viewer_module.QMessageBox, "critical", staticmethod(lambda *a: boxes.append(("failed", a))))
    return boxes


def save_to(monkeypatch, path):
    from PyQt5.QtWidgets import QFileDialog
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(path), "")))


def saved_frames_are_the_recorded_ones(path, n=N):
    data = h5_content(path)[0]
    assert data.shape == (n, ROWS, PIXELS)
    for i in range(n):
        np.testing.assert_array_equal(data[i], frame_data(i)[1])


@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_save_lets_go_of_the_frames_when_it_ends(mode, tmp_path):
    from modules.cube_io import hdf5_worker
    qapp()
    raws, held = scan_raw(mode)
    seq = FrameSequence(raws)
    del raws
    worker = hdf5_worker.HDF5SaveWorker(str(tmp_path / "s.h5"), seq)
    done = []
    worker.finished.connect(done.append)
    del seq
    worker.start()
    assert worker in hdf5_worker._RUNNING and held.alive()
    assert pump(lambda: done and worker not in hdf5_worker._RUNNING)
    assert not worker.holds_data and not held.alive()                # only the worker held them
    saved_frames_are_the_recorded_ones(done[0])
    del worker


@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_cancel_stops_the_save_removes_the_file_and_lets_go(mode, tmp_path, slow):
    from modules.cube_io import hdf5_worker
    qapp()
    raws, held = scan_raw(mode)
    seq = slow(raws)
    del raws
    path = tmp_path / "c.h5"
    worker = hdf5_worker.HDF5SaveWorker(str(path), seq)
    outcome = {}
    worker.finished.connect(lambda p: outcome.setdefault("finished", p))
    worker.failed.connect(lambda m: outcome.setdefault("failed", m))
    worker.cancelled.connect(lambda p: outcome.setdefault("cancelled", p))
    del seq
    worker.start()
    time.sleep(0.05)
    worker.requestInterruption()
    slow.gate.set()
    assert pump(lambda: outcome and worker not in hdf5_worker._RUNNING)
    assert list(outcome) == ["cancelled"] and not path.exists()
    assert not worker.holds_data and not held.alive()
    del worker


def test_the_viewers_cancel_button_stops_the_save_and_its_dialog_stays_closed(tmp_path, monkeypatch, slow):
    from modules.cube_io import hdf5_worker
    from modules.spectrogram_viewer.window import SpectrogramViewer
    qapp()
    seq = slow([np.full((ROWS, PIXELS), i, np.uint16) for i in range(20)])   # chunk of 1: progress per frame
    path = tmp_path / "viewer.h5"
    save_to(monkeypatch, path)
    boxes = quiet_boxes(monkeypatch)
    viewer = SpectrogramViewer()
    ended = []
    viewer.save_ended.connect(lambda: ended.append(1))
    viewer.load(seq)
    viewer._on_save()
    worker, dialog = viewer._job.worker, viewer._job.dialog
    assert worker is not None and worker.isRunning() and viewer.saving
    threading.Timer(0.2, slow.gate.set).start()                    # the frame being written ends
    viewer.cancel_save()                                             # = the dialog's Cancel button
    assert viewer.saving and not viewer._save_btn.isEnabled()        # cancelling: the worker has not reported
    assert pump(lambda: not viewer.saving)
    assert pump(lambda: worker not in hdf5_worker._RUNNING)
    pump(lambda: False, 1.0)                                         # late progress values arrive
    assert not path.exists() and not boxes and ended == [1]          # no "Saved"/"failed" box
    assert viewer.save_outcomes == ("cancelled",)
    import sip
    assert sip.isdeleted(dialog) or not dialog.isVisible()           # never shown again
    assert viewer._save_btn.isEnabled() and viewer._frames is seq    # the data is still shown
    viewer.close()
    assert viewer._frames is None and not viewer._save_btn.isEnabled()


def scan_window():
    import config as app_config
    from windows.scan_window import ScanWindow
    qapp()
    return ScanWindow(app_config.AppConfig())


@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_discard_lets_go_of_the_raw_frames(mode):
    win = scan_window()
    raws, held = scan_raw(mode)
    win.set_spectrogram_ready(FrameSequence(raws), {"camera_bin": 2})
    del raws
    assert win.open_spectrogram_btn.isEnabled() and f"{N}×{ROWS}×{PIXELS}" in win.open_spectrogram_btn.text()
    assert held.alive()
    win.release_result()                                              # Start (or F6) discarding the result
    assert not held.alive()
    win.close()


@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_closing_a_viewer_alone_does_not_discard_the_result(mode):
    """The viewer lets go of its reference; the result still holds the frames and a new viewer opens."""
    win = scan_window()
    raws, held = scan_raw(mode)
    win.set_spectrogram_ready(FrameSequence(raws))
    del raws
    win._on_open_spectrogram()
    viewer = win._spectro_viewer
    assert viewer.isVisible() and isinstance(viewer._frames, FrameSequence)
    viewer.close()
    assert viewer._frames is None and not win._viewers and win._spectro_viewer is None
    assert held.alive() and win.open_spectrogram_btn.isEnabled() and win.spectrogram_data() is not None
    win._on_open_spectrogram()                                        # the result is still there
    assert win._spectro_viewer.holds_data
    win._spectro_viewer.close()
    win.release_result()
    assert not held.alive()
    win.close()


@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_discard_closes_every_viewer_and_lets_go(mode):
    win = scan_window()
    raws, held = scan_raw(mode)
    win.set_spectrogram_ready(FrameSequence(raws))
    del raws
    win._on_open_spectrogram()
    viewer = win._spectro_viewer
    assert viewer.isVisible()
    win.release_result()                                              # Discard / Start / F6
    assert not viewer.isVisible() and not viewer.holds_data
    assert not win._viewers and win._spectro_viewer is None
    assert not held.alive()
    win.close()


def test_opening_the_viewer_again_closes_the_old_one():
    win = scan_window()
    win.set_spectrogram_ready(FrameSequence([np.zeros((3, 4), np.uint16)] * 3))
    win._on_open_spectrogram()
    first = win._spectro_viewer
    win._on_open_spectrogram()
    assert first._frames is None and not first.isVisible() and win._spectro_viewer is not first
    win._spectro_viewer.close()
    win.close()


def test_a_viewer_whose_save_runs_is_kept_until_the_save_ends(tmp_path, monkeypatch, slow):
    """Spectrogram Viewer clicked again during a save: the saving viewer (progress, Cancel and
    the Saved box) is kept, not deleted."""
    from modules.cube_io import hdf5_worker
    win = scan_window()
    raws, held = scan_raw("preallocated")
    win.set_spectrogram_ready(slow(raws))
    del raws
    path = tmp_path / "kept.h5"
    save_to(monkeypatch, path)
    boxes = quiet_boxes(monkeypatch)
    win._on_open_spectrogram()
    saving = win._spectro_viewer
    saving._on_save()
    worker = saving._job.worker
    win._on_open_spectrogram()                                        # again, while it saves
    assert win._spectro_viewer is not saving and saving in win._viewers
    assert saving.isVisible() and saving._job.dialog is not None
    saving = weakref.ref(saving)                                      # only the scan window keeps it
    gc.collect()
    assert saving() is not None
    slow.gate.set()
    assert pump(lambda: worker not in hdf5_worker._RUNNING)
    assert [kind for kind, _ in boxes] == ["ok"]                      # the Saved box was shown
    saved_frames_are_the_recorded_ones(path)
    assert saving() in win._viewers                                   # still open: kept
    saving().close()                                                  # the user closes it
    assert win._viewers == {win._spectro_viewer}
    gc.collect()
    win._spectro_viewer.close()
    win._spectro_viewer = None
    win.release_result()
    del worker
    assert not held.alive()
    win.close()


def test_closing_the_window_during_a_save_asks_and_cancels_it(tmp_path, monkeypatch, slow):
    from modules.cube_io import hdf5_worker
    import windows.scan_window as scan_window_module
    win = scan_window()
    raws, held = scan_raw("dynamic")
    seq = slow(raws)
    del raws
    path = tmp_path / "closing.h5"
    worker = hdf5_worker.HDF5SaveWorker(str(path), seq)
    del seq
    worker.start()
    asked = []
    monkeypatch.setattr(scan_window_module.QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2]) or scan_window_module.QMessageBox.Cancel))
    assert win.confirm_close("Closing the application") is False      # Cancel: nothing closes
    assert worker.isRunning() and "still running" in asked[0]
    monkeypatch.setattr(scan_window_module.QMessageBox, "question",
                        staticmethod(lambda *a, **k: scan_window_module.QMessageBox.Yes))
    threading.Timer(0.2, slow.gate.set).start()
    assert win.confirm_close("Closing the application") is True       # Yes: the save is cancelled
    assert not worker.isRunning() and not path.exists()
    pump(lambda: worker not in hdf5_worker._RUNNING)
    del worker
    assert not held.alive()
    win.close()


# ── 6. the next scan starts while a save still runs ──────────────────────

def test_the_next_plan_does_not_count_raw_blocks_held_by_a_save_as_coming_back(tmp_path, slow):
    """Start while a save holds the last raw blocks: reclaim counts only the record blocks the
    preview lets go, so the first check does not clear the preview for a scan that cannot fit."""
    from modules.cube_io import hdf5_worker
    qapp()
    base_kind = fs.REGISTRY.snapshot()["mapped_by_kind"]
    storage = fs.prepare_storage(small_plan())
    rec = record_preallocated(N, storage)
    del storage
    images, raws, *_ = take_all(rec)                                 # images: what the preview holds
    del rec
    seq = slow(raws)
    del raws
    worker = hdf5_worker.HDF5SaveWorker(str(tmp_path / "held.h5"), seq)
    del seq
    worker.start()
    kinds = fs.REGISTRY.snapshot()["mapped_by_kind"]
    record_held = kinds.get("record", 0) - base_kind.get("record", 0)
    raw_held = kinds.get("raw", 0) - base_kind.get("raw", 0)
    assert record_held > 0 and raw_held > 0
    plan = small_plan(seconds=2.0)
    est = fs.estimate_memory(plan, available=10 ** 9, gpu_pool=0, reclaim=True)
    real = fs.estimate_memory(plan, available=10 ** 9, gpu_pool=0)
    assert est.available - real.available == est.reclaimable == kinds.get("record", 0)
    assert est.outstanding - est.reclaimable >= raw_held
    assert "by a Spectrogram Viewer or a save" in real.describe()
    del images                                                       # the preview lets its frames go
    gc.collect()
    assert fs.REGISTRY.snapshot()["mapped_by_kind"].get("record", 0) == base_kind.get("record", 0)
    slow.gate.set()
    assert pump(lambda: worker not in hdf5_worker._RUNNING)
    del worker


def test_a_running_save_survives_its_viewer_and_a_new_recording(tmp_path, monkeypatch, slow):
    from modules.cube_io import hdf5_worker
    win = scan_window()
    raws, held = scan_raw("preallocated")
    win.set_spectrogram_ready(slow(raws))
    del raws
    path = tmp_path / "running.h5"
    save_to(monkeypatch, path)
    quiet_boxes(monkeypatch)
    win._on_open_spectrogram()
    win._spectro_viewer._on_save()
    saving = win._spectro_viewer
    worker = saving._job.worker
    assert worker.isRunning()

    # Start: the result is let go and its viewer closed; the save goes on holding the frames
    win.release_result()
    assert win._spectro_viewer is None and not saving.holds_data and saving.saving
    assert saving in win._viewers                                     # kept (hidden) to report the outcome
    gc.collect()
    assert held.alive()

    # a new recording runs meanwhile in new blocks, then the save ends with the old frames intact
    storage = fs.prepare_storage(small_plan(seconds=2.0))
    rec = ScanRecorderFor(storage)
    for i in range(20):
        tx = rec.begin(None, True)
        binned, _ = frame_data(i)
        np.copyto(tx.binned_out, binned)
        rec.commit(tx, tx.binned_out[1:ROWS - 2], np.full((ROWS, PIXELS), 60000, np.uint16))
    del storage
    slow.gate.set()
    assert pump(lambda: worker not in hdf5_worker._RUNNING, 30)
    saved_frames_are_the_recorded_ones(path)                          # not overwritten by the new scan
    assert pump(lambda: not saving.saving and not win._viewers)       # the closed viewer has reported and goes
    frames, new_raws, *_ = take_all(rec)
    assert len(new_raws) == 20 and all(int(r.max()) == 60000 for r in new_raws)
    del frames, new_raws, rec, worker, tx, saving                    # tx: the last slot written
    assert not held.alive()
    win.close()


def ScanRecorderFor(storage):
    from modules.acquisition import ScanRecorder
    rec = ScanRecorder()
    rec.prepare(storage)
    rec.set_recording(True)
    return rec


# ══════════════════════════════════════════════════════════════════════
#  Memory lifetime review: confirmation, cancellation, one outcome per save,
#  viewers on Discard / Start, quitting with a worker running
# ══════════════════════════════════════════════════════════════════════

def answers(monkeypatch, question=(), warning=()):
    """Answer the scan window's ``QMessageBox.question`` / ``warning`` from queues; the log of
    ``(kind, title, text)`` shows what was asked (an unexpected question raises IndexError)."""
    import windows.scan_window as scan_window_module
    queues, log = {"question": list(question), "warning": list(warning)}, []

    def make(kind):
        def box(parent, title, text, *args, **kwargs):
            log.append((kind, title, text))
            return queues[kind].pop(0)
        return staticmethod(box)

    monkeypatch.setattr(scan_window_module.QMessageBox, "question", make("question"))
    monkeypatch.setattr(scan_window_module.QMessageBox, "warning", make("warning"))
    return log


def settle(win, worker=None):
    """End a test's window: no save left running, result let go, window closed."""
    from modules.cube_io import hdf5_worker
    if Slow.gate is not None:
        Slow.gate.set()
    hdf5_worker.cancel_all()
    if worker is not None:
        assert pump(lambda: worker not in hdf5_worker._RUNNING)
    win.release_result()
    win._result_at_risk = False
    win._close_confirmed = True
    win.close()
    pump(lambda: not win._viewers)


# ── 1. no side effect before every question is answered ──────────────────

@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
@pytest.mark.parametrize("plan", ["cancel_discard", "cancel_saves", "yes_to_both"])
def test_closing_changes_nothing_until_every_question_is_answered(mode, plan, tmp_path, monkeypatch, slow):
    from PyQt5.QtWidgets import QMessageBox as B
    from modules.cube_io import hdf5_worker
    win = scan_window()
    raws, held = scan_raw(mode)
    seq = slow(raws)
    del raws
    win.set_cube_ready(np.zeros((4, 3, 2), np.uint16), None)
    win.set_spectrogram_ready(seq)
    win._on_open_spectrogram()
    viewer = win._spectro_viewer
    path = tmp_path / "ask.h5"
    worker = hdf5_worker.HDF5SaveWorker(str(path), seq)
    del seq
    worker.start()
    answered = {"cancel_discard": dict(warning=[B.Cancel]),
                "cancel_saves": dict(warning=[B.Discard], question=[B.Cancel]),
                "yes_to_both": dict(warning=[B.Discard], question=[B.Yes])}[plan]
    log = answers(monkeypatch, **answered)
    if plan == "yes_to_both":
        threading.Timer(0.2, slow.gate.set).start()                 # the frame being written ends
    closed = win.confirm_close("Closing the application")
    if plan == "yes_to_both":
        assert closed is True and win._close_confirmed
        assert not worker.isRunning() and not path.exists() and not win.has_unsaved_result()
    else:
        assert closed is False and not win._close_confirmed
        assert worker.isRunning() and not worker.isInterruptionRequested()     # the save was not touched
        assert win.has_unsaved_result()                              # Discard was not committed either
        assert viewer.holds_data and viewer.isVisible()
        assert len(log) == (1 if plan == "cancel_discard" else 2)
    settle(win, worker)
    del worker, viewer
    assert not held.alive()


# ── 2. cancellation reaches the viewer: one terminal state, no stuck dialog ──

@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_cancel_all_ends_the_viewers_save_as_cancelled(mode, tmp_path, monkeypatch, slow):
    from modules.cube_io import hdf5_worker
    from modules.spectrogram_viewer.window import SpectrogramViewer
    qapp()
    raws, held = scan_raw(mode)
    seq = slow(raws)
    del raws
    path = tmp_path / "all.h5"
    save_to(monkeypatch, path)
    boxes = quiet_boxes(monkeypatch)
    viewer = SpectrogramViewer()
    ended = []
    viewer.save_ended.connect(lambda: ended.append(1))
    viewer.load(seq)
    del seq
    viewer._on_save()
    worker, dialog = viewer._job.worker, viewer._job.dialog
    threading.Timer(0.2, slow.gate.set).start()
    assert hdf5_worker.cancel_all() is True                          # what closing the application does
    assert pump(lambda: not viewer.saving)
    assert viewer.save_outcomes == ("cancelled",) and ended == [1]
    assert not path.exists() and not boxes
    assert viewer._save_btn.isEnabled() and viewer._save_btn.text() == "Save to Disk"
    import sip
    pump(lambda: sip.isdeleted(dialog), 2)
    assert sip.isdeleted(dialog) or not dialog.isVisible()           # no progress dialog left behind
    viewer.close()
    pump(lambda: worker not in hdf5_worker._RUNNING)
    del worker, viewer
    assert not held.alive()


@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_closing_ends_every_viewers_save_and_closes_the_replaced_viewers(mode, tmp_path, monkeypatch, slow):
    win = scan_window()
    raws, held = scan_raw(mode)
    win.set_spectrogram_ready(slow(raws))
    del raws
    boxes = quiet_boxes(monkeypatch)
    viewers = []
    for name in ("a", "b"):
        win._on_open_spectrogram()                                    # b replaces a, which is saving
        viewers.append(win._spectro_viewer)
        save_to(monkeypatch, tmp_path / f"{name}.h5")
        win._spectro_viewer._on_save()
    a, b = viewers
    assert win._viewers == {a, b} and a.saving and b.saving
    log = answers(monkeypatch, question=[__import__("PyQt5.QtWidgets", fromlist=["QMessageBox"]).QMessageBox.Yes])
    threading.Timer(0.2, slow.gate.set).start()
    assert win.confirm_close("Closing the application") is True and "2 raw spectrogram saves" in log[0][2]
    assert pump(lambda: not a.saving and not b.saving)
    assert a.save_outcomes == b.save_outcomes == ("cancelled",) and not boxes
    assert not list(tmp_path.glob("*.h5"))
    win.release_result()
    win.close()                                                       # closeEvent: no second question
    assert pump(lambda: not win._viewers)
    assert not a.isVisible() and not b.isVisible() and not a.holds_data and not b.holds_data
    del a, b, viewers
    assert not held.alive()


# ── 3. one save, one outcome (Cancel racing the end of the save) ─────────

def test_a_cancel_after_the_last_frame_still_cancels_and_removes_the_file(tmp_path):
    from modules.cube_io.hdf5 import SaveCancelled, save_hdf5
    data = np.arange(5 * 3 * 4, dtype=np.uint16).reshape(5, 3, 4)
    for stop_at in (6, 5, 3):               # the final look, the last frame, the middle
        calls = []
        def cancelled():
            calls.append(1)
            return len(calls) >= stop_at
        path = tmp_path / f"late{stop_at}.h5"
        with pytest.raises(SaveCancelled):
            save_hdf5(str(path), data, cancelled=cancelled, metadata={"bin": 2})
        assert not path.exists()
    path = tmp_path / "never.h5"
    save_hdf5(str(path), data, cancelled=lambda: False)               # not asked: written
    assert path.exists()


@pytest.mark.parametrize("delay", [0, 0.001, 0.004, 0.01, 0.03, 0.08])
def test_cancel_at_any_moment_gives_one_outcome_that_matches_the_file(delay, tmp_path, monkeypatch):
    from modules.spectrogram_viewer.window import SpectrogramViewer
    qapp()
    path = tmp_path / "race.h5"
    save_to(monkeypatch, path)
    boxes = quiet_boxes(monkeypatch)
    viewer = SpectrogramViewer()
    ended = []
    viewer.save_ended.connect(lambda: ended.append(1))
    viewer.load(FrameSequence([np.full((ROWS, PIXELS), i, np.uint16) for i in range(60)]))
    viewer._on_save()
    time.sleep(delay)
    viewer.cancel_save()
    viewer.cancel_save()                                              # a second click changes nothing
    assert pump(lambda: not viewer.saving)
    pump(lambda: False, 0.3)
    (outcome,) = viewer.save_outcomes
    assert outcome in ("saved", "cancelled") and ended == [1]
    assert path.exists() == (outcome == "saved")                      # never a file after "cancelled"
    assert [kind for kind, _ in boxes] == (["ok"] if outcome == "saved" else [])
    assert viewer._save_btn.isEnabled()
    viewer.close()


def test_a_second_report_for_the_same_save_is_ignored(tmp_path, monkeypatch, slow):
    from modules.cube_io import hdf5_worker
    from modules.spectrogram_viewer.window import SpectrogramViewer
    qapp()
    path = tmp_path / "twice.h5"
    save_to(monkeypatch, path)
    boxes = quiet_boxes(monkeypatch)
    viewer = SpectrogramViewer()
    ended = []
    viewer.save_ended.connect(lambda: ended.append(1))
    viewer.load(slow([np.full((ROWS, PIXELS), i, np.uint16) for i in range(10)]))
    viewer._on_save()
    job, worker = viewer._job, viewer._job.worker
    viewer._on_save_ended(job, "cancelled", str(path))                # the first report ends the save
    viewer._on_save_ended(job, "saved", str(path))                    # a stray second one
    viewer._on_save_ended(job, "failed", "late")
    assert not viewer.saving
    slow.gate.set()                                                   # the real worker ends too: a third report
    assert pump(lambda: worker not in hdf5_worker._RUNNING)
    pump(lambda: False, 0.2)
    assert viewer.save_outcomes == ("cancelled",) and ended == [1] and not boxes
    viewer._on_save_ended(job, "saved", str(path))                    # even called by hand
    assert viewer.save_outcomes == ("cancelled",) and ended == [1] and not boxes
    viewer.close()


# ── 4. Discard / Start close the viewers; closing a viewer is not a Discard ──

@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_start_asks_before_closing_a_viewer_and_closes_it_after_the_answer(mode, monkeypatch):
    from PyQt5.QtWidgets import QMessageBox as B
    win = scan_window()
    raws, held = scan_raw(mode)
    win.set_spectrogram_ready(FrameSequence(raws))
    del raws
    win._on_open_spectrogram()
    viewer = win._spectro_viewer
    log = answers(monkeypatch, question=[B.Cancel, B.Yes])
    assert win.confirm_discard_result("Starting a new scan") is False           # Cancel: nothing changes
    assert "Starting a new scan closes it" in log[0][2]
    assert viewer.holds_data and held.alive() and win.spectrogram_data() is not None
    assert win.confirm_discard_result("Starting a new scan") is True
    assert viewer.holds_data                                                    # the question changes nothing
    win.release_result()                                                        # Start goes on
    assert not viewer.holds_data and not viewer.isVisible() and not held.alive()
    win.set_spectrogram_ready(FrameSequence(recorded_raw(mode)[0]))
    win._on_open_spectrogram()
    win._discard_without_asking = True                                          # F6: asked nothing
    assert win.confirm_discard_result("Starting a new scan") is True and len(log) == 2
    win._discard_without_asking = False
    settle(win)


def test_the_unsaved_scan_question_says_the_viewer_closes_too(monkeypatch):
    from PyQt5.QtWidgets import QMessageBox as B
    win = scan_window()
    win.set_cube_ready(np.zeros((4, 3, 2), np.uint16), None)
    win.set_spectrogram_ready(FrameSequence([np.zeros((3, 4), np.uint16)] * 3))
    win._on_open_spectrogram()
    log = answers(monkeypatch, warning=[B.Discard])
    assert win.confirm_discard_result("Starting a new scan") is True
    assert "Starting a new scan discards it" in log[0][2] and "Spectrogram Viewer open on it closes too" in log[0][2]
    settle(win)


@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_a_save_goes_on_when_its_viewer_is_closed_by_discard(mode, tmp_path, monkeypatch, slow):
    from modules.cube_io import hdf5_worker
    win = scan_window()
    raws, held = scan_raw(mode)
    win.set_spectrogram_ready(slow(raws))
    del raws
    path = tmp_path / "goes_on.h5"
    save_to(monkeypatch, path)
    boxes = quiet_boxes(monkeypatch)
    win._on_open_spectrogram()
    viewer = win._spectro_viewer
    viewer._on_save()
    worker = viewer._job.worker
    win.release_result()                                              # Discard: the viewer closes, the save does not stop
    assert not viewer.holds_data and viewer.saving and worker.isRunning()
    assert not worker.isInterruptionRequested()                       # Discard is not a Cancel
    assert "save goes on" in win._status["state"]                     # and the user is told
    assert held.alive()                                               # the worker's own reference
    slow.gate.set()
    assert pump(lambda: worker not in hdf5_worker._RUNNING and not viewer.saving)
    assert viewer.save_outcomes == ("saved",) and [k for k, _ in boxes] == ["ok"]
    saved_frames_are_the_recorded_ones(path)
    assert pump(lambda: not win._viewers)                             # reported, closed: gone
    del worker, viewer
    assert not held.alive()
    settle(win)


@pytest.mark.parametrize("answer", ["yes", "no"])
def test_a_scan_refused_for_memory_offers_to_cancel_a_running_save(answer, tmp_path, monkeypatch, slow):
    import types
    from PyQt5.QtWidgets import QMessageBox as B
    from controllers.scan_controller import ScanController
    from modules.cube_io import hdf5_worker
    win = scan_window()
    raws, held = scan_raw("preallocated")
    seq = slow(raws)
    del raws
    path = tmp_path / "offer.h5"
    worker = hdf5_worker.HDF5SaveWorker(str(path), seq)
    del seq
    worker.start()
    log = answers(monkeypatch, question=[B.Yes if answer == "yes" else B.Cancel])
    controller = types.SimpleNamespace(win=win, process_mode=False)
    if answer == "yes":
        threading.Timer(0.2, slow.gate.set).start()
    offered = ScanController._offer_cancel_saves(controller, "Scan not started - need 9.0 GiB")
    assert "need 9.0 GiB" in log[0][2] and "holds about" in log[0][2]
    if answer == "yes":
        assert offered is True and not worker.isRunning() and not path.exists()
        assert pump(lambda: worker not in hdf5_worker._RUNNING) and not held.alive()
    else:
        assert offered is False and worker.isRunning() and held.alive()     # the save goes on
    settle(win, worker)
    del worker
    assert not held.alive()


def test_no_offer_when_no_save_holds_the_memory(monkeypatch):
    import types
    from controllers.scan_controller import ScanController
    win = scan_window()
    log = answers(monkeypatch)
    assert ScanController._offer_cancel_saves(types.SimpleNamespace(win=win, process_mode=False), "x") is False and not log
    assert win.offer_cancel_saves("x", 10 ** 9) is False and not log
    settle(win)


# ── 5. the application never closes with a worker running ────────────────

def test_a_save_that_does_not_stop_keeps_the_window_open(tmp_path, monkeypatch, slow):
    from PyQt5.QtWidgets import QMessageBox as B
    from modules.cube_io import hdf5_worker
    win = scan_window()
    raws, held = scan_raw("dynamic")
    seq = slow(raws)
    del raws
    win.set_cube_ready(np.zeros((4, 3, 2), np.uint16), None)
    worker = hdf5_worker.HDF5SaveWorker(str(tmp_path / "stuck.h5"), seq)
    del seq
    worker.start()
    win.show()
    log = answers(monkeypatch, warning=[B.Discard, None, B.Discard, None], question=[B.Yes, B.Yes])
    monkeypatch.setattr(hdf5_worker, "cancel_all", lambda *a, **k: False)    # it does not stop in time
    assert win.confirm_close("Closing the application") is False
    assert "did not stop" in log[-1][2] and not win._close_confirmed
    assert win.has_unsaved_result()                                   # nothing was discarded
    assert win.close() is False                                       # the close event is refused too
    assert win.isVisible() and worker.isRunning() and win.has_unsaved_result()
    monkeypatch.undo()
    settle(win, worker)
    del worker
    assert not held.alive()


def test_cancel_all_says_false_while_a_worker_still_runs(tmp_path, slow):
    from modules.cube_io import hdf5_worker
    qapp()
    path = tmp_path / "slow.h5"
    worker = hdf5_worker.HDF5SaveWorker(str(path), slow([np.zeros((ROWS, PIXELS), np.uint16)] * 5))
    worker.start()
    assert slow.entered.wait(5)                                       # blocked inside a frame read
    assert hdf5_worker.cancel_all(wait_ms=1) is False                 # not stopped yet: the caller must not close
    assert worker.isRunning() and worker in hdf5_worker.running()
    slow.gate.set()
    assert hdf5_worker.cancel_all() is True and not hdf5_worker.running()
    assert pump(lambda: worker not in hdf5_worker._RUNNING) and not path.exists()


def test_the_quit_backstop_cancels_and_waits_for_the_workers(tmp_path, slow):
    from modules.cube_io import hdf5_worker
    app = qapp()
    path = tmp_path / "quit.h5"
    worker = hdf5_worker.HDF5SaveWorker(str(path), slow([np.zeros((ROWS, PIXELS), np.uint16)] * 5))
    worker.start()
    assert slow.entered.wait(5)                                       # blocked inside a frame read
    assert app._hdf5_quit_guard is True and hdf5_worker.install_quit_guard()   # connected once
    threading.Timer(0.3, slow.gate.set).start()
    app.aboutToQuit.emit()                                            # QApplication does this when it quits
    assert not hdf5_worker.running() and not worker.isRunning()       # returned only when the worker had ended
    assert pump(lambda: worker not in hdf5_worker._RUNNING) and not path.exists()


# ── review follow-ups ────────────────────────────────────────────────────

def test_a_viewer_closed_while_its_file_dialog_is_open_starts_no_save(monkeypatch):
    from PyQt5.QtWidgets import QFileDialog
    from modules.cube_io import hdf5_worker
    from modules.spectrogram_viewer.window import SpectrogramViewer
    qapp()
    viewer = SpectrogramViewer()
    viewer.load(FrameSequence([np.zeros((ROWS, PIXELS), np.uint16)] * 3))

    def pick(*args, **kwargs):
        viewer.close()                                  # Start / F6 / Discard while the dialog is open
        return "never.h5", ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(pick))
    viewer._on_save()                                   # no AttributeError, no save
    assert not viewer.saving and not hdf5_worker.running() and viewer.save_outcomes == ()


def test_the_progress_dialogs_cancel_button_and_late_progress(tmp_path, monkeypatch, slow):
    from modules.cube_io import hdf5_worker
    from modules.spectrogram_viewer.window import SpectrogramViewer
    qapp()
    path = tmp_path / "dialog.h5"
    save_to(monkeypatch, path)
    quiet_boxes(monkeypatch)
    viewer = SpectrogramViewer()
    viewer.load(slow([np.full((ROWS, PIXELS), i, np.uint16) for i in range(10)]))
    viewer._on_save()
    job = viewer._job
    worker, dialog = job.worker, job.dialog
    assert slow.entered.wait(5)
    dialog.canceled.emit()                              # the dialog's own Cancel button
    assert job.cancel_requested and worker.isInterruptionRequested() and viewer.saving
    assert viewer._save_btn.text() == "Cancelling..." and not viewer._save_btn.isEnabled()
    worker.progress.emit(50)                            # a value queued before Cancel took effect
    pump(lambda: False, 0.2)
    assert dialog.value() != 50 and not dialog.isVisible()              # the late value was not applied
    slow.gate.set()
    assert pump(lambda: not viewer.saving)
    assert viewer.save_outcomes == ("cancelled",) and not path.exists()
    assert pump(lambda: worker not in hdf5_worker._RUNNING)
    viewer.close()


@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_discard_closes_a_saving_replaced_viewer_too(mode, tmp_path, monkeypatch, slow):
    from modules.cube_io import hdf5_worker
    win = scan_window()
    raws, held = scan_raw(mode)
    win.set_spectrogram_ready(slow(raws))
    del raws
    quiet_boxes(monkeypatch)
    win._on_open_spectrogram()
    first = win._spectro_viewer
    save_to(monkeypatch, tmp_path / "first.h5")
    first._on_save()
    worker = first._job.worker
    win._on_open_spectrogram()                          # a second viewer; the saving one stays open
    second = win._spectro_viewer
    assert win._viewers == {first, second} and first.isVisible() and second.isVisible()
    win.release_result()
    assert not first.holds_data and not second.holds_data
    assert not first.isVisible() and not second.isVisible()
    assert win._viewers == {first} and win._spectro_viewer is None
    assert worker.isRunning() and not worker.isInterruptionRequested()
    slow.gate.set()
    assert pump(lambda: not first.saving and not win._viewers)
    assert first.save_outcomes == ("saved",)
    del worker, first, second
    assert not held.alive()
    settle(win)


@pytest.mark.parametrize("mode", ["dynamic", "preallocated"])
def test_closing_the_window_closes_the_viewers_and_lets_go(mode):
    win = scan_window()
    raws, held = scan_raw(mode)
    win.set_spectrogram_ready(FrameSequence(raws))
    del raws
    win._on_open_spectrogram()
    viewer = win._spectro_viewer
    win._close_confirmed = True                         # confirm_close already answered
    win.close()                                         # closeEvent alone, result not released first
    assert not viewer.isVisible() and not viewer.holds_data and not win._viewers
    win.release_result()                                # the window's own reference
    del viewer
    assert not held.alive()
