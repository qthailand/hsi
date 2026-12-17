"""ScanController with preallocated frame storage: the Preparing-memory state before the stage
moves, cancelling it, refusing a scan that does not fit, and stopping an incomplete scan."""
import gc
import time
from types import SimpleNamespace

import pytest
from PyQt5.QtWidgets import QApplication

from controllers import scan_controller as module
from controllers.scan_controller import ScanController, _memory_metadata
from modules.acquisition import ScanSession
from modules.acquisition import frame_store as fs


class FakeWorker:
    def __init__(self, stop_reason=None):
        self.prepared = []
        self.flags = []
        self.stop_reason = stop_reason

    def recording_layout(self):
        return {"binned_shape": (64, 20), "rows": (2, 62), "raw_shape": (64, 128), "raw_dtype": "<u2"}

    def correction_info(self):
        return {"frame_rate_hz": 100.0}

    def prepare_recording(self, storage):
        self.prepared.append(storage)

    def set_scanning(self, value):
        self.flags.append(("scanning", value))

    def set_keep_spectrogram(self, value):
        self.flags.append(("keep", value))

    def recording_stop_reason(self):
        return self.stop_reason


def controller(storage="preallocated", seconds=0.5):
    c = ScanController.__new__(ScanController)
    c.config = SimpleNamespace(record_storage=storage, record_slot_policy="strict", record_lock_policy="preferred",
                               record_max_locked_mib=0.0, record_block_mib=1.0, record_margin=0.1)
    c.statuses, c.launched = [], []
    c.win = SimpleNamespace(set_status=c.statuses.append, expected_scan_seconds=lambda: seconds,
                            camera_controls=SimpleNamespace(keep_spectrogram=lambda: True),
                            set_scan_calibration=lambda *a: None)
    c.preview_thread = FakeWorker()
    c.enable_cube_preview = False
    c.session = ScanSession()
    c.session.begin()
    c.state = c.SCANNING
    c._set_state = lambda value: setattr(c, "state", value)
    c.reference_preview_failed = None
    c._create_and_start_stage = lambda: c.launched.append(True)
    return c


def pump(condition, timeout=10.0):
    app = QApplication.instance() or QApplication([])
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture(autouse=True)
def qt_app():
    return QApplication.instance() or QApplication([])


def test_the_stage_starts_only_once_the_memory_is_ready():
    c = controller()
    assert c._begin_memory_preparation([])
    assert c._preparation is not None and not c.launched
    assert any("Preparing memory" in s for s in c.statuses)
    assert pump(lambda: c.launched)
    storage = c.preview_thread.prepared[-1]
    assert isinstance(storage, fs.PreparedStorage) and not storage.closed
    assert c._preparation is None and c.state == c.SCANNING
    assert storage.plan.raw is not None                         # Keep Spectrogram was ticked
    storage.close()


def test_stop_while_preparing_cancels_the_scan_and_lets_the_memory_go():
    gc.collect()
    base = fs.REGISTRY.snapshot()["mapped_bytes"]
    c = controller(seconds=5.0)
    assert c._begin_memory_preparation([])
    prep = c._preparation
    c.stop_scan_manually()
    assert c.state == c.PREVIEW and c._preparation is None
    assert c.statuses[-1] == "Scan cancelled while preparing memory"
    assert ("scanning", False) in c.preview_thread.flags
    assert prep.wait(5.0)
    pump(lambda: False, timeout=0.3)                            # deliver ready / cancelled, if any
    assert not c.launched
    assert all(s is None for s in c.preview_thread.prepared)    # only "drop what was handed over"
    gc.collect()
    assert fs.REGISTRY.snapshot()["mapped_bytes"] == base


def test_a_scan_that_does_not_fit_is_refused_with_the_time_that_fits(monkeypatch):
    monkeypatch.setattr(fs.memory_guard, "available_bytes", lambda: 400 << 20)
    c = controller(seconds=3600.0)
    assert not c._begin_memory_preparation([])
    assert c.state == c.PREVIEW and not c.launched and c._preparation is None
    assert c.statuses[-1].startswith("Scan not started - not enough free memory")
    assert "fits" in c.statuses[-1] and "Keep Spectrogram" in c.statuses[-1]


def test_dynamic_storage_starts_the_stage_at_once():
    c = controller(storage="dynamic")
    assert not c._begin_memory_preparation([])
    assert c.state == c.SCANNING and c._preparation is None


def test_a_full_storage_stops_the_scan_as_incomplete():
    c = controller()
    c.preview_thread.stop_reason = "frame storage full: no free record slot after 900 frames"
    stopped = []
    c.stop_scan_manually = lambda: stopped.append(True)
    c._check_recording_stop()
    assert stopped and c._scan_incomplete.startswith("frame storage full")
    assert c.statuses[-1].startswith("Scan stopped, incomplete: frame storage full")
    c._check_recording_stop()
    assert len(stopped) == 1                                    # once per scan


def test_the_memory_figures_go_into_the_scan_metadata():
    report = {"storage": "preallocated", "reserved_bytes": 10, "lock_status": "locked", "locked_bytes": 10,
              "late_frames": 0, "slot_policy": "strict",
              "recorder_us": {"p50": 5.0, "p95": 8.0, "p99": 9.0, "p99_9": 12.0, "max": 20.0, "count": 3},
              "counters": {"major_faults": 0, "swap_in": 0, "swap_out": 1}}
    meta = _memory_metadata(report)
    assert meta["record_storage"] == "preallocated" and meta["record_lock_status"] == "locked"
    assert meta["recorder_p99_us"] == 9.0 and meta["record_swap_out"] == 1
    assert _memory_metadata({}) == {}


def test_a_visual_selection_scan_records_dynamically():
    c = controller()
    c.session.start_reference_preview(4)
    assert not c._begin_memory_preparation([])
    assert c.state == c.SCANNING and c._preparation is None and not c.preview_thread.prepared


def test_a_refused_scan_keeps_the_last_preview(monkeypatch):
    monkeypatch.setattr(fs.memory_guard, "available_bytes", lambda: 400 << 20)
    c = controller(seconds=3600.0)
    shown = []
    c.enable_cube_preview = True
    c._show_in_cube_preview = lambda frames, shift=0: shown.append(frames)
    assert not c._begin_memory_preparation([])
    assert shown == []                                          # refused before the preview was cleared


def test_the_stop_reason_reaches_the_metadata_without_a_display_tick():
    meta = _memory_metadata({"storage": "preallocated", "stop_reason": "frame storage full: x"})
    assert meta["record_stop_reason"] == "frame storage full: x"


def test_the_incomplete_marker_is_written_to_the_cube_header():
    from modules.cube_io.writers import metadata_from_header, metadata_header_lines
    lines = metadata_header_lines({"scan_incomplete": True, "scan_incomplete_reason": "frame storage full",
                                   "frames_missing_by_id": 3})
    text = "\n".join(lines)
    assert "scan incomplete = 1" in text and "frames missing (frame id) = 3" in text


def test_start_gives_the_heap_back_before_planning(monkeypatch):
    c = controller()
    trims = []
    monkeypatch.setattr(module.memory_guard, "trim_heap", lambda: trims.append(True) or False)
    assert c._begin_memory_preparation([])
    assert trims == [True]                                      # after the last scan's frames went
    assert pump(lambda: c.launched)
    c.preview_thread.prepared[-1].close()


def test_trim_heap_is_harmless_where_there_is_no_glibc():
    from modules.acquisition import memory_guard
    assert memory_guard.trim_heap() in (True, False)


@pytest.mark.parametrize("cancelled", [True, False])
def test_a_scan_refused_for_a_saves_memory_is_planned_again_only_if_the_save_is_cancelled(monkeypatch, cancelled):
    """A save of the last raw spectrogram holds its blocks: the scan that does not fit offers to
    cancel it (the window asks); once it let go the plan is made again, else the scan is refused."""
    gc.collect()
    base = fs.REGISTRY.snapshot()["mapped_bytes"]
    held = fs.MappedBlock(380 << 20)
    held.tag("raw")
    holder = [held]
    del held
    # the machine's free memory: what is left of 400 MiB while the save holds its blocks
    monkeypatch.setattr(fs.memory_guard, "available_bytes", lambda: (400 << 20) - (380 << 20 if holder else 0))
    c = controller(seconds=0.5)
    offers = []

    def offer(problem, nbytes):
        offers.append((problem, nbytes))
        if cancelled:
            holder.clear()                          # the save ends and lets its frames go
        return cancelled

    c.win.offer_cancel_saves = offer
    started = c._begin_memory_preparation([])
    assert len(offers) == 1 and "not enough free memory" in offers[0][0] and offers[0][1] >= 380 << 20
    if cancelled:
        assert started and c.state == c.SCANNING
        assert pump(lambda: c.launched)
        c.preview_thread.prepared[-1].close()
    else:
        assert not started and c.state == c.PREVIEW and not c.launched
        assert c.statuses[-1].startswith("Scan not started - not enough free memory")
    holder.clear()
    gc.collect()
    assert fs.REGISTRY.snapshot()["mapped_bytes"] == base


def test_no_offer_is_made_when_no_raw_blocks_are_held(monkeypatch):
    monkeypatch.setattr(fs.memory_guard, "available_bytes", lambda: 400 << 20)
    c = controller(seconds=3600.0)
    c.win.offer_cancel_saves = lambda *a: pytest.fail("nothing to cancel")
    assert not c._begin_memory_preparation([])
    assert c.statuses[-1].startswith("Scan not started")


def test_no_offer_is_made_when_the_scan_fits_although_a_save_holds_blocks(monkeypatch):
    held = fs.MappedBlock(64 << 20)
    held.tag("raw")
    monkeypatch.setattr(fs.memory_guard, "available_bytes", lambda: 4 << 30)
    c = controller(seconds=0.5)
    c.win.offer_cancel_saves = lambda *a: pytest.fail("the scan fits: nothing to cancel")
    assert c._begin_memory_preparation([])
    assert pump(lambda: c.launched)
    c.preview_thread.prepared[-1].close()
    del held
    gc.collect()


def test_start_asks_before_it_lets_the_last_result_go(monkeypatch):
    """start_scan: the window's confirmation first, release_result only after it said yes."""
    class Stop(Exception):
        pass

    for answer in (True, False):
        c = controller(storage="dynamic")
        c.state = c.PREVIEW
        order = []
        c.dark_lib = SimpleNamespace(is_collecting=False)
        c._saturation_measuring = False
        c._saturation_restore_problem = None
        c.stage = None
        c.preview_thread = SimpleNamespace(wavelength_range_pending=False, bin_pending=False)
        c.win.confirm_discard_result = lambda action, a=answer: order.append(("confirm", action)) or a
        c.win.release_result = lambda: order.append(("release",))

        def collect():
            order.append(("planned",))
            raise Stop

        c._collect_raw_metadata = collect
        if answer:
            with pytest.raises(Stop):
                c.start_scan()
            assert order == [("confirm", "Starting a new scan"), ("release",), ("planned",)]
        else:
            c.start_scan()
            assert order == [("confirm", "Starting a new scan")]       # refused: nothing released
