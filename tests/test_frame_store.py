"""modules.acquisition.frame_store and the preallocated ScanRecorder: RAM-only blocks, ownership,
transactional commit, strict / best-effort slots, growth, locking, capacity, and the engine.

Every preallocated result is compared with the dynamic recorder (the A/B baseline) fed the
same frames: the recording must not change what is recorded.
"""
import gc
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from modules.acquisition import ScanRecorder
from modules.acquisition import frame_store as fs
from modules.acquisition.recorder import missing_by_id

ROWS, BANDS, PIXELS = 12, 5, 16
RATE = 50.0


def layouts(rows=(1, ROWS - 2), keep_raw=True, dtype="uint16"):
    record = (fs.StreamLayout((ROWS, BANDS), dtype, rows=rows) if dtype == "uint16"
              else fs.StreamLayout((rows[1] - rows[0], BANDS), dtype))
    raw = fs.StreamLayout((ROWS, PIXELS), "uint16") if keep_raw else None
    return record, raw


def small_plan(seconds=1.0, keep_raw=True, dtype="uint16", slot_policy=fs.SLOT_STRICT,
               lock_policy=fs.LOCK_PREFERRED, budget_blocks=None, max_locked_bytes=1 << 30, rate=RATE):
    """A plan of tiny frames: blocks of one second (``rate`` frames)."""
    record, raw = layouts(keep_raw=keep_raw, dtype=dtype)
    plan = fs.make_plan(record, raw, seconds, rate, block_mib=0.0, slot_policy=slot_policy,
                        lock_policy=lock_policy, max_locked_bytes=max_locked_bytes)
    budget = plan.reserve_bytes if budget_blocks is None else plan.reserve_bytes + budget_blocks * (
        plan.block_bytes("record") + plan.block_bytes("raw"))
    return fs.replace(plan, budget_bytes=budget)


def frame_data(i, rows=ROWS):
    binned = np.full((rows, BANDS), i, np.uint16)
    binned[:, 0] = np.arange(rows)
    # a different value at every pixel (raw[0, 0] = 1000 + i): a flipped, rolled or transposed
    # frame does not compare equal
    raw = (1000 + i + 3 * np.arange(ROWS * PIXELS).reshape(ROWS, PIXELS)).astype(np.uint16)
    return binned, raw


def record_dynamic(n, keep_raw=True, factors=None, stamps=None, ids=None):
    rec = ScanRecorder()
    rec.set_recording(True, factors=factors)
    raw_buffer = np.zeros((ROWS, PIXELS), np.uint16)            # the camera reuses its buffer
    for i in range(n):
        binned, raw = frame_data(i)
        raw_buffer[:] = raw
        rec.offer(binned[1:ROWS - 2], raw_buffer, keep_raw, None if stamps is None else stamps[i],
                  saturation=("sat", i), raw_count=("count", i), frame_id=None if ids is None else ids[i])
    return rec


def record_preallocated(n, storage, keep_raw=True, factors=None, stamps=None, ids=None, direct=True):
    """Drive the recorder as the engine does: begin, write the binned frame into the slot, commit."""
    rec = ScanRecorder()
    rec.prepare(storage)
    rec.set_recording(True, factors=factors)
    assert rec.preallocated
    raw_buffer = np.zeros((ROWS, PIXELS), np.uint16)
    for i in range(n):
        stamp = None if stamps is None else stamps[i]
        tx = rec.begin(stamp, keep_raw)
        if tx is None:
            continue
        binned, raw = frame_data(i)
        raw_buffer[:] = raw
        out = tx.binned_out
        if out is not None and direct:
            np.copyto(out, binned)                              # process_binned(out=...) wrote it
            emit = out[1:ROWS - 2]                               # crop_keystone_rows: a view of the slot
        else:
            emit = binned[1:ROWS - 2]
        rec.commit(tx, emit, raw_buffer, saturation=("sat", i), raw_count=("count", i), stamp=stamp,
                   frame_id=None if ids is None else ids[i])
    return rec


def take_all(rec, window=None):
    frames = rec.take_frames(window)
    return (frames, rec.take_raw(), rec.take_saturation(), rec.take_raw_counts(), dict(rec.last_line_rate))


@pytest.fixture(autouse=True)
def no_leaks():
    """Every test lets go of all frame-storage memory it mapped."""
    gc.collect()
    before = fs.REGISTRY.snapshot()["mapped_bytes"]
    yield
    gc.collect()
    assert fs.REGISTRY.snapshot()["mapped_bytes"] == before


# ── allocation and ownership ──────────────────────────────────────────

@pytest.mark.local_allocator
def test_a_block_is_anonymous_page_aligned_ram():
    block = fs.LocalBlockAllocator().allocate(10_000)
    assert block.nbytes % fs.PAGE == 0 and block.nbytes >= 10_000 and block.address % fs.PAGE == 0
    assert block.handle is None
    block.touch()
    frames = block.frames(3, (4, 5), np.uint16)
    assert frames.shape == (3, 4, 5) and frames.flags.c_contiguous
    if sys.platform.startswith("linux"):
        with open("/proc/self/maps") as maps:
            line = next(l for l in maps if int(l.split("-")[0], 16) <= block.address < int(l.split()[0].split("-")[1], 16))
        assert len(line.split()) == 5 or line.split()[5].startswith("/dev/zero")   # no file behind it
    del frames
    block.release()


def test_the_mapping_lives_until_the_last_view_is_gone():
    base = fs.REGISTRY.snapshot()["mapped_bytes"]
    storage = fs.prepare_storage(small_plan())
    tx_slot = storage.record.take()
    view = storage.record.published(tx_slot)
    del tx_slot
    report = storage.close()                                    # deferred close: unlocked, let go
    assert storage.close() == report                            # idempotent
    gc.collect()
    held = fs.REGISTRY.snapshot()["mapped_bytes"] - base
    assert held == storage.record.block_bytes                   # only the block a view still holds
    assert not view.flags.writeable
    del view
    gc.collect()
    assert fs.REGISTRY.snapshot()["mapped_bytes"] == base


def test_slots_are_never_handed_out_twice():
    storage = fs.prepare_storage(small_plan(seconds=0.5))
    slots = [storage.record.take() for _ in range(storage.record.capacity)]
    assert storage.record.take() is None
    addresses = {s.__array_interface__["data"][0] for s in slots}
    assert len(addresses) == len(slots)
    del slots
    storage.close()


# ── recording: the same result as the dynamic recorder ───────────────

@pytest.mark.parametrize("keep_raw", [True, False])
@pytest.mark.parametrize("direct", [True, False])
def test_counts_recordings_equal_the_dynamic_recorder(keep_raw, direct):
    n = 70                                                      # past the first block: needs growth
    stamps = [1000 * i for i in range(n)]
    ids = list(range(5, 5 + n))
    expected = take_all(record_dynamic(n, keep_raw, stamps=stamps, ids=ids), window=(5000, 60000))
    storage = fs.prepare_storage(small_plan(keep_raw=keep_raw, budget_blocks=4))
    rec = record_preallocated(n, storage, keep_raw, stamps=stamps, ids=ids, direct=direct)
    got = take_all(rec, window=(5000, 60000))
    assert len(got[0]) == len(expected[0]) == 56
    for a, b in zip(got[0], expected[0]):
        np.testing.assert_array_equal(a, b)
        assert not a.flags.writeable and a.dtype == np.uint16
    assert len(got[1]) == len(expected[1])
    for a, b in zip(got[1], expected[1]):
        np.testing.assert_array_equal(a, b)
    assert got[2:] == expected[2:]                              # saturation, raw counts, line rate
    assert rec.last_storage_report["storage"] == "preallocated"
    assert rec.last_storage_report["late_frames"] == 0 and rec.last_storage_report["stop_reason"] is None


def test_reflectance_recordings_equal_the_dynamic_recorder():
    factors = np.linspace(0.5, 2.0, (ROWS - 3) * BANDS, dtype=np.float32).reshape(ROWS - 3, BANDS)
    expected = take_all(record_dynamic(30, factors=factors))
    storage = fs.prepare_storage(small_plan(dtype="float32"))
    rec = record_preallocated(30, storage, factors=factors)
    got = take_all(rec)
    assert len(got[0]) == 30 and rec.factor_error is None
    for a, b in zip(got[0], expected[0]):
        assert a.dtype == b.dtype == np.float32
        np.testing.assert_array_equal(a, b)


def test_storage_that_does_not_fit_the_recording_records_dynamically():
    storage = fs.prepare_storage(small_plan(dtype="uint16"))
    rec = ScanRecorder()
    rec.prepare(storage)
    rec.set_recording(True, factors=np.ones((ROWS - 3, BANDS), np.float32))   # reflectance, counts storage
    assert not rec.preallocated and storage.closed
    rec.take_frames()


def test_frame_id_gaps_count_evenly_lost_frames():
    assert missing_by_id([1, 3, 5, 7]) == 3
    assert missing_by_id([10, 11, 2, 3]) == 0                   # the counter restarted
    assert missing_by_id([1, None, 3]) is None


# ── transactions ──────────────────────────────────────────────────────

def test_a_disarm_or_rearm_during_processing_drops_the_whole_frame():
    storage = fs.prepare_storage(small_plan())
    rec = ScanRecorder()
    rec.prepare(storage)
    rec.set_recording(True)
    binned, raw = frame_data(0)
    tx = rec.begin(None, True)
    rec.set_recording(False)                                    # disarmed while the frame was processed
    assert not rec.commit(tx, binned[1:ROWS - 2], raw)
    assert rec.count() == 0 and rec.take_raw() == []
    frames = rec.take_frames()
    assert frames == [] and rec.last_storage_report["aborted"] == 1


def test_an_aborted_frame_leaves_a_hole_that_is_never_reused():
    storage = fs.prepare_storage(small_plan())
    rec = ScanRecorder()
    rec.prepare(storage)
    rec.set_recording(True)
    first = rec.begin(None, True)
    rec.abort(first)
    second = rec.begin(None, True)
    assert second.record.__array_interface__["data"][0] != first.record.__array_interface__["data"][0]
    binned, raw = frame_data(1)
    np.copyto(second.binned_out, binned)
    assert rec.commit(second, second.binned_out[1:ROWS - 2], raw)
    frames, raws = rec.take_frames(), rec.take_raw()
    assert len(frames) == len(raws) == 1 and rec.last_storage_report["aborted"] == 1
    del first, second


def test_cancel_while_the_writer_commits_never_tears_a_frame():
    """A take from the GUI thread while the worker writes: every published frame has its raw
    frame and metadata, and nothing raises."""
    storage = fs.prepare_storage(small_plan(seconds=2.0, budget_blocks=20))
    rec = ScanRecorder()
    rec.prepare(storage)
    rec.set_recording(True)
    errors, stop = [], threading.Event()

    def writer():
        i = 0
        try:
            while not stop.is_set():
                tx = rec.begin(None, True)
                if tx is None:
                    time.sleep(0.0005)
                    continue
                binned, raw = frame_data(i % 1000)
                np.copyto(tx.binned_out, binned)
                rec.commit(tx, tx.binned_out[1:ROWS - 2], raw, saturation=i, raw_count=i)
                i += 1
        except Exception as exc:                                # pragma: no cover - the failure itself
            errors.append(exc)

    thread = threading.Thread(target=writer)
    thread.start()
    time.sleep(0.05)
    frames = rec.take_frames()
    raws, sats = rec.take_raw(), rec.take_saturation()
    time.sleep(0.02)
    stop.set()
    thread.join(5)
    assert not errors
    assert len(frames) == len(raws) == len(sats) > 0
    for frame, raw in zip(frames, raws):
        assert int(raw[0, 0]) - 1000 == int(frame[0, 1])        # the frame and its raw frame belong together


# ── no free slot ──────────────────────────────────────────────────────

def test_strict_policy_stops_the_recording_and_keeps_the_frames():
    plan = small_plan(seconds=0.2)                              # one block, no growth allowed
    storage = fs.prepare_storage(plan)
    capacity = storage.record.capacity
    rec = record_preallocated(capacity + 10, storage)
    assert rec.stop_reason and "frame storage full" in rec.stop_reason and not rec.enabled
    frames = rec.take_frames()
    assert len(frames) == capacity                              # nothing allocated, nothing lost silently
    assert rec.last_storage_report["stop_reason"] == rec.stop_reason
    rec.take_raw()


def test_best_effort_policy_records_late_frames():
    plan = small_plan(seconds=0.2, slot_policy=fs.SLOT_BEST_EFFORT)
    storage = fs.prepare_storage(plan)
    capacity = storage.record.capacity
    rec = record_preallocated(capacity + 10, storage)
    assert rec.stop_reason is None
    frames, raws = rec.take_frames(), rec.take_raw()
    assert len(frames) == len(raws) == capacity + 10
    assert rec.last_storage_report["late_frames"] == 10
    for i, frame in enumerate(frames):
        assert int(frame[0, 1]) == i


class SlowAllocator(fs.LocalBlockAllocator):
    """An allocation layer that takes ``delay`` seconds per block (stress test)."""

    def __init__(self, delay):
        super().__init__()
        self.delay = delay

    def allocate(self, nbytes):
        time.sleep(self.delay)
        return super().allocate(nbytes)


def run_paced(storage, frames, period):
    rec = ScanRecorder()
    rec.prepare(storage)
    rec.set_recording(True)
    for i in range(frames):
        tx = rec.begin(None, True)
        if tx is None:
            break
        binned, raw = frame_data(i)
        np.copyto(tx.binned_out, binned)
        rec.commit(tx, tx.binned_out[1:ROWS - 2], raw)
        time.sleep(period)
    return rec


def test_growth_keeps_ahead_of_the_writer_with_a_slow_allocator():
    plan = small_plan(seconds=0.4, budget_blocks=10)            # low water: 1 s = 50 frames
    storage = fs.prepare_storage(plan, allocator=SlowAllocator(0.05))
    rec = run_paced(storage, 120, 0.002)
    assert rec.stop_reason is None and rec.count() == 120
    frames = rec.take_frames()
    report = rec.last_storage_report
    assert sum(s["grown_blocks"] for s in report["streams"]) > 0
    assert report["recorder_us"]["count"] == 120
    del frames
    rec.take_raw()


def test_an_allocator_too_slow_for_the_scan_stops_it_strictly():
    plan = small_plan(seconds=0.2, budget_blocks=10)
    storage = fs.prepare_storage(plan, allocator=SlowAllocator(0.0))
    storage.record._allocator = storage.raw._allocator = SlowAllocator(1.5)   # growth never arrives in time
    rec = run_paced(storage, 200, 0.0)
    assert rec.stop_reason and "frame storage full" in rec.stop_reason
    rec.take_frames()
    rec.take_raw()
    storage._grower.join(10)       # the block it was still preparing is let go once it sees the close
    assert not storage._grower.is_alive()


# ── locking ───────────────────────────────────────────────────────────

def test_lock_required_fails_the_preparation_when_nothing_may_be_locked():
    with pytest.raises(fs.StorageError, match="lock required"):
        fs.prepare_storage(small_plan(lock_policy=fs.LOCK_REQUIRED, max_locked_bytes=0))


def test_lock_preferred_goes_on_and_says_why():
    storage = fs.prepare_storage(small_plan(lock_policy=fs.LOCK_PREFERRED, max_locked_bytes=0))
    assert storage.locks.failures and "lock budget" in storage.locks.failures[0]
    report = storage.close()
    assert report["lock_status"] == "not locked" and report["locked_bytes"] == 0


def test_lock_off_locks_nothing():
    storage = fs.prepare_storage(small_plan(lock_policy=fs.LOCK_OFF))
    assert storage.close()["lock_status"] == "off"


def test_preferred_locks_on_this_machine_when_the_budget_allows():
    storage = fs.prepare_storage(small_plan(lock_policy=fs.LOCK_PREFERRED))
    report = storage.close()
    if fs.locker().kind is None:
        pytest.skip(fs.locker().unavailable)
    assert report["lock_status"] in ("locked", "partly locked", "not locked")
    if report["lock_status"] == "locked":
        assert report["locked_bytes"] == report["reserved_bytes"]


# ── preparation ───────────────────────────────────────────────────────

def test_a_cancelled_preparation_lets_every_block_go():
    cancel = threading.Event()
    seen = []

    def progress(done, total):
        seen.append(done)
        cancel.set()                                            # Stop pressed after the first block

    with pytest.raises(fs.PreparationCancelled):
        fs.prepare_storage(small_plan(seconds=3.0), cancel=cancel, progress=progress)
    assert len(seen) == 1


def test_repeated_scans_leak_nothing():
    gc.collect()
    base = fs.REGISTRY.snapshot()["mapped_bytes"]
    for scan in range(30):
        storage = fs.prepare_storage(small_plan(seconds=0.3, budget_blocks=2))
        rec = record_preallocated(20, storage)
        frames, raws = rec.take_frames(), rec.take_raw()
        assert len(frames) == len(raws) == 20
        del frames, raws, rec, storage
    gc.collect()
    assert fs.REGISTRY.snapshot()["mapped_bytes"] == base


def test_storage_prepared_but_never_armed_is_closed_with_the_take():
    storage = fs.prepare_storage(small_plan())
    rec = ScanRecorder()
    rec.prepare(storage)
    rec.take_frames()                                           # the stage failed before arming
    assert storage.closed


# ── plan and capacity ────────────────────────────────────────────────

def test_the_plan_reserves_whole_blocks_with_a_margin():
    record, raw = layouts()
    plan = fs.make_plan(record, raw, 6.0, 121.6)
    assert plan.expected_frames == 730
    assert plan.reserve_frames == 730 + 122                     # max(10 %, 1 s)
    assert plan.record_frames_per_block == max(122, (64 << 20) // record.slot_bytes)
    assert plan.reserve_bytes % fs.PAGE == 0
    assert plan.reserve_bytes == sum(plan.blocks(s) * plan.block_bytes(s) for s in ("record", "raw"))


def test_capacity_counts_the_cube_and_growth_but_no_raw_copy():
    record, raw = layouts()
    plan = fs.make_plan(record, raw, 6.0, 121.6, block_mib=0.0)
    est = fs.estimate_memory(plan, available=10 ** 12, outstanding=0, gpu_pool=0)
    assert est.cube == plan.reserve_frames * record.frame_bytes
    assert est.growth == plan.block_bytes("record") + plan.block_bytes("raw")
    # the raw spectrogram is handed on as its frames (FrameSequence): nothing beyond its blocks
    assert est.total == plan.reserve_bytes + est.growth + est.cube + est.to_counts + est.temporary
    assert "raw stack" not in est.describe()
    assert fs.capacity_problem(est) is None
    fixed = est.growth + est.to_counts + est.temporary
    allowed = (fixed + est.total) // 2                          # more than the fixed part, less than the scan
    tight = fs.estimate_memory(plan, available=int(allowed / fs.MEMORY_SHARE), outstanding=0, gpu_pool=0)
    assert "not enough free memory" in fs.capacity_problem(tight)
    longest = fs.max_seconds(plan, tight)
    assert 0 < longest < 6.0
    shorter = fs.make_plan(record, raw, longest * 0.99, 121.6, block_mib=0.0)
    assert fs.capacity_problem(fs.estimate_memory(shorter, available=tight.available, outstanding=0, gpu_pool=0)) is None
    assert fs.with_budget(plan, est).budget_bytes >= plan.reserve_bytes


def test_a_float32_recording_counts_one_block_for_the_return_to_counts():
    record, raw = layouts(dtype="float32", keep_raw=False)
    plan = fs.make_plan(record, raw, 2.0, RATE)
    est = fs.estimate_memory(plan, available=10 ** 12, outstanding=0, gpu_pool=0)
    assert est.to_counts == plan.block_bytes("record")


# ── the engine, with a fake camera ───────────────────────────────────

def test_the_engine_records_into_prepared_storage(tmp_path):
    from modules.acquisition import AcquisitionEngine, AcquisitionSink
    from hsi_fakes import FakeCamera, H

    class Sink(AcquisitionSink):
        def __init__(self):
            self.frames, self.errors = [], []

        def frame(self, frame, fps, timestamp):
            self.frames.append(frame)

        def error(self, message):
            self.errors.append(message)

    camera = FakeCamera()
    config = SimpleNamespace(smile_map_folder=str(tmp_path), preprocessing_backend="cpu", m=.5, c=400., resolution=2)
    sink = Sink()
    eng = AcquisitionEngine(camera, config, sink=sink, profile=False)
    thread = threading.Thread(target=eng.run_until_stopped, daemon=True)
    thread.start()
    try:
        end = time.time() + 20
        while eng.recording_layout() is None and time.time() < end:
            time.sleep(0.01)
        layout = eng.recording_layout()
        assert layout is not None and layout["binned_shape"][0] == H
        record = fs.StreamLayout(layout["binned_shape"], "uint16", rows=layout["rows"])
        raw = fs.StreamLayout(layout["raw_shape"], layout["raw_dtype"])
        plan = fs.make_plan(record, raw, 1.0, 200.0, block_mib=0.0)
        plan = fs.replace(plan, budget_bytes=plan.reserve_bytes * 8)
        storage = fs.prepare_storage(plan)
        eng.prepare_recording(storage)
        eng.set_keep_spectrogram(True)
        eng.set_recording(True)
        assert eng.recorder.preallocated
        start = camera.index
        end = time.time() + 20
        while camera.index - start < 150 and time.time() < end:
            time.sleep(0.01)
        frames, raws = eng.take_recorded_frames(), eng.take_recorded_raw()
        report = eng.memory_report()
    finally:
        eng.request_stop()
        thread.join(5)
    assert not sink.errors
    assert len(frames) == len(raws) > 100
    values = [int(r[0, 0]) for r in raws]
    assert all(b - a == 1 for a, b in zip(values, values[1:]))  # none dropped, in order
    assert all(not f.flags.writeable for f in frames)
    assert report["storage"] == "preallocated" and report["late_frames"] == 0
    assert report["recorder_us"]["count"] == len(frames) or report["recorder_us"]["count"] >= len(frames)
    assert storage.closed
    del frames, raws


def test_process_binned_writes_into_the_slot_on_the_cpu():
    from modules.preprocessing import PreprocessingRuntime
    from modules.spectral_processing import LambdaBinner
    frame = (np.arange(8 * 40, dtype=np.uint16).reshape(8, 40) % 4000).astype(np.uint16)
    binner = LambdaBinner(m=1.0, c=400.0, step=4.0).fit(40)
    runtime = PreprocessingRuntime("cpu")
    plain, _, _ = runtime.process_binned(frame, None, binner)
    out = np.zeros_like(plain)
    binned, _, _ = runtime.process_binned(frame, None, binner, out=out)
    assert binned is out
    np.testing.assert_array_equal(out, plain)
    wrong = np.zeros((plain.shape[0] + 1, plain.shape[1]), np.uint16)
    other, _, _ = runtime.process_binned(frame, None, binner, out=wrong)
    assert other is not wrong and not wrong.any()


# ── review fixes ──────────────────────────────────────────────────────

def test_the_grower_never_shadows_thread_internals():
    """threading.Thread (Python <= 3.12) calls self._stop() inside join(): an attribute of that
    name made every preallocated take fail on the Orin's Python 3.10."""
    storage = fs.prepare_storage(small_plan())
    storage.start()
    grower = storage._grower
    own = set(vars(grower)) - set(vars(threading.Thread()))
    assert not own & set(dir(threading.Thread))
    report = storage.close()                                    # join() must work
    assert not grower.is_alive() and report["streams"][0]["blocks"] >= 1


def test_a_block_finished_after_close_is_let_go_by_the_grower_itself():
    storage = fs.prepare_storage(small_plan())
    store = storage.record
    storage.close()
    assert store.add_block() is False and store.capacity == 0  # closed: nothing published


def test_reclaim_counts_the_previous_scans_blocks_as_free():
    record, raw = layouts()
    plan = fs.make_plan(record, raw, 2.0, RATE, block_mib=0.0)
    tight = fs.estimate_memory(plan, available=10 << 20, outstanding=1 << 30, gpu_pool=0)
    assert fs.capacity_problem(tight)
    freed = fs.estimate_memory(plan, available=10 << 20, outstanding=1 << 30, gpu_pool=0, reclaim=True)
    assert freed.available == (10 << 20) + (1 << 30) and fs.capacity_problem(freed) is None


def test_the_budget_allows_the_growth_block_the_check_counted():
    record, raw = layouts()
    plan = fs.make_plan(record, raw, 60.0, 121.6, block_mib=0.0)
    probe = fs.estimate_memory(plan, available=10 ** 12, outstanding=0, gpu_pool=0)
    just = fs.estimate_memory(plan, available=int(probe.total / fs.MEMORY_SHARE) + 1, outstanding=0, gpu_pool=0)
    assert fs.capacity_problem(just) is None
    assert fs.with_budget(plan, just).budget_bytes >= plan.reserve_bytes + just.growth


def test_processing_time_is_reported_apart_from_the_recorder_and_by_growth():
    storage = fs.prepare_storage(small_plan())
    rec = ScanRecorder()
    rec.prepare(storage)
    rec.set_recording(True)
    for i in range(5):
        tx = rec.begin(None, False)
        binned, raw = frame_data(i)
        np.copyto(tx.binned_out, binned)
        rec.commit(tx, tx.binned_out[1:ROWS - 2], raw, processing_ns=2_000_000 + i)
    rec.take_frames()
    report = rec.last_storage_report
    assert report["processing_us"]["count"] == 5 and 2000 <= report["processing_us"]["p50"] <= 2001
    assert report["recorder_us"]["count"] == 5


def test_lock_limit_messages_use_readable_units():
    assert fs._gib(64 << 10) == "64 KiB" and fs._gib(8 << 20) == "8.0 MiB" and fs._gib(3 << 30) == "3.00 GiB"


def test_memory_figures_come_from_proc_without_psutil(monkeypatch):
    """The Orin has no psutil: the capacity check and the lock budget then read /proc."""
    from modules.acquisition import memory_guard
    fake = {"/proc/meminfo": "MemTotal:       32000000 kB\nMemAvailable:   20000000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
            "/proc/self/status": "Name: python\nVmRSS:    123456 kB\nVmLck: 0 kB\n"}
    monkeypatch.setitem(sys.modules, "psutil", None)            # import psutil -> ImportError
    monkeypatch.setattr(memory_guard, "LINUX", True)
    monkeypatch.setattr(memory_guard, "_read", lambda path: fake.get(path))
    assert memory_guard.available_bytes() == 20000000 * 1024
    assert memory_guard.total_bytes() == 32000000 * 1024
    assert memory_guard.rss_bytes() == 123456 * 1024
    record, raw = layouts()
    plan = fs.make_plan(record, raw, 1.0, RATE)                 # max_locked_bytes from MemTotal / 2
    assert plan.max_locked_bytes == 16000000 * 1024
