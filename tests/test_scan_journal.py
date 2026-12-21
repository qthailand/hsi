"""A scan recording on the publication journal (Phase 2A.4): ``scan_journal`` and its use in ``ScanRecorder``.

What is tested, with real ``SaturationRecord`` / ``RawCount`` objects of every form:

* the payload codec is exact (every dtype, every optional array, truncation refused);
* a journaled recording rebuilt from the journal and the blocks equals what ``take_*`` hands over, for counts
  with the keystone crop, for float32 factors, with and without Keep Spectrogram, trimmed by a window, after a
  strict stop, with late frames (best effort), with frames that do not fit, with a full arena;
* the same rebuilt from the manifest alone, through a second mapping of the blocks (what another process does),
  including blocks the grower added;
* a recorder in a spawned process read by this one, and killed while recording.

Dynamic and local-preallocated recordings have no journal: that path is the existing suites'.
"""
from __future__ import annotations

import gc
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from modules.acquisition import ScanRecorder
from modules.acquisition import frame_store as fs
from modules.acquisition import journal as jn
from modules.acquisition import scan_journal as sj
from modules.acquisition import shared_blocks as sbk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import recording_check as rc                                                # noqa: E402
from modules.saturation_mask.record import SaturationRecord              # noqa: E402


@pytest.fixture(autouse=True)
def no_leaks():
    gc.collect()
    before = fs.REGISTRY.snapshot()["mapped_bytes"]
    yield
    gc.collect()
    assert fs.REGISTRY.snapshot()["mapped_bytes"] == before


def config(**kw):
    kw.setdefault("verify", True)
    return sj.JournalConfig(**kw)


def prepared(frames=40, journal=True, allocator=None, **plan_kw):
    plan = rc.plan_for(frames, **plan_kw)
    return fs.prepare_storage(plan, allocator=allocator, journal=config() if journal is True else journal)


def recorder(storage, factors=None):
    rec = ScanRecorder()
    rec.prepare(storage)
    rec.set_recording(True, factors=factors)
    assert rec.preallocated
    return rec


# ══════════════════════════════════════════════════════════════
#  The payload codec
# ══════════════════════════════════════════════════════════════

@pytest.mark.parametrize("i", range(8))
def test_saturation_codec_is_exact(i):
    record = rc.saturation_for(i)
    if record is None:
        assert sj.encode_payload(None, None) is None
        return
    back = sj.decode_saturation(sj.encode_saturation(record))
    assert sj.records_equal(record, back)
    assert back.shape == record.shape and isinstance(back.shape, tuple)
    for name in ("near_index", "near_packed", "clipped_at", "near_count", "clipped_count"):
        a, b = getattr(record, name), getattr(back, name)
        assert (a is None) == (b is None)
        if a is not None:
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
    assert back.level == record.level and type(back.level) is int
    assert back.raw_clipped_fraction == record.raw_clipped_fraction and back.policy == record.policy


def test_codec_keeps_float_bits_and_dtypes():
    base = rc.saturation_for(2)
    odd = SaturationRecord((3, 4), None, base.near_packed, base.clipped_at, base.near_count.astype(np.uint8),
                              base.clipped_count.astype(np.uint16), float("nan"), -0.0, 5, 1e-300, "ที่นี่")
    back = sj.decode_saturation(sj.encode_saturation(odd))
    assert np.isnan(back.raw_clipped_fraction) and np.signbit(back.raw_near_fraction)
    assert back.near_ratio == 1e-300 and back.policy == "ที่นี่"
    assert back.near_count.dtype == np.uint8 and back.clipped_count.dtype == np.uint16


def test_payload_carries_a_profile_id_with_or_without_a_record():
    record = rc.saturation_for(2)
    for sat, profile in ((record, "p@1"), (None, "p@1"), (record, None)):
        data = sj.encode_payload(sat, profile)
        got, new = sj.decode_payload(data)
        assert new == profile and sj.records_equal(got, sat)
        assert sj.decode_payload(data, saturation=False)[0] is None
    assert sj.decode_payload(b"") == (None, None)


def test_truncated_or_foreign_payload_is_refused():
    data = sj.encode_saturation(rc.saturation_for(2))
    with pytest.raises((ValueError, struct.error)):
        sj.decode_saturation(data[:-3])
    with pytest.raises(ValueError):
        sj.decode_saturation(bytes([99]) + data[1:])


def test_a_record_with_an_array_the_codec_has_no_dtype_for_is_dropped_not_fatal():
    record = rc.saturation_for(2)
    record = SaturationRecord(record.shape, None, record.near_packed, record.clipped_at,
                                 record.near_count.astype(np.float16), record.clipped_count,
                                 record.raw_clipped_fraction, record.raw_near_fraction, record.level)
    storage = prepared()
    rec = recorder(storage)
    tx = rec.begin(1, True)
    np.copyto(tx.binned_out, rc.frame_data(0)[0])
    assert rec.commit(tx, tx.binned_out[1:-2], rc.frame_data(0)[1], saturation=record, stamp=1)
    assert storage.journal.sat_dropped == 1
    assert rec.take_frames() and storage.journal.summary()["error"] is not None


# ══════════════════════════════════════════════════════════════
#  A journaled recording equals the lists
# ══════════════════════════════════════════════════════════════

def take_everything(rec):
    frames = rec.take_frames()
    return frames, rec.take_raw(), rec.take_saturation(), rec.take_raw_counts()


@pytest.mark.parametrize("keep_raw", [True, False])
def test_counts_recording_rebuilds_from_the_journal(keep_raw):
    storage = prepared(60, keep_raw=keep_raw)
    rec = recorder(storage)
    assert rc.drive(rec, 0, 60, keep_raw) == 60
    reader = sj.RecordingReader.from_storage(storage)
    assert reader.poll().committed == 60
    assert rc.check_rows(reader, 0, 60, keep_raw) == []
    frames, raws, sats, counts = take_everything(rec)               # verify=True: parity is checked here too
    assert len(frames) == 60 and len(raws) == (60 if keep_raw else 0)
    assert all(sj.records_equal(sat, rc.saturation_for(i)) for i, sat in enumerate(sats))
    assert counts == [rc.raw_count_for(i) for i in range(60)]
    assert reader.poll().writer == "finished"                       # sealed by take_frames
    assert rec.last_storage_report["journal"]["state"] == "sealed"
    assert rec.last_storage_report["journal"]["sat_dropped"] == 0
    del reader


def test_reflectance_recording_rebuilds_from_the_journal():
    factors = np.linspace(0.5, 2.0, rc.ROWS * rc.BANDS, dtype=np.float32).reshape(rc.ROWS, rc.BANDS)
    record = fs.StreamLayout((rc.ROWS, rc.BANDS), "float32")
    plan = fs.make_plan(record, None, 0.5, 100.0, block_mib=0.0)
    plan = fs.replace(plan, budget_bytes=plan.reserve_bytes)
    storage = fs.prepare_storage(plan, journal=config())
    rec = recorder(storage, factors=factors)
    raw = np.zeros((rc.ROWS, rc.PIXELS), np.uint16)
    for i in range(30):
        tx = rec.begin(i + 1, False)
        np.copyto(tx.binned_out if tx.binned_out is not None else tx.record, rc.frame_data(i)[0])
        assert rec.commit(tx, rc.frame_data(i)[0], raw, saturation=rc.saturation_for(i), stamp=i + 1)
    reader = sj.RecordingReader.from_storage(storage)
    reader.poll()
    for i in (0, 7, 29):
        want = rc.frame_data(i)[0].astype(np.float32) * factors
        got = reader.frame(i)
        assert got.dtype == np.float32 and got.shape == want.shape and np.array_equal(got, want)
    frames = rec.take_frames()                                      # parity inside
    assert len(frames) == 30 and frames[3].dtype == np.float32


def test_trimming_the_window_does_not_change_the_journal():
    storage = prepared(40)
    rec = recorder(storage)
    rc.drive(rec, 1, 41)                                            # stamps 1_000_000 + i * 8_064_516
    reader = sj.RecordingReader.from_storage(storage)
    reader.poll()
    window = (rc.stamp_for(10), rc.stamp_for(30))
    frames = rec.take_frames(window)
    assert rec.last_trim == (9, 10) and len(frames) == 21
    kept = list(range(10, 31))
    rows = reader.kept_rows(rec.last_storage_report["journal"]["kept"], window)
    assert rows == [i - 1 for i in kept]                            # the reader applies the same window by stamp
    sats = rec.take_saturation()
    assert [sj.records_equal(s, rc.saturation_for(i)) for s, i in zip(sats, kept)] == [True] * 21
    for frame, i in zip(frames, kept):                              # the kept frames are the journal's rows i - 1
        row = i - 1
        assert np.array_equal(frame, reader.frame(row)) and np.array_equal(frame, rc.frame_data(i)[0][1:-2])
    assert reader.metas(0, 40)[0].stamp == rc.stamp_for(1)          # all 40 rows are still there, untrimmed


def test_strict_stop_keeps_the_rows_of_the_frames_it_recorded():
    storage = prepared(40, rate=50.0)
    rec = recorder(storage)
    published = rc.drive(rec, 0, 400)
    assert rec.stop_reason and "frame storage full" in rec.stop_reason
    reader = sj.RecordingReader.from_storage(storage)
    assert reader.poll().committed == published < 400
    assert rc.check_rows(reader, 0, published) == []
    assert len(rec.take_frames()) == published


def test_best_effort_late_frames_are_marked_and_have_no_slot():
    storage = prepared(20, rate=50.0, slot_policy=fs.SLOT_BEST_EFFORT)
    rec = recorder(storage)
    published = rc.drive(rec, 0, 200)
    assert published == 200
    reader = sj.RecordingReader.from_storage(storage)
    view = reader.poll()
    assert view.committed == 200
    flags = reader.reader.column("flags", 0, 200)
    late = (flags & jn.F_LATE) != 0
    assert late.any() and not late[0] and late[-1]
    first_late = int(np.argmax(late))
    assert reader.frame(first_late) is None and reader.raw_frame(first_late) is None
    assert reader.frame(first_late - 1) is not None
    assert (reader.reader.column("rec_slot", 0, 200)[late] == jn.NONE).all()
    frames = rec.take_frames()                                      # verify_parity accepts the late rows
    assert len(frames) == 200 and rec.last_storage_report["late_frames"] == int(late.sum())


def test_only_the_raw_slot_missing_keeps_the_binned_frame_in_its_slot():
    storage = prepared(20, rate=50.0, slot_policy=fs.SLOT_BEST_EFFORT)
    storage.raw._arrays = storage.raw._arrays[:1]                    # the raw store runs out first
    rec = recorder(storage)
    rc.drive(rec, 0, 80)
    reader = sj.RecordingReader.from_storage(storage)
    reader.poll()
    rows = reader.reader.read(0, 80)
    late = (rows[:, reader._c["flags"]] & jn.F_LATE) != 0
    raw_slot = rows[:, reader._c["raw_slot"]]
    first = int(np.argmax(late))
    assert late.any() and 0 < first < 80 and storage.raw._next == 50
    assert reader.frame(first) is not None and np.array_equal(reader.frame(first), rc.frame_data(first)[0][1:-2])
    assert raw_slot[first] == -1 and reader.raw_frame(first) is None  # kept, but only on the heap
    assert len(rec.take_frames()) == 80


def test_a_frame_that_does_not_fit_its_slot_is_marked():
    storage = prepared(30)
    rec = recorder(storage)
    odd = np.zeros((4, rc.BANDS), np.uint16)                        # not the slot's rows
    tx = rec.begin(5, False)
    assert rec.commit(tx, odd, rc.frame_data(0)[1], stamp=5)
    rc.drive(rec, 1, 4)
    reader = sj.RecordingReader.from_storage(storage)
    reader.poll()
    assert reader.metas(0, 1)[0].flags & jn.F_FRAME_OFF_SLOT and reader.frame(0) is None
    assert reader.frame(1) is not None
    frames = rec.take_frames()
    assert frames[0].shape == (4, rc.BANDS)


def test_a_full_arena_drops_the_saturation_record_and_says_so():
    storage = prepared(40, journal=config(arena_bytes=1024))
    rec = recorder(storage)
    rc.drive(rec, 0, 40)
    summary = storage.journal.summary()
    assert summary["sat_dropped"] > 0 and summary["rows"] == 40 and summary["error"]
    reader = sj.RecordingReader.from_storage(storage)
    reader.poll()
    metas = reader.metas(0, 40)
    dropped = [m for m in metas if m.flags & jn.F_SAT_DROPPED]
    assert len(dropped) == summary["sat_dropped"]
    for i, m in enumerate(metas):
        if not m.flags & jn.F_SAT_DROPPED:
            assert sj.records_equal(m.saturation, rc.saturation_for(i))
        else:
            assert m.saturation is None                              # reads as not checked, never as clean
    assert all(f.dtype == np.uint16 for f in rec.take_frames())


def _parity_args(rec):
    with rec._lock:
        return dict(frames=list(rec._frames), raw=list(rec._raw), stamps=list(rec._stamps),
                    host_stamps=list(rec._host_stamps), frame_ids=list(rec._frame_ids),
                    saturation=list(rec._saturation), raw_counts=list(rec._raw_counts), op_ns=list(rec._op_ns),
                    op_growing=list(rec._op_growing), proc_ns=list(rec._proc_ns),
                    proc_growing=list(rec._proc_growing))


def test_the_parity_check_catches_every_kind_of_difference():
    storage = prepared(20, journal=config(verify=False))
    rec = recorder(storage)
    rc.drive(rec, 1, 11)
    good = _parity_args(rec)
    sj.verify_parity(storage, **good)                               # the recorder's own lists pass
    copies = [f.copy() for f in good["frames"]]                     # the lists' frames are views of the slots
    copies[3][2, 1] ^= 0x55                                         # themselves: tamper with copies
    with pytest.raises(AssertionError, match="frame differs"):
        sj.verify_parity(storage, **dict(good, frames=copies))
    raws = [f.copy() for f in good["raw"]]
    raws[2][0, 0] ^= 1
    with pytest.raises(AssertionError, match="raw frame differs"):
        sj.verify_parity(storage, **dict(good, raw=raws))
    swapped = list(good["frames"])
    swapped[4], swapped[5] = swapped[5], swapped[4]                 # right content, wrong place
    with pytest.raises(AssertionError, match="frame differs"):
        sj.verify_parity(storage, **dict(good, frames=swapped))
    for key, edit in (("stamps", lambda v: v[:4] + [123] + v[5:]), ("frame_ids", lambda v: v[:2] + [7] + v[3:]),
                      ("op_ns", lambda v: v[:6] + [v[6] + 1] + v[7:]), ("saturation", lambda v: v[:5] + [None] + v[6:]),
                      ("raw_counts", lambda v: v[:7] + [rc.RawCount(1, 1, 1, 1)] + v[8:]),
                      ("host_stamps", lambda v: v[:3] + [1] + v[4:]), ("proc_ns", lambda v: v[:1] + [v[1] + 1] + v[2:])):
        with pytest.raises(AssertionError):
            sj.verify_parity(storage, **dict(good, **{key: edit(good[key])}))
    with pytest.raises(AssertionError, match="stamps for"):
        sj.verify_parity(storage, **dict(good, stamps=good["stamps"][:-1]))
    rec.take_frames()


def test_rows_past_the_kept_count_are_not_part_of_the_recording():
    storage = prepared(20)
    rec = recorder(storage)
    rc.drive(rec, 0, 8)
    reader = sj.RecordingReader.from_storage(storage)
    assert reader.kept_rows(5) == [0, 1, 2, 3, 4] and reader.kept_rows(99) == list(range(8))
    rec.take_frames()


def test_a_full_journal_degrades_instead_of_stopping_the_recording(monkeypatch):
    """Only a best-effort recording can get there (late frames are heap arrays beyond the budget): the scan goes
    on exactly as without a journal, the journal stops at its last row and says so."""
    monkeypatch.setattr(sj, "journal_capacity", lambda plan, slack=0: 7)
    storage = prepared(40)
    rec = recorder(storage)
    assert rc.drive(rec, 0, 40) == 40 and rec.stop_reason is None
    reader = sj.RecordingReader.from_storage(storage)
    assert reader.poll().committed == 7 and rc.check_rows(reader, 0, 7) == []
    assert len(rec.take_frames()) == 40                              # parity: 7 rows + 33 overflowed
    summary = rec.last_storage_report["journal"]
    assert summary["rows"] == 7 and summary["overflow"] == 33 and summary["kept"] == 40
    assert reader.kept_rows(summary["kept"]) == list(range(7))       # the reader can see it is incomplete


def test_capacity_counts_only_the_record_share_of_the_budget():
    with_raw, without = rc.plan_for(200, keep_raw=True, budget_blocks=2), rc.plan_for(200, keep_raw=False, budget_blocks=2)
    assert sj.journal_capacity(with_raw, 0) <= sj.journal_capacity(without, 0) + with_raw.record_frames_per_block * 2
    assert sj.journal_capacity(with_raw, 0) >= with_raw.reserve_frames


def test_a_stand_in_saturation_does_not_lose_a_real_profile_id():
    storage = prepared(20)
    rec = recorder(storage)
    for i in (1, 2, 3):
        tx = rec.begin(i, False)
        np.copyto(tx.binned_out, rc.frame_data(i)[0])
        count = rc.RawCount(i, 2 * i, 4000, 9, f"profile_{i % 2}")
        assert rec.commit(tx, tx.binned_out[1:-2], rc.frame_data(i)[1], saturation=("stand-in", i),
                          raw_count=count, stamp=i)
    reader = sj.RecordingReader.from_storage(storage)
    reader.poll()
    metas = reader.metas(0, 3)
    assert [m.raw_count.profile_id for m in metas] == ["profile_1", "profile_0", "profile_1"]
    assert all(m.flags & jn.F_SAT_DROPPED and m.saturation is None for m in metas)
    rec.take_frames()


def test_a_failed_profile_read_is_retried_without_duplicating_ids(monkeypatch):
    storage = prepared(20)
    rec = recorder(storage)
    rc.drive(rec, 1, 12)
    reader = sj.RecordingReader.from_storage(storage)
    reader.poll()
    real, calls = reader.reader.payload_of, []

    def flaky(row, verify=True):
        calls.append(row)
        if len(calls) == 3:
            raise jn.JournalCorrupt("injected")
        return real(row, verify)

    monkeypatch.setattr(reader.reader, "payload_of", flaky)
    with pytest.raises(jn.JournalCorrupt):
        reader.metas(0, 11)
    monkeypatch.undo()
    assert [m.raw_count for m in reader.metas(0, 11)] == [rc.raw_count_for(i) for i in range(1, 12)]
    rec.take_frames()


def test_take_frames_closes_the_storage_even_when_the_parity_check_fails(monkeypatch):
    storage = prepared(20)
    rec = recorder(storage)
    rc.drive(rec, 0, 5)

    def broken(*a, **k):
        raise AssertionError("injected parity failure")

    monkeypatch.setattr(sj, "verify_parity", broken)
    with pytest.raises(AssertionError, match="injected"):
        rec.take_frames()
    assert storage.closed and storage.journal.summary()["state"] == "sealed"


def test_the_manifest_of_a_closed_recording_does_not_fail():
    storage = prepared(20, allocator=shared_allocator())
    handle = storage.manifest()["journal"]
    storage.close()
    after = storage.manifest()
    assert after["journal"] == handle and after["record"]["blocks"] == []


def test_the_journal_is_sealed_at_take_and_refuses_a_late_commit():
    storage = prepared(20)
    rec = recorder(storage)
    rc.drive(rec, 0, 5)
    journal = storage.journal
    rec.take_frames()
    assert journal.summary()["state"] == "sealed" and journal.writer is None
    with pytest.raises(jn.JournalClosed):
        journal.record(stamp=1, host_ns=1, frame_id=1, op_ns=1, proc_ns=None, flags=0, rec_slot=0, raw_slot=None,
                       saturation=None, raw_count=None)


def test_arming_again_makes_a_new_journal_and_closes_the_old_one():
    first = prepared(20)
    rec = recorder(first)
    rc.drive(rec, 0, 3)
    second = prepared(20)
    rec.prepare(second)
    rec.set_recording(False)
    rec.set_recording(True)                                         # the first, never taken, is closed
    assert first.closed and first.journal.summary()["state"] == "aborted"
    assert rc.drive(rec, 0, 4) == 4
    rec.take_frames()


def test_closing_without_taking_aborts_the_journal():
    storage = prepared(20)
    rec = recorder(storage)
    rc.drive(rec, 0, 3)
    reader = sj.RecordingReader.from_storage(storage)
    storage.close()
    assert storage.journal.summary()["state"] == "aborted" and storage.journal.summary()["rows"] == 3
    del reader
    rec.take_frames()


def test_without_a_journal_nothing_changes():
    storage = prepared(20, journal=None)
    assert storage.journal is None and storage.manifest()["journal"] is None
    rec = recorder(storage)
    assert rc.drive(rec, 0, 20) == 20
    assert len(rec.take_frames()) == 20 and "journal" in rec.last_storage_report
    assert rec.last_storage_report["journal"] is None


# ══════════════════════════════════════════════════════════════
#  Another mapping of the same recording (what another process does)
# ══════════════════════════════════════════════════════════════

def drive_growing(rec, storage, start, stop):
    """Frame by frame at a pace the grower can follow: wait for a free slot while it adds a block (a strict
    recording stops when it finds none, which is what these tests must not depend on)."""
    published = 0
    for i in range(start, stop):
        deadline = time.monotonic() + 10
        stores = [s for s in (storage.record, storage.raw) if s is not None]
        while (any(s.free < 3 and not s.exhausted for s in stores) and time.monotonic() < deadline):
            time.sleep(0.002)
        published += rc.drive(rec, i, i + 1)
    return published


def shared_allocator(registry=None):
    return sbk.SharedBlockAllocator(registry=registry or fs.BlockRegistry(), readers=0)


@pytest.mark.parametrize("grow", [False, True])
def test_a_reader_attached_from_the_manifest_sees_the_same_recording(grow):
    allocator = shared_allocator()
    frames = 40
    storage = prepared(frames, allocator=allocator, rate=50.0, budget_blocks=3 if grow else 0)
    rec = recorder(storage)
    manifest0 = storage.manifest()
    lock = storage.journal.lock
    reader = sj.RecordingReader.attach(manifest0, lock, registry=fs.BlockRegistry())
    total = 90 if grow else frames
    published = 0
    for start in range(0, total, 10):
        published += drive_growing(rec, storage, start, min(start + 10, total))
        reader.update(storage.manifest())
        view = reader.poll()
        assert rc.check_rows(reader, 0, view.committed) == []
    assert published == view.committed == total and rec.stop_reason is None
    reader.update(storage.manifest())                                # the grower may have added one since
    if grow:
        assert len(storage.manifest()["record"]["blocks"]) > len(manifest0["record"]["blocks"])
        assert reader.record.attached == len(storage.manifest()["record"]["blocks"])
    assert len(rec.take_frames()) == published
    view = reader.poll()
    assert view.writer == "finished" and view.state == "sealed"
    reader.reader.block.release()
    del reader


def test_an_in_process_reader_follows_the_grower():
    storage = prepared(40, rate=50.0, budget_blocks=3)
    rec = recorder(storage)
    reader = sj.RecordingReader.from_storage(storage)
    before = reader.record.attached
    published = drive_growing(rec, storage, 0, 120)
    assert reader.record.attached == before
    reader.update()
    assert reader.record.attached > before
    view = reader.poll()
    assert view.committed == published == 120 and rc.check_rows(reader, 0, published) == []
    rec.take_frames()


def test_reader_arrays_are_read_only_and_cannot_change_the_recording():
    storage = prepared(20, allocator=shared_allocator())
    rec = recorder(storage)
    rc.drive(rec, 0, 5)
    reader = sj.RecordingReader.attach(storage.manifest(), storage.journal.lock, registry=fs.BlockRegistry())
    reader.poll()
    frame = reader.frame(2)
    with pytest.raises(ValueError):
        frame[0, 0] = 1
    with pytest.raises(ValueError):
        reader.record.arrays[0][0, 0, 0] = 1
    assert reader.reader.block.role == "reader"
    rec.take_frames()
    reader.reader.block.release()
    del reader, frame


def test_manifest_is_small_and_json_clean():
    import json
    storage = prepared(20, allocator=shared_allocator())
    text = json.dumps(storage.manifest())
    assert len(text) < 4000 and json.loads(text)["version"] == sj.MANIFEST_VERSION
    storage.close()


def test_attach_refuses_a_manifest_without_a_journal():
    storage = prepared(20, journal=None)
    with pytest.raises(ValueError):
        sj.RecordingReader.attach(storage.manifest(), None)
    storage.close()


def test_concurrent_reader_thread_sees_only_complete_rows():
    storage = prepared(300, rate=300.0)
    rec = recorder(storage)
    reader = sj.RecordingReader.from_storage(storage)
    errors, stop = [], threading.Event()

    def read():
        checked = 0
        while not stop.is_set() or checked < 300:
            view = reader.poll()
            if view.committed > checked:
                errors.extend(rc.check_rows(reader, checked, view.committed))
                checked = view.committed
            elif view.writer == "finished":
                break
            time.sleep(0.0002)

    thread = threading.Thread(target=read)
    thread.start()
    rc.drive(rec, 0, 300)
    stop.set()
    rec.take_frames()
    thread.join(10)
    assert not thread.is_alive() and errors == []


# ══════════════════════════════════════════════════════════════
#  A recorder in another process
# ══════════════════════════════════════════════════════════════

def test_recorder_process_read_by_another_process():
    result = rc.run(frames=300, rate_hz=400.0)
    assert result["errors"] == [] and result["checked"] == 300
    assert result["done"]["journal"]["state"] == "sealed"


def test_recorder_process_without_keep_spectrogram():
    result = rc.run(frames=200, keep_raw=False)
    assert result["errors"] == [] and result["checked"] == 200


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_killed_recorder_leaves_every_published_row_exact(seed):
    result = rc.run(frames=4000, kill_at=500, kill_jitter_s=0.004, seed=seed)
    assert result["killed"] and result["errors"] == []
    assert result["writer"] == "dead" and 500 <= result["checked"] < 4000
