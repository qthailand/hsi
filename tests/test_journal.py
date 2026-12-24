"""Publication journal (Phase 2A.3): transactional publication, integrity, recovery, fault injection.

Three layers, all against the real code:

* in-process: format, protocol, errors, and every state a crash can leave behind (made by writing
  the block directly), for a process-local block and for both shared-memory backends;
* ``spawn``-ed writer and reader processes (``tools/journal_stress.py``): every published row,
  payload and frame is compared with a deterministic function of its index, so a reader that saw a
  row before its data - what weak memory ordering would produce - fails;
* fault injection in the writer's protocol (killed at every named point, killed at random
  instants, hung while holding the lock) and in the reader (killed holding the lock).

Memory-ordering failures cannot appear on x86: the aarch64 evidence is the same stress and litmus
runs on the Orin (``docs/phase2_architecture.md`` section 8.1).
"""
from __future__ import annotations

import itertools
import logging
import os
import random
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from modules.acquisition import frame_store as fs
from modules.acquisition import journal as jn
from modules.acquisition import shared_blocks as sbk
from modules.acquisition import shm_backend as sb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import journal_stress as js                                           # noqa: E402

KINDS = ["local", "shared_memory", "mmap"]
BACKENDS = ["shared_memory", "mmap"]
SCHEMA = jn.JournalSchema()
NU = SCHEMA.nuser
_N = itertools.count()
STRESS_N = int(os.environ.get("JOURNAL_STRESS_N", "20000"))


def vals(i):
    return [i * 7 + k for k in range(NU)]


_LIVE: list = []


@pytest.fixture(autouse=True)
def _remove_shared_names():
    """Shared names (Linux) outlive a test that never released its blocks: remove them."""
    yield
    while _LIVE:
        allocator = _LIVE.pop()
        if hasattr(allocator, "unlink_all"):
            allocator.unlink_all()


class Rig:
    """A writer and a reader over one journal, in this process, on a block kind."""

    def __init__(self, kind="local", capacity=64, arena=4096, lock=None, schema=SCHEMA, readers_alive=None,
                 **writer_kwargs):
        self.lock = lock or jn.PublicationLock()
        registry = fs.BlockRegistry()
        if kind == "local":
            self.allocator = fs.LocalBlockAllocator(registry)
        else:
            self.allocator = sbk.SharedBlockAllocator(registry=registry, backend=kind, readers=0,
                                                      session=f"jt{os.getpid()}x{next(_N)}")
        _LIVE.append(self.allocator)
        self.writer = jn.create_journal(self.allocator, schema, capacity, arena, self.lock, **writer_kwargs)
        block = self.writer.block
        # the reader of a shared journal maps it read-only, as the GUI process would
        self.reader_block = block if kind == "local" else self.allocator.attach(block.handle, fs.BlockRegistry())
        self.alive = [True] if readers_alive is None else readers_alive
        self.reader = jn.JournalReader(self.reader_block, self.lock, lock_timeout=0.02, stale_after=0.05,
                                       alive=lambda pid, start: self.alive[0])

    @property
    def h(self):
        return self.writer._h


@pytest.fixture(params=KINDS)
def rig(request):
    return Rig(request.param)


# ═══════════════════════════════════════════════════════════════════════════
#  Checks
# ═══════════════════════════════════════════════════════════════════════════

def test_a_row_of_zeros_never_validates():
    zeros = np.zeros((4, SCHEMA.ncols - 1), dtype=np.int64)
    assert (jn.row_checks(zeros, 1) != 0).all(), "unwritten memory must not pass for a row"
    assert (jn.row_checks(zeros, 1) != jn.row_checks(zeros, 2)).all(), "the generation is part of the check"


def test_every_column_and_the_ordinal_change_the_check():
    base = np.arange(SCHEMA.ncols - 1, dtype=np.int64)[None, :] + 1000
    reference = int(jn.row_checks(base, 1)[0])
    for column in range(base.shape[1]):
        for delta in (1, 1 << 40, -5):
            changed = base.copy()
            changed[0, column] += delta
            assert int(jn.row_checks(changed, 1)[0]) != reference, f"column {column} +{delta} not detected"
    swapped = base.copy()
    swapped[0, 0], swapped[0, 1] = swapped[0, 1], swapped[0, 0]
    assert int(jn.row_checks(swapped, 1)[0]) != reference, "swapped columns not detected"


def test_check_of_one_row_equals_the_vector_check():
    rng = np.random.default_rng(3)
    matrix = rng.integers(-2 ** 62, 2 ** 62, size=(50, SCHEMA.ncols - 1), dtype=np.int64)
    many = jn.row_checks(matrix, 7)
    for k in (0, 17, 49):
        assert int(jn.row_checks(matrix[k:k + 1], 7)[0]) == int(many[k])


def test_the_commit_record_check_covers_every_word():
    reference = jn.commit_check(5, 100, 9, jn.STATE_OPEN, 1)
    for k in range(5):
        words = [5, 100, 9, 1, 1]
        words[k] += 1
        assert jn.commit_check(*words) != reference


# ═══════════════════════════════════════════════════════════════════════════
#  Format and basic protocol
# ═══════════════════════════════════════════════════════════════════════════

def test_reader_reads_the_schema_from_the_block():
    schema = jn.JournalSchema(["alpha", "beta"])
    rig = Rig("local", schema=schema)
    assert rig.reader.schema.names == ("alpha", "beta")
    rig.writer.append({"alpha": 1})
    view = rig.reader.poll()
    assert view.committed == 1
    row = rig.reader.read(0, 1)[0]
    assert row[0] == 1 and row[1] == jn.NONE, "a column missing from the mapping is None"


@pytest.mark.parametrize("damage", ["zero", "magic", "header_word", "version", "schema", "small"])
def test_a_block_that_is_not_a_journal_is_refused(damage):
    rig = Rig("local")
    words = rig.writer._words
    block = rig.writer.block
    if damage == "zero":
        block = fs.LocalBlockAllocator(fs.BlockRegistry()).allocate(1 << 16)
    elif damage == "magic":
        words[jn.H_MAGIC] ^= 1
    elif damage == "header_word":
        words[jn.H_CAPACITY] += 1                    # a static field the check covers
    elif damage == "version":
        words[jn.H_VERSION] = 99
    elif damage == "schema":
        words[jn.HEADER_WORDS] ^= 0x20202020
    elif damage == "small":
        block = fs.LocalBlockAllocator(fs.BlockRegistry()).allocate(512)
    with pytest.raises(jn.JournalCorrupt):
        jn.JournalReader(block, rig.lock)
    assert not jn.recover(block).ok


def test_rows_are_invisible_until_published_and_never_readable_beyond(rig):
    for i in range(3):
        rig.writer.stage(vals(i))
    assert rig.writer.staged == 3 and rig.writer.published == 0
    view = rig.reader.poll()
    assert view.committed == 0 and rig.reader.readable == 0
    with pytest.raises(IndexError):
        rig.reader.read(0, 1)
    assert rig.writer.publish()
    assert rig.reader.poll().committed == 3
    assert rig.reader.read(0, 3).shape == (3, SCHEMA.ncols)
    with pytest.raises(IndexError):
        rig.reader.read(0, 4)
    with pytest.raises(IndexError):
        rig.reader.payload_of(3)


def test_values_none_dict_and_payload_roundtrip(rig):
    sizes = [0, 1, 7, 8, 9, 100, 1000]
    for i, size in enumerate(sizes):
        values = vals(i)
        values[2] = None
        rig.writer.append(values, bytes((i + k) & 255 for k in range(size)))
    view = rig.reader.poll()
    assert view.committed == len(sizes)
    rows = rig.reader.read(0, len(sizes))
    for i, size in enumerate(sizes):
        assert rows[i, 2] == jn.NONE and rows[i, 0] == vals(i)[0]
        assert rows[i, SCHEMA.c_row] == i
        assert rig.reader.payload_of(i) == bytes((i + k) & 255 for k in range(size))
        if size:
            assert rows[i, SCHEMA.c_off] % 8 == 0, "payloads are aligned"
    assert rig.reader.column("camera_ns", 0, 3).tolist() == [vals(i)[0] for i in range(3)]
    rig.writer.append({"frame_id": 42, "camera_ns": None})
    rig.reader.poll()
    last = rig.reader.read(len(sizes), len(sizes) + 1)[0]
    assert last[SCHEMA.index["frame_id"]] == 42 and last[0] == jn.NONE


def test_wrong_number_of_values_or_unknown_column_is_an_error_before_anything_is_written(rig):
    with pytest.raises(ValueError):
        rig.writer.stage([1, 2, 3])
    with pytest.raises(KeyError):
        rig.writer.stage({"nope": 1})
    assert rig.writer.staged == 0 and rig.reader.poll().committed == 0


def test_batched_publication_commits_all_staged_rows_at_once(rig):
    for i in range(12):
        rig.writer.stage(vals(i))
        if (i + 1) % 5 == 0:
            rig.writer.publish()
            assert rig.reader.poll().committed == i + 1
    assert rig.reader.poll().committed == 10 and rig.writer.unpublished == 2
    rig.writer.publish()
    assert rig.reader.poll().committed == 12 and rig.reader.read(0, 12).shape[0] == 12


def test_full_journal_and_full_arena_change_nothing(rig):
    small = Rig("local", capacity=3, arena=64)
    for i in range(3):
        small.writer.append(vals(i))
    with pytest.raises(jn.JournalFull):
        small.writer.stage(vals(3))
    assert small.writer.staged == 3
    arena = Rig("local", capacity=10, arena=64)
    arena.writer.append(vals(0), b"x" * 60)
    top = arena.writer._arena_top
    with pytest.raises(jn.ArenaFull):
        arena.writer.stage(vals(1), b"y" * 10)
    assert arena.writer.staged == 1 and arena.writer._arena_top == top
    arena.writer.append(vals(1))                                   # a row without payload still fits
    assert arena.reader.poll().committed == 2


def test_seal_publishes_everything_and_closes(rig):
    for i in range(4):
        rig.writer.stage(vals(i))
    assert rig.writer.seal()
    view = rig.reader.poll()
    assert (view.committed, view.state, view.writer) == (4, "sealed", "finished")
    for call in (lambda: rig.writer.stage(vals(9)), lambda: rig.writer.append(vals(9))):
        with pytest.raises(jn.JournalClosed):
            call()
    assert rig.writer.seal()                                       # idempotent


def test_abort_keeps_what_was_published_and_drops_the_rest(rig):
    for i in range(5):
        rig.writer.append(vals(i))
    rig.writer.stage(vals(5))                                      # complete, never published
    assert rig.writer.abort(reason=3)
    view = rig.reader.poll()
    assert (view.committed, view.state, view.writer) == (5, "aborted", "finished")
    assert int(rig.h[jn.H_REASON]) == 3
    with pytest.raises(jn.JournalClosed):
        rig.writer.stage(vals(6))
    assert rig.writer.seal() is False and rig.writer.state == "aborted", "an aborted journal is never sealed"
    assert rig.reader.poll().state == "aborted"
    with pytest.raises(jn.JournalClosed):
        rig.writer.publish()                                       # the staged row cannot be published any more


def test_a_shared_journal_is_read_only_for_the_reader():
    rig = Rig("shared_memory")
    assert not rig.reader.rows.flags.writeable and not rig.reader._h.flags.writeable
    with pytest.raises(ValueError):
        rig.reader._h[jn.H_COMMITTED] = 99
    rig.writer.append(vals(0))
    view = rig.reader.read(0, 0) if rig.reader.poll().committed else None
    assert view is not None and not view.flags.writeable


def test_heartbeat_ages_and_a_publication_refreshes_it(rig):
    time.sleep(0.03)
    old = rig.reader.poll().heartbeat_age_s
    assert old >= 0.02
    rig.writer.heartbeat()
    assert rig.reader.poll().heartbeat_age_s < old, "relative, not an absolute bound: a loaded machine passes"
    time.sleep(0.03)
    old = rig.reader.poll().heartbeat_age_s
    rig.writer.append(vals(0))
    assert rig.reader.poll().heartbeat_age_s < old
    time.sleep(0.03)
    old = rig.reader.poll().heartbeat_age_s
    rig.writer.publish()                                           # nothing new: still proof of life
    assert rig.reader.poll().heartbeat_age_s < old


def test_generation_belongs_to_the_checks():
    a, b = Rig("local"), Rig("local", generation=2)
    a.writer.append(vals(0))
    b.writer.append(vals(0))
    assert a.reader.generation == 1 and b.reader.generation == 2
    assert int(a.writer.rows[0, -1]) != int(b.writer.rows[0, -1]), "same row, other generation: another check"
    # rows of one generation do not validate under another one's header
    b.writer.rows[0] = a.writer.rows[0]
    b.reader.poll()
    with pytest.raises(jn.JournalCorrupt):
        b.reader.read(0, 1)


# ═══════════════════════════════════════════════════════════════════════════
#  Integrity of published data
# ═══════════════════════════════════════════════════════════════════════════

def test_a_damaged_published_row_or_payload_is_detected_on_read(rig):
    for i in range(6):
        rig.writer.append(vals(i), b"payload-%d" % i)
    rig.reader.poll()
    rig.writer.rows[2, 3] ^= 1 << 20
    with pytest.raises(jn.JournalCorrupt, match="row 2"):
        rig.reader.read(0, 6)
    assert rig.reader.read(3, 6, verify=True).shape[0] == 3, "the rows around it are fine"
    off = int(rig.writer.rows[4, SCHEMA.c_off])
    rig.writer.arena[off] ^= 0xFF
    with pytest.raises(jn.JournalCorrupt, match="CRC"):
        rig.reader.payload_of(4)
    assert rig.reader.payload_of(5) == b"payload-5"


def test_a_commit_record_that_fails_its_check_under_the_lock_is_corruption(rig):
    rig.writer.append(vals(0))
    rig.h[jn.H_COMMITTED] = 5
    with pytest.raises(jn.JournalCorrupt, match="commit record"):
        rig.reader.poll()


def test_committed_never_goes_backwards(rig):
    for i in range(4):
        rig.writer.append(vals(i))
    assert rig.reader.poll().committed == 4
    h, w = rig.h, rig.writer
    seq = int(h[jn.H_SEQ])
    h[jn.H_COMMITTED:jn.H_RECORD_CHECK + 1] = (2, int(h[jn.H_ARENA_USED]), seq + 1, 1,
                                                jn.commit_check(2, int(h[jn.H_ARENA_USED]), seq + 1, 1, w.generation))
    with pytest.raises(jn.JournalCorrupt, match="backwards"):
        rig.reader.poll()


# ═══════════════════════════════════════════════════════════════════════════
#  The publication lock: stalls, dead holders
# ═══════════════════════════════════════════════════════════════════════════

def test_a_publication_that_cannot_take_the_lock_loses_nothing():
    rig = Rig("local")
    assert rig.lock.acquire(1)                                    # somebody holds it
    for i in range(3):
        rig.writer.stage(vals(i))
    assert rig.writer.publish(timeout=0.01) is False
    assert rig.writer.stalls == 1 and rig.writer.unpublished == 3 and int(rig.h[jn.H_STALLS]) == 1
    rig.writer.stage(vals(3))                                     # staging goes on without the lock
    rig.lock.release()
    assert rig.writer.publish()
    assert rig.reader.poll().committed == 4, "the next publication covers every staged row"
    assert rig.reader.read(0, 4).shape[0] == 4


def test_the_writer_releases_the_lock_of_a_dead_holder_only_when_told_to():
    rig = Rig("local", holder_is_dead=lambda: False)
    assert rig.lock.acquire(1)
    rig.writer.stage(vals(0))
    assert rig.writer.publish(timeout=0.01) is False and rig.writer.repairs == 0
    dead = Rig("local", holder_is_dead=lambda: True)
    assert dead.lock.acquire(1)
    dead.writer.stage(vals(0))
    assert dead.writer.publish(timeout=0.01) is True
    assert dead.writer.repairs == 1 and int(dead.h[jn.H_REPAIRS]) == 1
    assert dead.reader.poll().committed == 1
    assert dead.writer.publish() is True and dead.writer.repairs == 1, "a free lock is not 'repaired'"


def test_force_release_of_a_free_lock_is_harmless():
    for lock in (jn.PublicationLock(), jn.PublicationLock.shared()):
        assert lock.force_release() is False
        assert lock.acquire(1)
        lock.release()
        assert lock.acquire(1), "the lock still works"
        lock.release()


def test_poll_tells_busy_from_dead():
    rig = Rig("local")
    rig.writer.append(vals(0))
    assert rig.reader.poll().committed == 1
    assert rig.lock.acquire(1)                                    # the writer is "inside its critical section"
    busy = rig.reader.poll(timeout=0.01)
    assert busy.busy and busy.writer == "alive" and busy.committed == 1 and not busy.recovered
    rig.alive[0] = False                                          # ... and now its process is gone
    dead = rig.reader.poll(timeout=0.01)
    assert dead.writer == "dead" and dead.recovered and dead.committed == 1
    assert dead.report.safe_rows == 1 and not dead.report.corrupt
    rig.lock.release()
    again = rig.reader.poll()
    assert again.writer == "dead" and again.committed == 1, "dead is final"
    assert rig.reader.writer_dead


def test_a_stale_heartbeat_makes_the_reader_check_the_process():
    rig = Rig("local")
    rig.writer.append(vals(0))
    time.sleep(0.08)                                              # older than stale_after (0.05)
    assert rig.reader.poll().writer == "alive", "stale but the process is there: not dead"
    rig.alive[0] = False
    view = rig.reader.poll()
    assert view.writer == "dead" and view.committed == 1


def test_a_finished_journal_is_never_declared_dead():
    rig = Rig("local")
    rig.writer.append(vals(0))
    rig.writer.seal()
    rig.alive[0] = False
    time.sleep(0.08)
    assert rig.reader.poll().writer == "finished"


def test_mark_writer_dead_recovers_on_the_owners_word():
    rig = Rig("local")
    for i in range(3):
        rig.writer.append(vals(i))
    view = rig.reader.mark_writer_dead("pipe closed")
    assert view.writer == "dead" and view.committed == 3 and "pipe closed" in view.report.reason


# ═══════════════════════════════════════════════════════════════════════════
#  Recovery: every state a kill can leave (made by writing the block directly)
# ═══════════════════════════════════════════════════════════════════════════

def filled(n=5, kind="local", payload=True):
    rig = Rig(kind)
    for i in range(n):
        rig.writer.append(vals(i), (b"p%d" % i) * 3 if payload else None)
    return rig


def test_recovery_of_a_clean_journal(rig):
    for i in range(5):
        rig.writer.append(vals(i))
    report = rig.writer.recover()
    assert (report.ok, report.safe_rows, report.tail_rows, report.corrupt) == (True, 5, 0, False)
    assert not report.torn_row, "the row after the last one is unwritten memory, not a torn row"
    assert report.record_valid and report.state == "open" and not report.died_holding_lock
    assert jn.recover(rig.reader_block).safe_rows == 5


def test_a_record_torn_by_the_kill_falls_back_to_the_shadow_copy():
    rig = filled(5)
    rig.h[jn.H_COMMITTED] = 3                  # a record half written: committed changed, check did not
    report = rig.writer.recover()
    assert not report.record_valid and report.safe_rows == 5 and report.claimed == 5, report.describe()
    rig.h[jn.H_COMMITTED] = 10 ** 9            # garbage far beyond the capacity
    assert rig.writer.recover().safe_rows == 5


def test_a_kill_between_the_record_and_the_shadow_loses_nothing_published():
    rig = filled(5)
    rig.h[jn.H_SHADOW] = 4                     # the record says 5, the shadow still 4
    report = rig.writer.recover()
    assert report.record_valid and report.safe_rows == 5 and report.tail_rows == 0


def test_a_row_without_its_check_is_not_part_of_any_commit():
    rig = filled(5)
    rig.writer.stage(vals(5), b"abc")
    rig.writer.rows[5, SCHEMA.c_check] = 0     # killed after the values, before the check word
    report = rig.writer.recover()
    assert (report.safe_rows, report.tail_rows, report.first_bad) == (5, 0, 5) and report.torn_row


def test_a_complete_but_unpublished_row_is_a_tail_not_a_commit():
    rig = filled(5)
    rig.writer.stage(vals(5), b"abc")
    rig.h[jn.H_STAGED] = 5                     # the staging hint lags behind the row: found by its own check
    report = rig.writer.recover()
    assert (report.safe_rows, report.tail_rows, report.corrupt) == (5, 1, False)
    rig.reader.mark_writer_dead("test")
    assert rig.reader.poll().committed == 5, "the tail is not adopted by default"
    adopting = jn.JournalReader(rig.reader_block, rig.lock, adopt_tail=True, alive=lambda *a: False)
    assert adopting.mark_writer_dead("test").committed == 6
    assert adopting.read(0, 6).shape[0] == 6


def test_damage_inside_the_published_range_cuts_the_safe_commit_and_says_so():
    rig = filled(6)
    rig.writer.rows[3, 1] ^= 4
    report = rig.writer.recover()
    assert (report.safe_rows, report.corrupt, report.first_bad) == (3, True, 3)
    rig2 = filled(6)
    row = 4
    off = int(rig2.writer.rows[row, SCHEMA.c_off])
    rig2.writer.arena[off + 1] ^= 1
    report2 = rig2.writer.recover()
    assert (report2.safe_rows, report2.corrupt) == (4, True)
    assert rig2.writer.recover(payloads=False).safe_rows == 6, "without payload CRCs only the rows are checked"


def test_a_row_that_swapped_places_does_not_validate():
    rig = filled(5, payload=False)
    rig.writer.rows[[1, 2]] = rig.writer.rows[[2, 1]]
    assert rig.writer.recover().safe_rows == 1


def test_the_lock_holder_word_tells_that_the_writer_died_in_its_critical_section():
    rig = filled(3)
    rig.h[jn.H_HOLDER] = rig.writer._token
    assert rig.writer.recover().died_holding_lock
    rig.h[jn.H_HOLDER] = 0
    assert not rig.writer.recover().died_holding_lock


def test_a_reader_that_consumed_rows_that_no_longer_validate_is_told():
    rig = filled(6, payload=False)
    assert rig.reader.poll().committed == 6
    rig.reader.read(0, 6)
    rig.writer.rows[2, 0] ^= 1
    view = rig.reader.mark_writer_dead("test")
    assert view.committed == 2 and view.report.corrupt and "had seen 6" in view.report.reason


def test_recovery_scan_is_bounded_and_fast_on_a_big_journal():
    n = 150_000
    rig = Rig("local", capacity=200_000, arena=n * 8)
    s = SCHEMA
    rows, gen = rig.writer.rows, rig.writer.generation
    rows[:n, s.c_row] = np.arange(n)
    rows[:n, s.c_off] = np.arange(n) * 8                           # one 8-byte payload per row
    rows[:n, s.c_len] = 8
    payload = bytes(range(8))
    rig.writer.arena[:n * 8] = np.frombuffer(payload * n, dtype=np.uint8)
    rows[:n, s.c_crc] = zlib.crc32(payload)
    rows[:n, s.c_check] = jn.row_checks(rows[:n, :s.c_check], gen)
    rig.h[jn.H_COMMITTED:jn.H_RECORD_CHECK + 1] = (n, n * 8, 7, 1, jn.commit_check(n, n * 8, 7, 1, gen))
    rig.h[jn.H_SHADOW] = n
    start = time.perf_counter()
    report = rig.writer.recover()
    took = time.perf_counter() - start
    assert report.safe_rows == n and report.tail_rows == 0
    assert took < 3.0, f"{took:.2f} s to validate {n} rows with payloads (0.1 s expected: a per-row Python loop is the cost)"


# ═══════════════════════════════════════════════════════════════════════════
#  In-process concurrency: a reader thread against the writer
# ═══════════════════════════════════════════════════════════════════════════

def _thread_scenario(kind, n, sabotage=None, reader_last=False):
    """A reader thread follows a writer thread; every failure of the reader is recorded, none swallowed."""
    rig = Rig(kind, capacity=n, arena=1 << 20)
    problems = []

    def reader_loop():
        seen = 0
        try:
            while True:
                view = rig.reader.poll(timeout=0.5)
                if view.committed > seen:
                    rows = rig.reader.read(seen, view.committed)
                    if not (rows[:, SCHEMA.c_row] == np.arange(seen, view.committed)).all():
                        problems.append("ordinal")
                    for k in range(view.committed - seen):
                        i = seen + k
                        if rig.reader.payload_of(i) != b"%d" % i or rows[k, 0] != i:
                            problems.append(f"row {i}")
                    seen = view.committed
                if view.writer != "alive" and seen >= view.committed:
                    break
        except BaseException as exc:                              # an exception in a thread must fail the test
            problems.append(f"{type(exc).__name__}: {exc}")

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)                                    # interleave writer and reader as much as possible
    try:
        thread = threading.Thread(target=reader_loop)
        if not reader_last:
            thread.start()
        for i in range(n):
            values = vals(i)
            values[0] = i
            rig.writer.append(values, b"%d" % i)
            if sabotage:
                sabotage(rig, i)
        rig.writer.seal()
        if reader_last:
            thread.start()
        thread.join(60)
    finally:
        sys.setswitchinterval(interval)
    return rig, thread, problems


@pytest.mark.parametrize("kind", KINDS)
def test_a_reader_thread_never_sees_a_row_before_it_is_complete(kind):
    n = 3000
    rig, thread, problems = _thread_scenario(kind, n)
    assert not thread.is_alive() and not problems, problems[:5]
    assert rig.reader.poll().committed == n


def test_the_reader_thread_test_can_fail():
    """Positive control: a published row that stops validating is reported by the thread, not swallowed."""
    def sabotage(rig, i):
        if i == 1500:
            rig.writer.rows[i, SCHEMA.c_check] = 0

    _, thread, problems = _thread_scenario("local", 3000, sabotage, reader_last=True)
    assert not thread.is_alive()
    assert any("JournalCorrupt" in p for p in problems), problems


# ═══════════════════════════════════════════════════════════════════════════
#  Real processes: protocol, stress, latency, memory ordering
# ═══════════════════════════════════════════════════════════════════════════

def _clean(result):
    assert result["errors"] == 0, [r["errors"] for r in result["readers"]]
    for r in result["readers"]:
        assert not r["recovered"] and r["writer"] == "finished" and r["state"] == "sealed"
        assert r["seen"] == result["spec"]["count"]
    assert result["writer"]["published"] == result["spec"]["count"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_processes_publish_and_every_row_payload_and_frame_arrives(backend):
    _clean(js.run_scenario(count=4000, backend=backend, frame_kb=8))


def test_processes_with_batched_publication_and_two_readers():
    result = js.run_scenario(count=6000, batch=7, readers=2, frame_kb=16, payload_max=400)
    _clean(result)
    assert len(result["readers"]) == 2


def test_processes_stress_with_jitter_and_a_polling_reader():
    _clean(js.run_scenario(count=1500, rate_hz=2000, jitter=0.9, poll_sleep=0.0005, frame_kb=32, seed=5))


def test_stress_at_scale():
    """``JOURNAL_STRESS_N=100000`` (and more readers) is the plan's 1e5-commit run; the default is short."""
    result = js.run_scenario(count=STRESS_N, readers=2, frame_kb=4, payload_max=300, timeout=900)
    _clean(result)


def test_latency_scenario_reports_the_percentiles_that_matter():
    result = js.run_scenario(count=3000, latency=True, frame_kb=8)
    _clean(result)
    for name in ("stage", "publish", "lock_wait"):
        stats = result["writer"][name]
        assert stats["count"] > 0 and stats["p99_9_us"] >= stats["p99_us"] >= stats["p50_us"] and stats["max_us"] >= stats["p99_9_us"]
    for name in ("stage", "publish"):
        # magnitude, not just order: microseconds (a unit slip is 1000x), and no millisecond hidden in the
        # critical section (typical medians are 5-50 us on the PC; the bound is 100x that)
        assert 0.1 < result["writer"][name]["p50_us"] < 2000, (name, result["writer"][name])
    visible = result["readers"][0]["visibility"]
    assert visible["count"] == 3000 and visible["p50_us"] >= 0
    assert visible["max_us"] < 5_000_000, "a spinning reader saw a published row seconds late"


def test_litmus_message_passing_under_the_lock_has_no_violation():
    result = js.litmus(iters=20000, variant="locked")
    assert result["violations"] == 0, result
    assert result["checked"] > 0


# ═══════════════════════════════════════════════════════════════════════════
#  Fault injection
# ═══════════════════════════════════════════════════════════════════════════

ROW = 17
# point -> (rows safe, complete unpublished rows after them, writer was inside the critical section,
#           the next row is half written)
KILL_POINTS = {
    "stage:start": (ROW, 0, False, False),          # nothing of row 17 written
    "stage:payload": (ROW, 0, False, False),        # its payload is in the arena, the row is not
    "stage:values": (ROW, 0, False, True),          # the row's values are there, its check word is not
    "stage:row": (ROW, 1, False, False),            # the row is complete, nothing was published
    "stage:done": (ROW, 1, False, False),
    "publish:begin": (ROW, 1, False, False),
    "publish:locked": (ROW, 1, True, False),        # lock held (and never released), record not written
    "publish:record": (ROW + 1, 0, True, False),    # record written, shadow copy not, lock held
    "publish:shadow": (ROW + 1, 0, True, False),
    "publish:unlocking": (ROW + 1, 0, True, False),   # everything stored, about to release
    "publish:released": (ROW + 1, 0, False, False),
}
# where the lock stays held for good (a reader finds it busy with a dead writer behind it)
LOCK_STUCK = {"publish:locked", "publish:record", "publish:shadow", "publish:unlocking"}


@pytest.mark.parametrize("point", list(KILL_POINTS))
@pytest.mark.parametrize("backend", ["shared_memory"])
def test_writer_killed_at_every_point_of_the_protocol(point, backend):
    safe, tail, holding, torn = KILL_POINTS[point]
    assert js.payload_size(ROW, 1500) > 0
    result = js.run_scenario(count=40, backend=backend, fault={"point": point, "row": ROW}, stale_after=0.3,
                             timeout=90)
    reader = result["readers"][0]
    report = reader["report"]
    assert result["writer_exit"] == 7, "the writer was meant to be killed here"
    assert reader["errors"] == [] and reader["writer"] == "dead" and reader["recovered"], reader
    assert (report["safe_rows"], report["tail_rows"], report["died_holding_lock"]) == (safe, tail, holding), report
    assert report["corrupt"] is False and report["torn_row"] is torn, report
    assert report["lock_stuck"] is (point in LOCK_STUCK), report
    assert reader["seen"] == safe, "every safe row was read, verified against what the writer wrote, and nothing more"


@pytest.mark.parametrize("point", ["publish:locked", "publish:record", "stage:values"])
def test_writer_killed_at_a_point_on_the_other_backend(point):
    safe, tail, holding, torn = KILL_POINTS[point]
    result = js.run_scenario(count=40, backend="mmap", fault={"point": point, "row": ROW}, stale_after=0.3,
                             timeout=90)
    reader = result["readers"][0]
    report = reader["report"]
    assert reader["errors"] == [] and reader["writer"] == "dead"
    assert (report["safe_rows"], report["tail_rows"], report["died_holding_lock"]) == (safe, tail, holding)
    assert report["torn_row"] is torn


def test_writer_killed_while_holding_the_lock_can_still_be_recovered_after_the_fact():
    """The lock stays held for good: the recovery must not need it, and a second look says the same."""
    result = js.run_scenario(count=40, fault={"point": "publish:record", "row": 9}, stale_after=0.3, timeout=90)
    assert result["readers"][0]["report"]["safe_rows"] == 10
    lock = result["lock"]
    assert not lock.acquire(0.05), "a killed holder never releases a multiprocessing lock"


# (rows, slow hook, the reader has seen between these many rows when the writer is killed): the kill is tied
# to progress, not to the clock, so a faster machine kills at the same place in the run
KILL_FLAVOURS = {
    # free running: dense data, the kill mostly lands between operations
    "free": (60000, None, (4000, 30000)),
    # the writer idles inside its critical section: the kill mostly lands while it holds the lock
    "in_lock": (3000, {"points": ["publish:locked"], "seconds": 0.002}, (100, 600)),
    # the writer ends itself between a row's values and its check word: a kill from outside lands there only by luck
    "partial_row": (3000, None, (100, 600)),
}


@pytest.mark.parametrize("flavour", list(KILL_FLAVOURS))
def test_writer_killed_at_random_instants_always_leaves_a_valid_prefix(flavour):
    count, slow, (low, high) = KILL_FLAVOURS[flavour]
    rng = random.Random(20261218 + len(flavour))
    holding = partial = killed = 0
    for attempt in range(6):
        row, jitter = rng.randint(low, high), rng.uniform(0, 0.006)
        if flavour == "partial_row":
            how = {"fault": {"point": "stage:values", "row": row}}
        else:
            how = {"kill_at_rows": row, "kill_jitter": jitter, "slow": slow}
        result = js.run_scenario(count=count, stale_after=0.3, timeout=120, frame_kb=2, seed=attempt, **how)
        assert "error" not in result["writer"], result["writer"]
        reader = result["readers"][0]
        assert reader["errors"] == [], (attempt, reader["errors"])
        if reader["writer"] != "dead":
            continue
        killed += 1
        report = reader["report"]
        assert report["ok"] and not report["corrupt"], report
        assert reader["seen"] == report["safe_rows"] < count, "every safe row was read and verified"
        assert report["tail_rows"] <= 1, "at most the frame in flight is complete but unpublished"
        holding += bool(report["died_holding_lock"])
        partial += bool(report["torn_row"])
    assert killed >= 5, "the writer finished before it could be killed"
    if flavour == "in_lock":
        assert holding >= 1, "no kill landed inside the critical section"
    if flavour == "partial_row":
        assert partial == killed, "every writer ended with a half-written row"


def test_a_hung_writer_holding_the_lock_is_busy_not_dead():
    result = js.run_scenario(count=60, fault={"point": "publish:locked", "row": 10, "action": "sleep",
                                              "seconds": 1.2}, stale_after=0.4, timeout=60)
    reader = result["readers"][0]
    assert reader["errors"] == [] and not reader["recovered"] and reader["writer"] == "finished"
    assert reader["busy_polls"] > 0 and reader["seen"] == 60


def test_a_reader_killed_holding_the_lock_does_not_block_the_writer_for_good():
    lock = jn.PublicationLock.shared()
    out = js.SPAWN.Queue()
    holder = js.SPAWN.Process(target=js.holder_main, args=(lock, out, 0.3), daemon=True)
    holder.start()
    stamp = out.get(timeout=60)
    result = js.run_scenario(count=300, lock=lock, watch=tuple(stamp), lock_timeout=0.03, timeout=90)
    holder.join(10)
    _clean(result)
    assert result["writer"]["repairs"] == 1 and result["writer"]["stalls"] >= 1


def test_without_a_dead_holder_verdict_the_writer_keeps_waiting_and_loses_nothing():
    """Nobody tells the writer the holder is dead: it cannot publish, but every row it staged is complete
    and recoverable when it is killed too (the 50 rows below are the tail, none is lost or invented)."""
    lock = jn.PublicationLock.shared()
    out = js.SPAWN.Queue()
    holder = js.SPAWN.Process(target=js.holder_main, args=(lock, out, 0.2), daemon=True)
    holder.start()
    out.get(timeout=60)
    holder.join(10)
    result = js.run_scenario(count=50, lock=lock, lock_timeout=0.02, timeout=60, kill_after=3.0, stale_after=0.3)
    reader = result["readers"][0]
    assert reader["errors"] == [] and reader["writer"] == "dead"
    assert reader["seen"] == 0 and reader["report"]["safe_rows"] == 0
    assert reader["report"]["tail_rows"] == 50 and not reader["report"]["corrupt"]


def test_the_shared_lock_is_picklable_only_to_a_child():
    lock = jn.PublicationLock.shared()
    import pickle
    with pytest.raises(RuntimeError):
        pickle.dumps(lock)


# ═══════════════════════════════════════════════════════════════════════════
#  Found by the independent review of 2A.3: lock discipline, exceptions, timeouts, boundaries, reasons
# ═══════════════════════════════════════════════════════════════════════════

class SpyLock(jn.PublicationLock):
    """An in-process lock that runs a callback just before / just after each real release."""

    def __init__(self):
        super().__init__()
        self.before_release = None
        self.after_release = None

    def release(self):
        if self.before_release:
            self.before_release()
        super().release()
        if self.after_release:
            self.after_release()


def test_the_reader_takes_the_commit_record_before_it_lets_go_of_the_lock():
    """The acquire/release pairing is what orders memory on aarch64; a reader that read the record after the
    release would see a later publication than the one its rows were validated against. x86 cannot show
    the hardware effect, but it shows the order: the writer publishes the instant the reader let go."""
    lock = SpyLock()
    rig = Rig("local", lock=lock)
    rig.writer.append(vals(0))
    armed = [True]

    def writer_gets_in():
        if armed[0]:
            armed[0] = False
            rig.writer.append(vals(1))

    lock.after_release = writer_gets_in
    assert rig.reader.poll().committed == 1, "the record must be read inside the critical section"
    lock.after_release = None
    assert rig.reader.poll().committed == 2


def test_the_record_shadow_and_heartbeat_are_stored_before_the_writer_releases_the_lock():
    lock = SpyLock()
    rig = Rig("local", lock=lock)
    seen = []

    def inspect():
        h = rig.h
        seen.append((int(h[jn.H_COMMITTED]), int(h[jn.H_SHADOW]), int(h[jn.H_HOLDER]),
                     rig.writer.valid_prefix(0, 2)))

    lock.before_release = inspect
    rig.writer.stage(vals(0))
    rig.writer.stage(vals(1))
    before = int(rig.h[jn.H_HEARTBEAT])
    assert rig.writer.publish()
    assert seen == [(2, 2, 0, 2)], "rows, record and shadow are in place, the holder word is cleared, at release"
    assert int(rig.h[jn.H_HEARTBEAT]) > before


@pytest.mark.parametrize("how", ["sealed", "aborted"])
def test_a_finished_journal_is_never_reopened_by_a_publish(how):
    rig = Rig("local")
    rig.writer.append(vals(0))
    getattr(rig.writer, "seal" if how == "sealed" else "abort")()
    first = rig.reader.poll()
    assert first.state == how and first.writer == "finished"
    assert rig.writer.publish() is True                            # nothing staged: a no-op, not a new record
    again = rig.reader.poll()
    assert (again.state, again.writer, again.seq, again.committed) == (how, "finished", first.seq, 1)


def test_after_the_writers_death_a_reader_may_read_exactly_the_safe_commit():
    rig = Rig("local")
    for i in range(5):
        rig.writer.append(vals(i), b"x")
    rig.writer.stage(vals(5), b"x")                                # complete, never published: the tail
    view = rig.reader.mark_writer_dead()
    assert (view.committed, rig.reader.readable) == (5, 5)
    rig.reader.read(0, 5)
    with pytest.raises(IndexError):
        rig.reader.read(0, 6)
    with pytest.raises(IndexError):
        rig.reader.payload_of(5)
    adopting = jn.JournalReader(rig.reader_block, rig.lock, adopt_tail=True, alive=lambda pid, start: False)
    view = adopting.mark_writer_dead()
    assert (view.committed, adopting.readable) == (6, 6), "adopt_tail includes the complete unpublished row"
    adopting.read(0, 6)


def test_a_payload_that_exactly_fills_the_arena_and_a_journal_filled_to_capacity_recover_whole():
    rig = Rig("local", capacity=4, arena=64)
    rig.writer.append(vals(0), b"a" * 24)
    rig.writer.append(vals(1), b"b" * 40)                          # 24 + 40 == 64: the last byte of the arena
    rig.writer.append(vals(2))
    rig.writer.append(vals(3), b"")
    with pytest.raises(jn.JournalFull):
        rig.writer.stage(vals(4))
    assert rig.reader.poll().arena_used == 64 and rig.reader.payload_of(1) == b"b" * 40
    report = rig.writer.recover()
    assert (report.safe_rows, report.tail_rows, report.corrupt, report.first_bad) == (4, 0, False, None)


@pytest.mark.parametrize("point", ["publish:locked", "publish:record", "publish:shadow", "publish:unlocking"])
def test_an_exception_in_the_critical_section_frees_the_lock_and_keeps_the_books_with_the_header(point):
    rig = Rig("local")
    rig.writer.append(vals(0))
    rig.writer.stage(vals(1))
    rig.writer.stage(vals(2))

    def boom(p, row):
        if p == point:
            raise KeyboardInterrupt

    rig.writer.hook = boom
    with pytest.raises(KeyboardInterrupt):
        rig.writer.publish()
    rig.writer.hook = None
    assert rig.lock.acquire(0.05), "the lock was left held"
    rig.lock.release()
    assert int(rig.h[jn.H_HOLDER]) == 0
    committed = 1 if point == "publish:locked" else 3              # past the record the rows are published
    assert rig.reader.poll().committed == committed
    assert rig.writer.published == committed, "the writer's books follow the header, even after an exception"
    assert rig.writer.abort() is True
    view = rig.reader.poll()                                        # no JournalCorrupt: committed never went down
    assert (view.state, view.committed) == ("aborted", committed)


def test_a_kill_between_clearing_the_holder_word_and_the_release_still_shows_a_stuck_lock():
    class DiesOnRelease(jn.PublicationLock):
        def release(self):
            raise SystemExit                                        # the process is gone; the lock stays held

    rig = Rig("local", lock=DiesOnRelease())
    rig.writer.stage(vals(0))
    with pytest.raises(SystemExit):
        rig.writer.publish()
    assert not rig.writer.recover().died_holding_lock, "the word was already cleared: it cannot tell"
    rig.alive[0] = False
    view = rig.reader.poll(timeout=0.01)
    assert view.writer == "dead" and view.committed == 1 and view.report.lock_stuck
    assert "holding the publication lock" in view.report.describe()


@pytest.mark.parametrize("kind", ["thread", "shared"])
def test_lock_timeouts_of_any_kind_are_accepted_and_bounded(kind):
    lock = jn.PublicationLock() if kind == "thread" else jn.PublicationLock.shared()
    for value in (float("inf"), 1e12, float("nan"), -3.0, 0.0, None, "x"):
        assert lock.acquire(value), value                           # free lock: whatever the timeout says
        lock.release()
    assert lock.acquire(1)
    for value in (float("nan"), -3.0, 0.0, None):
        start = time.monotonic()
        assert not lock.acquire(value)
        assert time.monotonic() - start < 0.5
    start = time.monotonic()
    assert not lock.acquire(0.05)
    waited = time.monotonic() - start
    assert 0.04 <= waited < 1.0, f"a 50 ms wait took {waited:.3f} s"
    lock.release()


def test_the_wait_is_a_monotonic_loop_not_one_long_timed_wait():
    """The lock's own timeout is a wall-clock deadline on Linux: a clock step would move it. The wait is
    sliced, so a held lock is polled many times within a long timeout."""
    class Counting:
        def __init__(self):
            self.calls = []

        def acquire(self, block=True, timeout=None):
            self.calls.append((block, timeout))
            if block and timeout:
                time.sleep(min(timeout, 0.005))
            return False

        def release(self):
            pass

    inner = Counting()
    assert not jn.PublicationLock(inner).acquire(0.1)
    blocking = [t for b, t in inner.calls if b]
    assert len(blocking) >= 5 and max(blocking) <= 0.0101, inner.calls[:6]


@pytest.mark.parametrize("value", [float("inf"), 1e12, float("nan"), -1.0, 0.0])
def test_publish_seal_poll_survive_any_timeout(value):
    rig = Rig("local")
    rig.writer.stage(vals(0))
    assert rig.writer.publish(timeout=value)
    assert rig.reader.poll(timeout=value).committed == 1
    rig.writer.stage(vals(1))
    assert rig.writer.seal(timeout=value)


PAYLOADS = {
    "bytes": b"abcdefghij",
    "bytearray": bytearray(b"abcdefghij"),
    "memoryview": memoryview(b"abcdefghij"),
    "np_uint8": np.frombuffer(b"abcdefghij", dtype=np.uint8),
    "np_uint8_one": np.frombuffer(b"z", dtype=np.uint8),
    "np_int16": np.arange(5, dtype=np.int16),
    "np_int32_2d": np.arange(6, dtype=np.int32).reshape(2, 3),
    "np_empty": np.zeros(0, dtype=np.uint8),
    "memoryview_int32": memoryview(np.arange(4, dtype=np.int32)),
}


@pytest.mark.parametrize("name", list(PAYLOADS))
def test_a_payload_is_stored_as_its_bytes_whatever_buffer_it_comes_in(name):
    rig = Rig("local")
    payload = PAYLOADS[name]
    rig.writer.append(vals(0), payload)
    rig.reader.poll()
    assert rig.reader.payload_of(0) == bytes(memoryview(payload).cast("B"))


def test_a_payload_that_is_not_one_contiguous_buffer_is_refused_before_anything_is_written():
    rig = Rig("local")
    for bad in (np.arange(10)[::2], "text", 12):
        with pytest.raises((TypeError, ValueError, BufferError)):
            rig.writer.stage(vals(0), bad)
        assert rig.writer.staged == 0 and not rig.writer.recover().tail_rows


def test_the_abort_reason_is_written_with_the_abort_and_a_failed_abort_leaves_none():
    rig = Rig("local")
    rig.writer.append(vals(0))
    assert rig.lock.acquire(1)
    assert rig.writer.abort(reason=5, timeout=0.01) is False
    rig.lock.release()
    assert int(rig.h[jn.H_REASON]) == 0, "a reason is only recorded by the abort that took effect"
    assert rig.writer.seal()
    assert rig.reader.poll().abort_reason == 0

    other = Rig("local")
    other.writer.append(vals(0))
    assert other.writer.abort(reason=3)
    view = other.reader.poll()
    assert (view.state, view.abort_reason) == ("aborted", 3)
    assert other.writer.recover().abort_reason == 3 and "abort reason 3" in other.writer.recover().describe()
    assert other.reader.mark_writer_dead().abort_reason == 3


def test_a_finished_journal_stays_finished_when_the_lock_gets_stuck_after_the_scan_ended(rig):
    rig.writer.append(vals(0))
    rig.writer.seal()
    assert rig.reader.poll().writer == "finished"
    rig.alive[0] = False                                           # the writer process exited by itself
    assert rig.lock.acquire(1)                                     # ... and a reader died holding the lock
    view = rig.reader.poll(timeout=0.01)
    assert (view.writer, view.state, view.committed, view.busy, view.recovered) == ("finished", "sealed", 1, True, False)
    rig.lock.release()


def test_wait_returns_at_the_rows_the_end_the_death_or_the_timeout():
    rig = Rig("local")
    for i in range(3):
        rig.writer.append(vals(i))
    start = time.monotonic()
    assert rig.reader.wait(3, timeout=5).committed == 3
    assert time.monotonic() - start < 2.0, "wait() must return as soon as the rows are there"
    start = time.monotonic()
    view = rig.reader.wait(10, timeout=0.1)
    assert view.committed == 3 and view.writer == "alive" and 0.08 <= time.monotonic() - start < 3.0
    threading.Timer(0.05, lambda: rig.writer.append(vals(3))).start()
    start = time.monotonic()
    assert rig.reader.wait(4, timeout=10).committed == 4
    assert time.monotonic() - start < 5.0
    rig.writer.seal()
    assert rig.reader.wait(99, timeout=10).writer == "finished"
    dead = Rig("local")
    dead.writer.append(vals(0))
    dead.alive[0] = False
    time.sleep(0.08)                                               # stale heartbeat, process gone
    assert dead.reader.wait(99, timeout=10).writer == "dead"


def test_a_commit_record_that_replays_an_older_sequence_number_is_corruption(rig):
    for i in range(3):
        rig.writer.append(vals(i))
    rig.reader.poll()
    gen, state, used = rig.writer.generation, jn.STATE_OPEN, int(rig.h[jn.H_COMMITTED + 1])
    rig.h[jn.H_COMMITTED:jn.H_RECORD_CHECK + 1] = (3, used, 1, state, jn.commit_check(3, used, 1, state, gen))
    with pytest.raises(jn.JournalCorrupt):
        rig.reader.poll()


def test_an_idle_writer_refreshes_the_heartbeat_through_publish():
    rig = Rig("local")
    rig.writer.append(vals(0))
    before = int(rig.h[jn.H_HEARTBEAT])
    time.sleep(0.01)
    assert rig.writer.publish()                                    # nothing staged
    assert int(rig.h[jn.H_HEARTBEAT]) > before


def test_a_stalled_publication_without_a_dead_holder_verdict_is_logged_once_per_streak(caplog):
    rig = Rig("local")
    assert rig.lock.acquire(1)
    with caplog.at_level(logging.WARNING, logger=jn.logger.name):
        for i in range(4):
            rig.writer.stage(vals(i))
            assert rig.writer.publish(timeout=0.005) is False
    assert len([r for r in caplog.records if "holder_is_dead" in r.getMessage()]) == 1
    rig.lock.release()
    assert rig.writer.publish()
    assert rig.lock.acquire(1)                                     # a new streak logs again
    with caplog.at_level(logging.WARNING, logger=jn.logger.name):
        rig.writer.stage(vals(4))
        assert rig.writer.publish(timeout=0.005) is False
    assert len([r for r in caplog.records if "holder_is_dead" in r.getMessage()]) == 2
    rig.lock.release()


def test_the_harness_notices_a_frame_stored_after_its_row_was_published():
    """Positive control of the stress harness: the broken order (data after the row) is reported."""
    result = js.run_scenario(count=600, frame_kb=2, tamper={"kind": "late_frame", "delay_s": 0.003})
    assert result["errors"] > 0 and any("frame data not there" in e for e in result["readers"][0]["errors"])


def test_the_harness_audit_notices_a_published_frame_that_changes_afterwards():
    result = js.run_scenario(count=1200, frame_kb=2, tamper={"kind": "overwrite", "lag": 200})
    assert result["errors"] > 0, "the end-of-run audit re-verifies what was verified at first sight"
