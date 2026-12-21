"""The shared display ring (Phase 2B.2): newest frame wins, the writer never waits, integrity, generations, dead peers.

Most tests drive the writer and the reader in one process (a thread lock instead of the shared one: the protocol is the
same, only the barrier is a different lock); the cross-process ones spawn real peers (``tools/process_probe.py``,
``tools/ring_stress.py``). The ordering argument for aarch64 cannot be tested on a PC: ``tools/ring_stress.py`` is
what to run on the Orin.
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import process_probe as pp                                                    # noqa: E402
import ring_stress                                                            # noqa: E402

from modules.acquisition import display_ring as dr                           # noqa: E402
from modules.acquisition import shm_backend as shm                           # noqa: E402
from modules.acquisition.display_ring import (BUSY, OVERSIZE, PUBLISHED, UNSUPPORTED, DisplayRingReader,   # noqa: E402
                                              DisplayRingWriter, GenerationMismatch, WriterGone, create_reader_state)
from modules.acquisition.journal import PublicationLock                      # noqa: E402
from modules.acquisition.shared_blocks import BlockHandle, SharedBlockAllocator, attach_block   # noqa: E402

SPAWN = mp.get_context("spawn")


_COUNTER = iter(range(1, 10 ** 6))


class Ring:
    """A writer and a reader in this process, joined the way the two processes join (state block, acknowledge)."""

    def __init__(self, slot_bytes=1 << 16, nslots=3, lock=None, **options):
        self.lock = lock if lock is not None else PublicationLock()
        n = next(_COUNTER)
        self.allocator = SharedBlockAllocator(session=f"tr{n}", readers=1)
        self.writer = DisplayRingWriter.create(self.allocator, slot_bytes, self.lock, nslots=nslots, **options)
        self.ring_block = attach_block(self.writer.handle)
        self.state_block = create_reader_state(SharedBlockAllocator(session=f"ts{n}", readers=0), self.writer.epoch)
        self.writer.attach_reader(attach_block(self.state_block.handle))
        self.allocator.acknowledge([self.writer.handle], "gui")
        self.reader = DisplayRingReader(self.ring_block, self.state_block, self.lock, self.writer.epoch)

    def frame(self, value, shape=(8, 8), dtype=np.uint16):
        return np.full(shape, value, dtype)


# ── what a frame carries ──────────────────────────────────────────────

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.uint32, np.int32, np.float32, np.float64, np.int64,
                                   np.bool_])
def test_every_supported_dtype_round_trips_with_its_metadata(dtype):
    ring = Ring()
    image = (np.arange(7 * 11).reshape(7, 11) % 2).astype(dtype) if dtype is np.bool_ else \
        (np.arange(7 * 11).reshape(7, 11) * 3).astype(dtype)
    assert ring.writer.publish(image, 29.5, 123.25) == PUBLISHED
    frame = ring.reader.read()
    assert frame.image.dtype == np.dtype(dtype) and np.array_equal(frame.image, image)
    assert (frame.fps, frame.timestamp, frame.seq, frame.epoch) == (29.5, 123.25, 1, ring.writer.epoch)
    assert 0 <= frame.latency_ns < 5e9
    frame.image[0, 0] = 99 if dtype is not np.bool_ else True                  # the reader's copy is its own
    ring.writer.publish(image, 1.0, 1.0)
    assert np.array_equal(ring.reader.read().image, image)


def test_a_non_contiguous_frame_is_stored_contiguously():
    ring = Ring()
    base = np.arange(40, dtype=np.uint16).reshape(8, 5)
    view = base[:, ::2]
    ring.writer.publish(view)
    assert np.array_equal(ring.reader.read().image, view)


def test_refused_frames_are_counted_and_not_published():
    ring = Ring(slot_bytes=1024)
    assert ring.writer.publish(np.zeros((100, 100), np.uint16)) == OVERSIZE
    assert ring.writer.publish(np.zeros(10, np.uint16)) == UNSUPPORTED
    assert ring.writer.publish(np.zeros((4, 4), np.complex64)) == UNSUPPORTED
    counters = ring.writer.counters()
    assert (counters["published"], counters["dropped_oversize"], counters["dropped_unsupported"]) == (0, 1, 2)
    assert ring.reader.read() is None


# ── newest wins ───────────────────────────────────────────────────────

def test_the_reader_gets_only_the_newest_frame_and_never_the_same_one_twice():
    ring = Ring()
    assert ring.reader.read() is None                                   # nothing yet
    for value in range(1, 11):
        ring.writer.publish(ring.frame(value))
    frame = ring.reader.read()
    assert int(frame.image[0, 0]) == 10 and frame.seq == 10             # nine frames were skipped, none queued
    assert ring.reader.read() is None
    ring.writer.publish(ring.frame(11))
    assert ring.reader.read().seq == 11
    assert ring.reader.counters()["reads"] == 2


def test_a_reader_that_never_reads_costs_the_writer_nothing():
    ring = Ring()
    slowest = 0
    for value in range(3000):
        t0 = time.perf_counter()
        assert ring.writer.publish(ring.frame(value % 60000)) == PUBLISHED
        slowest = max(slowest, time.perf_counter() - t0)
    assert ring.writer.counters()["dropped_busy"] == 0 and slowest < 0.05


def test_a_reader_stalled_in_the_middle_of_a_copy_pins_its_slot_and_the_writer_runs_on(monkeypatch):
    """The reader has pinned a slot and is stuck (SIGSTOP, a debugger, a page fault storm): the writer publishes 5000 more
    frames without waiting, never touches the pinned slot, and the stalled reader's frame is still intact when it wakes."""
    ring = Ring()
    ring.writer.publish(ring.frame(7))
    entered, release = threading.Event(), threading.Event()
    real_copy = ring.reader._copy

    def stalled_copy(slot, seq):
        entered.set()
        assert release.wait(30)
        return real_copy(slot, seq)

    monkeypatch.setattr(ring.reader, "_copy", stalled_copy)
    result = {}
    thread = threading.Thread(target=lambda: result.setdefault("frame", ring.reader.read()))
    thread.start()
    assert entered.wait(10)
    pinned = int(ring.reader._state[dr.R_PINNED])
    assert pinned != dr.NO_SLOT
    for value in range(1000, 6000):
        assert ring.writer.publish(ring.frame(value % 60000)) == PUBLISHED
    assert ring.writer.counters()["dropped_busy"] == 0
    release.set()
    thread.join(10)
    frame = result["frame"]
    assert frame is not None and int(frame.image[0, 0]) == 7 and frame.seq == 1          # the frame it had pinned, intact
    assert ring.reader.counters()["stale"] == 0 and ring.reader.counters()["torn"] == 0


def test_without_the_pin_a_stalled_reader_would_be_overwritten(monkeypatch):
    """The pin is what protects a slot being copied: with the writer ignoring it, the same stall ends in a stale frame."""
    ring = Ring()
    ring.writer.publish(ring.frame(7))
    entered, release = threading.Event(), threading.Event()
    real_copy = ring.reader._copy

    def stalled_copy(slot, seq):
        entered.set()
        assert release.wait(30)
        return real_copy(slot, seq)

    monkeypatch.setattr(ring.reader, "_copy", stalled_copy)
    monkeypatch.setattr(ring.writer, "_pinned", lambda: dr.NO_SLOT)                      # the writer ignores the reader
    result = {}
    thread = threading.Thread(target=lambda: result.setdefault("frame", ring.reader.read()))
    thread.start()
    assert entered.wait(10)
    for value in range(100, 200):
        ring.writer.publish(ring.frame(value))
    release.set()
    thread.join(10)
    assert result["frame"] is None and ring.reader.counters()["stale"] == 1


def test_there_is_always_a_free_slot_with_three_slots_and_one_pinned():
    ring = Ring(nslots=3)
    seen = set()
    for value in range(60):
        ring.writer.publish(ring.frame(value))
        seen.add(ring.writer._latest)
        ring.reader._state[dr.R_PINNED] = (ring.writer._latest + 1) % 3            # a reader holding another slot
        ring.writer._avoid = ring.writer._pinned()
        assert ring.writer._pick() not in (ring.writer._latest, ring.writer._avoid, dr.NO_SLOT)
    assert len(seen) >= 2


# ── integrity: whatever goes wrong is a counted drop, never a wrong picture ──────────────────

def test_a_corrupted_pixel_is_caught_by_the_crc_and_the_frame_is_dropped():
    ring = Ring()
    ring.writer.publish(ring.frame(5))
    slot = ring.writer._latest
    ring.writer._layout.slot_data[slot][3] ^= 0xFF                      # one flipped byte inside the pixels
    assert ring.reader.read() is None
    assert ring.reader.counters()["torn"] == 1


def test_a_corrupted_header_is_caught_by_its_check():
    ring = Ring()
    ring.writer.publish(ring.frame(5))
    slot = ring.writer._latest
    ring.writer._layout.slot_words[slot][dr.S_COLS] += 1
    assert ring.reader.read() is None
    assert ring.reader.counters()["torn"] == 1


def test_a_slot_that_is_not_the_frame_announced_is_refused():
    ring = Ring()
    ring.writer.publish(ring.frame(5))
    slot = ring.writer._latest
    ring.writer._layout.slot_words[slot][dr.S_SEQ] = 99                 # as if it had been reused for a later frame
    assert ring.reader.read() is None
    assert ring.reader.counters()["stale"] == 1


def test_a_frame_that_fails_is_not_marked_read_and_the_next_one_is_fine():
    ring = Ring()
    ring.writer.publish(ring.frame(5))
    ring.writer._layout.slot_data[ring.writer._latest][0] ^= 1
    assert ring.reader.read() is None
    ring.writer.publish(ring.frame(6))
    assert int(ring.reader.read().image[0, 0]) == 6


def test_without_a_stored_crc_the_ring_still_works():
    ring = Ring(check=False)
    ring.writer.publish(ring.frame(5))
    assert int(ring.reader.read().image[0, 0]) == 5


# ── generation ────────────────────────────────────────────────────────

def test_a_reader_is_bound_to_its_generation():
    first, second = Ring(), Ring()
    assert first.writer.epoch != second.writer.epoch
    with pytest.raises(GenerationMismatch):
        DisplayRingReader(second.ring_block, first.state_block, first.lock, first.writer.epoch)
    with pytest.raises(GenerationMismatch):
        second.writer.attach_reader(attach_block(first.state_block.handle))     # a state block of another ring


def test_a_ring_replaced_under_a_reader_is_refused_not_shown():
    ring = Ring()
    ring.writer.publish(ring.frame(1))
    ring.writer._layout.words[dr.H_EPOCH] = dr.new_epoch()                       # the block now belongs to another generation
    with pytest.raises(GenerationMismatch):
        ring.reader.read()


def test_epochs_are_unique_and_never_zero():
    epochs = {dr.new_epoch() for _ in range(2000)}
    assert len(epochs) == 2000 and 0 not in epochs and all(0 < e < 2 ** 63 for e in epochs)


def test_not_a_ring_is_refused():
    allocator = SharedBlockAllocator(session="nr", readers=0)
    block = allocator.allocate(4096)
    with pytest.raises(dr.RingError):
        DisplayRingReader(block, create_reader_state(allocator, 1), PublicationLock(), 1)


# ── a stuck or dead peer ──────────────────────────────────────────────

def test_a_lock_that_stays_taken_costs_the_writer_a_dropped_frame_not_a_wait():
    ring = Ring(lock_timeout=0.005)
    ring.writer.publish(ring.frame(1))
    ring.lock.acquire(1.0)                                              # somebody sits in the critical section
    try:
        t0 = time.perf_counter()
        results = [ring.writer.publish(ring.frame(2)) for _ in range(10)]
        elapsed = time.perf_counter() - t0
    finally:
        ring.lock.release()
    assert results == [BUSY] * 10 and elapsed < 0.5                     # ~5 ms each, not forever
    assert ring.writer.counters()["dropped_busy"] == 10
    assert ring.writer.publish(ring.frame(3)) == PUBLISHED               # and it recovers
    assert int(ring.reader.read().image[0, 0]) == 3


def test_a_reader_that_died_holding_the_lock_is_noticed_and_the_lock_released():
    """Cross-process: the reader is killed inside its critical section (the lock stays taken for good)."""
    lock = PublicationLock.shared(SPAWN)
    allocator = SharedBlockAllocator(session="dr", readers=1)
    writer = DisplayRingWriter.create(allocator, 1 << 16, lock, lock_timeout=0.002)
    parent, child = SPAWN.Pipe()
    proc = SPAWN.Process(target=pp.reader_dies_holding_lock, args=(child, lock, writer.epoch), daemon=True)
    proc.start()
    writer.attach_reader(attach_block(BlockHandle.decode(parent.recv())))
    assert writer.publish(np.ones((4, 4), np.uint16)) == PUBLISHED
    parent.send("die")
    proc.join(30)
    assert proc.exitcode == 0
    results = [writer.publish(np.ones((4, 4), np.uint16)) for _ in range(40)]
    assert results[0] == BUSY and PUBLISHED in results                  # busy while it could be alive, then recovered
    assert results.index(PUBLISHED) >= 19                                # (it waits for 20 failures before judging)
    assert all(r == PUBLISHED for r in results[results.index(PUBLISHED):])


def test_a_writer_that_died_holding_the_lock_is_reported_to_the_reader():
    lock = PublicationLock.shared(SPAWN)
    parent, child = SPAWN.Pipe()
    proc = SPAWN.Process(target=pp.ring_writer_dies_holding_lock, args=(child, lock), daemon=True)
    proc.start()
    hello = parent.recv()
    block = attach_block(BlockHandle.decode(hello["handle"]))
    state = create_reader_state(SharedBlockAllocator(session="wd", readers=0), hello["epoch"])
    reader = DisplayRingReader(block, state, lock, hello["epoch"])
    first = reader.read()                                               # the writer is alive: a normal read
    assert first is not None and int(first.image[0, 0]) == 3
    parent.send("die")
    proc.join(30)
    assert proc.exitcode == 0 and not reader.writer_alive()
    with pytest.raises(WriterGone):
        reader.read(timeout=0.05)


def test_the_writers_identity_is_the_one_in_the_header():
    ring = Ring()
    pid, _ = shm.own_stamp()
    assert int(ring.writer._layout.words[dr.H_PID]) == pid and ring.reader.writer_alive()


# ── cross-process integrity (the same code to run on the Orin: tools/ring_stress.py) ────────────

@pytest.mark.parametrize("options", [
    dict(rate_hz=0.0, read_ms=0.0),                  # flat out on both sides
    dict(rate_hz=0.0, read_ms=15.0),                 # a slow reader: it sees only the newest of a very fast writer
    dict(rate_hz=250.0, read_ms=0.0, stall_ms=120.0),    # a reader that stalls after every frame
    dict(rate_hz=0.0, read_ms=0.0, check=False),     # no CRC: the pixel comparison alone still holds
], ids=["flat-out", "slow-reader", "stalling-reader", "no-crc"])
def test_every_frame_a_reader_gets_is_whole_and_in_order(options):
    report = ring_stress.run(seconds=2.5, shape=(120, 160), **options)
    assert report["ok"], report
    assert report["read"] > 5 and report["written"] >= report["read"]
    assert report["mismatched_frames"] == 0 and report["torn"] == 0 and report["stale"] == 0
    assert report["sequence_regressions"] == 0


def test_a_slow_reader_skips_frames_instead_of_slowing_the_writer():
    report = ring_stress.run(seconds=2.5, rate_hz=0.0, read_ms=40.0, shape=(120, 160))
    assert report["ok"] and report["skipped"] > 10 * report["read"], report
    assert report["writer_dropped_busy"] == 0
