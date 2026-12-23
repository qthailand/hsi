"""Shared-memory display ring: the newest display frame, from the acquisition process to the GUI (Phase 2B.2).

Display frames (<= 30 per second, ``(slit, wavelength bin)``) are *not* sent through a pipe: the writer copies
each into a slot of a shared block and publishes it; the reader **pulls** the newest one when it is ready.
Nothing queues, nothing blocks the writer, and a slow, stalled or dead reader costs the writer nothing.

Two blocks, because each side writes only what it owns (a reader mapping is read-only by design):

* the **ring block** (writer-owned): header, then ``nslots`` (>= 3) slots, each a small header + the pixels;
* the **reader state block** (reader-owned, one page): which slot the reader is copying (``pinned``) and its counters.

**Protocol** (``lock`` is the :class:`~modules.acquisition.journal.PublicationLock`, a ``multiprocessing`` lock handed
to both processes at ``spawn``; its acquire/release are the memory barriers, as in the journal):

writer ``publish``
    1. pick a slot that is neither ``latest`` nor the slot the reader had pinned when we last looked;
    2. write the pixels and the slot header there (**outside** the lock), CRC of the pixels included;
    3. take the lock (bounded wait): ``latest = slot``, ``seq = seq + 1``; read ``pinned`` (for the next pick); release.
    If the lock cannot be had in a few ms the frame is *dropped* (counted), never waited for.

reader ``read``
    1. take the lock: read ``latest`` and ``seq``; nothing new -> release and return ``None``; else ``pinned = latest``; release;
    2. copy the slot, then check: slot ``seq`` is the one announced, the header check, and the pixel CRC;
    3. take the lock again: ``pinned = none``; release.

With 3 slots one is ``latest``, at most one is pinned, so one is always free: **the writer never waits for the
reader**. A pinned slot is never written (the pin is stored under the lock, before the writer's next publish takes
it); the CRC and the slot ``seq`` are a second line that turns any violation (a bug, a weak-memory surprise on
aarch64) into a counted, dropped frame instead of a torn picture. On x86 the lock is not even needed for this; on
aarch64 it is what orders the stores, and that is *argued here, observed only on the Orin* (``tools/ring_stress.py``).

**Generation.** Every ring has an ``epoch`` (random 62 bits, new per ring: a restart of the acquisition process or a
resize makes a new ring). A reader is bound to one epoch and refuses any other (:class:`GenerationMismatch`), so a
frame of a dead process or of a replaced ring can never be shown as current.

**Dead peers.** Every wait is bounded. The writer, when the lock stays taken, looks at the reader's process identity
and releases a lock a *dead reader* holds (its critical section only reads/pins; the pin is then void). The reader
reports :class:`WriterGone` when the writer's process is gone. Neither side ever waits on a peer without a timeout.

Data conventions:
    Frames are 2-D arrays of ``uint8/16/32``, ``int16/32/64``, ``float32/64`` or ``bool``; the reader gets a private copy.
    ``timestamp`` is the engine's frame time (seconds, its clock); ``publish_ns`` is ``perf_counter_ns`` of the
    publication (one clock for both processes), so ``read_ns - publish_ns`` is the display latency.

Threading:
    One writer thread, one reader thread (the reader may change threads between calls, not within one).
"""
from __future__ import annotations

import secrets
import time
import zlib
from dataclasses import dataclass

import numpy as np

from . import shm_backend as shm
from .journal import PublicationLock

MAGIC = 0x4853445249_4E4731          # "HSDRING1"
VERSION = 1
HEADER_WORDS = 32
SLOT_HEADER_WORDS = 16
ALIGN = 64
MIN_SLOTS = 3
NO_SLOT = -1
LOCK_TIMEOUT_S = 0.005               # the writer's longest wait for the lock: a frame is dropped rather than waited for
READER_LOCK_TIMEOUT_S = 0.05

# ring header words
H_MAGIC, H_VERSION, H_EPOCH, H_NSLOTS, H_SLOT_BYTES, H_STRIDE, H_PID, H_START = range(8)
H_LATEST, H_SEQ, H_PUBLISHED, H_DROP_BUSY, H_DROP_OVERSIZE, H_DROP_UNSUPPORTED, H_LAST_PUBLISH_NS = range(8, 15)
# slot header words
S_SEQ, S_ROWS, S_COLS, S_DTYPE, S_NBYTES, S_CRC, S_PUBLISH_NS, S_FPS, S_TIMESTAMP, S_CHECK = range(10)
# reader state words
R_MAGIC, R_EPOCH, R_PINNED, R_PIN_SEQ, R_PID, R_START, R_READS, R_TORN, R_STALE, R_LOCK_TIMEOUTS, R_LAST_SEQ = range(11)
STATE_WORDS = 16
STATE_MAGIC = 0x4853445253_5431     # "HSDRST1"

_DTYPES = {1: np.uint8, 2: np.uint16, 3: np.int16, 4: np.uint32, 5: np.int32, 6: np.float32, 7: np.float64,
           8: np.int64, 9: np.bool_}
_CODES = {np.dtype(t): c for c, t in _DTYPES.items()}

PUBLISHED, BUSY, OVERSIZE, UNSUPPORTED = "published", "busy", "oversize", "unsupported"


class RingError(RuntimeError):
    """The ring cannot be used as asked."""


class GenerationMismatch(RingError):
    """The block is another ring than the one this reader was bound to (an older or newer generation)."""


class WriterGone(RingError):
    """The writer's process is gone (or its lock can never be taken): nothing newer will come."""


@dataclass(frozen=True)
class RingFrame:
    """One frame read from the ring (``image`` is the reader's own copy)."""

    image: np.ndarray
    fps: float
    timestamp: float
    seq: int
    epoch: int
    publish_ns: int
    read_ns: int

    @property
    def latency_ns(self) -> int:
        """Publication to the end of the copy, on the shared ``perf_counter_ns`` clock."""
        return self.read_ns - self.publish_ns


def _round_up(value: int, step: int = ALIGN) -> int:
    return (int(value) + step - 1) // step * step


def slot_stride(slot_bytes: int) -> int:
    """Bytes of one slot: its header and the pixels, each 64-byte aligned."""
    return SLOT_HEADER_WORDS * 8 + _round_up(slot_bytes)


def ring_nbytes(nslots: int, slot_bytes: int) -> int:
    """Bytes of a ring block."""
    return HEADER_WORDS * 8 + int(nslots) * slot_stride(slot_bytes)


def new_epoch() -> int:
    """A fresh generation number (62 random bits, never 0)."""
    return secrets.randbits(62) | 1


def _header_check(words: np.ndarray) -> int:
    return zlib.crc32(words[S_ROWS:S_CHECK].tobytes()) & 0x7FFFFFFF      # not the seq: that word is stored last


class _Layout:
    """Views over a ring block (shared by both sides; the reader's are read-only)."""

    def __init__(self, block):
        u8 = block._u8
        self.words = u8[:HEADER_WORDS * 8].view(np.int64)
        if int(self.words[H_MAGIC]) != MAGIC or int(self.words[H_VERSION]) != VERSION:
            raise RingError("not a display ring (or another version)")
        self.nslots = int(self.words[H_NSLOTS])
        self.slot_bytes = int(self.words[H_SLOT_BYTES])
        self.stride = int(self.words[H_STRIDE])
        self.epoch = int(self.words[H_EPOCH])
        base = HEADER_WORDS * 8
        self.slot_words = []
        self.slot_floats = []
        self.slot_data = []
        for k in range(self.nslots):
            start = base + k * self.stride
            head = u8[start:start + SLOT_HEADER_WORDS * 8]
            self.slot_words.append(head.view(np.int64))
            self.slot_floats.append(head.view(np.float64))
            data = start + SLOT_HEADER_WORDS * 8
            self.slot_data.append(u8[data:data + self.slot_bytes])


# ══════════════════════════════════════════════════════════════
#  Writer
# ══════════════════════════════════════════════════════════════

class DisplayRingWriter:
    """The writing side (the acquisition process). Create with :meth:`create`.

    Args:
        lock: The shared publication lock (``PublicationLock.shared()`` handed at spawn; a thread lock in one process).
        check: Store a CRC of every frame's pixels (the reader verifies it). Costs one pass over the frame.
        lock_timeout: Longest wait for the lock, seconds; a frame is dropped (``busy``) when it cannot be had.
    """

    def __init__(self, block, lock: PublicationLock, check: bool = True, lock_timeout: float = LOCK_TIMEOUT_S):
        self.block = block
        self.lock = lock
        self.check = bool(check)
        self.lock_timeout = float(lock_timeout)
        self._layout = _Layout(block)
        self.epoch = self._layout.epoch
        self.nslots = self._layout.nslots
        self.slot_bytes = self._layout.slot_bytes
        self._seq = int(self._layout.words[H_SEQ])
        self._latest = NO_SLOT
        self._avoid = NO_SLOT                  # the slot the reader had pinned at the last publication
        self._state = None                     # the reader's state block (read-only), once it attached
        self._busy_run = 0
        self.publish_ns = []                   # duration of each publish (ns), bounded
        self._closed = False

    @classmethod
    def create(cls, allocator, slot_bytes: int, lock: PublicationLock, nslots: int = MIN_SLOTS,
               epoch: int | None = None, **options) -> "DisplayRingWriter":
        """Allocate a ring block from ``allocator`` and initialise it (nothing published yet)."""
        if nslots < MIN_SLOTS:
            raise ValueError(f"a ring needs at least {MIN_SLOTS} slots")
        slot_bytes = _round_up(max(int(slot_bytes), ALIGN))
        block = allocator.allocate(ring_nbytes(nslots, slot_bytes))
        words = block._u8[:HEADER_WORDS * 8].view(np.int64)
        words[:] = 0
        pid, start = shm.own_stamp()
        words[H_VERSION] = VERSION
        words[H_EPOCH] = int(epoch) if epoch is not None else new_epoch()
        words[H_NSLOTS] = int(nslots)
        words[H_SLOT_BYTES] = slot_bytes
        words[H_STRIDE] = slot_stride(slot_bytes)
        words[H_PID], words[H_START] = int(pid), int(start or 0)
        words[H_LATEST] = NO_SLOT
        words[H_MAGIC] = MAGIC                 # last: a block without it is not a ring yet
        return cls(block, lock, **options)

    @property
    def handle(self):
        """The block's handle (what the reader attaches by)."""
        return self.block.handle

    # -- reader's state ---------------------------------------------------------------------
    def attach_reader(self, state_block) -> None:
        """Start honouring the reader's pin. ``state_block`` is the reader's (attached, read-only) state block."""
        words = state_block._u8[:STATE_WORDS * 8].view(np.int64)
        if int(words[R_MAGIC]) != STATE_MAGIC or int(words[R_EPOCH]) != self.epoch:
            raise GenerationMismatch("the reader state belongs to another ring")
        self._state = words
        self._state_block = state_block

    @property
    def reader_attached(self) -> bool:
        return self._state is not None

    def _pinned(self) -> int:
        return int(self._state[R_PINNED]) if self._state is not None else NO_SLOT

    def _reader_dead(self) -> bool:
        if self._state is None:
            return False
        pid, start = int(self._state[R_PID]), int(self._state[R_START])
        return pid > 0 and not shm.owner_alive(pid, start)

    # -- publish ------------------------------------------------------------------------------
    def _pick(self) -> int:
        for k in range(self.nslots):
            if k != self._latest and k != self._avoid:
                return k
        return NO_SLOT                         # cannot happen with >= 3 slots

    def publish(self, image, fps: float = 0.0, timestamp: float = 0.0) -> str:
        """Copy ``image`` into the ring and make it the newest frame.

        Returns:
            ``"published"``; ``"busy"`` (the lock was not free in time: this frame is dropped); ``"oversize"`` (does
            not fit a slot: the caller makes a bigger ring); ``"unsupported"`` (not a 2-D array of a known dtype).
        """
        t0 = time.perf_counter_ns()
        if self._closed:
            raise RingError("the ring is closed")
        words = self._layout.words
        array = image if isinstance(image, np.ndarray) else np.asarray(image)
        if array.ndim != 2 or array.dtype not in _CODES:
            words[H_DROP_UNSUPPORTED] += 1
            return UNSUPPORTED
        if array.nbytes > self.slot_bytes:
            words[H_DROP_OVERSIZE] += 1
            return OVERSIZE
        slot = self._pick()
        seq = self._seq + 1
        head, floats = self._layout.slot_words[slot], self._layout.slot_floats[slot]
        data = self._layout.slot_data[slot]
        # (the slot is neither latest nor pinned: nobody reads it)
        head[S_SEQ] = -1                       # marks the slot "being written": a stale reader sees it is not seq
        target = data[:array.nbytes].view(array.dtype).reshape(array.shape)
        np.copyto(target, array)
        head[S_ROWS], head[S_COLS] = array.shape
        head[S_DTYPE] = _CODES[array.dtype]
        head[S_NBYTES] = array.nbytes
        head[S_CRC] = zlib.crc32(data[:array.nbytes]) if self.check else 0
        head[S_PUBLISH_NS] = time.perf_counter_ns()
        floats[S_FPS], floats[S_TIMESTAMP] = float(fps), float(timestamp)
        head[S_CHECK] = _header_check(head)
        head[S_SEQ] = seq
        if not self.lock.acquire(self.lock_timeout):
            words[H_DROP_BUSY] += 1
            self._busy_run += 1
            if self._busy_run >= 20 and self._reader_dead():
                self.lock.force_release()      # a dead reader held it: its critical section only pinned a slot
                self._avoid = NO_SLOT
                self._busy_run = 0
            return BUSY
        try:
            self._busy_run = 0
            words[H_LATEST] = slot
            words[H_SEQ] = seq
            words[H_PUBLISHED] += 1
            words[H_LAST_PUBLISH_NS] = int(head[S_PUBLISH_NS])
            self._avoid = self._pinned()
        finally:
            self.lock.release()
        self._seq, self._latest = seq, slot
        if len(self.publish_ns) < 100_000:
            self.publish_ns.append(time.perf_counter_ns() - t0)
        return PUBLISHED

    # -- observation --------------------------------------------------------------------------
    @property
    def seq(self) -> int:
        """Sequence number of the newest published frame (0 before the first)."""
        return self._seq

    @property
    def published(self) -> int:
        """Frames published so far."""
        return int(self._layout.words[H_PUBLISHED])

    def counters(self) -> dict:
        """Writer's counters (small, plain: they go into the heartbeat)."""
        w = self._layout.words
        recent = sorted(self.publish_ns[-2000:])
        cost = ({"publish_us_p50": round(recent[len(recent) // 2] / 1e3, 1),
                 "publish_us_p99": round(recent[int(len(recent) * 0.99)] / 1e3, 1),
                 "publish_us_max": round(recent[-1] / 1e3, 1)} if recent else {})
        return {"epoch": self.epoch, "bytes": ring_nbytes(self.nslots, self.slot_bytes), "published": int(w[H_PUBLISHED]),
                "dropped_busy": int(w[H_DROP_BUSY]),
                "dropped_oversize": int(w[H_DROP_OVERSIZE]), "dropped_unsupported": int(w[H_DROP_UNSUPPORTED]),
                "reader_attached": self.reader_attached, **cost}

    def close(self) -> None:
        """Release the block (the name is removed; a reader that mapped it keeps a valid mapping)."""
        if self._closed:
            return
        self._closed = True
        self._state = None
        self.block.release()


# ══════════════════════════════════════════════════════════════
#  Reader
# ══════════════════════════════════════════════════════════════

def create_reader_state(allocator, epoch: int):
    """The reader's state block for ring ``epoch`` (reader-owned, one page); its handle goes to the writer."""
    block = allocator.allocate(STATE_WORDS * 8)
    words = block._u8[:STATE_WORDS * 8].view(np.int64)
    words[:] = 0
    pid, start = shm.own_stamp()
    words[R_EPOCH] = int(epoch)
    words[R_PINNED] = NO_SLOT
    words[R_PIN_SEQ] = -1
    words[R_PID], words[R_START] = int(pid), int(start or 0)
    words[R_LAST_SEQ] = -1
    words[R_MAGIC] = STATE_MAGIC
    return block


class DisplayRingReader:
    """The reading side (the GUI process): ``read()`` returns the newest frame not read yet, or ``None``.

    Args:
        ring_block: The attached ring block (read-only, or the writer's own in one process).
        state_block: This reader's state block (:func:`create_reader_state`).
        lock: The shared publication lock.
        epoch: The generation this reader is bound to; another ring's frames are refused.
    """

    def __init__(self, ring_block, state_block, lock: PublicationLock, epoch: int):
        self.ring_block = ring_block
        self.state_block = state_block
        self.lock = lock
        self._layout = _Layout(ring_block)
        if self._layout.epoch != int(epoch):
            raise GenerationMismatch(f"ring generation {self._layout.epoch}, expected {epoch}")
        self.epoch = int(epoch)
        self._state = state_block._u8[:STATE_WORDS * 8].view(np.int64)
        self.last_seq = -1
        self._writer = (int(self._layout.words[H_PID]), int(self._layout.words[H_START]))
        self.latencies_ns = []

    def writer_alive(self) -> bool:
        """False once the writer's process is gone."""
        pid, start = self._writer
        return pid <= 0 or shm.owner_alive(pid, start)

    def _count(self, index: int) -> None:
        self._state[index] += 1

    def _unpin(self) -> None:
        for _ in range(3):
            if self.lock.acquire(READER_LOCK_TIMEOUT_S):
                try:
                    self._state[R_PINNED] = NO_SLOT
                finally:
                    self.lock.release()
                return
        # the lock stayed taken: the pin stays (conservative: the writer just cannot use that slot) until the next read

    def read(self, timeout: float = READER_LOCK_TIMEOUT_S) -> RingFrame | None:
        """The newest frame published since the last one returned, copied; ``None`` when there is none (or it was lost).

        Raises:
            GenerationMismatch: the writer's block is another generation than this reader's.
            WriterGone: nothing can be read because the writer's process is gone while the lock stays taken.
        """
        words = self._layout.words
        if int(words[H_EPOCH]) != self.epoch:
            raise GenerationMismatch("the ring was replaced")
        if not self.lock.acquire(timeout):
            self._count(R_LOCK_TIMEOUTS)
            if not self.writer_alive():
                raise WriterGone("the writer is gone and its lock was never released")
            return None
        try:
            latest, seq = int(words[H_LATEST]), int(words[H_SEQ])
            if latest == NO_SLOT or seq == self.last_seq:
                return None
            self._state[R_PINNED] = latest
            self._state[R_PIN_SEQ] = seq
        finally:
            self.lock.release()
        try:
            return self._copy(latest, seq)
        finally:
            self._unpin()

    def _copy(self, slot: int, seq: int) -> RingFrame | None:
        layout = self._layout
        head = layout.slot_words[slot]
        header = head.copy()
        floats = header.view(np.float64)       # fps / timestamp from the validated copy, not from the live slot
        fps, timestamp = float(floats[S_FPS]), float(floats[S_TIMESTAMP])
        if int(header[S_SEQ]) != seq:
            self._count(R_STALE)               # the slot is not the frame announced: never trust it
            return None
        if int(header[S_CHECK]) != _header_check(header):
            self._count(R_TORN)
            return None
        rows, cols, nbytes = int(header[S_ROWS]), int(header[S_COLS]), int(header[S_NBYTES])
        dtype = _DTYPES.get(int(header[S_DTYPE]))
        if dtype is None or rows < 0 or cols < 0 or nbytes > layout.slot_bytes or rows * cols * np.dtype(dtype).itemsize != nbytes:
            self._count(R_TORN)
            return None
        data = layout.slot_data[slot]
        image = np.empty((rows, cols), dtype)
        image.view(np.uint8).reshape(-1)[:] = data[:nbytes]
        if int(head[S_SEQ]) != seq:
            self._count(R_STALE)               # overwritten while copying
            return None
        crc = int(header[S_CRC])
        if crc and (zlib.crc32(image.view(np.uint8).reshape(-1)) & 0xFFFFFFFF) != crc:
            self._count(R_TORN)
            return None
        read_ns = time.perf_counter_ns()
        self.last_seq = seq
        self._state[R_LAST_SEQ] = seq
        self._count(R_READS)
        frame = RingFrame(image, fps, timestamp, seq, self.epoch, int(header[S_PUBLISH_NS]), read_ns)
        if len(self.latencies_ns) < 100_000:
            self.latencies_ns.append(frame.latency_ns)
        return frame

    def counters(self) -> dict:
        """Reader's counters: frames read, torn (CRC / header), stale (overwritten), lock timeouts."""
        s = self._state
        return {"reads": int(s[R_READS]), "torn": int(s[R_TORN]), "stale": int(s[R_STALE]),
                "lock_timeouts": int(s[R_LOCK_TIMEOUTS]), "last_seq": int(s[R_LAST_SEQ])}

    def close(self) -> None:
        """Let go of the blocks (mappings go with the last view)."""
        self.ring_block.release()
        self.state_block.release()


__all__ = ["BUSY", "DisplayRingReader", "DisplayRingWriter", "GenerationMismatch", "LOCK_TIMEOUT_S", "MIN_SLOTS", "OVERSIZE",
           "PUBLISHED", "RingError", "RingFrame", "UNSUPPORTED", "WriterGone", "create_reader_state", "new_epoch",
           "ring_nbytes", "slot_stride"]
