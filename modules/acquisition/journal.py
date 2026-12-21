"""Publication journal of a scan (Phase 2A.3): per-frame metadata published to another process.

A journal lives in **one block** (any block of the allocator in use: process-local or shared) and
is written by one process (the *writer*, the acquisition side) and read by others (*readers*, the
GUI side). Frames themselves stay in the frame blocks; the journal says which rows of them exist,
and carries each frame's metadata. A scan is append-only, so a row, once published, never changes:
a reader needs only the number of published rows.

Layout (little-endian ``int64`` words, everything 8-byte aligned; see :class:`Layout`)::

    header   64 words: static fields (magic, version, capacity, writer identity, ...), the *commit
                       record* (committed rows, arena bytes, sequence, state, check), the shadow
                       copy of committed, heartbeat, lock holder, writer counters
    schema   JSON names of the user columns (the block is self-describing)
    rows     int64[capacity, ncols]  user columns, then row, payload_off, payload_len, payload_crc, check
    arena    bytes: variable-size payloads (e.g. a compact saturation record), 8-byte aligned

**Publication protocol** (one frame; ``stage`` then ``publish``):

1. the caller writes the frame into its slot of a frame block (before anything below);
2. :meth:`JournalWriter.stage` writes the payload into the arena, then the row, **its check word last**;
3. :meth:`JournalWriter.publish` takes the *publication lock*, writes the commit record
   (``committed = n + 1``) and the shadow copy, stamps the heartbeat and releases the lock.

**Memory ordering.** Python cannot issue a memory barrier, so none is assumed: the publication lock
is the barrier. Lock *release* orders everything the writer stored before it (the frame, the
payload, the row, the commit record) before the release itself; lock *acquire* orders everything
the reader loads after it behind the acquire. A reader therefore reads the commit record **inside**
the lock and the rows it names afterwards, lock-free: every row below ``committed`` was stored
before the release the reader synchronised with. That holds on x86 (strong ordering, it also holds
without the lock) and on aarch64 (weak ordering, where it does not). The locks used (``sem_wait`` /
``sem_post`` on Linux, a semaphore on Windows) carry acquire / release semantics by definition.
This is argued, not observed: a PC cannot show a violation, so the stress and litmus tools
(``tools/journal_stress.py``) are the evidence to collect on the Orin.

**Crash consistency.** A process killed at any instruction leaves the block holding a *prefix of
the stores it executed, in program order* (retired stores drain, unretired ones vanish). Hence:

* a row with a valid check word is complete (its check was stored last);
* a published row is valid (its row was stored before the commit record);
* the commit record carries its own check, so a record torn by the kill is recognised;
* ``committed`` and its shadow copy differ by at most one publication.

:func:`recover` turns that into the **last known safe commit**: the longest prefix of rows that
all validate (row check, row ordinal, payload bounds and CRC), bounded by what was published.
Rows that were complete but never published are reported separately (``tail_rows``). The frame
bytes are not checksummed (that would cost a pass over every frame); they are covered by order.

**A dead lock holder.** ``multiprocessing`` locks are not robust: a process killed while holding one
leaves it locked for good. Nobody waits for it: every acquire has a timeout, the reader decides
"writer dead" from the writer's process identity (never from the lock), and reads lock-free what
the rules above make safe. A reader never releases the lock. The writer may (``holder_is_dead``)
release a lock that a *dead reader* holds: a reader's critical section only reads, so that is safe.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import zlib
from dataclasses import dataclass, field

import numpy as np

from . import shm_backend as shm

logger = logging.getLogger(__name__)

# ── constants ───────────────────────────────────────────────────────────────────────

MAGIC = 0x48534A524E4C31               # "HSJRNL1" as a number: any other word here is not a journal
VERSION = 1
NONE = -(2 ** 63)                      # ``None`` in an int64 column (camera stamp, frame id, ...)
HEADER_WORDS = 64
SCHEMA_WORDS = 128                     # 1 KiB of JSON names
SYSTEM_COLUMNS = ("row", "payload_off", "payload_len", "payload_crc", "check")
MAX_USER_COLUMNS = 48
ALIGN = 8
_WAIT_SLICE_S = 0.01                 # longest single blocking wait on the lock (see PublicationLock.acquire)

# header word indices
H_MAGIC, H_VERSION, H_CAPACITY, H_ARENA, H_NUSER, H_GENERATION = 0, 1, 2, 3, 4, 5
H_WRITER_PID, H_WRITER_START, H_SCHEMA_ID, H_CREATED_NS, H_SCHEMA_LEN, H_STATIC_CHECK = 6, 7, 8, 9, 10, 11
H_COMMITTED, H_ARENA_USED, H_SEQ, H_STATE, H_RECORD_CHECK = 16, 17, 18, 19, 20     # the commit record
H_SHADOW, H_HEARTBEAT, H_HOLDER = 21, 22, 23
H_STAGED, H_STALLS, H_REPAIRS, H_REASON, H_ARENA_STAGED = 24, 25, 26, 27, 28
STATIC_WORDS = 11                      # words 0..10 are covered by H_STATIC_CHECK

STATE_INIT, STATE_OPEN, STATE_SEALED, STATE_ABORTED = 0, 1, 2, 3
STATE_NAMES = {STATE_INIT: "init", STATE_OPEN: "open", STATE_SEALED: "sealed", STATE_ABORTED: "aborted"}

ROLE_WRITER = 1                        # in H_HOLDER: ``pid << 8 | role`` of whoever is in the critical section

#: Columns of a scan recording (what ``ScanRecorder`` keeps per frame). The schema is data stored in
#: the block, so Phase 2A.4 can extend it without touching the layout.
SCAN_SCHEMA = ("camera_ns", "host_ns", "frame_id", "op_ns", "proc_ns", "flags", "rec_slot", "raw_slot",
               "rc_clipped", "rc_near", "rc_level", "rc_pixels", "rc_profile")
F_OP_GROWING, F_PROC_GROWING, F_LATE, F_SAT_DROPPED, F_FRAME_OFF_SLOT = 1, 2, 4, 8, 16

M64 = (1 << 64) - 1


class JournalError(RuntimeError):
    """Base class of the journal's errors."""


class JournalCorrupt(JournalError):
    """The block is not a valid journal, or published data failed its integrity check."""


class JournalFull(JournalError):
    """No row left (``capacity``)."""


class ArenaFull(JournalError):
    """No room for the payload in the arena."""


class JournalClosed(JournalError):
    """The journal was sealed or aborted (or the writer is not in the open state)."""


# ── checks ───────────────────────────────────────────────────────────────────────────

def _to_i64(x: int) -> int:
    x &= M64
    return x - (1 << 64) if x >= 1 << 63 else x


def _mix64(x: int) -> int:
    x &= M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def commit_check(committed: int, arena_used: int, seq: int, state: int, generation: int) -> int:
    """Check word of a commit record (a record torn by a kill, or damaged, does not match)."""
    h = 0x4A4F55524E414C31
    for value in (committed, arena_used, seq, state, generation):
        h = _mix64(h ^ (value & M64))
    return _to_i64(h)


_MULTS: dict = {}


def _multipliers(n: int) -> np.ndarray:
    """``n`` odd 64-bit multipliers (splitmix64 of the column index): a change of any one column
    changes the row's check, and two columns cannot cancel each other except by 2**-64 chance."""
    cached = _MULTS.get(n)
    if cached is None:
        out, z = [], 0x6A09E667F3BCC908
        for _ in range(n):
            z = (z + 0x9E3779B97F4A7C15) & M64
            out.append(_mix64(z) | 1)
        cached = _MULTS[n] = np.array(out, dtype=np.uint64)
    return cached


def row_checks(matrix: np.ndarray, generation: int) -> np.ndarray:
    """Check words (``int64``) of the rows in ``matrix`` (``(k, ncols - 1)``: every column but the
    check, the row ordinal among them). A row of zeros (memory never written) never checks out."""
    mults = _multipliers(matrix.shape[1])
    with np.errstate(over="ignore"):
        u = np.ascontiguousarray(matrix, dtype=np.int64).view(np.uint64) * mults
        u ^= u >> np.uint64(32)
        h = np.bitwise_xor.reduce(u, axis=1) if u.shape[0] else np.zeros(0, np.uint64)
        h ^= np.uint64((generation * 0xD6E8FEB86659FD93 + 0x2545F4914F6CDD1D) & M64)
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return h.view(np.int64)


# ══════════════════════════════════════════════════════════════
#  Locks
# ══════════════════════════════════════════════════════════════

class PublicationLock:
    """The lock that makes a publication an atomic, ordered step.

    ``PublicationLock()`` is an in-process lock (one process, writer and reader threads);
    ``PublicationLock.shared()`` a ``multiprocessing`` lock, which must be created by the parent and
    handed to the processes at ``spawn`` (it is picklable only then). Every acquire takes a timeout.
    """

    def __init__(self, lock=None):
        self._lock = threading.Lock() if lock is None else lock

    @classmethod
    def shared(cls, ctx=None) -> "PublicationLock":
        import multiprocessing
        return cls((ctx or multiprocessing.get_context("spawn")).Lock())

    def acquire(self, timeout: float) -> bool:
        """Take the lock, waiting at most ``timeout`` seconds (nan / negative = do not wait).

        The wait is a loop of short slices against a *monotonic* deadline: the lock's own timeout is an
        absolute wall-clock time on Linux (``sem_timedwait``), so one long wait would follow a clock step
        (NTP after boot on a board without an RTC). A step now costs at most one slice. Any ``timeout``
        is accepted (``inf`` included; the underlying lock would raise ``OverflowError``).
        """
        lock = self._lock
        try:
            wait = float(timeout)
        except (TypeError, ValueError):
            wait = 0.0
        if lock.acquire(False):
            return True
        if not wait > 0.0:
            return False
        deadline = time.monotonic() + wait
        while True:
            left = deadline - time.monotonic()
            if left <= 0.0:
                return False
            if lock.acquire(True, min(left, _WAIT_SLICE_S)):
                return True

    def release(self) -> None:
        self._lock.release()

    def force_release(self) -> bool:
        """Release a lock whose holder is known to be dead. ``False`` when it was not held."""
        try:
            self._lock.release()
            return True
        except (ValueError, RuntimeError):
            return False


# ══════════════════════════════════════════════════════════════
#  Schema and layout
# ══════════════════════════════════════════════════════════════

class JournalSchema:
    """The user columns of a journal (``int64`` each); the system columns follow them."""

    def __init__(self, columns=SCAN_SCHEMA):
        names = tuple(str(c) for c in columns)
        if len(set(names)) != len(names) or set(names) & set(SYSTEM_COLUMNS):
            raise ValueError(f"duplicate or reserved column names: {names}")
        if not 1 <= len(names) <= MAX_USER_COLUMNS:
            raise ValueError(f"1..{MAX_USER_COLUMNS} columns, not {len(names)}")
        self.names = names
        self.nuser = len(names)
        self.ncols = self.nuser + len(SYSTEM_COLUMNS)
        self.index = {n: i for i, n in enumerate(names + SYSTEM_COLUMNS)}
        self.c_row, self.c_off, self.c_len, self.c_crc, self.c_check = range(self.nuser, self.ncols)
        self.json = json.dumps(list(names), separators=(",", ":")).encode()
        if len(self.json) > SCHEMA_WORDS * 8:
            raise ValueError("column names do not fit the schema area")
        self.id = zlib.crc32(self.json)

    @classmethod
    def from_json(cls, data: bytes) -> "JournalSchema":
        return cls(json.loads(bytes(data).decode()))

    def pack(self, values, out: np.ndarray) -> None:
        """Fill ``out[:nuser]`` from a sequence (in column order) or a mapping; ``None`` is :data:`NONE`;
        a column missing from a mapping is ``None``."""
        if isinstance(values, dict):
            unknown = set(values) - set(self.names)
            if unknown:
                raise KeyError(f"unknown columns: {sorted(unknown)}")
            values = [values.get(n) for n in self.names]
        elif len(values) != self.nuser:
            raise ValueError(f"{len(values)} values for {self.nuser} columns")
        out[:self.nuser] = [NONE if v is None else v for v in values]


@dataclass(frozen=True)
class Layout:
    """Where everything is, in words of the block."""

    capacity: int
    arena_bytes: int
    ncols: int
    rows_word: int = field(init=False)
    arena_word: int = field(init=False)
    total_words: int = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "rows_word", HEADER_WORDS + SCHEMA_WORDS)
        object.__setattr__(self, "arena_word", self.rows_word + self.capacity * self.ncols)
        object.__setattr__(self, "total_words", self.arena_word + self.arena_bytes // ALIGN)

    @property
    def nbytes(self) -> int:
        """Size of the whole block in bytes."""
        return self.total_words * 8


def journal_nbytes(schema: JournalSchema, capacity: int, arena_bytes: int) -> int:
    """Bytes a block must have for a journal (the allocator rounds up to pages)."""
    return Layout(int(capacity), _round8(arena_bytes), schema.ncols).nbytes


def _round8(n: int) -> int:
    return (max(0, int(n)) + ALIGN - 1) // ALIGN * ALIGN


# ══════════════════════════════════════════════════════════════
#  Recovery
# ══════════════════════════════════════════════════════════════

@dataclass
class RecoveryReport:
    """What a journal can still be trusted for after its writer died (see :func:`recover`).

    Attributes:
        ok: The static header is valid (otherwise nothing is trusted: ``safe_rows == 0``).
        safe_rows: The *last known safe commit*: rows ``[0, safe_rows)`` are published and validated.
        tail_rows: Complete rows after it that were never published (the frame in flight when the
            writer died). Valid, but no reader could have seen them; adopting them is the caller's choice.
        claimed: The published count the header claimed (commit record, else shadow).
        record_valid: The commit record passed its own check.
        corrupt: A *published* row failed validation (``safe_rows < claimed``): data was damaged.
        first_bad: Index of the first row that failed validation, or ``None``.
        torn_row: The first row that failed validation holds some data: a row the writer was in the middle
            of writing (or damage), not just unwritten memory.
        died_holding_lock: The writer was inside its critical section (lock holder word).
        lock_stuck: Set by a reader that found the lock held for good by a dead writer (this also covers a
            kill between clearing the holder word and releasing the lock, which the word cannot show).
        abort_reason: The reason code of an aborted journal (0 otherwise).
        state: ``init`` / ``open`` / ``sealed`` / ``aborted`` as recorded.
        reason: Why ``ok`` is false, or a note.
    """

    ok: bool = False
    safe_rows: int = 0
    tail_rows: int = 0
    claimed: int = 0
    record_valid: bool = False
    corrupt: bool = False
    first_bad: int | None = None
    torn_row: bool = False
    died_holding_lock: bool = False
    lock_stuck: bool = False
    abort_reason: int = 0
    state: str = "init"
    reason: str = ""
    arena_used: int = 0

    def describe(self) -> str:
        if not self.ok:
            return f"journal unusable: {self.reason}"
        bits = [f"safe commit {self.safe_rows} rows"]
        if self.tail_rows:
            bits.append(f"{self.tail_rows} complete unpublished")
        if self.corrupt:
            bits.append(f"CORRUPT at row {self.first_bad} (claimed {self.claimed})")
        if not self.record_valid:
            bits.append("commit record torn (used the shadow copy)")
        if self.died_holding_lock or self.lock_stuck:
            bits.append("writer died holding the publication lock")
        if self.abort_reason:
            bits.append(f"abort reason {self.abort_reason}")
        bits.append(f"state {self.state}")
        return "; ".join(bits)


# ══════════════════════════════════════════════════════════════
#  Shared core
# ══════════════════════════════════════════════════════════════

class _Core:
    """Views over the block and the validation both sides use."""

    def __init__(self, block, layout: Layout, schema: JournalSchema, words: np.ndarray):
        self.block = block
        self.layout = layout
        self.schema = schema
        self._words = words
        self._h = words[:HEADER_WORDS]
        self.rows = words[layout.rows_word:layout.arena_word].reshape(layout.capacity, layout.ncols)
        self.arena = words[layout.arena_word:layout.total_words].view(np.uint8)
        self.capacity = layout.capacity
        self.arena_bytes = layout.arena_bytes

    # -- header --------------------------------------------------------------------------
    @staticmethod
    def _words_of(block) -> np.ndarray:
        return block.frames(block.nbytes // 8, (), np.int64)

    @staticmethod
    def _static_check(words: np.ndarray, schema_len: int) -> int:
        schema_bytes = words[HEADER_WORDS:HEADER_WORDS + SCHEMA_WORDS].view(np.uint8)[:schema_len].tobytes()
        return zlib.crc32(words[:STATIC_WORDS].tobytes() + schema_bytes)

    @classmethod
    def _parse(cls, block):
        """``(words, layout, schema)`` of the journal in ``block``; :class:`JournalCorrupt` otherwise."""
        words = cls._words_of(block)
        if words.size < HEADER_WORDS + SCHEMA_WORDS:
            raise JournalCorrupt("block too small for a journal header")
        h = words[:HEADER_WORDS]
        if int(h[H_MAGIC]) != MAGIC:
            raise JournalCorrupt("not a journal (bad magic)" if int(h[H_MAGIC]) else "journal not initialised")
        if int(h[H_VERSION]) != VERSION:
            raise JournalCorrupt(f"journal version {int(h[H_VERSION])} (this code reads {VERSION})")
        schema_len = int(h[H_SCHEMA_LEN])
        if not 0 < schema_len <= SCHEMA_WORDS * 8:
            raise JournalCorrupt("bad schema length")
        if int(h[H_STATIC_CHECK]) != cls._static_check(words, schema_len):
            raise JournalCorrupt("header check failed")
        try:
            schema = JournalSchema.from_json(words[HEADER_WORDS:HEADER_WORDS + SCHEMA_WORDS]
                                             .view(np.uint8)[:schema_len].tobytes())
        except (ValueError, TypeError) as exc:
            raise JournalCorrupt(f"bad schema: {exc}") from None
        if schema.id != int(h[H_SCHEMA_ID]) or schema.nuser != int(h[H_NUSER]):
            raise JournalCorrupt("schema does not match the header")
        capacity, arena = int(h[H_CAPACITY]), int(h[H_ARENA])
        if capacity <= 0 or arena < 0 or arena % ALIGN:
            raise JournalCorrupt("bad capacity or arena size")
        layout = Layout(capacity, arena, schema.ncols)
        if layout.total_words > words.size:
            raise JournalCorrupt("block smaller than its journal")
        return words, layout, schema

    @property
    def generation(self) -> int:
        """The generation counter (bumped by every ``reset``) a reader compares to notice a new recording."""
        return int(self._h[H_GENERATION])

    @property
    def writer_stamp(self) -> tuple:
        """``(pid, start time)`` of the writer, which identifies its process even after the pid is reused."""
        return int(self._h[H_WRITER_PID]), int(self._h[H_WRITER_START])

    # -- rows ----------------------------------------------------------------------------
    def valid_prefix(self, start: int, stop: int, payloads: bool = True) -> int:
        """Index of the first row in ``[start, stop)`` that fails validation, or ``stop``.

        A row is valid when its check word matches its columns (the row ordinal among them), and, if
        it has a payload, the payload lies inside the arena, is aligned, and matches its CRC.
        """
        s, gen, step = self.schema, self.generation, 16384
        for a in range(start, stop, step):
            b = min(stop, a + step)
            block = self.rows[a:b]
            ok = block[:, s.c_check] == row_checks(block[:, :s.c_check], gen)
            ok &= block[:, s.c_row] == np.arange(a, b, dtype=np.int64)
            if payloads:
                lens = block[:, s.c_len]
                offs = block[:, s.c_off]
                has = lens != 0
                bounds = (offs >= 0) & (lens >= 0) & (offs % ALIGN == 0) & (offs + lens <= self.arena_bytes)
                ok &= ~has | bounds
                if has.any():
                    for k in np.flatnonzero(has & ok):
                        off, length = int(offs[k]), int(lens[k])
                        if zlib.crc32(self.arena[off:off + length]) != int(block[k, s.c_crc]):
                            ok[k] = False
            if not ok.all():
                return a + int(np.argmin(ok))
        return stop

    def payload(self, row: int, verify: bool = True) -> bytes:
        """The payload bytes of ``row`` (``b""`` when it has none)."""
        s = self.schema
        off, length, crc = (int(self.rows[row, c]) for c in (s.c_off, s.c_len, s.c_crc))
        if length == 0:
            return b""
        if off < 0 or length < 0 or off % ALIGN or off + length > self.arena_bytes:
            raise JournalCorrupt(f"row {row}: payload outside the arena")
        data = self.arena[off:off + length].tobytes()
        if verify and zlib.crc32(data) != crc:
            raise JournalCorrupt(f"row {row}: payload CRC mismatch")
        return data

    # -- recovery ------------------------------------------------------------------------
    def recover(self, payloads: bool = True) -> RecoveryReport:
        """The last known safe commit of this journal, read without any lock (see the module doc).

        Only meaningful once the writer is dead (or the journal is sealed / aborted): for a live writer
        it is a consistent snapshot that may already be stale.
        """
        h = self._h
        report = RecoveryReport()
        words = list(h[H_COMMITTED:H_RECORD_CHECK + 1])
        committed, arena_used, seq, state, check = (int(w) for w in words)
        report.record_valid = (check == commit_check(committed, arena_used, seq, state, self.generation)
                               and 0 <= committed <= self.capacity and 0 <= arena_used <= self.arena_bytes
                               and state in STATE_NAMES)
        shadow = int(h[H_SHADOW])
        staged = int(h[H_STAGED])
        report.state = STATE_NAMES.get(state, "unknown") if report.record_valid else "unknown"
        report.arena_used = arena_used if report.record_valid else 0
        claimed = committed if report.record_valid else shadow
        claimed = min(max(claimed, 0), self.capacity)
        report.claimed = claimed
        holder = int(h[H_HOLDER])
        report.died_holding_lock = bool(holder) and (holder & 0xFF) == ROLE_WRITER
        report.abort_reason = int(h[H_REASON]) if report.state == "aborted" else 0
        # Scan on past anything the writer claimed: a row it finished but never published (the staging
        # hint is written after the row, so it can lag) is found by its own check. Unwritten memory
        # is zeros, which never validate, so the scan ends at the first row after the last complete one.
        upper = self.capacity
        valid = self.valid_prefix(0, upper, payloads)
        report.ok = True
        report.safe_rows = min(valid, claimed)
        report.tail_rows = max(0, valid - claimed)
        if valid < claimed:
            report.corrupt = True
            report.first_bad = valid
        elif valid < upper:
            report.first_bad = valid            # the first row that is not complete (or the end of the journal)
        if valid < upper:
            report.torn_row = bool(self.rows[valid].any())
        return report


# ══════════════════════════════════════════════════════════════
#  Writer
# ══════════════════════════════════════════════════════════════

class JournalWriter(_Core):
    """The writing side (one process, one thread at a time; calls are serialised internally).

    Create with :meth:`create`; per frame call :meth:`stage` (or :meth:`append`) and :meth:`publish`.
    ``hook(point, row)``, when set, is called at the named points of the protocol (``stage:start``,
    ``stage:payload``, ``stage:values``, ``stage:row``, ``stage:done``, ``publish:begin``,
    ``publish:locked``, ``publish:record``, ``publish:shadow``, ``publish:unlocking``, ``publish:released``): fault injection
    kills or stalls the process there; production leaves it ``None``.
    """

    def __init__(self, block, layout, schema, words, lock: PublicationLock, lock_timeout: float,
                 holder_is_dead):
        super().__init__(block, layout, schema, words)
        self._lock = lock
        self.lock_timeout = float(lock_timeout)
        self._holder_dead = holder_is_dead
        self._mutex = threading.Lock()
        self._staged = 0
        self._published = 0
        self._arena_top = 0
        self._seq = 0
        self._state = STATE_OPEN
        self._stalls = 0
        self._repairs = 0
        self._stall_logged = False
        self._scratch = np.zeros(schema.ncols, dtype=np.int64)
        self._token = (shm.own_stamp()[0] << 8) | ROLE_WRITER
        self.hook = None
        #: timings of the last calls (ns), for the latency tools
        self.last_lock_wait_ns = 0
        self.last_publish_ns = 0
        self.last_stage_ns = 0

    @classmethod
    def create(cls, block, schema: JournalSchema, capacity: int, arena_bytes: int, lock: PublicationLock,
               *, generation: int = 1, lock_timeout: float = 0.05, holder_is_dead=None,
               touch: bool = True) -> "JournalWriter":
        """Initialise a journal in a fresh ``block`` (zeroed memory, owner role).

        Args:
            block: A block of at least :func:`journal_nbytes` bytes.
            schema: The user columns.
            capacity: Rows. ``stage`` raises :class:`JournalFull` after that many.
            arena_bytes: Payload bytes (rounded up to 8).
            lock: The publication lock (shared with the readers).
            generation: Identifies this recording; it is part of every check, so rows of another
                generation (a stale journal) never validate here.
            lock_timeout: Seconds a publication waits for the lock before giving up (the rows stay
                staged; the next publication covers them).
            holder_is_dead: Optional ``() -> bool`` the owner answers "every reader that could hold the
                lock is dead" with; then a lock that stays held is released by the writer (a reader
                only reads inside it).
            touch: Write every page once so the writer never takes a page fault later.
        """
        if block.role != "owner":
            raise ValueError("a journal is created in a block this process owns")
        arena_bytes = _round8(arena_bytes)
        layout = Layout(int(capacity), arena_bytes, schema.ncols)
        if layout.capacity <= 0:
            raise ValueError("capacity must be positive")
        if block.nbytes < layout.nbytes:
            raise ValueError(f"block of {block.nbytes} bytes for a journal of {layout.nbytes}")
        if touch:
            block.touch()
        words = cls._words_of(block)
        h = words[:HEADER_WORDS]
        pid, start = shm.own_stamp()
        h[H_MAGIC] = MAGIC
        h[H_VERSION] = VERSION
        h[H_CAPACITY] = layout.capacity
        h[H_ARENA] = layout.arena_bytes
        h[H_NUSER] = schema.nuser
        h[H_GENERATION] = int(generation)
        h[H_WRITER_PID] = pid
        h[H_WRITER_START] = start
        h[H_SCHEMA_ID] = schema.id
        h[H_CREATED_NS] = time.perf_counter_ns()
        h[H_SCHEMA_LEN] = len(schema.json)
        words[HEADER_WORDS:HEADER_WORDS + SCHEMA_WORDS].view(np.uint8)[:len(schema.json)] = np.frombuffer(
            schema.json, dtype=np.uint8)
        h[H_STATIC_CHECK] = cls._static_check(words, len(schema.json))
        h[H_HEARTBEAT] = time.perf_counter_ns()
        journal = cls(block, layout, schema, words, lock, lock_timeout, holder_is_dead)
        journal._write_record(STATE_OPEN)           # the journal exists (open, empty) from here on
        return journal

    # -- state ---------------------------------------------------------------------------
    @property
    def staged(self) -> int:
        """Rows written (complete), published or not."""
        return self._staged

    @property
    def published(self) -> int:
        """Rows visible to readers."""
        return self._published

    @property
    def unpublished(self) -> int:
        """Rows staged but not yet published."""
        return self._staged - self._published

    @property
    def state(self) -> str:
        """The journal's state by name (open, sealed, aborted...)."""
        return STATE_NAMES[self._state]

    @property
    def stalls(self) -> int:
        """Publications that found the lock held for longer than ``lock_timeout``."""
        return self._stalls

    @property
    def repairs(self) -> int:
        """Locks released because their (dead) holder never did."""
        return self._repairs

    def _hook(self, point: str, row: int) -> None:
        hook = self.hook
        if hook is not None:
            hook(point, row)

    # -- rows ----------------------------------------------------------------------------
    def stage(self, values, payload=None) -> int:
        """Write the next row (and its payload) completely, without publishing it. Returns its index.

        ``payload``: any C-contiguous buffer (bytes, bytearray, memoryview, numpy array); its bytes are stored.

        Raises :class:`JournalClosed`, :class:`JournalFull` or :class:`ArenaFull` *before* writing anything.
        """
        with self._mutex:
            t0 = time.perf_counter_ns()
            if self._state != STATE_OPEN:
                raise JournalClosed(f"journal is {STATE_NAMES[self._state]}")
            n = self._staged
            if n >= self.capacity:
                raise JournalFull(f"journal full ({self.capacity} rows)")
            s = self.schema
            data = None if payload is None else (
                payload if isinstance(payload, (bytes, bytearray)) else memoryview(payload).cast("B"))
            plen = 0 if data is None else len(data)           # bytes, whatever the buffer's item size
            off = _round8(self._arena_top)
            if plen and off + plen > self.arena_bytes:
                raise ArenaFull(f"payload of {plen} bytes does not fit ({self.arena_bytes - off} left)")
            self._hook("stage:start", n)
            row = self._scratch
            s.pack(values, row)
            if plen:
                self.arena[off:off + plen] = np.frombuffer(data, dtype=np.uint8)
                row[s.c_off], row[s.c_len], row[s.c_crc] = off, plen, zlib.crc32(data)
                self._hook("stage:payload", n)
            else:
                row[s.c_off] = row[s.c_len] = row[s.c_crc] = 0
            row[s.c_row] = n
            row[s.c_check] = row_checks(row[None, :s.c_check], int(self._h[H_GENERATION]))[0]
            target = self.rows[n]
            target[:s.c_check] = row[:s.c_check]
            self._hook("stage:values", n)
            target[s.c_check] = row[s.c_check]              # the check word is stored last
            self._hook("stage:row", n)
            if plen:
                self._arena_top = off + plen
                self._h[H_ARENA_STAGED] = self._arena_top
            self._staged = n + 1
            self._h[H_STAGED] = n + 1
            self.last_stage_ns = time.perf_counter_ns() - t0
            self._hook("stage:done", n)
            return n

    def publish(self, timeout: float | None = None) -> bool:
        """Make every staged row visible to readers (one commit record, under the lock).

        Returns ``True`` when everything staged is published. ``False`` when the lock stayed held for
        ``timeout`` (default ``lock_timeout``): nothing is lost, the rows stay staged and the next
        publication covers them (``stalls`` counts these).
        """
        with self._mutex:
            if self._state != STATE_OPEN:                      # never reopen a finished journal
                if self._staged != self._published:
                    raise JournalClosed(f"journal is {STATE_NAMES[self._state]}; "
                                        f"{self._staged - self._published} staged rows were not published")
                return True
            return self._publish(self._staged, STATE_OPEN, timeout)

    def append(self, values, payload: bytes | None = None) -> int:
        """``stage`` then ``publish``; returns the row index (``unpublished`` tells if it stalled)."""
        n = self.stage(values, payload)
        self.publish()
        return n

    def heartbeat(self) -> None:
        """Stamp the heartbeat (a live writer with nothing to publish, say while waiting for the scan)."""
        self._h[H_HEARTBEAT] = time.perf_counter_ns()

    # -- finishing -----------------------------------------------------------------------
    def seal(self, timeout: float = 1.0) -> bool:
        """Publish everything staged and mark the journal finished (normal end). ``False``: lock busy."""
        with self._mutex:
            if self._state != STATE_OPEN:
                return self._state == STATE_SEALED             # sealed already: fine; aborted stays aborted
            return self._publish(self._staged, STATE_SEALED, timeout)

    def abort(self, reason: int = 1, timeout: float = 1.0) -> bool:
        """Mark the journal aborted (the scan was cancelled). What was published stays readable."""
        with self._mutex:
            if self._state != STATE_OPEN:
                return self._state == STATE_ABORTED            # aborted already: fine; sealed stays sealed
            return self._publish(self._published, STATE_ABORTED, timeout, reason=int(reason))

    # -- internals -----------------------------------------------------------------------
    def _acquire(self, timeout: float) -> bool:
        t0 = time.perf_counter_ns()
        got = self._lock.acquire(timeout)
        if not got and self._holder_dead is not None:
            self._stalls += 1
            self._h[H_STALLS] = self._stalls
            if self._holder_dead() and self._lock.force_release():
                self._repairs += 1
                self._h[H_REPAIRS] = self._repairs
                logger.warning("journal: released the publication lock of a dead reader")
                got = self._lock.acquire(min(timeout, 0.01))
        elif not got:
            self._stalls += 1
            self._h[H_STALLS] = self._stalls
            if not self._stall_logged:
                self._stall_logged = True
                logger.warning("journal: the publication lock stayed held for %.0f ms and no holder_is_dead "
                               "verdict is configured: rows stay staged until it is released", timeout * 1e3)
        if got:
            self._stall_logged = False
        self.last_lock_wait_ns = time.perf_counter_ns() - t0
        return got

    def _publish(self, count: int, state: int, timeout, reason: int = 0) -> bool:
        if state == STATE_OPEN and count == self._published and self._state == STATE_OPEN:
            self.heartbeat()                        # nothing new: keep the liveness evidence fresh
            return True
        t0 = time.perf_counter_ns()
        self._hook("publish:begin", count - 1)
        if not self._acquire(self.lock_timeout if timeout is None else timeout):
            self.last_publish_ns = time.perf_counter_ns() - t0
            return False
        try:
            self._h[H_HOLDER] = self._token
            self._hook("publish:locked", count - 1)
            self._write_record(state, count, publish_hook=True, reason=reason)
            self._hook("publish:unlocking", count - 1)
        finally:
            self._h[H_HOLDER] = 0                   # also after an exception: the books say "not in the section"
            self._lock.release()
        self._hook("publish:released", count - 1)
        self.last_publish_ns = time.perf_counter_ns() - t0
        return True

    def _write_record(self, state: int, count: int = 0, publish_hook: bool = False, reason: int = 0) -> None:
        h = self._h
        self._seq += 1
        used = self._arena_top
        record = (count, used, self._seq, state, commit_check(count, used, self._seq, state, self.generation))
        if reason:
            h[H_REASON] = reason                     # inside the critical section, before the record it belongs to
        h[H_COMMITTED:H_RECORD_CHECK + 1] = record
        self._published = count                      # the record is the commit: the writer's books follow it at once,
        self._state = state                          # so an exception below cannot leave them behind the header
        if publish_hook:
            self._hook("publish:record", count - 1)
        h[H_SHADOW] = count                          # second copy, after the record
        if publish_hook:
            self._hook("publish:shadow", count - 1)
        h[H_HEARTBEAT] = time.perf_counter_ns()


# ══════════════════════════════════════════════════════════════
#  Reader
# ══════════════════════════════════════════════════════════════

@dataclass
class JournalView:
    """What a reader may rely on right now (the result of :meth:`JournalReader.poll`).

    ``committed`` rows are readable. ``writer``: ``alive``, ``finished`` (sealed / aborted: the
    normal end) or ``dead`` (then ``committed`` is the last known safe commit and ``report`` says
    how it was found). ``busy``: the lock could not be taken within the timeout and the writer is
    alive, so ``committed`` is the last value this reader saw.
    """

    generation: int
    state: str
    committed: int
    arena_used: int
    seq: int
    writer: str
    busy: bool = False
    recovered: bool = False
    heartbeat_age_s: float | None = None
    stalls: int = 0
    abort_reason: int = 0
    report: RecoveryReport | None = None


class JournalReader(_Core):
    """The reading side. Never writes the block (its mapping is read-only), never releases the lock.

    Args:
        block: The attached block (``role="reader"``) or, in one process, the writer's own block.
        lock: The publication lock.
        lock_timeout: Seconds :meth:`poll` waits for it.
        stale_after: A heartbeat older than this makes the reader check whether the writer is alive.
        alive: ``(pid, start) -> bool`` process-identity check (tests replace it).
        adopt_tail: A dead writer's complete-but-unpublished rows are included in the safe commit.
    """

    def __init__(self, block, lock: PublicationLock, *, lock_timeout: float = 0.1, stale_after: float = 3.0,
                 alive=shm.owner_alive, adopt_tail: bool = False):
        words, layout, schema = self._parse(block)
        super().__init__(block, layout, schema, words)
        self._lock = lock
        self.lock_timeout = float(lock_timeout)
        self.stale_after = float(stale_after)
        self._alive = alive
        self.adopt_tail = bool(adopt_tail)
        self._mutex = threading.Lock()
        self._seen = 0                              # highest committed this reader has observed
        self._seen_seq = 0
        self._last_state = STATE_OPEN               # the state of the last successful poll
        self._limit = 0                             # rows readable: what the last poll allowed
        self._dead: RecoveryReport | None = None

    # -- polling -------------------------------------------------------------------------
    def poll(self, timeout: float | None = None, check_writer: bool = False) -> JournalView:
        """Take the commit record under the lock and decide whether the writer is alive.

        Rows below ``view.committed`` are readable afterwards (:meth:`read`); nothing above ever is.
        ``check_writer`` forces the process-identity check (otherwise only a stale heartbeat or a
        lock that stays busy triggers it).
        """
        with self._mutex:
            if self._dead is not None:
                return self._dead_view()
            wait = self.lock_timeout if timeout is None else timeout
            h = self._h
            record = None
            for _ in range(4):                      # a record that fails its check is retried, then it is corruption
                if not self._lock.acquire(wait):
                    return self._busy(check_writer)
                try:
                    values = h[H_COMMITTED:H_RECORD_CHECK + 1].tolist()
                    heartbeat, holder, stalls = int(h[H_HEARTBEAT]), int(h[H_HOLDER]), int(h[H_STALLS])
                    reason = int(h[H_REASON])
                finally:
                    self._lock.release()
                committed, arena_used, seq, state, check = values
                if (check == commit_check(committed, arena_used, seq, state, self.generation)
                        and 0 <= committed <= self.capacity and 0 <= arena_used <= self.arena_bytes
                        and state in STATE_NAMES):
                    record = values
                    break
            if record is None:
                raise JournalCorrupt("commit record failed its check under the lock")
            committed, arena_used, seq, state, _ = record
            if committed < self._seen or seq < self._seen_seq:
                raise JournalCorrupt(f"committed went backwards ({self._seen} -> {committed})")
            self._seen, self._seen_seq = committed, seq
            self._last_state = state
            self._limit = committed
            age = max(0.0, (time.perf_counter_ns() - heartbeat) / 1e9)
            writer = "finished" if state in (STATE_SEALED, STATE_ABORTED) else "alive"
            if writer == "alive" and (check_writer or age > self.stale_after) and not self._writer_alive():
                return self._declare_dead(f"heartbeat {age:.1f}s old and the process is gone")
            return JournalView(self.generation, STATE_NAMES[state], committed, arena_used, seq, writer,
                               heartbeat_age_s=age, stalls=stalls,
                               abort_reason=reason if state == STATE_ABORTED else 0)

    def mark_writer_dead(self, why: str = "reported dead") -> JournalView:
        """The owner learned by other means (a pipe closed, ``Process.is_alive`` false) that the writer died."""
        with self._mutex:
            return self._dead_view() if self._dead is not None else self._declare_dead(why)

    @property
    def writer_dead(self) -> bool:
        """True once a wait found the writer's process gone."""
        return self._dead is not None

    def _writer_alive(self) -> bool:
        pid, start = self.writer_stamp
        return bool(self._alive(pid, start))

    def _busy(self, check_writer: bool) -> JournalView:
        if self._last_state in (STATE_SEALED, STATE_ABORTED):
            # The scan ended normally and what this reader saw is final; a lock that is stuck now (a reader
            # killed inside it) says nothing about the writer, whose process may well have exited by itself.
            return JournalView(self.generation, STATE_NAMES[self._last_state], self._seen, 0, self._seen_seq,
                               "finished", busy=True)
        if not self._writer_alive():
            return self._declare_dead("the publication lock is held and the writer process is gone",
                                      lock_stuck=True)
        return JournalView(self.generation, "open", self._limit, 0, self._seen_seq, "alive", busy=True)

    def _declare_dead(self, why: str, lock_stuck: bool = False) -> JournalView:
        report = self.recover()
        report.lock_stuck = lock_stuck
        report.reason = report.reason or why
        self._dead = report
        safe = report.safe_rows + (report.tail_rows if self.adopt_tail else 0)
        if safe < self._seen:
            report.corrupt = True                   # a reader already consumed rows that no longer validate
            report.reason += f" (reader had seen {self._seen} rows)"
        self._limit = safe
        logger.warning("journal: writer dead - %s [%s]", report.describe(), why)
        return self._dead_view()

    def _dead_view(self) -> JournalView:
        report = self._dead
        safe = report.safe_rows + (report.tail_rows if self.adopt_tail else 0)
        return JournalView(self.generation, report.state, safe, report.arena_used, self._seen_seq, "dead",
                           recovered=True, abort_reason=report.abort_reason, report=report)

    # -- reading -------------------------------------------------------------------------
    @property
    def readable(self) -> int:
        """Rows :meth:`read` may return (what the last :meth:`poll` allowed)."""
        return self._limit

    def read(self, start: int, stop: int, verify: bool = True) -> np.ndarray:
        """Rows ``[start, stop)`` as a read-only ``(k, ncols)`` view. They are immutable; a view keeps
        the mapping alive. ``verify`` checks every row's check word (and payload bounds, not CRC).

        Raises :class:`IndexError` for a row that was not published as of the last poll, and
        :class:`JournalCorrupt` for a published row that fails its check.
        """
        if not 0 <= start <= stop <= self._limit:
            raise IndexError(f"rows [{start}, {stop}) but only {self._limit} are published")
        if verify:
            bad = self.valid_prefix(start, stop, payloads=False)
            if bad < stop:
                raise JournalCorrupt(f"row {bad} failed its check")
        view = self.rows[start:stop].view()
        view.flags.writeable = False
        return view

    def column(self, name: str, start: int, stop: int, verify: bool = True) -> np.ndarray:
        """One column of rows ``[start, stop)`` (a read-only view; :data:`NONE` marks ``None``)."""
        return self.read(start, stop, verify)[:, self.schema.index[name]]

    def payload_of(self, row: int, verify: bool = True) -> bytes:
        if not 0 <= row < self._limit:
            raise IndexError(f"row {row} is not published")
        return self.payload(row, verify)

    def wait(self, rows: int, timeout: float = 5.0, interval: float = 0.0005) -> JournalView:
        """Poll until ``rows`` are published, the writer finishes or dies, or ``timeout`` passes."""
        end = time.monotonic() + timeout
        while True:
            view = self.poll()
            if view.committed >= rows or view.writer != "alive" or time.monotonic() >= end:
                return view
            time.sleep(interval)


def recover(block) -> RecoveryReport:
    """Last known safe commit of the journal in ``block`` (read-only; no lock). An unreadable header
    gives a report with ``ok=False`` and nothing trusted."""
    try:
        words, layout, schema = _Core._parse(block)
    except JournalCorrupt as exc:
        return RecoveryReport(ok=False, reason=str(exc))
    return _Core(block, layout, schema, words).recover()


def create_journal(allocator, schema: JournalSchema, capacity: int, arena_bytes: int, lock: PublicationLock,
                   **kwargs) -> JournalWriter:
    """Allocate a block for a journal from ``allocator`` (local or shared) and initialise it."""
    block = allocator.allocate(journal_nbytes(schema, capacity, arena_bytes))
    try:
        block.tag("journal")
        return JournalWriter.create(block, schema, capacity, arena_bytes, lock, **kwargs)
    except BaseException:
        block.release()
        raise


__all__ = [
    "ArenaFull", "F_FRAME_OFF_SLOT", "F_LATE", "F_OP_GROWING", "F_PROC_GROWING", "F_SAT_DROPPED", "JournalClosed", "JournalCorrupt", "JournalError",
    "JournalFull", "JournalReader", "JournalSchema", "JournalView", "JournalWriter", "Layout", "NONE",
    "PublicationLock", "RecoveryReport", "SCAN_SCHEMA", "commit_check", "create_journal", "journal_nbytes",
    "recover", "row_checks",
]
