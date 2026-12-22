"""A scan recording on the publication journal (Phase 2A.4).

``ScanRecorder`` keeps every frame's metadata in Python lists; those lists are what the engine and
the GUI have always used, and they stay. When a recording is armed with prepared storage that carries a
**journal** (:class:`JournalConfig` given to ``prepare_storage``), the recorder also publishes each frame
it commits as one journal row, so that a process that holds none of those lists can rebuild the
recording: the frames (they stay in the shared blocks, a row only names the slot), and everything that
was recorded with them. The rebuilt recording is *identical* to what ``take_frames`` and its companions
hand over (frames bit for bit, metadata equal); that is what the parity check
(:func:`verify_parity`, ``JournalConfig(verify=True)``) tests on every recording of the existing suites.

One frame, one row (``SCAN_SCHEMA`` in :mod:`journal`):

========== ==================================================================================
column     meaning
========== ==================================================================================
camera_ns  camera time of the frame (``NONE`` = unknown)
host_ns    host ``perf_counter_ns`` when the frame was committed
frame_id   the camera's frame number (``NONE`` = unknown)
op_ns      recorder time of the frame (begin + commit)
proc_ns    frame processing time before the recorder (``NONE`` = not given)
flags      ``F_OP_GROWING``, ``F_PROC_GROWING``, ``F_LATE``, ``F_SAT_DROPPED``, ``F_FRAME_OFF_SLOT``
rec_slot   slot of the binned frame in the record store (``NONE`` = the frame is not in a shared slot)
raw_slot   slot of the raw frame (``NONE`` = none kept, ``-1`` = kept, but not in a slot)
rc_*       the basic detection (``NONE`` in all five = the frame was not checked); ``rc_profile`` is an
           index into the profile ids of the journal (``-1`` = no id, ``-2`` = id lost)
========== ==================================================================================

The variable part of a frame travels as the row's *payload*: its ``SaturationRecord`` (compact form,
:func:`encode_saturation`) and, the first time a saturation profile id is seen, that id (profile ids
repeat for a whole scan, so a row carries an index and the table is learned in row order, which the
reader does anyway). A frame that has nothing to say has no payload.

A frame that is **not in a shared slot** cannot be shown to another process: a ``best_effort`` frame that
found no free slot (``F_LATE``), or a frame that did not fit its slot (``F_FRAME_OFF_SLOT``). Its row says
so and the rebuilt frame is ``None``; process mode is expected to run the ``strict`` slot policy.

If the arena is full the frame's saturation is left out (``F_SAT_DROPPED``): the frame then reads as *not
checked*, never as "no saturation", and ``summary()['sat_dropped']`` counts it.
"""
from __future__ import annotations

import logging
import struct
import threading
import time
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from . import journal as jn

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
SAT_VERSION = 1
PAYLOAD_SAT, PAYLOAD_PROFILE = 1, 2
PROFILE_NONE, PROFILE_LOST = -1, -2
_DTYPES = ("|u1", "<u2", "<u4", "<u8", "|i1", "<i2", "<i4", "<i8", "<f4", "<f8", "|b1")
_NONE = jn.NONE
MIN_ARENA, MAX_ARENA, ARENA_PER_FRAME = 1 << 20, 256 << 20, 1024


@dataclass
class JournalConfig:
    """How a prepared recording publishes itself.

    Attributes:
        lock: The publication lock shared with the readers (``PublicationLock.shared()`` for another
            process; ``None`` = an in-process lock).
        lock_timeout: Seconds a publication waits for it (rows stay staged and are covered by the next).
        holder_is_dead: The owner's verdict "every reader that could hold the lock is dead" (see
            :meth:`JournalWriter.create`).
        arena_bytes: Payload space; ``None`` = ``capacity * 1024`` bytes between 1 and 256 MiB (a frame with
            nothing near saturation needs ~60 bytes, a saturated one a few hundred).
        verify: At ``take_frames`` rebuild the recording from the journal and compare it with the lists
            (:func:`verify_parity`); a difference raises ``AssertionError``. For tests.
        slack_rows: Rows beyond the largest recording the plan allows (``best_effort`` late frames).
    """

    lock: object = None
    lock_timeout: float = 0.05
    holder_is_dead: object = None
    arena_bytes: int | None = None
    verify: bool = False
    slack_rows: int = 1024


# ══════════════════════════════════════════════════════════════
#  Payload: saturation record and profile id
# ══════════════════════════════════════════════════════════════

def encode_saturation(record) -> bytes:
    """A ``SaturationRecord`` as bytes (every array with its dtype and shape): :func:`decode_saturation`
    returns an equal record, arrays of the same dtype, bit for bit."""
    arrays = (record.near_index, record.near_packed, record.clipped_at, record.near_count, record.clipped_count)
    mask = sum(1 << k for k, a in enumerate(arrays) if a is not None)
    policy = str(record.policy).encode("utf-8")
    rows, bands = (int(v) for v in record.shape)
    parts = [struct.pack("<BBiiddqdH", SAT_VERSION, mask, rows, bands, float(record.raw_clipped_fraction),
                         float(record.raw_near_fraction), int(record.level), float(record.near_ratio),
                         len(policy)), policy]
    for a in arrays:
        if a is None:
            continue
        a = np.ascontiguousarray(a)
        if a.dtype.str not in _DTYPES:
            raise ValueError(f"saturation array of dtype {a.dtype} cannot be journaled")
        parts.append(struct.pack("<BB", _DTYPES.index(a.dtype.str), a.ndim))
        parts.append(struct.pack(f"<{a.ndim}I", *a.shape))
        parts.append(a.tobytes())
    return b"".join(parts)


def decode_saturation(data, offset: int = 0):
    """The ``SaturationRecord`` :func:`encode_saturation` wrote at ``offset`` of ``data``."""
    from modules.saturation_mask.record import SaturationRecord
    head = struct.Struct("<BBiiddqdH")
    version, mask, rows, bands, clipped, near, level, ratio, plen = head.unpack_from(data, offset)
    if version != SAT_VERSION:
        raise ValueError(f"saturation payload version {version}")
    at = offset + head.size
    policy = bytes(data[at:at + plen]).decode("utf-8")
    at += plen
    arrays = []
    for k in range(5):
        if not mask & (1 << k):
            arrays.append(None)
            continue
        code, ndim = struct.unpack_from("<BB", data, at)
        at += 2
        shape = struct.unpack_from(f"<{ndim}I", data, at)
        at += 4 * ndim
        dtype = np.dtype(_DTYPES[code])
        count = int(np.prod(shape, dtype=np.int64)) if ndim else 1
        nbytes = count * dtype.itemsize
        if at + nbytes > len(data):
            raise ValueError("saturation payload is truncated")
        arrays.append(np.frombuffer(data, dtype=dtype, count=count, offset=at).reshape(shape).copy())
        at += nbytes
    return SaturationRecord((rows, bands), *arrays, clipped, near, level, ratio, policy)


def encode_payload(saturation, new_profile: str | None) -> bytes | None:
    """The payload of one frame (``None`` = nothing to carry)."""
    flags = (PAYLOAD_SAT if saturation is not None else 0) | (PAYLOAD_PROFILE if new_profile is not None else 0)
    if not flags:
        return None
    parts = [bytes((flags,))]
    if new_profile is not None:
        text = new_profile.encode("utf-8")
        parts.append(struct.pack("<H", len(text)))
        parts.append(text)
    if saturation is not None:
        parts.append(encode_saturation(saturation))
    return b"".join(parts)


def decode_payload(data, saturation: bool = True):
    """``(SaturationRecord | None, new profile id | None)`` of a payload (``saturation=False`` skips the
    record: the profile table is learned from every payload, the records only from the rows asked for)."""
    if not data:
        return None, None
    flags = data[0]
    at, profile = 1, None
    if flags & PAYLOAD_PROFILE:
        (n,) = struct.unpack_from("<H", data, at)
        at += 2
        profile = bytes(data[at:at + n]).decode("utf-8")
        at += n
    record = decode_saturation(data, at) if saturation and flags & PAYLOAD_SAT else None
    return record, profile


def _is_saturation(obj) -> bool:
    from modules.saturation_mask.record import SaturationRecord
    return isinstance(obj, SaturationRecord)


def _raw_count_type():
    from .saturation_tracking import RawCount
    return RawCount


def records_equal(a, b) -> bool:
    """Whether two ``SaturationRecord`` (or ``None``) hold the same values and dtypes."""
    if a is None or b is None:
        return a is b
    if (a.shape, a.raw_clipped_fraction, a.raw_near_fraction, a.level, a.near_ratio, a.policy) != (
            b.shape, b.raw_clipped_fraction, b.raw_near_fraction, b.level, b.near_ratio, b.policy):
        return False
    for name in ("near_index", "near_packed", "clipped_at", "near_count", "clipped_count"):
        x, y = getattr(a, name), getattr(b, name)
        if x is None or y is None:
            if x is not y:
                return False
        elif x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y):
            return False
    return True


# ══════════════════════════════════════════════════════════════
#  Writer side: one journal per recording
# ══════════════════════════════════════════════════════════════

def journal_capacity(plan, slack: int = 1024) -> int:
    """Rows a recording of ``plan`` can need: the frames its memory budget allows (plus ``slack``)."""
    limit = plan.budget_bytes or plan.reserve_bytes
    slots = plan.record.slot_bytes + (plan.raw.slot_bytes if plan.raw is not None else 0)
    share = plan.record.slot_bytes / slots if slots else 1.0       # the budget covers the raw blocks too
    per_block = plan.block_bytes("record")
    frames = (int(limit * share) // per_block) * plan.record_frames_per_block if per_block else 0
    return max(frames, plan.reserve_frames) + max(int(slack), 0)


class RecordingJournal:
    """The recorder's side of a journal: turns a committed frame into one row.

    Not thread safe by itself: the recorder's worker thread records; ``seal``/``abort`` may come from
    another thread (the journal serialises them).
    """

    def __init__(self, writer: jn.JournalWriter, config: JournalConfig, lock: jn.PublicationLock):
        self.writer = writer
        self.config = config
        self.lock = lock
        self._profiles: dict = {}
        self.rows = 0
        self.sat_dropped = 0
        self.stalls_seen = 0
        self.stage_ns: list = []
        self.publish_ns: list = []
        self.last_error: str | None = None
        self._warned = False
        self._closed = False
        self._final: dict | None = None
        self._mutex = threading.Lock()
        self.overflow = 0                 # frames recorded after the journal's last row (best effort only)
        self.kept = None                  # rows the recorder kept at take_frames (the rest is a dropped tail)
        self.handle = None if writer.block.handle is None else writer.block.handle.encode()

    @classmethod
    def create(cls, allocator, plan, config: JournalConfig, generation: int) -> "RecordingJournal":
        capacity = journal_capacity(plan, config.slack_rows)
        arena = config.arena_bytes or min(MAX_ARENA, max(MIN_ARENA, capacity * ARENA_PER_FRAME))
        lock = config.lock if config.lock is not None else jn.PublicationLock()
        writer = jn.create_journal(allocator, jn.JournalSchema(jn.SCAN_SCHEMA), capacity, arena, lock,
                                   generation=generation, lock_timeout=config.lock_timeout,
                                   holder_is_dead=config.holder_is_dead)
        return cls(writer, config, lock)

    # -- rows ----------------------------------------------------------------------------
    def record(self, *, stamp, host_ns, frame_id, op_ns, proc_ns, flags, rec_slot, raw_slot, saturation,
               raw_count) -> int:
        """Stage and publish one frame's row; returns its index.

        Returns ``None`` when the journal has no row left (only a ``best_effort`` recording gets there: its late
        frames are heap arrays beyond the memory budget): the frame is recorded in the lists as always, the
        journal stops growing and says so (``overflow``).

        Raises:
            JournalClosed: sealed or aborted meanwhile (the recorder treats the frame as dropped).
        """
        writer = self.writer
        if writer is None:
            raise jn.JournalClosed("the recording journal is closed")
        unjournaled = False                       # an object this journal has no encoding for (tests pass stand-ins)
        if saturation is not None and not _is_saturation(saturation):
            saturation, unjournaled = None, True
        if raw_count is not None and not isinstance(raw_count, _raw_count_type()):
            raw_count, unjournaled = None, True
        profile_id = None if raw_count is None else raw_count.profile_id
        new_profile = None
        if profile_id is None:
            profile = PROFILE_NONE
        elif profile_id in self._profiles:
            profile = self._profiles[profile_id]
        else:
            profile, new_profile = len(self._profiles), profile_id
        attempts = [(saturation, new_profile)]
        if saturation is not None:
            attempts.append((None, new_profile))                 # arena full or unencodable: no record
        if new_profile is not None:
            attempts.append((None, None))                        # the id itself did not fit either
        row = None
        for k, (sat, new) in enumerate(attempts):
            dropped = saturation is not None and sat is None
            lost = new_profile is not None and new is None
            try:
                payload = encode_payload(sat, new)
            except ValueError as exc:
                self._note(f"saturation record not journaled: {exc}")
                continue
            values = self._values(stamp, host_ns, frame_id, op_ns, proc_ns,
                                  flags | (jn.F_SAT_DROPPED if dropped or lost or unjournaled else 0), rec_slot,
                                  raw_slot, raw_count, PROFILE_LOST if lost else profile)
            try:
                row = writer.stage(values, payload)
            except jn.JournalFull:
                self.overflow += 1
                self._note(f"journal full ({writer.capacity} rows): later frames are not in the journal")
                return None
            except jn.ArenaFull:
                self._note("journal arena full: frames are recorded without their saturation record")
                continue
            if dropped or unjournaled:
                self.sat_dropped += 1
            if new_profile is not None and new is not None:
                self._profiles[new_profile] = profile
            break
        if row is None:
            raise jn.ArenaFull("a frame row could not be staged")
        self.stage_ns.append(writer.last_stage_ns)
        if not writer.publish():
            self.stalls_seen += 1                                # the next publication covers it
        self.publish_ns.append(writer.last_publish_ns)
        self.rows = row + 1
        return row

    @staticmethod
    def _values(stamp, host_ns, frame_id, op_ns, proc_ns, flags, rec_slot, raw_slot, raw_count, profile):
        def n(v):
            return _NONE if v is None else int(v)

        if raw_count is None:
            rc = (_NONE, _NONE, _NONE, _NONE, _NONE)
        else:
            rc = (int(raw_count.clipped), int(raw_count.near), n(raw_count.level), int(raw_count.pixels), profile)
        return [n(stamp), int(host_ns), n(frame_id), int(op_ns), n(proc_ns), int(flags), n(rec_slot),
                n(raw_slot), *rc]

    def _note(self, message: str) -> None:
        self.last_error = message
        if not self._warned:
            self._warned = True
            logger.warning("Recording journal: %s", message)

    def arm(self) -> None:
        """Recording starts: stamp the heartbeat (the journal was prepared earlier)."""
        if self.writer is not None:
            self.writer.heartbeat()

    # -- ending --------------------------------------------------------------------------
    def seal(self, timeout: float = 0.25) -> bool:
        """The recording ended normally: publish what is staged and finish. ``False``: lock busy (the wait is
        short: take_frames runs on the caller's thread; a journal left open reads as a writer that ended)."""
        with self._mutex:
            writer = self.writer
            if writer is None:
                return self._final is not None and self._final["state"] == "sealed"
            ok = writer.seal(timeout)
        if not ok:
            logger.warning("Recording journal could not be sealed (the publication lock stayed busy)")
        return ok

    def close(self) -> None:
        """Abort an open journal and let go of its block (idempotent)."""
        with self._mutex:
            if self._closed:
                return
            writer = self.writer
            try:
                if writer.state == "open":
                    writer.abort(timeout=0.05)
            finally:
                self._final = self.summary()
                self._closed = True
                self.writer = None             # the writer's views are what keep the mapping alive
                writer.block.unlock()
                writer.block.release()

    @property
    def block(self):
        return None if self.writer is None else self.writer.block

    def summary(self) -> dict:
        """Counters and latency statistics of the journal, frozen at close."""
        if self._final is not None:
            return self._final
        from .recorder import latency_stats
        w = self.writer
        return {"rows": self.rows, "state": w.state, "capacity": w.capacity,
                "sat_dropped": self.sat_dropped, "overflow": self.overflow, "kept": self.kept,
                "publish_stalls": self.stalls_seen,
                "lock_stalls": w.stalls, "repairs": w.repairs,
                "stage_us": latency_stats(self.stage_ns), "publish_us": latency_stats(self.publish_ns),
                "error": self.last_error}


# ══════════════════════════════════════════════════════════════
#  Reader side
# ══════════════════════════════════════════════════════════════

class FrameMeta(NamedTuple):
    """Everything a recording kept with one frame (the lists of ``ScanRecorder``, for one index)."""

    stamp: int | None
    host_ns: int
    frame_id: int | None
    op_ns: int
    op_growing: bool
    proc_ns: int | None
    proc_growing: bool
    flags: int
    saturation: object
    raw_count: object


class SlotView:
    """The slots of one stream, as arrays over its blocks (in order); a slot is a global index."""

    def __init__(self, name: str, slot_shape, dtype, rows, frames_per_block: int, arrays=()):
        self.name = name
        self.slot_shape = tuple(slot_shape)
        self.dtype = np.dtype(dtype)
        self.rows = None if rows is None else slice(*rows)
        self.frames_per_block = int(frames_per_block)
        self.arrays: list = list(arrays)

    @property
    def attached(self) -> int:
        return len(self.arrays)

    def add(self, array) -> None:
        """Append a read-only view of ``array``."""
        view = array.view()
        view.flags.writeable = False
        self.arrays.append(view)

    def frame(self, slot: int):
        """The read-only frame in ``slot`` (the rows the recording shows of it)."""
        block, index = divmod(int(slot), self.frames_per_block)
        if block >= len(self.arrays):
            raise IndexError(f"slot {slot} is in block {block}, only {len(self.arrays)} attached")
        slot_array = self.arrays[block][index]
        view = slot_array[self.rows] if self.rows is not None else slot_array.view()
        view.flags.writeable = False
        return view


class RecordingReader:
    """A recording rebuilt from its journal and frame blocks (any process that can map them).

    ``poll`` first; then rows ``[0, readable)`` can be asked for with :meth:`metas`, :meth:`frame` and
    :meth:`raw_frame`.
    """

    def __init__(self, reader: jn.JournalReader, record: SlotView, raw: SlotView | None = None, mappings=()):
        self.reader = reader
        self.record = record
        self.raw = raw
        self._mappings = list(mappings)            # blocks this reader attached itself (kept alive)
        self._profiles: list = []
        self._learned = 0
        s = reader.schema
        self._c = {name: s.index[name] for name in jn.SCAN_SCHEMA}

    # -- construction --------------------------------------------------------------------
    @classmethod
    def from_storage(cls, storage, *, lock=None, **reader_kw) -> "RecordingReader":
        """In-process: over the very blocks the recorder writes (the parity check, and thread mode)."""
        journal = storage.journal
        reader = jn.JournalReader(journal.block, lock or journal.lock, **reader_kw)
        views = []
        for store in (storage.record, storage.raw):
            if store is None:
                views.append(None)
                continue
            view = SlotView(store.name, store.slot_shape, store.dtype, _crop(store), store.frames_per_block)
            for array in list(store._arrays):
                view.add(array)
            views.append(view)
        self = cls(reader, views[0], views[1])
        self._storage = storage
        return self

    @classmethod
    def attach(cls, manifest: dict, lock, *, backend=None, registry=None, ledger=None, **reader_kw) -> "RecordingReader":
        """In another process: map the journal and every frame block named by ``manifest`` (read-only).

        ``ledger(kind, nbytes)`` (optional) is called for every block mapped (``kind`` is ``"journal"``, ``"record"`` or
        ``"raw"``) and returns a function called when that mapping is really gone, so the caller can account for the
        memory its mappings keep alive."""
        from . import frame_store as fs
        from . import shared_blocks as sbk
        registry = registry or fs.BlockRegistry()
        if manifest.get("version") != MANIFEST_VERSION or not manifest.get("journal"):
            raise ValueError("not a recording manifest with a journal")
        mappings = []

        def attach(text, kind=None):
            handle = sbk.BlockHandle.decode(text)
            gone = None if ledger is None else ledger(kind, handle.nbytes)
            try:
                block = sbk.attach_block(handle, backend, registry, on_unmapped=gone)
            except BaseException:
                if gone is not None:                # nothing was mapped: take the bytes back out of the ledger
                    gone()
                raise
            mappings.append(block)
            return block

        journal_block = attach(manifest["journal"], "journal")
        reader = jn.JournalReader(journal_block, lock, **reader_kw)
        self = cls(reader, _slot_view("record", manifest["record"]), _slot_view("raw", manifest.get("raw")),
                   mappings)
        self._attach = attach
        self.update(manifest)
        return self

    def update(self, manifest: dict | None = None) -> None:
        """Attach the blocks the owner added since (the grower adds blocks during a scan)."""
        storage = getattr(self, "_storage", None)
        attach = getattr(self, "_attach", None)
        stores = {} if storage is None else {"record": storage.record, "raw": storage.raw}
        for name, view in (("record", self.record), ("raw", self.raw)):
            entry = manifest.get(name) if manifest else None
            if view is None:
                continue
            if storage is not None:                     # in-process: the store's own arrays, as the grower adds them
                for array in list(stores[name]._arrays)[view.attached:]:
                    view.add(array)
            elif entry is not None:
                for text in entry["blocks"][view.attached:]:
                    block = attach(text, name)
                    view.add(block.frames(view.frames_per_block, view.slot_shape, view.dtype))

    # -- reading -------------------------------------------------------------------------
    def poll(self, **kw) -> jn.JournalView:
        return self.reader.poll(**kw)

    @property
    def readable(self) -> int:
        """Rows a reader may read now."""
        return self.reader.readable

    def _rows(self, start: int, stop: int) -> np.ndarray:
        return self.reader.read(start, stop)

    def _learn(self, upto: int) -> None:
        """The profile ids first seen in rows ``[learned, upto)`` (in row order, a table of strings)."""
        if upto <= self._learned:
            return
        s = self.reader.schema
        rows = self._rows(self._learned, upto)
        learned = []
        for k in np.flatnonzero(rows[:, s.c_len] != 0):
            _, profile = decode_payload(self.reader.payload_of(self._learned + int(k)), saturation=False)
            if profile is not None:
                learned.append(profile)
        self._profiles.extend(learned)                  # all or nothing: a failed read is retried from the same row
        self._learned = upto

    def metas(self, start: int, stop: int) -> list:
        """:class:`FrameMeta` of rows ``[start, stop)`` (published rows only)."""
        self._learn(stop)
        rows = self._rows(start, stop)
        c, s, out = self._c, self.reader.schema, []
        for k in range(rows.shape[0]):
            r = rows[k]
            flags = int(r[c["flags"]])
            sat = None
            if int(r[s.c_len]):
                sat, _ = decode_payload(self.reader.payload_of(start + k))
            out.append(FrameMeta(
                stamp=_opt(r[c["camera_ns"]]), host_ns=int(r[c["host_ns"]]), frame_id=_opt(r[c["frame_id"]]),
                op_ns=int(r[c["op_ns"]]), op_growing=bool(flags & jn.F_OP_GROWING),
                proc_ns=_opt(r[c["proc_ns"]]), proc_growing=bool(flags & jn.F_PROC_GROWING),
                flags=flags, saturation=sat, raw_count=self._raw_count(r)))
        return out

    def _raw_count(self, r):
        from .saturation_tracking import RawCount
        c = self._c
        if int(r[c["rc_clipped"]]) == _NONE:
            return None
        index = int(r[c["rc_profile"]])
        profile = self._profiles[index] if 0 <= index < len(self._profiles) else None
        return RawCount(int(r[c["rc_clipped"]]), int(r[c["rc_near"]]), _opt(r[c["rc_level"]]),
                        int(r[c["rc_pixels"]]), profile)

    def kept_rows(self, kept: int, window=None) -> list:
        """The rows ``take_frames(window)`` handed over (their indices, in order).

        Args:
            kept: Rows the recorder kept (``summary()['journal']['kept']`` of the storage report, or the count
                the owner announces when the scan stops): a frame committed just as the recording was disarmed
                can leave one row more, which the recorder dropped.
            window: The ``(start_ns, end_ns)`` camera-time window given to ``take_frames`` (or ``None``).
        """
        from .recorder import window_rows
        self.poll()
        kept = min(int(kept), self.readable)
        if window is None or kept == 0:
            return list(range(kept))
        return window_rows([_opt(v) for v in self.reader.column("camera_ns", 0, kept)], window)

    def frame(self, i: int):
        """The binned frame of row ``i`` (read-only view of its slot), or ``None`` when it was not in a
        shared slot (``F_LATE`` / ``F_FRAME_OFF_SLOT``)."""
        slot = _opt(self._rows(i, i + 1)[0, self._c["rec_slot"]])
        return None if slot is None else self.record.frame(slot)

    def raw_slot(self, i: int):
        """``None`` (no raw frame kept), ``-1`` (kept, not in a slot) or the slot."""
        return _opt(self._rows(i, i + 1)[0, self._c["raw_slot"]])

    def raw_frame(self, i: int):
        """The raw frame of row ``i``, or ``None`` when none was kept or it was not in a slot."""
        slot = self.raw_slot(i)
        if slot is None or slot < 0 or self.raw is None:
            return None
        return self.raw.frame(slot)


def _opt(value):
    value = int(value)
    return None if value == _NONE else value


def _crop(store):
    """The rows of a store's slot a committed frame shows (counts only: a multiplied recording shows
    the whole slot, as :meth:`ScanRecorder.commit` publishes it)."""
    if store.rows is None or np.dtype(store.dtype) != np.uint16 or store.name != "record":
        return None
    return (store.rows.start, store.rows.stop)


def _slot_view(name: str, entry) -> SlotView | None:
    if entry is None:
        return None
    return SlotView(name, entry["slot_shape"], entry["dtype"], entry["rows"], entry["frames_per_block"])


def manifest_of(storage) -> dict:
    """What another process needs to rebuild a recording: the journal and the blocks of each store (by
    handle, in order). Small (a few hundred bytes per block); announce the blocks through the ownership
    protocol, the manifest only says which they are. Call again after the grower added blocks."""
    def entry(store):
        if store is None:
            return None
        crop = _crop(store)
        return {"slot_shape": [int(n) for n in store.slot_shape], "dtype": store.dtype.str,
                "rows": None if crop is None else [int(crop[0]), int(crop[1])],
                "frames_per_block": int(store.frames_per_block),
                "blocks": [None if b.handle is None else b.handle.encode() for b in list(store._blocks)]}

    journal = storage.journal
    handle = None if journal is None else journal.handle
    return {"version": MANIFEST_VERSION, "journal": handle, "record": entry(storage.record),
            "raw": entry(storage.raw)}


# ══════════════════════════════════════════════════════════════
#  Parity: the rebuilt recording equals the lists
# ══════════════════════════════════════════════════════════════

def verify_parity(storage, *, frames, raw, stamps, host_stamps, frame_ids, saturation, raw_counts, op_ns,
                  op_growing, proc_ns, proc_growing) -> None:
    """Rebuild the recording from the journal and compare it, index for index, with the recorder's lists
    (before any trimming). Raises ``AssertionError`` naming the first difference.

    The journal may hold more rows than the lists (a frame that was published just as the recording was
    disarmed); the lists must be a prefix of the journal.
    """
    if storage.journal is None or storage.journal.writer is None:
        return                                  # closed before it was taken: the journal is aborted, nothing to compare
    reader = RecordingReader.from_storage(storage)
    view = reader.poll()
    n = len(frames)
    lists = {"stamps": stamps, "host stamps": host_stamps, "frame ids": frame_ids, "saturation": saturation,
             "raw counts": raw_counts, "recorder times": op_ns, "recorder growing": op_growing}
    for name, values in lists.items():
        assert len(values) == n, f"{len(values)} {name} for {n} frames"
    assert len(proc_ns) == len(proc_growing) <= n, "processing time lists"
    overflow = storage.journal.overflow
    if overflow:                                # a best-effort recording past the journal's last row
        assert view.committed + overflow >= n, f"journal {view.committed} rows + {overflow} overflowed < {n} frames"
        n = view.committed
        proc_ns, proc_growing = proc_ns[:sum(1 for m in reader.metas(0, n) if m.proc_ns is not None)], \
            proc_growing[:sum(1 for m in reader.metas(0, n) if m.proc_ns is not None)]
        raw = raw[:sum(1 for i in range(n) if reader.raw_slot(i) is not None)]
    assert view.committed >= n, f"journal published {view.committed} rows, the recorder kept {n} frames"
    metas = reader.metas(0, n)
    proc_i = raw_i = 0
    for i, meta in enumerate(metas):
        assert meta.stamp == stamps[i], f"row {i}: camera stamp {meta.stamp!r} != {stamps[i]!r}"
        assert meta.host_ns == host_stamps[i], f"row {i}: host stamp"
        assert meta.frame_id == frame_ids[i], f"row {i}: frame id {meta.frame_id!r} != {frame_ids[i]!r}"
        if not meta.flags & jn.F_SAT_DROPPED:
            assert records_equal(meta.saturation, saturation[i]), f"row {i}: saturation record differs"
            assert meta.raw_count == raw_counts[i], f"row {i}: raw count {meta.raw_count!r} != {raw_counts[i]!r}"
        else:                                      # a dropped row says so (arena full, or a stand-in object)
            assert meta.saturation is None, f"row {i}: a dropped record came back"
            if meta.raw_count is not None and isinstance(raw_counts[i], _raw_count_type()):
                assert tuple(meta.raw_count[:4]) == tuple(raw_counts[i][:4]), f"row {i}: raw count of a dropped row"
        assert meta.op_ns == op_ns[i] and meta.op_growing == op_growing[i], f"row {i}: recorder time"
        if meta.proc_ns is not None:
            assert proc_i < len(proc_ns) and meta.proc_ns == proc_ns[proc_i] and \
                meta.proc_growing == proc_growing[proc_i], f"row {i}: processing time"
            proc_i += 1
        rebuilt = reader.frame(i)
        if rebuilt is None:
            assert meta.flags & (jn.F_LATE | jn.F_FRAME_OFF_SLOT), f"row {i}: frame missing without a reason"
            assert reader.reader.column("rec_slot", i, i + 1)[0] == jn.NONE, f"row {i}: a slot but no frame"
        else:
            kept = frames[i]
            assert rebuilt.dtype == kept.dtype and rebuilt.shape == kept.shape and np.array_equal(rebuilt, kept), \
                f"row {i}: frame differs from the slot"
        slot = reader.raw_slot(i)
        if slot is not None:
            assert raw_i < len(raw), f"row {i}: raw frame missing from the recorder"
            if slot >= 0:
                rebuilt_raw = reader.raw_frame(i)
                assert np.array_equal(rebuilt_raw, raw[raw_i]) and rebuilt_raw.dtype == raw[raw_i].dtype, \
                    f"row {i}: raw frame differs from its slot"
            raw_i += 1
    assert proc_i == len(proc_ns), f"{len(proc_ns) - proc_i} processing times without a row"
    assert raw_i == len(raw), f"{len(raw) - raw_i} raw frames without a row"


__all__ = [
    "FrameMeta", "JournalConfig", "RecordingJournal", "RecordingReader", "SlotView", "decode_payload",
    "decode_saturation", "encode_payload", "encode_saturation", "journal_capacity", "manifest_of",
    "records_equal", "verify_parity",
]
