"""RAM-resident, pre-allocated frame storage for scan recording (Phase 1: one process).

A recording armed with prepared storage writes every frame into a slot reserved before the
stage moves (:meth:`modules.acquisition.recorder.ScanRecorder.begin` / ``commit``) instead of
allocating a new array per frame. All memory is anonymous RAM: no file, no path, no
memory-mapped file. Blocks are written once (pre-touched) and, by policy, locked against swap
before the recording is armed; more blocks are prepared in the background while it runs.

Layers, kept apart so that a shared-memory backend replaces only what it must:

* **allocation** - :class:`MappedBlock` from :class:`LocalBlockAllocator` (anonymous
  ``mmap``, page-aligned), or from :class:`~modules.acquisition.shared_blocks.SharedBlockAllocator`
  (a named shared-memory segment another process can attach; Windows and Linux, see
  ``shm_backend``). The block interface is the same; the stores do not know which they have.
* **ownership** - :data:`REGISTRY` counts every mapping still alive, whether held by a store
  or only by views of its frames, and notes when the last view of a block is gone.
* **storage** - :class:`FrameStore`: fixed-shape slots in blocks, grown by :class:`Grower`,
  never reused within a recording.
* **publication and synchronization** - not here: ``ScanRecorder`` commits one frame's data
  and metadata as one transaction under its lock. Splitting acquisition into its own process
  needs a cross-process publication (a shared commit counter or journal) as well; swapping the
  allocator alone is not enough.

Ownership and lifetime:
    A store owns its blocks while a recording runs. :meth:`PreparedStorage.close` (at the end of
    the recording) stops the growth thread, unlocks the blocks and drops the store's references:
    a *deferred close*. The mapping itself is unmapped by Python only when the last numpy view
    of its frames is garbage, so it can never be closed while a writer or a reader still holds
    one. Nothing here calls ``mmap.close()``.

Threading:
    The acquisition thread is the only writer (:meth:`FrameStore.take`). A :class:`Grower`
    thread appends blocks; publishing a block is one ``list.append`` the writer sees on its
    next ``take``. Preparation runs on a background thread (:func:`prepare_storage`), with a
    cancel event checked between 8 MiB touches.
"""
from __future__ import annotations

import ctypes
import itertools
import logging
import math
import mmap
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field, replace

import numpy as np

from . import memory_guard

logger = logging.getLogger(__name__)

PAGE = mmap.PAGESIZE
#: Bytes touched between two checks of the cancel event (and two GIL hand-overs).
TOUCH_CHUNK = 8 << 20

SLOT_STRICT = "strict"            # no free slot: stop recording (the scan is kept, incomplete)
SLOT_BEST_EFFORT = "best_effort"  # no free slot: allocate that one frame and count it as late
SLOT_POLICIES = (SLOT_STRICT, SLOT_BEST_EFFORT)

LOCK_REQUIRED = "required"        # a block that cannot be locked fails the preparation
LOCK_PREFERRED = "preferred"      # lock what the budget allows, warn about the rest
LOCK_OFF = "off"
LOCK_POLICIES = (LOCK_REQUIRED, LOCK_PREFERRED, LOCK_OFF)

STORAGE_MODES = ("preallocated", "dynamic")

DEFAULT_BLOCK_MIB = 64.0
DEFAULT_MARGIN = 0.10
#: The margin is at least this much recording time, and a store grows when it has less left.
MARGIN_MIN_S = 1.0
LOW_WATER_S = 1.0
#: Share of the free RAM a scan may plan to use (the rest stays for everything else).
MEMORY_SHARE = 0.8
#: Allowance for short-lived arrays while recording and building the cube (display frames,
#: the counts of a reflectance frame, the cube preview's own image).
TEMPORARY_BYTES = 64 << 20


class PreparationCancelled(Exception):
    """The preparation was cancelled (Stop pressed, window closed)."""


class StorageError(RuntimeError):
    """The storage could not be prepared (no memory, budget reached, lock required but failed)."""


def _round_up(value: int, step: int) -> int:
    return -(-int(value) // int(step)) * int(step)


def _gib(nbytes) -> str:
    if abs(nbytes) < 2 ** 30:
        return f"{nbytes / 2 ** 20:.1f} MiB" if abs(nbytes) >= 2 ** 20 else f"{nbytes / 2 ** 10:.0f} KiB"
    return f"{nbytes / 2 ** 30:.2f} GiB"


# ══════════════════════════════════════════════════════════════
#  Memory locking
# ══════════════════════════════════════════════════════════════

class _Locker:
    """``mlock``/``munlock`` (POSIX) or ``VirtualLock``/``VirtualUnlock`` (Windows) of one address
    range. Never raises: :meth:`lock` returns ``None`` when the range is locked, else the reason."""

    def __init__(self):
        self.kind = None
        self.unavailable = ""
        self._ws_lock = threading.Lock()
        try:
            if sys.platform == "win32":
                from ctypes import wintypes
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                self._vlock, self._vunlock = k32.VirtualLock, k32.VirtualUnlock
                for fn in (self._vlock, self._vunlock):
                    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                    fn.restype = wintypes.BOOL
                self._get_ws = k32.GetProcessWorkingSetSize
                self._get_ws.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                         ctypes.POINTER(ctypes.c_size_t)]
                self._get_ws.restype = wintypes.BOOL
                self._set_ws = k32.SetProcessWorkingSetSize
                self._set_ws.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t]
                self._set_ws.restype = wintypes.BOOL
                self._process = k32.GetCurrentProcess
                self._process.restype = wintypes.HANDLE
                self.kind = "VirtualLock"
            else:
                libc = ctypes.CDLL(None, use_errno=True)
                self._mlock, self._munlock = libc.mlock, libc.munlock
                for fn in (self._mlock, self._munlock):
                    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                    fn.restype = ctypes.c_int
                self.kind = "mlock"
        except Exception as exc:          # no libc / kernel32: nothing can be locked
            self.unavailable = f"memory locking unavailable ({exc})"

    def _grow_working_set(self, delta: int) -> str | None:
        """Windows: VirtualLock can lock no more than the minimum working set, so move it."""
        lo, hi = ctypes.c_size_t(), ctypes.c_size_t()
        handle = self._process()
        if not self._get_ws(handle, ctypes.byref(lo), ctypes.byref(hi)):
            return f"GetProcessWorkingSetSize failed (error {ctypes.get_last_error()})"
        new_lo = max(int(lo.value) + delta, 1 << 20)
        new_hi = max(int(hi.value) + delta, new_lo + (1 << 20))
        if not self._set_ws(handle, new_lo, new_hi):
            return f"SetProcessWorkingSetSize failed (error {ctypes.get_last_error()})"
        return None

    def lock(self, address: int, nbytes: int) -> str | None:
        if self.kind is None:
            return self.unavailable or "memory locking unavailable"
        if self.kind == "mlock":
            if self._mlock(ctypes.c_void_p(address), ctypes.c_size_t(nbytes)) == 0:
                return None
            err = ctypes.get_errno()
            import os
            hint = " (raise RLIMIT_MEMLOCK: ulimit -l / LimitMEMLOCK, or CAP_IPC_LOCK)" if err in (1, 12) else ""
            return f"mlock failed: {os.strerror(err)}{hint}"
        with self._ws_lock:
            problem = self._grow_working_set(nbytes + (1 << 20))
            if problem:
                return problem
            if self._vlock(ctypes.c_void_p(address), ctypes.c_size_t(nbytes)):
                return None
            error = ctypes.get_last_error()
            self._grow_working_set(-(nbytes + (1 << 20)))
            return f"VirtualLock failed (error {error})"

    def unlock(self, address: int, nbytes: int) -> None:
        try:
            if self.kind == "mlock":
                self._munlock(ctypes.c_void_p(address), ctypes.c_size_t(nbytes))
            elif self.kind == "VirtualLock":
                with self._ws_lock:
                    self._vunlock(ctypes.c_void_p(address), ctypes.c_size_t(nbytes))
                    self._grow_working_set(-(nbytes + (1 << 20)))
        except Exception:
            logger.debug("Unlocking %d bytes failed", nbytes, exc_info=True)


_LOCKER = None
_LOCKER_GUARD = threading.Lock()


def locker() -> _Locker:
    """The process's one :class:`_Locker`."""
    global _LOCKER
    with _LOCKER_GUARD:
        if _LOCKER is None:
            _LOCKER = _Locker()
        return _LOCKER


class LockBudget:
    """How much of one recording may be locked, and what was.

    Args:
        policy: :data:`LOCK_REQUIRED`, :data:`LOCK_PREFERRED` or :data:`LOCK_OFF`.
        max_bytes: Ceiling of locked bytes for this recording (the ``record_max_locked_mib``
            setting); ``RLIMIT_MEMLOCK`` lowers it further on POSIX.
    """

    def __init__(self, policy: str, max_bytes: int):
        if policy not in LOCK_POLICIES:
            raise ValueError(f"lock policy must be one of {LOCK_POLICIES}, not {policy!r}")
        self.policy = policy
        limit = memory_guard.memlock_limit()
        if limit is not None and memory_guard.can_lock_beyond_rlimit():
            limit = None                  # CAP_IPC_LOCK (or root): the soft limit does not apply
        self.rlimit = limit
        self.cap = int(max_bytes) if limit is None else min(int(max_bytes), int(limit))
        self.locked = 0
        self.failures: list[str] = []
        self._lock = threading.Lock()

    def try_lock(self, block: "MappedBlock") -> bool:
        """Lock ``block`` if the policy and the budget allow; ``False`` (reason kept) otherwise."""
        if self.policy == LOCK_OFF:
            return False
        with self._lock:
            if self.locked + block.nbytes > self.cap:
                why = (f"lock budget of {_gib(self.cap)} reached"
                       + (f" (RLIMIT_MEMLOCK {_gib(self.rlimit)})" if self.rlimit is not None
                          and self.rlimit <= self.cap else ""))
                if why not in self.failures:
                    self.failures.append(why)
                return False
            self.locked += block.nbytes          # claimed before the call, so two threads cannot overrun
        reason = block.lock()
        if reason is None:
            return True
        with self._lock:
            self.locked -= block.nbytes
            if reason not in self.failures:
                self.failures.append(reason)
        return False

    def release(self, block: "MappedBlock") -> None:
        if block.locked:
            block.unlock()
            with self._lock:
                self.locked -= block.nbytes

    def status(self, reserved: int) -> str:
        """``locked``, ``partly locked``, ``not locked`` or ``off`` against ``reserved`` bytes."""
        if self.policy == LOCK_OFF:
            return "off"
        if self.locked >= reserved and not self.failures:
            return "locked"
        return "partly locked" if self.locked else "not locked"


# ══════════════════════════════════════════════════════════════
#  Ownership: every mapping alive
# ══════════════════════════════════════════════════════════════

class BlockRegistry:
    """Process-wide ledger of the frame-storage mappings still alive.

    A mapping counts from its allocation until Python unmaps it, i.e. until neither its store
    nor any view of its frames holds it. ``outstanding`` after a scan's frames were let go
    therefore shows memory still held by someone (a leak check, and what a capacity check
    cannot get back).

    Each mapping is counted under a kind: the stream that took it (``record`` / ``raw``, see
    :meth:`MappedBlock.tag`), else ``untagged``. A new scan may count only the ``record`` blocks
    as coming back (the cube preview lets them go); ``raw`` blocks still mapped at Start are held
    by a Spectrogram Viewer or a save of the last raw spectrogram, which keep them.
    """

    def __init__(self):
        self._lock = threading.RLock()     # a finalizer may run inside a locked section
        self.mapped_bytes = 0
        self.mapped_blocks = 0
        self.peak_bytes = 0
        self.released_bytes = 0
        self.by_kind: dict = {}
        self.attached_bytes = 0            # mappings of another process's blocks (readers)
        self.attached_blocks = 0
        self.attached_peak = 0
        self.remote_bytes = 0              # blocks made here that a reader process still holds
        self._remote: dict = {}            # name -> entry (see remote_hold)
        self._remote_by_cell: dict = {}    # id(kind cell) -> entry
        self._live: set = set()            # id(kind cell) of owner mappings still mapped here

    def track(self, mapping, nbytes: int, role: str = "owner", on_unmapped=None) -> list:
        """Count ``mapping`` until it is unmapped; returns its kind cell (for :meth:`retag`).

        A ``role="reader"`` mapping is shared memory some *other* process created and owns: the
        same physical pages are already in that process's ``mapped_bytes``. It is counted apart
        (``attached_*``) and never in ``mapped_bytes`` / ``by_kind``, so no budget or leak check
        counts one block of RAM twice.

        ``on_unmapped()`` is called (from whichever thread drops the last view, outside the lock)
        once the mapping is really gone: the moment a release handshake may be reported.
        """
        if role == "reader":
            with self._lock:
                self.attached_bytes += nbytes
                self.attached_blocks += 1
                self.attached_peak = max(self.attached_peak, self.attached_bytes)
            weakref.finalize(mapping, self._detached, nbytes, on_unmapped)
            return [ATTACHED]
        cell = [UNTAGGED]
        with self._lock:
            self._live.add(id(cell))
        with self._lock:
            self.mapped_bytes += nbytes
            self.mapped_blocks += 1
            self.peak_bytes = max(self.peak_bytes, self.mapped_bytes)
            self.by_kind[UNTAGGED] = self.by_kind.get(UNTAGGED, 0) + nbytes
        weakref.finalize(mapping, self._unmapped, nbytes, cell, on_unmapped)
        return cell

    def retag(self, cell: list, nbytes: int, kind: str) -> None:
        """Count a tracked mapping under ``kind`` from now on."""
        with self._lock:
            if cell[0] == kind or cell[0] == ATTACHED:
                return
            self.by_kind[cell[0]] = self.by_kind.get(cell[0], 0) - nbytes
            self.by_kind[kind] = self.by_kind.get(kind, 0) + nbytes
            cell[0] = kind

    def _unmapped(self, nbytes: int, cell: list, on_unmapped=None) -> None:
        with self._lock:
            self.mapped_bytes -= nbytes
            self.mapped_blocks -= 1
            self.released_bytes += nbytes
            self.by_kind[cell[0]] = self.by_kind.get(cell[0], 0) - nbytes
            self._live.discard(id(cell))
            entry = self._remote_by_cell.get(id(cell))
            if entry is not None:
                entry["here"] = False         # only the reader process keeps these pages now
        if on_unmapped is not None:
            on_unmapped()

    def remote_hold(self, name: str, nbytes: int, cell: list) -> bool:
        """``name`` (a block made here, ``cell`` = its kind cell) is, or may be, mapped by a reader
        in another process: its pages stay in RAM until that reader lets go, whatever this process
        does. Counted once per name (never added to ``mapped_bytes``: the same pages), and
        remembered with whether this process still maps it (``here``): only then does the block
        count as reclaimable-by-releasing. Returns False when ``name`` is already held."""
        with self._lock:
            if name in self._remote:
                return False
            entry = {"name": name, "nbytes": int(nbytes), "cell": cell, "here": id(cell) in self._live}
            self._remote[name] = entry
            self._remote_by_cell[id(cell)] = entry
            self.remote_bytes += int(nbytes)
            return True

    def remote_free(self, name: str) -> bool:
        """The last reader process let go of ``name`` (released, or died: the OS unmapped it)."""
        with self._lock:
            entry = self._remote.pop(name, None)
            if entry is None:
                return False
            self._remote_by_cell.pop(id(entry["cell"]), None)
            self.remote_bytes -= entry["nbytes"]
            return True

    def remote_names(self) -> list:
        with self._lock:
            return sorted(self._remote)

    def _detached(self, nbytes: int, on_unmapped=None) -> None:
        with self._lock:
            self.attached_bytes -= nbytes
            self.attached_blocks -= 1
        if on_unmapped is not None:
            on_unmapped()

    def snapshot(self) -> dict:
        with self._lock:
            remote_by_kind, remote_mapped = {}, {}
            for entry in self._remote.values():
                kind = entry["cell"][0]
                remote_by_kind[kind] = remote_by_kind.get(kind, 0) + entry["nbytes"]
                if entry["here"]:
                    remote_mapped[kind] = remote_mapped.get(kind, 0) + entry["nbytes"]
            return {"mapped_bytes": self.mapped_bytes, "mapped_blocks": self.mapped_blocks,
                    "peak_bytes": self.peak_bytes, "released_bytes": self.released_bytes,
                    "mapped_by_kind": {k: v for k, v in self.by_kind.items() if v},
                    "attached_bytes": self.attached_bytes, "attached_blocks": self.attached_blocks,
                    "attached_peak": self.attached_peak, "remote_held_bytes": self.remote_bytes,
                    "remote_held_blocks": len(self._remote),
                    "remote_held_by_kind": remote_by_kind,
                    "remote_mapped_by_kind": remote_mapped}


UNTAGGED = "untagged"
ATTACHED = "attached"        # kind cell of a mapping another process owns (see BlockRegistry.track)
REGISTRY = BlockRegistry()


# ══════════════════════════════════════════════════════════════
#  Allocation
# ══════════════════════════════════════════════════════════════

class MappedBlock:
    """One page-aligned RAM mapping: anonymous and process-local, or (``mapping=`` given by
    :class:`~modules.acquisition.shared_blocks.SharedBlockAllocator`) a shared-memory segment.

    This is the *block interface* the stores use: ``nbytes``, ``handle``, ``role``, ``backing``,
    ``locked``, ``address``, :meth:`frames`, :meth:`touch`, :meth:`lock`, :meth:`unlock`,
    :meth:`tag`, :meth:`release`. Three things are kept separate on purpose:

    * *RAM only* is a property of the backing (``backing``): anonymous memory, a pagefile-backed
      section or a tmpfs object, never a file the application owns.
    * *Locked* (``locked``, :meth:`lock`) is the swap policy and belongs to the process that owns
      the block; a ``role="reader"`` mapping is never locked and never touched.
    * *Role*: ``owner`` created the memory (writes, touches, locks, may unlink); ``reader``
      attached to another process's block and only reads (its arrays are read-only).

    The block's own array and every frame view taken from it keep the mapping alive (numpy
    holds the buffer export); :meth:`release` only drops the block's reference.
    """

    handle = None        # a shared block carries the handle another process attaches by
    role = "owner"
    backing = "anonymous"

    def __init__(self, nbytes: int, registry: BlockRegistry = REGISTRY, *, mapping=None,
                 role: str = "owner", handle=None, backing: str | None = None, on_unmapped=None):
        if mapping is None:
            size = _round_up(max(int(nbytes), 1), PAGE)
            if sys.platform == "win32":
                mapping = mmap.mmap(-1, size)          # pagefile-backed section, never a named file
            else:
                mapping = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                                    prot=mmap.PROT_READ | mmap.PROT_WRITE)
        else:
            size = int(nbytes)
            if size > len(mapping):
                raise ValueError(f"block of {size} bytes over a {len(mapping)}-byte mapping")
        self.nbytes = size
        self.locked = False
        self.role = role
        self.handle = handle
        if backing is not None:
            self.backing = backing
        self._u8 = np.frombuffer(mapping, dtype=np.uint8, count=size)
        if role == "reader":
            self._u8.flags.writeable = False           # a reader can never change the creator's frames
        self.address = int(self._u8.ctypes.data)
        self._registry = registry
        self._kind = registry.track(mapping, size, role, on_unmapped)
        # no reference to ``mapping`` is kept here: the arrays hold it, and it goes with the last one

    def tag(self, kind: str) -> None:
        """Count this mapping under ``kind`` (the stream it belongs to) in the registry."""
        self._registry.retag(self._kind, self.nbytes, kind)

    def frames(self, count: int, shape: tuple, dtype) -> np.ndarray:
        """A ``(count, *shape)`` C-contiguous array over the start of the block."""
        dtype = np.dtype(dtype)
        n = int(count) * int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if n > self.nbytes:
            raise ValueError(f"{count} frames of {shape} {dtype} do not fit {self.nbytes} bytes")
        return self._u8[:n].view(dtype).reshape((int(count), *tuple(shape)))

    def touch(self, cancel: threading.Event | None = None) -> None:
        """Write one byte per page so every page exists in RAM before it is needed."""
        if self.role == "reader":
            raise PermissionError("a reader mapping is never written: touching would zero the creator's frames")
        for start in range(0, self.nbytes, TOUCH_CHUNK):
            if cancel is not None and cancel.is_set():
                raise PreparationCancelled()
            self._u8[start:start + TOUCH_CHUNK:PAGE] = 0

    def lock(self) -> str | None:
        if self.role == "reader":
            return "a reader mapping is not locked (the process that created the block owns its residency)"
        reason = locker().lock(self.address, self.nbytes)
        self.locked = reason is None
        return reason

    def unlock(self) -> None:
        if self.locked:
            locker().unlock(self.address, self.nbytes)
            self.locked = False

    def release(self) -> None:
        """Drop the block's own reference (deferred close: unmapped with the last view)."""
        self._u8 = None


class LocalBlockAllocator:
    """Phase 1 allocator: process-local anonymous RAM. There is no path argument anywhere."""

    kind = "local"

    def __init__(self, registry: BlockRegistry = REGISTRY):
        self.registry = registry

    def allocate(self, nbytes: int) -> MappedBlock:
        return MappedBlock(nbytes, self.registry)


# ══════════════════════════════════════════════════════════════
#  Plan
# ══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class StreamLayout:
    """The slot of one stream and the part of it a frame publishes.

    Args:
        slot_shape: Shape of one slot (``(rows, bands)`` binned, ``(rows, pixels)`` raw).
        dtype: Slot dtype (``uint16`` counts, ``float32`` reflectance, the raw sensor dtype).
        rows: ``(start, stop)`` rows a committed frame shows (the keystone crop of a counts
            slot, which holds the full binned frame); ``None`` = the whole slot.
    """

    slot_shape: tuple
    dtype: str
    rows: tuple | None = None

    @property
    def slot_bytes(self) -> int:
        return int(np.prod(self.slot_shape, dtype=np.int64)) * np.dtype(self.dtype).itemsize

    @property
    def frame_shape(self) -> tuple:
        if self.rows is None:
            return tuple(self.slot_shape)
        return (self.rows[1] - self.rows[0], *tuple(self.slot_shape[1:]))

    @property
    def frame_bytes(self) -> int:
        return int(np.prod(self.frame_shape, dtype=np.int64)) * np.dtype(self.dtype).itemsize


@dataclass(frozen=True)
class RecordingPlan:
    """What one recording reserves before the stage moves, and how it may grow.

    ``record`` is the binned stream (counts, or float32 reflectance when the recording is
    multiplied by factors); ``raw`` the Keep Spectrogram stream (``None`` = off).
    """

    record: StreamLayout
    raw: StreamLayout | None
    frame_rate_hz: float
    seconds: float
    expected_frames: int
    reserve_frames: int
    record_frames_per_block: int
    raw_frames_per_block: int
    low_water_frames: int
    slot_policy: str = SLOT_STRICT
    lock_policy: str = LOCK_PREFERRED
    max_locked_bytes: int = 0
    budget_bytes: int = 0          # ceiling of the recording's blocks (0 = no growth beyond the reserve)

    def blocks(self, stream: str) -> int:
        """Blocks reserved up front for ``'record'`` or ``'raw'``."""
        if stream == "raw":
            return 0 if self.raw is None else math.ceil(self.reserve_frames / self.raw_frames_per_block)
        return math.ceil(self.reserve_frames / self.record_frames_per_block)

    def block_bytes(self, stream: str) -> int:
        if stream == "raw":
            return 0 if self.raw is None else _round_up(self.raw_frames_per_block * self.raw.slot_bytes, PAGE)
        return _round_up(self.record_frames_per_block * self.record.slot_bytes, PAGE)

    @property
    def reserve_bytes(self) -> int:
        """Bytes reserved before the stage moves (whole blocks, whole pages)."""
        return sum(self.blocks(s) * self.block_bytes(s) for s in ("record", "raw"))


def frames_per_block(slot_bytes: int, frame_rate_hz: float, block_bytes: int) -> int:
    """Slots in one block: at least one second of frames and at least ``block_bytes``."""
    by_bytes = int(block_bytes) // max(int(slot_bytes), 1)
    return max(1, by_bytes, int(math.ceil(frame_rate_hz)))


def make_plan(record: StreamLayout, raw: StreamLayout | None, seconds: float, frame_rate_hz: float, *,
              margin: float = DEFAULT_MARGIN, block_mib: float = DEFAULT_BLOCK_MIB,
              slot_policy: str = SLOT_STRICT, lock_policy: str = LOCK_PREFERRED,
              max_locked_bytes: int | None = None) -> RecordingPlan:
    """The reservation for a scan of ``seconds`` at ``frame_rate_hz``.

    The expected frames get a margin of ``max(margin, 1 s of frames)``; the blocks hold at
    least one second of frames and ``block_mib`` MiB. The memory budget is set afterwards
    (:func:`with_budget`). ``max_locked_bytes=None`` locks up to half of the physical RAM.
    """
    if slot_policy not in SLOT_POLICIES:
        raise ValueError(f"slot policy must be one of {SLOT_POLICIES}, not {slot_policy!r}")
    if lock_policy not in LOCK_POLICIES:
        raise ValueError(f"lock policy must be one of {LOCK_POLICIES}, not {lock_policy!r}")
    if not (frame_rate_hz and frame_rate_hz > 0 and math.isfinite(frame_rate_hz)):
        raise ValueError(f"frame rate must be a positive number, not {frame_rate_hz!r}")
    seconds = max(float(seconds), 0.0)
    expected = int(math.ceil(seconds * frame_rate_hz))
    margin_frames = max(int(math.ceil(expected * max(margin, 0.0))), int(math.ceil(MARGIN_MIN_S * frame_rate_hz)))
    block_bytes = int(block_mib * 2 ** 20)
    if max_locked_bytes is None:
        total = memory_guard.total_bytes()
        max_locked_bytes = (total // 2) if total else 0
    return RecordingPlan(
        record=record, raw=raw, frame_rate_hz=float(frame_rate_hz), seconds=seconds,
        expected_frames=expected, reserve_frames=expected + margin_frames,
        record_frames_per_block=frames_per_block(record.slot_bytes, frame_rate_hz, block_bytes),
        raw_frames_per_block=(frames_per_block(raw.slot_bytes, frame_rate_hz, block_bytes) if raw else 1),
        low_water_frames=int(math.ceil(LOW_WATER_S * frame_rate_hz)),
        slot_policy=slot_policy, lock_policy=lock_policy, max_locked_bytes=int(max_locked_bytes))


# ══════════════════════════════════════════════════════════════
#  Capacity
# ══════════════════════════════════════════════════════════════

@dataclass
class MemoryEstimate:
    """Peak memory of one scan, from what will really be allocated (bytes).

    ``recording`` = the reserved blocks (whole blocks, whole pages); ``growth`` = the block
    each store may be preparing when the recording ends; ``cube`` = the cube built after the
    scan (one published frame per reserved frame); ``to_counts`` = the float32 block still held while a
    reflectance recording is turned back into counts; ``temporary`` = short-lived arrays.
    ``outstanding`` = frame-storage mappings still held from before (already missing from the
    free memory, so reported but not added again); ``reclaimable`` = the part of them a new scan
    gets back when the cube preview lets the last scan's frames go (its ``record`` blocks: raw
    blocks still mapped are held by a viewer or a save); ``gpu_pool`` = CuPy's pool (on Jetson it is
    in the same RAM and already allocated, so likewise only reported).

    The raw spectrogram (Keep Spectrogram) adds nothing beyond its blocks: the scan hands its
    recorded frames on as a ``FrameSequence`` (viewer, HDF5 save), never a stacked copy.
    """

    recording: int
    growth: int
    cube: int
    to_counts: int
    temporary: int = TEMPORARY_BYTES
    outstanding: int = 0
    reclaimable: int = 0
    gpu_pool: int = 0
    available: int | None = None
    share: float = MEMORY_SHARE
    remote_held: int = 0

    @property
    def total(self) -> int:
        return self.recording + self.growth + self.cube + self.to_counts + self.temporary

    @property
    def allowed(self) -> int | None:
        return None if self.available is None else int(self.available * self.share)

    def describe(self) -> str:
        parts = [f"recording {_gib(self.recording)}", f"growth {_gib(self.growth)}",
                 f"cube {_gib(self.cube)}"]
        if self.to_counts:
            parts.append(f"to-counts {_gib(self.to_counts)}")
        parts.append(f"temporary {_gib(self.temporary)}")
        text = f"need {_gib(self.total)} (" + ", ".join(parts) + ")"
        if self.available is not None:
            text += f"; {_gib(self.allowed)} allowed of {_gib(self.available)} free"
        if self.outstanding:
            text += f"; {_gib(self.outstanding)} still held by earlier frames"
            kept = self.outstanding - self.reclaimable
            if kept > 0:
                text += f" ({_gib(kept)} by a Spectrogram Viewer or a save of the last raw spectrogram)"
        if self.remote_held:
            text += f"; {_gib(self.remote_held)} still mapped by the reading process"
        if self.gpu_pool:
            text += f"; GPU pool {_gib(self.gpu_pool)}"
        return text


def estimate_memory(plan: RecordingPlan, available: int | None = None, outstanding: int | None = None,
                    gpu_pool: int | None = None, reclaim: bool = False,
                    reclaimable: int | None = None) -> MemoryEstimate:
    """The peak memory of ``plan`` (see :class:`MemoryEstimate`); ``available`` defaults to the
    free RAM now, ``outstanding`` and ``reclaimable`` to :data:`REGISTRY` (all mapped blocks,
    and the ``record`` ones), ``gpu_pool`` to CuPy's pool. ``reclaimable`` defaults to
    ``outstanding`` when only ``outstanding`` is given.

    ``reclaim``: the reclaimable mappings (the previous scan's frames, held by its preview) will
    be let go before this storage is allocated, so they count as free; raw blocks still held by a
    Spectrogram Viewer or a running save do not. The caller lets the preview's frames go and
    checks again without it before allocating."""
    remote_held = 0
    if outstanding is None:
        snapshot = REGISTRY.snapshot()
        outstanding = snapshot["mapped_bytes"]
        remote_held = snapshot["remote_held_bytes"]
        if reclaimable is None:
            # A block a reader process still maps does not come back when this process lets go of
            # it: its pages stay in RAM until the reader does (release handshake).
            reclaimable = max(0, snapshot["mapped_by_kind"].get("record", 0)
                              - snapshot["remote_mapped_by_kind"].get("record", 0))
    elif reclaimable is None:
        reclaimable = outstanding
    record_float = np.dtype(plan.record.dtype) == np.float32
    est = MemoryEstimate(
        recording=plan.reserve_bytes,
        growth=plan.block_bytes("record") + plan.block_bytes("raw"),
        cube=plan.reserve_frames * plan.record.frame_bytes,
        to_counts=plan.block_bytes("record") if record_float else 0,
        outstanding=int(outstanding),
        reclaimable=min(int(reclaimable), int(outstanding)),
        gpu_pool=int(memory_guard.gpu_memory().get("pool_total", 0)) if gpu_pool is None else int(gpu_pool),
        available=memory_guard.available_bytes() if available is None else int(available),
        remote_held=int(remote_held))
    if reclaim and est.available is not None:
        est.available += est.reclaimable
    return est


def capacity_problem(estimate: MemoryEstimate) -> str | None:
    """Why the scan does not fit (``None`` = it does, or the free memory is unknown)."""
    allowed = estimate.allowed
    if allowed is None or estimate.total <= allowed:
        return None
    return f"not enough free memory: {estimate.describe()}"


def bytes_per_frame(plan: RecordingPlan) -> int:
    """Memory one more recorded frame adds at the peak (slot + cube + raw slot)."""
    per = plan.record.slot_bytes + plan.record.frame_bytes
    if plan.raw is not None:
        per += plan.raw.slot_bytes
    return per


def _peak_bytes(plan: RecordingPlan, reserve_frames: int, estimate: MemoryEstimate) -> int:
    """:attr:`MemoryEstimate.total` of ``plan`` had it reserved ``reserve_frames`` frames."""
    total = estimate.growth + estimate.to_counts + estimate.temporary
    for stream, layout, per_block in (("record", plan.record, plan.record_frames_per_block),
                                      ("raw", plan.raw, plan.raw_frames_per_block)):
        if layout is None:
            continue
        total += math.ceil(reserve_frames / per_block) * plan.block_bytes(stream)    # whole blocks
    return total + reserve_frames * plan.record.frame_bytes                           # the cube


def max_seconds(plan: RecordingPlan, estimate: MemoryEstimate) -> float | None:
    """The longest scan of this layout that fits ``estimate.allowed`` with the same margin rule
    (whole blocks counted); ``None`` = the free memory is unknown, 0 = none fits."""
    allowed = estimate.allowed
    if allowed is None:
        return None
    margin = plan.reserve_frames - plan.expected_frames
    share = margin / plan.expected_frames if plan.expected_frames else DEFAULT_MARGIN

    def fits(seconds: float) -> bool:
        expected = int(math.ceil(seconds * plan.frame_rate_hz))
        extra = max(int(math.ceil(expected * share)), int(math.ceil(MARGIN_MIN_S * plan.frame_rate_hz)))
        return _peak_bytes(plan, expected + extra, estimate) <= allowed

    lo, hi = 0.0, max(plan.seconds, 1.0)
    if not fits(lo):
        return 0.0
    while fits(hi) and hi < 86400.0 * 7:
        lo, hi = hi, hi * 2.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    return lo


def with_budget(plan: RecordingPlan, estimate: MemoryEstimate) -> RecordingPlan:
    """``plan`` with the ceiling its blocks may grow to: the share of the allowed memory that the
    recording itself takes at the peak (the cube grows with it)."""
    allowed = estimate.allowed
    if allowed is None:
        budget = plan.reserve_bytes + 8 * (plan.block_bytes("record") + plan.block_bytes("raw"))
    else:
        slots = plan.record.slot_bytes + (plan.raw.slot_bytes if plan.raw else 0)
        share = slots / bytes_per_frame(plan)
        budget = int((allowed - estimate.to_counts - estimate.temporary) * share)
        if estimate.total <= allowed:     # the check counted one growth block per stream: allow it
            budget = max(budget, plan.reserve_bytes + estimate.growth)
    return replace(plan, budget_bytes=max(int(budget), plan.reserve_bytes))


# ══════════════════════════════════════════════════════════════
#  Storage
# ══════════════════════════════════════════════════════════════

class MemoryBudget:
    """Bytes the blocks of one recording may take (shared by its stores and its grower)."""

    def __init__(self, limit: int):
        self.limit = int(limit)
        self.used = 0
        self._lock = threading.Lock()

    def take(self, nbytes: int) -> bool:
        with self._lock:
            if self.used + nbytes > self.limit:
                return False
            self.used += nbytes
            return True

    def give(self, nbytes: int) -> None:
        with self._lock:
            self.used -= nbytes


class FrameStore:
    """Slots of one stream in RAM blocks.

    The writer (the acquisition thread) takes slots in order with :meth:`take` and never gets one
    back: a slot taken stays that frame's whether it is committed or aborted, so a view handed
    to anyone is never written again. Blocks are added by preparation and by the grower;
    adding one publishes it with a single ``list.append``.
    """

    def __init__(self, name: str, layout: StreamLayout, frames_per_block: int, budget: MemoryBudget,
                 locks: LockBudget, allocator: LocalBlockAllocator | None = None):
        self.name = name
        self.layout = layout
        self.slot_shape = tuple(layout.slot_shape)
        self.dtype = np.dtype(layout.dtype)
        self.rows = None if layout.rows is None else slice(*layout.rows)
        self.frames_per_block = int(frames_per_block)
        self.block_bytes = _round_up(self.frames_per_block * layout.slot_bytes, PAGE)
        self._budget = budget
        self._locks = locks
        self._allocator = allocator or LocalBlockAllocator()
        self._blocks: list[MappedBlock] = []
        self._arrays: list[np.ndarray] = []
        self._next = 0
        self.last_slot = None
        self._publish_lock = threading.Lock()   # a block is published or the store closed, not both
        self.closed = False
        self.exhausted = False             # the budget refused a block
        self.growing = False               # a block is being added now (grower)
        self.timings = {"alloc_ms": 0.0, "touch_ms": 0.0, "lock_ms": 0.0}
        self.grow_events: list[tuple] = []  # (start perf_counter_ns, ms, bytes, locked)

    @property
    def capacity(self) -> int:
        return len(self._arrays) * self.frames_per_block

    @property
    def taken(self) -> int:
        return self._next

    @property
    def free(self) -> int:
        return self.capacity - self._next

    @property
    def reserved_bytes(self) -> int:
        return len(self._arrays) * self.block_bytes

    @property
    def locked_blocks(self) -> int:
        return sum(1 for b in self._blocks if b.locked)

    def add_block(self, cancel: threading.Event | None = None, grow: bool = False) -> bool:
        """Allocate, touch and (by policy) lock one block, then publish it.

        Returns:
            ``False`` when the store is closed or the memory budget is reached.

        Raises:
            PreparationCancelled: ``cancel`` was set while touching.
            StorageError: the lock policy is ``required`` and the block could not be locked, or
                the operating system refused the memory.
        """
        if self.closed or not self._budget.take(self.block_bytes):
            if not self.closed:
                self.exhausted = True
            return False
        start = time.perf_counter_ns()
        self.growing = grow
        try:
            try:
                block = self._allocator.allocate(self.block_bytes)
            except (OSError, MemoryError, ValueError) as exc:
                raise StorageError(f"{self.name}: {_gib(self.block_bytes)} block refused by the "
                                   f"operating system ({exc})") from exc
            tag = getattr(block, "tag", None)
            if tag is not None:
                tag(self.name)                       # "record" / "raw": what a new scan may reclaim
            allocated = time.perf_counter_ns()
            try:
                block.touch(cancel)
                touched = time.perf_counter_ns()
                locked = self._locks.try_lock(block)
                done = time.perf_counter_ns()
                if not locked and self._locks.policy == LOCK_REQUIRED:
                    raise StorageError(f"{self.name}: memory lock required but failed: "
                                       + "; ".join(self._locks.failures))
                array = block.frames(self.frames_per_block, self.slot_shape, self.dtype)
            except BaseException:
                self._locks.release(block)
                block.release()
                raise
        except BaseException:
            self._budget.give(self.block_bytes)
            self.growing = False
            raise
        with self._publish_lock:
            published = not self.closed
            if published:
                self._blocks.append(block)
                self._arrays.append(array)     # publication: the writer sees it on its next take()
        self.growing = False
        if not published:                  # closed while this block was prepared: never published
            del array
            self._locks.release(block)
            block.release()
            self._budget.give(self.block_bytes)
            return False
        self.timings["alloc_ms"] += (allocated - start) / 1e6
        self.timings["touch_ms"] += (touched - allocated) / 1e6
        self.timings["lock_ms"] += (done - touched) / 1e6
        if grow:
            self.grow_events.append((start, (done - start) / 1e6, self.block_bytes, locked))
        return True

    def take(self) -> np.ndarray | None:
        """The next free slot (writer only), or ``None`` when every published block is used."""
        index = self._next
        block, slot = divmod(index, self.frames_per_block)
        arrays = self._arrays
        if block >= len(arrays):
            return None
        self._next = index + 1
        self.last_slot = index                 # the global index of the slot just handed out (the journal names it)
        return arrays[block][slot]

    def published(self, slot: np.ndarray) -> np.ndarray:
        """The read-only view of ``slot`` a committed frame shows (the store's rows)."""
        view = slot[self.rows] if self.rows is not None else slot.view()
        view.flags.writeable = False
        return view

    def close(self) -> dict:
        """Unlock and let go of every block (deferred close); views already handed out keep their
        mapping alive. Idempotent. Returns the store's summary."""
        summary = self.summary()
        with self._publish_lock:
            if self.closed:
                return summary
            self.closed = True
            blocks, self._blocks, self._arrays = self._blocks, [], []
        for block in blocks:
            self._locks.release(block)
            block.release()
            self._budget.give(self.block_bytes)
        return summary

    def summary(self) -> dict:
        grows = [ms for _, ms, _, _ in self.grow_events]
        return {"stream": self.name, "slot_shape": self.slot_shape, "dtype": str(self.dtype),
                "frames_per_block": self.frames_per_block, "block_bytes": self.block_bytes,
                "blocks": len(self._arrays), "locked_blocks": self.locked_blocks,
                "reserved_bytes": self.reserved_bytes, "taken": self._next,
                "grown_blocks": len(grows), "grow_ms_max": max(grows) if grows else 0.0,
                "exhausted": self.exhausted, **{k: round(v, 1) for k, v in self.timings.items()}}


class Grower(threading.Thread):
    """Adds a block to a store whose free slots fall under ``low_water`` while a recording runs,
    so the writer never allocates. One per recording; stopped by :meth:`PreparedStorage.close`.
    """

    def __init__(self, stores: list, low_water: int):
        super().__init__(name="frame-store-grower", daemon=True)
        self._stores = [s for s in stores if s is not None]
        self._low = max(int(low_water), 1)
        # never ``_stop`` / ``_started``...: threading.Thread uses those names itself (Python <= 3.12
        # calls ``self._stop()`` inside join())
        self._wake_event = threading.Event()
        self._halt_event = threading.Event()
        self.error: str | None = None

    def poke(self) -> None:
        self._wake_event.set()

    def busy(self) -> bool:
        return any(s.growing for s in self._stores)

    def run(self) -> None:
        while not self._halt_event.is_set():
            self._wake_event.wait(0.25)
            self._wake_event.clear()
            for store in self._stores:
                while not self._halt_event.is_set() and not store.exhausted and store.free < self._low:
                    try:
                        if not store.add_block(cancel=self._halt_event, grow=True):
                            break
                    except PreparationCancelled:
                        return
                    except Exception as exc:          # recorded; the writer then runs out (strict stop)
                        self.error = f"{store.name}: {exc}"
                        logger.error("Frame storage could not grow: %s", self.error)
                        store.exhausted = True
                        break

    def stop(self, timeout: float = 5.0) -> bool:
        """Stop growing; True when the thread has ended. A block still being prepared sees the
        cancel event within one 8 MiB touch, and one published after its store closed is let go
        by :meth:`FrameStore.add_block` itself."""
        self._halt_event.set()
        self._wake_event.set()
        if threading.current_thread() is not self:
            self.join(timeout)
        return not self.is_alive()


class PreparedStorage:
    """The stores of one recording, prepared before the stage moves and handed to the recorder
    (``ScanRecorder.prepare``). Started when recording is armed, closed when it is taken."""

    def __init__(self, plan: RecordingPlan, record: FrameStore, raw: FrameStore | None,
                 locks: LockBudget, budget: MemoryBudget, prepare_ms: float):
        self.plan = plan
        self.record = record
        self.raw = raw
        self.locks = locks
        self.budget = budget
        self.prepare_ms = prepare_ms
        self._grower: Grower | None = None
        self._closed = False
        self._report: dict | None = None
        self.journal = None            # a scan_journal.RecordingJournal when the recording publishes itself
        self.final_manifest = None     # the manifest as it was when the storage closed (after the grower's last block)

    @property
    def closed(self) -> bool:
        return self._closed

    def attach_journal(self, journal) -> None:
        """The journal this recording publishes into (:func:`prepare_storage` makes it)."""
        self.journal = journal

    def manifest(self) -> dict:
        """Which journal and blocks another process rebuilds this recording from
        (:func:`modules.acquisition.scan_journal.manifest_of`; call again after the grower added blocks)."""
        from .scan_journal import manifest_of
        return manifest_of(self)

    def seal_journal(self) -> bool:
        """The recording ended normally: publish what is staged and finish the journal."""
        return True if self.journal is None else self.journal.seal()

    def fits(self, factors) -> str | None:
        """Why a recording armed with ``factors`` cannot use this storage (``None`` = it can)."""
        record = self.plan.record
        if factors is None:
            if np.dtype(record.dtype) != np.uint16:
                return f"prepared for {record.dtype} frames, the recording is in counts"
            return None
        if np.dtype(record.dtype) != np.float32:
            return "prepared for counts, the recording is multiplied by factors"
        if tuple(np.shape(factors)) != tuple(record.slot_shape):
            return f"prepared for {tuple(record.slot_shape)} frames, the factors are {tuple(np.shape(factors))}"
        return None

    def start(self) -> None:
        """Start growing in the background (when recording is armed)."""
        if self._grower is None and not self._closed:
            self._grower = Grower([self.record, self.raw], self.plan.low_water_frames)
            self._grower.start()
            self._grower.poke()
            if self.journal is not None:
                self.journal.arm()

    def poke(self) -> None:
        if self._grower is not None:
            self._grower.poke()

    def growing(self) -> bool:
        return self._grower is not None and self._grower.busy()

    def close(self) -> dict:
        """Stop growing, unlock, let go of every block (deferred close). Idempotent."""
        if self._closed:
            return self._report or {}
        self._closed = True
        grower_ended = True
        stores = [self.record] + ([self.raw] if self.raw is not None else [])
        try:
            if self._grower is not None:
                grower_ended = self._grower.stop()
        finally:
            streams = [store.summary() for store in stores]
            reserved = sum(s["reserved_bytes"] for s in streams)
            lock_status = self.locks.status(reserved)          # before the blocks are unlocked
            if self.journal is not None and grower_ended:
                try:
                    self.final_manifest = self.manifest()      # every block frames may have been committed into
                except Exception:
                    logger.exception("final manifest not built")
            journal = None
            if self.journal is not None:
                self.journal.close()                           # aborts it when nobody sealed it
                journal = self.journal.summary()
            for store in stores:
                store.close()                                  # always: unlock and let go
        if not grower_ended:
            logger.warning("Frame storage grower still preparing a block at close; it lets it go itself")
        self._report = {
            "streams": streams, "reserved_bytes": reserved, "prepare_ms": round(self.prepare_ms, 1),
            "lock_policy": self.locks.policy, "lock_status": lock_status,
            "locked_bytes": sum(s["locked_blocks"] * s["block_bytes"] for s in streams),
            "lock_failures": list(self.locks.failures), "slot_policy": self.plan.slot_policy,
            "grow_error": None if self._grower is None else self._grower.error,
            "budget_bytes": self.budget.limit, "journal": journal}
        return self._report

    def describe(self) -> str:
        """One line for the log after preparation."""
        parts = []
        for store in (self.record, self.raw):
            if store is None:
                continue
            parts.append(f"{store.name} {len(store._arrays)} x {store.frames_per_block} frames "
                         f"({_gib(store.reserved_bytes)})")
        reserved = self.record.reserved_bytes + (self.raw.reserved_bytes if self.raw else 0)
        timings = {k: self.record.timings[k] + (self.raw.timings[k] if self.raw else 0.0)
                   for k in self.record.timings}
        return (f"{', '.join(parts)} in {self.prepare_ms:.0f} ms (alloc {timings['alloc_ms']:.0f}, "
                f"touch {timings['touch_ms']:.0f}, lock {timings['lock_ms']:.0f} ms); "
                f"{self.locks.status(reserved)} ({self.locks.policy}"
                + (f": {'; '.join(self.locks.failures)}" if self.locks.failures else "") + ")")


#: The :class:`~modules.acquisition.scan_journal.JournalConfig` every prepared recording gets unless
#: ``prepare_storage`` is told otherwise (``None`` = no journal, the Phase 1 behaviour). The tests set it
#: from ``HSI_RECORDING_JOURNAL`` so that the whole suite runs on the journal path too.
DEFAULT_JOURNAL = None
_UNSET = object()
_JOURNAL_GENERATIONS = itertools.count(1)


def prepare_storage(plan: RecordingPlan, *, cancel: threading.Event | None = None, progress=None,
                    allocator: LocalBlockAllocator | None = None, journal=_UNSET) -> PreparedStorage:
    """Reserve, touch and lock the blocks of ``plan`` (run it off the GUI thread).

    Args:
        plan: The reservation (:func:`make_plan`, :func:`with_budget`).
        cancel: Set to stop: the blocks prepared so far are let go and
            :class:`PreparationCancelled` is raised.
        progress: ``progress(done_bytes, total_bytes)`` after each block (any thread).
        allocator: The allocation layer (tests pass a slow or failing one).
        journal: A ``scan_journal.JournalConfig``: the recording also publishes each frame it commits as one
            journal row (``storage.journal``, ``storage.manifest()``); ``None`` = no journal; the default is
            :data:`DEFAULT_JOURNAL`. The journal block comes from the same kind of allocator as the frames.

    Raises:
        PreparationCancelled, StorageError.
    """
    start = time.perf_counter_ns()
    budget = MemoryBudget(plan.budget_bytes or plan.reserve_bytes)
    locks = LockBudget(plan.lock_policy, plan.max_locked_bytes)
    record = FrameStore("record", plan.record, plan.record_frames_per_block, budget, locks, allocator)
    raw = (FrameStore("raw", plan.raw, plan.raw_frames_per_block, budget, locks, allocator)
           if plan.raw is not None else None)
    work = [(record, plan.blocks("record"))] + ([(raw, plan.blocks("raw"))] if raw is not None else [])
    total = sum(store.block_bytes * n for store, n in work)
    done = 0
    try:
        for store, count in work:
            for _ in range(count):
                if not store.add_block(cancel):
                    raise StorageError(f"memory budget of {_gib(budget.limit)} reached while preparing "
                                       f"{store.name} frames")
                done += store.block_bytes
                if progress is not None:
                    progress(done, total)
    except BaseException:
        record.close()
        if raw is not None:
            raw.close()
        raise
    storage = PreparedStorage(plan, record, raw, locks, budget, (time.perf_counter_ns() - start) / 1e6)
    config = DEFAULT_JOURNAL if journal is _UNSET else journal
    if config is not None:
        from .scan_journal import RecordingJournal
        try:
            storage.attach_journal(RecordingJournal.create(allocator or LocalBlockAllocator(), plan, config,
                                                           next(_JOURNAL_GENERATIONS)))
            if plan.lock_policy != LOCK_OFF:
                storage.journal.block.lock()                   # best effort: a swapped-out row would stall a commit
        except BaseException:
            storage.close()
            raise
    return storage


# ══════════════════════════════════════════════════════════════
#  Report
# ══════════════════════════════════════════════════════════════

def _lat(stats: dict) -> str:
    if not stats:
        return "-"
    return (f"p50 {stats['p50']:.0f} / p95 {stats['p95']:.0f} / p99 {stats['p99']:.0f} / "
            f"p99.9 {stats['p99_9']:.0f} / max {stats['max']:.0f} us")


def format_memory_report(report: dict) -> str:
    """The ``Scan memory:`` log line of a recording (``ScanRecorder.last_storage_report`` plus the
    ``counters`` delta from arming to taking)."""
    parts = [f"storage={report.get('storage', '?')}"]
    if report.get("storage") == "preallocated":
        streams = report.get("streams") or []
        parts.append(", ".join(
            f"{s['stream']} {s['taken']} of {s['blocks'] * s['frames_per_block']} slots in {s['blocks']} blocks"
            + (f" (+{s['grown_blocks']} grown, max {s['grow_ms_max']:.0f} ms)" if s.get("grown_blocks") else "")
            for s in streams))
        parts.append(f"reserved {_gib(report.get('reserved_bytes', 0))}, prepared in {report.get('prepare_ms', 0):.0f} ms")
        parts.append(f"lock {report.get('lock_status')} ({report.get('lock_policy')}, "
                     f"{_gib(report.get('locked_bytes', 0))})"
                     + (f": {'; '.join(report['lock_failures'])}" if report.get("lock_failures") else ""))
        parts.append(f"slot policy {report.get('slot_policy')}, late {report.get('late_frames', 0)}, "
                     f"aborted {report.get('aborted', 0)}")
        if report.get("grow_error"):
            parts.append(f"grow error: {report['grow_error']}")
    if report.get("stop_reason"):
        parts.append(f"STOPPED: {report['stop_reason']}")
    parts.append(f"recorder {_lat(report.get('recorder_us') or {})}")
    growing = report.get("recorder_us_while_growing") or {}
    if growing:
        parts.append(f"while growing {_lat(growing)} over {growing['count']} frames")
    processing = report.get("processing_us") or {}
    if processing:
        parts.append(f"processing {_lat(processing)}")
        growing = report.get("processing_us_while_growing") or {}
        if growing:
            parts.append(f"processing while growing {_lat(growing)} over {growing['count']} frames "
                         f"(else {_lat(report.get('processing_us_normal') or {})})")
    counters = report.get("counters") or {}
    if counters:
        named = {"minor_faults": "minor faults", "major_faults": "major faults", "page_faults": "page faults",
                 "swap_in": "swap in", "swap_out": "swap out"}
        parts.append(", ".join(f"{label} {counters[key]}" for key, label in named.items() if key in counters)
                     + (f", VmLck {_gib(counters['locked_bytes'])}" if "locked_bytes" in counters else ""))
    return "; ".join(p for p in parts if p)
