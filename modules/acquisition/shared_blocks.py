"""Shared-memory blocks for scan frame storage (Phase 2A): the block layer over :mod:`shm_backend`.

:class:`SharedBlockAllocator` is a drop-in for :class:`~modules.acquisition.frame_store.LocalBlockAllocator`
(``allocate(nbytes)`` returns a block the stores already know how to fill, touch, lock and release)
plus what a second process needs: a :class:`BlockHandle` to attach by, :meth:`SharedBlockAllocator.attach`
for the reader, and the acknowledge/unlink rule.

**Who may do what** (see ``docs/phase2_architecture.md``):

========  =======================================  =========================================
          creator (``role="owner"``)                reader (``role="reader"``)
========  =======================================  =========================================
maps      yes                                      yes, by handle
writes    yes (the acquisition thread)             never: its arrays are read-only
touches   yes, before the recording is armed       never (it would zero the frames)
locks     yes (``LockBudget``), its swap policy    never
unlinks   after every planned reader acknowledged  never
========  =======================================  =========================================

**unlink_on_ack.** The creator removes a block's *name* only when all of the ``readers`` it
planned for have acknowledged that they attached (:meth:`SharedBlockAllocator.acknowledge`).
The mappings stay valid; the kernel gives the pages back when the last mapping goes. So no
orphan can outlive an acknowledged block, and, on Linux, nobody can attach a block that was not
planned for. (On Windows a name lives while any handle is open, so a late attach cannot be
refused there; it is the acknowledge protocol, not the OS, that makes attaching planned.)

**Deferred close** is unchanged from Phase 1: nothing calls ``mmap.close()``; the mapping goes with
the last numpy view, in the creator and in each reader.
"""
from __future__ import annotations

import itertools
import os
import threading
from dataclasses import dataclass

from . import shm_backend as shm
from .frame_store import PAGE, REGISTRY, BlockRegistry, MappedBlock, _round_up

#: Largest IPC message that carries block handles (the contract: control messages stay small).
MAX_MESSAGE_BYTES = 4096


# ══════════════════════════════════════════════════════════════
#  Handles
# ══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class BlockHandle:
    """What another process needs to attach a block: its name and size. Small and picklable."""

    name: str
    nbytes: int

    def encode(self) -> str:
        """``name:nbytes``, the text form that goes into a control message."""
        return f"{self.name}:{self.nbytes}"

    @staticmethod
    def decode(text: str) -> "BlockHandle":
        """Parse :meth:`encode`'s text (``ValueError`` if it is not one)."""
        name, _, size = text.rpartition(":")
        if not name or not size.isdigit():
            raise ValueError(f"not a block handle: {text!r}")
        return BlockHandle(name, int(size))


_EPOCH = os.urandom(4).hex()                 # one per process: a restarted sender never repeats an id
_BATCH_IDS = itertools.count(1)


def new_batch_id() -> str:
    """A batch id unique across senders, scans and process restarts."""
    return f"{_EPOCH}.{next(_BATCH_IDS)}"


class HandleBatchError(ValueError):
    """A batch of handle chunks is inconsistent (mixed batches, a changed total, a changed chunk)."""


def chunk_handles(handles, batch, limit: int = MAX_MESSAGE_BYTES) -> list:
    """Split ``handles`` into messages that each stay under ``limit`` bytes.

    A scan can announce hundreds of blocks at once (every 64 MiB of a multi-GB recording), which
    does not fit one control message. Each message is ``{"batch", "seq", "total", "handles"}``
    with handles in their ``name:nbytes`` text form. An empty list still yields one (empty)
    message so the receiver can tell "announced nothing" from "nothing arrived".
    """
    texts = [h.encode() if isinstance(h, BlockHandle) else str(h) for h in handles]
    header = len('{"batch": 1000000, "seq": 1000000, "total": 1000000, "handles": []}') + 16
    chunks, current, size = [], [], header
    for text in texts:
        cost = len(text) + 6                         # quotes, comma, space
        if header + cost > limit:
            raise ValueError(f"one handle ({len(text)} bytes) cannot fit a {limit}-byte message")
        if current and size + cost > limit:
            chunks.append(current)
            current, size = [], header
        current.append(text)
        size += cost
    chunks.append(current)
    return [{"batch": batch, "seq": i, "total": len(chunks), "handles": c}
            for i, c in enumerate(chunks)]


class HandleAssembler:
    """Collects the chunks of one batch (any order, duplicates ignored) into the full handle list.

    A batch id is opaque (any equal-comparable value): senders make it unique per sender
    incarnation (:func:`new_batch_id`), so a new scan's or a restarted process's first batch is
    never mistaken for a late duplicate of an earlier one. One batch is open at a time; a chunk of another batch while one is incomplete, a different
    ``total`` or a different content for an already received chunk is a protocol error
    (:class:`HandleBatchError`) rather than a silently wrong block list.
    """

    def __init__(self):
        self._batch = None
        self._total = 0
        self._parts: dict = {}
        self._done = None

    @property
    def pending(self) -> bool:
        """True while a batch of handles is partly received."""
        return self._batch is not None

    def missing(self) -> list:
        """Indices of the parts of the pending batch not received yet."""
        return [i for i in range(self._total) if i not in self._parts] if self.pending else []

    def add(self, message: dict):
        """The ordered ``list[BlockHandle]`` when ``message`` completes its batch, else ``None``."""
        batch, seq, total = message["batch"], int(message["seq"]), int(message["total"])
        if not 0 <= seq < total:
            raise HandleBatchError(f"chunk {seq} of {total}")
        if batch == self._done and self._batch is None:
            return None                                       # a late duplicate of a finished batch
        if self._batch is None:
            self._batch, self._total, self._parts = batch, total, {}
        elif batch != self._batch:
            raise HandleBatchError(f"chunk of batch {batch} while batch {self._batch} is incomplete "
                                   f"(missing {self.missing()})")
        elif total != self._total:
            raise HandleBatchError(f"batch {batch}: total changed from {self._total} to {total}")
        handles = list(message["handles"])
        if seq in self._parts:
            if self._parts[seq] != handles:
                raise HandleBatchError(f"batch {batch}: chunk {seq} arrived twice with different content")
            return None
        self._parts[seq] = handles
        if len(self._parts) < self._total:
            return None
        try:
            ordered = [BlockHandle.decode(t) for i in range(self._total) for t in self._parts[i]]
        except ValueError:
            self.reset()                                      # a bad handle must not wedge every later batch
            raise
        self._done, self._batch, self._parts = self._batch, None, {}
        return ordered

    def reset(self) -> None:
        """Drop an incomplete batch (the sender died or the connection was reset)."""
        self._batch, self._parts = None, {}


# ══════════════════════════════════════════════════════════════
#  Blocks and allocator
# ══════════════════════════════════════════════════════════════

class SharedBlock(MappedBlock):
    """A :class:`MappedBlock` over a named shared-memory segment."""

    def __init__(self, segment: shm.Segment, nbytes: int, registry: BlockRegistry, role: str,
                 unlink_on_release: bool = True, on_unmapped=None):
        mapping = segment.take_mapping()
        super().__init__(nbytes, registry, mapping=mapping, role=role,
                         handle=BlockHandle(segment.name, int(nbytes)), backing=segment.backing,
                         on_unmapped=on_unmapped)
        self._segment = segment
        self._unlink_on_release = bool(unlink_on_release)

    @property
    def unlinked(self) -> bool:
        """True once the block's name has been removed."""
        return self._segment.unlinked

    def unlink(self) -> bool:
        """Remove the name (owner only, idempotent, never raises). Existing mappings stay valid."""
        return self._segment.unlink() if self.role == "owner" else False

    def residency(self) -> dict:
        """RAM-only, lock and swap reported separately (never one flag standing for all three).

        ``ram_only``: no file the application owns backs the pages. ``locked``: this process
        asked the OS to keep them resident. ``swappable``: they may still be written to swap
        (zram on the Orin) - true for every unlocked block, tmpfs included.
        """
        return {"role": self.role, "backing": self.backing, "ram_only": True,
                "locked": bool(self.locked), "swappable": not self.locked}

    def release(self) -> None:
        """Drop the block's reference.

        The owner also removes the name, *unless* the allocator planned readers that have not all
        acknowledged yet: a block must stay attachable until they did (``unlink_on_ack``), however
        early the store is closed. Such a name is removed by the acknowledge, by
        :meth:`SharedBlockAllocator.unlink_all` (abort, shutdown), by the resource tracker or the
        orphan sweeper.
        """
        super().release()
        if self._unlink_on_release:
            self.unlink()


class SharedBlockAllocator:
    """Creator side: hands out :class:`SharedBlock` objects other processes can attach.

    Args:
        registry: Ledger of mappings (the process-wide one by default).
        backend: A backend object or name (``shared_memory`` / ``mmap``); default from
            ``HSI_SHM_BACKEND``, else ``shared_memory`` with ``mmap`` as the adaptation fallback.
        session: Short tag in every segment name (one per scan, say).
        readers: How many readers must acknowledge a block before its name is removed
            (``unlink_on_ack``); until then neither closing the store nor releasing the block
            removes it. ``0`` means no reader is planned: the name goes with the block's release.
        unlink_on_ack: Set ``False`` to keep names until release even after acknowledgement.
    """

    kind = "shared"

    def __init__(self, registry: BlockRegistry = REGISTRY, backend=None, session: str | None = None,
                 readers: int = 1, unlink_on_ack: bool = True):
        self.registry = registry
        self.backend = backend if hasattr(backend, "create") else shm.create_backend(backend)
        self.session = session or f"s{next(_SESSIONS)}"
        self.readers = int(readers)
        self.unlink_on_ack = bool(unlink_on_ack)
        self._count = itertools.count()
        self._lock = threading.Lock()
        self._segments: dict = {}                 # name -> Segment, until unlinked
        self._created: set = set()                # every name made here (an ack may come after the unlink)
        self._acks: dict = {}                     # name -> set of reader ids that acknowledged
        self._lost: set = set()                   # readers that died (their planned share is void)
        self._known: set = set()                  # reader ids that were announced blocks / acknowledged

    # -- creator ------------------------------------------------------------------------
    def allocate(self, nbytes: int) -> SharedBlock:
        size = _round_up(max(int(nbytes), 1), PAGE)
        segment = self.backend.create(shm.make_name(self.session, next(self._count)), size)
        # With readers planned, the name outlives the creator's own release until they acknowledge.
        release_unlinks = not (self.unlink_on_ack and self.readers > 0)
        try:
            block = SharedBlock(segment, size, self.registry, "owner", release_unlinks)
        except BaseException:
            segment.unlink()
            raise
        with self._lock:
            if len(self._segments) > 1024:            # blocks released (and unlinked) without an ack
                self._segments = {n: g for n, g in self._segments.items() if not g.unlinked}
            self._segments[segment.name] = segment
            self._created.add(segment.name)
        return block

    def register_reader(self, reader: str) -> None:
        """``reader`` is (again) one of the planned readers: announced blocks, or a restarted
        process reusing the id of one that was lost (its planned share counts again)."""
        with self._lock:
            self._known.add(reader)
            if reader in self._lost:
                self._lost.discard(reader)
                self.readers += 1

    def is_lost(self, reader: str) -> bool:
        with self._lock:
            return reader in self._lost

    def acknowledge(self, handles, reader: str = "reader") -> list:
        """Record that ``reader`` attached ``handles``; unlink each block all planned readers have.

        Returns the names *this call* removed. Raises ``KeyError`` - before changing anything - for
        a handle this allocator never created (a protocol error). An acknowledge that arrives after
        the block was already removed (released, :meth:`unlink_all`) is a benign race and is only
        recorded.
        """
        names = [h.name if isinstance(h, BlockHandle) else str(h) for h in handles]
        done = []
        with self._lock:
            unknown = [n for n in names if n not in self._created]
            if unknown:
                raise KeyError(f"acknowledge of a block this allocator did not create: {unknown[0]}")
            if reader in self._lost:
                return done                      # an in-flight ack of a reader already written off
            self._known.add(reader)
            for name in names:
                acked = self._acks.setdefault(name, set())
                acked.add(reader)
                segment = self._segments.get(name)
                if (segment is not None and self.unlink_on_ack and self.readers
                        and len(acked - self._lost) >= self.readers):
                    del self._segments[name]
                    if segment.unlink():
                        done.append(name)
        return done

    def drop_reader(self, reader: str) -> list:
        """``reader`` died or was dismissed: it will never attach or acknowledge. One planned reader
        less; every block the remaining readers have all acknowledged (all of them, when none is
        left) loses its name now. Returns the names this call removed. Idempotent per reader."""
        with self._lock:
            if reader in self._lost or reader not in self._known:
                return []                        # written off already, or never one of the planned readers
            self._lost.add(reader)
            self.readers = max(0, self.readers - 1)
            done = []
            for name, segment in list(self._segments.items()):
                acked = self._acks.get(name, set()) - self._lost
                if self.unlink_on_ack and len(acked) >= self.readers:
                    del self._segments[name]
                    if segment.unlink():
                        done.append(name)
            return done

    def pending_unlink(self) -> list:
        """Names created here and still in the namespace (not yet acknowledged / released)."""
        with self._lock:
            return sorted(name for name, seg in self._segments.items() if not seg.unlinked)

    def acknowledged_by(self, name: str) -> frozenset:
        with self._lock:
            return frozenset(self._acks.get(name, ()))

    def unlink_all(self) -> list:
        """Remove every name still outstanding (shutdown, abort, a reader that never came)."""
        with self._lock:
            segments, self._segments = list(self._segments.values()), {}
        return [seg.name for seg in segments if seg.unlink()]

    # -- reader -----------------------------------------------------------------------------
    def attach(self, handle: BlockHandle, registry: BlockRegistry | None = None,
               on_unmapped=None) -> SharedBlock:
        """Map another process's block, read-only. Never locks, touches or unlinks it."""
        segment = self.backend.attach(handle.name, handle.nbytes)
        return SharedBlock(segment, handle.nbytes, registry or self.registry, "reader",
                           on_unmapped=on_unmapped)


_SESSIONS = itertools.count(1)


def attach_block(handle: BlockHandle, backend=None, registry: BlockRegistry = REGISTRY,
                 on_unmapped=None) -> SharedBlock:
    """Reader-side convenience: attach ``handle`` with the default (or given) backend."""
    backend = backend if hasattr(backend, "attach") else shm.create_backend(backend)
    segment = backend.attach(handle.name, handle.nbytes)
    return SharedBlock(segment, handle.nbytes, registry, "reader", on_unmapped=on_unmapped)


# ══════════════════════════════════════════════════════════════
#  Ownership protocol (creator <-> reader), transport-agnostic
# ══════════════════════════════════════════════════════════════
#
#   creator                                   reader
#   -------                                   ------
#   announce(blocks)  --{"type":"blocks"}-->  on_blocks(): attach every block (read-only)
#   handle(msg)      <--{"type":"attached"}-- ... then acknowledge the whole batch
#     allocator.acknowledge -> the name is removed once every planned reader attached
#   handle(msg)      <--{"type":"released"}-- the reader's mapping is really gone (last view dropped)
#     registry.remote_free -> the pages no longer count as held by the reader
#   reader_lost(id)                           (the reader died: the OS unmapped everything it held)
#
# Messages are small dicts (<= MAX_MESSAGE_BYTES, chunked) any transport can carry: a pipe, a queue,
# a socket. No full-size frame ever goes through them - only names. The reader never sends from
# a finalizer (that runs on whatever thread drops the last view): it queues names and ``flush()``
# sends them from its own loop.

class OwnerSide:
    """Creator side of the protocol, for one allocator and any number of readers (by id)."""

    def __init__(self, allocator: SharedBlockAllocator):
        self.allocator = allocator
        self._lock = threading.Lock()
        self._assemblers: dict = {}            # reader -> HandleAssembler (its "attached" replies)
        self._held: dict = {}                  # reader -> names it may still map
        self._holders: dict = {}               # name -> readers that may still map it
        self.failures: list = []               # (reader, name, error) the readers reported

    def announce(self, blocks, reader: str = "reader") -> list:
        """Messages that tell ``reader`` which blocks to attach. From now on the blocks count as
        held by that process (until it reports them released or is lost)."""
        blocks = list(blocks)
        batch = new_batch_id()
        for block in blocks:
            if block.role != "owner" or block.handle is None:
                raise ValueError("only blocks this process created can be announced")
        self.allocator.register_reader(reader)
        with self._lock:
            for block in blocks:
                name = block.handle.name
                self._held.setdefault(reader, set()).add(name)
                self._holders.setdefault(name, set()).add(reader)
                self.allocator.registry.remote_hold(name, block.nbytes, block._kind)
        return [dict(chunk, type="blocks") for chunk in chunk_handles([b.handle for b in blocks], batch)]

    def handle(self, message: dict, reader: str = "reader") -> list:
        """Process one reader message; returns the names whose name was removed by it."""
        kind = message.get("type")
        if self.allocator.is_lost(reader):
            return []                            # in flight when the reader was written off: void
        if kind == "attached":
            with self._lock:
                assembler = self._assemblers.setdefault(reader, HandleAssembler())
            handles = assembler.add(message)
            return self.allocator.acknowledge(handles, reader) if handles is not None else []
        if kind == "released":
            for name in message.get("handles", ()):
                self._release(reader, str(name))
            return []
        if kind == "attach_failed":
            self.failures.append((reader, message.get("name"), message.get("error")))
            for name in message.get("unattached", ()):        # never mapped: nothing is held for them
                self._release(reader, str(name))
            return []
        raise ValueError(f"unknown message type: {kind!r}")

    def reader_lost(self, reader: str) -> list:
        """``reader`` died (or was dismissed). Its mappings are gone with it: nothing is held by
        it any more, and the blocks it never acknowledged lose their name now. Returns those names."""
        with self._lock:
            names = list(self._held.pop(reader, ()))
            self._assemblers.pop(reader, None)
        for name in names:
            self._release(reader, name)
        return self.allocator.drop_reader(reader)

    def held_by(self, reader: str) -> frozenset:
        with self._lock:
            return frozenset(self._held.get(reader, ()))

    def _release(self, reader: str, name: str) -> None:
        with self._lock:
            self._held.get(reader, set()).discard(name)
            holders = self._holders.get(name)
            if holders is not None:
                holders.discard(reader)
                if holders:
                    return                              # another reader still maps it
                del self._holders[name]
        self.allocator.registry.remote_free(name)


class ReaderSide:
    """Reader side of the protocol. ``send(message)`` delivers a dict to the creator."""

    def __init__(self, send, backend=None, registry: BlockRegistry | None = None):
        self._send = send
        self._backend = backend
        self._registry = REGISTRY if registry is None else registry
        self._assembler = HandleAssembler()
        self._gone: list = []                    # names whose mapping is gone (appended by finalizers)
        self.blocks: dict = {}                   # name -> SharedBlock, as long as the reader keeps them

    def on_blocks(self, message: dict):
        """Feed one ``blocks`` chunk. When the batch is complete: attach every block, acknowledge
        the batch and return the ordered block list; ``None`` while chunks are missing. A block that
        cannot be attached is reported (``attach_failed``) and the error re-raised, after the blocks
        attached so far were let go (their release is then reported by ``flush``)."""
        handles = self._assembler.add(message)
        if handles is None:
            return None
        blocks = []
        try:
            for handle in handles:
                known = self.blocks.get(handle.name)
                if known is not None:                 # already mapped (announced twice): one mapping
                    blocks.append(known)              # per name, one release report per mapping
                    continue
                blocks.append(attach_block(handle, self._backend, self._registry,
                                           on_unmapped=self._reporter(handle.name)))
        except BaseException as exc:
            unattached = [h.name for h in handles[len(blocks):]]
            blocks.clear()
            self._send({"type": "attach_failed", "name": unattached[0], "unattached": unattached,
                        "error": f"{type(exc).__name__}: {exc}"})
            raise
        for block in blocks:
            self.blocks[block.handle.name] = block
        for chunk in chunk_handles(handles, new_batch_id()):
            self._send(dict(chunk, type="attached"))
        return blocks

    def _reporter(self, name: str):
        gone = self._gone
        return lambda: gone.append(name)          # list.append is atomic: safe from a finalizer

    def forget(self, names=None) -> None:
        """Drop this reader's own references to ``names`` (all by default). The mappings really go
        when the last numpy view over them does; ``flush`` then reports it."""
        for name in list(self.blocks if names is None else names):
            self.blocks.pop(name, None)

    def flush(self) -> list:
        """Report the blocks whose mapping is gone since the last call; returns their names."""
        names = []
        while self._gone:                         # pop one by one: a finalizer may append meanwhile
            names.append(self._gone.pop(0))
        if names:
            try:
                for chunk in chunk_handles(names, new_batch_id()):
                    self._send(dict(chunk, type="released"))
            except BaseException:
                self._gone[:0] = names               # the transport failed: report them next time
                raise
        return names
