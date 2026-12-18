"""Shared blocks (Phase 2A.1): roles, registry accounting, lifetime and the handle protocol.

Real ``spawn``-ed reader processes; both shm backends. The stdlib-only backend behaviour
(tracker, orphans, descriptors, crash points) is in ``test_shm_backend.py``.
"""
from __future__ import annotations

import gc
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pytest

from modules.acquisition import frame_store as fs
from modules.acquisition import shared_blocks as sbk
from modules.acquisition import shm_backend as sb

SPAWN = mp.get_context("spawn")
BACKENDS = ["shared_memory", "mmap"]
SHAPE, DTYPE, COUNT = (32, 24), "uint16", 6
linux_only = pytest.mark.skipif(sb.IS_WINDOWS, reason="Linux only")


# ── child bodies ──────────────────────────────────────────────────────────

def child_read_frames(backend, handle, out):
    from modules.acquisition import shared_blocks as sbk2
    from modules.acquisition import frame_store as fs2
    registry = fs2.BlockRegistry()
    block = sbk2.attach_block(handle, backend, registry)
    frames = block.frames(COUNT, SHAPE, DTYPE)
    snap = registry.snapshot()
    problems = []
    try:
        frames[0, 0, 0] = 1
        problems.append("a reader array is writable")
    except ValueError:
        pass
    try:
        block.touch()
        problems.append("a reader touched the block")
    except PermissionError:
        pass
    if block.lock() is None:
        problems.append("a reader locked the block")
    out.put({"sum": int(frames.sum()), "first": frames[:, 0, 0].tolist(), "snap": snap,
             "problems": problems, "pid": os.getpid()})


def child_attach_ack_die(backend, handle, out):
    from modules.acquisition import shared_blocks as sbk2
    block = sbk2.attach_block(handle, backend)
    out.put("attached")
    time.sleep(0.2)
    os._exit(9)


@pytest.fixture(params=BACKENDS)
def alloc(request):
    registry = fs.BlockRegistry()
    allocator = sbk.SharedBlockAllocator(registry=registry, backend=request.param, session="t")
    yield allocator
    allocator.unlink_all()


def _fill(block):
    frames = block.frames(COUNT, SHAPE, DTYPE)
    for i in range(COUNT):
        frames[i] = i + 1
    return frames


# ── roles ────────────────────────────────────────────────────────────────

def test_owner_block_reports_ram_only_lock_and_swap_separately(alloc):
    block = alloc.allocate(1 << 20)
    info = block.residency()
    assert info["role"] == "owner" and info["ram_only"] is True
    assert info["backing"] in (sb.BACKING_WINDOWS, sb.BACKING_LINUX)
    assert info["locked"] is False and info["swappable"] is True
    assert block.nbytes % fs.PAGE == 0 and block.handle.nbytes == block.nbytes


def test_reader_is_read_only_never_touches_never_locks(alloc):
    block = alloc.allocate(1 << 20)
    _fill(block)
    reader = alloc.attach(block.handle)
    frames = reader.frames(COUNT, SHAPE, DTYPE)
    assert [int(frames[i, 0, 0]) for i in range(COUNT)] == list(range(1, COUNT + 1))
    assert not frames.flags.writeable and not frames[0].flags.writeable
    with pytest.raises(ValueError):
        frames[0, 0, 0] = 9
    with pytest.raises(PermissionError):
        reader.touch()
    assert reader.lock() is not None and reader.locked is False
    assert reader.residency()["swappable"] is True
    assert block.frames(COUNT, SHAPE, DTYPE)[0, 0, 0] == 1          # nothing was zeroed


def test_creator_writes_are_seen_by_the_reader_without_a_copy(alloc):
    block = alloc.allocate(1 << 20)
    reader = alloc.attach(block.handle)
    view = reader.frames(COUNT, SHAPE, DTYPE)
    block.frames(COUNT, SHAPE, DTYPE)[2, 3, 4] = 4242
    assert view[2, 3, 4] == 4242


# ── real reader process ───────────────────────────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_reader_process_reads_frames_and_cannot_change_them(backend):
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), backend=backend, session="rp")
    try:
        block = allocator.allocate(1 << 20)
        _fill(block)
        out = SPAWN.Queue()
        proc = SPAWN.Process(target=child_read_frames, args=(backend, block.handle, out))
        proc.start()
        result = out.get(timeout=60)
        proc.join(30)
        assert proc.exitcode == 0
        assert result["problems"] == []
        assert result["first"] == list(range(1, COUNT + 1))
        assert result["pid"] != os.getpid()
        assert result["snap"]["attached_blocks"] == 1 and result["snap"]["mapped_blocks"] == 0
        assert block.frames(COUNT, SHAPE, DTYPE)[0, 0, 0] == 1        # the reader's write attempts changed nothing
    finally:
        allocator.unlink_all()


# ── registry: no double counting ─────────────────────────────────────────────

def test_attached_bytes_are_not_counted_as_mapped_bytes(alloc):
    registry = alloc.registry
    block = alloc.allocate(1 << 20)
    reader = alloc.attach(block.handle)
    snap = registry.snapshot()
    assert snap["mapped_bytes"] == block.nbytes and snap["mapped_blocks"] == 1
    assert snap["attached_bytes"] == block.nbytes and snap["attached_blocks"] == 1
    assert sum(snap["mapped_by_kind"].values()) == block.nbytes       # the reader is in no kind
    reader.tag("record")                                              # retagging a reader is a no-op
    assert registry.snapshot()["mapped_by_kind"] == snap["mapped_by_kind"]


def test_each_side_returns_to_zero_when_its_views_are_gone(alloc):
    registry = alloc.registry
    block = alloc.allocate(1 << 20)
    handle = block.handle
    reader = alloc.attach(handle)
    view = reader.frames(COUNT, SHAPE, DTYPE)
    own = block.frames(COUNT, SHAPE, DTYPE)
    block.release()
    del block
    gc.collect()
    assert registry.snapshot()["mapped_blocks"] == 1, "the owner's frame view still holds the mapping"
    del own
    gc.collect()
    snap = registry.snapshot()
    assert snap["mapped_blocks"] == 0 and snap["mapped_bytes"] == 0
    assert snap["attached_blocks"] == 1 and view[0, 0, 0] == 0        # the reader keeps working after the owner left
    reader.release()
    del view, reader
    gc.collect()
    snap = registry.snapshot()
    assert snap["attached_blocks"] == 0 and snap["attached_bytes"] == 0


# ── unlink_on_ack ────────────────────────────────────────────────────────────

@linux_only
def test_name_is_removed_only_after_every_planned_reader_acknowledged():
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), session="ack", readers=2)
    try:
        block = allocator.allocate(1 << 20)
        path = os.path.join(sb.SHM_DIR, block.handle.name)
        assert os.path.exists(path)
        assert allocator.acknowledge([block.handle], "gui") == []
        assert os.path.exists(path)
        assert allocator.acknowledge([block.handle], "viewer") == [block.handle.name]
        assert not os.path.exists(path)
        with pytest.raises(FileNotFoundError):
            allocator.attach(block.handle)                     # an unplanned attach is refused
        assert block.frames(1, (8,), "uint8").shape == (1, 8)  # the owner's mapping is unaffected
    finally:
        allocator.unlink_all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_ack_count_needs_distinct_readers_on_every_platform(backend):
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), backend=backend, session="ak2", readers=2)
    try:
        block = allocator.allocate(1 << 20)
        assert allocator.acknowledge([block.handle], "gui") == []
        assert allocator.acknowledge([block.handle], "gui") == [], "the same reader twice is one reader"
        assert allocator.pending_unlink() == [block.handle.name] and not block.unlinked
        assert allocator.acknowledge([block.handle], "viewer") == [block.handle.name]
        assert allocator.pending_unlink() == [] and block.unlinked
        assert allocator.acknowledged_by(block.handle.name) == {"gui", "viewer"}
    finally:
        allocator.unlink_all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_acknowledge_rules(backend):
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), backend=backend, session="ak")
    try:
        first, second = allocator.allocate(1 << 20), allocator.allocate(1 << 20)
        stranger = sbk.BlockHandle("hsi_0_0_zz_9", 4096)
        with pytest.raises(KeyError):                                    # not ours: a protocol error ...
            allocator.acknowledge([first.handle, stranger], "gui")
        assert not first.unlinked and allocator.acknowledged_by(first.handle.name) == frozenset()   # ... and nothing changed
        assert allocator.acknowledge([first.handle], "gui") == [first.handle.name]
        assert allocator.acknowledge([first.handle], "gui") == []        # a repeated ack is harmless
        assert first.unlinked and not second.unlinked
    finally:
        allocator.unlink_all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_ack_that_arrives_after_the_name_was_removed_is_a_benign_race(backend):
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), backend=backend, session="late")
    block = allocator.allocate(1 << 20)
    assert allocator.unlink_all() == [block.handle.name]                 # aborted before the reader answered
    assert allocator.acknowledge([block.handle], "gui") == []            # no KeyError, nothing removed twice
    assert allocator.acknowledged_by(block.handle.name) == {"gui"}


@pytest.mark.parametrize("backend", BACKENDS)
def test_acknowledge_lists_only_what_it_removed_itself(backend):
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), backend=backend, session="own", readers=0)
    block = allocator.allocate(1 << 20)
    block.release()                                                      # readers=0: the release removed the name
    assert block.unlinked
    assert allocator.acknowledge([block.handle], "gui") == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_unlink_on_ack_can_be_turned_off(backend):
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), backend=backend, session="no",
                                         unlink_on_ack=False)
    try:
        block = allocator.allocate(1 << 20)
        assert allocator.acknowledge([block.handle]) == []
        assert not block.unlinked
        again = allocator.attach(block.handle)               # a later reader is still possible
        assert again.role == "reader"
        block.release()                                      # no acknowledge rule: the release removes it
        assert block.unlinked
    finally:
        allocator.unlink_all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_closing_the_store_does_not_remove_a_block_a_planned_reader_has_not_attached_yet(backend):
    """Handles announced, reader slow, scan stopped: the frames must still be attachable."""
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), backend=backend, session="slow")
    try:
        block = allocator.allocate(1 << 20)
        committed = _fill(block)                              # the frames a recorder still holds (on Windows
        handle = block.handle                                 # the name lives only while a handle is open)
        block.release()                                       # the creator's store closed first
        assert not block.unlinked and allocator.pending_unlink() == [handle.name]
        reader = allocator.attach(handle)                     # still possible: it was planned
        assert int(reader.frames(COUNT, SHAPE, DTYPE)[2, 0, 0]) == 3
        assert allocator.acknowledge([handle], "gui") == [handle.name]
        assert allocator.pending_unlink() == []
        assert committed[0, 0, 0] == 1
    finally:
        allocator.unlink_all()


@linux_only
def test_release_unlinks_a_block_when_no_reader_is_planned():
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), session="rel", readers=0)
    block = allocator.allocate(1 << 20)
    path = os.path.join(sb.SHM_DIR, block.handle.name)
    assert os.path.exists(path)
    block.release()
    assert not os.path.exists(path)
    block.release()                                           # idempotent


# ── the stores run on shared blocks unchanged ───────────────────────────────────

def test_frame_store_fills_and_publishes_on_shared_blocks(alloc):
    from test_frame_store import small_plan
    prepared = fs.prepare_storage(small_plan(), allocator=alloc)
    store = prepared.record
    handles = [b.handle for b in store._blocks]
    assert handles and all(isinstance(h, sbk.BlockHandle) for h in handles)
    assert all(b.role == "owner" and b.backing for b in store._blocks)
    slots = [store.take() for _ in range(4)]
    for i, slot in enumerate(slots):
        slot[:] = 100 + i
    readers = [alloc.attach(h) for h in handles]
    first = readers[0].frames(store.frames_per_block, store.slot_shape, store.dtype)
    assert [int(first[i, 0, 0]) for i in range(4)] == [100, 101, 102, 103]
    assert alloc.acknowledge(handles) == [h.name for h in handles]
    prepared.close()
    del slots, slot, first, readers
    gc.collect()
    snap = alloc.registry.snapshot()
    assert snap["mapped_blocks"] == 0 and snap["attached_blocks"] == 0


# ── handles over IPC: chunking ─────────────────────────────────────────────────

def _handles(n):
    return [sbk.BlockHandle(sb.make_name("chunk", i, stamp=(123456, 1700000000000)), (64 << 20) + i)
            for i in range(n)]


def test_many_handles_are_chunked_under_the_message_limit():
    handles = _handles(500)                                   # a 32 GB scan in 64 MiB blocks
    messages = sbk.chunk_handles(handles, batch=7)
    assert len(messages) > 1
    assert all(len(repr(m)) <= sbk.MAX_MESSAGE_BYTES for m in messages)
    assert all(m["total"] == len(messages) and m["batch"] == 7 for m in messages)
    assembler = sbk.HandleAssembler()
    result = None
    for message in messages:
        result = assembler.add(message)
    assert result == handles and not assembler.pending


def test_chunks_may_arrive_out_of_order_and_duplicated():
    handles = _handles(300)
    messages = sbk.chunk_handles(handles, batch=1)
    shuffled = list(reversed(messages)) + [messages[0], messages[-1]]
    assembler = sbk.HandleAssembler()
    results = [assembler.add(m) for m in shuffled]
    done = [r for r in results if r is not None]
    assert done == [handles]                                  # completed once, in order, duplicates ignored


def test_an_empty_announcement_is_one_empty_message():
    messages = sbk.chunk_handles([], batch=3)
    assert len(messages) == 1 and messages[0]["handles"] == [] and messages[0]["total"] == 1
    assert sbk.HandleAssembler().add(messages[0]) == []


def test_inconsistent_batches_are_errors_not_silent_gaps():
    a, b = sbk.chunk_handles(_handles(300), batch=1), sbk.chunk_handles(_handles(300), batch=2)
    assembler = sbk.HandleAssembler()
    assembler.add(a[0])
    assert assembler.pending and assembler.missing() == list(range(1, len(a)))
    with pytest.raises(sbk.HandleBatchError):
        assembler.add(b[0])                                   # another batch before this one is complete
    assembler.reset()
    assert not assembler.pending
    assembler.add(a[0])
    bad = dict(a[1], total=len(a) + 1)
    with pytest.raises(sbk.HandleBatchError):
        assembler.add(bad)
    changed = dict(a[0], handles=a[0]["handles"][:-1])
    with pytest.raises(sbk.HandleBatchError):
        assembler.add(changed)


def test_handle_text_roundtrip_and_garbage():
    h = _handles(1)[0]
    assert sbk.BlockHandle.decode(h.encode()) == h
    for bad in ("", "nosize:", ":5", "x:y"):
        with pytest.raises(ValueError):
            sbk.BlockHandle.decode(bad)
