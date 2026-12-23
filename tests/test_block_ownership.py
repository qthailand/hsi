"""Ownership protocol of shared blocks (Phase 2A.2): announce -> attach -> acknowledge -> release.

Covers the handshake with real ``spawn``-ed reader processes on both shm backends, the memory
accounting of blocks a reader process still holds (no double counting, not reclaimable), chunking
of many handles, and fault injection: a reader killed mid-attach / while holding / after dropping
but before reporting, a creator killed with names still pending, an attach that fails.
"""
from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pytest

from modules.acquisition import frame_store as fs
from modules.acquisition import shared_blocks as sbk
from modules.acquisition import shm_backend as sb

SPAWN = mp.get_context("spawn")
BACKENDS = ["shared_memory", "mmap"]
SHAPE, DTYPE, COUNT = (16, 16), "uint16", 4
linux_only = pytest.mark.skipif(sb.IS_WINDOWS, reason="Linux only")


# ── reader process ────────────────────────────────────────────────────────

def reader_main(conn, backend, die_after_attaching=None):
    """Runs a ReaderSide over ``conn``; commands arrive as {"cmd": ...}."""
    from modules.acquisition import shared_blocks as sbk2
    from modules.acquisition import frame_store as fs2

    registry = fs2.BlockRegistry()
    attached = []
    real = sbk2.attach_block

    def counting(handle, *args, **kwargs):
        if die_after_attaching is not None and len(attached) >= die_after_attaching:
            os._exit(9)                                       # killed in the middle of a batch
        block = real(handle, *args, **kwargs)
        attached.append(handle.name)
        return block

    sbk2.attach_block = counting
    side = sbk2.ReaderSide(conn.send, backend, registry)
    blocks = None
    while True:
        message = conn.recv()
        if message.get("type") == "blocks":
            blocks = side.on_blocks(message) or blocks
            if side.blocks:
                sums = [int(b.frames(COUNT, SHAPE, DTYPE).sum()) for b in side.blocks.values()]
                conn.send({"type": "report", "sums": sums, "snap": registry.snapshot()})
        elif message.get("cmd") == "drop":
            side.forget()
            blocks = None
            gc.collect()
            conn.send({"type": "dropped", "gone": side.flush(), "snap": registry.snapshot()})
        elif message.get("cmd") == "drop_silently":           # unmapped, but dies before reporting it
            side.forget()
            blocks = None
            gc.collect()
            conn.send({"type": "dropped", "gone": [], "snap": registry.snapshot()})
            os._exit(9)
        elif message.get("cmd") == "die":
            os._exit(9)
        elif message.get("cmd") == "stop":
            return


def creator_main(backend, session, out, die, go):
    """A creator that announces blocks, then dies without any cleanup."""
    from modules.acquisition import shared_blocks as sbk2
    from modules.acquisition import frame_store as fs2
    allocator = sbk2.SharedBlockAllocator(registry=fs2.BlockRegistry(), backend=backend, session=session)
    blocks = [allocator.allocate(1 << 16) for _ in range(3)]
    out.put([b.handle.name for b in blocks])
    go.wait(60)                                              # the test decides when the creator ends
    if die:
        os._exit(9)


# ── helpers ───────────────────────────────────────────────────────────────

import itertools
_RIGS = itertools.count()


class Rig:
    """An allocator, its OwnerSide, and a reader process on a pipe."""

    def __init__(self, backend, readers=1, die_after_attaching=None):
        self.backend = backend
        self.registry = fs.BlockRegistry()
        self.allocator = sbk.SharedBlockAllocator(registry=self.registry, backend=backend,
                                                  session=f"o{next(_RIGS)}", readers=readers)
        self.owner = sbk.OwnerSide(self.allocator)
        self.conn, child = SPAWN.Pipe()
        self.proc = SPAWN.Process(target=reader_main, args=(child, backend, die_after_attaching), daemon=True)
        self.proc.start()
        child.close()
        self.blocks = []
        self.inbox = []

    def make(self, n, kind="record"):
        for i in range(n):
            block = self.allocator.allocate(1 << 16)
            block.tag(kind)
            frames = block.frames(COUNT, SHAPE, DTYPE)
            frames[:] = i + 1
            del frames
            self.blocks.append(block)
        return self.blocks[-n:]

    def announce(self, blocks):
        for message in self.owner.announce(blocks):
            self.conn.send(message)

    def pump(self, until, timeout=30.0):
        """Process reader messages until ``until()`` is true."""
        end = time.time() + timeout
        while not until():
            remaining = end - time.time()
            assert remaining > 0, f"timed out; inbox={[m.get('type') for m in self.inbox]}"
            if self.conn.poll(min(0.2, remaining)):
                try:
                    message = self.conn.recv()
                except EOFError:
                    return
                self.inbox.append(message)
                if message.get("type") in ("attached", "released", "attach_failed"):
                    self.owner.handle(message, "reader")
            elif not self.proc.is_alive() and not self.conn.poll():
                return

    def last(self, kind):
        return next(m for m in reversed(self.inbox) if m.get("type") == kind)

    def close(self):
        try:
            self.conn.send({"cmd": "stop"})
        except OSError:
            pass
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.kill()
        self.allocator.unlink_all()


@pytest.fixture(params=BACKENDS)
def rig(request):
    made = []

    def factory(**kwargs):
        r = Rig(request.param, **kwargs)
        made.append(r)
        return r

    yield factory
    for r in made:
        r.close()


# ── the handshake with a real reader process ──────────────────────────────

def test_full_handshake_attach_acknowledge_release(rig):
    r = rig()
    blocks = r.make(5)
    size = blocks[0].nbytes
    before = r.registry.snapshot()
    r.announce(blocks)
    assert r.registry.snapshot()["remote_held_blocks"] == 5          # held from the announcement on
    r.pump(lambda: any(m.get("type") == "report" for m in r.inbox))

    report = r.last("report")
    assert sorted(report["sums"]) == [i * COUNT * SHAPE[0] * SHAPE[1] for i in range(1, 6)]
    assert report["snap"]["attached_blocks"] == 5                    # the reader counts them as attached,
    assert report["snap"]["mapped_blocks"] == 0                      # never as its own mapped memory

    snap = r.registry.snapshot()
    assert snap["mapped_bytes"] == before["mapped_bytes"], "the creator's ledger counted the pages twice"
    assert snap["remote_held_bytes"] == 5 * size
    assert all(r.allocator.acknowledged_by(b.handle.name) == {"reader"} for b in blocks)
    assert r.allocator.pending_unlink() == []                        # every planned reader attached

    r.conn.send({"cmd": "drop"})
    r.pump(lambda: any(m.get("type") == "dropped" for m in r.inbox))
    assert sorted(r.last("dropped")["gone"]) == sorted(b.handle.name for b in blocks)
    assert r.last("dropped")["snap"]["attached_blocks"] == 0
    r.pump(lambda: r.registry.snapshot()["remote_held_bytes"] == 0)
    assert r.owner.held_by("reader") == frozenset()
    assert blocks[2].frames(COUNT, SHAPE, DTYPE)[0, 0, 0] == 3       # the creator's data never went away


@linux_only
def test_name_is_gone_after_the_attach_ack_but_the_reader_keeps_its_mapping(rig):
    r = rig()
    blocks = r.make(2)
    paths = [os.path.join(sb.SHM_DIR, b.handle.name) for b in blocks]
    assert all(os.path.exists(p) for p in paths)
    r.announce(blocks)
    r.pump(lambda: any(m.get("type") == "report" for m in r.inbox))
    assert not any(os.path.exists(p) for p in paths), "unlink_on_ack: the names must be gone after the attach"
    assert len(r.last("report")["sums"]) == 2                        # and the reader reads fine anyway


# ── accounting ────────────────────────────────────────────────────────────

def test_blocks_a_reader_holds_are_not_reclaimable_and_not_counted_twice(monkeypatch):
    registry = fs.BlockRegistry()
    monkeypatch.setattr(fs, "REGISTRY", registry)        # estimate_memory reads the process-wide ledger
    allocator = sbk.SharedBlockAllocator(registry=registry, session="acc", readers=1)
    owner = sbk.OwnerSide(allocator)
    try:
        blocks = [allocator.allocate(1 << 20) for _ in range(4)]
        for block in blocks:
            block.tag("record")
        assert registry.snapshot()["mapped_by_kind"]["record"] == 4 << 20
        owner.announce(blocks[:3])                                   # 3 of 4 are with the reader
        snap = registry.snapshot()
        assert snap["remote_held_bytes"] == 3 << 20
        assert snap["mapped_bytes"] == 4 << 20, "remote holds must not be added to mapped bytes"
        assert snap["remote_mapped_by_kind"] == {"record": 3 << 20}

        # what a new scan gets back by letting go of the record blocks: only the one nobody else holds
        est = fs.estimate_memory(_tiny_plan(), available=1 << 40, gpu_pool=0)
        assert est.outstanding == 4 << 20 and est.reclaimable == 1 << 20
        assert est.remote_held == 3 << 20
        assert "still mapped by the reading process" in est.describe()

        # the creator lets go of a held block: it stays counted as held, but is no longer "mapped here"
        held = blocks[0]
        blocks[0] = None
        held.release()
        del held
        gc.collect()
        snap = registry.snapshot()
        assert snap["remote_held_bytes"] == 3 << 20 and snap["remote_mapped_by_kind"] == {"record": 2 << 20}
        assert snap["mapped_bytes"] == 3 << 20
        est = fs.estimate_memory(_tiny_plan(), available=1 << 40, gpu_pool=0)
        assert est.reclaimable == 1 << 20, "a block only the reader maps must not be subtracted twice"

        owner.handle({"type": "released", "handles": [blocks[1].handle.name]})
        assert registry.snapshot()["remote_held_bytes"] == 2 << 20
    finally:
        allocator.unlink_all()


def _tiny_plan():
    from test_frame_store import small_plan
    return small_plan()


# ── chunking of many handles ──────────────────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_hundreds_of_blocks_cross_in_bounded_messages(backend):
    registry = fs.BlockRegistry()
    allocator = sbk.SharedBlockAllocator(registry=registry, backend=backend, session="many", readers=1)
    owner = sbk.OwnerSide(allocator)
    sent, replies = [], []
    reader = sbk.ReaderSide(replies.append, backend, fs.BlockRegistry())
    try:
        blocks = [allocator.allocate(4096) for _ in range(250)]
        messages = owner.announce(blocks)
        assert len(messages) > 1
        assert all(len(json.dumps(m)) <= sbk.MAX_MESSAGE_BYTES for m in messages)
        got = None
        for message in messages:
            got = reader.on_blocks(message) or got
        assert [b.handle.name for b in got] == [b.handle.name for b in blocks]
        assert all(len(json.dumps(m)) <= sbk.MAX_MESSAGE_BYTES for m in replies)
        for message in replies:
            owner.handle(message)
        assert allocator.pending_unlink() == []
        reader.forget()
        got = None
        gc.collect()
        gone = reader.flush()
        assert len(gone) == 250
        for message in replies[len([m for m in replies if m["type"] == "attached"]):]:
            assert len(json.dumps(message)) <= sbk.MAX_MESSAGE_BYTES
            owner.handle(message)
        assert registry.snapshot()["remote_held_blocks"] == 0
    finally:
        allocator.unlink_all()


# ── reader-side rules ─────────────────────────────────────────────────────

@pytest.mark.parametrize("backend", BACKENDS)
def test_a_finalizer_never_sends_only_flush_does(backend):
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), backend=backend, session="fin")
    owner = sbk.OwnerSide(allocator)
    sent = []
    reader = sbk.ReaderSide(sent.append, backend, fs.BlockRegistry())
    try:
        block = allocator.allocate(1 << 16)
        for message in owner.announce([block]):
            reader.on_blocks(message)
        sent.clear()
        reader.forget()
        gc.collect()
        assert sent == [], "the unmapping callback (any thread, GC time) must not touch the transport"
        assert reader.flush() == [block.handle.name]
        assert [m["type"] for m in sent] == ["released"]
        assert reader.flush() == [], "reported once"
    finally:
        allocator.unlink_all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_block_that_cannot_be_attached_is_reported_and_earlier_ones_are_let_go(backend):
    registry = fs.BlockRegistry()
    allocator = sbk.SharedBlockAllocator(registry=registry, backend=backend, session="bad")
    owner = sbk.OwnerSide(allocator)
    replies = []
    reader = sbk.ReaderSide(replies.append, backend, fs.BlockRegistry())
    try:
        good = allocator.allocate(1 << 16)
        batch = owner.announce([good])
        ghost = sbk.BlockHandle(sb.make_name("bad", 777), 1 << 16)
        message = dict(batch[0], handles=[good.handle.encode(), ghost.encode()])
        with pytest.raises(OSError):
            reader.on_blocks(message)
        assert replies[-1]["type"] == "attach_failed" and replies[-1]["name"] == ghost.name
        owner.handle(replies[-1])
        assert owner.failures and owner.failures[0][1] == ghost.name
        assert not [m for m in replies if m["type"] == "attached"], "a partial batch must not be acknowledged"
        gc.collect()
        assert reader.flush() == [good.handle.name]                  # the one that did attach was let go
        assert allocator.acknowledged_by(good.handle.name) == frozenset()
    finally:
        allocator.unlink_all()


def test_protocol_errors_are_loud_and_late_messages_harmless():
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), session="err", readers=2)
    owner = sbk.OwnerSide(allocator)
    try:
        block = allocator.allocate(1 << 16)
        with pytest.raises(ValueError):
            owner.handle({"type": "bogus"})
        fake = sbk.attach_block(block.handle, allocator.backend, fs.BlockRegistry())
        with pytest.raises(ValueError, match="only blocks this process created"):
            owner.announce([fake])
        owner.handle({"type": "released", "handles": ["hsi_0_0_x_1"]})   # unknown name: ignored
        assert allocator.registry.snapshot()["remote_held_blocks"] == 0
        owner.announce([block], "a")
        owner.announce([block], "b")                                  # two readers, one ledger entry
        assert allocator.registry.snapshot()["remote_held_blocks"] == 1
        owner.handle({"type": "released", "handles": [block.handle.name]}, "a")
        assert allocator.registry.snapshot()["remote_held_blocks"] == 1, "reader b still maps it"
        owner.handle({"type": "released", "handles": [block.handle.name]}, "b")
        assert allocator.registry.snapshot()["remote_held_blocks"] == 0
    finally:
        allocator.unlink_all()


# ── fault injection ───────────────────────────────────────────────────────

def test_reader_killed_while_holding_blocks(rig):
    r = rig()
    blocks = r.make(3)
    r.announce(blocks)
    r.pump(lambda: any(m.get("type") == "report" for m in r.inbox))
    assert r.registry.snapshot()["remote_held_blocks"] == 3
    r.proc.kill()
    r.proc.join(10)
    removed = r.owner.reader_lost("reader")
    assert r.registry.snapshot()["remote_held_blocks"] == 0, "the OS unmapped everything the dead reader held"
    assert r.owner.held_by("reader") == frozenset()
    assert removed == []                                             # all names were already acknowledged
    assert r.owner.reader_lost("reader") == []                       # idempotent
    assert int(blocks[1].frames(COUNT, SHAPE, DTYPE)[0, 0, 0]) == 2  # the creator's frames are intact


def test_reader_killed_in_the_middle_of_attaching_a_batch(rig):
    r = rig(die_after_attaching=2)
    blocks = r.make(4)
    r.announce(blocks)
    r.pump(lambda: not r.proc.is_alive())
    r.proc.join(10)
    assert r.proc.exitcode == 9
    assert not [m for m in r.inbox if m.get("type") == "attached"], "a half-attached batch was acknowledged"
    pending = r.allocator.pending_unlink()
    assert len(pending) == 4                                         # nothing acknowledged: all names remain
    removed = r.owner.reader_lost("reader")
    assert sorted(removed) == sorted(pending), "names nobody will ever attach must be removed"
    assert r.allocator.pending_unlink() == [] and r.allocator.readers == 0
    assert r.registry.snapshot()["remote_held_blocks"] == 0
    if not sb.IS_WINDOWS:
        assert not any(os.path.exists(os.path.join(sb.SHM_DIR, b.handle.name)) for b in blocks)
    assert int(blocks[3].frames(COUNT, SHAPE, DTYPE)[0, 0, 0]) == 4


def test_reader_unmapped_everything_but_died_before_reporting_the_release(rig):
    r = rig()
    blocks = r.make(2)
    r.announce(blocks)
    r.pump(lambda: any(m.get("type") == "report" for m in r.inbox))
    r.conn.send({"cmd": "drop_silently"})
    r.pump(lambda: not r.proc.is_alive())
    assert r.registry.snapshot()["remote_held_blocks"] == 2, "without a report the creator must keep counting"
    r.owner.reader_lost("reader")
    assert r.registry.snapshot()["remote_held_blocks"] == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_second_planned_reader_keeps_the_name_until_it_too_attached(backend):
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), backend=backend, session="two", readers=2)
    owner = sbk.OwnerSide(allocator)
    try:
        block = allocator.allocate(1 << 16)
        owner.announce([block], "a")
        owner.announce([block], "b")
        handle_msg = {"type": "attached", "batch": 1, "seq": 0, "total": 1, "handles": [block.handle.encode()]}
        assert owner.handle(handle_msg, "a") == []
        assert allocator.pending_unlink() == [block.handle.name]
        assert owner.reader_lost("b") == [block.handle.name], "b died: a's ack is all that was needed"
        assert allocator.pending_unlink() == []
    finally:
        allocator.unlink_all()


@linux_only
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("die", [True, False])
def test_names_a_dead_creator_left_are_swept(backend, die):
    session = f"sw{os.getpid() % 10000}{'d' if die else 'a'}"
    out, go = SPAWN.Queue(), SPAWN.Event()
    proc = SPAWN.Process(target=creator_main, args=(backend, session, out, die, go), daemon=True)
    proc.start()
    names = out.get(timeout=30)
    assert all(os.path.exists(os.path.join(sb.SHM_DIR, n)) for n in names)
    mine = lambda n: f"_{session}_" in n
    if die:
        go.set()
        proc.join(10)
        assert proc.exitcode == 9
        # the shared_memory backend's resource tracker may already have removed them: either way none remain
        sb.sweep_orphans(match=mine)
    else:
        assert sb.sweep_orphans(match=mine) == [], "names of a live creator must never be swept"
        go.set()
        proc.join(10)
    sb.sweep_orphans(match=mine)
    assert not any(os.path.exists(os.path.join(sb.SHM_DIR, n)) for n in names), "orphans left behind"


# ── review findings of 2A.2 ───────────────────────────────────────────────

def _pair(backend, session, readers=1, registry=None):
    registry = registry or fs.BlockRegistry()
    allocator = sbk.SharedBlockAllocator(registry=registry, backend=backend, session=session, readers=readers)
    return allocator, sbk.OwnerSide(allocator)


def _feed(reader, messages):
    got = None
    for message in messages:
        got = reader.on_blocks(message) or got
    return got


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_long_lived_reader_attaches_every_scans_first_announcement(backend):
    """Each scan has its own owner; batch numbers restart, the reader process does not."""
    replies = []
    reader = sbk.ReaderSide(replies.append, backend, fs.BlockRegistry())
    pairs = [_pair(backend, f"scan{i}") for i in range(3)]
    try:
        for allocator, owner in pairs:
            block = allocator.allocate(1 << 16)
            got = _feed(reader, owner.announce([block]))
            assert got is not None and got[0].handle.name == block.handle.name, "a new scan was ignored"
            for message in replies:
                owner.handle(message)
            replies.clear()
            assert allocator.pending_unlink() == []
    finally:
        for allocator, _ in pairs:
            allocator.unlink_all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_restarted_reader_with_the_same_id_is_not_taken_for_a_duplicate(backend, monkeypatch):
    allocator, owner = _pair(backend, "rst")
    try:
        first, second = allocator.allocate(1 << 16), allocator.allocate(1 << 16)
        replies = []
        old = sbk.ReaderSide(replies.append, backend, fs.BlockRegistry())
        _feed(old, owner.announce([first]))
        owner.handle(replies[-1])
        assert allocator.pending_unlink() == [second.handle.name]
        # the reader process restarts: new epoch, counters from 1 again
        old_number = int(str(replies[-1]["batch"]).rsplit(".", 1)[-1])
        monkeypatch.setattr(sbk, "_EPOCH", "feedbeef")
        # the same counter value as the old process had: only the epoch tells the two senders apart
        monkeypatch.setattr(sbk, "_BATCH_IDS", __import__("itertools").count(old_number - 1))
        replies.clear()
        new = sbk.ReaderSide(replies.append, backend, fs.BlockRegistry())
        _feed(new, owner.announce([second]))
        assert owner.handle(replies[-1]) is not None
        assert allocator.pending_unlink() == [], "the restarted reader's acknowledgement was dropped"
    finally:
        allocator.unlink_all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_failed_attach_releases_the_holds_of_the_failed_and_untried_blocks(backend):
    registry = fs.BlockRegistry()
    allocator, owner = _pair(backend, "fl", registry=registry)
    replies = []
    reader = sbk.ReaderSide(replies.append, backend, fs.BlockRegistry())
    try:
        blocks = [allocator.allocate(1 << 16) for _ in range(3)]
        message = owner.announce(blocks)[0]
        assert registry.snapshot()["remote_held_blocks"] == 3
        ghost = sbk.BlockHandle(sb.make_name("fl", 4242), 1 << 16)
        message = dict(message, handles=[blocks[0].handle.encode(), ghost.encode(), blocks[1].handle.encode(),
                                    blocks[2].handle.encode()])
        with pytest.raises(OSError):
            reader.on_blocks(message)
        gc.collect()
        reader.flush()
        for reply in replies:
            owner.handle(reply)
        assert registry.snapshot()["remote_held_blocks"] == 0, "holds of blocks the reader never mapped"
        assert owner.held_by("reader") == frozenset()
    finally:
        allocator.unlink_all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_acks_of_a_reader_already_written_off_do_not_unlink_for_the_others(backend):
    allocator, owner = _pair(backend, "lt", readers=3)
    try:
        block = allocator.allocate(1 << 16)
        for name in "abc":
            owner.announce([block], name)
        ack = lambda: {"type": "attached", "batch": object().__hash__(), "seq": 0, "total": 1,
                       "handles": [block.handle.encode()]}
        owner.handle(ack(), "a")
        owner.reader_lost("a")                                       # readers: 3 -> 2
        assert owner.handle(ack(), "b") == [], "c has not attached yet: a's dead ack must not count"
        assert allocator.pending_unlink() == [block.handle.name]
        assert owner.handle(ack(), "a") == [], "an ack of a lost reader that was still in flight is void"
        assert owner.handle(ack(), "c") == [block.handle.name]
    finally:
        allocator.unlink_all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_losing_a_reader_that_was_never_planned_changes_nothing(backend):
    allocator, owner = _pair(backend, "gh")
    try:
        block = allocator.allocate(1 << 16)
        owner.announce([block], "real")
        assert owner.reader_lost("ghost") == []
        assert allocator.readers == 1 and allocator.pending_unlink() == [block.handle.name]
        owner.reader_lost("real")
        assert allocator.readers == 0 and allocator.pending_unlink() == []
        owner.announce([allocator.allocate(1 << 16)], "real")        # a restart under the same id
        assert allocator.readers == 1, "a restarted reader's planned share must count again"
    finally:
        allocator.unlink_all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_same_block_announced_twice_is_one_mapping_and_one_release(backend):
    registry = fs.BlockRegistry()
    allocator, owner = _pair(backend, "dup", registry=registry)
    replies = []
    reader_registry = fs.BlockRegistry()
    reader = sbk.ReaderSide(replies.append, backend, reader_registry)
    try:
        block = allocator.allocate(1 << 16)
        first = _feed(reader, owner.announce([block]))
        second = _feed(reader, owner.announce([block]))
        assert second[0] is first[0] and reader_registry.snapshot()["attached_blocks"] == 1
        first = second = None
        reader.forget()
        gc.collect()
        assert reader.flush() == [block.handle.name], "exactly one release for one mapping"
    finally:
        allocator.unlink_all()


def test_an_assembler_recovers_from_a_bad_handle_and_a_flush_survives_a_failing_transport():
    assembler = sbk.HandleAssembler()
    with pytest.raises(ValueError):
        assembler.add({"batch": "x.1", "seq": 0, "total": 1, "handles": ["not-a-handle"]})
    assert not assembler.pending
    good = sbk.BlockHandle("hsi_1_1_s_0", 4096)
    assert assembler.add({"batch": "x.2", "seq": 0, "total": 1, "handles": [good.encode()]}) == [good]

    state = {"fail": True, "sent": []}

    def send(message):
        if state["fail"]:
            raise ConnectionError("pipe broke")
        state["sent"].append(message)

    reader = sbk.ReaderSide(send, "mmap", fs.BlockRegistry())
    reader._gone.extend(["hsi_1_1_s_1", "hsi_1_1_s_2"])
    with pytest.raises(ConnectionError):
        reader.flush()
    state["fail"] = False
    assert reader.flush() == ["hsi_1_1_s_1", "hsi_1_1_s_2"], "the release reports were lost with the transport"


# ── a name must outlive the owner's last mapping until it is acknowledged (Windows: the keeper mapping) ──

@pytest.mark.parametrize("backend", BACKENDS)
def test_a_block_stays_attachable_after_the_store_closed_until_it_is_acknowledged(backend):
    """The recording's storage is closed at the take, before the reader attached the blocks the grower added last. On
    Linux the name persists; on Windows a name dies with its last handle, so the segment keeps one until the acknowledge."""
    be = sb.create_backend(backend)
    registry = fs.BlockRegistry()
    allocator = sbk.SharedBlockAllocator(registry=registry, backend=be, session="keeper", readers=1)
    block = allocator.allocate(1 << 16)
    handle = block.handle
    block.array_view = None
    block.release()                                        # the owner lets go (storage closed)
    del block
    gc.collect()
    reader = sbk.attach_block(handle, be, fs.BlockRegistry())          # still attachable
    assert reader.nbytes >= 1 << 16
    allocator.acknowledge([handle], "gui")                 # the name goes now
    reader.release()
    del reader
    gc.collect()
    with pytest.raises(Exception):
        sbk.attach_block(handle, be, fs.BlockRegistry())
    allocator.unlink_all()
