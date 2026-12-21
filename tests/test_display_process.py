"""The display ring, blobs and forwarded callbacks across the real process boundary (Phase 2B.2).

* a real acquisition process with the synthetic camera: frames come through the ring (whole, newest, never repeated),
  snapshots / stages arrive as blobs and are released, plain callbacks as events; no array ever crosses a pipe;
* a stalled GUI (an event pipe nobody reads) never stalls acquisition: the engine keeps producing and keeps stopping;
* generations: a restarted process is a new generation, a replaced or resized ring is never mixed with the old one.
"""
from __future__ import annotations

import sys
import threading
import time

import numpy as np
import pytest

from modules.acquisition import ipc
from modules.acquisition.display_ring import DisplayRingWriter, create_reader_state
from modules.acquisition.host import AcquisitionHost, HostSpec
from modules.acquisition.host_process import AcquisitionProcess
from modules.acquisition.ipc import Channel, Message
from modules.acquisition.journal import PublicationLock
from modules.acquisition.shared_blocks import SharedBlockAllocator
from modules.frame_exchange.snapshot import FRAME_STAGES, FrameSnapshot, FrameStages

try:
    from config import AppConfig
    CONFIG = AppConfig()
except Exception:                                                     # pragma: no cover
    CONFIG = None


def wait_for(predicate, timeout, step=0.02):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def spec(**kwargs):
    kwargs.setdefault("config", CONFIG)
    kwargs.setdefault("backend", {"kind": "synthetic", "args": {"rate_hz": 200}})
    kwargs.setdefault("heartbeat_interval_s", 0.2)
    return HostSpec(**kwargs)


@pytest.fixture(scope="module")
def running():
    """One running host (engine started), every message recorded, every forwarded callback collected."""
    log, sinks = [], []
    host = AcquisitionProcess(spec(), tap=lambda direction, message, size: log.append((direction, message, size)))
    host.add_sink_listener(lambda name, args: sinks.append((name, args)))
    host.launch()
    assert host.start_engine().data["ok"]
    assert wait_for(lambda: host.display_counters.get("epoch") is not None or host.read_display() is not None, 60)
    yield host, log, sinks
    host.shutdown()


# ── display ───────────────────────────────────────────────────────────

def test_frames_arrive_whole_in_order_and_never_twice(running):
    host, _, _ = running
    frames = []
    assert wait_for(lambda: (frames.append(f) if (f := host.read_display()) is not None else None) or len(frames) >= 25, 30)
    seqs = [f.seq for f in frames]
    assert seqs == sorted(set(seqs)) and len(set(f.epoch for f in frames)) == 1
    for f in frames:
        assert f.image.dtype == np.uint16 and f.image.ndim == 2
        assert np.all(f.image == f.image[0, 0])                     # the synthetic camera's frames are one value: a torn one is not
        assert 0 <= f.latency_ns < 5e9
    counters = host.display_counters
    assert counters["torn"] == 0 and counters["stale"] == 0 and counters["lock_timeouts"] == 0


def test_nothing_newer_means_none_not_the_same_frame_again(running):
    host, _, _ = running
    assert wait_for(lambda: host.read_display() is not None, 10)
    host.request("request_bin", 1, wait=True)                       # (any call that does not publish)
    seen = []
    for _ in range(200):
        f = host.read_display()
        if f is not None:
            seen.append(f.seq)
        time.sleep(0.001)
    assert len(seen) == len(set(seen))


def test_the_heartbeat_reports_the_rings_and_the_outboxs_health(running):
    host, _, _ = running
    assert wait_for(lambda: "display" in host.last_heartbeat, 10)
    display, outbox, blobs = (host.last_heartbeat[k] for k in ("display", "outbox", "blobs"))
    assert display["published"] > 0 and display["dropped_busy"] == 0 and display["reader_attached"]
    assert display["publish_us_p99"] < 5000
    assert outbox["dropped"] == 0 and outbox["longest_send_ms"] < 500 and blobs["refused"] == 0


def test_a_frame_costs_a_few_bytes_on_the_pipe_never_the_picture(running):
    host, log, _ = running
    assert wait_for(lambda: host.display_notices > 20, 20)
    frame_bytes = host.read_display() or None
    assert max(size for _, _, size in log) < ipc.MAX_MESSAGE_BYTES
    received = [m for d, m, _ in log if d == "recv"]
    types = {m.type for m in received}
    assert ipc.DISPLAY_READY in types and ipc.DISPLAY_RING in types and "frame" not in types
    ready = [size for d, m, size in log if d == "recv" and m.type == ipc.DISPLAY_READY]
    assert max(ready) < 300                                         # a wake-up is ~100 bytes whatever the picture is
    assert host._events.largest < ipc.MAX_MESSAGE_BYTES


def test_the_ring_was_attached_once_and_the_guis_state_name_was_dropped(running):
    host, _, _ = running
    assert host.display_epochs and len(host.display_epochs) == len(set(host.display_epochs))
    with host._display_guard:
        reader = host._display
    if sys.platform == "win32":
        pytest.skip("a Windows section name lives as long as any handle: unlink is a no-op there (checked on Linux)")
    from modules.acquisition.shared_blocks import attach_block
    with pytest.raises(Exception):                 # the writer attached, so the name was removed: nobody can attach a third time
        attach_block(reader.state_block.handle)


# ── callbacks ─────────────────────────────────────────────────────────

def test_a_snapshot_arrives_as_a_blob_and_its_block_is_released(running):
    host, _, sinks = running
    before = len([1 for n, _ in sinks if n == "snapshot"])
    assert host.request("request_snapshot", 41, wait=True).data["ok"]
    assert wait_for(lambda: len([1 for n, _ in sinks if n == "snapshot"]) > before, 20)
    packet = [a[0] for n, a in sinks if n == "snapshot"][-1]
    assert isinstance(packet, FrameSnapshot) and packet.request_id == 41 and packet.image.ndim == 2
    assert not packet.image.flags.writeable
    assert wait_for(lambda: host.last_heartbeat["blobs"]["outstanding"] == 0, 10)
    assert host.last_heartbeat["blobs"]["acknowledged"] >= 1 and host.blobs_failed == 0


def test_frame_stages_arrive_as_a_blob(running):
    host, _, sinks = running
    before = len([1 for n, _ in sinks if n == "frame_stages"])
    assert host.request("request_frame_stages", [FRAME_STAGES[0]], wait=True).data["ok"]
    assert wait_for(lambda: len([1 for n, _ in sinks if n == "frame_stages"]) > before, 20)
    packet = [a[0] for n, a in sinks if n == "frame_stages"][-1]
    assert isinstance(packet, FrameStages) and FRAME_STAGES[0] in packet.images


def test_plain_callbacks_arrive_as_events(running):
    host, _, sinks = running
    assert host.request("request_bin", 1, wait=True).data["ok"]
    assert wait_for(lambda: any(n == "bin_applied" for n, _ in sinks), 20)
    names = {n for n, _ in sinks}
    assert {"bin_applied", "sharpness"} <= names or "bin_applied" in names
    assert all(isinstance(a, tuple) for _, a in sinks)


def test_a_request_outside_the_allow_list_is_refused(running):
    host, _, _ = running
    for name, args in (("shutdown_everything", []), ("request_bin", []), ("request_bin", ["x" * 10, 2]), ("__class__", [])):
        reply = host.call(ipc.REQUEST, 10.0, name=name, args=args)
        assert reply.data.get("ok") is False


# ── a stalled GUI never stalls acquisition ───────────────────────────

class BlockingConnection:
    """The GUI's end of the event pipe, not being read: every send blocks until ``gate`` opens."""

    def __init__(self):
        self.gate = threading.Event()
        self.sent = []

    def send(self, message):
        self.gate.wait(60)
        self.sent.append(message)

    def poll(self, timeout=0.0):
        time.sleep(min(timeout, 0.01))
        return False

    def close(self):
        pass


class QuietConnection(BlockingConnection):
    def __init__(self):
        super().__init__()
        self.gate.set()


def _frame_rate(events, seconds=3.0, flood=False):
    """Display frames per second the engine produces with ``events`` as the GUI's end of the event pipe; also returns the host."""
    host = AcquisitionHost(spec(), Channel(QuietConnection()), Channel(events), display_lock=PublicationLock())
    host._start_engine()
    assert wait_for(lambda: host._sink.frames >= 10, 90)           # (the first frames wait for the warm-up)
    mark, t0 = host._sink.frames, time.perf_counter()
    if flood:
        host.emit(Message(ipc.HEARTBEAT, {"seq": 1}), key="heartbeat")
        for _ in range(3000):                                      # the host talks a lot to a GUI that listens to nothing
            host.emit(Message(ipc.SINK, {"name": "sharpness", "args": [1.0]}))
    time.sleep(seconds)
    return (host._sink.frames - mark) / (time.perf_counter() - t0), host


def test_a_gui_that_reads_nothing_does_not_slow_the_engine_or_the_ring_or_the_stop():
    free_events = QuietConnection()
    free_rate, free_host = _frame_rate(free_events)
    free_host._ask_stop()
    assert wait_for(lambda: not free_host._worker_alive(), 30)
    free_host._close_resources()
    blocked = BlockingConnection()                                   # blocked from the first byte
    rate, host = _frame_rate(blocked, flood=True)
    try:
        counters = host.outbox.counters()
        assert counters["queued"] <= host.outbox.limit and counters["dropped"] >= 3000 - host.outbox.limit
        assert host._ring.counters()["published"] > 20 and host._ring.counters()["dropped_busy"] == 0
        assert rate > 0.7 * free_rate, (rate, free_rate)             # acquisition did not notice
        host._ask_stop()
        assert wait_for(lambda: not host._worker_alive(), 30)        # the engine stops with the pipe still blocked
    finally:
        host._ask_stop()
        blocked.gate.set()
        host._close_resources()


def test_when_the_gui_wakes_up_it_sees_the_newest_state_not_a_backlog():
    events = BlockingConnection()
    host = AcquisitionHost(spec(), Channel(QuietConnection()), Channel(events), display_lock=PublicationLock())
    try:
        host._start_engine()
        assert wait_for(lambda: host._sink.frames >= 60, 90)
        events.gate.set()
        assert wait_for(lambda: len(events.sent) > 0 and host.outbox.queued == 0, 10)
        ready = [m for m in events.sent if m.type == ipc.DISPLAY_READY]
        assert len(ready) < 30 and ready[-1].data["seq"] >= 1          # far fewer wake-ups than frames (they collapsed)
    finally:
        host._ask_stop()
        wait_for(lambda: not host._worker_alive(), 30)
        host._close_resources()


# ── generations ───────────────────────────────────────────────────────

def test_a_restarted_process_is_a_new_generation_and_the_old_ring_is_gone():
    epochs = []
    for _ in range(2):
        host = AcquisitionProcess(spec())
        host.launch()
        host.start_engine()
        assert wait_for(lambda: host.read_display() is not None, 90)
        epochs.append(host.display_epochs[-1])
        assert host.display_counters["epoch"] == epochs[-1]
        host.shutdown()
        assert host.read_display() is None and host.display_counters == {}
    assert epochs[0] != epochs[1]


class _CaptureChannel:
    def __init__(self):
        self.sent = []

    def send(self, message):
        self.sent.append(message)

    def close(self):
        pass


def _supervisor_in_process():
    """A supervisor that is not connected to any process, to be fed announcements by hand."""
    proc = AcquisitionProcess(spec())
    proc._commands = _CaptureChannel()
    proc._display_lock = PublicationLock()
    return proc


def _announce(proc, allocator, writer):
    proc._on_display_ring({"handle": writer.handle.encode(), "epoch": writer.epoch, "slots": 3,
                           "slot_bytes": writer.slot_bytes})
    attach = proc._commands.sent[-1]
    assert attach.type == ipc.DISPLAY_ATTACH and attach.data["epoch"] == writer.epoch
    from modules.acquisition.shared_blocks import BlockHandle, attach_block
    writer.attach_reader(attach_block(BlockHandle.decode(attach.data["state"])))
    allocator.acknowledge([writer.handle], "gui")


def test_a_ring_announced_later_replaces_the_first_and_the_first_is_never_read_again():
    proc = _supervisor_in_process()
    allocator = SharedBlockAllocator(session="gp1", readers=1)
    first = DisplayRingWriter.create(allocator, 1 << 16, proc._display_lock)
    _announce(proc, allocator, first)
    assert proc.read_display() is None                               # announced, not yet "attached": not readable
    proc._on_display_attached({"epoch": first.epoch})
    first.publish(np.full((4, 4), 1, np.uint16))
    assert int(proc.read_display().image[0, 0]) == 1
    second = DisplayRingWriter.create(allocator, 1 << 18, proc._display_lock)        # a resize: a new generation
    _announce(proc, allocator, second)
    first.publish(np.full((4, 4), 2, np.uint16))                      # the old generation still publishes: until "attached"...
    assert int(proc.read_display().image[0, 0]) == 2
    proc._on_display_attached({"epoch": second.epoch})
    first.publish(np.full((4, 4), 3, np.uint16))
    assert proc.read_display() is None                                # ...and never after
    second.publish(np.full((9, 9), 4, np.uint16))
    frame = proc.read_display()
    assert frame.epoch == second.epoch and frame.image.shape == (9, 9) and int(frame.image[0, 0]) == 4
    assert proc.display_epochs == [first.epoch, second.epoch]
    proc._release_display()


def test_an_attached_answer_for_a_replaced_ring_is_ignored():
    proc = _supervisor_in_process()
    allocator = SharedBlockAllocator(session="gp2", readers=1)
    first = DisplayRingWriter.create(allocator, 1 << 16, proc._display_lock)
    second = DisplayRingWriter.create(allocator, 1 << 16, proc._display_lock)
    _announce(proc, allocator, first)
    _announce(proc, allocator, second)                                # the second replaced the first while pending
    proc._on_display_attached({"epoch": first.epoch})                 # a late answer for the first
    assert proc.display_epochs == [] and proc.read_display() is None
    proc._on_display_attached({"epoch": second.epoch})
    assert proc.display_epochs == [second.epoch]
    proc._release_display()


def test_a_ring_whose_name_is_already_gone_is_skipped_without_harm():
    proc = _supervisor_in_process()
    allocator = SharedBlockAllocator(session="gp3", readers=1)
    ring = DisplayRingWriter.create(allocator, 1 << 16, proc._display_lock)
    handle = "hsi_1_nosuchblock_gp3_0:65536"                          # the host replaced it before we got to attach
    proc._on_display_ring({"handle": handle, "epoch": ring.epoch})
    assert proc._commands.sent == [] and proc.read_display() is None


def test_the_host_makes_a_new_ring_when_the_frame_outgrows_the_old_one():
    capture = _CaptureChannel()
    host = AcquisitionHost(spec(display_slot_bytes=1), Channel(QuietConnection()), Channel(capture), display_lock=PublicationLock())
    try:
        host.publish_display(np.zeros((100, 100), np.uint16), 1.0, 1.0)
        first = host._ring
        host.publish_display(np.zeros((600, 600), np.uint16), 1.0, 2.0)       # 720 kB: does not fit a 64 kB-based ring
        assert host._ring is not first and host._ring.epoch != first.epoch
        assert host._ring.counters()["published"] == 1
        assert wait_for(lambda: sum(1 for m in capture.sent if m.type == ipc.DISPLAY_RING) == 2, 5)
        epochs = [m.data["epoch"] for m in capture.sent if m.type == ipc.DISPLAY_RING]
        assert epochs == [first.epoch, host._ring.epoch]
    finally:
        host._close_resources()


# ── nothing but plain values on the pipes ────────────────────────────

def test_no_numpy_value_is_ever_a_control_message():
    for value in (np.zeros(3), np.float32(1.0), np.uint16(3), np.str_("x"), b"bytes"):
        with pytest.raises(ipc.ProtocolError):
            ipc.validate(Message(ipc.SINK, {"name": "x", "args": [value]}))


# ── review findings (2B.2): handler bugs, repeated attach ────────────

def test_a_blob_that_cannot_be_decoded_is_still_acknowledged_and_counted():
    from modules.acquisition.blob_pool import BlobSender
    proc = _supervisor_in_process()
    sender = BlobSender(SharedBlockAllocator(session="rv1", readers=1))
    meta = {"stages": ["raw"], "timestamp": 1.0, "camera_bin": 1, "raw_inverted": False, "dark_applied": False,
            "smile_applied": False, "keystone_applied": False, "valid_rows": None, "valid_columns": [0, 1]}   # a TypeError in decode
    descriptor = sender.send("frame_stages", meta, {"image:raw": np.zeros((2, 2), np.uint16)})
    got = []
    proc.add_sink_listener(lambda name, args: got.append(name))
    proc._on_blob(descriptor)                                           # must not raise
    assert proc.blobs_failed == 1 and got == []
    ack = proc._commands.sent[-1]
    assert ack.type == ipc.BLOB_ACK and ack.data["id"] == descriptor["id"]
    assert sender.ack(ack.data["id"]) and sender.outstanding == 0       # and the sender can release the block


def test_a_repeated_or_stale_attach_is_not_an_error_event():
    capture = _CaptureChannel()
    host = AcquisitionHost(spec(), Channel(QuietConnection()), Channel(capture), display_lock=PublicationLock())
    try:
        host.publish_display(np.zeros((8, 8), np.uint16), 1.0, 1.0)
        epoch = host._ring.epoch
        state = create_reader_state(SharedBlockAllocator(session="rv2", readers=0), epoch)
        attach = Message(ipc.DISPLAY_ATTACH, {"epoch": epoch, "state": state.handle.encode()})
        host._attach_display(attach)
        host._attach_display(attach)                                    # a duplicate
        host._attach_display(Message(ipc.DISPLAY_ATTACH, {"epoch": epoch + 1, "state": state.handle.encode()}))   # a stale one
        assert wait_for(lambda: any(m.type == ipc.DISPLAY_ATTACHED for m in capture.sent), 5)
        time.sleep(0.2)
        assert sum(1 for m in capture.sent if m.type == ipc.DISPLAY_ATTACHED) == 1
        assert not [m for m in capture.sent if m.type == ipc.ERROR]
    finally:
        host._close_resources()
