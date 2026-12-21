"""Blob pool, event outbox and sink codec (Phase 2B.2): large payloads leave the pipe, a stalled GUI never blocks the sender.

In-process (a sender and a receiver in one process); the engine/host/supervisor flows are in ``test_acquisition_process.py``.
"""
from __future__ import annotations

import threading
import time
import zlib

import numpy as np
import pytest

from modules.acquisition import blob_pool as bp
from modules.acquisition import ipc, sink_codec
from modules.acquisition.blob_pool import BlobError, BlobPoolFull, BlobReceiver, BlobSender
from modules.acquisition.ipc import Channel, ChannelClosed, Message
from modules.acquisition.outbox import EventOutbox
from modules.acquisition.shared_blocks import SharedBlockAllocator
from modules.frame_exchange.snapshot import FrameSnapshot, FrameStages

_N = iter(range(1, 10 ** 6))


def sender(**options):
    return BlobSender(SharedBlockAllocator(session=f"bl{next(_N)}", readers=1), **options)


# ── blob pool ─────────────────────────────────────────────────────────

def test_a_blob_round_trips_arrays_and_meta_and_the_receiver_owns_a_copy():
    s = sender()
    a = np.arange(60, dtype=np.uint16).reshape(6, 10)
    b = np.linspace(0, 1, 7, dtype=np.float32)
    descriptor = s.send("thing", {"x": 1, "label": "ü", "nested": {"k": [1, 2]}}, {"a": a, "b": b})
    assert set(descriptor) == {"id", "kind", "handle", "nbytes", "crc"} and len(repr(descriptor)) < 600
    meta, arrays = BlobReceiver().take(descriptor)
    assert meta == {"x": 1, "label": "ü", "nested": {"k": [1, 2]}}
    assert np.array_equal(arrays["a"], a) and arrays["a"].dtype == np.uint16 and np.array_equal(arrays["b"], b)
    assert s.ack(descriptor["id"]) and s.outstanding == 0
    assert arrays["a"][0, 0] == 0 and arrays["a"].flags.owndata or arrays["a"].base is not None
    arrays["a"][0, 0] = 77                                     # a copy: the (now released) block is not behind it
    with pytest.raises(BlobError):
        BlobReceiver().take(descriptor)                        # and the block is gone


def test_acknowledging_twice_or_an_unknown_id_is_harmless():
    s = sender()
    d = s.send("k", {}, {"a": np.zeros(4, np.uint8)})
    assert s.ack(d["id"]) and not s.ack(d["id"]) and not s.ack(9999)
    assert s.counters()["acknowledged"] == 1


def test_the_pool_refuses_beyond_its_bounds_and_allocates_nothing_then():
    s = sender(max_blobs=3, max_bytes=10 ** 6)
    ds = [s.send("k", {}, {"a": np.zeros(1000, np.uint8)}) for _ in range(3)]
    with pytest.raises(BlobPoolFull):
        s.send("k", {}, {"a": np.zeros(10, np.uint8)})
    assert s.outstanding == 3 and s.counters()["refused"] == 1
    s.ack(ds[0]["id"])
    s.send("k", {}, {"a": np.zeros(10, np.uint8)})             # space again
    big = sender(max_blobs=16, max_bytes=100_000)
    big.send("k", {}, {"a": np.zeros(60_000, np.uint8)})
    with pytest.raises(BlobPoolFull):
        big.send("k", {}, {"a": np.zeros(60_000, np.uint8)})   # bytes, not count
    assert big.outstanding == 1


def test_a_blob_nobody_acknowledges_is_released_after_its_ttl():
    s = sender(ttl_s=0.05)
    d = s.send("k", {}, {"a": np.zeros(100, np.uint8)})
    assert s.expire() == []                                    # not yet
    time.sleep(0.08)
    assert s.expire() == [d["id"]] and s.outstanding == 0 and s.counters()["expired"] == 1
    with pytest.raises(BlobError):
        BlobReceiver().take(d)


def test_a_corrupted_payload_is_refused_by_its_crc():
    s = sender()
    d = s.send("k", {"m": 1}, {"a": np.arange(100, dtype=np.uint8)})
    block = s._out[d["id"]][0]
    block._u8[200] ^= 0x55
    with pytest.raises(BlobError, match="CRC|crc|check"):
        BlobReceiver().take(d)


def test_a_descriptor_that_lies_about_the_size_is_refused():
    s = sender()
    d = s.send("k", {}, {"a": np.zeros(10, np.uint8)})
    with pytest.raises(BlobError):
        BlobReceiver().take(dict(d, nbytes=d["nbytes"] + 10 ** 7))
    with pytest.raises(BlobError):
        BlobReceiver().take({"id": 1, "kind": "k", "handle": "nonsense", "nbytes": 5, "crc": 0})


def test_close_releases_everything_outstanding():
    s = sender()
    for _ in range(4):
        s.send("k", {}, {"a": np.zeros(100, np.uint8)})
    assert s.close() == 4 and s.outstanding == 0


def test_a_failure_while_writing_leaves_nothing_behind(monkeypatch):
    s = sender()
    monkeypatch.setattr(bp.zlib, "crc32", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        s.send("k", {}, {"a": np.zeros(100, np.uint8)})
    assert s.outstanding == 0


# ── the codec: every bridged callback comes out the way it went in ────────────

def test_plain_callbacks_travel_as_plain_values_and_come_back_equal():
    status = {"dark": True, "ranges": (1, 2), "x": np.float64(1.5)}
    kind, args = sink_codec.encode("correction_status", (status,))
    assert kind == "sink" and ipc.validate(Message(ipc.SINK, {"name": "correction_status", "args": args})) > 0
    (back,) = sink_codec.decode_sink("correction_status", args)
    assert back["dark"] is True and back["ranges"] == (1, 2) and back["x"] == 1.5 and type(back["x"]) is float
    for name, call in {"bin_applied": (2,), "bin_failed": (2, "no"), "params_applied": (), "params_failed": ("x",),
                       "sharpness": (np.float32(0.25),), "frame_rate": (59.9,)}.items():
        kind, args = sink_codec.encode(name, call)
        assert kind == "sink"
        ipc.validate(Message(ipc.SINK, {"name": name, "args": args}))
    assert sink_codec.decode_sink("wavelength_range_failed", sink_codec.encode("wavelength_range_failed", ((400, 900), "x"))[1]) \
        == ((400, 900), "x")


def test_an_array_can_never_become_a_plain_value():
    with pytest.raises(TypeError):
        sink_codec.encode("sharpness", (np.zeros(3),))
    with pytest.raises(KeyError):
        sink_codec.encode("frame", (np.zeros((2, 2)),))        # frames go through the ring only


def test_a_snapshot_survives_the_blob_round_trip():
    image = (np.arange(40 * 60) % 4000).astype(np.uint16).reshape(40, 60)
    clipped = image > 3000
    packet = FrameSnapshot(request_id=11, image=image, timestamp=12.5, camera_bin=2, raw_inverted=True,
                           dark_enabled=True, dark_applied=False, stage="raw", clipped=clipped, saturation_level=3999)
    _, kind, meta, arrays = sink_codec.encode("snapshot", (packet,))
    s = sender()
    d = s.send(kind, meta, arrays)
    meta2, arrays2 = BlobReceiver().take(d)
    name, (back,) = sink_codec.decode_blob(kind, meta2, arrays2)
    assert name == "snapshot" and back.request_id == 11 and back.camera_bin == 2 and back.raw_inverted
    assert np.array_equal(back.image, image) and np.array_equal(back.clipped, clipped) and back.saturation_level == 3999
    assert not back.image.flags.writeable


def test_frame_stages_survive_the_blob_round_trip():
    packet = FrameStages(images={"raw": np.ones((4, 5), np.uint16), "dark": np.full((4, 5), 2.5, np.float32)},
                         timestamp=1.0, camera_bin=1, raw_inverted=False, dark_applied=True, smile_applied=False,
                         keystone_applied=False, valid_rows=(0, 4), valid_columns=(0, 5),
                         wavelengths_nm=np.linspace(400, 900, 5))
    _, kind, meta, arrays = sink_codec.encode("frame_stages", (packet,))
    s = sender()                                               # (kept: a sender that is collected releases its blocks)
    d = s.send(kind, meta, arrays)
    name, (back,) = sink_codec.decode_blob(kind, *BlobReceiver().take(d))
    assert name == "frame_stages" and list(back.images) == ["raw", "dark"] and back.valid_rows == (0, 4)
    assert np.array_equal(back.images["dark"], packet.images["dark"]) and np.array_equal(back.wavelengths_nm, packet.wavelengths_nm)


def test_a_per_pixel_ceiling_is_a_blob_and_a_scalar_is_plain():
    assert sink_codec.encode("saturation_ceiling", (np.full((3, 4), 7, np.uint16),))[0] == "blob"
    assert sink_codec.encode("saturation_ceiling", (np.uint16(4095),)) == ("sink", [4095])


# ── outbox ────────────────────────────────────────────────────────────

class FakeConnection:
    """A pipe end whose ``send`` blocks while ``gate`` is cleared (a GUI that does not read)."""

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.sent = []
        self.broken = False

    def send(self, message):
        if not self.gate.wait(30):
            raise BrokenPipeError("test timeout")
        if self.broken:
            raise BrokenPipeError("gone")
        self.sent.append(message)

    def close(self):
        pass


def hb(n):
    return Message(ipc.HEARTBEAT, {"n": n})


def wait_for(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def test_the_outbox_delivers_in_order():
    conn = FakeConnection()
    box = EventOutbox(Channel(conn))
    for k in range(20):
        box.put(Message(ipc.SINK, {"name": "x", "args": [k]}))
    assert wait_for(lambda: len(conn.sent) == 20)
    assert [m.data["args"][0] for m in conn.sent] == list(range(20))
    box.close()


def test_a_blocked_pipe_never_blocks_put_and_keyed_events_collapse_to_the_newest():
    conn = FakeConnection()
    conn.gate.clear()
    box = EventOutbox(Channel(conn), limit=50)
    box.put(Message(ipc.SINK, {"name": "first"}))              # the sender thread takes this one and blocks on it
    assert wait_for(lambda: box.queued == 0)
    t0 = time.perf_counter()
    for k in range(5000):
        box.put(hb(k), key="heartbeat")
        box.put(Message(ipc.DISPLAY_READY, {"seq": k}), key="ready")
    assert time.perf_counter() - t0 < 1.0                      # 10 000 puts against a stuck pipe: no waiting
    assert box.queued == 2 and box.counters()["coalesced"] == 9998
    conn.gate.set()
    assert wait_for(lambda: len(conn.sent) == 3)
    assert {m.data.get("n", m.data.get("seq")) for m in conn.sent[1:]} == {4999}   # only the newest of each arrives
    box.close()


def test_unkeyed_events_are_bounded_and_the_overflow_is_counted_not_queued():
    conn = FakeConnection()
    conn.gate.clear()
    box = EventOutbox(Channel(conn), limit=10)
    box.put(Message(ipc.SINK, {"name": "stuck"}))
    assert wait_for(lambda: box.queued == 0)
    results = [box.put(Message(ipc.SINK, {"name": "x", "args": [k]})) for k in range(30)]
    assert results.count(True) == 10 and box.counters()["dropped"] == 20
    assert box.put(Message(ipc.REPLY, {}, reply_to=1), force=True)      # a reply is never refused
    conn.gate.set()
    box.close(flush_timeout=3)


def test_a_broken_pipe_calls_on_failure_once_and_discards_the_rest():
    conn = FakeConnection()
    conn.broken = True
    calls = []
    box = EventOutbox(Channel(conn), on_failure=lambda: calls.append(1))
    box.put(hb(1))
    assert wait_for(lambda: box.failed)
    for _ in range(10):
        assert box.put(hb(2), key="heartbeat") is False
    time.sleep(0.05)
    assert calls == [1] and box.queued == 0


def test_close_flushes_what_is_queued_but_does_not_wait_for_a_stuck_pipe():
    conn = FakeConnection()
    box = EventOutbox(Channel(conn))
    for k in range(5):
        box.put(Message(ipc.SINK, {"name": "x", "args": [k]}))
    box.close(flush_timeout=2)
    assert len(conn.sent) == 5
    stuck = FakeConnection()
    stuck.gate.clear()
    box2 = EventOutbox(Channel(stuck))
    box2.put(hb(1))
    t0 = time.perf_counter()
    box2.close(flush_timeout=0.2)
    assert time.perf_counter() - t0 < 1.0
    stuck.gate.set()


def test_an_invalid_message_is_dropped_and_does_not_stop_the_sender():
    conn = FakeConnection()
    box = EventOutbox(Channel(conn))
    box.put(Message(ipc.SINK, {"name": "bad", "args": [np.zeros(3)]}))      # not plain: Channel.send refuses it
    box.put(hb(1))
    assert wait_for(lambda: len(conn.sent) == 1) and box.counters()["dropped"] == 1
    box.close()
