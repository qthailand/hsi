"""Control messages: plain values only, small, versioned, validated on both ends (Phase 2B.1)."""
import multiprocessing

import numpy as np
import pytest

from modules.acquisition import ipc
from modules.acquisition.ipc import Channel, ChannelClosed, Message, ProtocolError, validate


def channels(tap=None):
    receive, send = multiprocessing.Pipe(duplex=False)
    return Channel(send, "tx", tap), Channel(receive, "rx", tap)


def test_plain_values_pass_and_the_size_is_reported():
    size = validate(Message("x", {"a": 1, "b": [1.5, "s", None, True], "c": {"d": (1, 2)}}, id=3))
    assert 0 < size < 400


@pytest.mark.parametrize("data", [
    {"frame": np.zeros((4, 4), np.uint16)},                     # a frame in a control message
    {"frame": np.zeros(3, np.uint16).tobytes()},                # bytes
    {"x": np.float32(1.0)},                                     # a numpy scalar is not a plain value either
    {"x": np.float64(1.0)},                                     # (a float subclass, but it pickles as numpy)
    {"x": np.str_("a")},
    {"x": list(range(ipc.MAX_ITEMS + 1))},                      # too many values, refused before pickling
    {"x": {1: 2}},                                              # non-str key
    {"x": {1, 2}},                                              # a set
    {"x": object()},
])
def test_arrays_bytes_and_other_objects_are_refused(data):
    with pytest.raises(ProtocolError):
        validate(Message("x", data))


def test_nesting_and_size_are_limited():
    deep = {}
    for _ in range(ipc.MAX_DEPTH + 2):
        deep = {"k": deep}
    with pytest.raises(ProtocolError, match="deeper"):
        validate(Message("x", deep))
    with pytest.raises(ProtocolError, match="limit"):
        validate(Message("x", {"text": "a" * (ipc.MAX_MESSAGE_BYTES + 1)}))
    validate(Message("x", {"text": "a" * (ipc.MAX_MESSAGE_BYTES - 200)}))       # just under the limit is fine


def test_version_type_and_ids_are_checked():
    with pytest.raises(ProtocolError, match="version"):
        validate(Message("x", v=ipc.PROTOCOL_VERSION + 1))
    with pytest.raises(ProtocolError):
        validate(Message("", {}))
    with pytest.raises(ProtocolError):
        validate(Message("x", {}, id="1"))
    with pytest.raises(ProtocolError):
        validate({"type": "x"})
    with pytest.raises(ProtocolError):
        validate(Message("x", [1, 2]))


def test_a_refused_message_never_reaches_the_pipe():
    seen = []
    tx, rx = channels(lambda *a: seen.append(a))
    with pytest.raises(ProtocolError):
        tx.send(Message("x", {"frame": np.zeros(10)}))
    assert tx.sent == 0 and not rx.poll(0.05) and seen == []


def test_round_trip_counts_and_taps():
    seen = []
    tx, rx = channels(lambda direction, message, size: seen.append((direction, message.type, size)))
    tx.send(Message(ipc.PING, {}, id=9))
    got = rx.recv()
    assert got == Message(ipc.PING, {}, id=9)
    assert (tx.sent, rx.received) == (1, 1)
    assert [(d, t) for d, t, _ in seen] == [("send", "ping"), ("recv", "ping")] and seen[0][2] == seen[1][2]
    assert ipc.reply(got, ok=False, error="x") == Message(ipc.REPLY, {"ok": False, "error": "x"}, reply_to=9)


def test_a_closed_peer_is_reported_not_hung():
    tx, rx = channels()
    tx.close()
    assert rx.poll(0.5)                          # the end of the stream is "readable"
    with pytest.raises(ChannelClosed):
        rx.recv()
    tx2, rx2 = channels()
    rx2.close()
    with pytest.raises(ChannelClosed):
        tx2.send(Message(ipc.PING))


def test_a_message_from_a_newer_peer_is_refused_on_receive():
    receive, send = multiprocessing.Pipe(duplex=False)
    send.send(Message("x", v=ipc.PROTOCOL_VERSION + 1))          # bypasses the sender's validation, like a stale peer
    with pytest.raises(ProtocolError, match="version"):
        Channel(receive, "rx").recv()
    receive2, send2 = multiprocessing.Pipe(duplex=False)
    send2.send(Message("x", {"frame": np.zeros(3)}))
    with pytest.raises(ProtocolError):
        Channel(receive2, "rx").recv()
