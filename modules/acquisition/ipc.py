"""Control messages between the GUI process and the acquisition process (Phase 2B.1).

Everything that is not a frame goes through two one-way pipes: *commands* (GUI -> acquisition) and *events*
(acquisition -> GUI). A message is small (at most :data:`MAX_MESSAGE_BYTES` pickled) and made only of plain
values (``None``, ``bool``, ``int``, ``float``, ``str``, and ``list`` / ``tuple`` / ``dict`` of those): **no
numpy array, no bytes** - frames and large payloads travel through shared memory (frame blocks, journal,
display ring and blob pool of the later milestones). :func:`validate` enforces this on every ``send`` *and*
every ``recv``, so a frame that sneaks into a message fails loudly in the sender, not as a slow pipe.

One message::

    Message(type, data, id, reply_to, v)

* ``type``      what it is (the names below); an unknown type of a command is answered with an error reply
* ``data``      a dict of plain values
* ``id``        set by the sender when it wants an answer; the answer carries it as ``reply_to``
* ``v``         :data:`PROTOCOL_VERSION`; a different version is refused at the handshake

Commands (GUI -> acquisition): ``ping``, ``start``, ``stop``, ``shutdown`` (2B.1); ``display_attach``,
``blob_ack`` and ``request`` (2B.2: attach the display ring, acknowledge a blob, ask the engine for one of
:data:`REQUESTS`); later milestones add the recording, camera and configuration commands of
``docs/phase2_architecture.md`` section 3. Two more exist only for tests and only when the host was started
with ``allow_debug``: ``debug_hang`` (stop answering for ``seconds``, so the heartbeat stops) and
``debug_exit`` (die at once with ``code``).
2B.3 adds the camera, which the acquisition process owns: ``connect`` (build the backend, open it, answer with the camera
*descriptor*), ``disconnect`` (stop the engine, close the camera), ``camera`` (one of :data:`CAMERA_CALLS` on the open
camera) and ``dark_reference`` (a dark mean + hot-pixel map through a blob, or ``clear``); the event ``status`` (a coalesced
snapshot of what the GUI reads often: temperature, bin, gain, corrections ...) and ``blob_done`` (the process has taken
a blob the GUI sent).
2B.4 adds the recording: ``rec_prepare`` (reserve the frame storage in the process from a plain *storage plan*; the
events ``rec_progress`` / ``rec_ready`` / ``rec_failed`` / ``rec_cancelled`` answer, and a ``recording_manifest`` blob says
which journal and blocks to attach), ``rec_cancel``, ``rec_ack`` (the GUI attached the first n blocks of each stream: the
creator may remove their names), ``rec_release`` (drop storage that was prepared and never armed), ``rec_arm`` (arm, with the
factors as a blob), ``rec_take`` (disarm and trim: the reply says which rows are kept), ``wavelength`` (a calibration
profile as plain data), ``raw_tap`` / ``raw_tap_stop`` (a saturation measurement's raw frames come back as a blob).
Events (acquisition -> GUI): ``ready`` (handshake), ``heartbeat``, ``reply``, ``error``, ``bye``; 2B.2 adds
``display_ring`` (a ring to attach), ``display_attached`` (the writer saw the reader), ``display_ready`` (a newer
frame is in the ring: only a wake-up, the frame is *pulled*), ``blob`` (a large payload to take from a block) and
``sink`` (every small engine callback: ``bin_applied``, ``params_applied``, ...).

Data conventions:
    Times are ``int`` nanoseconds of ``time.perf_counter_ns()`` (one clock for both processes, see
    ``tests/test_process_prereqs.py``).

Threading:
    A :class:`Channel` end is used by one thread at a time for sending and one for receiving
    (``send`` is serialised by a lock so the heartbeat and replies may share it).
"""
from __future__ import annotations

import pickle
import threading
from dataclasses import dataclass, field

PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 4096
MAX_DEPTH = 6
MAX_ITEMS = 512            # values in one message (a huge list is refused before it is pickled)

# commands (GUI -> acquisition)
PING, START, STOP, SHUTDOWN = "ping", "start", "stop", "shutdown"
DEBUG_HANG, DEBUG_EXIT = "debug_hang", "debug_exit"       # tests only; refused unless the host allows them
# events (acquisition -> GUI)
READY, HEARTBEAT, REPLY, ERROR, BYE = "ready", "heartbeat", "reply", "error", "bye"

# 2B.2
DISPLAY_ATTACH, BLOB_ACK, REQUEST = "display_attach", "blob_ack", "request"
DISPLAY_RING, DISPLAY_ATTACHED, DISPLAY_READY, BLOB, SINK = ("display_ring", "display_attached", "display_ready",
                                                             "blob", "sink")
#: Engine calls a ``request`` command may make (name -> argument kinds); anything else is refused.
REQUESTS = {"request_params": ("int", "float"), "request_bin": ("int",), "request_snapshot": ("int",),
            "request_frame_stages": ("list",)}

# 2B.3: the camera lives in the acquisition process
CONNECT, DISCONNECT, CAMERA, DARK_REFERENCE = "connect", "disconnect", "camera", "dark_reference"
STATUS, BLOB_DONE = "status", "blob_done"
#: Camera calls a ``camera`` command may make (name -> argument kinds). ``set_bin`` is refused while the engine runs
#: (use the ``request_bin`` request then: the engine applies it between frames).
CAMERA_CALLS = {"set_bin": ("int",), "set_dark_enabled": ("bool",), "clear_dark_reference": ()}


def opens_camera(type: str, data: dict) -> bool:
    """True for a command that may open the camera: the process sends no heartbeat while the vendor library does it."""
    return type in (CONNECT, START) or (type == CAMERA and data.get("name") == "set_bin")

#: Argument kinds of a request: ``bool``, ``range`` (``None`` or ``[low, high]``) are new in 2B.3.
REQUESTS.update({"set_geometry": ("bool", "bool"), "set_raw_inverted": ("bool",), "set_saturation_tracking": ("bool",),
                 "request_target_temperature": ("float",), "request_wavelength_range": ("range",),
                 "set_wavelength_range": ("range",), "reset_saturation_peak": ()})

# 2B.4: recording, calibration and the saturation tap live behind the process boundary
REC_PREPARE, REC_CANCEL, REC_ACK, REC_RELEASE, REC_ARM, REC_TAKE = ("rec_prepare", "rec_cancel", "rec_ack", "rec_release",
                                                                  "rec_arm", "rec_take")
WAVELENGTH, RAW_TAP, RAW_TAP_STOP = "wavelength", "raw_tap", "raw_tap_stop"
REC_PROGRESS, REC_READY, REC_FAILED, REC_CANCELLED = "rec_progress", "rec_ready", "rec_failed", "rec_cancelled"
REC_STOPPED = "rec_stopped"
REQUESTS.update({"set_scanning": ("bool",), "set_keep_spectrogram": ("bool",), "set_dark_capture_mode": ("bool",),
                 "request_resolution_reload": (), "request_smile_model": ("str",), "reload_saturation_profile": ()})

COMMANDS = (PING, START, STOP, SHUTDOWN, DISPLAY_ATTACH, BLOB_ACK, REQUEST, CONNECT, DISCONNECT, CAMERA, DARK_REFERENCE,
            REC_PREPARE, REC_CANCEL, REC_ACK, REC_RELEASE, REC_ARM, REC_TAKE, WAVELENGTH, RAW_TAP, RAW_TAP_STOP)
EVENTS = (READY, HEARTBEAT, REPLY, ERROR, BYE, DISPLAY_RING, DISPLAY_ATTACHED, DISPLAY_READY, BLOB, SINK, STATUS, BLOB_DONE,
          REC_PROGRESS, REC_READY, REC_FAILED, REC_CANCELLED, REC_STOPPED)

_SCALARS = (type(None), bool, int, float, str)


class ProtocolError(ValueError):
    """A message that must never be sent or accepted (too large, not plain values, wrong version)."""


class ChannelClosed(EOFError):
    """The other end is gone (closed or its process died)."""


@dataclass(frozen=True)
class Message:
    """One control message (see the module docstring)."""

    type: str
    data: dict = field(default_factory=dict)
    id: int | None = None
    reply_to: int | None = None
    v: int = PROTOCOL_VERSION


def _check_value(value, path: str, depth: int, budget: list) -> None:
    budget[0] -= 1
    if budget[0] < 0:
        raise ProtocolError(f"{path}: more than {MAX_ITEMS} values in one message")
    if depth > MAX_DEPTH:
        raise ProtocolError(f"{path}: nested deeper than {MAX_DEPTH}")
    if type(value) in _SCALARS:                       # exact types: np.float64 (a float subclass) is not plain
        return
    if type(value) in (list, tuple):
        for k, item in enumerate(value):
            _check_value(item, f"{path}[{k}]", depth + 1, budget)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ProtocolError(f"{path}: dict key {key!r} is not a str")
            _check_value(item, f"{path}.{key}", depth + 1, budget)
        return
    raise ProtocolError(f"{path}: {type(value).__name__} is not a plain value "
                        "(arrays and bytes go through shared memory, never through a control message)")


def validate(message: Message, limit: int = MAX_MESSAGE_BYTES) -> int:
    """Check ``message`` and return its pickled size.

    Raises:
        ProtocolError: not a :class:`Message`, other protocol version, ``data`` not plain values,
            or larger than ``limit`` bytes pickled.
    """
    if not isinstance(message, Message):
        raise ProtocolError(f"{type(message).__name__} is not a Message")
    if message.v != PROTOCOL_VERSION:
        raise ProtocolError(f"protocol version {message.v}, this side speaks {PROTOCOL_VERSION}")
    if not isinstance(message.type, str) or not message.type:
        raise ProtocolError("a message needs a type")
    for name in ("id", "reply_to"):
        value = getattr(message, name)
        if value is not None and (type(value) is not int):
            raise ProtocolError(f"{name} must be an int or None")
    if not isinstance(message.data, dict):
        raise ProtocolError("data must be a dict")
    _check_value(message.data, "data", 0, [MAX_ITEMS])
    size = len(pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))
    if size > limit:
        raise ProtocolError(f"{message.type}: {size} bytes pickled, the limit is {limit}")
    return size


class Channel:
    """One end of a control pipe with validation (wraps a ``multiprocessing.connection.Connection``).

    ``tap``: an optional ``callable(direction, message, size)`` called for every message sent or received
    (``"send"`` / ``"recv"``); tests use it to prove that nothing large crosses the pipe.
    """

    def __init__(self, connection, name: str = "", tap=None):
        self.connection = connection
        self.name = name
        self.tap = tap
        self._send_lock = threading.Lock()
        self.sent = 0
        self.received = 0
        self.largest = 0

    def send(self, message: Message) -> None:
        """Validate and send; raises :class:`ProtocolError` before anything is written, :class:`ChannelClosed` if the peer is gone."""
        size = validate(message)
        with self._send_lock:
            try:
                self.connection.send(message)
            except (BrokenPipeError, OSError, ValueError) as exc:    # ValueError: closed handle
                raise ChannelClosed(f"{self.name or 'channel'}: {exc}") from exc
        self.sent += 1
        self.largest = max(self.largest, size)
        if self.tap is not None:
            self.tap("send", message, size)

    def poll(self, timeout: float = 0.0) -> bool:
        """True when a message (or the end of the stream) can be received now."""
        try:
            return self.connection.poll(timeout)
        except (OSError, ValueError, EOFError):
            return True                                                # recv will raise ChannelClosed

    def recv(self) -> Message:
        """Receive and validate one message (blocks; use :meth:`poll` first)."""
        try:
            message = self.connection.recv()
        except (EOFError, OSError, ValueError) as exc:
            raise ChannelClosed(f"{self.name or 'channel'}: {type(exc).__name__}") from exc
        except Exception as exc:                                       # a message that cannot be unpickled
            raise ProtocolError(f"{self.name or 'channel'}: unreadable message ({type(exc).__name__}: {exc})") from exc
        size = validate(message)
        self.received += 1
        self.largest = max(self.largest, size)
        if self.tap is not None:
            self.tap("recv", message, size)
        return message

    def close(self) -> None:
        """Close this end (idempotent)."""
        try:
            self.connection.close()
        except OSError:
            pass


def reply(to: Message, ok: bool = True, **data) -> Message:
    """The answer to ``to`` (``data['ok']``; on failure ``data['error']`` says why)."""
    return Message(REPLY, {"ok": bool(ok), **data}, reply_to=to.id)


__all__ = ["RAW_TAP", "RAW_TAP_STOP", "REC_ACK", "REC_ARM", "REC_CANCEL", "REC_CANCELLED", "REC_FAILED", "REC_PREPARE",
           "REC_PROGRESS", "REC_READY", "REC_RELEASE", "REC_STOPPED", "REC_TAKE", "WAVELENGTH",
           "BLOB", "BLOB_ACK", "BLOB_DONE", "BYE", "CAMERA", "CAMERA_CALLS", "COMMANDS", "CONNECT", "DARK_REFERENCE",
           "DISCONNECT", "STATUS", "DISPLAY_ATTACH", "DISPLAY_ATTACHED", "DISPLAY_READY", "DISPLAY_RING",
           "REQUEST", "REQUESTS", "SINK", "Channel", "ChannelClosed", "DEBUG_EXIT", "DEBUG_HANG", "ERROR", "EVENTS", "HEARTBEAT",
           "MAX_ITEMS", "MAX_MESSAGE_BYTES", "Message",
           "PING", "PROTOCOL_VERSION", "ProtocolError", "READY", "REPLY", "SHUTDOWN", "START", "STOP", "reply",
           "validate"]
