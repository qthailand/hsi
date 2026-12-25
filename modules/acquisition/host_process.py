"""The GUI side of the acquisition process: spawn it, talk to it, watch it, end it (Phase 2B.1).

:class:`AcquisitionProcess` starts :func:`modules.acquisition.host.run_host` in a ``spawn`` child with two one-way
pipes (commands out, events in), waits for its ``ready`` handshake, and from then on

* answers ``call()`` (a command that has a reply) with a timeout, ``send()`` for the ones that do not;
* reads events on a reader thread and hands each to the listeners;
* **watches** the child: a closed event pipe, a dead ``Process`` or a heartbeat older than ``heartbeat_timeout`` (3 s)
  declares it dead - :attr:`dead_reason` says why, every pending ``call`` raises :class:`HostDied`, and a child that
  is merely hung is terminated (we started it; it holds the camera);
* ends it with :meth:`shutdown` (ask, wait, terminate, kill: never a process left behind);
* receives what the engine reports (2B.2): the newest display frame is **pulled** with :meth:`read_display` from the
  shared ring (the ring is attached when the child announces it, and bound to its generation); small engine events
  and decoded blobs reach the *sink listeners* as ``(callback name, arguments)``, exactly what a sink would be called with.

The child's BLAS/OpenMP environment comes from :mod:`modules.acquisition.process_env` (not the GUI's cap).

Threading:
    Every method may be called from any thread except from a listener (it runs on the reader thread and must not
    ``call``). Qt code wraps listeners into queued signals (2B.2).

Example:
    >>> # with AcquisitionProcess(HostSpec()) as host:                   # doctest: +SKIP
    >>> #     host.call("start"); time.sleep(1); host.call("stop")
"""
from __future__ import annotations

import itertools
import logging
import multiprocessing
import threading
import time

from . import diagnostics, ipc, sink_codec
from .blob_pool import BlobError, BlobPoolFull, BlobReceiver, BlobSender
from .display_ring import DisplayRingReader, GenerationMismatch, RingError, WriterGone, create_reader_state
from .host import HostSpec, run_host
from .ipc import Channel, ChannelClosed, Message, ProtocolError
from .journal import PublicationLock
from .shared_blocks import BlockHandle, SharedBlockAllocator, attach_block
from .process_env import acquisition_environment, child_environment

logger = logging.getLogger(__name__)

HEARTBEAT_TIMEOUT_S = 3.0
#: the same limit while a command that opens the camera runs: the GenTL library opens the fxo992 in 2.4-2.8 s holding the
#: interpreter lock, so no thread of the process can send a heartbeat (Orin, 2026-12-24)
OPEN_TIMEOUT_S = 20.0
START_TIMEOUT_S = 60.0           # spawn + the engine's imports (numba, cv2, scipy: ~8 s cold on a PC)
CALL_TIMEOUT_S = 2.0


class HostDied(RuntimeError):
    """The acquisition process is gone or no longer answers; ``reason`` says how it was noticed."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


_SESSIONS = itertools.count(1)                      # unique per supervisor in this process: names never collide


class AcquisitionProcess:
    """Supervisor of one acquisition process (see the module docstring)."""

    def __init__(self, spec: HostSpec | None = None, *, heartbeat_timeout: float = HEARTBEAT_TIMEOUT_S,
                 start_timeout: float = START_TIMEOUT_S, tap=None, environment: dict | None = None):
        self.spec = spec if spec is not None else HostSpec()
        self.heartbeat_timeout = float(heartbeat_timeout)
        self.start_timeout = float(start_timeout)
        self._tap = tap
        self._environment = environment            # None: the policy of process_env
        self._context = multiprocessing.get_context("spawn")
        self._process = None
        self._commands: Channel | None = None
        self._events: Channel | None = None
        self._reader = None
        self._listeners: list = []
        self._lock = threading.Lock()
        self._shutdown_lock = threading.Lock()      # one shutdown at a time; a second caller waits for it
        self._ids = itertools.count(1)
        self._display_lock = None                  # the shared publication lock of the display ring (made at launch)
        self.recording_lock = None                 # the shared publication lock of the scan journal (made at launch)
        self._display = None                       # DisplayRingReader of the attached ring
        self._display_pending = None               # a reader waiting for the writer's "attached"
        self._display_guard = threading.Lock()
        self._reader_allocator = SharedBlockAllocator(session=f"g{next(_SESSIONS):x}", readers=0)
        self._receiver = BlobReceiver()
        self._outgoing = BlobSender(SharedBlockAllocator(session=f"o{next(_SESSIONS):x}", readers=1), "acq")
        self._sink_listeners: list = []
        self._status_listeners: list = []
        self.status: dict = {}                     # the newest ``status`` event of the acquisition process
        self.status_count = 0
        self._expired_at = 0.0
        self.descriptor: dict | None = None        # the camera descriptor of the last successful connect
        self.camera_state = "disconnected"
        self.display_notice: dict = {}             # the newest "display_ready" event
        self.display_notices = 0
        self.display_epochs: list = []             # every ring generation attached, oldest first
        self.display_error: str | None = None
        self.blobs_received = 0
        self.blobs_failed = 0
        self._pending: dict = {}                    # id -> [Event, reply or None]
        self._opening: set = set()                  # ids of the commands that may open the camera and have no reply yet
        self._ready = threading.Event()
        self._finished = threading.Event()          # the reader has ended
        self._closing = False
        self.state = "created"                      # created, starting, ready, closing, closed, dead
        self.dead_reason: str | None = None
        self.hello: dict = {}                       # the ready message's data
        self.last_heartbeat: dict = {}
        self.heartbeats = 0
        self._beat_at = 0.0
        self._late_warned = False
        self.exitcode: int | None = None

    # ── life ─────────────────────────────────────────────────

    @property
    def pid(self) -> int | None:
        """The child's process id (``None`` before :meth:`launch`)."""
        return self._process.pid if self._process is not None else None

    @property
    def alive(self) -> bool:
        """Started, not closing for good, and the process exists."""
        return self.state in ("starting", "ready", "closing") and self._process is not None and self._process.is_alive()

    @property
    def heartbeat_age_s(self) -> float:
        """Seconds since the last heartbeat (``inf`` before the first)."""
        return time.perf_counter() - self._beat_at if self._beat_at else float("inf")

    @property
    def heartbeat_limit_s(self) -> float:
        """The silence allowed now: ``heartbeat_timeout``, or ``OPEN_TIMEOUT_S`` while the camera is being opened."""
        return max(self.heartbeat_timeout, OPEN_TIMEOUT_S) if self._opening else self.heartbeat_timeout

    def add_listener(self, listener) -> None:
        """``listener(message)`` for every event (``heartbeat``, ``error``, ``bye``... not replies), on the reader thread."""
        self._listeners.append(listener)

    def add_sink_listener(self, listener) -> None:
        """``listener(name, args)`` for every forwarded engine callback (``"bin_applied", (2,)``; decoded packets for
        blobs), on the reader thread. Display frames are not delivered this way: pull them (:meth:`read_display`)."""
        self._sink_listeners.append(listener)

    def launch(self, timeout: float | None = None) -> "AcquisitionProcess":
        """Start the process and wait for its handshake.

        Raises:
            HostDied: it died or refused the protocol before saying ``ready``.
            TimeoutError: no ``ready`` within ``timeout`` (default ``start_timeout``); the child is terminated.
        """
        if self.state != "created":
            raise RuntimeError(f"already {self.state}")
        diagnostics.install("supervisor")           # a tool that supervises; nothing without HSI_LOG_DIR, or in the GUI
        try:        # a spec that cannot be pickled must fail HERE: a failure inside Process.start() leaves a half-built Popen
            from multiprocessing.reduction import ForkingPickler          # whose finalizer later closes a handle number
            ForkingPickler.dumps(self.spec)                               # that may by then belong to someone else
        except Exception as exc:
            self.state = "dead"
            self.dead_reason = f"could not start the process: {type(exc).__name__}: {exc}"
            raise
        self.state = "starting"
        cmd_recv, cmd_send = self._context.Pipe(duplex=False)
        evt_recv, evt_send = self._context.Pipe(duplex=False)
        self._display_lock = PublicationLock.shared(self._context)
        self.recording_lock = PublicationLock.shared(self._context)    # the scan journal's: shared with the child at spawn
        process = self._context.Process(target=run_host,
                                        args=(cmd_recv, evt_send, self.spec, self._display_lock, self.recording_lock),
                                        name=self.spec.name, daemon=True)
        overrides = self._environment if self._environment is not None else acquisition_environment()
        try:
            with child_environment(overrides):
                process.start()
        except BaseException as exc:                # e.g. a spec that cannot be pickled: nothing was started
            for end in (cmd_recv, cmd_send, evt_recv, evt_send):
                end.close()
            self.state = "dead"
            self.dead_reason = f"could not start the process: {type(exc).__name__}: {exc}"
            raise
        self._process = process
        cmd_recv.close()                            # the child's ends: closing ours is what makes EOF visible
        evt_send.close()
        self._commands = Channel(cmd_send, "commands", self._tap)
        self._events = Channel(evt_recv, "events", self._tap)
        self._reader = threading.Thread(target=self._pump, name="acquisition-process-reader", daemon=True)
        self._reader.start()
        if not self._ready.wait(self.start_timeout if timeout is None else timeout):
            if self.state == "dead":
                raise HostDied(self.dead_reason or "died while starting")
            self._declare_dead("no handshake within the start timeout", terminate=True)
            raise TimeoutError(self.dead_reason)
        if self.state == "dead":
            raise HostDied(self.dead_reason or "died while starting")
        return self

    def __enter__(self):
        return self.launch()

    def __exit__(self, *exc):
        self.shutdown()

    # ── commands ─────────────────────────────────────────────

    def send(self, type: str, **data) -> None:
        """A command with no reply."""
        self._require_alive()
        try:
            self._commands.send(Message(type, data))
        except ChannelClosed as exc:
            self._declare_dead(f"command pipe closed ({exc})")
            raise HostDied(self.dead_reason) from exc

    def call(self, type: str, timeout: float = CALL_TIMEOUT_S, **data) -> Message:
        """A command and its reply (``reply.data['ok']``). Not for the GUI thread's hot paths (it waits).

        Raises:
            HostDied: the process is gone or dies while waiting.
            TimeoutError: no reply in ``timeout`` seconds (the process is still considered alive).
        """
        self._require_alive()
        message_id = next(self._ids)
        slot = [threading.Event(), None]
        with self._lock:
            self._pending[message_id] = slot
            if ipc.opens_camera(type, data):        # until the reply, not until this call gives up waiting
                self._opening.add(message_id)
        try:
            try:
                self._commands.send(Message(type, data, id=message_id))
            except ChannelClosed as exc:
                self._declare_dead(f"command pipe closed ({exc})")
                raise HostDied(self.dead_reason) from exc
            if not slot[0].wait(timeout):
                raise TimeoutError(f"{type}: no reply within {timeout} s")
            if slot[1] is None:
                raise HostDied(self.dead_reason or "died while waiting")
            return slot[1]
        finally:
            with self._lock:
                self._pending.pop(message_id, None)

    def ping(self, timeout: float = CALL_TIMEOUT_S) -> float:
        """Round trip in seconds."""
        t0 = time.perf_counter()
        self.call(ipc.PING, timeout)
        return time.perf_counter() - t0

    def request(self, name: str, *args, wait: bool = False, timeout: float = CALL_TIMEOUT_S):
        """An engine call from the allow-list (``ipc.REQUESTS``): ``request("request_bin", 2)``.

        Without ``wait`` it is sent and forgotten (a refusal comes back as an ``error`` event); with ``wait`` the reply
        message is returned.
        """
        if wait:
            return self.call(ipc.REQUEST, timeout, name=name, args=list(args))
        self.send(ipc.REQUEST, name=name, args=list(args))
        return None

    def read_display(self) -> "object | None":
        """The newest display frame published since the last one returned (a :class:`~modules.acquisition.display_ring.RingFrame`
        with its own copy of the pixels), or ``None``. Call it from ONE thread at a time (the ring has a single reader: two concurrent readers would clear each
        other's pin); it never waits long (bounded lock waits)."""
        with self._display_guard:
            reader = self._display
        if reader is None:
            return None
        try:
            return reader.read()
        except GenerationMismatch:
            with self._display_guard:
                if self._display is reader:
                    self._display = None
            return None
        except WriterGone as exc:
            self.display_error = str(exc)
            return None

    @property
    def display_counters(self) -> dict:
        """The reader's counters (reads / torn / stale / lock timeouts) and the attached epoch."""
        with self._display_guard:
            reader = self._display
        return {} if reader is None else {"epoch": reader.epoch, **reader.counters()}

    def add_status_listener(self, listener) -> None:
        """``listener(status_dict)`` for every status event (reader thread)."""
        self._status_listeners.append(listener)

    def connect_camera(self, timeout: float = 30.0) -> dict:
        """Build and open the camera in the process; returns its descriptor (see ``camera_status``).

        Raises:
            RuntimeError: the camera could not be opened (the process's message is the text).
            HostDied: the process is gone.
        """
        reply = self.call(ipc.CONNECT, timeout)
        if not reply.data.get("ok", True):
            raise RuntimeError(str(reply.data.get("error", "the camera could not be opened")))
        self.descriptor = dict(reply.data["descriptor"])
        self.camera_state = str(reply.data.get("camera", "connected"))
        return self.descriptor

    def disconnect_camera(self, timeout: float = 30.0) -> None:
        """Stop the engine and close the camera in the process (the process stays up; ``connect_camera`` again to reuse)."""
        reply = self.call(ipc.DISCONNECT, timeout)
        if not reply.data.get("ok", True):
            raise RuntimeError(str(reply.data.get("error", "the camera was not disconnected")))
        self.descriptor = None
        self.camera_state = "disconnected"

    def camera_call(self, name: str, *args, timeout: float = CALL_TIMEOUT_S) -> Message:
        """One call from ``ipc.CAMERA_CALLS`` on the open camera; raises ``RuntimeError`` with the process's reason on refusal."""
        reply = self.call(ipc.CAMERA, timeout, name=name, args=list(args))
        if not reply.data.get("ok", True):
            raise RuntimeError(str(reply.data.get("error", f"{name} refused")))
        return reply

    def set_dark_reference(self, mean, hot=None, timeout: float = CALL_TIMEOUT_S) -> None:
        """Hand the process a dark mean (and hot-pixel map) through a blob; ``mean=None`` clears the reference."""
        if mean is None:
            self.camera_call("clear_dark_reference", timeout=timeout)
            return
        import numpy as np
        arrays = {"mean": np.ascontiguousarray(mean)}
        if hot is not None:
            arrays["hot"] = np.ascontiguousarray(hot)
        descriptor = self._outgoing.send("dark_reference", {}, arrays)
        try:
            reply = self.call(ipc.DARK_REFERENCE, timeout, blob=descriptor)
        except BaseException:
            self._outgoing.ack(descriptor["id"])
            raise
        if not reply.data.get("ok", True):
            raise RuntimeError(str(reply.data.get("error", "dark reference refused")))

    def send_blob(self, kind: str, meta: dict, arrays: dict) -> dict:
        """Put a payload in a shared block for the process to take (the descriptor goes in the command that uses it; the
        process answers ``blob_done``, or :meth:`ack_blob` releases it when the command could not be sent)."""
        return self._outgoing.send(kind, meta, arrays)

    def ack_blob(self, descriptor: dict) -> None:
        """Release a blob the process will never take."""
        self._outgoing.ack(int(descriptor["id"]))

    def start_engine(self, timeout: float = 30.0) -> Message:
        """``start``: create the camera and run the engine (the reply says it is going, not that frames flow)."""
        return self.call(ipc.START, timeout)

    def stop_engine(self, timeout: float = 15.0) -> Message:
        """``stop``: the reply comes when the engine has ended and the camera is closed."""
        return self.call(ipc.STOP, timeout)

    def _require_alive(self) -> None:
        if self.state == "dead":
            raise HostDied(self.dead_reason or "dead")
        if self.state not in ("ready", "closing"):
            raise RuntimeError(f"not running ({self.state})")

    # ── end ──────────────────────────────────────────────────

    def shutdown(self, timeout: float = 10.0) -> int | None:
        """Ask the process to end, wait for it (``timeout`` in all), terminate then kill it if it does not.

        Idempotent and safe from two threads (the second waits for the first). Returns the exit code
        (``state`` stays ``dead`` when the process had died before).
        """
        with self._shutdown_lock:
            return self._shutdown(timeout)

    def _shutdown(self, timeout: float) -> int | None:
        if self._process is None or self.state == "closed":
            return self.exitcode
        deadline = time.perf_counter() + timeout
        graceful = self.state == "ready"
        if graceful:
            self.state = "closing"
        self._closing = True
        if graceful and self._commands is not None:
            try:
                self.call(ipc.SHUTDOWN, timeout=max(0.1, deadline - time.perf_counter()))
            except (HostDied, TimeoutError, ChannelClosed, RuntimeError):
                pass
        self._process.join(max(0.0, deadline - time.perf_counter()) if graceful else 0.0)
        if self._process.is_alive():
            logger.warning("acquisition process did not end in %.1f s: terminating", timeout)
            diagnostics.ask_for_stacks(self._process.pid)
            self._process.terminate()
            self._process.join(3.0)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(3.0)
        self.exitcode = self._process.exitcode
        if graceful and self.exitcode not in (0, None):
            logger.error("acquisition process ended with exit code %s while shutting down", self.exitcode)
        self._closing = True
        self._finished.wait(3.0)
        self._release_display()
        for channel in (self._commands, self._events):
            if channel is not None:
                channel.close()
        if self.state != "dead":
            self.state = "closed"
        return self.exitcode

    def kill(self) -> None:
        """Test hook: kill the process the hard way (no goodbye). The watch notices."""
        if self._process is not None:
            self._process.kill()

    # ── reader and watch ─────────────────────────────────────

    def _declare_dead(self, reason: str, terminate: bool = False) -> None:
        with self._lock:
            if self.state in ("dead", "closed") or self._closing:
                return                              # already known, or an expected end (shutdown) and not a death
            self.state = "dead"
            self.dead_reason = reason
            pending = list(self._pending.values())
        logger.error("acquisition process: %s", reason)
        for slot in pending:                        # callers learn of it at once, not after the terminate below
            slot[0].set()
        self._ready.set()
        if terminate and self._process is not None and self._process.is_alive():
            beat = {key: self.last_heartbeat.get(key) for key in ("seq", "state", "frames", "uptime_s", "outbox")}
            logger.error("last heartbeat %.1f s ago: %s", self.heartbeat_age_s, beat)
            diagnostics.dump_threads(f"acquisition process: {reason}")      # this side's threads ...
            diagnostics.ask_for_stacks(self._process.pid)                   # ... and the hung child's, before it ends
            self._process.terminate()
            self._process.join(2.0)
            if self._process.is_alive():
                self._process.kill()
        for listener in list(self._listeners):
            try:
                listener(Message(ipc.ERROR, {"kind": "host_died", "message": reason, "fatal": True}))
            except Exception:
                logger.exception("listener failed")

    def _dispatch(self, message: Message) -> None:
        if message.type == ipc.REPLY:
            with self._lock:
                slot = self._pending.get(message.reply_to)
                if message.reply_to in self._opening:
                    self._beat_at = time.perf_counter()     # before the short limit is back: it was silent until now
                    self._opening.discard(message.reply_to)
            if slot is not None:
                slot[1] = message
                slot[0].set()
            return
        if message.type == ipc.READY:
            with self._lock:
                if self.state != "starting":
                    return                          # a late or duplicate hello changes nothing
                self.hello = dict(message.data)
                self._beat_at = time.perf_counter()
                self.state = "ready"
            self._ready.set()
        elif message.type == ipc.HEARTBEAT:
            self.last_heartbeat = dict(message.data)
            self.heartbeats += 1
            self._beat_at = time.perf_counter()
        elif message.type == ipc.STATUS:
            self.status = dict(message.data)
            self.status_count += 1
            self.camera_state = str(message.data.get("camera", self.camera_state))
            for listener in list(self._status_listeners):
                try:
                    listener(self.status)
                except Exception:
                    logger.exception("status listener failed")
        elif message.type == ipc.BLOB_DONE:
            self._outgoing.ack(int(message.data.get("id", 0)))
        elif message.type == ipc.DISPLAY_RING:
            self._on_display_ring(message.data)
        elif message.type == ipc.DISPLAY_ATTACHED:
            self._on_display_attached(message.data)
        elif message.type == ipc.DISPLAY_READY:
            self.display_notice = dict(message.data)
            self.display_notices += 1
        elif message.type == ipc.BLOB:
            self._on_blob(message.data.get("blob", {}))
        elif message.type == ipc.SINK:
            self._on_sink(message.data)
        for listener in list(self._listeners):
            try:
                listener(message)
            except Exception:
                logger.exception("listener failed")

    # ── 2B.2: display ring, blobs, forwarded callbacks (reader thread) ────

    def _on_display_ring(self, data: dict) -> None:
        """A ring was announced (a new generation): attach it read-only, make our state block, tell the writer."""
        try:
            epoch = int(data["epoch"])
            ring_block = attach_block(BlockHandle.decode(str(data["handle"])))
        except Exception as exc:                  # the name is gone: a newer ring replaced it before we got here
            logger.warning("display ring not attachable (%s: %s)", type(exc).__name__, exc)
            return
        state_block = None
        try:
            state_block = create_reader_state(self._reader_allocator, epoch)
            reader = DisplayRingReader(ring_block, state_block, self._display_lock, epoch)
        except Exception as exc:
            logger.error("display ring unusable: %s", exc)
            ring_block.release()
            if state_block is not None:
                state_block.unlink()
                state_block.release()
            return
        with self._display_guard:
            stale, self._display_pending = self._display_pending, reader
        if stale is not None:
            stale.close()
        try:
            self._commands.send(Message(ipc.DISPLAY_ATTACH, {"epoch": epoch, "state": state_block.handle.encode()}))
        except ChannelClosed:
            pass

    def _on_display_attached(self, data: dict) -> None:
        """The writer saw our state block: from now on frames of this generation may be read."""
        epoch = int(data.get("epoch", 0))
        with self._display_guard:
            reader = self._display_pending
            if reader is None or reader.epoch != epoch:
                return                            # an answer for a ring that has been replaced since
            self._display_pending = None
            old, self._display = self._display, reader
            self.display_epochs.append(epoch)
        reader.state_block.unlink()               # the writer holds its mapping: the name can go
        if old is not None:
            old.close()

    def _on_blob(self, descriptor: dict) -> None:
        """Take a blob's payload out of its block (a copy), acknowledge it, hand the packet to the listeners."""
        name = None
        try:
            meta, arrays = self._receiver.take(descriptor)
            name, args = sink_codec.decode_blob(descriptor["kind"], meta, arrays)
        except Exception as exc:                  # whatever is wrong with the payload: count it, go on
            self.blobs_failed += 1
            logger.error("blob %s unreadable: %s: %s", descriptor.get("kind"), type(exc).__name__, exc)
            name = None
        finally:
            try:                                  # acknowledged either way: the sender must not keep the block
                self._commands.send(Message(ipc.BLOB_ACK, {"id": int(descriptor.get("id", 0))}))
            except (ChannelClosed, ProtocolError, TypeError, ValueError):
                pass
        if name is not None:
            self.blobs_received += 1
            self._notify_sink(name, args)

    def _on_sink(self, data: dict) -> None:
        name = str(data.get("name"))
        try:
            args = sink_codec.decode_sink(name, list(data.get("args", [])))
        except Exception as exc:
            logger.error("sink event %s unreadable: %s", name, exc)
            return
        self._notify_sink(name, args)

    def _notify_sink(self, name: str, args: tuple) -> None:
        for listener in list(self._sink_listeners):
            try:
                listener(name, args)
            except Exception:
                logger.exception("sink listener failed")

    def _release_display(self) -> None:
        with self._display_guard:
            readers = [r for r in (self._display, self._display_pending) if r is not None]
            self._display = self._display_pending = None
        for reader in readers:
            reader.state_block.unlink()
            reader.close()
        self._reader_allocator.unlink_all()
        self._outgoing.close()
        self._outgoing.allocator.unlink_all()

    def _pump(self) -> None:
        try:
            passed = time.perf_counter()
            while True:
                lag, passed = time.perf_counter() - passed, time.perf_counter()     # this side stalled, if long
                try:
                    if self._events.poll(0.1):
                        try:
                            self._dispatch(self._events.recv())
                        except (ChannelClosed, ProtocolError):
                            raise
                        except Exception:        # a handler's bug must not end the thread that also watches the heartbeat
                            logger.exception("event handler failed")
                except ChannelClosed:
                    if self._closing:
                        return
                    code = self._wait_exit()
                    self._declare_dead(f"the process ended unexpectedly (exit code {code})")
                    return
                except ProtocolError as exc:
                    logger.error("bad event: %s", exc)
                    if self.state == "starting":    # most likely a child that speaks another protocol version
                        self._declare_dead(f"handshake refused: {exc}", terminate=True)
                        return
                now = time.perf_counter()
                if now - self._expired_at > 1.0:
                    self._expired_at = now
                    self._outgoing.expire()
                if self._closing and not self._process.is_alive():
                    return
                if self.state in ("dead", "closed"):
                    return
                if not self._process.is_alive():
                    code = self._wait_exit()
                    if not self._closing:
                        self._declare_dead(f"the process ended unexpectedly (exit code {code})")
                    return
                if self.state == "ready" and not self._closing:
                    late = self.heartbeat_age_s > self.heartbeat_limit_s / 2
                    if late and not self._late_warned:
                        logger.warning("no heartbeat from the acquisition process for %.1f s", self.heartbeat_age_s)
                    self._late_warned = late
                if (self.state == "ready" and not self._closing
                        and self.heartbeat_age_s > self.heartbeat_limit_s):
                    try:                        # which side stalled: unread events mean this one was behind
                        unread = self._events.poll(0)
                    except (ChannelClosed, OSError):
                        unread = None
                    logger.error("heartbeat overdue: unread events waiting %s, this reader's last pass took %.1f s", unread, lag)
                    self._declare_dead(f"no heartbeat for {self.heartbeat_age_s:.1f} s", terminate=True)
                    return
        finally:
            with self._lock:                        # whatever ended the reader, nobody keeps waiting for a reply
                pending = list(self._pending.values())
            for slot in pending:
                slot[0].set()
            self._ready.set()
            self._finished.set()

    def _wait_exit(self) -> int | None:
        self._process.join(1.0)
        return self._process.exitcode


__all__ = ["AcquisitionProcess", "CALL_TIMEOUT_S", "HEARTBEAT_TIMEOUT_S", "HostDied", "START_TIMEOUT_S"]
