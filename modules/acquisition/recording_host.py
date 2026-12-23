"""The recording, as the acquisition process serves it (Phase 2B.4).

In process mode the frames of a scan are written by the acquisition process into shared memory it creates, and the GUI
process reads them through a :class:`~modules.acquisition.scan_journal.RecordingReader`. :class:`RecordingHost` is the
acquisition side of that, driven by the commands of :mod:`modules.acquisition.ipc`:

``rec_prepare``   reserve the storage of a *storage plan* on a worker thread (progress / ready / failed / cancelled events);
                  when it is ready the **manifest** (journal and block handles, as a ``recording_manifest`` JSON blob) and a
                  ``rec_ready`` event go to the GUI, and the storage is handed to the engine's recorder
``rec_ack``       the GUI attached the first n blocks of each stream: their names are removed (``unlink_on_ack``)
``rec_arm``       arm the recording (factors arrive as a blob); the reply says whether the prepared storage is the one used
``rec_take``      disarm, trim to the motion window and seal the journal; the reply says which rows were kept, a
                  ``recording_report`` blob carries the scan's memory / line-rate figures, and the final manifest says
                  which blocks the frames may be in
``rec_release``   drop storage that was prepared and never armed
``rec_cancel``    stop a preparation that is running

While a recording runs the grower adds blocks; every change is announced with a new manifest (at most every 0.25 s).

Also here: the *raw tap* of a saturation measurement (the engine copies the next raw frames; they come back as one blob).

Threading:
    Command handlers run on the host's command loop; ``prepare`` works on its own thread; :meth:`poll` is called by the
    loop between commands. Nothing here blocks the loop for more than a short lock.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time

import numpy as np

from . import frame_store as fs
from . import ipc
from . import scan_journal as sj
from .blob_pool import BlobError
from .ipc import Message
from .recording_wire import plan_from_dict
from .shared_blocks import BlockHandle, SharedBlockAllocator

logger = logging.getLogger(__name__)

ANNOUNCE_INTERVAL_S = 0.25
FINAL_ACK_GRACE_S = 30.0        # a taken scan's names are removed this long after its final manifest even if no final ack came
CAP = 300                      # longest text in a reply (a message is 4096 bytes at most)


class _Beating:
    """Keep the heartbeat going while the command loop does something slow (closing multi-GB storage: munlock/munmap and
    the grower's join). Without it the supervisor would take a long close for a hung process and kill it."""

    def __init__(self, host):
        self.host = host
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        interval = max(0.05, float(getattr(self.host.spec, "heartbeat_interval_s", 0.5)))

        def run():
            while not self._stop.wait(interval):
                try:
                    self.host._heartbeat()
                except Exception:                                 # a beat is a courtesy: never let it end the work
                    logger.debug("heartbeat during a slow close failed", exc_info=True)
        self._thread = threading.Thread(target=run, name="recording-beat", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)
TAP_MAX_FRAMES = 64


def _lenient(value):
    """``json.dumps`` default: numpy numbers become Python numbers, anything else its text."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return str(value)


class _Preparation:
    def __init__(self, seq: int, plan, allocator: SharedBlockAllocator):
        self.seq = seq
        self.plan = plan
        self.allocator = allocator
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None


class RecordingHost:
    """The acquisition-process side of a process-mode recording (see the module docstring).

    Args:
        host: The :class:`~modules.acquisition.host.AcquisitionHost` (its ``emit``, ``reply``, ``engine`` and blob sender).
        lock: The :class:`~modules.acquisition.journal.PublicationLock` shared with the GUI (made before the spawn).
    """

    def __init__(self, host, lock):
        self.host = host
        self.lock = lock
        self._guard = threading.Lock()
        self._prep: _Preparation | None = None
        self._active: dict = {}                 # seq -> allocator, until every name was acknowledged or the end
        self._storage = None                    # the PreparedStorage handed to the recorder, until it is taken
        self._seq = 0                           # the scan the storage belongs to
        self._manifests: dict = {}              # seq -> the newest manifest sent (the blocks the GUI may ask to acknowledge)
        self._announced = (0, 0)
        self._announced_at = 0.0
        self._tap = None                        # (id, RawTap)
        self._stop_sent = None                  # (seq, reason) of the last rec_stopped event
        self._finals: dict = {}                 # seq -> when its final manifest was sent (the final ack removes it)
        self.stats = {"prepared": 0, "failed": 0, "cancelled": 0, "taken": 0, "manifests": 0, "taps": 0}

    # ── helpers ──────────────────────────────────────────────────────────────

    def counters(self) -> dict:
        """Small numbers for the heartbeat: scans whose names are still held here, and the names themselves."""
        with self._guard:
            allocators = list(self._active.values())
        pending = 0
        for allocator in allocators:
            try:
                pending += len(allocator.pending_unlink())
            except Exception:                       # a counter must never break a heartbeat
                pass
        return {"active": len(allocators), "pending": pending, "manifests": self.stats["manifests"],
                "taken": self.stats["taken"]}

    def _purge(self, keep: int | None = None) -> None:
        """Remove the names of scans that were taken but never got their final ack (and any other stale allocator)."""
        with self._guard:
            stale = [(seq, a) for seq, a in self._active.items()
                     if seq != keep and not (self._storage is not None and seq == self._seq)
                     and (self._prep is None or self._prep.seq != seq)]
            for seq, _ in stale:
                self._active.pop(seq, None)
                self._manifests.pop(seq, None)
                self._finals.pop(seq, None)
        for seq, allocator in stale:
            logger.info("recording %d: names left without a final acknowledge were removed", seq)
            allocator.unlink_all()

    @property
    def engine(self):
        return self.host._engine

    def _json(self, what: str, data: dict, **meta) -> bool:
        """Send ``data`` (plain, any size) as a JSON blob the GUI process picks up as ``json`` (kind ``what``)."""
        data = json.loads(json.dumps(data, default=_lenient))          # numpy numbers and odd values made plain
        return self.host.send_blob("json", {"what": what, "data": data, **meta})

    def _announce(self, seq: int, storage, final: dict | None = None) -> None:
        manifest = dict(final if final is not None else storage.manifest(), seq=seq)
        with self._guard:
            self._manifests[seq] = manifest
        self._announced = (len((manifest.get("record") or {}).get("blocks", ())), len((manifest.get("raw") or {}).get("blocks", ())))
        self._announced_at = time.perf_counter()
        self.stats["manifests"] += 1
        self._json("recording_manifest", manifest, seq=seq, final=final is not None)

    # ── prepare ──────────────────────────────────────────────────────────────

    def prepare(self, message: Message) -> None:
        """``rec_prepare {seq, plan}``: reserve the storage on a worker thread."""
        host = self.host
        try:
            seq = int(message.data["seq"])
            plan = plan_from_dict(message.data["plan"])
        except (KeyError, TypeError, ValueError) as exc:
            host.reply(message, ok=False, error=f"bad storage plan: {exc}"[:300])
            return
        if self.engine is None:
            host.reply(message, ok=False, error="no camera is connected")
            return
        with self._guard:
            busy = self._prep is not None
        if busy:
            host.reply(message, ok=False, error="a recording is already being prepared")
            return
        with _Beating(host):
            self._discard_unarmed()
        self._purge(keep=seq)
        allocator = SharedBlockAllocator(session=f"r{os.getpid():x}s{seq}", readers=1)
        prep = _Preparation(seq, plan, allocator)
        prep.thread = threading.Thread(target=self._prepare, args=(prep,), name="recording-prepare", daemon=True)
        with self._guard:
            self._prep = prep
            self._active[seq] = allocator
        prep.thread.start()
        host.reply(message)

    def _prepare(self, prep: _Preparation) -> None:
        host = self.host

        def progress(done, total):
            host.emit(Message(ipc.REC_PROGRESS, {"seq": prep.seq, "done": int(done), "total": int(total)}), key="rec_progress")

        storage = None
        try:
            storage = fs.prepare_storage(prep.plan, cancel=prep.cancel, progress=progress, allocator=prep.allocator,
                                         journal=sj.JournalConfig(lock=self.lock))
            if prep.cancel.is_set():
                raise fs.PreparationCancelled()
            engine = self.engine
            if engine is None:
                raise fs.StorageError("the camera was disconnected while the memory was prepared")
            with self._guard:
                self._storage, self._seq = storage, prep.seq
            self._announce(prep.seq, storage)
            engine.prepare_recording(storage)
            self.stats["prepared"] += 1
            record, raw = storage.record, storage.raw
            reserved = {"record": int(record.reserved_bytes), "raw": 0 if raw is None else int(raw.reserved_bytes)}
            host.emit(Message(ipc.REC_READY, {
                "seq": prep.seq, "describe": storage.describe()[:1500], "reserved": reserved,
                "lock_status": storage.locks.status(sum(reserved.values()))[:300],
                "lock_failures": [str(f)[:200] for f in list(storage.locks.failures)[:4]],
                "prepare_ms": round(float(storage.prepare_ms), 1)}), force=True)
        except fs.PreparationCancelled:
            self.stats["cancelled"] += 1
            self._drop(prep.seq, storage)
            host.emit(Message(ipc.REC_CANCELLED, {"seq": prep.seq}), force=True)
        except BaseException as exc:                       # reported, never raised: this is a thread
            logger.exception("recording storage could not be prepared")
            self.stats["failed"] += 1
            self._drop(prep.seq, storage)
            host.emit(Message(ipc.REC_FAILED, {"seq": prep.seq, "error": f"{type(exc).__name__}: {exc}"[:500]}), force=True)
        finally:
            with self._guard:
                if self._prep is prep:
                    self._prep = None

    def _drop(self, seq: int, storage) -> None:
        """Let go of storage that will not be used, and every name it still has."""
        with self._guard:
            if self._storage is storage and storage is not None:
                self._storage = None
            allocator = self._active.pop(seq, None)
            self._manifests.pop(seq, None)
        if storage is not None:
            try:
                engine = self.engine
                if engine is not None:
                    engine.prepare_recording(None)
                storage.close()
            except Exception:
                logger.exception("closing unused recording storage failed")
        if allocator is not None:
            allocator.unlink_all()

    def _discard_unarmed(self) -> None:
        """Storage prepared for an earlier scan that was never armed or taken: close it."""
        engine = self.engine
        with self._guard:
            storage, seq = self._storage, self._seq
        if storage is not None and not (engine is not None and engine.recorder.enabled):
            self._drop(seq, storage)

    def cancel(self, message: Message) -> None:
        """``rec_cancel {seq}``: stop a running preparation."""
        with self._guard:
            prep = self._prep
        if prep is not None and prep.seq == int(message.data.get("seq", -1)):
            prep.cancel.set()
        self.host.reply(message)

    def release(self, message: Message) -> None:
        """``rec_release {seq}``: storage that was prepared for scan ``seq`` and never armed is closed. A release that
        names another scan (a late one for a superseded preparation) changes nothing."""
        wanted = message.data.get("seq")
        wanted = None if wanted is None else int(wanted)
        with self._guard:
            prep = self._prep
            storage, seq = self._storage, self._seq
        if prep is not None and (wanted is None or wanted == prep.seq):
            prep.cancel.set()
        engine = self.engine
        armed = engine is not None and engine.recorder.enabled
        if storage is not None and not armed and (wanted is None or wanted == seq):
            with _Beating(self.host):
                self._drop(seq, storage)
        self.host.reply(message)

    # ── acknowledge ──────────────────────────────────────────────────────────

    def ack(self, message: Message) -> None:
        """``rec_ack {seq, record, raw, journal}``: the GUI attached the first n blocks; remove their names."""
        data = message.data
        seq = int(data.get("seq", -1))
        with self._guard:
            allocator = self._active.get(seq)
            manifest = self._manifests.get(seq)
        if allocator is None or manifest is None:
            self.host.reply(message)                 # already let go: nothing is left to acknowledge
            return
        handles = []
        if data.get("journal") and manifest.get("journal"):
            handles.append(BlockHandle.decode(manifest["journal"]))
        for stream in ("record", "raw"):
            entry = manifest.get(stream)
            if entry:
                handles += [BlockHandle.decode(t) for t in entry["blocks"][:int(data.get(stream, 0))] if t]
        try:
            allocator.acknowledge(handles, "gui")
        except KeyError as exc:
            self.host.reply(message, ok=False, error=str(exc)[:300])
            return
        if data.get("final"):                        # the scan is over and the GUI holds every block: nothing else needs a name
            with self._guard:
                self._active.pop(seq, None)
                self._manifests.pop(seq, None)
                self._finals.pop(seq, None)
            allocator.unlink_all()
        self.host.reply(message)

    # ── arm / take ───────────────────────────────────────────────────────────

    def arm(self, message: Message) -> None:
        """``rec_arm {active, start_ns, factors}``: arm (or disarm) the recording."""
        host, engine = self.host, self.engine
        descriptor = message.data.get("factors")
        factors = None
        try:
            if isinstance(descriptor, dict):
                try:
                    _, arrays = host._receiver.take(descriptor)
                    factors = arrays["factors"]
                finally:
                    host.emit(Message(ipc.BLOB_DONE, {"id": int(descriptor.get("id", 0))}), force=True)
        except (BlobError, KeyError, TypeError, ValueError) as exc:
            host.reply(message, ok=False, error=f"factors unreadable: {exc}"[:300])
            return
        if engine is None:
            host.reply(message, ok=False, error="no camera is connected")
            return
        active = bool(message.data.get("active", True))
        start_ns = message.data.get("start_ns")
        if not active:
            engine.set_recording(False)
            host.reply(message)
            return
        engine.set_recording(True, start_ns=None if start_ns is None else int(start_ns), factors=factors)
        if not engine.recorder.preallocated:
            engine.set_recording(False)
            engine.prepare_recording(None)
            host.reply(message, ok=False, error="the prepared frame storage does not fit this recording "
                                                "(process mode records into shared storage only)")
            return
        host.reply(message)

    def take(self, message: Message) -> None:
        """``rec_take {start_ns, end_ns, reference_ns}``: disarm, trim, seal; see the module docstring for the answer."""
        host, engine = self.host, self.engine
        if engine is None:
            host.reply(message, ok=False, error="no camera is connected")
            return
        data = message.data

        def opt(name):
            value = data.get(name)
            return None if value is None else int(value)

        with self._guard:
            seq, before = self._seq, self._storage
        try:                                                # the manifest as it is now, should the final one be missing
            fallback = None if before is None or before.closed else before.manifest()
        except Exception:
            fallback = None
        with _Beating(host):                                # closing the storage can take seconds on a big scan
            frames = engine.take_recorded_frames(opt("start_ns"), opt("end_ns"), opt("reference_ns"))
        kept_count = len(frames)
        del frames
        for taker in (engine.take_recorded_saturation, engine.take_recorded_raw_counts):
            taker()                                         # the journal carries these rows; drop the lists
        raw_count = len(engine.take_recorded_raw())
        recorder = engine.recorder
        manifest = recorder.last_manifest
        if manifest is None and fallback is not None and fallback.get("journal") and recorder.last_rows:
            manifest = fallback                              # the grower did not end cleanly: the GUI still gets every block known
            logger.warning("recording %d: no final manifest; the last announced blocks are handed over", seq)
        report = dict(engine.memory_report())
        line_rate = dict(engine.line_rate_info() or {})
        saturation_scan = dict(engine.saturation_scan_info() or {})
        with self._guard:
            storage, self._storage = self._storage, None
        self.stats["taken"] += 1
        if manifest is not None:
            with self._guard:
                self._finals[seq] = time.perf_counter()
            self._announce(seq, None, final=manifest)
        else:                                               # nothing was armed: the prepared storage is closed, drop its names
            with self._guard:
                allocator = self._active.pop(seq, None)
                self._manifests.pop(seq, None)
            if allocator is not None:
                allocator.unlink_all()
        self._json("recording_report", {"memory": report, "line_rate": line_rate, "saturation_scan": saturation_scan}, seq=seq)
        host.reply(message, seq=seq, rows=[list(r) for r in recorder.last_rows[:100]], runs=len(recorder.last_rows),
                   kept=int(kept_count), raw=int(raw_count), trim=[int(v) for v in recorder.last_trim],
                   stamps=[None if v is None else int(v) for v in recorder.last_stamps],
                   stop_reason=None if recorder.stop_reason is None else str(recorder.stop_reason)[:CAP],
                   factor_error=None if recorder.factor_error is None else str(recorder.factor_error)[:CAP],
                   journal=bool(manifest is not None))
        del storage

    # ── growth, raw tap (polled by the host loop) ────────────────────────────

    def poll(self) -> None:
        """Announce blocks the grower added; hand over a finished raw tap."""
        with self._guard:
            storage, seq = self._storage, self._seq
        if storage is not None and not storage.closed and time.perf_counter() - self._announced_at >= ANNOUNCE_INTERVAL_S:
            blocks = (len(storage.record._blocks), 0 if storage.raw is None else len(storage.raw._blocks))
            if blocks != self._announced:
                self._announce(seq, storage)
        if self._finals:
            now = time.perf_counter()
            with self._guard:
                late = [s for s, t in self._finals.items() if now - t > FINAL_ACK_GRACE_S]
            for old in late:
                with self._guard:
                    allocator = self._active.pop(old, None)
                    self._manifests.pop(old, None)
                    self._finals.pop(old, None)
                if allocator is not None:
                    logger.warning("recording %d: no final acknowledge in %.0f s; its names were removed", old, FINAL_ACK_GRACE_S)
                    allocator.unlink_all()
        tap = self._tap
        if tap is not None and tap[1].done.is_set():
            self._send_tap(*tap)
        engine = self.engine
        reason = engine.recording_stop_reason() if engine is not None and engine.recorder.enabled else None
        if reason and self._stop_sent != (seq, reason):          # the storage is full: the GUI stops the scan
            self._stop_sent = (seq, reason)
            self.host.emit(Message(ipc.REC_STOPPED, {"seq": seq, "reason": str(reason)[:300]}), force=True)

    def start_tap(self, message: Message) -> None:
        """``raw_tap {id, count, target, skip}``: the engine copies the next raw frames read with ``target``."""
        host, engine = self.host, self.engine
        data = message.data
        try:
            tap_id, count, skip = int(data["id"]), int(data["count"]), int(data.get("skip", 0))
            target = data.get("target")
            target = None if target is None else (int(target[0]), float(target[1]), float(target[2]))
            if not 1 <= count <= TAP_MAX_FRAMES:
                raise ValueError(f"count must be 1..{TAP_MAX_FRAMES}")
        except (KeyError, TypeError, ValueError) as exc:
            host.reply(message, ok=False, error=f"bad raw tap: {exc}"[:300])
            return
        if engine is None:
            host.reply(message, ok=False, error="no camera is connected")
            return
        old, self._tap = self._tap, None
        if old is not None:
            engine.stop_raw_tap(old[1])
        self._tap = (tap_id, engine.start_raw_tap(count, target=target, skip=skip))
        self.stats["taps"] += 1
        host.reply(message)

    def stop_tap(self, message: Message) -> None:
        """``raw_tap_stop {id}``: stop the tap and hand over the frames it has (a tap that ended is already sent)."""
        tap = self._tap
        if tap is not None and tap[0] == int(message.data.get("id", -1)):
            self.engine.stop_raw_tap(tap[1])
            self._send_tap(*tap)
        self.host.reply(message)

    def _send_tap(self, tap_id: int, tap) -> None:
        self._tap = None
        frames = tap.wait(0.0)
        arrays = {"frames": np.stack(frames)} if frames else {}
        self.host.send_blob("raw_tap", {"id": int(tap_id), "frames": len(frames)}, arrays)

    # ── end ──────────────────────────────────────────────────────────────────

    def close(self) -> None:
        """At the process's end: cancel a preparation, let go of storage never taken, remove every name left."""
        with self._guard:
            prep = self._prep
        if prep is not None:
            prep.cancel.set()
            if prep.thread is not None:
                prep.thread.join(5.0)
        with self._guard:
            storage, seq = self._storage, self._seq
            self._storage = None
            allocators = list(self._active.values())
            self._active = {}
        engine = self.engine
        if engine is not None and self._tap is not None:
            engine.stop_raw_tap(self._tap[1])
        if storage is not None:
            try:
                storage.close()
            except Exception:
                logger.exception("closing recording storage failed")
        for allocator in allocators:
            allocator.unlink_all()


__all__ = ["RecordingHost"]
