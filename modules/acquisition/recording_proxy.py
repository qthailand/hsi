"""The GUI process's side of a process-mode recording (Phase 2B.4).

The acquisition process records into shared memory it created; this module reads it. :class:`RecordingClient` is what
:class:`~modules.acquisition.proxy.AcquisitionProxy` delegates its recording methods to, so the Scan controller calls the
same names in thread and in process mode:

======================================  ============================================================================
``ScanController`` calls                what happens here
======================================  ============================================================================
``MemoryPreparation(plan)``             :meth:`RecordingClient.preparation` - the plan goes to the process as plain data;
                                        its ``progress`` / ``ready`` / ``failed`` / ``cancelled`` signals are the same
``prepare_recording(storage)``          the storage is already with the recorder in the process (``None`` releases it)
``set_recording(True, ...)``            ``rec_arm`` (factors as a blob)
``live_recorded_frames()``              a list that grows with the rows the journal has published
``recorded_count()``                    rows readable now
``take_recorded_frames(window...)``     ``rec_take``: the process disarms, trims and seals; the frames are the *views* of
                                        the kept rows (nothing is copied), in a list like thread mode's
``take_recorded_saturation()`` ...      read from the journal rows, index for index with the frames
``take_recorded_raw()``                 the raw slots of those rows
======================================  ============================================================================

**Ownership and lifetime.** The process creates and unlinks the blocks; this side attaches them read-only
(:meth:`~modules.acquisition.scan_journal.RecordingReader.attach`), acknowledges (``rec_ack``: the creator then removes the
names), and holds a mapping for as long as any view of a frame exists - exactly the rule of thread mode (Discard, Start, F6
and a finished save let go of their lists; then the mapping, and with it the RAM, goes). :class:`HeldBytes` counts what
those mappings keep, so the next scan's capacity check can count the last scan's frames as coming back.

**When the process dies** the mappings stay readable: every row the journal published is a complete frame. A scan that
loses its process is taken as incomplete (:attr:`RecordingClient.stop_reason`) with the rows it has.

Threading:
    ``on_event`` / ``on_json`` / ``on_tap`` run on the process supervisor's reader thread; everything else on the GUI
    thread. A reader's ``update`` only appends to lists the GUI thread reads.
"""
from __future__ import annotations

import itertools
import logging
import threading
import time

import numpy as np
from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from . import ipc
from . import scan_journal as sj
from .engine import RawTap  # noqa: F401  (the type of what the tap stands in for)
from .host_process import HostDied
from .recording_wire import plan_to_dict

logger = logging.getLogger(__name__)

TAKE_TIMEOUT_S = 30.0
ARM_TIMEOUT_S = 10.0


class HeldBytes:
    """Bytes of shared memory this process keeps mapped, by kind (``record`` / ``raw`` / ``journal``)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._bytes: dict = {}

    def ledger(self, kind, nbytes):
        """A mapping of ``nbytes`` was made: count it; returns the function to call when it is gone."""
        kind = str(kind or "other")
        with self._lock:
            self._bytes[kind] = self._bytes.get(kind, 0) + int(nbytes)

        def gone():
            with self._lock:
                self._bytes[kind] = self._bytes.get(kind, 0) - int(nbytes)
        return gone

    def get(self, kind: str | None = None) -> int:
        with self._lock:
            return sum(self._bytes.values()) if kind is None else int(self._bytes.get(kind, 0))


# ══════════════════════════════════════════════════════════════
#  The storage as the controller sees it
# ══════════════════════════════════════════════════════════════

class _Part:
    def __init__(self, reserved_bytes: int):
        self.reserved_bytes = int(reserved_bytes)


class _Locks:
    def __init__(self, status: str, failures):
        self._status = status
        self.failures = list(failures)

    def status(self, reserved=None) -> str:
        return self._status


class RemoteStorage:
    """What ``MemoryPreparation.ready`` hands the controller in process mode: the read surface of a
    ``frame_store.PreparedStorage`` (``describe``, ``record`` / ``raw`` ``.reserved_bytes``, ``locks``) and ``close``."""

    def __init__(self, client: "RecordingClient", seq: int, info: dict):
        self._client = client
        self.seq = seq
        reserved = info.get("reserved", {})
        self.record = _Part(reserved.get("record", 0))
        self.raw = _Part(reserved["raw"]) if reserved.get("raw") else None
        self.locks = _Locks(str(info.get("lock_status", "")), info.get("lock_failures", ()))
        self._describe = str(info.get("describe", ""))
        self.closed = False

    def describe(self) -> str:
        return self._describe

    def close(self) -> dict:
        """Let the prepared memory go (the scan did not start): the process closes the storage."""
        if not self.closed:
            self.closed = True
            self._client.release(self.seq)
        return {}


class ProcessMemoryPreparation(QObject):
    """:class:`~modules.acquisition.thread.MemoryPreparation` for a recording the acquisition process prepares.

    Signals: ``progress(done, total)``, ``ready(storage)``, ``failed(message)``, ``cancelled()`` - queued to the GUI thread.
    """

    progress = pyqtSignal(object, object)
    ready = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, client: "RecordingClient", plan, parent=None):
        super().__init__(parent)
        self.client = client
        self.plan = plan
        self.seq = 0
        self.done = False

    def start(self) -> None:
        """Send the plan; a refusal is reported through ``failed`` (queued, never from inside this call)."""
        try:
            self.seq = self.client.begin(self)
        except Exception as exc:                                      # no process, a busy one, a bad plan
            message = str(exc) or type(exc).__name__
            QTimer.singleShot(0, lambda: self._finish(lambda: self.failed.emit(message)))

    def cancel(self) -> None:
        """Stop the preparation (``cancelled`` follows, unless it had finished)."""
        self.client.cancel(self.seq)

    def wait(self, timeout: float = 2.0) -> bool:
        """Wait (without the event loop) until the process answered the cancel; True when the preparation has ended."""
        end = time.monotonic() + max(0.0, float(timeout))
        while not self.done and time.monotonic() < end:
            time.sleep(0.01)
        return self.done

    def _finish(self, emit) -> None:
        if not self.done:
            self.done = True
            emit()


# ══════════════════════════════════════════════════════════════
#  One scan
# ══════════════════════════════════════════════════════════════

class RecordedScan:
    """The GUI-side state of one scan: its reader, the views handed out and what the process reported."""

    def __init__(self, seq: int, prep=None):
        self.seq = seq
        self.prep = prep
        self.manifest: dict | None = None
        self.reader: sj.RecordingReader | None = None
        self.acked = (0, 0)
        self.ready_info: dict | None = None
        self.live: list = []
        self.views: dict = {}              # row -> the frame view handed out (one object per row: lists share them)
        self.report: dict = {}
        self.summary: dict = {}
        self.rows: list = []
        self.total_rows = 0
        self.stop_reason: str | None = None
        self.armed = False
        self.missing = 0
        self.pid = None                    # the acquisition process this scan was prepared by
        self.lock = threading.Lock()

    def view(self, row: int):
        frame = self.views.get(row)
        if frame is None:
            frame = self.reader.frame(row)
            if frame is None:
                self.missing += 1
                return None
            self.views[row] = frame
        return frame


class _Recorder:
    """The parts of ``ScanRecorder`` the controller reads after a scan (``last_trim`` ...), from the process's answer."""

    def __init__(self):
        self.last_trim = (0, 0)
        self.factor_error = None
        self.stop_reason = None
        self.last_stamps = (None, None, 0, 0)
        self.enabled = False

    def update(self, summary: dict) -> None:
        self.last_trim = tuple(summary.get("trim", (0, 0)))
        self.factor_error = summary.get("factor_error")
        self.stop_reason = summary.get("stop_reason")
        self.last_stamps = tuple(summary.get("stamps", (None, None, 0, 0)))


class RemoteRawTap:
    """:class:`~modules.acquisition.saturation_measure.RawTap`'s caller side: frames copied by the process's engine."""

    def __init__(self, client: "RecordingClient", tap_id: int, count: int):
        self._client = client
        self.id = tap_id
        self.count = count
        self.frames: list = []
        self.done = threading.Event()

    def wait(self, timeout_s: float) -> list:
        """The frames collected within ``timeout_s`` (fewer when it ran out: the process hands over what it has)."""
        if not self.done.wait(max(0.0, float(timeout_s))):
            self._client.stop_tap(self)
            self.done.wait(3.0)
        return list(self.frames)


# ══════════════════════════════════════════════════════════════
#  The client
# ══════════════════════════════════════════════════════════════

class RecordingClient:
    """See the module docstring.

    Args:
        proxy: The owning :class:`~modules.acquisition.proxy.AcquisitionProxy` (its ``process`` is the live supervisor and
            ``error`` its signal).
    """

    def __init__(self, proxy):
        self._proxy = proxy
        self._seqs = itertools.count(1)
        self._scans: dict = {}
        self._current: RecordedScan | None = None      # prepared / armed
        self._last: RecordedScan | None = None         # taken, until its raw frames are taken too
        self._taps: dict = {}
        self._tap_ids = itertools.count(1)
        self.held = HeldBytes()
        self.recorder = _Recorder()
        self.report: dict = {}
        self.stop_reason: str | None = None
        self.stats = {"prepared": 0, "attached": 0, "taken": 0, "views": 0, "dead_takes": 0}

    @property
    def process(self):
        return self._proxy.process

    # ── preparation ──────────────────────────────────────────

    def preparation(self, plan) -> ProcessMemoryPreparation:
        return ProcessMemoryPreparation(self, plan)

    def begin(self, prep: ProcessMemoryPreparation) -> int:
        """Send ``prep``'s plan (``rec_prepare``); returns its sequence number. Raises when the process refuses."""
        process = self.process
        if process is None or not process.alive:
            raise RuntimeError("the acquisition process is not running")
        self._retire(self._current)
        seq = next(self._seqs)
        scan = RecordedScan(seq, prep)
        self._scans[seq] = scan
        self._current = scan
        scan.pid = getattr(process, "pid", None)
        try:
            reply = process.call(ipc.REC_PREPARE, 5.0, seq=seq, plan=plan_to_dict(prep.plan))
        except BaseException:                      # no answer (a busy or dead process): nothing of this scan may linger
            self._scans.pop(seq, None)
            self._current = None
            self.cancel(seq)                       # if it did start preparing, stop it
            raise
        if not reply.data.get("ok", True):
            self._scans.pop(seq, None)
            self._current = None
            raise RuntimeError(str(reply.data.get("error", "the process did not accept the plan")))
        return seq

    def cancel(self, seq: int) -> None:
        process = self.process
        if process is not None and process.alive and seq:
            try:
                process.send(ipc.REC_CANCEL, seq=int(seq))
            except (HostDied, RuntimeError):
                pass

    def release(self, seq: int) -> None:
        """Storage prepared and never used: the process closes it; the scan's state goes."""
        scan = self._scans.get(seq)
        process = self.process
        if process is not None and process.alive:
            try:
                process.send(ipc.REC_RELEASE, seq=int(seq))
            except (HostDied, RuntimeError):
                pass
        if scan is not None and scan is self._current and not scan.armed:
            self._retire(scan)
            self._current = None

    def _retire(self, scan: RecordedScan | None) -> None:
        """Forget ``scan``: its reader and views go (frames already handed out keep their own mappings)."""
        if scan is None:
            return
        self._scans.pop(scan.seq, None)
        scan.live = []
        scan.views = {}
        scan.reader = None

    # ── events from the process (reader thread) ──────────────

    def on_event(self, message) -> None:
        kind, data = message.type, message.data
        scan = self._scans.get(int(data.get("seq", -1))) if "seq" in data else None
        if scan is None:
            return
        prep = scan.prep
        if kind == ipc.REC_PROGRESS and prep is not None:
            prep.progress.emit(int(data["done"]), int(data["total"]))
        elif kind == ipc.REC_READY:
            self._attach(scan, data)
        elif kind == ipc.REC_FAILED and prep is not None:
            self._scans.pop(scan.seq, None)
            prep._finish(lambda: prep.failed.emit(str(data.get("error", "failed"))))
        elif kind == ipc.REC_CANCELLED and prep is not None:
            self._scans.pop(scan.seq, None)
            prep._finish(prep.cancelled.emit)
        elif kind == ipc.REC_STOPPED:
            scan.stop_reason = str(data.get("reason", "the frame storage is full"))
            self.stop_reason = scan.stop_reason

    def on_json(self, what: str, data, meta: dict) -> None:
        """A JSON blob: a manifest (attach what is new, acknowledge) or the scan's report."""
        scan = self._scans.get(int(meta.get("seq", -1)))
        if scan is None:
            return
        if what == "recording_report":
            scan.report = data
        elif what == "recording_manifest":
            scan.manifest = data
            reader = scan.reader
            if reader is not None:
                try:
                    reader.update(data)
                    if scan.reader is reader:                  # (retired meanwhile: nothing to acknowledge)
                        self._ack(scan, final=bool(meta.get("final")))
                except Exception as exc:
                    logger.exception("blocks of the recording could not be attached")
                    self._proxy.error.emit(f"recording blocks could not be attached: {exc}")

    def _attach(self, scan: RecordedScan, info: dict) -> None:
        prep = scan.prep
        try:
            if scan.manifest is None:
                raise RuntimeError("the process announced no manifest")
            scan.reader = sj.RecordingReader.attach(scan.manifest, self.process.recording_lock, ledger=self.held.ledger,
                                                    stale_after=2.0)
            self._ack(scan)
            scan.ready_info = info
            self.stats["prepared"] += 1
            self.stats["attached"] += 1
        except Exception as exc:
            logger.exception("the recording could not be attached")
            self.release(scan.seq)
            if prep is not None:
                message = f"{type(exc).__name__}: {exc}"
                prep._finish(lambda: prep.failed.emit(message))
            return
        if prep is not None:
            storage = RemoteStorage(self, scan.seq, info)
            prep._finish(lambda: prep.ready.emit(storage))

    def _ack(self, scan: RecordedScan, final: bool = False) -> None:
        reader = scan.reader
        counts = (reader.record.attached, 0 if reader.raw is None else reader.raw.attached)
        if counts == scan.acked and not final:
            return
        scan.acked = counts
        process = self.process
        try:
            process.send(ipc.REC_ACK, seq=scan.seq, record=counts[0], raw=counts[1], journal=True, final=bool(final))
        except (HostDied, RuntimeError):
            pass                                                   # the process is gone: nothing left to unlink

    def on_tap(self, tap_id: int, frames: list) -> None:
        tap = self._taps.pop(int(tap_id), None)
        if tap is not None:
            tap.frames = list(frames)
            tap.done.set()

    # ── recording ────────────────────────────────────────────

    def prepare_recording(self, storage) -> None:
        """The storage already is with the recorder in the process: ``None`` only releases what was never armed."""
        scan = self._current
        if storage is None:
            if scan is not None and not scan.armed:
                self.release(scan.seq)
        elif scan is not None and isinstance(storage, RemoteStorage) and storage.seq == scan.seq:
            pass
        else:
            raise TypeError("process mode records into storage its own process prepared")

    def set_recording(self, active: bool, start_ns=None, factors=None) -> None:
        """Arm or disarm (``rec_arm``). Never raises: a failure is reported as an ``error`` signal."""
        process = self.process
        scan = self._current
        try:
            if process is None or not process.alive:
                raise RuntimeError("the acquisition process is not running")
            if active and scan is None:
                raise RuntimeError("no frame storage was prepared for this recording")
            descriptor = None
            if active and factors is not None:
                descriptor = process.send_blob("recording_factors", {}, {"factors": np.ascontiguousarray(factors, dtype=np.float32)})
            try:
                reply = process.call(ipc.REC_ARM, ARM_TIMEOUT_S, active=bool(active), start_ns=start_ns, factors=descriptor)
            except BaseException:
                if descriptor is not None:
                    process.ack_blob(descriptor)
                raise
            if not reply.data.get("ok", True):
                raise RuntimeError(str(reply.data.get("error", "recording refused")))
            if active:
                scan.armed = True
                self.stop_reason = None
                self.recorder.enabled = True
            else:
                self.recorder.enabled = False
        except Exception as exc:
            logger.error("set_recording(%s) failed: %s", active, exc)
            if active and process is not None and process.alive:   # an arm that timed out may still have happened: undo it
                try:
                    process.send(ipc.REC_ARM, active=False)
                except (HostDied, RuntimeError):
                    pass
            if process is not None and process.state != "dead":         # a death was reported once, by the supervisor
                self._proxy.error.emit(f"recording: {exc}")

    def live_frames(self) -> list:
        """The list of this scan's frames so far (a list the preview reads while :meth:`recorded_count` extends it)."""
        scan = self._current
        return scan.live if scan is not None else []

    def recorded_count(self) -> int:
        """Rows published so far (extends the live list with their views)."""
        scan = self._current
        if scan is None or scan.reader is None:
            return 0
        try:
            scan.reader.poll()
            readable = scan.reader.readable
            live = scan.live
            for row in range(len(live), readable):
                try:
                    frame = scan.view(row)
                except IndexError:                      # its block is published but not announced yet (<= 0.25 s): next poll
                    break
                if frame is None:                       # not in a shared slot: cannot happen with the strict policy
                    break
                live.append(frame)
        except Exception:
            logger.exception("reading the recording failed")
        return len(scan.live)

    # ── take ─────────────────────────────────────────────────

    def take_frames(self, start_ns=None, end_ns=None, reference_ns=None) -> list:
        """Disarm and trim in the process, then the views of the rows it kept (see the module docstring)."""
        scan, self._current = self._current, None
        process = self.process
        summary, died = None, None
        try:
            if process is None or not process.alive:
                raise HostDied("the acquisition process is not running")
            if scan is not None and scan.pid is not None and getattr(process, "pid", scan.pid) != scan.pid:
                raise HostDied("the acquisition process that recorded this scan was replaced")
            reply = process.call(ipc.REC_TAKE, TAKE_TIMEOUT_S, start_ns=start_ns, end_ns=end_ns, reference_ns=reference_ns)
            if not reply.data.get("ok", True):
                raise RuntimeError(str(reply.data.get("error", "take refused")))
            summary = dict(reply.data)
        except (HostDied, TimeoutError, RuntimeError) as exc:
            died = str(exc) or type(exc).__name__
            self.stats["dead_takes"] += 1
            logger.error("the recording could not be taken from the acquisition process: %s", died)
        self.recorder.enabled = False
        if scan is None or scan.reader is None:
            self._last = None
            self.recorder.update(summary or {})
            self.report = {}
            return []
        self._last = scan
        scan.summary = summary or {}
        scan.report = scan.report or {}
        self.report = scan.report
        reader = scan.reader
        try:
            reader.poll()
        except Exception:                                   # a journal the dead writer left half-written: what was read stays
            logger.exception("the recording's journal could not be polled")
        readable = reader.readable
        if summary is not None:
            runs = summary.get("rows") or []
            if int(summary.get("runs", len(runs))) > len(runs):
                logger.error("the trim kept %s runs of rows; only the first %d are used", summary.get("runs"), len(runs))
            scan.total_rows = int(summary.get("kept", readable))
            self.recorder.update(summary)
        else:
            runs = [[0, readable]] if readable else []
            scan.total_rows = readable
            reason = f"the acquisition process was lost during the scan ({died}); {readable} frames were saved up to then"
            scan.summary = {"stop_reason": reason, "trim": (0, 0)}
            self.recorder.update(scan.summary)
            self.stop_reason = reason
        scan.rows = [i for a, b in runs for i in range(int(a), min(int(b), readable))]
        frames = []
        kept_rows = []
        for row in scan.rows:
            try:
                frame = scan.view(row)
            except Exception:                               # a row whose block was never attached (a lost process)
                logger.exception("recorded frame %d could not be read", row)
                frame = None
            if frame is None:
                continue
            frames.append(frame)
            kept_rows.append(row)
        if len(kept_rows) != len(scan.rows):
            logger.error("%d recorded frames were not in shared slots and are missing from the scan", len(scan.rows) - len(kept_rows))
        scan.rows = kept_rows
        self.stats["taken"] += 1
        self.stats["views"] += len(frames)
        if summary is not None and not summary.get("journal", True):
            logger.warning("the process recorded without a journal")
        if summary is not None:
            self._ack(scan, final=True)
        return frames

    def _metas(self, scan: RecordedScan) -> list:
        runs, out = [], []
        for row in scan.rows:                          # runs of consecutive kept rows: one journal read each
            if runs and runs[-1][1] == row:
                runs[-1][1] = row + 1
            else:
                runs.append([row, row + 1])
        for a, b in runs:
            out.extend(scan.reader.metas(a, b))
        return out

    def take_saturation(self) -> list:
        scan = self._last
        if scan is None or scan.reader is None:
            return []
        return [meta.saturation for meta in self._metas(scan)]

    def take_raw_counts(self) -> list:
        scan = self._last
        if scan is None or scan.reader is None:
            return []
        return [meta.raw_count for meta in self._metas(scan)]

    def take_raw(self) -> list:
        """The raw frames kept by Keep Spectrogram (the same rule as the recorder: trimmed with the frames when the
        window trimmed any, else every frame kept). The scan's state is let go: from now on only the lists handed out hold
        the memory."""
        scan, self._last = self._last, None
        if scan is None or scan.reader is None:
            return []
        reader = scan.reader
        frames = []
        try:
            if reader.raw is not None:
                total = reader.readable                         # the journal's rows are the untrimmed recording
                slots = reader.reader.column("raw_slot", 0, total) if total else []
                with_raw = [i for i, v in enumerate(slots) if int(v) != sj._NONE and int(v) >= 0]
                kept = set(scan.rows)
                wanted = [i for i in with_raw if i in kept]
                count = scan.summary.get("raw")
                rows = with_raw if count is not None and int(count) == len(with_raw) and len(with_raw) != len(wanted) else wanted
                if count is not None and int(count) not in (len(with_raw), len(wanted)):
                    logger.warning("the process kept %s raw frames, the journal shows %d (all) / %d (kept)", count,
                                   len(with_raw), len(wanted))
                for row in rows:
                    frame = reader.raw_frame(row)
                    if frame is not None:
                        frames.append(frame)
        except Exception:
            logger.exception("reading the raw frames failed")
        finally:
            self._retire(scan)
        return frames

    # ── what the controller reads after a scan ───────────────

    def memory_report(self) -> dict:
        report = dict(self.report.get("memory") or {})
        if self.stop_reason and not report.get("stop_reason"):
            report["stop_reason"] = self.stop_reason
        return report

    def line_rate_info(self) -> dict:
        return dict(self.report.get("line_rate") or {})

    def saturation_scan_info(self) -> dict:
        return dict(self.report.get("saturation_scan") or {})

    # ── the saturation measurement's raw tap ─────────────────

    def start_tap(self, count: int, target=None, skip: int = 0) -> RemoteRawTap:
        process = self.process
        tap = RemoteRawTap(self, next(self._tap_ids), int(count))
        self._taps[tap.id] = tap
        reply = process.call(ipc.RAW_TAP, 5.0, id=tap.id, count=int(count), skip=int(skip),
                             target=None if target is None else [int(target[0]), float(target[1]), float(target[2])])
        if not reply.data.get("ok", True):
            self._taps.pop(tap.id, None)
            raise RuntimeError(str(reply.data.get("error", "raw tap refused")))
        return tap

    def stop_tap(self, tap) -> None:
        process = self.process
        if tap is None or process is None or not process.alive:
            return
        try:
            process.call(ipc.RAW_TAP_STOP, 5.0, id=int(tap.id))
        except (HostDied, TimeoutError, RuntimeError):
            pass
        if not tap.done.is_set():
            self._taps.pop(tap.id, None)

    def stop_all_taps(self) -> None:
        for tap in list(self._taps.values()):
            self.stop_tap(tap)

    # ── the end ──────────────────────────────────────────────

    def close(self) -> None:
        """The proxy ends: nothing of the scan state is kept (frame views handed out keep their own mappings)."""
        self._retire(self._current)
        self._retire(self._last)
        self._current = self._last = None
        for tap in list(self._taps.values()):
            tap.done.set()
        self._taps.clear()


__all__ = ["HeldBytes", "ProcessMemoryPreparation", "RecordedScan", "RecordingClient", "RemoteRawTap", "RemoteStorage"]
