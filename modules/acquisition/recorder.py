"""Thread-safe per-frame scan recording buffers.

The acquisition worker records **every** processed frame while recording is armed,
independent of how often the GUI displays frames; the GUI thread arms/disarms and
collects the result. A recording runs in one of two modes:

* **dynamic** (the baseline): :meth:`ScanRecorder.offer` stores each binned frame by
  reference and copies the raw frame (a camera backend may reuse its acquisition buffer).
* **preallocated**: storage prepared before the stage moved
  (:func:`modules.acquisition.frame_store.prepare_storage`, handed over with
  :meth:`ScanRecorder.prepare`) is consumed when recording is armed. The worker then opens a
  transaction per frame (:meth:`ScanRecorder.begin`), writes the frame into the slots it
  reserved and publishes it with :meth:`ScanRecorder.commit` (or drops it with
  :meth:`ScanRecorder.abort`). Nothing is allocated per frame. When no slot is free the
  ``strict`` slot policy stops the recording and says why (:attr:`ScanRecorder.stop_reason`,
  the scan is kept as incomplete); ``best_effort`` allocates that one frame and counts it.

Data conventions:
    Binned frames are ``(slit, wavelength_bin)`` ``uint16``; raw frames are
    ``(slit, spectral_pixel)`` ``uint16`` straight from the sensor. Index *i* of
    ``take_raw()`` is the sensor frame that produced index *i* of ``take_frames()``.
    A recording armed with ``factors`` (``(slit, wavelength_bin)`` float32, e.g. radiometric
    calibration factors) stores every binned frame as ``float32(frame) * factors`` instead
    (the frame offered is not changed): one recording is either all counts or all multiplied,
    since the factors are latched when recording is armed.
    Each frame also carries its saturation (a ``modules.saturation_mask.SaturationRecord``, or
    ``None`` when that frame was not checked), its basic raw count and its camera frame id;
    :meth:`ScanRecorder.take_saturation` gives the saturation of the frames
    :meth:`ScanRecorder.take_frames` kept, index for index. Frames of a preallocated recording
    are read-only views of their slots.

Threading:
    All methods take one internal lock and may be called from any thread.
    :meth:`ScanRecorder.offer` / ``begin`` / ``commit`` / ``abort`` are meant for the worker,
    the others for the GUI. The list returned by :meth:`ScanRecorder.live_frames` is appended to
    by the worker without the reader holding the lock (``len`` and slicing of a list are atomic
    under the GIL); a frame's metadata is published before the frame itself, in one locked
    section with it, so a reader that sees frame *i* also sees everything recorded with it.
    A transaction carries the arming generation: a commit after a disarm or a re-arm is
    dropped as a whole.
"""
from __future__ import annotations

import logging
import threading
import time
from time import perf_counter_ns as _clock_ns   # recorder latency (the host stamps use time.perf_counter_ns)

import numpy as np

from . import journal as _jn

logger = logging.getLogger(__name__)

#: A gap between two frames longer than this many median frame intervals counts as missing frames.
MISSING_GAP_FACTOR = 1.5


def _rate_hz(stamps):
    """Frames per second from the first to the last of ``stamps`` (ns, in order), or ``None``
    when there are fewer than two, one is unknown or they do not increase."""
    if len(stamps) < 2 or any(s is None for s in stamps):
        return None
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        return None
    return (len(stamps) - 1) * 1e9 / (stamps[-1] - stamps[0])


def missing_by_id(frame_ids) -> int | None:
    """Frames the camera numbered but the recording does not hold: the forward gaps between
    consecutive frame ids (a restart or wrap of the counter is skipped); ``None`` when any id
    is unknown or there are fewer than two."""
    ids = list(frame_ids)
    if len(ids) < 2 or any(not isinstance(i, int) for i in ids):
        return None
    return int(sum(b - a - 1 for a, b in zip(ids, ids[1:]) if b > a + 1))


def line_rate_stats(camera_stamps, host_stamps=(), frame_ids=()) -> dict:
    """The line rate a recording actually reached, from the times of its frames.

    This is the number of frames that ended up in the recording per second, which is what
    sets the along-track size of a pushbroom pixel. It is lower than the camera's own frame
    rate when frames were lost between the sensor and the recorder.

    Args:
        camera_stamps: Camera time of every kept frame (ns, in order; ``None`` = unknown).
        host_stamps: Host ``time.perf_counter_ns()`` of the same frames, used when the
            camera times are not all known and increasing.
        frame_ids: Camera frame id of the same frames (``None`` = unknown), for
            ``frames_missing_by_id``.

    Returns:
        dict: ``{}`` when the rate is unknown (fewer than two timed frames), else

        * ``line_rate_hz``: ``(frames - 1) / (last time - first time)``.
        * ``line_rate_source``: ``'camera timestamps'`` or ``'host time'``.
        * ``frames``: Number of frames the rate was measured over.
        * ``frames_missing`` (camera timestamps only): Frames estimated missing inside the
          recording: every gap longer than :data:`MISSING_GAP_FACTOR` median intervals counts
          as ``round(gap / median) - 1`` frames. A camera that loses most of its frames
          evenly (e.g. every second one) is not detected this way: compare ``line_rate_hz``
          with the camera's frame rate instead.
        * ``frames_missing_by_id`` (when every frame has a camera frame id): see
          :func:`missing_by_id`; it does count evenly lost frames.
    """
    camera_stamps, host_stamps = list(camera_stamps), list(host_stamps)
    by_id = missing_by_id(frame_ids)
    extra = {} if by_id is None else {'frames_missing_by_id': by_id}
    rate = _rate_hz(camera_stamps)
    if rate is not None:
        gaps = np.diff(np.asarray(camera_stamps, dtype=np.float64))
        ratio = gaps / float(np.median(gaps))
        missing = int(np.sum(np.rint(ratio[ratio > MISSING_GAP_FACTOR]) - 1))
        return {'line_rate_hz': rate, 'line_rate_source': 'camera timestamps',
                'frames': len(camera_stamps), 'frames_missing': missing, **extra}
    rate = _rate_hz(host_stamps)
    if rate is not None:
        return {'line_rate_hz': rate, 'line_rate_source': 'host time', 'frames': len(host_stamps), **extra}
    return {}


def latency_stats(samples_ns) -> dict:
    """``count``, ``p50``, ``p95``, ``p99``, ``p99_9`` and ``max`` of ``samples_ns`` in µs (``{}``
    when empty)."""
    if not samples_ns:
        return {}
    us = np.asarray(samples_ns, dtype=np.float64) / 1e3
    p50, p95, p99, p999 = np.percentile(us, [50, 95, 99, 99.9])
    return {'count': int(us.size), 'p50': float(p50), 'p95': float(p95), 'p99': float(p99),
            'p99_9': float(p999), 'max': float(us.max())}


def _inside(stamp, window):
    """-1 before ``window``, 1 after it, 0 inside (a ``None`` bound is open)."""
    start, end = window
    if start is not None and stamp < start:
        return -1
    if end is not None and stamp > end:
        return 1
    return 0


def _runs(flags) -> list:
    """``[[start, stop], ...]``: the runs of consecutive true values of ``flags`` (the rows a trim kept)."""
    runs, start = [], None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(flags)])
    return runs


def window_rows(stamps, window) -> list:
    """Indices of the frames :meth:`ScanRecorder.take_frames` keeps for ``window`` (all of them when any frame
    has no camera time)."""
    if any(s is None for s in stamps):
        return list(range(len(stamps)))
    return [i for i, s in enumerate(stamps) if _inside(s, window) == 0]


class FrameTx:
    """One frame being recorded into preallocated slots (:meth:`ScanRecorder.begin`).

    Attributes:
        binned_out: The full-height counts slot the binned frame may be written into directly
            (``process_binned(out=...)``), or ``None`` when the recording multiplies by factors
            (the slot then takes the product, written by :meth:`ScanRecorder.commit`).
    """

    __slots__ = ('generation', 'record', 'raw', 'keep_raw', 'storage', 'counts', 'late', 'begin_ns', 'growing',
                 'rec_slot', 'raw_slot')

    def __init__(self, generation, record, raw, keep_raw, storage, counts, late, begin_ns, growing,
                 rec_slot=None, raw_slot=None):
        self.generation = generation
        self.record = record
        self.raw = raw
        self.keep_raw = keep_raw
        self.storage = storage
        self.counts = counts
        self.late = late
        self.begin_ns = begin_ns
        self.growing = growing
        self.rec_slot = rec_slot          # the slot's index in its store (None: a late frame, not in a slot)
        self.raw_slot = raw_slot

    @property
    def binned_out(self):
        return self.record if self.counts else None


def _backed_by(frame, view) -> bool:
    """True when ``frame`` is exactly ``view`` (same memory, shape and strides): already written."""
    try:
        return (frame.shape == view.shape and frame.strides == view.strides
                and frame.__array_interface__['data'][0] == view.__array_interface__['data'][0])
    except AttributeError:
        return False


class ScanRecorder:
    """Collect the frames of one scan; a live preview reads the same list (:meth:`live_frames`)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._enabled = False
        self._frames: list = []
        self._raw: list = []
        self._stamps: list = []         # camera time (ns or None) of each binned frame
        self._host_stamps: list = []    # host perf_counter_ns when each binned frame was offered
        self._raw_stamps: list = []     # ... and of each raw frame
        self._frame_ids: list = []      # camera frame id (None = unknown) of each binned frame
        self._saturation: list = []     # SaturationRecord (None = not checked) of each binned frame
        self._raw_counts: list = []     # basic detection (RawCount, None = not checked) of each frame
        self._op_ns: list = []          # recorder time per recorded frame (offer, or begin + commit)
        self._op_growing: list = []     # ... whether a block was being added meanwhile
        self._proc_ns: list = []        # frame processing before the recorder (read -> commit), per frame
        self._proc_growing: list = []   # ... whether a block was being added by then
        self._taken_raw_counts: list = []
        self._taken_saturation: list = []   # ... of the frames the last take_frames kept
        self._min_stamp = None          # frames stamped earlier are not recorded (set_min_stamp)
        self._live_dropped = 0          # ... and how many were refused so far
        self._factors = None            # multiplied into every recorded frame (set_recording)
        self._generation = 0            # arming count: a frame multiplied for one recording only
        self._storage = None            # PreparedStorage of the armed recording (None = dynamic)
        self._pending_storage = None    # prepared for the next arming (prepare)
        self._late = 0                  # best_effort frames that found no slot
        self._aborted = 0               # transactions dropped (disarmed, re-armed, failed)
        self._layout_warned = False
        self.factor_error = None        # why a frame of this recording could not be multiplied
        self.stop_reason = None         # why a preallocated recording stopped itself (strict policy)
        self.last_trim = (0, 0)         # (frames dropped before, after) by the last take_frames
        self.last_live_dropped = 0      # frames refused by offer before the last take_frames
        # (first stamp, last stamp, frames without a stamp, frames) of the last take_frames
        self.last_stamps = (None, None, 0, 0)
        # line_rate_stats of the frames the last take_frames kept ({} = unknown)
        self.last_line_rate: dict = {}
        # storage and recorder figures of the last take_frames (memory_report)
        self.last_storage_report: dict = {}
        # the rows of the recording the last take_frames kept, as [[start, stop], ...] (a process-mode GUI reads them
        # from the journal), and the manifest of the blocks the closed storage held (None: no shared storage)
        self.last_rows: list = []
        self.last_manifest: dict | None = None

    @property
    def enabled(self) -> bool:
        """True while frames are being recorded."""
        return self._enabled

    @property
    def preallocated(self) -> bool:
        """True while an armed recording writes into prepared storage (use :meth:`begin`)."""
        return self._enabled and self._storage is not None

    def prepare(self, storage) -> None:
        """Hand over storage prepared for the next arming (``frame_store.PreparedStorage``);
        ``None`` drops what was handed over. Storage not used by an arming is closed when the
        recording is taken (:meth:`take_frames`) or :meth:`release_prepared` is called."""
        with self._lock:
            old, self._pending_storage = self._pending_storage, storage
        if old is not None and old is not storage:
            old.close()

    @property
    def has_prepared(self) -> bool:
        """True while storage handed over by :meth:`prepare` waits for the next arming."""
        with self._lock:
            return self._pending_storage is not None

    def release_prepared(self) -> None:
        """Close storage handed over but never armed (a scan cancelled before it recorded)."""
        self.prepare(None)

    def set_recording(self, active: bool, factors=None) -> None:
        """Arm or disarm recording; arming (False -> True) starts empty buffers, clears the
        :meth:`set_min_stamp` bound and takes the storage handed over by :meth:`prepare`
        (when it fits the recording; otherwise the recording is dynamic and the storage closed).

        Args:
            active: Arm (True) or disarm.
            factors: When arming: ``(slit, wavelength_bin)`` factors every recorded frame is
                multiplied by (float32 result), or ``None`` to record counts. Latched for the
                whole recording; ignored when disarming or when already armed.
        """
        if factors is not None:
            factors = np.array(factors, dtype=np.float32, order='C')   # a private, read-only copy
            factors.setflags(write=False)
        to_close, started, unfit = [], None, None
        with self._lock:
            if active and not self._enabled:
                if self._storage is not None:
                    to_close.append(self._storage)   # an earlier recording never taken
                storage, self._pending_storage = self._pending_storage, None
                if storage is not None:
                    unfit = storage.fits(factors)
                    if unfit:
                        to_close.append(storage)
                        storage = None
                self._storage = started = storage
                self._frames = []
                self._raw = []
                self._stamps = []
                self._host_stamps = []
                self._raw_stamps = []
                self._frame_ids = []
                self._saturation = []
                self._taken_saturation = []
                self._raw_counts = []
                self._taken_raw_counts = []
                self._op_ns = []
                self._op_growing = []
                self._proc_ns = []
                self._proc_growing = []
                self._min_stamp = None
                self._live_dropped = 0
                self._factors = factors
                self._generation += 1
                self._late = 0
                self._aborted = 0
                self._layout_warned = False
                self.factor_error = None
                self.stop_reason = None
            self._enabled = bool(active)
        if unfit:                               # not under the lock: the loop takes it for every frame
            logger.warning("Prepared frame storage not used (%s): recording dynamically", unfit)
        for storage in to_close:
            storage.close()
        if started is not None:
            started.start()

    @property
    def factors(self):
        """The factors of the current (or last) recording, or ``None`` when it records counts."""
        with self._lock:
            return self._factors

    def set_min_stamp(self, stamp) -> None:
        """Stop recording frames stamped before ``stamp`` (camera ns; ``None`` = no bound).

        Frames already recorded stay (``take_frames`` trims them); a frame without a
        camera time is always recorded.
        """
        with self._lock:
            self._min_stamp = stamp

    def live_frames(self) -> list:
        """The list the frames of the current recording are appended to (by reference).

        A live preview reads it while it grows; :meth:`take_frames` returns this same
        list object when nothing is trimmed.  Readers must not modify it.  Arming
        starts a new list, so ask again after :meth:`set_recording`.
        """
        with self._lock:
            return self._frames

    def count(self) -> int:
        """Number of frames recorded so far."""
        with self._lock:
            return len(self._frames)

    def take_frames(self, window=None) -> list:
        """Disarm recording and hand over (and empty) the recorded binned frames.

        Also ends the storage of a preallocated recording (its blocks are unlocked and let go;
        the frames handed over keep theirs alive) and closes storage prepared but never armed.

        Args:
            window: Optional ``(start_ns, end_ns)`` in camera time; either bound may be
                ``None``.  Frames stamped outside it (taken before the stage moved, or
                after it stopped) are dropped, together with their raw frames.  Nothing
                is dropped when any frame has no camera time.

        Returns:
            list: The kept binned frames, in order: the :meth:`live_frames` list itself
            when nothing is dropped, else a new list (``last_trim`` gives the counts
            dropped, ``last_stamps`` the first/last camera time of all recorded frames,
            ``last_line_rate`` the :func:`line_rate_stats` of the kept frames,
            ``last_storage_report`` the storage and recorder figures).
        """
        with self._lock:
            self._enabled = False
            storage, self._storage = self._storage, None
            pending, self._pending_storage = self._pending_storage, None
            frames, stamps, self._frames, self._stamps = self._frames, self._stamps, [], []
            host, self._host_stamps = self._host_stamps, []
            ids, self._frame_ids = self._frame_ids, []
            saturation, self._saturation = self._saturation, []
            self._taken_saturation = saturation
            raw_counts, self._raw_counts = self._raw_counts, []
            self._taken_raw_counts = raw_counts
            op_ns, op_growing, self._op_ns, self._op_growing = self._op_ns, self._op_growing, [], []
            proc_ns, proc_growing, self._proc_ns, self._proc_growing = self._proc_ns, self._proc_growing, [], []
            recorder_figures = {'late_frames': self._late, 'aborted': self._aborted,
                                'stop_reason': self.stop_reason}
            self.last_line_rate = line_rate_stats(stamps, host, ids)     # of all frames, unless trimmed
            self.last_trim = (0, 0)
            self.last_rows = [[0, len(frames)]] if frames else []
            self.last_live_dropped, self._live_dropped = self._live_dropped, 0
            known = [s for s in stamps if s is not None]
            self.last_stamps = (known[0] if known else None, known[-1] if known else None,
                                len(stamps) - len(known), len(stamps))
            raw_all = self._raw                 # before any trim (that makes a new list)
            kept = frames
            if window is not None and not any(s is None for s in stamps):
                keep = [_inside(s, window) for s in stamps]
                self.last_trim = (sum(1 for k in keep if k < 0), sum(1 for k in keep if k > 0))
                if self.last_trim != (0, 0):
                    if all(s is not None for s in self._raw_stamps):
                        self._raw = [r for r, s in zip(self._raw, self._raw_stamps) if _inside(s, window) == 0]
                    self._raw_stamps = []
                    self.last_line_rate = line_rate_stats([s for s, k in zip(stamps, keep) if k == 0],
                                                          [h for h, k in zip(host, keep) if k == 0],
                                                          [i for i, k in zip(ids, keep) if k == 0])
                    self._taken_saturation = [r for r, k in zip(saturation, keep) if k == 0]
                    self._taken_raw_counts = [r for r, k in zip(raw_counts, keep) if k == 0]
                    kept = [f for f, k in zip(frames, keep) if k == 0]
                    self.last_rows = _runs([k == 0 for k in keep])
        parity_error = None
        if storage is not None and storage.journal is not None:
            storage.journal.kept = len(frames)           # rows past this are a frame disarmed in flight: dropped
            try:
                storage.seal_journal()
                if storage.journal.config.verify:        # tests: the journal must rebuild exactly these lists
                    from .scan_journal import verify_parity
                    verify_parity(storage, frames=frames, raw=raw_all, stamps=stamps, host_stamps=host,
                                  frame_ids=ids, saturation=saturation, raw_counts=raw_counts, op_ns=op_ns,
                                  op_growing=op_growing, proc_ns=proc_ns, proc_growing=proc_growing)
            except BaseException as exc:                 # the storage is closed whatever happened
                parity_error = exc
        try:
            report = storage.close() if storage is not None else {}
            self.last_manifest = getattr(storage, 'final_manifest', None) if storage is not None else None
        finally:
            if pending is not None:
                pending.close()
        if parity_error is not None:
            raise parity_error
        normal = [ns for ns, g in zip(op_ns, op_growing) if not g]
        growing = [ns for ns, g in zip(op_ns, op_growing) if g]
        self.last_storage_report = {
            'storage': 'preallocated' if storage is not None else 'dynamic', **report, **recorder_figures,
            'recorder_us': latency_stats(op_ns), 'recorder_us_normal': latency_stats(normal),
            'recorder_us_while_growing': latency_stats(growing),
            'processing_us': latency_stats(proc_ns),
            'processing_us_normal': latency_stats([ns for ns, g in zip(proc_ns, proc_growing) if not g]),
            'processing_us_while_growing': latency_stats([ns for ns, g in zip(proc_ns, proc_growing) if g])}
        return kept   # the live list itself when nothing is trimmed (a preview may show it)

    def take_saturation(self) -> list:
        """Hand over (and empty) the saturation of the frames the last :meth:`take_frames`
        kept: one entry per kept frame, in order (a ``SaturationRecord``, ``None`` = not
        checked). Call after :meth:`take_frames`."""
        with self._lock:
            taken, self._taken_saturation = self._taken_saturation, []
            return taken

    def take_raw_counts(self) -> list:
        """Hand over (and empty) the basic detection of the frames the last :meth:`take_frames`
        kept: one entry per kept frame, in order (``None`` = not checked). Call after it."""
        with self._lock:
            taken, self._taken_raw_counts = self._taken_raw_counts, []
            return taken

    def take_raw(self) -> list:
        """Hand over (and empty) the raw sensor frames kept alongside the binned ones."""
        with self._lock:
            raw, self._raw, self._raw_stamps = self._raw, [], []
            return raw

    # ── dynamic recording ─────────────────────────────────

    def offer(self, binned: np.ndarray, raw_frame: np.ndarray, keep_raw: bool, stamp=None,
              saturation=None, raw_count=None, frame_id=None, processing_ns=None) -> bool:
        """Record one processed frame if armed (worker thread; dynamic recordings).

        Args:
            binned: The spectrally binned frame; stored by reference, so it must be a
                fresh array per call (``LambdaBinner.transform`` allocates one). With
                factors, a new float32 product is stored instead and ``binned`` is not changed.
            raw_frame: The sensor frame it came from; copied when ``keep_raw``.
            keep_raw: Also keep the raw frame (the "Keep Spectrogram" option).
            stamp: Camera time of the frame in ns (``None`` if unknown), used by
                ``take_frames(window)`` and the :meth:`set_min_stamp` bound.
            saturation: The frame's ``SaturationRecord``, or ``None`` when it was not checked;
                kept with the frame (and trimmed with it).
            raw_count: The frame's basic detection (clipped / near counts with their level and
                profile id), or ``None`` when it was not checked; kept and trimmed the same way.
            frame_id: The camera's frame number (``None`` if unknown), for the frame-id gaps.
            processing_ns: How long the frame took from being read to being offered (the
                ``processing_us`` figures of :attr:`last_storage_report`), or ``None``.

        Returns:
            True if the frame was recorded (not when disarmed, or stamped before the
            :meth:`set_min_stamp` bound).

        A frame whose shape does not fit the factors is recorded in counts and noted in
        :attr:`factor_error` (the recording is then mixed: the caller must not take it as
        multiplied).
        """
        if self._storage is not None:
            # armed with prepared storage after the worker chose offer(): record into a slot anyway
            tx = self.begin(stamp, keep_raw)
            return tx is not None and self.commit(tx, binned, raw_frame, saturation=saturation,
                                                  raw_count=raw_count, stamp=stamp, frame_id=frame_id,
                                                  processing_ns=processing_ns)
        offered_ns = time.perf_counter_ns()
        op_start = _clock_ns()
        with self._lock:
            if not self._enabled:
                return False
            if self._min_stamp is not None and stamp is not None and stamp < self._min_stamp:
                self._live_dropped += 1
                return False
            factors, generation = self._factors, self._generation
        frame = binned
        if factors is not None:
            # outside the lock: the GUI's count() / live_frames() never wait for the multiply
            if binned.shape == factors.shape:
                frame = np.multiply(binned, factors, dtype=np.float32)
            else:
                error = f"frame {binned.shape} does not fit the factors {factors.shape}"
                with self._lock:
                    if self.factor_error is None and self._generation == generation:
                        self.factor_error = error
        raw_copy = raw_frame.copy() if keep_raw else None
        with self._lock:
            if not self._enabled or self._generation != generation:
                return False                    # disarmed (or re-armed) meanwhile
            self._stamps.append(stamp)
            self._host_stamps.append(offered_ns)
            self._frame_ids.append(frame_id)
            self._saturation.append(saturation)
            self._raw_counts.append(raw_count)
            if keep_raw:
                self._raw.append(raw_copy)
                self._raw_stamps.append(stamp)
            self._op_ns.append(_clock_ns() - op_start)
            self._op_growing.append(False)
            if processing_ns is not None:
                self._proc_ns.append(int(processing_ns))
                self._proc_growing.append(False)
            self._frames.append(frame)          # last: a reader that sees the frame sees its metadata
            return True

    # ── preallocated recording: one transaction per frame ─────────

    def _halt(self, reason: str) -> None:
        """Stop recording because of ``reason`` (strict policy; lock held)."""
        if self.stop_reason is None:
            self.stop_reason = reason
            logger.error("Scan recording stopped: %s", reason)
        self._enabled = False

    def begin(self, stamp=None, keep_raw: bool = False) -> FrameTx | None:
        """Reserve the slots of one frame (worker thread; preallocated recordings).

        Returns ``None`` (record nothing) when not armed with storage, when ``stamp`` is before
        the :meth:`set_min_stamp` bound, or when no slot is free under the ``strict`` policy
        (the recording then stops: :attr:`stop_reason`). Otherwise the transaction: write the
        frame (``tx.binned_out``), then :meth:`commit` or :meth:`abort` it.
        """
        start = _clock_ns()
        with self._lock:
            storage = self._storage
            if not self._enabled or storage is None:
                return None
            if self._min_stamp is not None and stamp is not None and stamp < self._min_stamp:
                self._live_dropped += 1
                return None
            record = storage.record.take()
            rec_slot = None if record is None else storage.record.last_slot
            raw = raw_slot = None
            if keep_raw:
                raw = storage.raw.take() if storage.raw is not None else None
                raw_slot = None if raw is None else storage.raw.last_slot
            late = False
            if record is None or (keep_raw and raw is None):
                missing = 'record' if record is None else 'raw'
                if storage.plan.slot_policy != 'best_effort':
                    store = storage.record if missing == 'record' else storage.raw
                    if store is None:
                        why = "Keep Spectrogram was not prepared for"
                    else:
                        why = (f"no free {missing} slot after {store.taken} frames "
                               f"({store.reserved_bytes / 2 ** 30:.2f} GiB"
                               + (", memory budget reached" if store.exhausted else "") + ")")
                    self._halt(f"frame storage full: {why}")
                    return None
                late = True
                self._late += 1
                if record is None:
                    record = np.empty(storage.record.slot_shape, storage.record.dtype)
                if keep_raw and raw is None and storage.raw is not None:
                    raw = np.empty(storage.raw.slot_shape, storage.raw.dtype)
                # no raw store at all: commit copies the raw frame (best effort)
            tx = FrameTx(self._generation, record, raw, bool(keep_raw), storage, self._factors is None, late,
                         start, storage.growing(), rec_slot, raw_slot)
            if storage.record.free < storage.plan.low_water_frames or (
                    storage.raw is not None and keep_raw and storage.raw.free < storage.plan.low_water_frames):
                storage.poke()
            tx.begin_ns = _clock_ns() - start      # recorder time spent so far
            return tx

    def abort(self, tx: FrameTx | None) -> None:
        """Drop a transaction (processing failed). Its slots are never reused."""
        if tx is None:
            return
        with self._lock:
            self._aborted += 1

    def commit(self, tx: FrameTx, frame: np.ndarray, raw_frame, saturation=None, raw_count=None,
               stamp=None, frame_id=None, processing_ns=None) -> bool:
        """Write the rest of the frame into its slots and publish it with its metadata as one
        transaction (worker thread).

        Args:
            tx: From :meth:`begin`.
            frame: The binned (keystone-cropped) counts frame. In counts recordings it is
                normally a view of ``tx.binned_out`` already (no copy); otherwise it is copied
                into the slot, or multiplied into it by the recording's factors.
            raw_frame: The sensor frame (copied into the raw slot when Keep Spectrogram is on).
            saturation, raw_count, stamp, frame_id, processing_ns: As for :meth:`offer`.

        Returns:
            True if published; False when the recording was disarmed or re-armed meanwhile, or
            (strict policy) the frame does not fit its slot.
        """
        start = _clock_ns()
        storage = tx.storage
        factors = self._factors
        if not self._enabled or self._generation != tx.generation:
            self.abort(tx)
            return False
        record_store = storage.record
        record_missing = tx.rec_slot is None    # best effort: no free slot, the frame lives on the heap
        in_slot = not record_missing            # the published frame is the content of its slot
        if tx.counts:
            view = tx.record[record_store.rows] if record_store.rows is not None else tx.record
            if _backed_by(frame, view):
                published = view
            elif frame.shape == view.shape:
                np.copyto(view, frame, casting='same_kind')
                published = view
            else:
                published = frame               # a fresh array or another view: never reused either
                in_slot = False
                self._warn_layout(f"frame {frame.shape} does not fit the prepared slot {view.shape}")
        else:
            if factors is not None and frame.shape == factors.shape and frame.shape == tx.record.shape:
                np.multiply(frame, factors, out=tx.record)
                published = tx.record
            else:                               # as a dynamic recording: counts, marked mixed
                published = frame
                in_slot = False
                error = (f"frame {frame.shape} does not fit the factors "
                         f"{None if factors is None else factors.shape}")
                with self._lock:
                    if self.factor_error is None and self._generation == tx.generation:
                        self.factor_error = error
        raw_view = None
        raw_in_slot = False
        if tx.keep_raw and tx.raw is None and raw_frame is not None:
            raw_view = raw_frame.copy()         # best effort without a raw store (begin allowed it)
        elif tx.raw is not None:
            if raw_frame is not None and raw_frame.shape == tx.raw.shape:
                np.copyto(tx.raw, raw_frame, casting='same_kind')
                raw_view = tx.raw
                raw_in_slot = tx.raw_slot is not None
            elif storage.plan.slot_policy == 'best_effort' and raw_frame is not None:
                raw_view = raw_frame.copy()
            else:
                with self._lock:
                    if self._generation == tx.generation:
                        self._halt(f"raw frame {None if raw_frame is None else raw_frame.shape} does not "
                                   f"fit the prepared slot {tx.raw.shape}")
                    self._aborted += 1
                return False
        published = published.view()           # the published view is read-only, the slot untouched
        published.flags.writeable = False
        if raw_view is not None:
            raw_view = raw_view.view()
            raw_view.flags.writeable = False
        host_ns = time.perf_counter_ns()
        growing = tx.growing or storage.growing()      # a block was being added while this frame ran
        journal = storage.journal
        op_ns = tx.begin_ns + (_clock_ns() - start)   # with a journal: before its publication (its own latency is the journal's)
        if journal is not None:
            # Published before the lists are appended, outside the recorder's lock (a publication may wait
            # for the journal's lock: the GUI's count() / live_frames() must not wait with it). A frame
            # published just as the recording is disarmed leaves one row more than the lists: the tail.
            flags = ((_jn.F_OP_GROWING if tx.growing else 0) | (_jn.F_PROC_GROWING if growing else 0)
                     | (_jn.F_LATE if tx.late else 0)
                     | (_jn.F_FRAME_OFF_SLOT if not in_slot and not record_missing else 0))
            try:
                journal.record(stamp=stamp, host_ns=host_ns, frame_id=frame_id, op_ns=op_ns,
                               proc_ns=processing_ns, flags=flags,
                               rec_slot=tx.rec_slot if in_slot else None,
                               raw_slot=None if raw_view is None else (tx.raw_slot if raw_in_slot else -1),
                               saturation=saturation, raw_count=raw_count)
            except _jn.JournalClosed:
                with self._lock:
                    self._aborted += 1
                return False                    # sealed by take_frames meanwhile: the frame goes
            except Exception as exc:            # full, or broken: the recording cannot be shared
                with self._lock:
                    if self._generation == tx.generation:
                        self._halt(f"recording journal: {type(exc).__name__}: {exc}")
                    self._aborted += 1
                return False
        with self._lock:
            if not self._enabled or self._generation != tx.generation:
                self._aborted += 1
                return False                    # disarmed (or re-armed) meanwhile: the whole frame goes
            self._stamps.append(stamp)
            self._host_stamps.append(host_ns)
            self._frame_ids.append(frame_id)
            self._saturation.append(saturation)
            self._raw_counts.append(raw_count)
            if raw_view is not None:
                self._raw.append(raw_view)
                self._raw_stamps.append(stamp)
            self._op_ns.append(op_ns if journal is not None else tx.begin_ns + (_clock_ns() - start))
            self._op_growing.append(tx.growing)
            if processing_ns is not None:
                self._proc_ns.append(int(processing_ns))
                self._proc_growing.append(growing)
            self._frames.append(published)      # last: a reader that sees the frame sees its metadata
            return True

    def _warn_layout(self, message: str) -> None:
        if not self._layout_warned:
            self._layout_warned = True
            logger.warning("Preallocated recording: %s (stored as given)", message)
