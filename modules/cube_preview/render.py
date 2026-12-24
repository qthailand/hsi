# workers/cube_render.py
"""Non-blocking cube render worker for the realtime preview.

Data conventions:
    The cube is ``(slit, scan, wavelength)``.  The worker receives it frame by
    frame: each frame is a 2-D ``(slit, wavelength)`` array (one camera
    exposure), so ``cube[y, x, :] == frames[x][y, :]`` with ``x`` the frame
    (scan) index.  The image shown is ``(slit rows, columns, 3)`` uint8, already
    stretched per channel between two percentiles (:meth:`CubeRenderWorker.set_stretch`)
    and at most :data:`DISPLAY_MAX_COLUMNS` columns wide: past that, each column is the
    mean of :func:`display_step` scan lines.  Every tick costs the same however long
    the scan: only the new lines are read, averaged and mapped, and the whole (bounded)
    display image is mapped again only when the stretch moves.  No full resolution
    copy is kept: :meth:`CubeRenderWorker.full_image` builds one (min-max normalised
    float32) from the frames when asked.  Wavelengths are in nm.

Threading:
    ``start()`` moves the worker to its own ``QThread``; a ``QTimer`` there
    calls ``_tick`` at 15 fps.  ``push_frame``, ``push_frames``, ``set_frames``,
    ``set_wavelengths``, ``set_rgb_bands``, ``request_spectrum``, ``reset`` and
    ``set_display_mapper`` may be called from the GUI thread at any time (state
    is guarded by a lock).  Results come back through the signals, which Qt
    delivers to the receiver's thread (queued to the GUI thread for widgets).

    A list given to ``set_frames`` is read in place on every tick while another
    thread may still append to it (e.g. the scan recorder): ``len`` and slicing
    of a list are atomic under the GIL, so no copy and no shared lock are needed.

Example:
    >>> import numpy as np
    >>> from PyQt5.QtCore import QCoreApplication                  # doctest: +SKIP
    >>> from modules.cube_preview import CubeRenderWorker          # doctest: +SKIP
    >>> app = QCoreApplication([])                                 # doctest: +SKIP
    >>> worker = CubeRenderWorker()                                # doctest: +SKIP
    >>> worker.rgb_ready.connect(lambda rgb, h, w: print(rgb.shape))  # doctest: +SKIP
    >>> worker.start()                                             # doctest: +SKIP
    >>> worker.push_frame(np.zeros((64, 100), np.uint16))          # doctest: +SKIP
"""

from __future__ import annotations

import logging
import threading

import numpy as np
from PyQt5.QtCore import QObject, QThread, QTimer, pyqtSignal, Qt

logger = logging.getLogger(__name__)

CUBE_PREVIEW_FPS = 15
CUBE_PREVIEW_INTERVAL_MS = int(1000 / CUBE_PREVIEW_FPS)

DISPLAY_MAX_COLUMNS = 1024      # display image width bound (about the canvas); wider scans are averaged down
STRETCH_SAMPLE_SIDE = 128       # percentiles from about 128 x 128 display pixels a channel
STRETCH_TOLERANCE = 0.02        # remap the whole display image when a limit moves this much of the span


def _sample_stride(size: int) -> int:
    """A power-of-two stride giving at most about STRETCH_SAMPLE_SIDE samples of ``size``:
    it changes only when ``size`` doubles, so the sampled pixels (and the limits) stay put
    while the scan grows."""
    stride = 1
    while size // stride > 2 * STRETCH_SAMPLE_SIDE:
        stride *= 2
    return stride


def display_step(lines: int) -> int:
    """Scan lines averaged into one display column for a scan of ``lines`` lines: the
    smallest power of two that keeps the display within :data:`DISPLAY_MAX_COLUMNS`."""
    step = 1
    while -(-lines // step) > DISPLAY_MAX_COLUMNS:
        step *= 2
    return step


def stretch_limits(image: np.ndarray, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel ``low`` / ``high`` percentiles (fractions 0..1) of an ``(h, w, 3)`` image,
    from a strided sample of at most ``(2 * STRETCH_SAMPLE_SIDE)`` squared pixels: ``(lo, hi)``
    float32 ``(3,)``, ``hi > lo`` always."""
    h, w = image.shape[:2]
    sample = image[::_sample_stride(h), ::_sample_stride(w)]
    sample = sample.reshape(-1, image.shape[2]).astype(np.float32, copy=False)
    lo, hi = np.percentile(sample, [low * 100.0, high * 100.0], axis=0).astype(np.float32)
    span = float(sample.max() - sample.min()) if sample.size else 0.0
    floor = span / 255.0 if span > 0 else 1e-6     # a flat channel: one display level
    hi = np.maximum(hi, lo + np.float32(floor))
    return lo, hi


def apply_stretch(image: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                  out: np.ndarray | None = None) -> np.ndarray:
    """``image`` ``(h, w, 3)`` mapped to uint8 so ``lo`` -> 0 and ``hi`` -> 255 per channel
    (clipped), into ``out`` when given."""
    scaled = image.astype(np.float32, copy=True)
    scaled -= lo
    scaled *= 255.0 / (hi - lo)
    np.clip(scaled, 0.0, 255.0, out=scaled)
    if out is None:
        return scaled.astype(np.uint8)
    out[...] = scaled
    return out


class CubeRenderWorker(QObject):
    """Worker that renders the growing RGB preview and spectra on a dedicated QThread.

    Create it on the GUI thread, connect the signals, then call :meth:`start`.
    Call :meth:`stop` before discarding it (it joins the thread, up to 2 s).

    Signals:
        rgb_ready(object, int, int): ``(rgb, h, w)``; ``rgb`` is the stretched uint8
            display image ``(h, ceil(w / display_step(w)), 3)`` (a copy), ``h`` slit rows,
            ``w`` frames rendered so far.  Emitted on every tick that has new frames,
            a band or a stretch change.
        frames_count_ready(int): number of frames received so far; emitted every
            tick while at least one frame is stored.
        spectrum_ready(object, object, int, int): ``(x_data, spectrum, x, y)`` for a
            pixel requested with :meth:`request_spectrum`; ``x_data`` is the
            wavelength array in nm (or ``arange(bands)`` if none/length mismatch),
            ``spectrum`` float32 ``(bands,)``, ``x`` the frame (scan) index and
            ``y`` the slit row.

    Takes no constructor arguments.
    """

    rgb_ready = pyqtSignal(object, int, int)          # (rgb, h, w)
    frames_count_ready = pyqtSignal(int)
    spectrum_ready = pyqtSignal(object, object, int, int)  # (x, y, spectrum, x, y)

    def __init__(self):
        super().__init__()

        # ★ ALL shared state protected by this lock
        self._lock = threading.Lock()

        self._frames: list[np.ndarray] = []
        self._wavelengths: np.ndarray | None = None
        self._rgb_bands: tuple[int, int, int] = (0, 0, 0)
        self._dirty = False
        self._epoch = 0  # bumped by reset() so the worker drops its cached image
        # what the display image holds (set under _lock by the worker thread)
        self._filled = 0                         # frames rendered
        self._raw_bands: tuple[int, int, int] | None = None   # (r, g, b) they were rendered with
        self._rendered_from: list | None = None  # the list the cached columns were rendered from
        self._seen_epoch = 0
        self._display_mapper = None  # ★ compatibility hook (unused internally)
        # display image (worker thread only)
        self._stretch = (0.02, 0.98)
        self._step = 1
        self._small: np.ndarray | None = None   # (h, DISPLAY_MAX_COLUMNS, 3) float32 column means
        self._disp: np.ndarray | None = None    # (h, DISPLAY_MAX_COLUMNS, 3) uint8 stretched
        self._groups = 0                        # display columns filled (last may be partial)
        self._limits: tuple[np.ndarray, np.ndarray] | None = None  # stretch the display was mapped with
        self._limits_for: tuple[float, float] | None = None        # ... and the percentiles it came from

        # pending spectrum request
        self._spec_request: tuple[int, int] | None = None

        self._timer: QTimer | None = None
        self._thread: QThread | None = None

    # ── lifecycle ─────────────────────────────────────────

    def start(self):
        """Move the worker to a new QThread and start its render timer (call from the GUI thread)."""
        self._thread = QThread()
        self.moveToThread(self._thread)
        self._thread.started.connect(self._on_thread_started)
        # emitted by the ending thread itself, so a direct connection runs on the thread that owns the timer
        self._thread.finished.connect(self._on_thread_finished, Qt.DirectConnection)
        self._thread.start()

    def _on_thread_started(self):
        self._timer = QTimer(self)
        self._timer.setInterval(CUBE_PREVIEW_INTERVAL_MS)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        logger.info("CubeRenderWorker started (%d fps)", CUBE_PREVIEW_FPS)

    def _on_thread_finished(self):
        """Stop the render timer before its thread is gone: destroying a running timer later, from the GUI thread,
        is what Qt warns about ("Timers cannot be stopped from another thread")."""
        if self._timer is not None:
            self._timer.stop()

    def stop(self):
        """Stop the timer and the thread (waits up to 2 s); call before discarding the worker."""
        # The timer lives in the worker thread and only that thread may stop it: _on_thread_finished does,
        # as ending the event loop alone leaves it running.
        if self._thread is None:
            return                      # already stopped (or never started): idempotent
        self._thread.quit()
        self._thread.wait(2000)
        self._thread = None

    # ── thread-safe public API (called from GUI/main thread) ───

    def push_frame(self, frame: np.ndarray):
        """Append one frame to the cube.

        Args:
            frame: 2-D ``(slit, wavelength)`` array.  Stored by reference (no copy) -
                the caller must not modify it afterwards.  Thread-safe.
        """
        with self._lock:
            self._frames.append(frame)
            self._dirty = True

    def push_frames(self, frames):
        """Append many frames at once.

        Args:
            frames: Iterable of 2-D ``(slit, wavelength)`` arrays, stored by reference
                (no copies).  Thread-safe.
        """
        with self._lock:
            self._frames.extend(frames)
            self._dirty = True

    def set_frames(self, frames: list):
        """Render from ``frames`` itself: a list its owner may keep appending to.

        The list is read by reference on every tick (never copied).  Columns already
        rendered from the previous list are kept for the leading frames both lists
        share (same objects), so a list cut at the end costs no re-render; otherwise
        the image is rendered again from frame 0.  Do not ``push_frame(s)`` into a list
        owned by someone else.  Thread-safe.

        Args:
            frames: List of 2-D ``(slit, wavelength)`` arrays.
        """
        with self._lock:
            self._frames = frames
            self._dirty = True

    def set_wavelengths(self, wl: np.ndarray | None):
        """Set the band wavelengths used for spectra.

        Args:
            wl: 1-D array in nm with one entry per spectral band, or ``None``.
        """
        with self._lock:
            self._wavelengths = wl

    def set_rgb_bands(self, r: int, g: int, b: int):
        """Choose the three spectral bands of the RGB composite (triggers a re-render).

        Args:
            r: Band index (column of a frame) for red.
            g: Band index for green.
            b: Band index for blue.  Indices are clamped to the frame width.
        """
        with self._lock:
            self._rgb_bands = (r, g, b)
            self._dirty = True

    def request_spectrum(self, x: int, y: int):
        """Ask for the spectrum of one pixel; answered via ``spectrum_ready`` on the next tick.

        Args:
            x: Frame (scan) index.
            y: Slit row index.
            Out-of-range requests are silently dropped.
        """
        with self._lock:
            self._spec_request = (x, y)

    def set_stretch(self, low: float, high: float):
        """Stretch each channel between its ``low`` and ``high`` percentiles (fractions 0..1);
        the image is mapped again on the next tick.  Thread-safe."""
        with self._lock:
            self._stretch = (float(low), float(high))
            self._dirty = True

    def full_image(self) -> np.ndarray | None:
        """The rendered frames at full resolution, min-max normalised to 0..1: float32
        ``(h, frames rendered, 3)`` built from the frames now (one pass over the scan), or
        ``None`` before the first frame.  Any thread."""
        with self._lock:
            frames, n, bands = self._rendered_from, self._filled, self._raw_bands
        if not frames or not n or bands is None:
            return None
        frames = frames[:n]
        h, w = frames[0].shape
        picks = [max(0, min(b, w - 1)) for b in bands]
        image = np.empty((h, len(frames), 3), np.float32)
        for x, f in enumerate(frames):
            image[:, x] = f[:, picks]
        vmin, vmax = float(image.min()), float(image.max())
        if vmax > vmin:
            image -= vmin
            image *= 1.0 / (vmax - vmin)
        else:
            image[...] = 0.0
        return image

    def set_display_mapper(self, mapper):
        """Compatibility hook: stores ``mapper`` but it is not used for rendering.

        Args:
            mapper: Ignored (display mapping is done in the GUI layer).
        """
        with self._lock:
            self._display_mapper = mapper

    def reset(self):
        """Discard all frames and cached images (call before a new scan; thread-safe)."""
        with self._lock:
            self._frames = []   # fresh list; references held by the worker stay valid
            self._epoch += 1
            self._dirty = False
            self._spec_request = None

    # ── internal tick (runs on worker thread) ──────────────

    def _tick(self):
        """Called every CUBE_PREVIEW_INTERVAL_MS on worker thread."""
        with self._lock:
            frames = self._frames
            n = len(frames)
            dirty = self._dirty
            bands = self._rgb_bands
            stretch = self._stretch
            spec_req = self._spec_request
            self._spec_request = None
            self._dirty = False
            if self._epoch != self._seen_epoch:
                self._seen_epoch = self._epoch
                self._small = None
                self._filled = 0
            # Band change or empty cache => refill from frame 0.
            if bands != self._raw_bands or self._small is None:
                self._filled = 0
            if frames is not self._rendered_from:
                # Another list (set_frames): keep the columns of the frames both share.
                old, shared = self._rendered_from or [], 0
                limit = min(self._filled, n, len(old))
                while shared < limit and old[shared] is frames[shared]:
                    shared += 1
                self._filled = shared
                self._rendered_from = frames
            start = self._filled
            self._filled = n
            self._raw_bands = bands

        if n == 0:
            return

        # emit frame count
        self.frames_count_ready.emit(n)

        # ── RGB composite (incremental: only the new frames are read) ──
        if dirty or start < n:
            self._render_rgb(frames, start, n, bands, stretch)

        # ── spectrum request ──
        if spec_req is not None:
            self._render_spectrum(frames[:n], spec_req)

    def _render_rgb(self, frames: list, start: int, n: int, bands: tuple[int, int, int],
                    stretch: tuple[float, float] = (0.02, 0.98)):
        """Bring the display image up to ``frames[:n]`` (frames from ``start`` on are new) and
        emit it.  Cost: the new frames, plus at most one pass over the bounded display image."""
        try:
            sample = frames[0]
            if sample.ndim != 2 or sample.size == 0:
                return
            display = self._update_display(frames, start, n, bands, stretch)
            self.rgb_ready.emit(display, sample.shape[0], n)
        except Exception as e:
            logger.warning("RGB render error: %s", e)

    def _update_display(self, frames: list, changed_from: int, filled: int,
                        bands: tuple[int, int, int], stretch: tuple[float, float]) -> np.ndarray:
        """Bring the display image up to ``frames[:filled]`` (lines from ``changed_from`` on
        are new) and return a copy of it."""
        h, w = frames[0].shape
        picks = [max(0, min(b, w - 1)) for b in bands]
        step = display_step(filled)
        if self._small is None or self._small.shape[0] != h:
            changed_from = 0
            self._small = np.empty((h, DISPLAY_MAX_COLUMNS, 3), np.float32)
            self._disp = np.empty((h, DISPLAY_MAX_COLUMNS, 3), np.uint8)
            self._groups, self._step, self._limits = 0, step, None
        small, s = self._small, self._step
        # display column g holds lines [g*s, (g+1)*s): kept when all of them are older than changed_from
        valid = min(changed_from // s, self._groups)
        remap = step != s
        if step > s:
            while s < step:                     # the scan outgrew the width: merge whole pairs
                pairs = valid // 2
                small[:, :pairs] = 0.5 * (small[:, 0:2 * pairs:2] + small[:, 1:2 * pairs:2])
                s, valid = s * 2, pairs
        elif step < s:
            s, valid = step, 0                  # the scan was cut below a step: average again
        self._step = s
        groups = -(-filled // s)
        for g in range(valid, groups):          # the new lines (and the partial column they fill)
            a, b = g * s, min((g + 1) * s, filled)
            if b - a == 1:
                small[:, g] = frames[a][:, picks]
            else:
                lines = np.stack([f[:, picks] for f in frames[a:b]]).astype(np.float32, copy=False)
                np.mean(lines, axis=0, out=small[:, g])
        self._groups = groups
        lo, hi = stretch_limits(small[:, :groups], *stretch)
        if self._limits is not None and not remap and stretch == self._limits_for:
            old_lo, old_hi = self._limits
            tol = STRETCH_TOLERANCE * (old_hi - old_lo)
            remap = bool(np.any(np.abs(lo - old_lo) > tol) or np.any(np.abs(hi - old_hi) > tol))
        else:
            remap = True
        first = valid
        if remap:
            self._limits, self._limits_for, first = (lo, hi), stretch, 0
        lo, hi = self._limits
        if first < groups:
            apply_stretch(small[:, first:groups], lo, hi, out=self._disp[:, first:groups])
        return self._disp[:, :groups].copy()

    def _render_spectrum(
        self,
        frames: list[np.ndarray],
        spec_req: tuple[int, int],
    ):
        """Extract spectrum at (x, y) and emit."""
        try:
            x, y = spec_req
            if not frames:
                return

            sample = frames[0]
            if sample.ndim != 2:
                return

            h, w = sample.shape  # h = spatial, w = spectral bands

            # ★ FIX: x is frame index, check against len(frames) not w
            if not (0 <= y < h and 0 <= x < len(frames)):
                return

            # cube[y, x, :] == frames[x][y, :]; read one row, never stack the scan.
            spectrum = np.asarray(frames[x][y, :]).astype(np.float32)

            if self._wavelengths is not None and len(self._wavelengths) == len(spectrum):
                x_data = self._wavelengths
            else:
                x_data = np.arange(len(spectrum), dtype=np.float32)

            self.spectrum_ready.emit(x_data, spectrum, x, y)

        except Exception as e:
            logger.warning("Spectrum render error: %s", e)