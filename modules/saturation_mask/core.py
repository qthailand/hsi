"""Raw saturation masks, carried through the correction pipeline to the recorded bands (CPU reference).

A raw pixel that clipped is found before any correction (``raw >= level``) and followed through
the same stages the intensities go through, with a logical OR instead of a weighted sum:

1. **Raw detection** (:func:`detect_raw`): ``clipped`` = ``raw >= level`` (the camera's full
   scale, ``backend.saturation_level()``), ``near`` = ``raw >= near_ratio * level`` (clipped
   included). Sensor orientation.
2. **Hot-pixel repair** (:func:`hot_pixel_mask`): with the correction on, a hot pixel takes the
   OR of the valid neighbours its repair averages (``_hot_ys/_hot_xs/_hot_valid`` of the same
   dark reference); its own raw value no longer counts. Off: unchanged.
3. **Geometry** (:class:`GeometryMask`): orientation and the smile (+ keystone) remap. An output
   pixel is affected when any source tap with a non-zero weight reads a masked pixel (OpenCV's
   own 1/32 fixed-point tables, :func:`tap_support`); ``'nearest'`` follows the model's own
   ``apply_native`` (whose fixed-point path differs from :func:`prepare_maps`).
4. **Lambda binning** (:func:`bin_masks`): a band is affected when any corrected pixel in its
   ``iL:iR`` columns is (the binner's own boundaries, overlaps included; a subset binner gives
   the subset's bands). The smile border is left out by the binner subset, not cropped here.
5. **Keystone rows**: ``row_crop`` ``(top, bottom)`` as the intensity frames are cropped.

Fractions:
    ``raw_clipped_fraction`` - share of the raw frame's pixels that clipped (frame level: after
    a remap a raw pixel has no footprint inside one band). ``affected_fraction`` - per slit row
    and band, the share of the band's ``w`` corrected pixels that are affected (0..1).

The intensities are never touched: everything here reads the calibration, the dark reference
and the binner the intensity pipeline uses, and writes new boolean arrays.
"""
from __future__ import annotations

import functools
import logging
import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numba
import numpy as np
from numba import njit, prange

logger = logging.getLogger(__name__)

#: Share of the full scale at and above which a raw pixel is near saturation.
NEAR_RATIO = 0.98
#: How a band is judged: any source pixel with a non-zero weight that clipped.
POLICY = "any contributing tap"
#: Taps of each interpolation, and the first tap's offset from the fixed-point base pixel.
TAPS = {"nearest": (1, 0), "linear": (2, 0), "cubic": (4, 1), "lanczos": (8, 3)}
_FLAGS = {"nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC,
          "lanczos": cv2.INTER_LANCZOS4}
_TAB = 32                                  # OpenCV INTER_TAB_SIZE: fractions in 1/32 pixel


# ── 1. raw detection ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class RawSaturation:
    """Raw-frame masks of one frame (sensor orientation, read-only).

    Attributes:
        clipped: ``bool`` ``raw >= level``.
        near: ``bool`` ``raw >= near_ratio * level`` (``clipped`` included).
        level: Full scale used (counts).
        near_ratio: Share of ``level`` that counts as near saturation.
        raw_clipped_fraction, raw_near_fraction: Share of the frame's pixels in each mask.
    """

    clipped: np.ndarray
    near: np.ndarray
    level: int
    near_ratio: float
    raw_clipped_fraction: float
    raw_near_fraction: float

    def any(self) -> bool:
        """Whether any pixel is near saturation (or clipped); ``False``: the fast path."""
        return self.raw_near_fraction > 0


def detect_raw(raw, level, near_ratio: float = NEAR_RATIO, counts=None) -> RawSaturation:
    """Clipped and near-saturated pixels of a raw sensor frame.

    Args:
        raw: 2-D raw frame (any numeric dtype); not modified.
        level: The camera's full scale (``backend.saturation_level()``), > 0.
        near_ratio: Share of ``level`` that counts as near saturation, in ``(0, 1]``.
        counts: ``(clipped, near)`` of this frame against the same ``level`` and ``near_ratio``
            when already counted (:func:`.count.count_saturated`, the basic detection): no
            frame is read for a frame with nothing near saturation, and the masks of the others
            are built without counting them again.

    Returns:
        RawSaturation: read-only masks; with nothing near saturation both masks are the same
        all-False array (one comparison over the frame).

    Raises:
        ValueError: ``raw`` is not 2-D, ``level`` is not positive or ``near_ratio`` out of range.
    """
    raw, level, near_ratio, threshold, counts = _checked(raw, level, near_ratio, counts)
    if counts is not None:
        n_clipped, n_near = counts
    if raw.size == 0 or (n_near == 0 if counts is not None else raw.max() < threshold):
        empty = _zeros(raw.shape, np.bool_)             # fast path: no mask built
        return RawSaturation(empty, empty, level, near_ratio, 0.0, 0.0)
    near = raw >= threshold
    if counts is None:
        n_near = int(np.count_nonzero(near))
    if counts is not None and n_clipped == n_near:
        clipped = near                                  # every near pixel clipped: one mask
    else:
        clipped = raw >= level
        if counts is None:
            n_clipped = int(np.count_nonzero(clipped))
        if n_clipped == n_near:
            clipped = near
    clipped.setflags(write=False)
    near.setflags(write=False)
    size = float(raw.size)
    return RawSaturation(clipped, near, level, near_ratio, n_clipped / size, n_near / size)


def _checked(raw, level, near_ratio, counts):
    """:func:`detect_raw`'s arguments checked: ``(raw, level, near_ratio, threshold, counts)``."""
    raw = np.asarray(raw)
    if raw.ndim != 2:
        raise ValueError(f"raw frame must be 2-D, got shape {raw.shape}")
    level = int(level)
    near_ratio = float(near_ratio)
    if level <= 0:
        raise ValueError(f"saturation level must be positive, got {level}")
    if not 0.0 < near_ratio <= 1.0:
        raise ValueError(f"near_ratio must be in (0, 1], got {near_ratio}")
    if counts is not None:
        n_clipped, n_near = (int(v) for v in counts)
        if not 0 <= n_clipped <= n_near <= raw.size:
            raise ValueError(f"counts {counts} do not fit a frame of {raw.size} pixels")
        counts = (n_clipped, n_near)
    return raw, level, near_ratio, near_ratio * level, counts


# ── levels: both masks in one uint8 image (the fast path) ────────────────
#
# ``clipped`` is inside ``near``, so one uint8 image holds both: 0 = neither, 1 = near only,
# 2 = clipped. Every stage is an OR over the pixels it reads, and on these levels the OR of both
# masks at once is the maximum (any clipped -> 2, else any near -> 1, else 0). ``row_any`` marks
# the rows with a non-zero level, so the stages skip the (usually many) rows with nothing.

@njit(cache=True, nogil=True)
def _detect_row(row, threshold, level, out):
    """One row of :func:`_detect_levels`: ``(clipped, near)`` pixels."""
    n_near = 0
    n_clip = 0
    for c in range(row.shape[0]):
        v = row[c]
        if v >= threshold:
            n_near += 1
            if v >= level:
                n_clip += 1
                out[c] = 2
            else:
                out[c] = 1
        else:
            out[c] = 0
    return n_clip, n_near


@njit(parallel=True, cache=True, nogil=True)
def _detect_levels(raw, threshold, level, levels, row_any, near_rows, clip_rows):
    """Levels of a raw frame into ``levels``, the rows with any into ``row_any``; returns the
    clipped / near pixel counts (``near_rows`` / ``clip_rows``: per-row scratch)."""
    for r in prange(raw.shape[0]):
        counted = _detect_row(raw[r], threshold, level, levels[r])
        clip_rows[r] = counted[0]
        near_rows[r] = counted[1]
        row_any[r] = counted[1] > 0
    return clip_rows.sum(), near_rows.sum()


def _hot_levels(levels, row_any, hot, enabled: bool) -> None:
    """:func:`hot_pixel_mask` on levels, in place: a hot pixel takes the highest level of its
    valid neighbours (read before any is repaired); ``row_any`` follows."""
    coords = getattr(hot, "_hot_coords", None) if hot is not None else None
    if not enabled or coords is None or len(coords) == 0:
        return
    neighbours = np.where(hot._hot_valid, levels[hot._hot_ys, hot._hot_xs], 0)
    values = (neighbours.max(axis=1) if neighbours.shape[1] else np.zeros(len(coords))).astype(np.uint8)
    levels[coords[:, 0], coords[:, 1]] = values
    row_any[coords[values > 0, 0]] = True       # a repaired pixel emptied can leave a row flagged: only slower


@njit(cache=True, nogil=True)
def _remap_row(levels, row_any, x0, y0, moves_x, moves_y, taps, origin, out):
    """One output row of :func:`_remap_levels` (every pixel written); whether it has any."""
    rows, cols = levels.shape
    found = False
    for c in range(out.shape[0]):
        bx = x0[c]
        by = y0[c]
        sx0, nx = bx, 1
        if moves_x[c]:
            sx0, nx = bx - origin, taps
        sy0, ny = by, 1
        if moves_y[c]:
            sy0, ny = by - origin, taps
        best = 0
        for j in range(ny):
            sy = sy0 + j
            if sy < 0 or sy >= rows or not row_any[sy]:
                continue
            for k in range(nx):
                sx = sx0 + k
                if 0 <= sx < cols:
                    v = levels[sy, sx]
                    if v > best:
                        best = v
        out[c] = best
        if best:
            found = True
    return found


@njit(parallel=True, cache=True, nogil=True)
def _remap_levels(levels, row_any, x0, y0, moves_x, moves_y, taps, origin, row_lo, row_hi, cum, out, out_any):
    """:meth:`GeometryMask._remap_dilated` on levels, into ``out`` / ``out_any``: each output is
    the highest level of its source window (``taps`` wide from ``base - origin`` along an axis
    whose fraction is non-zero, the base pixel alone along the other), outside the frame 0.

    ``row_lo`` / ``row_hi``: the source rows each output row can read (empty when ``lo > hi``);
    an output row none of whose source rows holds a level is cleared without being read
    (``cum``: scratch of ``rows + 1``, the running count of source rows with any)."""
    cum[0] = 0
    for r in range(levels.shape[0]):
        cum[r + 1] = cum[r] + (1 if row_any[r] else 0)
    for r in prange(x0.shape[0]):
        lo = row_lo[r]
        hi = row_hi[r]
        if hi < lo or cum[hi + 1] - cum[lo] == 0:
            out[r, :] = 0
            out_any[r] = False
        else:
            out_any[r] = _remap_row(levels, row_any, x0[r], y0[r], moves_x[r], moves_y[r], taps, origin, out[r])


@njit(cache=True, nogil=True)
def _bin_row(row, il, ir, width, near_hit, near_fraction, clip_hit, clip_fraction):
    """One row of :func:`_bin_levels`."""
    for k in range(il.shape[0]):
        n_near = 0
        n_clip = 0
        for j in range(il[k], ir[k]):
            v = row[j]
            if v:
                n_near += 1
                if v == 2:
                    n_clip += 1
        if n_near:
            near_hit[k] = True
            near_fraction[k] = n_near / width[k]
            if n_clip:
                clip_hit[k] = True
                clip_fraction[k] = n_clip / width[k]


@njit(parallel=True, cache=True, nogil=True)
def _bin_levels(levels, row_any, top, il, ir, width, near_hit, near_fraction, clip_hit, clip_fraction):
    """:func:`bin_masks` of both masks from levels, for rows ``top : top + len(near_hit)`` (the
    keystone crop), into the given all-zero outputs."""
    for i in prange(near_hit.shape[0]):
        r = i + top
        if row_any[r]:
            _bin_row(levels[r], il, ir, width, near_hit[i], near_fraction[i], clip_hit[i], clip_fraction[i])


class _NumbaThreads:
    """``numba.set_num_threads(n)`` for a block, restored after (the setting is thread-local)."""

    def __init__(self, threads: int):
        self.threads = threads

    def __enter__(self):
        self.previous = numba.get_num_threads()
        numba.set_num_threads(self.threads)

    def __exit__(self, *exc):
        numba.set_num_threads(self.previous)


# ── 2. hot-pixel repair ──────────────────────────────────────────────────

def hot_pixel_mask(mask, hot, enabled: bool) -> np.ndarray:
    """``mask`` after the hot-pixel repair the intensity pipeline applies.

    Args:
        mask: 2-D ``bool`` raw mask (sensor orientation); not modified.
        hot: The dark reference the frame is corrected with (``_hot_coords``, ``_hot_ys``,
            ``_hot_xs``, ``_hot_valid`` of ``modules.dark``), or ``None``.
        enabled: Whether dark / hot correction is applied to the frame.

    Returns:
        numpy.ndarray: a new ``bool`` array; with the repair on, each hot pixel is the OR of
        its valid neighbours (none valid: ``False``, the repair reads no pixel).
    """
    out = np.array(mask, dtype=bool, copy=True)
    coords = getattr(hot, "_hot_coords", None) if hot is not None else None
    if not enabled or coords is None or len(coords) == 0:
        return out
    neighbours = np.asarray(mask, dtype=bool)[hot._hot_ys, hot._hot_xs] & hot._hot_valid
    out[coords[:, 0], coords[:, 1]] = neighbours.any(axis=1)
    return out


# ── 3. geometry ──────────────────────────────────────────────────────────

@functools.lru_cache(maxsize=None)
def tap_weights(interp: str) -> np.ndarray:
    """OpenCV's own 1-D interpolation weights: ``float32 (32, taps)``, one row per 1/32 fraction.

    Measured with ``cv2.remap`` on unit impulses, like
    :func:`modules.preprocessing.maps.horizontal_table`, but with every tap of the kernel
    (Lanczos4: 8). Read-only, cached.
    """
    taps, origin = TAPS[interp]
    if taps == 1:
        weights = np.ones((_TAB, 1), dtype=np.float32)
    else:
        x = (origin + np.arange(_TAB, dtype=np.float32) / _TAB).reshape(1, _TAB)
        y = np.zeros_like(x)
        weights = np.stack([cv2.remap(np.eye(taps, dtype=np.float32)[k:k + 1], x, y, _FLAGS[interp],
                                      borderMode=cv2.BORDER_CONSTANT)[0] for k in range(taps)], axis=1)
    weights = np.ascontiguousarray(weights, dtype=np.float32)
    weights.setflags(write=False)
    return weights


@functools.lru_cache(maxsize=None)
def tap_support(interp: str) -> np.ndarray:
    """``bool (32, taps)``: the taps of each 1/32 fraction whose weight is exactly non-zero."""
    support = tap_weights(interp) != 0
    support.setflags(write=False)
    return support


class GeometryMask:
    """Orientation + smile (+ keystone) remap of masks, for one model and orientation.

    Built once per ``(calibration, inverted, shape)`` (the maps and the source tables are cached);
    :meth:`apply` then runs per frame.

    Args:
        calibration: The smile model the intensities are remapped with (``interp``,
            ``image_shape``, and ``map_x``/``_get_map_y()`` or, for ``'nearest'``,
            ``apply_native``), or ``None`` (orientation only).
        inverted: Whether the slit axis is flipped (as the intensity pipeline's ``inverted``).
        shape: ``(rows, columns)`` of the raw frames.

    Raises:
        ValueError: The model's ``image_shape`` is not ``shape``.
        KeyError: Unknown interpolation.
    """

    #: Use the per-tap reference loop instead of the dilation form (tests compare the two).
    reference_loop = False

    def __init__(self, calibration, inverted: bool, shape: Tuple[int, int]):
        self.calibration = calibration
        self.inverted = bool(inverted)
        self.shape = (int(shape[0]), int(shape[1]))
        self.interp = None if calibration is None else str(calibration.interp)
        if calibration is not None and tuple(int(v) for v in calibration.image_shape) != self.shape:
            raise ValueError(f"Smile model {tuple(calibration.image_shape)} does not match frames {self.shape}")
        self._source = None              # nearest: CV_16SC2 map of the pixel each output copies
        self._fixed = self._fractions = None
        if calibration is None:
            return
        if self.interp == "nearest":
            self._source = self._nearest_sources()
            return
        if self.interp not in TAPS:
            raise KeyError(self.interp)
        from modules.preprocessing.maps import prepare_maps
        _x, _y, fixed, fractions, _flag = prepare_maps(calibration, self.inverted)
        self._fixed = np.ascontiguousarray(fixed[..., 0], dtype=np.int32), \
            np.ascontiguousarray(fixed[..., 1], dtype=np.int32)
        fractions = np.zeros(self.shape, np.uint16) if fractions is None else np.asarray(fractions)
        self._fractions = (np.asarray(fractions & (_TAB - 1), dtype=np.intp),
                           np.asarray((fractions >> 5) & (_TAB - 1), dtype=np.intp))
        # Dilation form: every tap table here is "all taps" for a non-zero fraction and "the base
        # pixel only" for fraction 0, so the OR over the taps is a dilation (K wide along each axis
        # whose fraction is non-zero) read at the base pixel. Checked, else the reference loop.
        taps, origin = TAPS[self.interp]
        support = tap_support(self.interp)
        base_only = np.zeros(taps, dtype=bool)
        base_only[origin] = True
        self._separable = bool(np.array_equal(support[0], base_only) and support[1:].all())
        pad = taps + 1
        self._pad = pad
        xy = np.stack([self._fixed[0] + pad, self._fixed[1] + pad], axis=-1)
        limit = np.iinfo(np.int16)
        self._base_map = np.clip(xy, limit.min, limit.max).astype(np.int16)   # beyond: border 0
        fx, fy = self._fractions
        self._moves_x = np.ascontiguousarray(fx != 0)
        self._moves_y = np.ascontiguousarray(fy != 0)
        self._any_y = bool(self._moves_y.any())
        # Source rows each output row can read (levels: rows without a source level are skipped)
        h = self.shape[0]
        y0 = self._fixed[1]
        lo = np.where(self._moves_y, y0 - origin, y0).min(axis=1)
        hi = np.where(self._moves_y, y0 - origin + taps - 1, y0).max(axis=1)
        lo, hi = np.clip(lo, 0, h - 1), np.clip(hi, -1, h - 1)
        empty = (hi < 0) | (lo > hi)
        self._row_lo = np.ascontiguousarray(np.where(empty, 1, lo), dtype=np.int64)
        self._row_hi = np.ascontiguousarray(np.where(empty, 0, hi), dtype=np.int64)
        self._out = self._out_any = self._cum = None    # apply_levels buffers (allocated on first use)

    def _nearest_sources(self):
        """The pixel every output copies (a ``CV_16SC2`` map, -1 outside), read through the
        model's ``apply_native`` on row / column index images."""
        h, w = self.shape
        if h >= 32767 or w >= 32767:
            raise ValueError("frames too large for the nearest source map")
        rows, cols = np.indices((h, w), dtype=np.uint16)
        # ``apply_native`` takes the oriented frame; 0 marks the border fill (sources are 1-based)
        got_r = np.asarray(self.calibration.apply_native(np.ascontiguousarray(rows + 1)), dtype=np.int32) - 1
        got_c = np.asarray(self.calibration.apply_native(np.ascontiguousarray(cols + 1)), dtype=np.int32) - 1
        inside = (got_r >= 0) & (got_c >= 0)
        return np.stack([np.where(inside, got_c, -1), np.where(inside, got_r, -1)], axis=-1).astype(np.int16)

    def apply(self, mask) -> np.ndarray:
        """The corrected-frame mask: True where an output pixel reads a masked raw pixel.

        Args:
            mask: ``bool`` ``shape`` mask in sensor orientation (after :func:`hot_pixel_mask`);
                not modified.

        Returns:
            numpy.ndarray: new ``bool`` array of ``shape`` (the corrected frame's layout).
        """
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.shape:
            raise ValueError(f"mask {mask.shape} does not match {self.shape}")
        if self.calibration is None:
            return np.array(mask[::-1] if self.inverted else mask, copy=True, order="C")
        if not mask.any():
            return np.zeros(self.shape, dtype=bool)
        if self._source is not None:
            oriented = np.ascontiguousarray(mask[::-1] if self.inverted else mask, dtype=np.uint8)
            return cv2.remap(oriented, self._source, None, cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        if self.reference_loop or not self._separable:
            return self._remap_or(mask)
        return self._remap_dilated(mask)

    @property
    def uses_taps(self) -> bool:
        """Whether :meth:`apply_levels` reads tap windows (a smile model with a dilation-form tap
        table): the form :meth:`tap_tables` describes and the GPU mask runs."""
        return (self.calibration is not None and self._source is None and not self.reference_loop
                and bool(getattr(self, "_separable", False)))

    def tap_tables(self):
        """``(x0, y0, moves_x, moves_y, taps, origin)`` of the tap-window form (:attr:`uses_taps`):
        each output's base source pixel (int32), whether its window spans ``taps`` along x / y."""
        taps, origin = TAPS[self.interp]
        return self._fixed[0], self._fixed[1], self._moves_x, self._moves_y, taps, origin

    def apply_levels(self, levels, row_any):
        """:meth:`apply` of both masks at once (see ``_detect_levels``).

        Args:
            levels: ``uint8`` ``shape`` levels in sensor orientation (0 / 1 near / 2 clipped);
                not modified.
            row_any: ``bool (rows,)``: rows of ``levels`` that may hold a non-zero level.

        Returns:
            tuple: ``(levels, row_any)`` in the corrected frame's layout. In the tap-window form
            these are this object's own buffers, overwritten by the next call (read them first);
            otherwise new arrays, or ``levels`` itself when nothing moves.
        """
        if levels.shape != self.shape:
            raise ValueError(f"levels {levels.shape} do not match {self.shape}")
        if self.calibration is None:
            if not self.inverted:
                return levels, row_any
            return np.ascontiguousarray(levels[::-1]), np.ascontiguousarray(row_any[::-1])
        if self._source is not None:
            oriented = np.ascontiguousarray(levels[::-1] if self.inverted else levels)
            out = cv2.remap(oriented, self._source, None, cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            return out, out.any(axis=1)
        if self.reference_loop or not self._separable:
            near, clipped = self.apply(levels >= 1), self.apply(levels >= 2)
            out = near.view(np.uint8) + clipped.view(np.uint8)
            return out, near.any(axis=1)
        taps, origin = TAPS[self.interp]
        if self._out is None:
            self._out = np.empty(self.shape, dtype=np.uint8)
            self._out_any = np.empty(self.shape[0], dtype=np.bool_)
            self._cum = np.empty(self.shape[0] + 1, dtype=np.int64)
        _remap_levels(levels, row_any, self._fixed[0], self._fixed[1], self._moves_x, self._moves_y, taps, origin,
                      self._row_lo, self._row_hi, self._cum, self._out, self._out_any)
        return self._out, self._out_any

    def _remap_dilated(self, mask):
        """The OR over the taps as dilations read at each output's base pixel (see ``__init__``)."""
        h, w = self.shape
        taps, origin = TAPS[self.interp]
        pad = self._pad
        padded = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.uint8)
        padded[pad:pad + h, pad:pad + w] = mask

        def read(image):
            """``image`` (padded) at every output's base pixel; outside: 0."""
            return cv2.remap(image, self._base_map, None, cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)

        def dilate(kw, kh):
            """OR over a ``kh`` x ``kw`` tap window starting ``origin`` before each pixel."""
            return cv2.dilate(padded, np.ones((kh, kw), np.uint8),
                              anchor=(origin if kw > 1 else 0, origin if kh > 1 else 0),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0)

        out = np.where(self._moves_x, read(dilate(taps, 1)), read(padded))
        if self._any_y:
            both = read(dilate(taps, taps))
            column = read(dilate(1, taps))
            out = np.where(self._moves_y, np.where(self._moves_x, both, column), out)
        return out

    def _remap_or(self, mask):
        """Reference: OR over the source taps with a non-zero weight, tap by tap (the flip is in
        the maps, as for the intensities)."""
        h, w = self.shape
        taps, origin = TAPS[self.interp]
        x0, y0 = self._fixed
        fx, fy = self._fractions
        # candidates: outputs whose whole tap window holds a masked pixel (a dilation), checked exactly
        padded = np.zeros((h + 2 * taps, w + 2 * taps), dtype=np.uint8)
        padded[taps:taps + h, taps:taps + w] = mask
        window = cv2.dilate(padded, np.ones((taps, taps), np.uint8), anchor=(origin, origin),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
        by = np.clip(y0 + taps, 0, h + 2 * taps - 1)
        bx = np.clip(x0 + taps, 0, w + 2 * taps - 1)
        candidate = window[by, bx].astype(bool)
        out = np.zeros(self.shape, dtype=bool)
        if not candidate.any():
            return out
        iy, ix = np.nonzero(candidate)
        cy, cx = y0[iy, ix], x0[iy, ix]
        sy_frac, sx_frac = fy[iy, ix], fx[iy, ix]
        support = tap_support(self.interp)
        hit = np.zeros(iy.size, dtype=bool)
        for j in range(taps):
            row_ok = support[sy_frac, j]
            if not row_ok.any():
                continue
            sy = cy - origin + j
            row_ok &= (sy >= 0) & (sy < h)
            for k in range(taps):
                ok = row_ok & support[sx_frac, k]
                if not ok.any():
                    continue
                sx = cx - origin + k
                ok &= (sx >= 0) & (sx < w)
                idx = np.nonzero(ok & ~hit)[0]
                if idx.size:
                    hit[idx] |= mask[sy[idx], sx[idx]]
        out[iy[hit], ix[hit]] = True
        return out


# ── 4. lambda binning ────────────────────────────────────────────────────

def bin_masks(mask, binner) -> Tuple[np.ndarray, np.ndarray]:
    """Bands of a corrected-frame mask, with the binner's own boundaries.

    Args:
        mask: ``bool (rows, binner.v_)`` corrected-frame mask; not modified.
        binner: Fitted ``LambdaBinner`` (or a subset of one): ``iL``, ``iR``, ``w``, ``v_``.

    Returns:
        tuple: ``(any, affected_fraction)`` - ``bool (rows, n_bins)`` (a band is affected when
        any of its ``iL:iR`` pixels is) and ``float32 (rows, n_bins)`` (that count / ``w``).

    Raises:
        ValueError: The binner is fitted for another width.
    """
    mask = np.asarray(mask, dtype=bool)
    if int(binner.v_) != mask.shape[1]:
        raise ValueError(f"Binner fitted for {binner.v_} spectral pixels, mask has {mask.shape[1]}")
    il = np.ascontiguousarray(binner.iL, dtype=np.int32)
    ir = np.ascontiguousarray(binner.iR, dtype=np.int32)
    width = np.ascontiguousarray(binner.w, dtype=np.int32)
    return _bin_any_count(np.ascontiguousarray(mask.view(np.uint8)), il, ir, width)


@njit(parallel=True, cache=True)
def _bin_any_count(mask, il, ir, width):
    """Per row and bin: any masked pixel in ``il:ir``, and their share of ``width`` (the
    binner's loop, with a count instead of a rounded mean)."""
    rows, cols = mask.shape
    n_bins = il.shape[0]
    hit = np.zeros((rows, n_bins), dtype=np.bool_)
    fraction = np.zeros((rows, n_bins), dtype=np.float32)
    for r in prange(rows):
        if mask[r].max() == 0:
            continue
        for k in range(n_bins):
            count = 0
            for j in range(il[k], ir[k]):
                count += mask[r, j]
            if count:
                hit[r, k] = True
                fraction[r, k] = count / width[k]
    return hit, fraction


def crop_rows(values, row_crop: Tuple[int, int]):
    """``values`` without ``row_crop`` ``(top, bottom)`` slit rows (the keystone margin the
    intensity frames are cropped by, ``keystone_row_margin``); unchanged for ``(0, 0)``."""
    top, bottom = (max(0, int(v)) for v in row_crop)
    if top + bottom <= 0:
        return values
    return values[top:values.shape[0] - bottom]


# ── the whole frame ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class FrameSaturation:
    """Saturation of one recorded frame, in the layout of its binned intensities.

    Attributes:
        clipped_mask: ``bool (rows, bands)`` bands any clipped raw pixel contributes to.
        near_saturation_mask: ``bool (rows, bands)`` the same for near saturation (clipped included).
        affected_fraction: ``float32 (rows, bands)`` share of each band's corrected pixels
            affected by clipping (0..1).
        near_affected_fraction: The same for near saturation.
        raw_clipped_fraction, raw_near_fraction: Shares of the raw frame (frame level).
        level, near_ratio: Thresholds used. policy: :data:`POLICY`.
    """

    clipped_mask: np.ndarray
    near_saturation_mask: np.ndarray
    affected_fraction: np.ndarray
    near_affected_fraction: np.ndarray
    raw_clipped_fraction: float
    raw_near_fraction: float
    level: int
    near_ratio: float
    policy: str = POLICY

    def any_clipped(self) -> bool:
        """Whether any band of the frame is affected by a clipped raw pixel."""
        return self.raw_clipped_fraction > 0 and bool(self.clipped_mask.any())


class _NoProfiler:
    def time(self, _name):
        return nullcontext()


@functools.lru_cache(maxsize=8)
def _zeros(shape, dtype):
    out = np.zeros(shape, dtype=dtype)
    out.setflags(write=False)
    return out


class SaturationPropagator:
    """Raw frame -> :class:`FrameSaturation`, with the stages of the intensity pipeline.

    Keeps one :class:`GeometryMask` (rebuilt when the model, the orientation or the frame shape
    changes) and its own work buffers. One instance per processing thread.

    The levels pass (:attr:`fast`) runs on the GPU (:mod:`.gpu`, CuPy) when :attr:`device` allows
    it, the model uses tap windows (:attr:`GeometryMask.uses_taps`) and the frame was counted
    (``counts``); before the GPU is used for a model / binner / hot-pixel set it must give the
    CPU's result on a check frame, else the CPU is used from then on (:attr:`gpu_reason`).

    Profiling spans (``profiler.time(name)``): CPU ``sat_detect``, ``sat_hot``, ``sat_remap``,
    ``sat_bin``; GPU ``sat_gpu`` (upload, the kernels and the download); frames with nothing
    near saturation stop after ``sat_detect``.
    """

    #: Both masks in one pass on uint8 levels; ``False``: the bool-mask stages one by one (the
    #: reference the tests compare it with).
    fast = True
    #: Where the levels pass runs: ``'auto'`` (GPU when available and checked, else CPU),
    #: ``'cpu'``, or ``'gpu'`` (as ``'auto'`` but a GPU failure is raised: tests).
    device = "auto"

    def __init__(self, near_ratio: float = NEAR_RATIO):
        self.near_ratio = float(near_ratio)
        self._geometry: Optional[GeometryMask] = None
        self._geometry_key = None
        self._buffers = None                 # (shape, levels, row_any, near_rows, clip_rows)
        self._threads = 1
        self._bins = None                    # (binner, il, ir, w) as int32
        self._gpu = None                     # GpuLevels; False once the GPU is not used
        self._gpu_checked = None             # what the last passed GPU check covered
        #: Why the GPU is not used (empty while it is, or before it was tried).
        self.gpu_reason = ""

    @property
    def on_gpu(self) -> bool:
        """Whether the last frames with saturation were masked on the GPU."""
        return bool(self._gpu) and self._gpu_checked is not None

    def geometry(self, calibration, inverted: bool, shape) -> GeometryMask:
        """The cached :class:`GeometryMask` for these settings (built on first use)."""
        key = (id(calibration), bool(inverted), tuple(shape))
        if key != self._geometry_key or self._geometry is None or self._geometry.calibration is not calibration:
            self._geometry = GeometryMask(calibration, inverted, shape)
            self._geometry_key = key
        return self._geometry

    def warm_up(self, dtypes=(np.uint16, np.uint8)) -> None:
        """Compile (or load from the caches) the CPU kernels and, unless :attr:`device` is
        ``'cpu'``, the GPU kernels, before the first frame. Call on the processing thread."""
        from .count import THREADS_BY_PIXELS
        pool = sorted({min(max(1, int(t)), numba.config.NUMBA_NUM_THREADS) for _, t in THREADS_BY_PIXELS})
        levels = np.zeros((4, 8), np.uint8)
        row_any = np.ones(4, np.bool_)
        scratch = np.zeros(4, np.int64)
        for threads in pool:
            with _NumbaThreads(threads):
                for dtype in dtypes:
                    _detect_levels(np.zeros((4, 8), dtype), 1.0, 2, levels, row_any, scratch, scratch.copy())
                x0 = np.zeros((4, 8), np.int32)
                moves = np.zeros((4, 8), np.bool_)
                bound = np.zeros(4, np.int64)
                _remap_levels(levels, row_any, x0, x0, moves, moves, 4, 1, bound, bound, np.zeros(5, np.int64),
                              np.zeros((4, 8), np.uint8), np.zeros(4, np.bool_))
                edges = np.zeros(2, np.int32)
                hit, frac = np.zeros((4, 2), np.bool_), np.zeros((4, 2), np.float32)
                _bin_levels(levels, row_any, 0, edges, edges, edges + 1, hit, frac, hit.copy(), frac.copy())
        from .record import warm_up as warm_pack
        warm_pack()
        if self.device != "cpu":
            try:
                from .gpu import warm_up as warm_gpu
                warm_gpu(dtypes)
            except Exception as exc:                 # noqa: BLE001 - the CPU is used instead
                self._gpu_off(exc)

    def corrected(self, raw_saturation: RawSaturation, hot, enabled, calibration, inverted, profiler=None):
        """``(clipped, near)`` in the corrected (unbinned, uncropped) frame's layout."""
        profiler = profiler or _NoProfiler()
        shape = raw_saturation.near.shape
        geometry = self.geometry(calibration, inverted, shape)

        def follow(mask):
            """One raw mask through the hot-pixel repair and the geometry."""
            with profiler.time("sat_hot"):
                repaired = hot_pixel_mask(mask, hot, enabled)
            with profiler.time("sat_remap"):
                return geometry.apply(repaired)

        near = follow(raw_saturation.near)
        if raw_saturation.clipped is raw_saturation.near:   # every near pixel clipped
            clipped = near
        elif raw_saturation.raw_clipped_fraction > 0:
            clipped = follow(raw_saturation.clipped)
        else:                                       # near saturation only: nothing clipped
            clipped = np.zeros(near.shape, dtype=bool)
        return clipped, near

    def frame(self, raw, level, hot, enabled, calibration, inverted, binner,
              row_crop: Tuple[int, int] = (0, 0), profiler=None, counts=None) -> FrameSaturation:
        """Saturation of one raw frame in the layout of its recorded, binned line.

        Args:
            raw: The raw sensor frame (before dark subtraction); not modified.
            level: The camera's full scale (``backend.saturation_level()``).
            hot, enabled, calibration, inverted: As the intensity pipeline gets them for this
                frame (the same dark-reference snapshot, the same model).
            binner: The binner the frame is binned with (a subset: its bands only).
            row_crop: ``(top, bottom)`` keystone rows the binned frames lose.
            profiler: Optional object with ``time(name)``.
            counts: ``(clipped, near)`` of ``raw`` already counted against ``level`` (the basic
                detection): a frame with nothing near saturation is not read again, and only a
                counted frame goes to the GPU.

        Returns:
            FrameSaturation: masks and fractions of shape ``(rows - top - bottom, n_bins)``.
        """
        if self.fast:
            return self._frame_levels(raw, level, hot, enabled, calibration, inverted, binner, row_crop,
                                      profiler, counts)
        profiler = profiler or _NoProfiler()
        with profiler.time("sat_detect"):
            raw_saturation = detect_raw(raw, level, self.near_ratio, counts=counts)
        rows = raw_saturation.near.shape[0]
        top, bottom = (max(0, int(v)) for v in row_crop)
        if top + bottom >= rows:
            top = bottom = 0
        shape = (rows - top - bottom, len(binner.iL))
        if not raw_saturation.any():
            if int(binner.v_) != raw_saturation.near.shape[1]:
                raise ValueError(f"Binner fitted for {binner.v_} spectral pixels, frame has "
                                 f"{raw_saturation.near.shape[1]}")
            empty, zero = _zeros(shape, np.bool_), _zeros(shape, np.float32)
            return FrameSaturation(empty, empty, zero, zero, 0.0, 0.0, raw_saturation.level, self.near_ratio)
        clipped, near = self.corrected(raw_saturation, hot, enabled, calibration, inverted, profiler)
        with profiler.time("sat_bin"):
            near_any, near_fraction = bin_masks(near, binner)
            if clipped is near:
                clip_any, clip_fraction = near_any, near_fraction
            elif raw_saturation.raw_clipped_fraction > 0:
                clip_any, clip_fraction = bin_masks(clipped, binner)
            else:
                clip_any, clip_fraction = _zeros(near_any.shape, np.bool_), _zeros(near_any.shape, np.float32)
        crop = (top, bottom)
        return FrameSaturation(crop_rows(clip_any, crop), crop_rows(near_any, crop),
                               crop_rows(clip_fraction, crop), crop_rows(near_fraction, crop),
                               raw_saturation.raw_clipped_fraction, raw_saturation.raw_near_fraction,
                               raw_saturation.level, self.near_ratio)

    # ── the levels pass ─────────────────────────────────────

    def _frame_levels(self, raw, level, hot, enabled, calibration, inverted, binner, row_crop, profiler,
                      counts) -> FrameSaturation:
        """:meth:`frame` with both masks carried together as uint8 levels (same result)."""
        profiler = profiler or _NoProfiler()
        raw, level, near_ratio, threshold, counts = _checked(raw, level, self.near_ratio, counts)
        rows, cols = raw.shape
        top, bottom = (max(0, int(v)) for v in row_crop)
        if top + bottom >= rows:
            top = bottom = 0
        shape = (rows - top - bottom, len(binner.iL))
        if int(binner.v_) != cols:
            raise ValueError(f"Binner fitted for {binner.v_} spectral pixels, frame has {cols}")
        blank = None
        if raw.size == 0 or (counts is not None and counts[1] == 0):
            blank = (0, 0)
        else:
            geometry = self.geometry(calibration, inverted, (rows, cols))
            bins = self._bin_tables(binner)
            gpu = None
            if counts is not None:
                gpu = self._gpu_for(geometry, raw, level, threshold, hot, enabled, bins, top, shape[0])
            if gpu is not None:
                with profiler.time("sat_gpu"):
                    clip_any, near_any, clip_fraction, near_fraction = gpu.frame(
                        raw, threshold, level, hot, enabled, bins, top, shape[0])
                n_clipped, n_near = counts
            else:
                out = self._cpu_levels(raw, threshold, level, hot, enabled, geometry, bins, top, shape[0], profiler)
                if isinstance(out[0], int):
                    blank = out
                else:
                    clip_any, near_any, clip_fraction, near_fraction, n_clipped, n_near = out
        if blank is not None:
            empty, zero = _zeros(shape, np.bool_), _zeros(shape, np.float32)
            return FrameSaturation(empty, empty, zero, zero, 0.0, 0.0, level, near_ratio)
        size = float(raw.size)
        return FrameSaturation(clip_any, near_any, clip_fraction, near_fraction,
                               int(n_clipped) / size, int(n_near) / size, level, near_ratio)

    def _bin_tables(self, binner):
        """``(binner, iL, iR, w)`` as contiguous int32 (cached for the binner object)."""
        if self._bins is None or self._bins[0] is not binner:
            self._bins = (binner, *(np.ascontiguousarray(v, dtype=np.int32) for v in (binner.iL, binner.iR, binner.w)))
        return self._bins

    def _cpu_levels(self, raw, threshold, level, hot, enabled, geometry, bins, top, out_rows, profiler=None):
        """The levels pass on the CPU (numba, a fixed thread count by frame size):
        ``(clip_any, near_any, clip_fraction, near_fraction, n_clipped, n_near)`` of the cropped
        rows, or ``(0, 0)`` when nothing is near saturation."""
        profiler = profiler or _NoProfiler()
        rows, cols = raw.shape
        if self._buffers is None or self._buffers[0] != raw.shape:
            from .count import threads_for
            self._buffers = (raw.shape, np.empty(raw.shape, np.uint8), np.empty(rows, np.bool_),
                             np.empty(rows, np.int64), np.empty(rows, np.int64))
            self._threads = threads_for(raw.size)
        _shape, levels, row_any, near_rows, clip_rows = self._buffers
        n_bins = bins[1].shape[0]
        with _NumbaThreads(self._threads):
            with profiler.time("sat_detect"):
                n_clipped, n_near = _detect_levels(raw, threshold, level, levels, row_any, near_rows, clip_rows)
            if n_near == 0:
                return 0, 0
            with profiler.time("sat_hot"):
                _hot_levels(levels, row_any, hot, enabled)
            with profiler.time("sat_remap"):
                corrected, corrected_any = geometry.apply_levels(levels, row_any)
            with profiler.time("sat_bin"):
                near_any = np.zeros((out_rows, n_bins), np.bool_)
                clip_any = np.zeros((out_rows, n_bins), np.bool_)
                near_fraction = np.zeros((out_rows, n_bins), np.float32)
                clip_fraction = np.zeros((out_rows, n_bins), np.float32)
                _bin_levels(np.ascontiguousarray(corrected), np.ascontiguousarray(corrected_any), int(top),
                            bins[1], bins[2], bins[3], near_any, near_fraction, clip_any, clip_fraction)
        return clip_any, near_any, clip_fraction, near_fraction, int(n_clipped), int(n_near)

    def _gpu_off(self, exc) -> None:
        if self.device == "gpu":
            raise exc
        if self._gpu is not False:
            self.gpu_reason = f"{type(exc).__name__}: {exc}"
            log = logger.info if isinstance(exc, ImportError) else logger.warning
            log("Saturation mask on the CPU: %s", self.gpu_reason)
        self._gpu = False
        self._gpu_checked = None

    def _gpu_for(self, geometry, raw, level, threshold, hot, enabled, bins, top, out_rows):
        """The GPU mask for this frame's settings, checked against the CPU; ``None``: use the CPU."""
        if self.device == "cpu" or self._gpu is False or not geometry.uses_taps:
            return None
        key = (id(geometry), bins[0] is not None and id(bins[0]), id(getattr(hot, "_hot_coords", None)),
               bool(enabled), int(top), int(out_rows), raw.dtype.str, raw.shape, int(level), float(threshold))
        if self._gpu is not None and self._gpu_checked == key:
            return self._gpu
        try:
            if self._gpu is None or self._gpu.geometry is not geometry:
                from .gpu import GpuLevels
                self._gpu = GpuLevels(geometry)
            self._check_gpu(raw, level, threshold, hot, enabled, geometry, bins, top, out_rows)
        except Exception as exc:                     # noqa: BLE001 - the CPU is used instead
            self._gpu_off(exc)
            return None
        if self._gpu_checked is None:
            logger.info("Saturation mask on the GPU (checked against the CPU)")
        self._gpu_checked = key
        self.gpu_reason = ""
        return self._gpu

    def _check_gpu(self, raw, level, threshold, hot, enabled, geometry, bins, top, out_rows) -> None:
        """Raise unless the GPU gives the CPU's four arrays on a check frame (scattered near /
        clipped pixels and a dense band, in this frame's dtype and shape)."""
        sample = _check_frame(raw.shape, raw.dtype, level, threshold)
        cpu = self._cpu_levels(sample, threshold, level, hot, enabled, geometry, bins, top, out_rows)
        if isinstance(cpu[0], int):
            return                                   # this dtype cannot reach the thresholds
        gpu = self._gpu.frame(sample, threshold, level, hot, enabled, bins, top, out_rows)
        names = ("clipped_mask", "near_saturation_mask", "affected_fraction", "near_affected_fraction")
        for name, a, b in zip(names, cpu[:4], gpu):
            if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b):
                raise RuntimeError(f"GPU saturation mask differs from the CPU ({name})")


def _check_frame(shape, dtype, level, threshold):
    """A raw frame for the GPU check: scattered near / clipped pixels and a dense band of rows."""
    dtype = np.dtype(dtype)
    if dtype.kind in "ui":
        top = int(np.iinfo(dtype).max)
        near_value, clip_value = min(int(math.ceil(threshold)), top), min(int(level), top)
    else:
        near_value, clip_value = float(threshold), float(level)
    u = np.random.default_rng(20261211).random(shape)
    raw = np.zeros(shape, dtype)
    rows = shape[0]
    band = np.zeros(shape, bool)
    band[rows // 3: rows // 3 + max(1, rows // 10)] = True
    raw[(u < 0.004) | (band & (u < 0.4))] = near_value
    raw[(u < 0.002) | (band & (u < 0.2))] = clip_value
    return raw


# ── bit packing (for the recording; the sidecar format is Phase 3) ──────────

def pack_mask(mask) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """``(packed uint8, shape)`` of a boolean mask: ``np.packbits`` of the flat C-order mask,
    ``bitorder='little'`` (bit ``i % 8`` of byte ``i // 8`` is element ``i``)."""
    mask = np.asarray(mask, dtype=bool)
    return np.packbits(mask.ravel(), bitorder="little"), tuple(mask.shape)


def unpack_mask(packed, shape) -> np.ndarray:
    """The boolean mask :func:`pack_mask` packed."""
    count = int(np.prod(shape)) if len(shape) else 1
    return np.unpackbits(np.asarray(packed, dtype=np.uint8), count=count, bitorder="little").astype(bool).reshape(shape)
