"""The saturation mask's levels pass on the GPU (CuPy): the same result as the CPU levels pass.

:class:`~.core.SaturationPropagator` uses it for models whose remap reads tap windows
(:attr:`~.core.GeometryMask.uses_taps`), after a check frame gave the CPU's result exactly. Per
frame: the raw frame is uploaded, then four kernels run on the device and the four binned arrays
come back (Jetson Orin + fxo992 bin 2: about 2 ms whatever the share of saturated rows, against
2.5-9 ms on the CPU; ``tools/bench_saturation_orin.py``, method D):

1. **levels** (elementwise): 0, 1 near (``raw >= threshold``), 2 clipped (``raw >= level``);
2. **hot pixels**: each takes the highest level of its valid neighbours (read before repair);
3. **remap** (one thread per output pixel): the highest level of its source window, ``taps`` wide
   from ``base - origin`` along an axis whose fraction is non-zero, the base pixel alone along the
   other, 0 outside the frame (:meth:`~.core.GeometryMask.tap_tables`);
4. **bin** (one thread per cropped row x band): near / clipped pixels of ``iL:iR``, their share of
   ``w`` as ``float32(n / w)`` (the CPU's double division, rounded once).

Threading:
    One :class:`GpuLevels` per processing thread, used from the thread that made it (it owns
    device buffers on the current device).
"""
from __future__ import annotations

import functools

import numpy as np

_SOURCE = r'''
extern "C" __global__ void sat_remap_levels(const unsigned char* lv, const int* x0, const int* y0,
        const bool* mx, const bool* my, int rows, int cols, int taps, int origin, unsigned char* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= rows * cols) return;
    int bx = x0[i], by = y0[i];
    int sx0 = bx, nx = 1, sy0 = by, ny = 1;
    if (mx[i]) { sx0 = bx - origin; nx = taps; }
    if (my[i]) { sy0 = by - origin; ny = taps; }
    unsigned char best = 0;
    for (int j = 0; j < ny; j++) {
        int sy = sy0 + j;
        if (sy < 0 || sy >= rows) continue;
        for (int k = 0; k < nx; k++) {
            int sx = sx0 + k;
            if (sx < 0 || sx >= cols) continue;
            unsigned char v = lv[sy * cols + sx];
            if (v > best) best = v;
        }
    }
    out[i] = best;
}
extern "C" __global__ void sat_bin_levels(const unsigned char* lv, const int* il, const int* ir, const int* w,
        int cols, int nb, int top, int out_rows, bool* nh, float* nf, bool* ch, float* cf) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= out_rows * nb) return;
    int r = i / nb + top, k = i % nb;
    const unsigned char* row = lv + (size_t)r * cols;
    int nn = 0, nc = 0;
    for (int j = il[k]; j < ir[k]; j++) {
        unsigned char v = row[j];
        if (v) { nn++; if (v == 2) nc++; }
    }
    nh[i] = nn > 0;
    nf[i] = nn ? (float)((double)nn / (double)w[k]) : 0.0f;
    ch[i] = nc > 0;
    cf[i] = nc ? (float)((double)nc / (double)w[k]) : 0.0f;
}
'''
_BLOCK = 256


@functools.lru_cache(maxsize=None)
def _kernels():
    """``(cupy, detect, remap, bin)``: compiled once per process (CuPy also caches on disk)."""
    import cupy as cp
    module = cp.RawModule(code=_SOURCE)
    detect = cp.ElementwiseKernel("T x, float64 t, float64 L", "uint8 y",
                                  "y = x >= L ? 2 : (x >= t ? 1 : 0)", "sat_levels")
    return cp, detect, module.get_function("sat_remap_levels"), module.get_function("sat_bin_levels")


def warm_up(dtypes=(np.uint16, np.uint8)) -> None:
    """Compile the kernels (and the detect kernel for ``dtypes``) and run each once.

    Raises:
        Exception: CuPy is missing or the device cannot run them.
    """
    cp, detect, remap, bin_ = _kernels()
    levels = cp.zeros((2, 4), cp.uint8)
    for dtype in dtypes:
        detect(cp.zeros((2, 4), dtype), 1.0, 2.0, levels)
    zeros = cp.zeros((2, 4), cp.int32)
    flags = cp.zeros((2, 4), cp.bool_)
    out = cp.empty((2, 4), cp.uint8)
    remap((1,), (_BLOCK,), (levels, zeros, zeros, flags, flags, np.int32(2), np.int32(4), np.int32(4),
                            np.int32(1), out))
    edges = cp.zeros(1, cp.int32)
    hit, frac = cp.empty((2, 1), cp.bool_), cp.empty((2, 1), cp.float32)
    bin_((1,), (_BLOCK,), (out, edges, edges, edges + 1, np.int32(4), np.int32(1), np.int32(0), np.int32(2),
                           hit, frac, hit, frac))
    cp.cuda.Stream.null.synchronize()


class GpuLevels:
    """The levels pass of one :class:`~.core.GeometryMask` (tap-window form) on the GPU.

    Args:
        geometry: The geometry; its tap tables are uploaded once.

    Raises:
        Exception: CuPy is missing, the device cannot run the kernels or the geometry has no
            tap tables.
    """

    def __init__(self, geometry):
        if not geometry.uses_taps:
            raise ValueError("the GPU mask needs a model whose remap reads tap windows")
        cp, self._detect, self._remap, self._bin = _kernels()
        self.cp = cp
        self.geometry = geometry
        x0, y0, moves_x, moves_y, taps, origin = geometry.tap_tables()
        self._x0, self._y0 = cp.asarray(x0, dtype=cp.int32), cp.asarray(y0, dtype=cp.int32)
        self._moves_x, self._moves_y = cp.asarray(moves_x), cp.asarray(moves_y)
        self._taps, self._origin = int(taps), int(origin)
        self._levels = cp.empty(geometry.shape, cp.uint8)
        self._out = cp.empty(geometry.shape, cp.uint8)
        self._raw = None
        self._bins_ref = self._hot_ref = None

    def frame(self, raw, threshold, level, hot, enabled, bins, top, out_rows):
        """``(clip_any, near_any, clip_fraction, near_fraction)`` host arrays of rows
        ``top : top + out_rows`` (``bins``: ``(binner, iL, iR, w)`` int32)."""
        cp = self.cp
        rows, cols = raw.shape
        if (rows, cols) != self.geometry.shape:
            raise ValueError(f"frame {raw.shape} does not match {self.geometry.shape}")
        if self._raw is None or self._raw.dtype != raw.dtype:
            self._raw = cp.empty((rows, cols), raw.dtype)
        self._raw.set(np.ascontiguousarray(raw))
        levels = self._levels
        self._detect(self._raw, float(threshold), float(level), levels)
        coords = getattr(hot, "_hot_coords", None) if hot is not None else None
        if enabled and coords is not None and len(coords):
            if coords is not self._hot_ref:
                self._hot = (cp.asarray(coords[:, 0]), cp.asarray(coords[:, 1]), cp.asarray(hot._hot_ys),
                             cp.asarray(hot._hot_xs), cp.asarray(hot._hot_valid))
                self._hot_ref = coords
            cy, cx, ys, xs, valid = self._hot
            if valid.shape[1]:
                values = cp.where(valid, levels[ys, xs], 0).max(axis=1).astype(cp.uint8)
            else:
                values = cp.zeros(cy.shape[0], cp.uint8)
            levels[cy, cx] = values
        n = rows * cols
        self._remap(((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
                    (levels, self._x0, self._y0, self._moves_x, self._moves_y, np.int32(rows), np.int32(cols),
                     np.int32(self._taps), np.int32(self._origin), self._out))
        if bins[0] is not self._bins_ref or self._bins_ref is None:
            self._il, self._ir, self._w = (cp.asarray(v) for v in bins[1:])
            self._bins_ref = bins[0]
        n_bins = int(bins[1].shape[0])
        near_any, clip_any = cp.empty((out_rows, n_bins), cp.bool_), cp.empty((out_rows, n_bins), cp.bool_)
        near_fraction = cp.empty((out_rows, n_bins), cp.float32)
        clip_fraction = cp.empty((out_rows, n_bins), cp.float32)
        m = out_rows * n_bins
        if m:
            self._bin(((m + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
                      (self._out, self._il, self._ir, self._w, np.int32(cols), np.int32(n_bins), np.int32(top),
                       np.int32(out_rows), near_any, near_fraction, clip_any, clip_fraction))
        return clip_any.get(), near_any.get(), clip_fraction.get(), near_fraction.get()
