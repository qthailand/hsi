"""Find the areas of a scan that can serve as a flat-field target.

A target is a bright area of fairly even colour (white, grey, yellow ...) through which a path can be
drawn from the top edge of the image to the bottom edge: the scan is ``(slit rows, frames)``, so
that is a target that spans the whole slit. It may be straight, tilted, curved or zigzag, one strip
or several, notched or crossed by joints. A background or a wide board is not a target.

:func:`find_areas` cuts the brightness image into overlapping levels and keeps, of each level, the
connected areas that reach both edges. It works on the image as scanned and on the image with the
fall-off along the slit taken out. A candidate is left out when it is too broad to be a strip, or
when its sides are not sharp (a slice cut out of a wider, unevenly lit surface).

Example:
    >>> from modules.flatfield.strips import find_areas                          # doctest: +SKIP
    >>> for area in find_areas(brightness):                                       # doctest: +SKIP
    ...     print(area.box, area.level)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import numpy as np

__all__ = ["TargetArea", "find_areas"]

#: Half width of one brightness level, as a natural log (0.18: about +-20 %).
LEVEL_HALF_WIDTH = 0.18
#: "Bright": at least this share of the scene's bright level (without its dark offset) ...
BRIGHT_SHARE = 0.35
#: ... or this share when the frame holds nothing dark to measure the offset from.
BRIGHT_SHARE_NO_DARK = 0.5
#: Narrowest path, pixels.
MIN_WIDTH = 12
#: Gaps this narrow (a joint, the line along a double bar) may be stepped over.
BRIDGE = 9
#: An area that runs off a side of the picture and is wider than this share of its frames is a
#: background; one wider than this share of the slit (of 512 rows at least) is a board.
MAX_WIDTH_OF_FRAMES = 0.25
MAX_WIDTH_OF_SLIT = 0.3
#: Share of an area's left and right border where the picture must really change (or end).
MIN_SHARP_SIDES = 0.75
_SCALE = 2


@dataclass(frozen=True)
class TargetArea:
    """One candidate: its pixels, bounding box ``(x0, x1, y0, y1)`` (inclusive) and brightness
    relative to the scene's bright level."""

    mask: np.ndarray = field(repr=False)
    box: Tuple[int, int, int, int]
    level: float

    @property
    def area_px(self) -> int:
        """Number of pixels of the area."""
        return int(self.mask.sum())


def _slit_falloff(b: np.ndarray, span: int = 16) -> np.ndarray:
    """How the light falls off along the slit, common to every frame: object edges are steep and
    left out, what changes slowly is integrated. 1 at the brightest row."""
    h = b.shape[0]
    hi = max(float(np.percentile(b, 99)), 1e-6)
    steep = 0.015 * max(1.0, 1024 / h)               # the same lamp falls off more per row on few rows
    logb = np.log(np.maximum(cv2.GaussianBlur(b, (1, 9), 2.0), 0.02 * hi))
    slope = (logb[span:] - logb[:-span]) / span
    use = (np.abs(slope) < steep) & (b[span // 2:h - span // 2] > 0.08 * hi)
    step = np.array([np.median(r[m]) if m.sum() > 8 else 0.0 for r, m in zip(slope, use)])
    v = np.cumsum(np.pad(step, (span // 2, h - len(step) - span // 2), mode="edge"))
    return np.exp(v - v.max()).astype(np.float32)


def _sharp_sides(area: np.ndarray, logs: np.ndarray, reach: int = 4, step: float = 0.12) -> float:
    """Share of the area's left and right border where the picture really changes, or ends."""
    width = area.shape[1]
    pad = np.zeros((area.shape[0], 1), bool)
    sharp = total = 0
    for side, inner in ((-1, np.hstack([pad, area[:, :-1]])), (1, np.hstack([area[:, 1:], pad]))):
        ys, xs = np.nonzero(area & ~inner)
        far = xs + side * reach
        off_image = (far < 0) | (far >= width)
        change = np.abs(logs[ys, np.clip(far, 0, width - 1)] - logs[ys, np.clip(xs - side, 0, width - 1)])
        sharp += int((off_image | (change > step)).sum())
        total += len(ys)
    return sharp / max(total, 1)


def find_areas(brightness) -> List[TargetArea]:
    """The candidate flat-field target areas of ``brightness`` ``(slit rows, frames)``, largest first.

    Areas of different colour that lie side by side (a grey bar on white) come out separately.
    Non-finite pixels count as dark.
    """
    b = np.nan_to_num(np.asarray(brightness, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if b.ndim != 2 or min(b.shape) < 4 * MIN_WIDTH:
        return []
    rows_full, frames_full = b.shape
    # the camera's dark offset squeezes grey and white together: take the scene's dark level out first
    dark, peak = (float(v) for v in np.percentile(b[::4, ::4], (1, 99)))
    if peak <= 0:
        return []
    has_dark = dark < 0.3 * peak
    if has_dark:
        b = np.maximum(b - dark, 0)
    size = (frames_full // _SCALE, rows_full // _SCALE)
    half = cv2.resize(b, size, interpolation=cv2.INTER_AREA)
    sliver = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(MIN_WIDTH // _SCALE, 3) | 1,) * 2)
    join = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BRIDGE // _SCALE * 2 + 1,) * 2)

    def too_broad(area):
        per_row = area.sum(axis=1)
        width = float(np.median(per_row[per_row > 0])) * _SCALE
        runs_off = max(area[:, 0].mean(), area[:, -1].mean()) > 0.1
        return ((runs_off and width > MAX_WIDTH_OF_FRAMES * frames_full)
                or width > MAX_WIDTH_OF_SLIT * max(rows_full, 512))

    found = []
    # as scanned, and with the fall-off taken out: the estimate can be wrong on a scan that is already
    # flat, and without it a dimmed raw scan has no even colour from top to bottom
    for flat in (b, b / np.maximum(_slit_falloff(b), 0.15)[:, None]):
        small = cv2.medianBlur(cv2.resize(flat, size, interpolation=cv2.INTER_AREA), 5)
        h = small.shape[0]
        top_level = float(np.percentile(small, 99))
        least = (BRIGHT_SHARE if has_dark else BRIGHT_SHARE_NO_DARK) * top_level
        if least <= 0:
            continue
        lit = small >= least
        logs = np.log(np.maximum(small, least * 0.5))
        ends = max(int(0.02 * h), 2)
        for centre in np.arange(np.log(top_level * 1.15), np.log(least), -LEVEL_HALF_WIDTH / 2):
            same = (lit & (np.abs(logs - centre) <= LEVEL_HALF_WIDTH)).astype(np.uint8)
            same = cv2.morphologyEx(same, cv2.MORPH_OPEN, sliver)      # a blurred edge is not a path
            if not same.any():
                continue
            # joints may be stepped over, but are not part of the area
            walk = cv2.morphologyEx(same, cv2.MORPH_CLOSE, join, borderType=cv2.BORDER_REPLICATE)
            _, labels = cv2.connectedComponents(walk, connectivity=8)
            top, bottom = np.unique(labels[:ends]), np.unique(labels[-ends:])
            for i in np.intersect1d(top[top > 0], bottom[bottom > 0]):
                area = (labels == i) & (same > 0)
                px = int(area.sum())
                if px < h * MIN_WIDTH / _SCALE * 0.8:
                    continue
                found.append((px, area, _sharp_sides(area, logs), too_broad(area),
                              float(np.log(max(np.median(half[area]), 1e-6)))))

    # Each candidate is judged on its own first, so that a strip is not lost inside a broader mixture
    # that happens to contain it. A narrow piece of a broad surface of its own colour is not a strip.
    broad = [(area, colour) for _, area, _, is_broad, colour in found if is_broad]
    kept = []
    for px, area, sharp, is_broad, colour in sorted(found, key=lambda f: -f[0]):
        if is_broad or sharp < MIN_SHARP_SIDES:
            continue
        if any((area & other).sum() >= 0.5 * px and abs(colour - c) < LEVEL_HALF_WIDTH / 2 for other, c in broad):
            continue
        if all((area & other).sum() < 0.5 * min(px, other_px) for other_px, other in kept):
            kept.append((px, area))

    bright = max(float(np.percentile(b, 99)), 1e-6)
    out = []
    for _, area in kept:
        mask = cv2.resize(area.astype(np.uint8), (frames_full, rows_full), interpolation=cv2.INTER_NEAREST) > 0
        xs, ys = np.nonzero(mask.any(axis=0))[0], np.nonzero(mask.any(axis=1))[0]
        out.append(TargetArea(mask, (int(xs[0]), int(xs[-1]), int(ys[0]), int(ys[-1])),
                              float(np.median(b[mask])) / bright))
    return out
