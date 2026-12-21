"""A camera that makes frames by itself: for the acquisition process tests and the thread/process A/B tool.

``SyntheticCamera`` is a complete :class:`~modules.camera.AbstractCameraBackend`: frame ``i`` is filled with
the value ``i`` (so ordering and loss can be checked), at a fixed rate paced against absolute deadlines (no
drift). It needs no SDK and no hardware. ``fail_open`` makes ``open()`` raise, to exercise
the error path of a camera that cannot start; ``closed_marker`` is a file written when the camera is closed.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from modules.camera import AbstractCameraBackend

ROWS, COLUMNS = 40, 120


class SyntheticCamera(AbstractCameraBackend):
    """Deterministic frames at ``rate_hz``; see the module docstring."""

    def __init__(self, rate_hz: float = 100.0, rows: int = ROWS, columns: int = COLUMNS, fail_open: bool = False,
                 closed_marker: str | None = None):
        super().__init__()
        self.rate_hz = float(rate_hz)
        self.rows, self.columns = int(rows), int(columns)
        self.fail_open = bool(fail_open)
        self.closed_marker = closed_marker          # a file written when the camera is closed (tests: "it was closed")
        self.index = 0
        self.bin = 1
        self.exposure_ms = 1.0
        self.closed = False
        self._next_ns = 0

    def _open_device(self):
        if self.fail_open:
            raise RuntimeError("synthetic camera: cannot open")
        self.closed = False

    def _close_device(self):
        self.closed = True
        if self.closed_marker:
            with open(self.closed_marker, "w") as marker:
                marker.write("closed")

    def _start_device(self): self._next_ns = time.perf_counter_ns()
    def _stop_device(self): pass

    def _fetch_raw_frame(self, timeout_ms=1000):
        if self.rate_hz > 0:                                       # absolute deadlines: no drift
            self._next_ns += int(1e9 / self.rate_hz)
            wait = (self._next_ns - time.perf_counter_ns()) / 1e9
            if wait > 0:
                time.sleep(wait)
        self.index += 1
        return np.full((self.rows, self.columns // self.bin), self.index % 60000, np.uint16)

    def set_params(self, gain, exposure_ms):
        """Remember the exposure (gain has no effect)."""
        self.exposure_ms = float(exposure_ms)

    def frame_rate(self):
        """The configured rate in Hz."""
        return self.rate_hz

    def set_bin(self, bin_value):
        """Any bin is accepted; the frame width follows it."""
        self.bin = int(bin_value)

    info = property(lambda s: SimpleNamespace(height=s.rows, width=s.columns // s.bin, bit_depth=12))
    exposure_range_us = property(lambda s: (1, 100000))
    gain_range = property(lambda s: (0, 100))
    current_bin = property(lambda s: s.bin)
    def get_bins(self):
        """The bins offered: 1, 2, 4."""
        return (1, 2, 4)

    def dropped_images_count(self):
        """Always 0: nothing is dropped."""
        return 0

    def get_temperature(self):
        """A constant 20 degrees C."""
        return 20.0
