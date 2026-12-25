"""A camera that makes frames by itself: for the acquisition process tests and the thread/process A/B tool.

``SyntheticCamera`` is a complete :class:`~modules.camera.AbstractCameraBackend`: frame ``i`` is filled with
the value ``i`` (so ordering and loss can be checked), at a fixed rate paced against absolute deadlines (no
drift). It needs no SDK and no hardware. ``fail_open`` makes ``open()`` raise, to exercise
the error path of a camera that cannot start; ``closed_marker`` is a file written when the camera is closed;
``cooling`` gives it a settable target temperature; ``lose_after`` makes every read fail after that many frames
(a camera that was unplugged); ``open_marker`` is a file written on every ``open``; ``pattern`` makes the frames a texture that repeats every 8 frames
(``frame_at``) instead of the constant ``i``, so spatial and spectral parity can be checked exactly; ``open_s`` is how
long ``open`` takes (the fxo992: 2.7 s).
"""
from __future__ import annotations

import time
import numpy as np

from modules.camera import AbstractCameraBackend
from modules.camera.base import CameraBackendInfo

ROWS, COLUMNS = 40, 120


class SyntheticCamera(AbstractCameraBackend):
    """Deterministic frames at ``rate_hz``; see the module docstring."""

    def __init__(self, rate_hz: float = 100.0, rows: int = ROWS, columns: int = COLUMNS, fail_open: bool = False,
                 closed_marker: str | None = None, cooling: bool = False, lose_after: int | None = None,
                 open_marker: str | None = None, pattern: bool = False, open_s: float = 0.0):
        super().__init__()
        self.pattern = bool(pattern)
        self.open_s = float(open_s)
        self.cooling = bool(cooling)
        self.lose_after = lose_after
        self.open_marker = open_marker
        self.opens = 0
        self.gain = 0
        self._target = None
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
        time.sleep(self.open_s)
        self.closed = False
        self.opens += 1
        if self.open_marker:
            with open(self.open_marker, "a") as marker:
                marker.write("open\n")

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
        if self.lose_after is not None and self.index >= self.lose_after:
            raise RuntimeError("synthetic camera: the device was lost")
        self.index += 1
        if self.pattern:
            return self.frame_at(self.index)
        return np.full((self.rows, self.columns // self.bin), self.index % 60000, np.uint16)

    def frame_at(self, index: int) -> np.ndarray:
        """The frame the camera delivers as number ``index`` with ``pattern=True``: a fixed spatial/spectral texture plus a
        step that repeats every 8 frames (so two runs that started at different frames can be aligned exactly)."""
        rows, columns = self.rows, self.columns // self.bin
        base = (np.arange(rows, dtype=np.uint32)[:, None] * 13 + np.arange(columns, dtype=np.uint32)[None, :] * 5) % 3000
        return (base + (int(index) % 8) * 100).astype(np.uint16)

    def set_params(self, gain, exposure_ms):
        """Remember the exposure (gain has no effect)."""
        self.exposure_ms = float(exposure_ms)
        self.gain = int(gain)

    def model_name(self):
        """A fixed model name."""
        return "Synthetic"

    def serial_number(self):
        """A fixed serial number."""
        return "SYN-0001"

    bit_depth = 12

    def sensor_bit_depth(self):
        """12 bits."""
        return 12

    def cooling_supported(self):
        """True with ``cooling=True``."""
        return self.cooling

    def target_temperature_range(self):
        """``(-20, 30)`` with cooling, else ``None``."""
        return (-20.0, 30.0) if self.cooling else None

    def get_target_temperature(self):
        """The last target set (cooling only)."""
        return self._target

    def cooling_state(self):
        """``"stable"`` with a target, else ``None``."""
        return "stable" if self._target is not None else None

    def set_target_temperature(self, temp_c):
        """Remember the target (cooling only)."""
        if not self.cooling:
            raise RuntimeError("This camera has no settable target temperature")
        self._target = float(temp_c)

    def frame_rate(self):
        """The configured rate in Hz."""
        return self.rate_hz

    def set_bin(self, bin_value):
        """Any bin is accepted; the frame width follows it."""
        self.bin = int(bin_value)

    info = property(lambda s: CameraBackendInfo(camera_id=0, bit_depth=12, pixel_size=1.0, width=s.columns // s.bin,
                                                height=s.rows, image_format="synthetic"))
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
