"""The camera as the GUI process sees it (Phase 2B.3): a stand-in for a ``modules.camera`` backend.

The camera belongs to the acquisition process (SDK handle, stream, cooling, dark correction). Code in the GUI that used to
hold the backend - ``ScanController``, the windows, the metadata builders - reads from this object instead, and it looks
like a backend for everything those callers use:

* what does not change while the camera is open comes from the **descriptor** the process sent with ``connect``;
* what changes (temperature, bin, gain, exposure, the frame size at the current bin ...) comes from the newest
  **status** the process sent; reading it costs nothing and never touches a pipe, so it is safe to poll from the GUI
  thread at any rate;
* what changes the camera (``set_bin``, ``set_dark_enabled``, ``set_dark_reference``) is a call to the process (one
  round trip, used while the preview is stopped or for a toggle); a refusal raises ``RuntimeError`` with the process's
  reason, like a backend would;
* what only makes sense next to the sensor (reading frames) is refused with :class:`ProcessModeUnavailable`: the GUI does
  not own a stream.

``open()`` connects (the process builds and opens the camera) and ``close()`` disconnects (stops the engine, closes the
camera); the process stays up, so a camera that was lost can be connected again without a new process.
"""
from __future__ import annotations

import logging

from modules.camera.base import CameraBackendInfo

logger = logging.getLogger(__name__)

NO_TEMPERATURE = -999.0         # what ``AbstractCameraBackend.get_temperature`` returns when there is none


class ProcessModeUnavailable(RuntimeError):
    """A feature that needs something the acquisition process does not provide yet (see ``docs/phase2_architecture.md``)."""


class BackendProxy:
    """See the module docstring. ``process`` is an :class:`~modules.acquisition.host_process.AcquisitionProcess`."""

    #: Tells the GUI that the camera is not in this process (``ScanController`` refuses what needs it).
    is_process_backend = True

    def __init__(self, process):
        self.process = process

    # ── lifecycle ────────────────────────────────────────────

    def open(self) -> None:
        """Connect: the process builds the backend and opens the camera (no-op when it is connected).

        Raises:
            RuntimeError: the camera could not be opened (the reason the process gives).
        """
        if self.process.descriptor is None:
            self.process.connect_camera()

    def close(self) -> None:
        """Disconnect: stop the engine and close the camera (no-op when it is not connected or the process is gone)."""
        if self.process.descriptor is not None and self.process.alive:
            self.process.disconnect_camera()

    @property
    def connected(self) -> bool:
        """True after ``open`` until ``close`` (or until the process dies)."""
        return self.process.descriptor is not None and self.process.alive

    # ── descriptor / status readers ──────────────────────────

    @property
    def _d(self) -> dict:
        descriptor = self.process.descriptor
        if descriptor is None:
            raise RuntimeError("the camera is not connected")
        return descriptor

    def _status(self, key, default=None):
        value = self.process.status.get(key)
        return default if value is None else value

    @property
    def info(self) -> CameraBackendInfo:
        """Geometry at the current bin (the status carries the live size; the descriptor the size at connect)."""
        d = self._d["info"]
        return CameraBackendInfo(
            camera_id=int(d["camera_id"]), bit_depth=int(d["bit_depth"]), pixel_size=float(d["pixel_size"]),
            width=int(self._status("width", d["width"])), height=int(self._status("height", d["height"])),
            image_format=d["image_format"])

    @property
    def bit_depth(self) -> int:
        """Bits per pixel of the frames."""
        return int(self._d["info"]["bit_depth"])

    @property
    def gain_range(self) -> tuple:
        """``(min, max)`` gain."""
        return tuple(self._d["gain_range"])

    @property
    def exposure_range_us(self) -> tuple:
        """``(min, max)`` exposure in microseconds."""
        return tuple(self._d["exposure_range_us"])

    def get_bins(self) -> tuple:
        """The supported bins."""
        return tuple(int(b) for b in self._d.get("bins", ()))

    @property
    def current_bin(self) -> int:
        """The bin the camera runs at now."""
        return int(self._status("current_bin", self._d.get("current_bin", 1)))

    @property
    def gain(self):
        """The gain applied (``None`` before the first status)."""
        return self.process.status.get("gain", self._d.get("gain"))

    @property
    def exposure_ms(self):
        """The exposure applied, in ms (``None`` before the first status)."""
        return self.process.status.get("exposure_ms", self._d.get("exposure_ms"))

    def model_name(self):
        """Camera model, or ``None``."""
        return self._d.get("model")

    def serial_number(self):
        """Camera serial number, or ``None``."""
        return self._d.get("serial")

    def firmware_version(self):
        """Firmware version, or ``None``."""
        return self._d.get("firmware_version")

    def sensor_bit_depth(self) -> int:
        """Real bits per pixel before scaling to 16 bits."""
        return int(self._d.get("sensor_bit_depth", self.bit_depth))

    def saturation_level(self) -> int:
        """The frames' nominal full scale."""
        level = self._d.get("saturation_level")
        return int(level) if level is not None else (1 << self.bit_depth) - 1

    def cooling_supported(self) -> bool:
        """True when the sensor temperature can be regulated."""
        return bool(self._d.get("cooling_supported", False))

    def target_temperature_range(self):
        """``(min, max)`` target temperature in °C, or ``None``."""
        value = self._d.get("target_temperature_range")
        return None if value is None else tuple(value)

    def get_target_temperature(self):
        """The camera's target temperature in °C, or ``None``."""
        return self.process.status.get("target_temperature")

    def cooling_state(self):
        """The cooler's regulation state as short text, or ``None``."""
        return self.process.status.get("cooling_state")

    def get_temperature(self) -> float:
        """The sensor temperature of the newest status (``-999.0`` when none)."""
        value = self.process.status.get("temperature")
        return NO_TEMPERATURE if value is None else float(value)

    def frame_rate(self):
        """The camera's frame rate in Hz, or ``None``."""
        return self.process.status.get("frame_rate")

    def dropped_images_count(self) -> int:
        """Frames the SDK reports as dropped (0 if unknown)."""
        return int(self.process.status.get("dropped", 0) or 0)

    @property
    def dark_enabled(self) -> bool:
        """Whether the process subtracts the dark reference."""
        return bool(self.process.status.get("dark_enabled", True))

    @property
    def _dark_enabled(self) -> bool:
        """The name thread-mode backends use (``ScanController.calibration_warnings`` reads it)."""
        return self.dark_enabled

    # ── calls that change the camera ─────────────────────────

    def set_bin(self, bin_value: int) -> None:
        """Set the hardware bin (the engine must not be running: use ``request_bin`` then)."""
        self.process.camera_call("set_bin", int(bin_value), timeout=30.0)     # it opens the camera when it is closed

    def set_dark_enabled(self, enabled: bool) -> None:
        """Turn the dark subtraction in the process on or off."""
        self.process.camera_call("set_dark_enabled", bool(enabled))

    def set_dark_reference(self, dark_mean, hot_pixel_map) -> None:
        """Give the process a dark mean and hot-pixel map (through a blob), or clear them with ``(None, None)``."""
        self.process.set_dark_reference(dark_mean, hot_pixel_map)

    # ── what the GUI cannot do: it holds no stream ───────────

    def read_frame(self, *args, **kwargs):
        """Refused: frames are read in the acquisition process."""
        raise ProcessModeUnavailable("frames are read in the acquisition process; the GUI holds no camera stream")

    read_frame_raw = read_frame_profiled = read_frame
    start_stream = stop_stream = read_frame

    def __getattr__(self, name):
        # anything else a backend has is not part of what the GUI may use in process mode
        raise AttributeError(f"BackendProxy has no {name!r}: the camera is owned by the acquisition process")


__all__ = ["BackendProxy", "NO_TEMPERATURE", "ProcessModeUnavailable"]
