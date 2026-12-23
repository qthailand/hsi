"""What the GUI may know about the camera and the engine without asking (Phase 2B.3, acquisition-process side).

The camera lives in the acquisition process, but the GUI (``ScanController``, the windows) reads things from it many
times a second. A synchronous call across the process boundary for each of them would put a pipe round trip on the GUI
thread, so the process sends two plain-value records instead:

* the **descriptor** (:func:`describe_backend`), once, with the reply to ``connect``: everything that does not change
  while the camera is open (model, serial, geometry, ranges, bins, bit depths, cooling ability, ...);
* the **status** (:func:`status_of`), about twice a second and right after a bin / parameter change: what does change
  (temperature, bin, gain, exposure, corrections, the wavelength axis, ...).

Both are plain values (no arrays: the wavelength axis is its first centre, last centre and count; it is a uniform grid)
and each is cut to fit one control message (:func:`fit`). Every read is guarded: a camera that fails a read leaves the
key out instead of ending the process.
"""
from __future__ import annotations

import dataclasses
import logging

from . import ipc
from .sink_codec import to_plain

logger = logging.getLogger(__name__)

#: Keys of the status dropped first (in this order) when it does not fit one message.
CAMERA_READINGS = ("current_bin", "width", "height", "gain", "exposure_ms", "dark_enabled", "target_temperature",
                   "cooling_state", "frame_rate")        # what a stopped engine's camera still "reads" (kept by the host)
OPTIONAL_STATUS_KEYS = ("raw_saturation", "saturation_live", "provenance", "correction", "binning")


def _safe(call, default=None):
    """``call()``, or ``default`` when it raises (a camera that cannot answer must not stop the report)."""
    try:
        return call()
    except Exception as exc:
        logger.debug("status read failed: %s", exc)
        return default


def _pair(value):
    """``[a, b]`` of floats, or ``None``."""
    return None if value is None else [float(value[0]), float(value[1])]


def describe_backend(backend, config=None) -> dict:
    """The camera descriptor of an open ``backend`` (plain values; see the module docstring)."""
    info = backend.info
    pitch = float(getattr(info, "pixel_size", 1.0) or 1.0)
    descriptor = {
        "backend": str(getattr(config, "camera_backend", "") or ""),
        "model": _safe(backend.model_name), "serial": _safe(backend.serial_number),
        "info": {"camera_id": int(getattr(info, "camera_id", 0) or 0), "bit_depth": int(info.bit_depth),
                 "pixel_size": pitch, "width": int(info.width), "height": int(info.height),
                 "image_format": str(getattr(info, "image_format", ""))},
        "gain_range": _pair(_safe(lambda: backend.gain_range)),
        "exposure_range_us": _pair(_safe(lambda: backend.exposure_range_us)),
        "bins": [int(b) for b in (_safe(backend.get_bins, ()) or ())],
        "current_bin": int(_safe(lambda: backend.current_bin, 1) or 1),
        "sensor_bit_depth": _safe(backend.sensor_bit_depth, int(info.bit_depth)),
        "saturation_level": _safe(backend.saturation_level),
        "cooling_supported": bool(_safe(backend.cooling_supported, False)),
        "target_temperature_range": _pair(_safe(backend.target_temperature_range)),
        "firmware_version": _safe(lambda: getattr(backend, "firmware_version")()) if callable(
            getattr(backend, "firmware_version", None)) else None,
    }
    return {key: value for key, value in to_plain(descriptor).items() if value is not None}


def status_of(backend, engine=None, camera_open: bool = True) -> dict:
    """The status record: camera readings (only while ``camera_open``) and the engine's own state."""
    status: dict = {}
    if backend is not None and camera_open:
        info = _safe(lambda: backend.info)
        status.update(
            temperature=_safe(backend.get_temperature), cooling_state=_safe(backend.cooling_state),
            target_temperature=_safe(backend.get_target_temperature), current_bin=_safe(lambda: backend.current_bin),
            gain=_safe(lambda: getattr(backend, "gain", None)), exposure_ms=_safe(lambda: getattr(backend, "exposure_ms", None)),
            frame_rate=_safe(backend.frame_rate), dropped=_safe(backend.dropped_images_count),
            width=None if info is None else int(info.width), height=None if info is None else int(info.height),
            dark_enabled=_safe(lambda: bool(getattr(backend, "_dark_enabled", True))))
    if engine is not None:
        status.update(
            saturation_tracking=_safe(lambda: bool(engine.saturation_tracking)),
            geometry=_safe(lambda: [bool(v) for v in engine.geometry()]),
            wavelength_range=_pair(_safe(lambda: engine.wavelength_range)),
            range_pending=_safe(lambda: bool(engine.wavelength_range_pending)),
            bin_pending=_safe(lambda: bool(engine.bin_pending)),
            params_pending=_safe(lambda: bool(engine.params_pending)),
            correction=_safe(engine.correction_info), binning=_safe(engine.binning_info),
            provenance=_safe(engine.calibration_provenance), range_metadata=_safe(engine.wavelength_range_metadata),
            record_layout=_safe(engine.recording_layout), rate_estimate=_safe(engine.frame_rate_estimate),
            saturation_live=_safe(engine.saturation_live_info),
            # the wavelength calibration in use (bin 1): the engine changes ``config.m`` / ``config.c`` (a stored profile, an
            # applied one); the GUI's copy of the config must follow, as it does when both share the object (thread mode)
            wavelength_base=_safe(lambda: [float(engine.config.m), float(engine.config.c)]))
        raw = _safe(engine.latest_raw_saturation)               # the Clipped tile's mailbox (a frozen dataclass of numbers)
        if raw is not None:
            status["raw_saturation"] = _safe(lambda: dataclasses.asdict(raw))
        lambda_out = _safe(lambda: engine.binner_lambda_out)       # a property
        if lambda_out is not None and len(lambda_out):
            status["lambda_out"] = [float(lambda_out[0]), float(lambda_out[-1]), int(len(lambda_out))]
    return fit({key: value for key, value in to_plain(status).items() if value is not None})


def fit(status: dict) -> dict:
    """``status`` cut until it is a valid control message (optional keys first, then the longest strings)."""
    for key in (None,) + OPTIONAL_STATUS_KEYS:
        if key is not None:
            status.pop(key, None)
        try:
            ipc.validate(ipc.Message(ipc.STATUS, status))
            return status
        except ipc.ProtocolError:
            continue
    return {key: value for key, value in status.items() if isinstance(value, (int, float, bool))}


def lambda_axis(triple):
    """The wavelength centres ``[first, last, n]`` of a status as an array (a uniform grid), or ``None``."""
    import numpy as np
    if not triple:
        return None
    first, last, count = float(triple[0]), float(triple[1]), int(triple[2])
    return np.linspace(first, last, count) if count > 1 else np.array([first])


__all__ = ["CAMERA_READINGS", "describe_backend", "fit", "lambda_axis", "status_of"]
