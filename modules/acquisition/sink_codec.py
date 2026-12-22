"""The engine's sink callbacks as messages and blobs, and back (Phase 2B.2).

Every :class:`~modules.acquisition.engine.AcquisitionSink` callback the acquisition process forwards is either

* **small** (a number, a string, a short dict): one ``sink`` event ``{"name", "args"}`` of plain values; or
* **large** (a snapshot, the stages of a frame, a per-pixel ceiling): a *blob* (:mod:`modules.acquisition.blob_pool`)
  whose small descriptor travels in a ``blob`` event.

:func:`encode` turns a callback into ``("sink", args)`` or ``("blob", kind, meta, arrays)``; :func:`decode_sink` and
:func:`decode_blob` rebuild the callback's arguments on the GUI side, so a listener sees what a sink sees.

``frame`` (the display frame) is not here: it goes through the display ring. ``error`` keeps its own event.
``wavelength_applied`` / ``wavelength_failed`` carry a calibration *object*: 2B.4 forwards its numbers
(``recording_wire.profile_summary``), and the GUI process answers with the object it sent. Two more blob kinds exist for
the recording: ``json`` (a manifest or report of any size, as plain JSON) and ``raw_tap`` (the frames of a saturation tap).

Data conventions:
    Plain = ``None``/``bool``/``int``/``float``/``str`` and ``list``/``tuple``/``dict`` of them; numpy scalars become
    Python numbers (:func:`to_plain`). A rebuilt packet is the same dataclass a thread-mode sink receives, its arrays
    private and read-only.
"""
from __future__ import annotations

import numpy as np

from modules.frame_exchange.snapshot import FrameSnapshot, FrameStages

#: Callbacks that travel as one ``sink`` event, with the number of arguments each has.
PLAIN = {"correction_status": 1, "sharpness": 1, "bin_applied": 1, "bin_failed": 2, "params_applied": 0,
         "params_failed": 1, "target_temperature_applied": 1, "target_temperature_failed": 1, "frame_rate": 1,
         "wavelength_range_applied": 1, "wavelength_range_failed": 2, "wavelength_applied": 1, "wavelength_failed": 2}
#: Callbacks that travel as a blob.
BLOBS = ("snapshot", "frame_stages", "saturation_ceiling")
#: Callbacks that are never bridged by this codec.
NOT_BRIDGED = ("frame", "error")


def to_plain(value):
    """``value`` with numpy scalars as Python numbers and containers rebuilt; arrays are refused."""
    if isinstance(value, np.ndarray):
        raise TypeError("an array is not a plain value")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_plain(v) for v in value) if isinstance(value, list) else tuple(to_plain(v) for v in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"{type(value).__name__} is not a plain value")


def _tuple(value):
    return tuple(value) if isinstance(value, (list, tuple)) else value


def encode(name: str, args: tuple):
    """The wire form of callback ``name(*args)``.

    Returns:
        ``("sink", plain_args_list)`` or ``("blob", kind, meta, arrays)``.

    Raises:
        KeyError: a callback this codec does not carry. TypeError: an argument that cannot be sent.
    """
    if name in PLAIN:
        if len(args) != PLAIN[name]:
            raise TypeError(f"{name} takes {PLAIN[name]} arguments, got {len(args)}")
        return "sink", [to_plain(a) for a in args]
    if name == "saturation_ceiling":
        (ceiling,) = args
        if isinstance(ceiling, np.ndarray) and ceiling.ndim > 0:
            return "blob", "saturation_ceiling", {}, {"ceiling": ceiling}
        return "sink", [to_plain(ceiling)]
    if name == "snapshot":
        (packet,) = args
        arrays = {"image": np.asarray(packet.image)}
        if packet.clipped is not None:
            arrays["clipped"] = np.asarray(packet.clipped)
        level = packet.saturation_level
        meta = {"request_id": int(packet.request_id), "timestamp": float(packet.timestamp),
                "camera_bin": int(packet.camera_bin), "raw_inverted": bool(packet.raw_inverted),
                "dark_enabled": bool(packet.dark_enabled), "dark_applied": bool(packet.dark_applied),
                "stage": str(packet.stage), "saturation_level": None if level is None else to_plain(level)}
        return "blob", "snapshot", meta, arrays
    if name == "frame_stages":
        (packet,) = args
        arrays = {f"image:{stage}": np.asarray(image) for stage, image in packet.images.items()}
        if packet.wavelengths_nm is not None:
            arrays["wavelengths_nm"] = np.asarray(packet.wavelengths_nm)
        meta = {"stages": list(packet.images), "timestamp": float(packet.timestamp), "camera_bin": int(packet.camera_bin),
                "raw_inverted": bool(packet.raw_inverted), "dark_applied": bool(packet.dark_applied),
                "smile_applied": bool(packet.smile_applied), "keystone_applied": bool(packet.keystone_applied),
                "valid_rows": [int(v) for v in packet.valid_rows], "valid_columns": [int(v) for v in packet.valid_columns]}
        return "blob", "frame_stages", meta, arrays
    raise KeyError(name)


def _readonly(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array


def decode_sink(name: str, args: list) -> tuple:
    """The arguments of callback ``name`` rebuilt from a ``sink`` event's ``args``."""
    if name == "correction_status":
        (status,) = args
        return ({key: _tuple(value) for key, value in status.items()},)
    if name == "wavelength_range_applied":
        (info,) = args
        return ({key: _tuple(value) for key, value in info.items()},)
    if name == "wavelength_range_failed":
        requested, message = args
        return _tuple(requested), message
    return tuple(args)


def decode_blob(kind: str, meta: dict, arrays: dict) -> tuple:
    """``(callback name, arguments)`` rebuilt from a received blob."""
    if kind == "json":
        return "json", (str(meta["what"]), meta["data"], {k: v for k, v in meta.items() if k not in ("what", "data")})
    if kind == "raw_tap":
        return "raw_tap", (int(meta["id"]), [arrays["frames"][i] for i in range(int(meta.get("frames", 0)))] if arrays else [])
    if kind == "saturation_ceiling":
        return "saturation_ceiling", (_readonly(arrays["ceiling"]),)
    if kind == "snapshot":
        packet = FrameSnapshot(
            request_id=meta["request_id"], image=_readonly(arrays["image"]), timestamp=meta["timestamp"],
            camera_bin=meta["camera_bin"], raw_inverted=meta["raw_inverted"], dark_enabled=meta["dark_enabled"],
            dark_applied=meta["dark_applied"], stage=meta["stage"],
            clipped=_readonly(arrays["clipped"]) if "clipped" in arrays else None,
            saturation_level=meta["saturation_level"])
        return "snapshot", (packet,)
    if kind == "frame_stages":
        images = {stage: _readonly(arrays[f"image:{stage}"]) for stage in meta["stages"]}
        packet = FrameStages(
            images=images, timestamp=meta["timestamp"], camera_bin=meta["camera_bin"], raw_inverted=meta["raw_inverted"],
            dark_applied=meta["dark_applied"], smile_applied=meta["smile_applied"],
            keystone_applied=meta["keystone_applied"], valid_rows=tuple(meta["valid_rows"]),
            valid_columns=tuple(meta["valid_columns"]),
            wavelengths_nm=_readonly(arrays["wavelengths_nm"]) if "wavelengths_nm" in arrays else None)
        return "frame_stages", (packet,)
    raise KeyError(kind)


__all__ = ["BLOBS", "NOT_BRIDGED", "PLAIN", "decode_blob", "decode_sink", "encode", "to_plain"]
