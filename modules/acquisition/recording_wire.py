"""Plain-data forms of what crosses the process boundary for a recording (Phase 2B.4).

A recording's *storage plan* (:class:`~modules.acquisition.frame_store.RecordingPlan`) and a wavelength calibration
*profile* are objects; the control pipe carries only plain values (``ipc.validate``). These functions turn them into
dicts of plain values and back, so that both sides rebuild exactly the object the other described.

Nothing here touches shared memory or Qt.
"""
from __future__ import annotations

from . import frame_store as fs


def _layout_to_dict(layout) -> dict | None:
    if layout is None:
        return None
    return {"slot_shape": [int(n) for n in layout.slot_shape], "dtype": str(layout.dtype),
            "rows": None if layout.rows is None else [int(layout.rows[0]), int(layout.rows[1])]}


def _layout_from_dict(data) -> "fs.StreamLayout | None":
    if data is None:
        return None
    rows = data.get("rows")
    return fs.StreamLayout(tuple(int(n) for n in data["slot_shape"]), str(data["dtype"]),
                           None if rows is None else (int(rows[0]), int(rows[1])))


_PLAN_NUMBERS = ("frame_rate_hz", "seconds", "expected_frames", "reserve_frames", "record_frames_per_block",
                 "raw_frames_per_block", "low_water_frames", "max_locked_bytes", "budget_bytes")


def plan_to_dict(plan) -> dict:
    """The plain-data form of a ``RecordingPlan`` (small: well under one control message)."""
    data = {"record": _layout_to_dict(plan.record), "raw": _layout_to_dict(plan.raw),
            "slot_policy": str(plan.slot_policy), "lock_policy": str(plan.lock_policy)}
    for name in _PLAN_NUMBERS:
        value = getattr(plan, name)
        data[name] = float(value) if name in ("frame_rate_hz", "seconds") else int(value)
    return data


def plan_from_dict(data: dict):
    """The ``RecordingPlan`` that :func:`plan_to_dict` described.

    Raises:
        KeyError, ValueError, TypeError: ``data`` is not such a dict.
    """
    numbers = {name: (float(data[name]) if name in ("frame_rate_hz", "seconds") else int(data[name]))
               for name in _PLAN_NUMBERS}
    return fs.RecordingPlan(record=_layout_from_dict(data["record"]), raw=_layout_from_dict(data.get("raw")),
                            slot_policy=str(data["slot_policy"]), lock_policy=str(data["lock_policy"]), **numbers)


def profile_to_dict(profile) -> dict:
    """A ``WavelengthCalibration`` as plain values (its points are short lists)."""
    return {"m": float(profile.m), "c": float(profile.c), "r2": float(profile.r2), "rms_nm": float(profile.rms_nm),
            "pixels": [float(v) for v in profile.pixels], "wavelengths": [float(v) for v in profile.wavelengths],
            "camera_bin": int(profile.camera_bin), "frame_shape": [int(v) for v in profile.frame_shape],
            "selected_row": int(profile.selected_row)}


def profile_from_dict(data: dict):
    """The ``WavelengthCalibration`` that :func:`profile_to_dict` described (not yet validated)."""
    from modules.contracts import WavelengthCalibration
    return WavelengthCalibration(
        m=float(data["m"]), c=float(data["c"]), r2=float(data["r2"]), rms_nm=float(data["rms_nm"]),
        pixels=tuple(float(v) for v in data["pixels"]), wavelengths=tuple(float(v) for v in data["wavelengths"]),
        camera_bin=int(data["camera_bin"]), frame_shape=tuple(int(v) for v in data["frame_shape"]),
        selected_row=int(data["selected_row"]))


def profile_summary(profile) -> dict:
    """What the engine's ``wavelength_applied`` / ``_failed`` tell the GUI about a profile (the GUI keeps the object it
    sent and matches by these numbers)."""
    return {"m": float(profile.m), "c": float(profile.c), "camera_bin": int(profile.camera_bin),
            "rms_nm": float(profile.rms_nm)}


def summary_matches(summary: dict, profile) -> bool:
    """Whether ``summary`` (:func:`profile_summary`) describes ``profile``."""
    return (float(summary.get("m", float("nan"))) == float(profile.m) and float(summary.get("c", float("nan"))) == float(profile.c)
            and int(summary.get("camera_bin", -1)) == int(profile.camera_bin))


__all__ = ["plan_from_dict", "plan_to_dict", "profile_from_dict", "profile_summary", "profile_to_dict", "summary_matches"]
