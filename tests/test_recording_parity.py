"""Thread mode and process mode record the same data (Phase 2B.5).

The synthetic camera with ``pattern=True`` delivers a texture that repeats every 8 frames, so two runs that started at
different frames can be aligned exactly. Per frame / per cube line hashes are compared, never "looks similar": the raw
frames, the binned cube, the metadata and the calibration of the scan, the factors multiplied into a recording, the HDF5
file and the ENVI BIP file. Real child processes; run this file on its own.
"""
from __future__ import annotations

import hashlib
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import test_recording_process as base
from modules.acquisition.synthetic_camera import SyntheticCamera

PATTERN = {"pattern": True}
VOLATILE = ("started_at", "ended_at", "duration", "line_rate", "recorder_", "record_", "sensor_temperature", "temperature",
            "scan_", "frame_rate", "camera_fps", "processing_", "page_faults", "prepare", "memory")


def stable(meta: dict) -> dict:
    return {k: v for k, v in meta.items() if not k.startswith(VOLATILE)
            and not any(t in k for t in ("_us", "_ms", "_ns", "recorded", "time", "frames"))}


def sha(array) -> str:
    return hashlib.sha1(np.ascontiguousarray(array).tobytes()).hexdigest()


def aligned(a: list, b: list) -> int:
    """The shift ``s`` (0..7) with ``a[i + s] == b[i]`` for every i they share (a, b are per-frame hashes of runs that start
    at frames that differ by ``s`` modulo 8); -1 if none."""
    for s in range(8):
        n = min(len(a) - s, len(b)) - 8
        if n > 40 and a[s:s + n] == b[:n]:
            return s
    for s in range(8):
        n = min(len(b) - s, len(a)) - 8
        if n > 40 and b[s:s + n] == a[:n]:
            return -s - 100
    return -1


class Run:
    """What one mode produced."""


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """One scan with Keep Spectrogram per mode (the same wavelength profile applied first), exported both ways."""
    from PyQt5.QtWidgets import QMessageBox
    from modules.contracts import WavelengthCalibration
    from modules.cube_io import HypercubeWriter, parse_envi_header, save_hdf5
    import h5py
    mp = pytest.MonkeyPatch()
    out = {}
    try:
        for mode in ("thread", "process"):
            r = Run()
            r.mode = mode
            c, win = base.make_controller(mp, mode, seconds=2.0, raw=True, camera_args=PATTERN)
            try:
                info = c.backend.info
                pix = tuple(float(x) for x in range(100, info.width - 100, 100))
                profile = WavelengthCalibration(m=0.29 * c.backend.current_bin, c=400.0, r2=0.9999, rms_nm=0.1, pixels=pix,
                                                wavelengths=tuple(400.0 + 0.29 * c.backend.current_bin * p for p in pix),
                                                camera_bin=int(c.backend.current_bin), frame_shape=(info.height, info.width),
                                                selected_row=3)
                got = []
                c.preview_thread.wavelength_applied.connect(got.append)
                c.apply_wavelength_calibration(profile)
                assert base.pump(lambda: got, 30)
                base.pump(lambda: False, 1.0)
                base.scan(c, win)
                cube, sp = win._pending_cube, win._pending_spectrogram
                r.cube_lines = [sha(cube[:, j, :]) for j in range(cube.shape[1])]
                r.raw_frames = [sha(sp[j]) for j in range(len(sp))]
                r.first_index = None
                camera = SyntheticCamera(**dict(base.ARGS, **PATTERN))
                camera.set_bin(int(c.backend.current_bin))
                # which phase of the 8-frame cycle is each raw frame (the step is 100 per phase at pixel (0, 0))?
                phases = [int(sp[j][0, 0]) // 100 for j in range(len(sp))]
                r.phases_ok = all((b - a) % 8 == 1 for a, b in zip(phases, phases[1:]))
                r.exact = all(np.array_equal(np.asarray(sp[j]), camera.frame_at(phases[j])) for j in range(0, len(sp), 7))
                r.shape = (cube.shape, str(cube.dtype), tuple(sp.shape), str(sp.dtype))
                r.meta = dict(c._raw_metadata)
                r.saturation_keys = sorted(c.last_scan_saturation or {})
                r.wavelengths = np.asarray(win._pending_wavelengths, float).copy()
                r.provenance = c.preview_thread.calibration_provenance()
                h5 = str(tmp_path_factory.mktemp("h5") / f"{mode}.h5")
                save_hdf5(h5, sp, metadata=win._pending_spectrogram_metadata)
                with h5py.File(h5, "r") as f:
                    d = f["spectrogram"]
                    r.h5_frames = [sha(d[j]) for j in range(d.shape[0])]
                    r.h5_attrs = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in f.attrs.items()}
                bip = str(tmp_path_factory.mktemp("bip") / f"{mode}.bip")
                HypercubeWriter(save_path=bip, config=dict(c._raw_metadata), hypercube=np.transpose(cube, (2, 0, 1)),
                                linear_spectrum=r.wavelengths, camera_bin=int(c.backend.current_bin)).run()
                r.header = parse_envi_header(bip)
                data = np.fromfile(bip, dtype=cube.dtype).reshape(cube.shape[0], cube.shape[1], cube.shape[2])
                r.bip_lines = [sha(data[:, j, :]) for j in range(data.shape[1])]
                r.bip_equals_cube = bool(np.array_equal(data, cube))
                # calibration factors multiplied into a recording (the recorded frames are float32 counts * factors)
                layout = c.preview_thread.recording_layout()
                h, b = layout["binned_shape"]
                factors = (1.0 + (np.arange(h, dtype=np.float32)[:, None] % 7) * 0.25 + np.arange(b, dtype=np.float32)[None, :] * 0.01).astype(np.float32)
                _, live, frames, _, _, _ = base.record(c.preview_thread, 1.5, factors=factors)
                r.factors = factors
                r.factored_dtype = str(frames[0].dtype)
                r.factored_lines = [sha(f) for f in frames]
                r.factored_counts_ok = None
                out[mode] = r
            finally:
                win._pending_cube = win._pending_spectrogram = None
                base.close_window(win)
    finally:
        mp.undo()
    return out


def test_the_raw_frames_are_exactly_what_the_camera_delivered(runs):
    for r in runs.values():
        assert r.phases_ok, r.mode                      # none lost, none repeated, in order
        assert r.exact, r.mode                          # every 7th frame equals the texture, pixel for pixel


def test_the_raw_frames_of_both_modes_are_the_same_frames(runs):
    shift = aligned(runs["thread"].raw_frames, runs["process"].raw_frames)
    assert shift != -1


def test_the_binned_cube_of_both_modes_is_the_same_cube(runs):
    t, p = runs["thread"], runs["process"]
    assert t.shape[0][0] == p.shape[0][0] and t.shape[0][2] == p.shape[0][2]            # (the number of lines differs by a frame)
    assert t.shape[1] == p.shape[1] and t.shape[2][1:] == p.shape[2][1:] and t.shape[3] == p.shape[3]
    # about the 2 s of the scan each: the synthetic camera has no clock, so a late stop or a catch-up burst adds lines
    for r in (t, p):
        assert 160 <= r.shape[0][1] <= 260, (r.mode, r.shape[0])
        assert r.shape[0][1] == r.shape[2][0], (r.mode, r.shape)           # one cube line per raw frame: none dropped
    assert aligned(t.cube_lines, p.cube_lines) != -1


def test_the_metadata_of_both_modes_agrees(runs):
    t, p = stable(runs["thread"].meta), stable(runs["process"].meta)
    assert set(t) == set(p)
    different = {k: (t[k], p[k]) for k in t if t[k] != p[k]}
    assert not different, different
    assert runs["thread"].saturation_keys == runs["process"].saturation_keys


def test_the_calibration_of_both_modes_agrees(runs):
    t, p = runs["thread"], runs["process"]
    # the process rebuilds the band centres from (first, last, n) in float64, the engine's grid is float32: <= 1e-4 nm apart
    assert t.wavelengths.shape == p.wavelengths.shape and np.allclose(t.wavelengths, p.wavelengths, rtol=0, atol=1e-4)
    drop = ("wavelength_profile_saved",)
    assert {k: v for k, v in t.provenance.items() if k not in drop} == {k: v for k, v in p.provenance.items() if k not in drop}


def test_hdf5_holds_the_same_raw_frames_and_attributes(runs):
    t, p = runs["thread"], runs["process"]
    for r in (t, p):
        assert r.h5_frames == r.raw_frames
    assert aligned(t.h5_frames, p.h5_frames) != -1
    drop = ("shape",)                                  # (the number of frames differs by one between two runs)
    assert stable({k: v for k, v in t.h5_attrs.items() if k not in drop}) == stable({k: v for k, v in p.h5_attrs.items() if k not in drop})


def test_envi_bip_holds_the_cube_and_the_same_header(runs):
    t, p = runs["thread"], runs["process"]
    for r in (t, p):
        assert r.bip_equals_cube and r.bip_lines == r.cube_lines
    keys = ("samples", "bands", "interleave", "data type", "byte order", "wavelength units", "bit depth")
    for k in set(t.header) & set(p.header) - {"acquisition time", "description", "scan line rate"}:
        if k in ("samples", "lines") or "recorded" in k or "frames" in k or k.startswith(("sensor temperature", "duration", "frame rate", "line rate", "date")):
            continue
        a, b = t.header[k], p.header[k]
        if isinstance(a, (list, tuple, np.ndarray)) or isinstance(b, (list, tuple, np.ndarray)):
            assert np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=1e-3), k    # band centres: float32 vs float64
        else:
            assert a == b, (k, a, b)
    assert set(t.header) == set(p.header)


def test_factors_multiplied_into_a_recording_give_the_same_float_frames(runs):
    t, p = runs["thread"], runs["process"]
    assert t.factored_dtype == p.factored_dtype == "float32"
    assert aligned(t.factored_lines, p.factored_lines) != -1
