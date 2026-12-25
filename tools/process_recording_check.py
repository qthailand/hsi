"""Phase 2B.4 end-to-end check of recording through the acquisition process, on the real camera of this PC.

    python tools/process_recording_check.py [--mode process|thread] [--seconds 3] [--synthetic] [--out report.json]
                                            [--png window.png] [--skip-kill]

Every scan is a *free* scan (stage type "free": the camera records for a few seconds, no stage is touched). Steps, each
PASS / FAIL with a number: preview and recording layout -> dark capture -> scan with Keep Spectrogram (cube, raw
spectrogram, line rate, metadata, memory held) -> export (HDF5 of the raw spectrogram, ENVI BIP of the cube) -> a slow
save that outlives a new scan -> saturation measurement tap -> wavelength / smile / resolution requests -> the acquisition
process killed during a scan (the scan is kept and marked incomplete, reconnect, a new scan works; process mode only) ->
closing the window like the application does (no stray process).

The camera's calibration profiles are used through a private copy (the dark capture of this check must not end up in the
real profile), and the exported files are deleted at the end.

Run it once per mode and compare the two reports: ``--out`` writes the facts that must agree between thread and process
mode (shapes, dtype, line rate, metadata keys). ``--synthetic`` uses the synthetic camera (no hardware). Exit code 0 only
when every step passed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import psutil
from PyQt5.QtWidgets import QApplication, QMessageBox

APP = None
RESULTS: list[dict] = []
FACTS: dict = {}
SCRATCH: list[str] = []            # temporary folders, removed at the end


def scratch(prefix):
    SCRATCH.append(tempfile.mkdtemp(prefix=prefix))
    return SCRATCH[-1]


def pump(predicate, timeout):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        APP.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    APP.processEvents()
    return bool(predicate())


def step(name):
    def deco(fn):
        def run(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                detail = fn(*args, **kwargs)
                ok = True
            except AssertionError as exc:
                ok, detail = False, f"assertion: {exc}"
            except Exception as exc:                                                  # noqa: BLE001 - a check reports
                ok, detail = False, f"{type(exc).__name__}: {exc}"
            RESULTS.append({"step": name, "ok": ok, "detail": detail, "s": round(time.perf_counter() - t0, 2)})
            print(f"{'PASS' if ok else 'FAIL'}  {name:<52} {detail}", flush=True)
            return ok
        return run
    return deco


def children():
    """Live descendants. Not multiprocessing's resource tracker: on Linux it starts with the first spawned process and
    lives as long as this one."""
    found = []
    for p in psutil.Process().children(recursive=True):
        try:
            if p.is_running() and p.status() != psutil.STATUS_ZOMBIE \
                    and not any("multiprocessing.resource_tracker" in a for a in p.cmdline()):
                found.append(p)
        except psutil.NoSuchProcess:
            pass
    return found


def main():
    global APP
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="process", choices=("process", "thread"))
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--png", default=None)
    ap.add_argument("--skip-kill", action="store_true")
    args = ap.parse_args()
    os.environ["HSI_ACQUISITION_MODE"] = args.mode
    APP = QApplication.instance() or QApplication([])
    for name in ("critical", "warning", "information", "question"):
        setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Yes))

    from config import load_app_config
    from controllers.scan_controller import ScanController
    from windows.scan_window import ScanWindow
    cfg = load_app_config()
    cfg.stage_type = "free"                                   # no stage motion, whatever config/scan.json says
    cfg.record_storage = "preallocated"
    if args.synthetic:
        from modules.acquisition.synthetic_camera import SyntheticCamera
        synthetic = {"rate_hz": 100, "cooling": True, "rows": 552, "columns": 1608}
        cfg.camera_profile_folder = scratch("hsi_profiles_")
        cfg._wavelength_profile = None      # the machine's calibration is of its own camera, not of the synthetic one
        if args.mode == "process":
            cfg._process_backend = {"kind": "synthetic", "args": synthetic}
        else:
            import modules.camera as cameras
            cameras.create_backend = lambda config: SyntheticCamera(**synthetic)
    else:
        private = scratch("hsi_profiles_")                # the check captures a dark: never into the real profile
        if os.path.isdir(cfg.camera_profile_folder):
            shutil.copytree(cfg.camera_profile_folder, private, dirs_exist_ok=True)
        cfg.camera_profile_folder = private
    process = args.mode == "process"
    print(f"python {sys.version.split()[0]}; mode {args.mode}; camera: {'synthetic' if args.synthetic else cfg.camera_backend}",
          flush=True)

    win = ScanWindow(cfg)
    win.free_duration_spin.setValue(args.seconds)
    win.camera_controls.keep_spectrogram_check.setChecked(True)
    c = ScanController(win, cfg, persist_settings=False)
    win.controller = c
    out_dir = scratch("hsi_recording_check_")

    @step("preview runs and the recording layout is known")
    def preview():
        assert pump(lambda: c.preview_frame_index >= 10, 90), "no preview frames"
        assert pump(lambda: c.preview_thread.recording_layout() is not None, 60), "no recording layout"
        pump(lambda: False, 1.5)
        layout = c.preview_thread.recording_layout()
        FACTS["layout"] = {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in layout.items()}
        FACTS["bin"] = int(c.backend.current_bin)
        return f"{c.backend.model_name()} bin {FACTS['bin']}, binned {layout['binned_shape']}, raw {layout['raw_shape']}"
    if not preview():
        return finish(args, win, c)

    @step("dark capture")
    def dark():
        c.dark_lib.n_frames = 10
        c.start_dark_capture()
        assert pump(lambda: not c.dark_lib.is_collecting, 120), "dark capture did not end"
        leak = (getattr(c.dark_lib, "last_capture", None) or {}).get("light_leak")
        # a refused capture loads the stored dark again, so "there is a dark" alone says nothing about this capture
        saved = (getattr(c.dark_lib, "last_capture", None) or {}).get("saved")
        assert saved and c.dark_reference is not None, \
            "the new dark was not saved" + (": light reaches the sensor - cap the lens and run again" if leak else "")
        return f"{c.dark_reference['n_frames']} frames, mean {float(np.mean(c.dark_reference['mean'])):.1f}"
    dark()

    def stage_idle():
        # A scan's cube is ready before its stage thread has ended; Start is refused until then. A person clicks later
        # than that, a script that did not process events since (the export) does not.
        assert pump(lambda: c.stage is None, 60), "the last scan's stage thread did not end"

    def run_scan():
        stage_idle()
        win._pending_cube = win._pending_spectrogram = None
        win._result_at_risk = False
        win.start_scan_discarding()
        assert pump(lambda: c.state == c.PREVIEW and win._pending_cube is not None, 120), f"scan did not finish ({c.state})"

    @step("scan with Keep Spectrogram")
    def scan():
        run_scan()
        cube, sp = win._pending_cube, win._pending_spectrogram
        assert sp is not None and sp.shape[0] == cube.shape[1], "spectrogram and cube lines differ"
        meta = c._raw_metadata
        rate = float(meta["line_rate_hz"])
        expected = rate * args.seconds
        assert 0.8 * expected <= cube.shape[1] <= 1.2 * expected, f"{cube.shape[1]} lines for {expected:.0f} expected"
        assert not c._scan_incomplete, c._scan_incomplete
        # the rate is measured on this same recording, so only the camera's own count can show a lost frame
        missing = meta.get("frames_missing_by_id", meta.get("frames_missing"))
        assert not missing, f"{missing} frames missing"
        lost = "not countable" if missing is None else 0
        FACTS.update(cube_shape=[cube.shape[0], cube.shape[2]], cube_dtype=str(cube.dtype), raw_shape=list(sp.shape[1:]),
                     raw_dtype=str(sp.dtype), lines=int(cube.shape[1]), line_rate_hz=round(rate, 2),
                     metadata_keys=sorted(meta), saturation_keys=sorted(c.last_scan_saturation or {}),
                     camera_hz=meta.get("frame_rate_hz") or getattr(c.backend, "frame_rate", lambda: None)(),
                     exposure_ms=meta.get("exposure_ms"))
        held = c.preview_thread.held_bytes() if process else None
        return (f"cube {cube.shape} {cube.dtype}, raw {tuple(sp.shape)}, {rate:.2f} Hz ({meta['line_rate_source']}), "
                f"frames missing {lost}, held {held}")
    if not scan():
        return finish(args, win, c)

    @step("export: HDF5 (raw) and ENVI BIP (cube)")
    def export():
        import h5py
        from modules.cube_io import HypercubeWriter, parse_envi_header, save_hdf5
        cube, sp = win._pending_cube, win._pending_spectrogram
        h5 = os.path.join(out_dir, "scan.h5")
        save_hdf5(h5, sp, metadata=win._pending_spectrogram_metadata)
        with h5py.File(h5, "r") as f:
            data = f["spectrogram"]
            assert data.shape == tuple(sp.shape) and data.dtype == sp.dtype
            for i in (0, len(sp) // 2, len(sp) - 1):
                assert np.array_equal(data[i], np.asarray(sp[i])), f"frame {i} differs in the file"
        bip = os.path.join(out_dir, "scan.bip")
        HypercubeWriter(save_path=bip, config=dict(c._raw_metadata), hypercube=np.transpose(cube, (2, 0, 1)),
                        linear_spectrum=np.asarray(win._pending_wavelengths, float), camera_bin=FACTS["bin"]).run()
        header = parse_envi_header(bip)
        assert (int(header["samples"]), int(header["lines"]), int(header["bands"])) == (cube.shape[1], cube.shape[0], cube.shape[2])
        assert os.path.getsize(bip) == cube.size * cube.itemsize
        return f"{os.path.getsize(h5) / 1e6:.0f} MB h5, {os.path.getsize(bip) / 1e6:.0f} MB bip ({header['interleave']})"
    export()

    @step("a save goes on through a new scan; memory comes back")
    def save_during_scan():
        import h5py
        from modules.cube_io.hdf5_worker import HDF5SaveWorker
        sp = win._pending_spectrogram
        n, first = len(sp), np.asarray(sp[0]).copy()
        delay = min(0.03, 20.0 / n)                       # slow enough to overlap the scan, at most 20 s in all
        limit = 120 + n * first.nbytes / 15e6             # gzip on one core: allow for 15 MB/s, whatever the frame size

        class Slow:
            def __init__(self, base):
                self.base, self.shape, self.dtype = base, base.shape, base.dtype

            def __len__(self):
                return len(self.base)

            def __getitem__(self, i):
                time.sleep(delay)
                return self.base[i]

        done = {}
        worker = HDF5SaveWorker(os.path.join(out_dir, "slow.h5"), Slow(sp))
        worker.finished.connect(lambda p: done.setdefault("ok", p))
        worker.failed.connect(lambda m: done.setdefault("failed", m))
        worker.start()
        sp = None
        run_scan()                                            # the old spectrogram's save is still running
        overlapped = "ok" not in done
        assert pump(lambda: done, limit) and "ok" in done, done or f"the save did not end in {limit:.0f} s"
        with h5py.File(done["ok"], "r") as f:
            data = f["spectrogram"]
            assert data.shape[0] == n and np.array_equal(data[0], first), "the saved file is not the first scan"
        win._pending_spectrogram = win._pending_cube = None
        c._recorded_frames = None
        import gc
        gc.collect()
        if process:
            assert pump(lambda: c.preview_thread.held_bytes("raw") == 0, 30), f"raw still held: {c.preview_thread.held_bytes('raw')}"
        return f"{n} frames saved, save overlapped the scan: {overlapped}"
    save_during_scan()

    @step("saturation measurement tap")
    def tap():
        from modules.acquisition.saturation_measure import EngineFrameSource
        source = EngineFrameSource(c.preview_thread, "check")
        snap = source.snapshot()
        frames = source.grab(4, 15)
        assert len(frames) == 4, f"{len(frames)} frames"
        assert source.restore(snap) == []
        return f"4 frames {frames[0].shape} {frames[0].dtype}, camera restored"
    tap()

    @step("wavelength / smile / resolution requests")
    def calibration():
        from modules.contracts import WavelengthCalibration
        info = c.backend.info
        pix = tuple(float(x) for x in range(100, info.width - 100, 200))
        profile = WavelengthCalibration(m=0.29 * FACTS["bin"], c=400.0, r2=0.9999, rms_nm=0.1, pixels=pix,
                                        wavelengths=tuple(400.0 + 0.29 * FACTS["bin"] * p for p in pix),
                                        camera_bin=FACTS["bin"], frame_shape=(info.height, info.width), selected_row=3)
        got, errors = [], []
        c.preview_thread.wavelength_applied.connect(got.append)
        c.preview_thread.error.connect(errors.append)
        c.apply_wavelength_calibration(profile)
        assert pump(lambda: got, 20), "wavelength_applied not seen"
        assert got[0] is profile
        c.load_smile_model(os.path.join(out_dir, "no_such_smile.npz"))
        c.reload_spectral_resolution()
        pump(lambda: False, 1.5)
        assert any("Smile model load failed" in e for e in errors), errors
        return "applied (same object back), a missing smile model is reported"
    calibration()

    if process and not args.skip_kill:
        @step("acquisition process killed mid-scan, then recovery")
        def kill():
            stage_idle()
            win._pending_cube = win._pending_spectrogram = None
            win._result_at_risk = False
            win.free_duration_spin.setValue(10.0)
            win.start_scan_discarding()
            assert pump(lambda: c.state == c.SCANNING and c.preview_thread.recorded_count() > 50, 120), "scan not running"
            pid = c.preview_thread.process.pid
            c.preview_thread.process.kill()
            # the cube is there before the dead process's "finished" has been handled: a reconnect in between would
            # be ended by it
            assert pump(lambda: win._pending_cube is not None and c.state == c.ERROR, 60), \
                f"no cube after the death, or no error state ({c.state})"
            cube = win._pending_cube
            assert c._scan_incomplete and "lost" in c._scan_incomplete, c._scan_incomplete
            assert float(np.asarray(cube[:, 0, :]).mean()) >= 0.0 and cube.shape[1] > 20
            kept = cube.shape[1]
            c.reconnect_camera()
            assert c.preview_thread.process.pid != pid
            assert pump(lambda: c.preview_thread.recording_layout() is not None, 120), "no layout after reconnect"
            pump(lambda: False, 1.5)
            win.free_duration_spin.setValue(args.seconds)
            run_scan()
            assert not c._scan_incomplete
            return f"{kept} lines kept and marked incomplete; after reconnect {win._pending_cube.shape[1]} lines, complete"
        kill()

    if args.png:
        try:
            win.grab().save(args.png)
            print(f"window grab saved: {args.png}")
        except Exception as exc:                                                       # noqa: BLE001
            print(f"no window grab: {exc}")
    return finish(args, win, c)


def finish(args, win, c):
    pids = [p.pid for p in children()] if args.mode == "process" else []

    @step("closing the window ends everything")
    def close():
        win._pending_cube = win._pending_spectrogram = None
        win._close_confirmed = True
        win.close()
        APP.processEvents()
        assert pump(lambda: not [p for p in children() if p.pid in pids], 20), "a child process is still running"
        return "no stray process"
    close()
    ok = all(r["ok"] for r in RESULTS)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"python": sys.version.split()[0], "mode": args.mode, "synthetic": args.synthetic,
                       "facts": FACTS, "results": RESULTS}, fh, indent=1)
    print("ALL PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        status = main()
    finally:
        for folder in SCRATCH:
            shutil.rmtree(folder, ignore_errors=True)
    sys.exit(status)
