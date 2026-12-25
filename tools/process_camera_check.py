"""Phase 2B.3 end-to-end check of the camera in the acquisition process, on the real camera of this PC.

    python tools/process_camera_check.py [--seconds 5] [--synthetic] [--out report.json] [--png window.png]

Steps (each prints PASS / FAIL and a number): connect -> descriptor and status readers -> preview frames and rate ->
gain / exposure -> bin change -> cooler target (if the camera has one) -> stop / start -> disconnect / reconnect ->
process killed while streaming and recovered -> ScanController + ScanWindow in process mode (frames, window grab saved
as PNG) -> closing the window like the application does (exit path, no stray process) -> the camera can be opened again
by a plain open in THIS process (its SDK handle was released by the child). ``--synthetic`` runs the same on the
synthetic camera (no hardware). Exit code 0 only when every step passed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psutil
from PyQt5.QtWidgets import QApplication, QMessageBox

from config import load_app_config
from modules.acquisition.host import HostSpec
from modules.acquisition.proxy import AcquisitionProxy

APP = None
RESULTS: list[dict] = []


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
            print(f"{'PASS' if ok else 'FAIL'}  {name:<46} {detail}", flush=True)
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


class Rig:
    """One acquisition process and the counters of what the proxy emitted."""

    def __init__(self, cfg, backend, heartbeat=0.25):
        self.proxy = AcquisitionProxy(HostSpec(config=cfg, backend=backend, heartbeat_interval_s=heartbeat, allow_debug=True))
        self.frames, self.errors, self.ended, self.applied = [], [], [], {}
        p = self.proxy
        p.frame_ready.connect(lambda image, fps, ts: self.frames.append((time.perf_counter(), fps)))
        p.error.connect(self.errors.append)
        p.finished.connect(lambda: self.ended.append(time.perf_counter()))
        p.params_applied.connect(lambda: self.applied.__setitem__("params", True))
        p.bin_applied.connect(lambda b: self.applied.__setitem__("bin", b))
        p.target_temperature_applied.connect(lambda t: self.applied.__setitem__("target", t))

    def flowing(self, seconds=30, count=5):
        before = len(self.frames)
        return pump(lambda: len(self.frames) >= before + count, seconds)

    def rate(self, seconds):
        start = time.perf_counter()
        before = len(self.frames)
        pump(lambda: False, seconds)
        return (len(self.frames) - before) / (time.perf_counter() - start)


def run_core(cfg, backend, seconds):
    rig = Rig(cfg, backend)
    p = rig.proxy

    @step("connect: process opens the camera")
    def connect():
        be = p.connect_camera()
        assert be.connected
        return f"{be.model_name()} serial={be.serial_number()} {be.info.width}x{be.info.height} bins={be.get_bins()} bin={be.current_bin}"
    if not connect():
        p.shutdown()
        return rig

    @step("readers answer from the status cache")
    def readers():
        be = p.backend
        t0 = time.perf_counter()
        for _ in range(5000):
            be.current_bin, be.info, be.get_temperature(), be.gain, be.exposure_ms
        per_call_us = (time.perf_counter() - t0) / 5000 * 1e6
        assert per_call_us < 200, f"{per_call_us:.0f} us per read round"
        return f"temperature={be.get_temperature():.1f} C, {per_call_us:.1f} us per round of 5 reads"
    readers()

    @step("preview starts and delivers frames")
    def start():
        p.start()
        assert p.isRunning() and rig.flowing(60), "no frames in 60 s"
        return f"first frames after start; display rate {rig.rate(seconds):.1f} fps over {seconds:.0f} s"
    start()

    @step("gain / exposure change is applied")
    def params():
        rig.applied.pop("params", None)
        lo, hi = p.backend.gain_range
        gain = int(max(lo, min(hi, 100)))                  # the camera's own range: a GigE gain in dB ends below 100
        p.request_params(gain, 20.0)
        assert pump(lambda: rig.applied.get("params"), 15), "params_applied not seen"
        be = p.backend
        assert abs(be.gain - gain) < 0.5 and abs(be.exposure_ms - 20.0) < 0.01, \
            f"status says gain={be.gain} exposure={be.exposure_ms} (asked {gain}, 20)"
        assert rig.flowing(15)
        return f"gain={be.gain} exposure={be.exposure_ms} ms, frames continue"
    params()

    @step("bin change while streaming (request_bin)")
    def binning():
        be = p.backend
        old, others = be.current_bin, [b for b in be.get_bins() if b != be.current_bin]
        assert others, "the camera has one bin only"
        new = others[0]
        rig.applied.pop("bin", None)
        p.request_bin(new)
        assert pump(lambda: rig.applied.get("bin") == new, 30), f"bin_applied not seen ({rig.applied})"
        assert be.current_bin == new and rig.flowing(15)
        width = be.info.width
        rig.applied.pop("bin", None)
        p.request_bin(old)
        assert pump(lambda: rig.applied.get("bin") == old, 30) and rig.flowing(15)
        return f"bin {old} -> {new} (width {width}) -> {old} (width {be.info.width}), frames continue"
    binning()

    @step("cooler target (when the camera has one)")
    def cooler():
        be = p.backend
        if not be.cooling_supported():
            return "camera has no settable target: skipped"
        if backend["kind"] == "config":                    # writing a set-point switches the cooler on and leaves it on
            return "real camera: set-point not written (the synthetic run covers the request)"
        lo, hi = be.target_temperature_range()
        target = min(hi, max(lo, 25.0))
        rig.applied.pop("target", None)
        p.request_target_temperature(target)
        assert pump(lambda: rig.applied.get("target") is not None, 15), "target_temperature_applied not seen"
        return f"target {be.get_target_temperature()} C, state {be.cooling_state()}"
    cooler()

    @step("stop / start twice")
    def stop_start():
        for _ in range(2):
            assert p.stop() and not p.isRunning()
            p.start()
            assert p.isRunning() and rig.flowing(30)
        assert not rig.ended, "'finished' was emitted for a stop that was asked for"
        return "2 cycles, frames flow each time, no spurious finished"
    stop_start()

    @step("disconnect then reconnect (same process)")
    def reconnect():
        pid = p.process.pid
        p.disconnect_camera()
        assert not p.backend.connected and not p.isRunning()
        p.reconnect_camera()
        assert p.backend.connected and p.process.pid == pid
        p.start()
        assert rig.flowing(30)
        return f"same process pid {pid}; camera reopened; frames flow"
    reconnect()

    @step("process killed while streaming, then recovered")
    def killed():
        old = p.process
        psutil.Process(old.pid).kill()
        assert pump(lambda: rig.ended, 15), "no 'finished' after the process died"
        assert rig.errors, "no error reported"
        p.reconnect_camera()
        assert p.process is not old and p.backend.connected
        p.start()
        assert rig.flowing(60)
        return f"error: {rig.errors[-1][:70]!r}; new process pid {p.process.pid} streams"
    killed()

    @step("shutdown leaves nothing behind")
    def shutdown():
        pid = p.process.pid
        code = p.shutdown()
        assert code == 0, f"exit code {code}"
        assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
        assert not children(), f"children left: {[c.pid for c in children()]}"
        return f"exit code 0; no child process"
    shutdown()
    return rig


def run_controller(cfg, backend, png):
    """ScanController + ScanWindow in process mode, closed through the window like the application does."""
    os.environ["HSI_ACQUISITION_MODE"] = "process"
    for name in ("critical", "warning", "information", "question"):
        setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Yes))
    from controllers.scan_controller import ScanController
    from windows.scan_window import ScanWindow
    cfg._process_backend = backend
    if backend["kind"] == "synthetic":
        cfg._wavelength_profile = None      # the machine's calibration is of its own camera, not of the synthetic one
    win = ScanWindow(cfg)
    holder = {}

    @step("ScanController (process mode): preview frames")
    def up():
        t0 = time.perf_counter()
        c = ScanController(win, cfg, persist_settings=False)
        win.controller = holder["c"] = c
        assert c.process_mode and pump(lambda: c.preview_frame_index >= 20, 60)
        win.resize(1400, 900)
        win.show()
        pump(lambda: False, 1.5)
        if png:
            win.grab().save(png)
        return f"up in {time.perf_counter() - t0:.1f} s, {c.preview_frame_index} frames, {c.backend.model_name()}, temp {c._last_temp}"
    if not up():
        return
    c = holder["c"]

    @step("controller: camera settings apply")          # (recording is checked by process_recording_check.py)
    def settings():
        lo, hi = c.backend.gain_range
        gain = int(max(lo, min(hi, 80)))
        if gain == round(c.backend.gain or -1):
            gain = int(max(lo, gain - 5))
        c.win.camera_controls.set_values(gain, 10.0)
        c.apply_params()
        assert pump(lambda: abs(c.backend.gain - gain) < 0.5, 15), f"gain {c.backend.gain}, asked {gain}"
        return f"gain {gain} applied"
    settings()

    @step("controller: reconnect_camera()")
    def reconnect():
        before = c.preview_frame_index
        c.reconnect_camera()
        assert pump(lambda: c.preview_frame_index >= before + 10, 60)
        return "frames flow after reconnect"
    reconnect()

    @step("window close (application exit path)")
    def close():
        pid = c.preview_thread.process.pid
        win._close_confirmed = True
        t0 = time.perf_counter()
        win.close()
        APP.processEvents()
        assert c.preview_thread is None
        assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE, "child still alive"
        assert not children(), f"children left: {[x.pid for x in children()]}"
        return f"closed in {time.perf_counter() - t0:.2f} s, no child"
    close()


def run_reopen(cfg):
    @step("the camera opens again in this process")
    def reopen():
        from modules.camera import create_backend
        b = create_backend(cfg)
        b.open()
        try:
            return f"{b.model_name()} opened; temperature {b.get_temperature():.1f} C"
        finally:
            b.close()
    reopen()


def main():
    global APP
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--png", default=None)
    args = ap.parse_args()
    APP = QApplication.instance() or QApplication([])
    cfg = load_app_config()
    cfg.stage_type = "free"                                   # never a stage motion, whatever config/scan.json says
    cfg.camera_profile_folder = tempfile.mkdtemp(prefix="hsi_profiles_") if args.synthetic else cfg.camera_profile_folder
    if args.synthetic:
        backend = {"kind": "synthetic", "args": {"rate_hz": 100, "cooling": True, "rows": 552, "columns": 1608}}
    else:
        backend = {"kind": "config"}
    print(f"python {sys.version.split()[0]}; camera: {'synthetic' if args.synthetic else cfg.camera_backend}")
    run_core(cfg, backend, args.seconds)
    run_controller(cfg, backend, args.png)
    if not args.synthetic:
        run_reopen(cfg)
    failed = [r for r in RESULTS if not r["ok"]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} steps passed")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"python": sys.version.split()[0], "synthetic": args.synthetic, "results": RESULTS}, fh, indent=1)
    sys.stdout.flush()
    return 1 if failed else 0


if __name__ == "__main__":
    code = main()
    sys.exit(code)
