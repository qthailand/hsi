"""Application Shutdown check (Phase 2B.3): the real application, started and closed like a user would.

    python tools/app_shutdown_check.py [--mode thread|process|both] [--runs 3] [--seconds 6] [--synthetic]
                                       [--png window.png] [--platform offscreen]

The parent starts ``python tools/app_shutdown_check.py --child`` which does what ``hsi_app.main`` does (QApplication,
MainWindow, ``app.exec_()``, ``sys.exit``) with a timer that opens the Scan window, waits for frames, saves a grab of
the main window, then closes the main window. The parent records, per run: the exit code (a Qt access violation shows
as 3221225477 / 0xC0000005 on Windows, a signal on Linux), the time from the close to the exit, the stderr text that
mentions Qt/QThread/Timers, and every process that outlived the child (the acquisition process must not). Settings are
not saved (``persist_settings=False``). Exit code 0 only when every run exited 0 without leftovers.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def child(args) -> int:
    """The application, with a driver that closes it."""
    import hsi_app
    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QApplication, QMessageBox
    from modules.compute_runtime import initialize_compute

    initialize_compute()
    app = QApplication(sys.argv)
    for name in ("critical", "warning", "information", "question"):
        setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Yes))
    from windows.main_window import MainWindow

    main_win = MainWindow(persist_settings=False)
    if args.synthetic:                          # the config the window loaded; Scan reads it again on first open only
        main_win.config.camera_profile_folder = tempfile.mkdtemp(prefix="hsi_profiles_")
        main_win.config._process_backend = {"kind": "synthetic", "args": {"rate_hz": 100, "cooling": True,
                                                                          "rows": 552, "columns": 1608}}
    main_win.resize(1400, 900)
    main_win.show()
    state = {"t_close": None}

    def frames():
        scan = main_win.scan_window
        return getattr(getattr(scan, "controller", None), "preview_frame_index", 0) if scan is not None else 0

    def opened():
        main_win.create_scan_window()
        deadline = time.perf_counter() + 90

        def wait():
            if frames() >= 20 or time.perf_counter() > deadline:
                QTimer.singleShot(int(args.seconds * 1000), finish)
            else:
                QTimer.singleShot(100, wait)
        wait()

    def finish():
        print(f"CHILD frames={frames()} mode={os.environ.get('HSI_ACQUISITION_MODE', 'thread')}", flush=True)
        if args.png:
            main_win.grab().save(args.png)
        state["t_close"] = time.perf_counter()
        print("CHILD closing", flush=True)
        scan = main_win.scan_window
        if scan is not None:
            scan._close_confirmed = True
        main_win.close()

    app.aboutToQuit.connect(lambda: print(f"CHILD quit {time.perf_counter() - (state['t_close'] or 0):.2f}s after close", flush=True))
    QTimer.singleShot(500, opened)
    code = app.exec_()
    print(f"CHILD exec_ returned {code}", flush=True)
    sys.exit(code)


def run_once(mode, args, png=None):
    env = dict(os.environ, HSI_ACQUISITION_MODE=mode, QT_QPA_PLATFORM=args.platform, PYTHONUNBUFFERED="1")
    cmd = [sys.executable, os.path.abspath(__file__), "--child", "--seconds", str(args.seconds)]
    if args.synthetic:
        cmd.append("--synthetic")
    if png:
        cmd += ["--png", png]
    import psutil
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    seen = {}
    out_lines = []
    import threading
    reader = threading.Thread(target=lambda: out_lines.extend(proc.stdout), daemon=True)
    reader.start()
    while proc.poll() is None:
        try:
            for c in psutil.Process(proc.pid).children(recursive=True):
                seen[c.pid] = c
        except psutil.NoSuchProcess:
            pass
        if time.perf_counter() - t0 > args.timeout:
            proc.kill()
            break
        time.sleep(0.1)
    reader.join(5)
    total = time.perf_counter() - t0
    survivors = [pid for pid, c in seen.items() if psutil.pid_exists(pid) and _alive(c)]
    text = "".join(out_lines)
    noise = [ln for ln in text.splitlines() if any(k in ln for k in ("QThread", "Timers cannot", "Destroyed while", "access violation", "Fatal"))]
    quit_line = next((ln for ln in text.splitlines() if ln.startswith("CHILD quit")), "")
    frames = next((ln for ln in text.splitlines() if ln.startswith("CHILD frames")), "")
    return {"code": proc.returncode, "seconds": round(total, 1), "survivors": survivors, "noise": noise,
            "quit": quit_line, "frames": frames, "spawned": len(seen), "tail": text.splitlines()[-6:],
            "crash": crash_report(text)}


def crash_report(text: str, lines: int = 80) -> list:
    """The part of the output from the first native crash on (faulthandler prints every thread's stack there)."""
    all_lines = text.splitlines()
    start = next((i for i, ln in enumerate(all_lines) if "Fatal Python error" in ln or "access violation" in ln), None)
    return [] if start is None else all_lines[max(0, start - 5):start + lines]


def _alive(proc) -> bool:
    import psutil
    try:
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--mode", default="both", choices=["thread", "process", "both"])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--png", default=None)
    ap.add_argument("--platform", default="offscreen")
    args = ap.parse_args()
    if args.child:
        return child(args)
    modes = ["thread", "process"] if args.mode == "both" else [args.mode]
    bad = 0
    print(f"python {sys.version.split()[0]}  platform={args.platform}  camera={'synthetic' if args.synthetic else 'config'}")
    for mode in modes:
        if mode == "thread" and args.synthetic:
            print("thread mode has no synthetic option: skipped")
            continue
        for i in range(args.runs):
            r = run_once(mode, args, png=args.png if (args.png and i == 0 and mode == "process") else None)
            # an application that never streamed was not shut down while working: not a clean run
            streamed = int(next(iter(re.findall(r"CHILD frames=(\d+)", r["frames"])), 0)) >= 20
            ok = r["code"] == 0 and not r["survivors"] and not r["noise"] and streamed
            bad += 0 if ok else 1
            print(f"{'PASS' if ok else 'FAIL'}  {mode:<8} run {i + 1}: exit={r['code']} total={r['seconds']}s {r['frames']} "
                  f"{r['quit']} spawned={r['spawned']} survivors={r['survivors']} noise={len(r['noise'])}", flush=True)
            for ln in r["noise"][:4]:
                print("        ", ln)
            for ln in r["crash"]:                     # a child process that crashed: the only copy of its stack
                print("        |", ln)
            if r["code"] != 0:
                print("        tail:", r["tail"])
    print(f"\n{'all runs clean' if not bad else str(bad) + ' run(s) NOT clean'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
