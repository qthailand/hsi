"""A/B benchmark of scan recording: thread mode against process mode (Phase 2B.5).

    python tools/process_ab.py [--synthetic] [--seconds 6] [--scans 3] [--repeat 3] [--raw off|on|both]
                               [--out report.json] [--md report.md]

Each *worker* is a fresh interpreter that opens the real ``ScanWindow`` + ``ScanController`` (cube preview on, as in
the application) in one mode and runs ``--scans`` free scans (no stage): Keep Spectrogram OFF is the primary
benchmark, ON the secondary. The orchestrator alternates the modes (T P T P ...) so drift in the machine does not
favour one. Per scan: lines and line rate against the camera's rate, frames lost (synthetic camera: countable;
a camera without frame ids: reported as "not countable"), recorder and processing latency (p50/p99/max), GUI
event-loop lag during the scan (a 5 ms timer: the GUI's responsiveness), CPU of the GUI and of the acquisition
process, peak RSS of both, display rate, the time ``finish_scan`` blocked the GUI (stop -> cube ready), and, in
process mode, how long after a frame reached the engine its row was visible to the GUI (``host_ns`` stamp to the
GUI's poll, the publication latency as the GUI sees it). Exit code 0 when every scan was complete.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pct(values, q):
    values = sorted(values)
    if not values:
        return None
    return values[min(len(values) - 1, int(round(q / 100.0 * (len(values) - 1))))]


# ══════════════════════════════════════════════════════════════
#  worker: one interpreter, one mode
# ══════════════════════════════════════════════════════════════

def worker(args) -> int:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["HSI_ACQUISITION_MODE"] = args.mode
    sys.path.insert(0, ROOT)
    import numpy as np
    import psutil
    from PyQt5.QtCore import QElapsedTimer, QEventLoop, QTimer
    from PyQt5.QtWidgets import QApplication, QMessageBox

    app = QApplication([])
    for name in ("critical", "warning", "information", "question"):
        setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Yes))
    from config import load_app_config
    from controllers.scan_controller import ScanController
    from windows.scan_window import ScanWindow

    cfg = load_app_config()
    cfg.stage_type = "free"
    cfg.record_storage = "preallocated"
    synthetic_args = {"rate_hz": 100, "cooling": True, "rows": 552, "columns": 1608}
    if args.synthetic:
        cfg.camera_profile_folder = tempfile.mkdtemp(prefix="hsi_profiles_")
        cfg._wavelength_profile = None      # the machine's calibration is of its own camera, not of the synthetic one
        if args.mode == "process":
            cfg._process_backend = {"kind": "synthetic", "args": synthetic_args}
        else:
            from modules.acquisition.synthetic_camera import SyntheticCamera
            import modules.camera as cameras
            cameras.create_backend = lambda config: SyntheticCamera(**synthetic_args)

    def spin(seconds, until=None):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            loop = QEventLoop()
            QTimer.singleShot(5, loop.quit)
            loop.exec_()
            if until is not None and until():
                return True
        return until is None

    win = ScanWindow(cfg)
    win.free_duration_spin.setValue(args.seconds)
    c = ScanController(win, cfg, persist_settings=False)
    win.controller = c
    me = psutil.Process()
    result = {"mode": args.mode, "python": sys.version.split()[0], "camera": "synthetic" if args.synthetic else cfg.camera_backend,
              "scans": []}
    if not spin(120, until=lambda: c.preview_frame_index >= 10):
        print("no preview", file=sys.stderr)
        return 2
    spin(1.5)
    if args.mode == "process":
        spin(30, until=lambda: c.preview_thread.recording_layout() is not None)

    # finish_scan: how long the GUI is blocked from stop to cube ready
    finish = {"s": 0.0}
    original_finish = c.finish_scan

    def timed_finish(*a, **k):
        if args.mode == "process":
            stop_poller()
        t0 = time.perf_counter()
        try:
            return original_finish(*a, **k)
        finally:
            finish["s"] = time.perf_counter() - t0
    c.finish_scan = timed_finish

    # publication latency (process mode): host_ns of a row (the frame reached the engine) -> a reader in the GUI process
    # sees it. A 1 ms poller thread shares the GUI's reader behind one lock, so the number does not include the GUI's own
    # poll period or event-loop lag.
    visible: list = []
    poller = {"stop": threading.Event(), "thread": None}

    def start_poller():
        client = c.preview_thread.recording
        stop = poller["stop"] = threading.Event()
        guard = threading.Lock()

        def run():
            seen, locked_for = 0, None
            while not stop.is_set():
                scan = client._current
                reader = None if scan is None else scan.reader
                if reader is None:
                    time.sleep(0.001)
                    continue
                if locked_for is not reader:
                    for name in ("poll", "metas"):
                        inner = getattr(reader, name)
                        setattr(reader, name, (lambda f: lambda *a, **k: _locked(guard, f, *a, **k))(inner))
                    locked_for, seen = reader, 0
                try:
                    with guard:
                        inner_poll = type(reader).poll
                        inner_poll(reader)
                        readable = reader.readable
                        now = time.perf_counter_ns()
                        if readable > seen:
                            for meta in type(reader).metas(reader, seen, readable):
                                visible.append((now - meta.host_ns) / 1e6)
                            seen = readable
                except Exception:
                    pass
                time.sleep(0.001)
        poller["thread"] = threading.Thread(target=run, daemon=True)
        poller["thread"].start()

    def stop_poller():
        poller["stop"].set()
        if poller["thread"] is not None:
            poller["thread"].join(2.0)
            poller["thread"] = None

    def _locked(guard, f, *a, **k):
        with guard:
            return f(*a, **k)

    def children():
        return [p for p in me.children(recursive=True) if p.is_running()]

    for raw in args.raw_cases:
        win.camera_controls.keep_spectrogram_check.setChecked(bool(raw))
        for k in range(args.scans):
            win._pending_cube = win._pending_spectrogram = None
            win._result_at_risk = False
            lags: list = []
            rss = {"gui": 0, "child": 0}
            stamp = {"t": time.perf_counter()}
            tick = QTimer()
            tick.setInterval(5)

            def on_tick():
                now = time.perf_counter()
                lags.append((now - stamp["t"] - 0.005) * 1000.0)
                stamp["t"] = now
            tick.timeout.connect(on_tick)
            stop_sampling = threading.Event()

            def sample():
                while not stop_sampling.is_set():
                    try:
                        rss["gui"] = max(rss["gui"], me.memory_info().rss)
                        rss["child"] = max(rss["child"], sum(p.memory_info().rss for p in children()))
                    except Exception:
                        pass
                    time.sleep(0.05)
            sampler = threading.Thread(target=sample, daemon=True)
            visible.clear()
            frame0 = c.preview_frame_index
            gui_cpu0 = me.cpu_times()
            kids0 = {p.pid: p.cpu_times() for p in children()}
            t0 = time.perf_counter()
            sampler.start()
            tick.start()
            if args.mode == "process":
                start_poller()
            win.start_scan_discarding()
            ok = spin(args.seconds + 90, until=lambda: c.state == c.PREVIEW and win._pending_cube is not None)
            wall = time.perf_counter() - t0
            tick.stop()
            stop_sampling.set()
            gui_cpu1 = me.cpu_times()
            kids1 = {p.pid: p.cpu_times() for p in children()}
            cube = win._pending_cube
            meta = dict(c._raw_metadata or {})
            report = c.preview_thread.memory_report() or {}
            lines = 0 if cube is None else int(cube.shape[1])
            lost = None
            if cube is not None and args.synthetic and lines > 2:
                firsts = np.asarray(cube[0, :, 0], dtype=np.int64)
                steps = np.diff(firsts)
                lost = int(np.count_nonzero(steps != 1)) if steps.size else 0
            gui_cpu = (gui_cpu1.user + gui_cpu1.system) - (gui_cpu0.user + gui_cpu0.system)
            child_cpu = sum((kids1[p].user + kids1[p].system) - (kids0[p].user + kids0[p].system) for p in kids1 if p in kids0)

            def stat(name):
                value = report.get(name)
                return value if isinstance(value, dict) else {}
            lost_by = None if lost is None else "synthetic frame values"
            if lost is None:                                # a camera with frame ids / timestamps: the app's own count
                for key, how in (("frames_missing_by_id", "frame id"), ("frames_missing", "camera timestamps")):
                    if meta.get(key) is not None:
                        lost, lost_by = int(meta[key]), how
                        break
            scan = {
                "raw": bool(raw), "lost_by": lost_by,
                # a stream that stops silently ends the recording early and leaves the line rate as it was
                "complete": bool(ok and cube is not None and not c._scan_incomplete
                                 and float(meta.get("line_rate_hz") or 0) > 0          # no rate: one frame or none
                                 and lines >= 0.9 * args.seconds * float(meta["line_rate_hz"])),
                "lines": lines, "line_rate_hz": meta.get("line_rate_hz"), "line_rate_source": meta.get("line_rate_source"),
                "camera_hz": meta.get("frame_rate_hz") or getattr(c.backend, "frame_rate", lambda: None)(),
                "exposure_ms": meta.get("exposure_ms"),
                "lost_frames": lost, "wall_s": round(wall, 3), "finish_scan_s": round(finish["s"], 4),
                "recorder_us": {k: stat("recorder_us").get(k) for k in ("p50", "p99", "max")},
                "processing_us": {k: stat("processing_us").get(k) for k in ("p50", "p99", "max")},
                "journal": report.get("journal"),
                "gui_lag_ms": {"p50": pct(lags, 50), "p99": pct(lags, 99), "max": max(lags) if lags else None, "n": len(lags)},
                "gui_cpu_pct": round(100 * gui_cpu / wall, 1), "child_cpu_pct": round(100 * child_cpu / wall, 1),
                "rss_gui_mb": round(rss["gui"] / 2 ** 20), "rss_child_mb": round(rss["child"] / 2 ** 20),
                "display_fps": round((c.preview_frame_index - frame0) / wall, 1),
                "visible_ms": None if not visible else {"p50": round(pct(visible, 50), 2), "p99": round(pct(visible, 99), 2),
                                                        "max": round(max(visible), 2), "n": len(visible)},
            }
            result["scans"].append(scan)
            print(f"  {args.mode:7s} raw={'on ' if raw else 'off'} scan {k + 1}: {lines} lines, {scan['line_rate_hz']} Hz, "
                  f"lag p99 {scan['gui_lag_ms']['p99']:.1f} ms, finish {scan['finish_scan_s']:.3f} s", flush=True)
            cube = None
            win._pending_cube = win._pending_spectrogram = None
            c._recorded_frames = None
            spin(args.settle)
    win._pending_cube = win._pending_spectrogram = None
    win._close_confirmed = True
    win.close()
    app.processEvents()
    with open(args.worker_out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, default=str)
    return 0


# ══════════════════════════════════════════════════════════════
#  orchestrator
# ══════════════════════════════════════════════════════════════

def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def summarise(runs, raw):
    rows = {}
    for mode in ("thread", "process"):
        scans = [s for r in runs if r["mode"] == mode for s in r["scans"] if s["raw"] == raw]
        if not scans:
            continue
        g = lambda f: med([f(s) for s in scans])
        rows[mode] = {
            "scans": len(scans), "complete": sum(s["complete"] for s in scans),
            "lines": g(lambda s: s["lines"]), "line_rate_hz": g(lambda s: s["line_rate_hz"]),
            "lost_frames": g(lambda s: s["lost_frames"]),
            "recorder_p99_us": g(lambda s: (s["recorder_us"] or {}).get("p99")),
            "recorder_max_us": g(lambda s: (s["recorder_us"] or {}).get("max")),
            "processing_p99_us": g(lambda s: (s["processing_us"] or {}).get("p99")),
            "gui_lag_p99_ms": g(lambda s: s["gui_lag_ms"]["p99"]), "gui_lag_max_ms": g(lambda s: s["gui_lag_ms"]["max"]),
            "finish_scan_s": g(lambda s: s["finish_scan_s"]),
            "gui_cpu_pct": g(lambda s: s["gui_cpu_pct"]), "child_cpu_pct": g(lambda s: s["child_cpu_pct"]),
            "rss_gui_mb": g(lambda s: s["rss_gui_mb"]), "rss_child_mb": g(lambda s: s["rss_child_mb"]),
            "display_fps": g(lambda s: s["display_fps"]),
            "visible_p50_ms": g(lambda s: (s["visible_ms"] or {}).get("p50")),
            "visible_p99_ms": g(lambda s: (s["visible_ms"] or {}).get("p99")),
            "visible_max_ms": g(lambda s: (s["visible_ms"] or {}).get("max")),
        }
    return rows


def table(title, rows):
    keys = [k for k in next(iter(rows.values())) if k != "scans"]
    out = [f"### {title}", "", "| metric | thread | process |", "|---|---|---|"]
    for k in keys:
        cells = []
        for mode in ("thread", "process"):
            v = rows.get(mode, {}).get(k)
            cells.append("-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v)))
        out.append(f"| {k} | {cells[0]} | {cells[1]} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--scans", type=int, default=3, help="scans per worker and Keep Spectrogram case")
    ap.add_argument("--repeat", type=int, default=3, help="workers per mode (interleaved)")
    ap.add_argument("--raw", default="off", choices=("off", "on", "both"))
    ap.add_argument("--settle", type=float, default=2.0)
    ap.add_argument("--modes", default="thread,process", help="which modes to run (comma separated)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--mode", default="thread")
    ap.add_argument("--worker-out", default=None)
    args = ap.parse_args(argv)
    args.raw_cases = {"off": [False], "on": [True], "both": [False, True]}[args.raw]
    args.modes = tuple(m.strip() for m in args.modes.split(",") if m.strip() in ("thread", "process"))
    if args.worker:
        return worker(args)

    runs = []
    for i in range(args.repeat):
        for mode in (args.modes if i % 2 == 0 else args.modes[::-1]):
            out = tempfile.mktemp(suffix=".json", prefix="hsi_ab_")
            cmd = [args.python, os.path.abspath(__file__), "--worker", "--mode", mode, "--worker-out", out,
                   "--seconds", str(args.seconds), "--scans", str(args.scans), "--raw", args.raw, "--settle", str(args.settle)]
            if args.synthetic:
                cmd.append("--synthetic")
            print(f"[{i + 1}/{args.repeat}] {mode} ...", flush=True)
            proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
            print("\n".join(l for l in proc.stdout.splitlines() if l.startswith("  ")), flush=True)
            if proc.returncode != 0 or not os.path.exists(out):
                print(f"worker failed ({proc.returncode}): {proc.stderr[-500:]}", file=sys.stderr)
                return 1
            with open(out, encoding="utf-8") as fh:
                runs.append(json.load(fh))
            os.remove(out)
    report = {"python": runs[0]["python"], "camera": runs[0]["camera"], "seconds": args.seconds, "runs": runs}
    parts = [f"## A/B thread vs process - {runs[0]['camera']} camera, Python {runs[0]['python']}, {args.seconds:g} s scans, "
             f"{args.repeat} workers x {args.scans} scans per mode"]
    for raw in args.raw_cases:
        rows = summarise(runs, raw)
        report["raw_on" if raw else "raw_off"] = rows
        parts.append(table(f"Keep Spectrogram {'ON' if raw else 'OFF'} (medians of per-scan values)", rows))
    text = "\n\n".join(parts)
    print("\n" + text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, default=str)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0 if all(s["complete"] for r in runs for s in r["scans"]) else 1


if __name__ == "__main__":
    sys.exit(main())
