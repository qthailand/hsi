"""A/B test of scan recording on the real application: dynamic vs preallocated frame storage.

Opens the real ``MainWindow`` with the real camera (and stage, unless ``--stage free``), then
runs real scans one after another, alternating ``record_storage`` between ``dynamic`` and
``preallocated``, with Keep Spectrogram off and on. A results window fills in as each scan
ends; everything is also written to a JSON file and the log keeps the ``Scan memory:`` and
``Scan line rate:`` lines of every scan.

Per scan: frames, line rate against the camera's rate, frames missing (timestamps and frame
ids), recorder latency p99/max, frame processing p50/p99/max, page faults (minor/major), swap
in/out, lock status, preparation time, the delay from Start to the stage moving, peak RSS and
MemAvailable, GPU pool, incomplete flag.

``--stress`` adds the review's stress checks, each PASS/FAIL:
    cancel while preparing (memory let go, stage never started), a lock that is required but
    cannot be had (scan refused), growth when the scan runs past its plan (blocks added, no
    stop), the strict stop when growth is impossible (scan kept, marked incomplete), and a
    leak check over every scan (mapped frame storage back to zero).

Usage (camera connected; the stage moves unless --stage free)::

    python3 tools/orin_scan_ab.py --stage free --seconds 6 --repeat 3
    python3 tools/orin_scan_ab.py --stage rotation --degree 6 --dps 1 --repeat 5 --stress
    python3 tools/orin_scan_ab.py --stage free --seconds 60 --repeat 2 --raw on   # long scans

Unsaved scans are discarded without asking (nothing is exported). Exit code 0 = all checks passed.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

COLUMNS = ["#", "storage", "raw", "frames", "line Hz", "cam Hz", "% cam", "miss ts", "miss id",
           "rec p99/max us", "proc p50/p99/max ms", "faults min/maj", "swap in/out", "lock",
           "prep ms", "start delay s", "peak RSS GB", "free after GB", "result"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default=None, choices=("free", "rotation", "linear"),
                        help="stage type (default: the one in config/scan.json)")
    parser.add_argument("--seconds", type=float, default=6.0, help="free scan time (s)")
    parser.add_argument("--degree", type=float, default=None, help="rotation scan angle")
    parser.add_argument("--dps", type=float, default=None, help="rotation speed (deg/s)")
    parser.add_argument("--distance-mm", type=float, default=None)
    parser.add_argument("--speed-um-s", type=float, default=None)
    parser.add_argument("--repeat", type=int, default=3, help="scans per (storage, raw) case")
    parser.add_argument("--raw", default="both", choices=("off", "on", "both"), help="Keep Spectrogram")
    parser.add_argument("--modes", default="dynamic,preallocated")
    parser.add_argument("--no-preview", action="store_true", help="cube preview off during scans")
    parser.add_argument("--stress", action="store_true", help="add the stress checks")
    parser.add_argument("--offscreen", action="store_true", help="no display (results printed only)")
    parser.add_argument("--settle", type=float, default=3.0, help="seconds of live preview between scans")
    parser.add_argument("--out", default=None, help="JSON file (default orin_scan_ab_<time>.json here)")
    parser.add_argument("--close-when-done", action="store_true", help="do not wait for the results window")
    parser.add_argument("--screenshot", default=None, help="save a PNG of the results window at the end")
    args = parser.parse_args(argv)
    if args.offscreen:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import (QApplication, QHeaderView, QLabel, QMessageBox, QTableWidget,
                                 QTableWidgetItem, QVBoxLayout, QWidget)
    app = QApplication.instance() or QApplication([])

    def answer(choice):
        def box(parent, title, text, *rest):
            print(f"[dialog] {title}: {text}")
            return choice
        return staticmethod(box)
    QMessageBox.warning, QMessageBox.question = answer(QMessageBox.Discard), answer(QMessageBox.Yes)
    QMessageBox.critical = QMessageBox.information = answer(QMessageBox.Ok)

    import config as app_config
    import windows.main_window as main_window_module
    from modules.acquisition import frame_store as fs
    from modules.acquisition import memory_guard

    original_loader = app_config.load_app_config

    def load_config(*a, **k):
        cfg = original_loader(*a, **k)
        if args.stage:
            cfg.stage_type = args.stage
        if args.stage == "free" or (args.stage is None and cfg.stage_type == "free"):
            cfg.free_duration_s = args.seconds
        return cfg

    main_window_module.load_app_config = load_config
    window = main_window_module.MainWindow()
    window.resize(1400, 900)
    if not args.offscreen:
        window.show()
    scan = window.scan_window
    controller = scan.controller
    if args.degree is not None:
        scan.degree_spin.setValue(args.degree)
    if args.dps is not None:
        scan.degree_per_second_spin.setValue(args.dps)
    if args.distance_mm is not None:
        scan.distance_mm_spin.setValue(args.distance_mm)
    if args.speed_um_s is not None:
        scan.speed_um_s_spin.setValue(args.speed_um_s)
    if args.no_preview:
        controller.enable_cube_preview = False
    scan._discard_without_asking = True                 # like F6: an unsaved result is discarded

    # ── results window ─────────────────────────────────
    panel = QWidget()
    panel.setWindowTitle("Scan recording A/B")
    layout = QVBoxLayout(panel)
    header = QLabel()
    header.setWordWrap(True)
    table = QTableWidget(0, len(COLUMNS))
    table.setHorizontalHeaderLabels(COLUMNS)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    checks_label = QLabel()
    checks_label.setWordWrap(True)
    layout.addWidget(header)
    layout.addWidget(table)
    layout.addWidget(checks_label)
    panel.resize(1500, 600)
    if not args.offscreen:
        panel.show()

    def pump(condition, timeout):
        end = time.time() + timeout
        while time.time() < end:
            app.processEvents()
            if condition():
                return True
            time.sleep(0.005)
        return False

    # RSS sampling while scans run
    peak = {"rss": 0}

    def sample():                                       # psutil, else /proc/self/status
        peak["rss"] = max(peak["rss"], memory_guard.rss_bytes() or 0)
    timer = QTimer()
    timer.timeout.connect(sample)
    timer.start(50)

    # when the stage was started (Start -> memory ready -> stage) for the start delay
    stamps = {}
    original_launch = controller._launch_stage

    def launch(*a, **k):
        stamps["launch"] = time.perf_counter()
        return original_launch(*a, **k)
    controller._launch_stage = launch

    # free RAM when the controller plans the scan's storage (after Start let go of the last result)
    original_plan = controller._recording_plan

    def plan(*a, **k):
        if not k.get("reclaim"):
            stamps["free_at_plan"] = memory_guard.available_bytes()
        return original_plan(*a, **k)
    controller._recording_plan = plan

    results, checks = [], []
    last_status = {"text": ""}
    original_status = controller.win.set_status

    def status(text, *a, **k):
        last_status["text"] = str(text)
        return original_status(text, *a, **k)
    controller.win.set_status = status

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        checks_label.setText("  |  ".join(f"{'PASS' if c['ok'] else 'FAIL'} {c['check']}" for c in checks))

    def lat(stats, scale=1.0, keys=("p99", "max"), digits=0):
        if not stats:
            return "-"
        return "/".join(f"{stats[k] * scale:.{digits}f}" for k in keys)

    def add_row(r):
        row = table.rowCount()
        table.insertRow(row)
        rep = r.get("memory") or {}
        cnt = rep.get("counters") or {}
        info = r.get("line_rate") or {}
        cam = info.get("camera_hz")
        values = [row + 1, r["storage"], "on" if r["keep_raw"] else "off", r.get("frames", "-"),
                  f"{info.get('line_rate_hz', 0):.2f}" if info else "-", f"{cam:.2f}" if cam else "-",
                  f"{100 * info['line_rate_hz'] / cam:.1f}" if info and cam else "-",
                  info.get("frames_missing", "-"), info.get("frames_missing_by_id", "-"),
                  lat(rep.get("recorder_us")),
                  lat(rep.get("processing_us"), 1e-3, ("p50", "p99", "max"), 2),
                  f"{cnt.get('minor_faults', cnt.get('page_faults', '-'))}/{cnt.get('major_faults', '-')}",
                  f"{cnt.get('swap_in', '-')}/{cnt.get('swap_out', '-')}",
                  rep.get("lock_status") or "-", f"{rep.get('prepare_ms', 0):.0f}" if rep.get("prepare_ms") else "-",
                  f"{r['start_delay_s']:.2f}" if r.get("start_delay_s") is not None else "-",
                  f"{r.get('peak_rss', 0) / 2 ** 30:.2f}", f"{(r.get('available_after') or 0) / 2 ** 30:.1f}",
                  r.get("result", "")]
        for col, value in enumerate(values):
            table.setItem(row, col, QTableWidgetItem(str(value)))
        table.scrollToBottom()

    def run_scan(storage, keep_raw, label=None, expect_stop=False, timeout=None):
        controller.config.record_storage = storage
        scan.camera_controls.keep_spectrogram_check.setChecked(keep_raw)
        pump(lambda: controller.stage is None, 120)
        pump(lambda: False, args.settle)
        gc.collect()
        stamps.clear()
        peak["rss"] = memory_guard.rss_bytes() or 0
        record = {"storage": storage, "keep_raw": keep_raw, "label": label,
                  "switch_interval_s": sys.getswitchinterval(),     # the GIL switch interval this scan ran with
                  "available_before": memory_guard.available_bytes(),
                  "mapped_before": fs.REGISTRY.snapshot()["mapped_bytes"]}
        started = time.perf_counter()
        controller.start_scan()
        if controller.state != controller.SCANNING:
            record["result"] = "not started: " + last_status["text"]
            results.append(record)
            add_row(record)
            return record
        expected = float(scan.expected_scan_seconds())
        finished = pump(lambda: controller.state != controller.SCANNING, timeout or expected + 90)
        record["free_at_plan"] = stamps.get("free_at_plan")
        record["start_delay_s"] = (stamps["launch"] - started) if "launch" in stamps else None
        record["finished"] = finished
        if "launch" not in stamps:                     # refused or failed while preparing memory
            record["result"] = "not started: " + last_status["text"]
            results.append(record)
            add_row(record)
            return record
        if not finished:
            controller.stop_scan_manually()
            pump(lambda: controller.state != controller.SCANNING, 30)
        thread = controller.preview_thread
        record["memory"] = thread.memory_report() if hasattr(thread, "memory_report") else {}
        record["line_rate"] = thread.line_rate_info()
        record["frames"] = record["line_rate"].get("frames")
        header_now = controller.last_scan_header or {}
        record["incomplete"] = bool(header_now.get("scan_incomplete"))
        record["incomplete_reason"] = header_now.get("scan_incomplete_reason")
        record["peak_rss"] = peak["rss"]
        record["available_after"] = memory_guard.available_bytes()
        record["gpu"] = memory_guard.gpu_memory()
        stop = (record["memory"] or {}).get("stop_reason")
        record["result"] = ("INCOMPLETE: " + str(stop)) if stop else ("ok" if finished else "timeout")
        results.append(record)
        add_row(record)
        return record

    header.setText(
        f"{datetime.datetime.now():%Y-%m-%d %H:%M}  |  stage {controller.win.stage_type()}  |  "
        f"RAM free {(memory_guard.available_bytes() or 0) / 2 ** 30:.1f} GiB  |  "
        f"{memory_guard.describe_swap(memory_guard.swap_info())}  |  RLIMIT_MEMLOCK "
        f"{memory_guard.memlock_limit()}  |  lock policy {controller.config.record_lock_policy}, "
        f"slot policy {controller.config.record_slot_policy}  |  GIL switch interval "
        f"{sys.getswitchinterval() * 1000:g} ms  |  GPU {memory_guard.gpu_memory() or 'none'}")
    print(header.text())

    exit_code = 0
    try:
        check("live preview running", pump(lambda: controller.preview_frame_index > 30, 60),
              f"frames shown: {controller.preview_frame_index}")
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        raws = {"off": [False], "on": [True], "both": [False, True]}[args.raw]
        for _ in range(args.repeat):
            for keep_raw in raws:
                for mode in modes:                     # alternate, so drift hits both modes alike
                    run_scan(mode, keep_raw)

        if args.stress:
            # 1. cancel while preparing: nothing recorded, no stage, memory let go
            controller.config.record_storage = "preallocated"
            scan.camera_controls.keep_spectrogram_check.setChecked(True)
            pump(lambda: controller.stage is None, 120)
            gc.collect()
            base = fs.REGISTRY.snapshot()["mapped_bytes"]
            stamps.clear()
            controller.start_scan()
            preparing = controller._preparation is not None
            controller.stop_scan_manually()
            pump(lambda: False, 2.0)
            gc.collect()
            check("cancel while preparing", preparing and controller.state == controller.PREVIEW
                  and "launch" not in stamps and fs.REGISTRY.snapshot()["mapped_bytes"] <= base,
                  f"was preparing {preparing}, state {controller.state}")

            # 2. lock required but impossible: refused, back to preview
            cfg = controller.config
            saved = cfg.record_lock_policy, cfg.record_max_locked_mib
            cfg.record_lock_policy, cfg.record_max_locked_mib = "required", 1.0
            r = run_scan("preallocated", False, label="lock required, 1 MiB")
            cfg.record_lock_policy, cfg.record_max_locked_mib = saved
            check("required lock refused", r.get("result", "").startswith("not started")
                  or controller.state == controller.PREVIEW and not r.get("frames"), r.get("result", ""))

            # 3. growth: the plan thinks the scan is a third as long
            real = scan.expected_scan_seconds
            scan.expected_scan_seconds = lambda *a, **k: real(*a, **k) / 3.0
            try:
                r = run_scan("preallocated", True, label="plan 1/3: growth")
            finally:
                scan.expected_scan_seconds = real
            grown = sum(s.get("grown_blocks", 0) for s in (r.get("memory") or {}).get("streams", []))
            check("growth keeps up", grown > 0 and not (r.get("memory") or {}).get("stop_reason"),
                  f"grown blocks {grown}, late {(r.get('memory') or {}).get('late_frames')}")

            # 4. strict stop: growth impossible, the scan is kept and marked incomplete
            original_budget = fs.with_budget
            scan.expected_scan_seconds = lambda *a, **k: real(*a, **k) / 3.0
            fs.with_budget = lambda plan, estimate: fs.replace(plan, budget_bytes=plan.reserve_bytes)
            try:
                r = run_scan("preallocated", False, label="no growth: strict stop")
            finally:
                fs.with_budget = original_budget
                scan.expected_scan_seconds = real
            check("strict stop keeps an incomplete scan", r.get("incomplete") and (r.get("frames") or 0) > 0,
                  f"frames {r.get('frames')}, reason {r.get('incomplete_reason')}")

        # leak check: after the last scan's views are let go, no frame storage is left mapped
        # (the app itself lets them go at the next Start: session.begin + the preview's new list)
        controller._show_in_cube_preview([])
        controller.session.images, controller.session.spectrograms = [], []
        scan._pending_cube = scan._pending_spectrogram = None
        pump(lambda: False, 1.0)
        gc.collect()
        left = fs.REGISTRY.snapshot()["mapped_bytes"]
        if left:
            import numpy as np
            holders = {}
            for obj in gc.get_objects():
                if isinstance(obj, list) and obj and isinstance(obj[0], np.ndarray) and not obj[0].flags.writeable:
                    for ref in gc.get_referrers(obj):
                        holders[type(ref).__name__] = holders.get(type(ref).__name__, 0) + 1
            print(f"[info] frame lists still referenced by: {holders}")
        check("no frame storage left mapped", left == 0, f"{left / 2 ** 20:.0f} MiB")
        check("no strict stop in the A/B scans", not any(
            r.get("label") is None and (r.get("memory") or {}).get("stop_reason") for r in results))
        check("no frame lost by frame id", all(
            (r.get("line_rate") or {}).get("frames_missing_by_id", 0) == 0 for r in results if r.get("label") is None),
            ", ".join(str((r.get("line_rate") or {}).get("frames_missing_by_id")) for r in results
                      if r.get("label") is None))
    except Exception as exc:
        print(f"[ERROR] {exc!r}")
        checks.append({"check": "run", "ok": False, "detail": repr(exc)})
    finally:
        out = Path(args.out or f"orin_scan_ab_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        import platform
        runtime = {"python": platform.python_version(), "executable": sys.executable,
                   "switch_interval_s": sys.getswitchinterval(),   # GIL switch interval (default 0.005)
                   "machine": platform.machine(), "numpy": __import__("numpy").__version__}
        out.write_text(json.dumps({"header": header.text(), "args": vars(args), "runtime": runtime,
                                   "scans": results, "checks": checks}, indent=1, default=str), encoding="utf-8")
        print(f"written {out.resolve()}")
        exit_code = 0 if all(c["ok"] for c in checks) else 1
        print("ALL PASSED" if exit_code == 0 else "FAILURES")
        if args.screenshot:
            checks_label.setText(checks_label.text() + f"   ->   {'ALL PASSED' if exit_code == 0 else 'FAILURES'}")
            app.processEvents()
            panel.grab().save(args.screenshot)
            print(f"screenshot {args.screenshot}")
        if not args.offscreen and not args.close_when_done:
            checks_label.setText(checks_label.text() + f"   ->   {'ALL PASSED' if exit_code == 0 else 'FAILURES'}"
                                 f"  (saved {out.name}; close this window to quit)")
            panel.raise_()
            while panel.isVisible():                   # keep the table on screen until it is closed
                app.processEvents()
                time.sleep(0.05)
        controller.cleanup()
        window.close()
        app.processEvents()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
