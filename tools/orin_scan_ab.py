"""A/B test of scan recording on the real application: dynamic vs preallocated frame storage.

Opens the real ``MainWindow`` with the real camera (and stage, unless ``--stage free``), then
runs real scans one after another, alternating ``record_storage`` between ``dynamic`` and
``preallocated``, with Keep Spectrogram off and on. A results window fills in as each scan
ends; everything is also written to a JSON file and the log keeps the ``Scan memory:`` and
``Scan line rate:`` lines of every scan.

Per scan: frames, line rate against the camera's rate, frames missing (timestamps and frame
ids), recorder latency p99/max, frame processing p50/p99/max, page faults (minor/major), swap
in/out, lock status, preparation time, the delay from Start to the stage moving, the stop-to-ready
time (``finish_scan``: cube built and raw spectrogram handed over, the GUI blocked meanwhile),
peak RSS (sampled every 50 ms, and the kernel's high-water mark ``VmHWM`` reset before each scan on
Linux, which also catches the peak inside ``finish_scan``) and MemAvailable, GPU pool, incomplete
flag, and the type the raw spectrogram is handed over as (``FrameSequence`` = not stacked).

``--stress`` adds the review's stress checks, each PASS/FAIL:
    cancel while preparing (memory let go, stage never started), a lock that is required but
    cannot be had (scan refused), growth when the scan runs past its plan (blocks added, no
    stop), the strict stop when growth is impossible (scan kept, marked incomplete), and a
    leak check over every scan (mapped frame storage back to zero).

``--raw-handoff stack`` (or ``both``) reproduces the old hand-over of the raw spectrogram inside
this tool only (``np.stack`` of every raw frame when the scan ends) for a before/after A/B in one
build. The capacity check no longer counts that copy, so use it only where the stacked copy fits
(e.g. 60 s at 121.6 Hz needs about 20 GB more than the plan says).

``--save-test`` (Keep Spectrogram on) saves the last raw spectrogram to HDF5 while the next scan
runs, per mode: the next scan must start and lose no frame, the file must hold every raw frame,
and the frames must be let go when the save ends; then a save cancelled after a second must
leave no file and let go of its frames. Files go to ``--save-dir`` (default: a temporary
folder) and are deleted after the check.

Usage (camera connected; the stage moves unless --stage free)::

    python3 tools/orin_scan_ab.py --stage free --seconds 6 --repeat 3
    python3 tools/orin_scan_ab.py --stage rotation --degree 6 --dps 1 --repeat 5 --stress
    python3 tools/orin_scan_ab.py --stage free --seconds 60 --repeat 2 --raw on   # long scans
    python3 tools/orin_scan_ab.py --stage free --seconds 10 --repeat 1 --raw on --save-test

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

COLUMNS = ["#", "storage", "raw", "handoff", "frames", "line Hz", "cam Hz", "% cam", "miss ts", "miss id",
           "rec p99/max us", "proc p50/p99/max ms", "faults min/maj", "swap in/out", "lock",
           "prep ms", "start delay s", "stop→ready s", "peak RSS GB", "free after GB", "raw as", "result"]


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
    parser.add_argument("--raw-handoff", default="sequence", choices=("sequence", "stack", "both"),
                        help="raw spectrogram hand-over: FrameSequence (the app), the old np.stack, or both")
    parser.add_argument("--save-test", action="store_true",
                        help="save the raw spectrogram while the next scan runs, and cancel a save")
    parser.add_argument("--save-dir", default=None, help="folder for --save-test files (deleted after)")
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
    import controllers.scan_controller as scan_controller_module
    import windows.main_window as main_window_module
    from modules.acquisition import frame_store as fs
    from modules.acquisition import memory_guard

    os.environ["HSI_ACQUISITION_MODE"] = "thread"        # "dynamic" storage exists in thread mode only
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
    peak_note = QLabel("peak RSS GB: * = sampled only (Windows cannot reset the peak working set, so a "
                       "peak inside finish_scan is seen only when it is a new lifetime peak); on Linux "
                       "VmHWM is reset before every scan")
    peak_note.setWordWrap(True)
    checks_label = QLabel()
    checks_label.setWordWrap(True)
    layout.addWidget(header)
    layout.addWidget(table)
    layout.addWidget(peak_note)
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
    probe = {"fn": None}                 # --save-test: is the save still running when the stage starts
    original_launch = controller._launch_stage

    def launch(*a, **k):
        stamps["launch"] = time.perf_counter()
        if probe["fn"] is not None:
            stamps["probe_at_launch"] = probe["fn"]()
        return original_launch(*a, **k)
    controller._launch_stage = launch

    # stop-to-ready: finish_scan builds the cube and hands the raw spectrogram over (GUI blocked)
    original_finish = controller.finish_scan

    def finish(*a, **k):
        stamps["finish_start"] = time.perf_counter()
        try:
            return original_finish(*a, **k)
        finally:
            stamps["finish_end"] = time.perf_counter()
    controller.finish_scan = finish
    original_raw_ready = scan.set_spectrogram_ready

    def raw_ready(*a, **k):
        stamps["raw_ready"] = time.perf_counter()
        return original_raw_ready(*a, **k)
    scan.set_spectrogram_ready = raw_ready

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
        values = [row + 1, r["storage"], "on" if r["keep_raw"] else "off",
                  r.get("raw_handoff", "-") if r["keep_raw"] else "-", r.get("frames", "-"),
                  f"{info.get('line_rate_hz', 0):.2f}" if info else "-", f"{cam:.2f}" if cam else "-",
                  f"{100 * info['line_rate_hz'] / cam:.1f}" if info and cam else "-",
                  info.get("frames_missing", "-"), info.get("frames_missing_by_id", "-"),
                  lat(rep.get("recorder_us")),
                  lat(rep.get("processing_us"), 1e-3, ("p50", "p99", "max"), 2),
                  f"{cnt.get('minor_faults', cnt.get('page_faults', '-'))}/{cnt.get('major_faults', '-')}",
                  f"{cnt.get('swap_in', '-')}/{cnt.get('swap_out', '-')}",
                  rep.get("lock_status") or "-", f"{rep.get('prepare_ms', 0):.0f}" if rep.get("prepare_ms") else "-",
                  f"{r['start_delay_s']:.2f}" if r.get("start_delay_s") is not None else "-",
                  f"{r['stop_to_ready_s']:.2f}" if r.get("stop_to_ready_s") is not None else "-",
                  f"{r.get('peak_rss', 0) / 2 ** 30:.2f}{'' if r.get('peak_rss_complete', True) else '*'}",
                  f"{(r.get('available_after') or 0) / 2 ** 30:.1f}",
                  r.get("raw_type") or "-", r.get("result", "")]
        for col, value in enumerate(values):
            table.setItem(row, col, QTableWidgetItem(str(value)))
        table.scrollToBottom()

    from modules.acquisition.frame_sequence import FrameSequence

    def legacy_stack(frames, *a, **k):                 # the hand-over before Phase 1.5
        import numpy as np
        return np.stack(frames, axis=0)

    def set_handoff(name):
        scan_controller_module.FrameSequence = legacy_stack if name == "stack" else FrameSequence

    def run_scan(storage, keep_raw, label=None, expect_stop=False, timeout=None, handoff="sequence"):
        set_handoff(handoff)
        controller.config.record_storage = storage
        scan.camera_controls.keep_spectrogram_check.setChecked(keep_raw)
        pump(lambda: controller.stage is None, 120)
        pump(lambda: False, args.settle)
        gc.collect()
        stamps.clear()
        peak["rss"] = memory_guard.rss_bytes() or 0
        hwm_reset = memory_guard.reset_peak_rss()
        hwm_before = memory_guard.peak_rss_bytes()
        record = {"storage": storage, "keep_raw": keep_raw, "label": label, "raw_handoff": handoff,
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
        if "probe_at_launch" in stamps:
            record["saving_when_stage_started"] = stamps["probe_at_launch"]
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
        record["peak_rss_sampled"] = peak["rss"]
        hwm = memory_guard.peak_rss_bytes()
        # the high-water mark counts for this scan when it was reset before it, or rose during it
        record["peak_rss_hwm"] = hwm if hwm is not None and (hwm_reset or hwm > (hwm_before or 0)) else None
        record["peak_rss_hwm_reset"] = hwm_reset
        record["peak_rss"] = max(peak["rss"], record["peak_rss_hwm"] or 0)
        # complete = the kernel's high-water mark covers this scan (Linux reset, or a new peak on
        # Windows); else only 50 ms samples, which cannot see a peak inside finish_scan
        record["peak_rss_complete"] = record["peak_rss_hwm"] is not None
        if "finish_start" in stamps and "finish_end" in stamps:
            record["stop_to_ready_s"] = stamps["finish_end"] - stamps["finish_start"]
            if "raw_ready" in stamps:
                record["raw_ready_s"] = stamps["raw_ready"] - stamps["finish_start"]
        pending_raw = scan._pending_spectrogram
        record["raw_type"] = None if pending_raw is None else type(pending_raw).__name__
        record["raw_frames"] = None if pending_raw is None else int(pending_raw.shape[0])
        del pending_raw
        record["available_after"] = memory_guard.available_bytes()
        record["gpu"] = memory_guard.gpu_memory()
        stop = (record["memory"] or {}).get("stop_reason")
        record["result"] = ("INCOMPLETE: " + str(stop)) if stop else ("ok" if finished else "timeout")
        results.append(record)
        add_row(record)
        return record

    def frame_sums(data) -> list:
        """A checksum of every frame (adler32 of its bytes), read frame by frame."""
        import zlib
        import numpy as np
        return [zlib.adler32(np.ascontiguousarray(data[i]).data) for i in range(int(data.shape[0]))]

    def frame_refs(data) -> list:
        """Weak references to the frames a FrameSequence holds (dynamic copies or slot views), to
        check they are let go in either mode; [] for anything else."""
        import weakref
        return [weakref.ref(f) for f in getattr(data, "_frames", [])]

    def no_frame_left(refs) -> bool:
        gc.collect()
        return all(r() is None for r in refs)

    def lost(line) -> tuple:
        """(frames lost, how counted): by frame id, else by timestamps when the camera has no ids."""
        if line.get("frames_missing_by_id") is not None:
            return line["frames_missing_by_id"], "frame id"
        if line.get("frames_missing") is not None:
            return line["frames_missing"], "timestamps (no frame ids)"
        return None, "nothing: this camera gives neither frame ids nor timestamps"

    def run_save_test(modes):
        """Requirement 6: the next scan starts while the last raw spectrogram is being saved;
        then, per mode, a cancelled save leaves no file and lets go of the frames (Discard)."""
        import shutil
        import tempfile
        from modules.cube_io import hdf5_worker
        folder = Path(args.save_dir) if args.save_dir else Path(tempfile.mkdtemp(prefix="orin_scan_ab_"))
        folder.mkdir(parents=True, exist_ok=True)
        try:
            import h5py
        except ImportError:
            h5py = None
        try:
            for mode in modes:
                first = run_scan(mode, True, label=f"save test: scan to save ({mode})")
                data = scan._pending_spectrogram
                if data is None:
                    check(f"save while scanning ({mode})", False, "no raw spectrogram to save")
                    continue
                frames = int(data.shape[0])
                before = frame_sums(data)                        # what the file must hold
                refs = frame_refs(data)
                path = folder / f"save_test_{mode}.h5"
                outcome = {}
                worker = hdf5_worker.HDF5SaveWorker(str(path), data, metadata={"save_test": mode})
                worker.finished.connect(lambda p: outcome.setdefault("finished", p))
                worker.failed.connect(lambda m: outcome.setdefault("failed", m))
                worker.cancelled.connect(lambda p: outcome.setdefault("cancelled", p))
                del data
                t0 = time.perf_counter()
                worker.start()
                probe["fn"] = worker.isRunning
                try:
                    nxt = run_scan(mode, True, label=f"save test: next scan while saving ({mode})")
                finally:
                    probe["fn"] = None
                saving_at_end = worker.isRunning()
                pump(lambda: bool(outcome) and worker not in hdf5_worker._RUNNING, 3600)
                save_s = time.perf_counter() - t0
                same = None
                if "finished" in outcome and h5py is not None:
                    with h5py.File(outcome["finished"], "r") as f:
                        same = frame_sums(f["spectrogram"]) == before
                overlapped = bool(nxt.get("saving_when_stage_started"))
                missing, how = lost(nxt.get("line_rate") or {})
                ok = (str(nxt.get("result")) == "ok" and missing in (0, None) and same is True and overlapped
                      and not worker.holds_data)
                check(f"save while scanning ({mode})", ok,
                      f"next scan {nxt.get('result')}, lost {missing} by {how}; file "
                      f"{'= every recorded frame' if same else 'DIFFERS' if same is False else 'not read (no h5py)'} "
                      f"({frames} frames, {save_s:.1f} s); saving when the stage started {overlapped}"
                      f"{'' if overlapped else ' - NOT EXERCISED: the save ended first, use longer --seconds'}"
                      f", when the scan ended {saving_at_end} {outcome.get('failed', '')}")
                first["save_test"] = {"frames": frames, "file_equals_recorded": same, "save_s": save_s,
                                      "saving_when_next_stage_started": overlapped,
                                      "saving_when_next_scan_ended": saving_at_end,
                                      "outcome": sorted(outcome)}
                del worker
                path.unlink(missing_ok=True)
                scan.release_result()                            # Discard after the save
                pump(lambda: False, 0.3)
                check(f"saved, then discarded: frames let go ({mode})", no_frame_left(refs),
                      f"{sum(r() is not None for r in refs)} of {len(refs)} frames still alive")

            # Cancel: a save stopped after a second leaves no file, and Discard lets the frames go
            for mode in modes:
                run_scan(mode, True, label=f"save test: scan to cancel ({mode})")
                data = scan._pending_spectrogram
                if data is None:
                    check(f"cancelled save ({mode})", False, "no raw spectrogram to save")
                    continue
                refs = frame_refs(data)
                path = folder / f"cancel_test_{mode}.h5"
                outcome = {}
                worker = hdf5_worker.HDF5SaveWorker(str(path), data)
                worker.cancelled.connect(lambda p: outcome.setdefault("cancelled", p))
                worker.finished.connect(lambda p: outcome.setdefault("finished", p))
                worker.failed.connect(lambda m: outcome.setdefault("failed", m))
                del data
                worker.start()
                pump(lambda: False, 1.0)
                worker.requestInterruption()
                pump(lambda: bool(outcome) and worker not in hdf5_worker._RUNNING, 120)
                scan.release_result()                            # Discard: the result goes too
                controller._show_in_cube_preview([])             # and the frames the preview shows
                controller.session.images, controller.session.spectrograms = [], []
                pump(lambda: False, 0.5)
                gc.collect()
                left = fs.REGISTRY.snapshot()["mapped_bytes"]
                gone = no_frame_left(refs)
                check(f"cancelled save: no file, frames let go ({mode})",
                      "cancelled" in outcome and not path.exists() and not worker.holds_data and gone
                      and left == 0,
                      f"outcome {sorted(outcome)}, file left {path.exists()}, frames alive "
                      f"{sum(r() is not None for r in refs)}/{len(refs)}, mapped {left / 2 ** 20:.0f} MiB")
                del worker
                path.unlink(missing_ok=True)
        finally:
            if not args.save_dir:
                shutil.rmtree(folder, ignore_errors=True)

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
        handoffs = {"sequence": ["sequence"], "stack": ["stack"], "both": ["stack", "sequence"]}[args.raw_handoff]
        for _ in range(args.repeat):
            for keep_raw in raws:
                for mode in modes:                     # alternate, so drift hits both modes alike
                    for handoff in (handoffs if keep_raw else ["sequence"]):
                        run_scan(mode, keep_raw, handoff=handoff)
        set_handoff("sequence")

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

        if args.save_test:
            run_save_test(modes)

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
        handed = [r.get("raw_type") for r in results
                  if r.get("keep_raw") and r.get("raw_handoff") == "sequence" and r.get("result") == "ok"]
        check("raw spectrogram handed over unstacked", all(t == "FrameSequence" for t in handed),
              ", ".join(str(t) for t in handed))
        check("no strict stop in the A/B scans", not any(
            r.get("label") is None and (r.get("memory") or {}).get("stop_reason") for r in results))
        ab = [r for r in results if r.get("label") is None and r.get("line_rate")]
        counted = [lost(r["line_rate"]) for r in ab]
        check("no frame lost (frame id, else timestamps)", all(n in (0, None) for n, _ in counted),
              ", ".join("not countable" if n is None else f"{n} ({'id' if how == 'frame id' else 'ts'})"
                        for n, how in counted))
        rates = [(r["line_rate"].get("line_rate_hz"), r["line_rate"].get("camera_hz")) for r in ab]
        known = [(hz, cam) for hz, cam in rates if hz and cam]
        check("line rate at least 99 % of the camera's", all(hz >= 0.99 * cam for hz, cam in known),
              ", ".join(f"{100 * hz / cam:.1f} %" for hz, cam in known) if known
              else "camera rate unknown: compare the line Hz column between modes")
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
