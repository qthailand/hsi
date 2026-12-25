"""Memory accounting of the acquisition process, and a leak check over repeated scans (Phase 2B.5, section 8.2).

    python tools/process_memory_check.py [--synthetic] [--seconds 6] [--scans 5] [--raw] [--out report.json]

Runs ``--scans`` free scans in process mode on the real ``ScanWindow`` + ``ScanController``. While a scan runs it samples,
every 0.1 s, both processes (resident / private bytes) and what the acquisition process reports in its heartbeat (display
ring bytes, blob pool bytes, scans whose names it still holds), plus the GUI's ledger of the process's shared memory it
maps (``journal`` / ``record`` / ``raw``). For each scan it prints the bytes of every part that section 8.2 lists
(Journal, Display Ring, Blob Pool, Remote-held blocks), the estimate the capacity check used (``estimate_memory``), and
what each process grew by. After the last scan it lets go of the result and compares both processes with their size
before the first one: a scan must not leave memory behind (after the first, which loads libraries and fills caches).

Exit code 0 when the ledger, the heartbeat counters and the names are back to zero after every scan and neither process
kept more than ``--leak-mb`` after the second scan on.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MB = 2 ** 20


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--scans", type=int, default=5)
    ap.add_argument("--raw", action="store_true", help="Keep Spectrogram on")
    ap.add_argument("--leak-mb", type=float, default=30.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["HSI_ACQUISITION_MODE"] = "process"
    sys.path.insert(0, ROOT)
    import psutil
    from PyQt5.QtCore import QEventLoop, QTimer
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
    if args.synthetic:
        cfg.camera_profile_folder = tempfile.mkdtemp(prefix="hsi_profiles_")
        cfg._wavelength_profile = None      # the machine's calibration is of its own camera, not of the synthetic one
        cfg._process_backend = {"kind": "synthetic", "args": {"rate_hz": 100, "cooling": True, "rows": 552, "columns": 1608}}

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
    proxy = c.preview_thread
    me = psutil.Process()
    if not spin(120, until=lambda: c.preview_frame_index >= 10):
        print("no preview", file=sys.stderr)
        return 2
    spin(30, until=lambda: proxy.recording_layout() is not None)
    win.camera_controls.keep_spectrogram_check.setChecked(bool(args.raw))
    spin(1.0)

    def child():
        pid = proxy.process.pid
        try:
            return psutil.Process(pid)
        except Exception:
            return None

    def footprint(p):
        if p is None:
            return {"rss": 0, "private": 0}
        info = p.memory_info()
        return {"rss": info.rss, "private": getattr(info, "private", None) or getattr(info, "data", None) or info.rss}

    def beat():
        return dict(proxy.process.last_heartbeat or {})

    held = proxy.recording.held
    baseline = {"gui": footprint(me), "child": footprint(child()), "heartbeat": beat().get("recording"), "held": held.get()}
    print(f"baseline: GUI {baseline['gui']['rss'] / MB:.0f} MB, acquisition process {baseline['child']['rss'] / MB:.0f} MB")
    report = {"baseline": baseline, "scans": []}
    ok = True
    settled_after = []
    for k in range(args.scans):
        peak = {"gui": 0, "child": 0, "ring": 0, "blobs": 0, "blob_count": 0, "active": 0, "pending": 0,
                "journal": 0, "record": 0, "raw": 0, "held": 0}
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                try:
                    peak["gui"] = max(peak["gui"], footprint(me)["rss"])
                    peak["child"] = max(peak["child"], footprint(child())["rss"])
                    data = beat()
                    peak["ring"] = max(peak["ring"], int((data.get("display") or {}).get("bytes") or 0))
                    blobs = data.get("blobs") or {}
                    peak["blobs"] = max(peak["blobs"], int(blobs.get("outstanding_bytes") or 0))
                    peak["blob_count"] = max(peak["blob_count"], int(blobs.get("outstanding") or 0))
                    rec = data.get("recording") or {}
                    peak["active"] = max(peak["active"], int(rec.get("active") or 0))
                    peak["pending"] = max(peak["pending"], int(rec.get("pending") or 0))
                    for kind in ("journal", "record", "raw"):
                        peak[kind] = max(peak[kind], held.get(kind))
                    peak["held"] = max(peak["held"], held.get())
                except Exception:
                    pass
                time.sleep(0.1)
        sampler = threading.Thread(target=sample, daemon=True)
        before = {"gui": footprint(me)["rss"], "child": footprint(child())["rss"]}
        win._pending_cube = win._pending_spectrogram = None
        sampler.start()
        win.start_scan_discarding()
        done = spin(args.seconds + 90, until=lambda: c.state == c.PREVIEW and win._pending_cube is not None)
        lines = 0 if win._pending_cube is None else int(win._pending_cube.shape[1])
        kept = {"total": held.get(), "record": held.get("record"), "journal": held.get("journal"), "raw": held.get("raw")}
        win._pending_cube = win._pending_spectrogram = None
        c._recorded_frames = None
        kept_by_session = held.get("record") + held.get("journal")      # what the last scan keeps until the next one starts
        c.session.images, c.session.spectrograms = [], []              # (the session and the cube preview let them go at the next scan)
        c._show_in_cube_preview([])
        c._release_heap("memory check")
        gc.collect()
        spin(3.0, until=lambda: held.get() == 0 and (beat().get("recording") or {}).get("active") == 0
             and (beat().get("recording") or {}).get("pending") == 0)
        spin(1.0)                                    # let the heartbeat after the release arrive
        stop.set()
        sampler.join(1.0)
        after = {"gui": footprint(me)["rss"], "child": footprint(child())["rss"]}
        data = beat()
        rec = data.get("recording") or {}
        row = {
            "scan": k + 1, "complete": bool(done and lines > 0), "lines": lines,
            "journal_mb": round(peak["journal"] / MB, 2), "record_mb": round(peak["record"] / MB, 1),
            "raw_mb": round(peak["raw"] / MB, 1), "display_ring_mb": round(peak["ring"] / MB, 2),
            "blob_pool_mb": round(peak["blobs"] / MB, 2), "blobs_max": peak["blob_count"],
            "held_peak_mb": round(peak["held"] / MB, 1), "allocators_max": peak["active"], "names_max": peak["pending"],
            "gui_rss_peak_mb": round(peak["gui"] / MB), "child_rss_peak_mb": round(peak["child"] / MB),
            "gui_rss_after_mb": round(after["gui"] / MB), "child_rss_after_mb": round(after["child"] / MB),
            "gui_grew_mb": round((after["gui"] - before["gui"]) / MB, 1),
            "child_grew_mb": round((after["child"] - before["child"]) / MB, 1),
            "kept_until_next_scan_mb": round(kept_by_session / MB, 1), "kept_raw_mb": round(kept["raw"] / MB, 1),
            "held_after": held.get(), "allocators_after": rec.get("active"), "names_after": rec.get("pending"),
            "blobs_after": (data.get("blobs") or {}).get("outstanding"),
            "estimate": (c.last_memory_estimate() if hasattr(c, "last_memory_estimate") else None),
        }
        settled_after.append(after)
        clean = (row["held_after"] == 0 and row["allocators_after"] == 0 and row["names_after"] == 0 and row["blobs_after"] == 0)
        row["clean"] = clean
        ok = ok and clean and row["complete"]
        report["scans"].append(row)
        print(f"scan {k + 1}: {lines} lines | journal {row['journal_mb']} MB, record {row['record_mb']} MB, raw {row['raw_mb']} MB, "
              f"ring {row['display_ring_mb']} MB, blobs {row['blob_pool_mb']} MB | GUI {row['gui_rss_peak_mb']}->{row['gui_rss_after_mb']} MB, "
              f"process {row['child_rss_peak_mb']}->{row['child_rss_after_mb']} MB | clean: {clean}", flush=True)
        spin(1.0)
    drift = {}
    if len(settled_after) >= 3:
        for who in ("gui", "child"):
            drift[who] = round((settled_after[-1][who] - settled_after[1][who]) / MB, 1)
        ok = ok and all(abs(v) <= args.leak_mb for v in drift.values())
    report["drift_mb_from_scan_2_to_last"] = drift
    report["ok"] = ok
    print(f"drift after scan 2 -> last (MB): {drift}; {'OK' if ok else 'NOT OK'}")
    win._close_confirmed = True
    win.close()
    app.processEvents()
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, default=str)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
