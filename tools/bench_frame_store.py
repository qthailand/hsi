"""A/B benchmark of scan recording: the dynamic recorder vs preallocated frame storage.

Drives the real ``ScanRecorder`` the way the acquisition loop does, paced at the camera rate,
with frames of the GigE fxo992 at bin 2 (binned slot 1024 x 159 uint16, keystone rows 9..1015,
raw 1024 x 1280 uint16, 121.6 Hz). On a machine with CuPy (the Orin) the binned frame is
downloaded from a GPU array (``.get()`` vs ``.get(out=slot)``); elsewhere it is copied from host.

Reported per run (the review's acceptance list):
    recorder latency p50/p95/p99/p99.9/max (begin + commit, or offer), the "GPU" step on its
    own, end-to-end latency (frame due -> recorded), frames lost (more than 64 frames behind:
    the driver's buffer pool), the line rate reached, minor/major (or total) page faults,
    peak RSS (recording and cube/raw-stack build), memory preparation time, lock status and
    memory released after the scan.

Usage:
    python tools/bench_frame_store.py                   # the default matrix (about 7 minutes)
    python tools/bench_frame_store.py --quick           # 6 s scans only
    python tools/bench_frame_store.py --long-raw 60     # long scans with raw (needs ~40 GB RAM)
    python tools/bench_frame_store.py --json out.json   # also write every figure

Runs only on its own; nothing in the application is changed.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.acquisition import ScanRecorder                      # noqa: E402
from modules.acquisition import frame_store as fs                 # noqa: E402
from modules.acquisition import memory_guard                      # noqa: E402
from modules.acquisition.recorder import latency_stats            # noqa: E402
from modules.cube_io import create_pushbroom_cube_from_corrected   # noqa: E402

RATE = 121.6
BINNED = (1024, 159)
ROWS = (9, 1015)
RAW = (1024, 1280)
DRIVER_BUFFERS = 64

try:
    import cupy as cp
except Exception:
    cp = None

try:
    import psutil
    PROC = psutil.Process()
except Exception:
    psutil = PROC = None


def rss():
    return memory_guard.rss_bytes() or 0                  # psutil, else /proc/self/status


class RssMonitor(threading.Thread):
    """Samples RSS every 10 ms (peak during a phase)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = rss()
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            self.peak = max(self.peak, rss())
            time.sleep(0.01)

    def stop(self):
        self._halt.set()
        self.join(1)
        self.peak = max(self.peak, rss())
        return self.peak


class PreviewReader(threading.Thread):
    """A stand-in for the cube preview worker: every 50 ms it reads the new frames of the live
    list (three bands, one column each), competing for the GIL as the real one does."""

    def __init__(self, frames):
        super().__init__(daemon=True)
        self.frames = frames
        self._halt = threading.Event()
        self.reads = 0

    def run(self):
        seen = 0
        while not self._halt.is_set():
            n = len(self.frames)
            if n > seen:
                block = [self.frames[i][:, (10, 60, 120)] for i in range(seen, n)]
                np.mean(np.stack(block), axis=1)
                self.reads += n - seen
                seen = n
            time.sleep(0.05)

    def stop(self):
        self._halt.set()
        self.join(2)


def plan_for(seconds, keep_raw, args):
    record = fs.StreamLayout(BINNED, "uint16", rows=ROWS)
    raw = fs.StreamLayout(RAW, "uint16") if keep_raw else None
    plan = fs.make_plan(record, raw, seconds, RATE, block_mib=args.block_mib, margin=args.margin,
                        slot_policy=args.slot_policy, lock_policy=args.lock_policy)
    estimate = fs.estimate_memory(plan)
    return fs.with_budget(plan, estimate), estimate


def run_scan(storage_mode, seconds, keep_raw, preview, args, plan_seconds=None):
    rng = np.random.default_rng(0)
    host_binned = (rng.random(BINNED) * 4000).astype(np.uint16)
    device_binned = cp.asarray(host_binned) if cp is not None else None
    raw_buffer = (rng.random(RAW) * 4000).astype(np.uint16)          # the driver's buffer, reused
    result = {"storage": storage_mode, "seconds": seconds, "keep_raw": keep_raw, "preview": preview,
              "gpu": device_binned is not None, "switch_interval_s": sys.getswitchinterval()}
    gc.collect()
    rss_before = rss()
    registry_before = fs.REGISTRY.snapshot()["mapped_bytes"]
    rec = ScanRecorder()
    storage = None
    if storage_mode == "preallocated":
        plan, estimate = plan_for(plan_seconds or seconds, keep_raw, args)
        problem = fs.capacity_problem(estimate)
        if problem:
            result["skipped"] = problem
            return result
        t = time.perf_counter()
        storage = fs.prepare_storage(plan)
        result["prepare_ms"] = (time.perf_counter() - t) * 1e3
        result["prepared"] = storage.describe()
        rec.prepare(storage)
    rec.set_recording(True)
    frames_live = rec.live_frames()
    reader = PreviewReader(frames_live) if preview else None
    if reader:
        reader.start()
    monitor = RssMonitor()
    monitor.start()
    counters_before = memory_guard.counters()
    period = 1.0 / RATE
    total = int(round(seconds * RATE))
    gpu_ns, e2e_ns = [], []
    lost = 0
    stamp_ns = 0
    t0 = time.perf_counter()
    index = 0
    tx = emit = binned = None
    while index < total:
        due = t0 + index * period
        now = time.perf_counter()
        if now < due:
            if due - now > 0.004:                                 # sleep, then spin the last 3 ms so the
                time.sleep(due - now - 0.003)                     # thread is awake when the frame is due
            while time.perf_counter() < due:
                pass
        else:
            behind = int((now - t0) / period) - index
            if behind > DRIVER_BUFFERS:                            # the driver overwrote these frames
                lost += behind - DRIVER_BUFFERS
                index += behind - DRIVER_BUFFERS
                continue
        stamp = int((t0 + index * period) * 1e9)
        raw_buffer[0, 0] = index & 0xFFFF
        if storage_mode == "preallocated":
            tx = rec.begin(stamp, keep_raw)
            if tx is None:
                result["stopped"] = rec.stop_reason
                break
            g = time.perf_counter_ns()
            if device_binned is not None:
                device_binned.get(out=tx.binned_out)
            else:
                np.copyto(tx.binned_out, host_binned)
            gpu_ns.append(time.perf_counter_ns() - g)
            emit = tx.binned_out[ROWS[0]:ROWS[1]]
            rec.commit(tx, emit, raw_buffer, stamp=stamp, frame_id=index)
        else:
            g = time.perf_counter_ns()
            binned = device_binned.get() if device_binned is not None else host_binned.copy()
            gpu_ns.append(time.perf_counter_ns() - g)
            rec.offer(binned[ROWS[0]:ROWS[1]], raw_buffer, keep_raw, stamp, frame_id=index)
        e2e_ns.append(int((time.perf_counter() - due) * 1e9))
        index += 1
    elapsed = time.perf_counter() - t0
    counters_after = memory_guard.counters()
    if reader:
        reader.stop()
        result["preview_frames_read"] = reader.reads
        reader.frames = None                                      # the reader let go of the live list
    frames = rec.take_frames()
    raws = rec.take_raw()
    report = dict(rec.last_storage_report)
    result["record_peak_rss"] = monitor.stop()
    result["frames"] = len(frames)
    result["lost"] = lost
    result["line_rate_hz"] = len(frames) / elapsed if elapsed else 0.0
    result["recorder_us"] = report.get("recorder_us")
    result["recorder_us_while_growing"] = report.get("recorder_us_while_growing")
    result["gpu_us"] = latency_stats(gpu_ns)
    result["end_to_end_us"] = latency_stats(e2e_ns)
    result["counters"] = memory_guard.delta(counters_before, counters_after)
    result["late_frames"] = report.get("late_frames")
    result["lock_status"] = report.get("lock_status")
    result["grown_blocks"] = sum(s.get("grown_blocks", 0) for s in report.get("streams", []) or [])
    # post-scan peak: the cube and the raw stack, as finish_scan builds them
    monitor = RssMonitor()
    monitor.start()
    t = time.perf_counter()
    cube = create_pushbroom_cube_from_corrected(frames) if frames else None
    stack = np.stack(raws, axis=0) if raws else None
    result["build_ms"] = (time.perf_counter() - t) * 1e3
    result["build_peak_rss"] = monitor.stop()
    tx = emit = binned = None                                      # the last frame's views
    del cube, stack, frames, raws, frames_live, rec, storage, tx, emit, binned
    gc.collect()
    result["rss_before"] = rss_before
    result["rss_after_release"] = rss()
    result["registry_after_release"] = fs.REGISTRY.snapshot()["mapped_bytes"] - registry_before
    return result


def fmt_lat(stats):
    if not stats:
        return "-"
    return f"{stats['p50']:.0f}/{stats['p95']:.0f}/{stats['p99']:.0f}/{stats['p99_9']:.0f}/{stats['max']:.0f}"


def faults_text(c):
    if "major_faults" in c:
        return f"{c.get('minor_faults', 0)}/{c['major_faults']}"
    return str(c.get("page_faults", "-"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="6 s scans only")
    ap.add_argument("--short", type=float, default=6.0)
    ap.add_argument("--long", type=float, default=60.0, help="long scan without raw (s)")
    ap.add_argument("--long-raw", type=float, default=20.0, help="long scan with raw (s; RAM-bound)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--block-mib", type=float, default=fs.DEFAULT_BLOCK_MIB)
    ap.add_argument("--margin", type=float, default=fs.DEFAULT_MARGIN)
    ap.add_argument("--slot-policy", default=fs.SLOT_STRICT, choices=fs.SLOT_POLICIES)
    ap.add_argument("--lock-policy", default=fs.LOCK_PREFERRED, choices=fs.LOCK_POLICIES)
    ap.add_argument("--json", help="write every figure to this file")
    args = ap.parse_args()

    print(f"{platform.node()} {platform.system()} {platform.machine()} python {platform.python_version()} "
          f"numpy {np.__version__} cupy {'yes' if cp is not None else 'no'}; "
          f"RAM free {(memory_guard.available_bytes() or 0) / 2 ** 30:.1f} GiB; "
          f"{memory_guard.describe_swap(memory_guard.swap_info())}; "
          f"RLIMIT_MEMLOCK {memory_guard.memlock_limit()}; GIL switch interval {sys.getswitchinterval() * 1000:g} ms")
    matrix = []
    for keep_raw in (False, True):
        for preview in (False, True):
            matrix.append((args.short, keep_raw, preview, None))
    if not args.quick:
        matrix += [(args.long, False, False, None), (args.long, False, True, None),
                   (args.long_raw, True, False, None), (args.long_raw, True, True, None)]
    growth = [(args.short, False, True, args.short / 3), (args.short, True, True, args.short / 3)]

    results = []
    header = (f"{'storage':12s} {'scan':>5s} {'raw':>3s} {'prev':>4s} | {'frames':>6s} {'lost':>4s} {'Hz':>6s} | "
              f"{'recorder us p50/95/99/99.9/max':>32s} | {'e2e us p50/95/99/99.9/max':>30s} | "
              f"{'faults':>12s} | {'peak GB rec/build':>17s} | {'prep ms':>7s} | lock / released")
    print(header)
    print("-" * len(header))
    for _ in range(args.repeat):
        for seconds, keep_raw, preview, plan_seconds in matrix + [(s, r, p, ps) for s, r, p, ps in growth]:
            modes = ("dynamic", "preallocated") if plan_seconds is None else ("preallocated",)
            for mode in modes:
                r = run_scan(mode, seconds, keep_raw, preview, args, plan_seconds)
                results.append(r)
                label = mode + (" (grow)" if plan_seconds else "")
                if r.get("skipped"):
                    print(f"{label:12s} {seconds:5.0f} {'on' if keep_raw else 'off':>3s} skipped: {r['skipped']}")
                    continue
                released = (r["rss_after_release"] - r["rss_before"]) / 2 ** 30
                print(f"{label:12s} {seconds:5.0f} {'on' if keep_raw else 'off':>3s} {'on' if preview else 'off':>4s} | "
                      f"{r['frames']:6d} {r['lost']:4d} {r['line_rate_hz']:6.1f} | {fmt_lat(r['recorder_us']):>32s} | "
                      f"{fmt_lat(r['end_to_end_us']):>30s} | {faults_text(r['counters']):>12s} | "
                      f"{r['record_peak_rss'] / 2 ** 30:6.2f}/{r['build_peak_rss'] / 2 ** 30:6.2f}    | "
                      f"{r.get('prepare_ms', 0):7.0f} | {r.get('lock_status') or '-'} / "
                      f"{released:+.2f} GB left, {r['registry_after_release'] / 2 ** 20:.0f} MiB mapped"
                      + (f" | grown {r['grown_blocks']}, while growing {fmt_lat(r['recorder_us_while_growing'])}"
                         if r.get("grown_blocks") else "")
                      + (f" | STOPPED {r['stopped']}" if r.get("stopped") else ""))
                sys.stdout.flush()
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=1, default=str)
        print(f"written {args.json}")


if __name__ == "__main__":
    main()
