#!/usr/bin/env python
"""Publication and display latency of the acquisition process's display path (Phase 2B.2).

Spawns a real acquisition process (synthetic camera, no hardware), starts the engine and, in this process (the "GUI"),
records for every display frame:

* ``publish``  - the cost of ``DisplayRingWriter.publish`` in the acquisition process (copy + CRC + commit), from the
  ring's own counters;
* ``wakeup``   - frame published -> this process learns of it through the event pipe (the ``display_ready`` event);
* ``display``  - frame published -> this process holds its own copy of the pixels (``read_display`` returned): what a
  window waits for, *excluding* painting and the GUI's own rest policy;
* ``queue``    - the same frames' wait inside the ring when the reader is busy ``--read-ms`` per frame (a slow GUI).

All times are microseconds on ``time.perf_counter_ns`` (one clock for both processes on Windows and Linux).

    python tools/display_latency.py --seconds 20 --rate 120 --shape 512x1024
    python tools/display_latency.py --seconds 20 --read-ms 40          # a GUI that needs 40 ms per frame

Run it on the Orin with the real size of the GigE display frame. Exit status 1 when a frame was torn or stale, or
frames stopped before the end.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.acquisition import ipc  # noqa: E402
from modules.acquisition.host import HostSpec  # noqa: E402
from modules.acquisition.host_process import AcquisitionProcess  # noqa: E402


def summarize(values_ns) -> dict:
    """p50 / p99 / max in microseconds of a list of nanosecond values."""
    if not len(values_ns):
        return {}
    v = np.sort(np.asarray(values_ns, dtype=np.int64))
    pick = lambda p: round(float(v[min(len(v) - 1, int(len(v) * p))]) / 1e3, 1)          # noqa: E731
    return {"n": int(len(v)), "p50": pick(0.5), "p99": pick(0.99), "max": pick(1.0)}


def run(seconds: float = 10.0, rate_hz: float = 120.0, shape: tuple = (200, 300), read_ms: float = 0.0,
        config=None, check: bool = True) -> dict:
    """One measurement; returns the report (see the module docstring)."""
    if config is None:
        from config import AppConfig
        config = AppConfig()
    spec = HostSpec(config=config, heartbeat_interval_s=0.2, display_check=check,
                    backend={"kind": "synthetic", "args": {"rate_hz": rate_hz, "rows": shape[0], "columns": shape[1]}})
    wakeups, displays, queued = [], [], []
    published_at = {}                                   # seq -> publish_ns (from the wake-up events)

    def on_event(message):
        if message.type == ipc.DISPLAY_READY:
            now = time.perf_counter_ns()
            wakeups.append(now - int(message.data["publish_ns"]))
            published_at[int(message.data["seq"])] = int(message.data["publish_ns"])

    with AcquisitionProcess(spec) as host:
        host.add_listener(on_event)
        assert host.start_engine().data["ok"]
        end = time.perf_counter() + seconds
        first = last = None
        while time.perf_counter() < end + (0 if first else 60):
            frame = host.read_display()
            if frame is None:
                time.sleep(0.0005)
                continue
            if first is None:
                first = time.perf_counter()
                end = first + seconds
            last = time.perf_counter()
            displays.append(frame.read_ns - frame.publish_ns)
            if read_ms:
                time.sleep(read_ms / 1000.0)
                queued.append(time.perf_counter_ns() - frame.publish_ns)
        # a process that died or stopped publishing part way is not a measurement
        streamed = last is not None and time.perf_counter() - last < max(2.0, 4 * read_ms / 1000.0)
        heartbeat = dict(host.last_heartbeat)
        counters = host.display_counters
    ring = heartbeat.get("display", {})
    report = {"platform": platform.platform(), "python": sys.version.split()[0], "seconds": seconds, "shape": list(shape),
              "camera_rate_hz": rate_hz, "reader_ms_per_frame": read_ms, "crc": check, "published": ring.get("published"),
              "frames_read": counters.get("reads"), "torn": counters.get("torn"), "stale": counters.get("stale"),
              "writer_dropped_busy": ring.get("dropped_busy"),
              "publish_us": {k: ring.get(f"publish_us_{k}") for k in ("p50", "p99", "max")},
              "wakeup_us": summarize(wakeups), "display_us": summarize(displays),
              "outbox": heartbeat.get("outbox")}
    if queued:
        report["age_after_reader_us"] = summarize(queued)
    report["streamed_to_the_end"] = streamed
    report["ok"] = not counters.get("torn") and not counters.get("stale") and streamed
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--rate", type=float, default=120.0, help="camera frames per second")
    parser.add_argument("--shape", default="200x300", help="ROWSxCOLUMNS of the camera frame")
    parser.add_argument("--read-ms", type=float, default=0.0, help="the GUI's work per frame")
    parser.add_argument("--no-check", action="store_true", help="no CRC of the display frames (HostSpec.display_check)")
    args = parser.parse_args(argv)
    rows, cols = (int(v) for v in args.shape.lower().split("x"))
    report = run(args.seconds, args.rate, (rows, cols), args.read_ms, check=not args.no_check)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
