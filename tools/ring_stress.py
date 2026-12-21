#!/usr/bin/env python
"""Display-ring stress, integrity and memory-ordering tool (Phase 2B.2).

A writer *process* (the acquisition side) creates a display ring and publishes frames whose every pixel is a function
of the frame's sequence number and position; the reader (this process) pulls frames and **verifies every pixel of every
frame it gets**. A reader that is shown a frame before its data, or half of two frames, fails that comparison - which
is what weak memory ordering (aarch64) would do if the protocol did not order the stores. Nothing is judged by timing.

    python tools/ring_stress.py --seconds 20                         # writer flat out, reader flat out
    python tools/ring_stress.py --seconds 20 --rate 30 --read-ms 5   # a display's pace
    python tools/ring_stress.py --seconds 20 --read-ms 50            # a slow reader: it must see only the newest frames
    python tools/ring_stress.py --seconds 20 --stall-ms 500          # a reader that stalls half a second in every copy

Reported: frames written / read / skipped (the newest-wins policy), torn and stale (must be 0), pixel mismatches (must be
0), sequence regressions (must be 0), writer drops (``busy``: the lock was not free in time), the writer's publish cost
and the read latency (microseconds). Exit status 1 on any integrity failure. Run it on the Orin: a PC cannot show an ARM
ordering failure. ``tests/test_display_ring.py`` runs the same code for a few seconds.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.acquisition.display_ring import (BUSY, PUBLISHED, DisplayRingReader, DisplayRingWriter,  # noqa: E402
                                              create_reader_state)
from modules.acquisition.journal import PublicationLock  # noqa: E402
from modules.acquisition.shared_blocks import BlockHandle, SharedBlockAllocator, attach_block  # noqa: E402


def pattern(seq: int, shape: tuple) -> np.ndarray:
    """The frame the writer publishes as number ``seq``: every pixel depends on ``seq`` and on its position."""
    rows, cols = shape
    salt = np.uint32((int(seq) * 2654435761) & 0xFFFFFFFF)
    base = (np.arange(rows, dtype=np.uint32)[:, None] * np.uint32(40503) + np.arange(cols, dtype=np.uint32)[None, :]
            * np.uint32(9973)) + salt                              # uint32 arithmetic wraps: that is intended
    return (base >> np.uint32(7)).astype(np.uint16)


def writer_main(conn, lock, seconds: float, rate_hz: float, shape: tuple, slots: int, check: bool) -> None:
    """Spawn target: create the ring, publish for ``seconds``, report the writer's counters through ``conn``."""
    allocator = SharedBlockAllocator(session="rs", readers=1)
    ring = DisplayRingWriter.create(allocator, shape[0] * shape[1] * 2, lock, nslots=slots, check=check)
    conn.send({"handle": ring.handle.encode(), "epoch": ring.epoch})
    state = conn.recv()                                            # the reader's state block
    ring.attach_reader(attach_block(BlockHandle.decode(state)))
    allocator.acknowledge([ring.handle], "gui")
    conn.send("attached")
    period = 1.0 / rate_hz if rate_hz > 0 else 0.0
    deadline = time.perf_counter() + seconds
    next_at = time.perf_counter()
    while time.perf_counter() < deadline:
        seq = ring.seq + 1
        result = ring.publish(pattern(seq, shape), float(seq), seq * 0.001)
        if period:
            next_at += period
            wait = next_at - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            else:
                next_at = time.perf_counter()
    counters = ring.counters()
    conn.send({"counters": counters})
    conn.recv()                                                    # the reader is done: keep the block until then
    ring.close()


def run(seconds: float = 5.0, rate_hz: float = 0.0, read_ms: float = 0.0, stall_ms: float = 0.0,
        shape: tuple = (200, 300), slots: int = 3, check: bool = True) -> dict:
    """One stress run; returns the report (see the module docstring)."""
    ctx = mp.get_context("spawn")
    lock = PublicationLock.shared(ctx)
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=writer_main, args=(child, lock, seconds, rate_hz, shape, slots, check), daemon=True)
    proc.start()
    child.close()
    hello = parent.recv()
    ring_block = attach_block(BlockHandle.decode(hello["handle"]))
    state_block = create_reader_state(SharedBlockAllocator(session="rr", readers=0), hello["epoch"])
    reader = DisplayRingReader(ring_block, state_block, lock, hello["epoch"])
    parent.send(state_block.handle.encode())
    assert parent.recv() == "attached"
    state_block.unlink()
    read = bad = regress = 0
    last = 0
    first = None
    latencies = []
    while not parent.poll(0):                                      # until the writer reports (it has finished)
        frame = reader.read()
        if frame is not None:
            read += 1
            first = frame.seq if first is None else first
            if frame.seq <= last:
                regress += 1
            last = frame.seq
            if not np.array_equal(frame.image, pattern(frame.seq, shape)):
                bad += 1
            latencies.append(frame.latency_ns)
            if stall_ms:                                           # a reader that stalls *after* the copy and *before* the next pin
                time.sleep(stall_ms / 1000.0)
        if read_ms:
            time.sleep(read_ms / 1000.0)
    report = parent.recv()
    counters = report["counters"]
    reader_counters = reader.counters()
    parent.send("done")
    proc.join(10)
    lat = np.sort(np.asarray(latencies, dtype=np.int64)) if latencies else np.zeros(1, np.int64)

    def pct(p):
        return round(float(lat[min(len(lat) - 1, int(len(lat) * p))]) / 1e3, 1)

    return {"platform": platform.platform(), "python": sys.version.split()[0], "seconds": seconds, "shape": list(shape),
            "slots": slots, "check": check, "written": counters["published"], "read": read,
            "skipped": max(0, counters["published"] - read), "mismatched_frames": bad, "sequence_regressions": regress,
            "torn": reader_counters["torn"], "stale": reader_counters["stale"],
            "reader_lock_timeouts": reader_counters["lock_timeouts"], "writer_dropped_busy": counters["dropped_busy"],
            "writer_publish_us_p50": counters.get("publish_us_p50"), "writer_publish_us_p99": counters.get("publish_us_p99"),
            "writer_publish_us_max": counters.get("publish_us_max"),
            "read_latency_us": {"p50": pct(0.5), "p99": pct(0.99), "max": pct(1.0)},
            "ok": bad == 0 and regress == 0 and reader_counters["torn"] == 0 and reader_counters["stale"] == 0 and read > 0}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--rate", type=float, default=0.0, help="frames per second (0 = flat out)")
    parser.add_argument("--read-ms", type=float, default=0.0, help="reader pause between reads (0 = flat out)")
    parser.add_argument("--stall-ms", type=float, default=0.0, help="reader stall after every frame")
    parser.add_argument("--shape", default="200x300")
    parser.add_argument("--slots", type=int, default=3)
    parser.add_argument("--no-check", action="store_true", help="writer stores no CRC (the pixel comparison still runs)")
    args = parser.parse_args(argv)
    rows, cols = (int(v) for v in args.shape.lower().split("x"))
    report = run(args.seconds, args.rate, args.read_ms, args.stall_ms, (rows, cols), args.slots, not args.no_check)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
