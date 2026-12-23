#!/usr/bin/env python
"""A real ``ScanRecorder`` recording read by another process (Phase 2A.4).

The recorder runs in a spawned child with shared frame blocks and a journal; the parent maps the
manifest's blocks read-only and rebuilds the recording row by row: every published row's metadata,
saturation record, raw count and frame must equal what the child's deterministic frame source made
(:func:`frame_data`, :func:`saturation_for`, :func:`raw_count_for`). Optionally the child is killed while it
records (``kill_at``); what the parent had been told is published must then still read back exactly.

    python tools/recording_check.py --frames 400 --rate 200
    python tools/recording_check.py --frames 5000 --rate 0 --kill-at 1500

Used by ``tests/test_scan_journal.py`` (short runs). Exit status 1 when any row differs.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.acquisition import ScanRecorder                       # noqa: E402
from modules.acquisition import frame_store as fs                  # noqa: E402
from modules.acquisition import journal as jn                      # noqa: E402
from modules.acquisition import scan_journal as sj                 # noqa: E402
from modules.acquisition import shared_blocks as sbk               # noqa: E402
from modules.acquisition import shm_backend as sb                  # noqa: E402
from modules.acquisition.saturation_tracking import RawCount       # noqa: E402
from modules.saturation_mask.core import pack_mask                 # noqa: E402
from modules.saturation_mask.record import SaturationRecord        # noqa: E402

SPAWN = mp.get_context("spawn")
ROWS, BANDS, PIXELS = 12, 5, 16
CROP = (1, ROWS - 2)


# ══════════════════════════════════════════════════════════════
#  What frame i is (the child makes it, the parent recomputes it)
# ══════════════════════════════════════════════════════════════

def frame_data(i: int):
    binned = np.full((ROWS, BANDS), i & 0xFFFF, np.uint16)
    binned[:, 0] = np.arange(ROWS)
    raw = (1000 + i + 3 * np.arange(ROWS * PIXELS).reshape(ROWS, PIXELS)).astype(np.uint16)
    return binned, raw


def saturation_for(i: int):
    """A real ``SaturationRecord`` of every form a frame can have (``None`` = not checked)."""
    shape = (CROP[1] - CROP[0], BANDS)
    kind = i % 4
    if kind == 0:
        return None
    base = dict(raw_clipped_fraction=i * 1e-4, raw_near_fraction=i * 3e-4 + 1e-9, level=4000 + i % 7)
    if kind == 3:                                                   # checked, nothing near saturation
        return SaturationRecord(shape, None, None, None, None, None, **base)
    if kind == 1:                                                   # sparse, nothing clipped
        index = np.array([i % 5, 7 + i % 11, 40], np.uint32)
        return SaturationRecord(shape, index, None, None, np.array([1, 2, i % 200], np.uint8), None, **base)
    mask = np.zeros(shape, bool)                                    # dense, some clipped
    mask.ravel()[(np.arange(9) * 5 + i) % mask.size] = True
    packed, _ = pack_mask(mask)
    n = int(mask.sum())
    clipped = np.packbits(np.arange(n) % 2 == 0, bitorder="little")
    return SaturationRecord(shape, None, packed, clipped, np.arange(n, dtype=np.uint16) + 300,
                            np.arange(n, dtype=np.uint16) + 7, **base)


def raw_count_for(i: int):
    if i % 5 == 0:
        return None
    return RawCount(i, 2 * i, None if i % 7 == 0 else 4000 + i % 3, ROWS * PIXELS,
                    None if i % 11 == 0 else f"profile_{i // 40}@2026-12-0{1 + i // 40 % 9}")


def stamp_for(i: int):
    return None if i % 97 == 0 else 1_000_000 + i * 8_064_516


def frame_id_for(i: int):
    return None if i % 89 == 0 else i


def processing_for(i: int):
    return None if i % 6 == 0 else 1000 + (i * 17) % 9000


# ══════════════════════════════════════════════════════════════
#  The recording side
# ══════════════════════════════════════════════════════════════

def plan_for(frames: int, rate: float = 200.0, keep_raw: bool = True, slot_policy: str = fs.SLOT_STRICT,
             budget_blocks: int = 0):
    record = fs.StreamLayout((ROWS, BANDS), "uint16", rows=CROP)
    raw = fs.StreamLayout((ROWS, PIXELS), "uint16") if keep_raw else None
    plan = fs.make_plan(record, raw, max(frames / rate, 0.2), rate, block_mib=0.0, slot_policy=slot_policy,
                        max_locked_bytes=1 << 30)
    budget = plan.reserve_bytes + budget_blocks * (plan.block_bytes("record") + plan.block_bytes("raw"))
    return fs.replace(plan, budget_bytes=budget)


def drive(rec: ScanRecorder, start: int, stop: int, keep_raw: bool = True, rate: float = 0.0) -> int:
    """Commit frames ``[start, stop)`` the way the engine does; returns how many were published."""
    raw_buffer = np.zeros((ROWS, PIXELS), np.uint16)
    period = int(1e9 / rate) if rate > 0 else 0
    t_next = time.perf_counter_ns()
    published = 0
    for i in range(start, stop):
        if period:
            t_next += period
            while time.perf_counter_ns() < t_next:
                pass
        tx = rec.begin(stamp_for(i), keep_raw)
        if tx is None:
            continue
        binned, raw = frame_data(i)
        raw_buffer[:] = raw
        np.copyto(tx.binned_out, binned)
        if rec.commit(tx, tx.binned_out[CROP[0]:CROP[1]], raw_buffer, saturation=saturation_for(i),
                      raw_count=raw_count_for(i), stamp=stamp_for(i), frame_id=frame_id_for(i),
                      processing_ns=processing_for(i)):
            published += 1
    return published


def recorder_main(spec: dict, lock, out, go) -> None:
    """The acquisition process: prepare shared storage with a journal, announce it, record, take."""
    try:
        _recorder(spec, lock, out, go)
    except BaseException as exc:
        import traceback
        out.put({"type": "error", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})
        raise


def _recorder(spec: dict, lock, out, go) -> None:
    frames, keep_raw = int(spec["frames"]), bool(spec.get("keep_raw", True))
    registry = fs.BlockRegistry()
    allocator = sbk.SharedBlockAllocator(registry=registry, backend=spec.get("backend"), session=spec["session"],
                                         readers=0)
    plan = plan_for(frames, float(spec.get("plan_rate", 200.0)), keep_raw)
    storage = fs.prepare_storage(plan, allocator=allocator, journal=sj.JournalConfig(lock=lock))
    rec = ScanRecorder()
    rec.prepare(storage)
    rec.set_recording(True)
    out.put({"type": "ready", "manifest": storage.manifest(), "pid": os.getpid(), "stamp": sb.own_stamp()})
    go.wait(120)
    allocator.unlink_all()                       # the reader is attached: the names are no longer needed
    t0 = time.perf_counter()
    published = drive(rec, 0, frames, keep_raw, float(spec.get("rate_hz", 0)))
    taken = rec.take_frames()
    out.put({"type": "done", "published": published, "taken": len(taken), "elapsed_s": time.perf_counter() - t0,
             "journal": rec.last_storage_report.get("journal")})
    out.put({"type": "bye"})


# ══════════════════════════════════════════════════════════════
#  The reading side
# ══════════════════════════════════════════════════════════════

def check_rows(reader: sj.RecordingReader, a: int, b: int, keep_raw: bool = True) -> list:
    """Compare rows ``[a, b)`` of the rebuilt recording with the deterministic source; returns the errors."""
    errors = []
    metas = reader.metas(a, b)
    for k, meta in enumerate(metas):
        i = a + k
        want_binned, want_raw = frame_data(i)
        try:
            frame = reader.frame(i)
            raw = reader.raw_frame(i)
        except Exception as exc:
            errors.append(f"row {i}: {type(exc).__name__}: {exc}")
            continue
        if (meta.stamp, meta.frame_id, meta.proc_ns) != (stamp_for(i), frame_id_for(i), processing_for(i)):
            errors.append(f"row {i}: stamp / id / processing time")
        if meta.raw_count != raw_count_for(i):
            errors.append(f"row {i}: raw count {meta.raw_count!r} != {raw_count_for(i)!r}")
        if not sj.records_equal(meta.saturation, saturation_for(i)):
            errors.append(f"row {i}: saturation record")
        if frame is None or not np.array_equal(frame, want_binned[CROP[0]:CROP[1]]) or frame.dtype != np.uint16:
            errors.append(f"row {i}: frame")
        if keep_raw and (raw is None or not np.array_equal(raw, want_raw)):
            errors.append(f"row {i}: raw frame")
        if not keep_raw and raw is not None:
            errors.append(f"row {i}: raw frame without Keep Spectrogram")
    return errors


def run(frames: int = 300, rate_hz: float = 0.0, keep_raw: bool = True, kill_at: int | None = None,
        kill_jitter_s: float = 0.0, backend: str | None = None, timeout: float = 60.0, seed: int = 1) -> dict:
    """One child recording, one parent reader. Returns the result (``errors`` empty = every row exact)."""
    import random
    session = f"rc{os.getpid():x}{int(time.time()) & 0xFFFF:x}"
    lock = jn.PublicationLock.shared(SPAWN)
    out, go = SPAWN.Queue(), SPAWN.Event()
    spec = {"frames": frames, "keep_raw": keep_raw, "rate_hz": rate_hz, "session": session, "backend": backend}
    proc = SPAWN.Process(target=recorder_main, args=(spec, lock, out, go), daemon=True)
    proc.start()
    result = {"errors": [], "checked": 0, "killed": False}
    reader = None
    try:
        ready = out.get(timeout=timeout)
        if ready["type"] != "ready":
            result["errors"].append(f"child: {ready}")
            return result
        # a reader attaches before the writer starts: a name can go away with its creator
        reader = sj.RecordingReader.attach(ready["manifest"], lock, backend=backend, stale_after=2.0)
        go.set()
        deadline = time.monotonic() + timeout
        done = None
        rng = random.Random(seed)
        kill_row = None if kill_at is None else kill_at + rng.randrange(0, 50)
        checked = 0
        while time.monotonic() < deadline:
            view = reader.poll()
            if view.committed > checked:
                result["errors"] += check_rows(reader, checked, view.committed, keep_raw)
                checked = view.committed
            if kill_row is not None and not result["killed"] and checked >= kill_row:
                if kill_jitter_s:
                    time.sleep(rng.random() * kill_jitter_s)
                proc.kill()
                result["killed"] = True
                result["seen_before_kill"] = checked
                break
            while not out.empty():
                msg = out.get()
                if msg["type"] == "error":
                    result["errors"].append(f"child: {msg['error']}")
                    return result
                if msg["type"] == "done":
                    done = msg
            if done is not None and view.writer == "finished" and checked >= done["published"]:
                break
            if view.writer == "dead":
                break
            time.sleep(0.0005)
        if result["killed"]:
            proc.join(5)
            view = reader.poll(check_writer=True)
            for _ in range(200):                     # the writer's identity is checked, not guessed
                if view.writer == "dead":
                    break
                time.sleep(0.05)
                view = reader.poll(check_writer=True)
            result["writer"] = view.writer
            if view.writer != "dead":
                result["errors"].append(f"killed writer reported {view.writer}")
            if view.committed < checked:
                result["errors"].append(f"committed went back: {checked} -> {view.committed}")
            if view.committed > checked:
                result["errors"] += check_rows(reader, checked, view.committed, keep_raw)
                checked = view.committed
        else:
            if done is None:
                result["errors"].append("the recording did not finish in time")
            else:
                result["done"] = done
                if checked != frames or done["published"] != frames:
                    result["errors"].append(f"{checked} rows read, {done['published']} published, {frames} expected")
        result["checked"] = checked
        return result
    finally:
        if reader is not None:
            reader.reader.block.release()
        if proc.is_alive():
            proc.kill()
        proc.join(5)
        if session:
            sb.sweep_orphans(match=lambda name: f"_{session}_" in name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--rate", type=float, default=0.0, help="frames per second the child records at (0 = flat out)")
    ap.add_argument("--no-raw", action="store_true")
    ap.add_argument("--kill-at", type=int, default=None, help="kill the recorder once this many rows were read")
    ap.add_argument("--backend", default=None)
    args = ap.parse_args(argv)
    # the deadline grows with the recording: 20000 frames at 124 Hz take 161 s on their own
    deadline = 60.0 + (args.frames / args.rate if args.rate > 0 else args.frames / 100.0)
    result = run(args.frames, args.rate, not args.no_raw, args.kill_at, backend=args.backend, timeout=deadline)
    print(json.dumps({k: v for k, v in result.items() if k != "errors"}, default=str, indent=1))
    for error in result["errors"][:20]:
        print("ERROR", error)
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
