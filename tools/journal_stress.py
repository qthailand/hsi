#!/usr/bin/env python
"""Journal stress, latency and memory-ordering tool (Phase 2A.3).

One writer process (the acquisition side) creates shared frame and journal blocks and publishes N
frames; one or more readers poll the journal, and *verify every published row, payload and frame*
against a deterministic function of its index. Nothing is compared with a timing: a reader that sees
a row before its data, or a half-written row, fails the comparison, which is exactly what weak
memory ordering (aarch64) would do if the publication protocol did not order the stores.

    python tools/journal_stress.py stress  --count 100000 --readers 2
    python tools/journal_stress.py latency --rate 124 --seconds 60          # a recording's pace
    python tools/journal_stress.py latency --rate 0  --count 200000         # as fast as it goes
    python tools/journal_stress.py litmus  --variant locked --iters 300000  # message-passing litmus

``latency`` reports p50 / p99 / p99.9 / max (microseconds) of: ``stage`` (row + payload write),
``publish`` (lock wait + commit record), ``lock_wait``, and ``visibility`` (a frame's host stamp to
the moment a spinning reader sees it published). Run it on the Orin too: a PC cannot show an ARM
ordering failure, and its numbers are not the Orin's. Exit status 1 when any reader found an error.

The module is also imported by ``tests/test_journal.py`` (the same code, short runs).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import platform
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.acquisition import frame_store as fs          # noqa: E402
from modules.acquisition import journal as jn              # noqa: E402
from modules.acquisition import shared_blocks as sbk       # noqa: E402
from modules.acquisition import shm_backend as sb          # noqa: E402

SPAWN = mp.get_context("spawn")
SCHEMA = jn.JournalSchema()
C = {name: i for i, name in enumerate(SCHEMA.names)}
FRAME_W = 64


# ══════════════════════════════════════════════════════════════
#  What row i must contain (the writer writes it, readers recompute it)
# ══════════════════════════════════════════════════════════════

def expected_matrix(idx) -> np.ndarray:
    """The user columns of rows ``idx`` (a deterministic function of the index; ``None`` as :data:`NONE`)."""
    i = np.asarray(idx, dtype=np.int64)
    m = np.empty((i.size, SCHEMA.nuser), dtype=np.int64)
    m[:, C["camera_ns"]] = i * 8_064_516 + 7
    m[:, C["host_ns"]] = i * 11 + 5
    m[:, C["frame_id"]] = np.where(i % 97 == 0, jn.NONE, i)
    m[:, C["op_ns"]] = (i * 31) % 10007
    m[:, C["proc_ns"]] = np.where(i % 5 == 0, jn.NONE, (i * 17) % 90001)
    m[:, C["flags"]] = i & 7
    m[:, C["rec_slot"]] = i
    m[:, C["raw_slot"]] = np.where(i % 2 == 0, i // 2, jn.NONE)
    m[:, C["rc_clipped"]] = (i * 13) % 1000
    m[:, C["rc_near"]] = (i * 29) % 5000
    m[:, C["rc_level"]] = 4095
    m[:, C["rc_pixels"]] = 640 * 512
    m[:, C["rc_profile"]] = i % 4
    return m


def payload_size(i: int, payload_max: int) -> int:
    return 0 if payload_max <= 0 else ((i * 2654435761) >> 7) % (payload_max + 1)


def expected_payload(i: int, size: int) -> bytes:
    return b"" if size == 0 else ((np.arange(size, dtype=np.int64) * (i % 251 + 1) + i) & 255).astype(np.uint8).tobytes()


def frame_value(i: int) -> int:
    return (i * 3 + 1) & 0xFFFF


def percentiles(samples_ns) -> dict:
    """p50 / p90 / p99 / p99.9 / p99.99 / max (microseconds) of nanosecond samples, with the count
    (a p99.9 from fewer than ~1000 samples is the maximum, not a percentile)."""
    a = np.asarray(samples_ns, dtype=np.float64) / 1e3
    if a.size == 0:
        return {"count": 0}
    q = np.percentile(a, [50, 90, 99, 99.9, 99.99])
    return {"count": int(a.size), "min_us": round(float(a.min()), 2), "p50_us": round(float(q[0]), 2),
            "p90_us": round(float(q[1]), 2), "p99_us": round(float(q[2]), 2), "p99_9_us": round(float(q[3]), 2),
            "p99_99_us": round(float(q[4]), 2), "max_us": round(float(a.max()), 2), "mean_us": round(float(a.mean()), 2)}


# ══════════════════════════════════════════════════════════════
#  Fault injection
# ══════════════════════════════════════════════════════════════

class FaultHook:
    """``journal.hook``: at ``(point, row)`` end the process without any cleanup (``exit``: a kill) or
    stall it (``sleep``: a hung writer that still holds whatever it holds)."""

    def __init__(self, point: str, row: int, action: str = "exit", seconds: float = 0.0):
        self.point, self.row, self.action, self.seconds = point, int(row), action, float(seconds)
        self.fired = False

    def __call__(self, point: str, row: int) -> None:
        if self.fired or point != self.point or row != self.row:
            return
        self.fired = True
        if self.action == "exit":
            os._exit(7)
        time.sleep(self.seconds)


class SlowHook:
    """``journal.hook``: sleep ``seconds`` at each of ``points`` for every row, so a kill at a random
    instant lands there (inside the critical section, or between a row's values and its check)."""

    def __init__(self, points, seconds: float):
        self.points, self.seconds = set(points), float(seconds)

    def __call__(self, point: str, row: int) -> None:
        if point in self.points:
            time.sleep(self.seconds)


def _wait_until(t_ns: int) -> None:
    while True:
        remaining = t_ns - time.perf_counter_ns()
        if remaining <= 0:
            return
        if remaining > 2_000_000:
            time.sleep((remaining - 1_500_000) / 1e9)


# ══════════════════════════════════════════════════════════════
#  Writer process
# ══════════════════════════════════════════════════════════════

def writer_main(spec: dict, lock, out, go) -> None:
    """The acquisition side: create the blocks, announce them, wait for ``go``, publish ``count`` frames."""
    try:
        _writer(spec, lock, out, go)
    except BaseException as exc:                                  # a writer that fails is reported, not silent
        import traceback
        out.put({"type": "error", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})
        raise


def _writer(spec: dict, lock, out, go) -> None:
    count, frame_kb = int(spec["count"]), int(spec.get("frame_kb", 8))
    frame_h = max(1, frame_kb * 1024 // (FRAME_W * 2))
    registry = fs.BlockRegistry()
    allocator = sbk.SharedBlockAllocator(registry=registry, backend=spec.get("backend"), session=spec["session"],
                                         readers=0)
    frames_block = allocator.allocate(count * frame_h * FRAME_W * 2)
    frames_block.touch()
    frames = frames_block.frames(count, (frame_h, FRAME_W), np.uint16)
    capacity = int(spec.get("capacity", count))
    holder_is_dead = None
    watch = spec.get("watch")
    if watch:
        holder_is_dead = lambda: not sb.owner_alive(*watch)                 # noqa: E731
    payload_max = int(spec.get("payload_max", 1500))
    arena = int(spec.get("arena") or max(1 << 20, int(count * (payload_max / 2 + 16) * 1.3)))
    journal = jn.create_journal(allocator, SCHEMA, capacity, arena, lock, lock_timeout=float(spec.get("lock_timeout", 0.05)),
                                holder_is_dead=holder_is_dead, generation=int(spec.get("generation", 1)))
    fault, slow = spec.get("fault"), spec.get("slow")
    if fault:
        journal.hook = FaultHook(**fault)
    elif slow:
        journal.hook = SlowHook(**slow)
    out.put({"type": "ready", "journal": journal.block.handle.encode(), "frames": frames_block.handle.encode(),
             "frame_h": frame_h, "pid": os.getpid(), "stamp": sb.own_stamp()})
    go.wait(120)
    expected = expected_matrix(np.arange(count))
    rate, jitter = float(spec.get("rate_hz", 0)), float(spec.get("jitter", 0.0))
    batch = max(1, int(spec.get("batch", 1)))
    latency = bool(spec.get("latency"))
    rng = random.Random(int(spec.get("seed", 1)))
    stage_ns, publish_ns, wait_ns = [], [], []
    period = int(1e9 / rate) if rate > 0 else 0
    clock = time.perf_counter_ns
    tamper = spec.get("tamper")                         # harness self-test: break the rule on purpose
    t_start = clock()
    t_next = t_start
    for i in range(count):
        if period:
            t_next += int(period * (1 + jitter * (rng.random() * 2 - 1)))
            _wait_until(t_next)
        frame = frames[i]
        late = bool(tamper) and tamper["kind"] == "late_frame" and i % 50 == 25
        if not late:
            frame[:] = frame_value(i)                   # the frame first, as the recorder does
            frame[-1, -1] = (frame_value(i) + 1) & 0xFFFF
        size = payload_size(i, payload_max)
        values = expected[i]
        if latency:
            values = values.copy()
            values[C["host_ns"]] = clock()
        journal.stage(values, expected_payload(i, size))
        stage_ns.append(journal.last_stage_ns)
        if (i + 1) % batch == 0 or i == count - 1:
            journal.publish()
            publish_ns.append(journal.last_publish_ns)
            wait_ns.append(journal.last_lock_wait_ns)
        if late:                                        # the broken order: data after its row was published
            time.sleep(float(tamper.get("delay_s", 0.002)))
            frame[:] = frame_value(i)
            frame[-1, -1] = (frame_value(i) + 1) & 0xFFFF
        elif tamper and tamper["kind"] == "overwrite" and i >= int(tamper.get("lag", 200)) and i % 50 == 0:
            frames[i - int(tamper.get("lag", 200))][:] = 0xBEEF       # a published frame changes afterwards
    while journal.unpublished:                          # a stalled publication: keep trying, as a recorder would
        journal.publish(timeout=1.0)
    journal.seal()
    allocator.unlink_all()                              # the readers are attached: the names are no longer needed
    out.put({"type": "done", "elapsed_s": (clock() - t_start) / 1e9, "staged": journal.staged,
             "published": journal.published, "stalls": journal.stalls, "repairs": journal.repairs,
             "stage": percentiles(stage_ns), "publish": percentiles(publish_ns),
             "lock_wait": percentiles(wait_ns)})
    out.put({"type": "bye"})


# ══════════════════════════════════════════════════════════════
#  Reader
# ══════════════════════════════════════════════════════════════

class ReaderContext:
    """A reader attached to the writer's blocks (attach *before* the writer starts: a name can go away
    with its creator, so a reader that attaches late may find nothing - the ownership protocol's rule)."""

    def __init__(self, ready: dict, lock, spec: dict, stale_after: float):
        registry = fs.BlockRegistry()
        backend = spec.get("backend")
        self.journal_block = sbk.attach_block(sbk.BlockHandle.decode(ready["journal"]), backend, registry)
        self.frames_block = sbk.attach_block(sbk.BlockHandle.decode(ready["frames"]), backend, registry)
        self.count = int(spec["count"])
        self.frame_h = int(ready["frame_h"])
        self.frames = self.frames_block.frames(self.count, (self.frame_h, FRAME_W), np.uint16)
        self.reader = jn.JournalReader(self.journal_block, lock, stale_after=stale_after)
        self.spec = spec


def _verify(ctx: "ReaderContext", a: int, b: int, errors: list, latency: bool) -> None:
    """Compare rows ``[a, b)`` - columns, payloads, frames - with what the writer must have written."""
    reader, frames, spec = ctx.reader, ctx.frames, ctx.spec
    payload_max = int(spec.get("payload_max", 1500))
    try:
        rows = reader.read(a, b, verify=True)
    except jn.JournalCorrupt as exc:
        errors.append(f"rows [{a},{b}): {exc}")
        return
    want = expected_matrix(np.arange(a, b))
    got = rows[:, :SCHEMA.nuser]
    columns = [c for c in range(SCHEMA.nuser) if not (latency and c == C["host_ns"])]
    bad = np.flatnonzero((got[:, columns] != want[:, columns]).any(axis=1))
    for k in bad[:5]:
        errors.append(f"row {a + int(k)} differs from what the writer wrote")
    badset = set(bad.tolist())
    for k in range(b - a):
        i = a + k
        if k in badset:
            continue
        size = payload_size(i, payload_max)
        try:
            payload = reader.payload_of(i)
        except jn.JournalCorrupt as exc:
            errors.append(str(exc))
            continue
        if payload != expected_payload(i, size):
            errors.append(f"row {i}: payload differs")
        frame = frames[i]
        if frame[0, 0] != frame_value(i) or frame[-1, -1] != (frame_value(i) + 1) & 0xFFFF or not (
                frame[:-1] == frame_value(i)).all():
            errors.append(f"row {i}: frame data not there when its row was published")
        if len(errors) > 50:
            return


def read_loop(ctx: "ReaderContext", poll_sleep: float = 0.0, timeout: float = 120.0, on_view=None) -> dict:
    """Poll the journal and verify everything published; returns what was seen and every error found.

    With ``latency`` the loop only polls and stamps (so the visibility figures are the mechanism's, not
    the cost of checking): the rows are verified afterwards, all of them.
    """
    spec, reader = ctx.spec, ctx.reader
    latency = bool(spec.get("latency"))
    errors, visible = [], []
    seen = polls = busy = max_view = 0
    end = time.monotonic() + timeout
    view = None
    while True:
        view = reader.poll()
        polls += 1
        busy += bool(view.busy)
        if view.committed < max_view and not view.recovered:
            errors.append(f"committed went backwards {max_view} -> {view.committed}")
        max_view = max(max_view, view.committed)
        if on_view is not None:
            on_view(view)
        if view.committed > seen:
            t_seen = time.perf_counter_ns()
            a, b = seen, view.committed
            if latency:
                host = reader.read(a, b, verify=False)[:, C["host_ns"]]
                visible.extend((t_seen - host).tolist())
            else:
                _verify(ctx, a, b, errors, False)
            seen = b
        if view.writer != "alive" and seen >= view.committed:
            break
        if len(errors) > 50:
            break
        if time.monotonic() > end:
            errors.append(f"timeout after {timeout}s with {seen} rows")
            break
        if poll_sleep:
            time.sleep(poll_sleep)
    # Audit: everything seen is verified once more at the end. A published row, payload or frame never
    # changes, so this catches what a single look at first sight cannot (data stored after the row, or
    # damage after the first verification); in latency mode it is also the only verification.
    for a in range(0, seen, 4096):
        _verify(ctx, a, min(seen, a + 4096), errors, latency)
    return {"seen": seen, "polls": polls, "busy_polls": busy, "errors": errors[:20], "n_errors": len(errors),
            "writer": view.writer, "state": view.state, "committed": view.committed,
            "recovered": view.recovered, "visibility": percentiles(visible),
            "report": dataclasses.asdict(view.report) if view.report is not None else None}


def reader_process(ready, lock, spec, poll_sleep, timeout, stale_after, attached, go, out) -> None:
    ctx = ReaderContext(ready, lock, spec, stale_after)
    attached.put(os.getpid())
    go.wait(120)
    out.put(read_loop(ctx, poll_sleep, timeout))


def holder_main(lock, out, lifetime: float = 0.2) -> None:
    """A reader that dies inside its critical section: takes the lock, reports who it is, is killed."""
    assert lock.acquire(10)
    out.put(sb.own_stamp())
    time.sleep(lifetime)
    os._exit(3)                                         # the lock is never released


# ══════════════════════════════════════════════════════════════
#  Scenarios
# ══════════════════════════════════════════════════════════════

_SESSIONS = iter(range(1, 10 ** 9))


def run_scenario(count: int = 20000, backend: str | None = None, rate_hz: float = 0.0, jitter: float = 0.0,
                 batch: int = 1, frame_kb: int = 8, payload_max: int = 1500, readers: int = 1,
                 latency: bool = False, fault: dict | None = None, seed: int = 1, poll_sleep: float = 0.0,
                 stale_after: float = 0.5, timeout: float = 120.0, kill_after: float | None = None,
                 watch=None, lock_timeout: float = 0.05, lock=None, join_writer: bool = True,
                 slow: dict | None = None, kill_at_rows: int | None = None, kill_jitter: float = 0.0,
                 tamper: dict | None = None) -> dict:
    """Run one writer and ``readers`` readers (the first runs in this process); returns their findings.

    ``kill_after`` kills the writer after that many seconds; ``kill_at_rows`` when the reader has seen that
    many rows (independent of the machine's speed), ``kill_jitter`` seconds later at most (the reader only
    sees a row right after the writer released the lock: without a delay every kill lands in the same phase). ``tamper`` makes the writer break a rule on purpose
    (``{"kind": "late_frame" | "overwrite"}``): the harness's own positive control.
    """
    lock = lock or jn.PublicationLock.shared()
    spec = {"count": count, "backend": backend, "rate_hz": rate_hz, "jitter": jitter, "batch": batch,
            "frame_kb": frame_kb, "payload_max": payload_max, "latency": latency, "fault": fault, "seed": seed,
            "session": f"j{os.getpid()}x{next(_SESSIONS)}", "watch": watch, "lock_timeout": lock_timeout,
            "slow": slow, "tamper": tamper}
    out, go = SPAWN.Queue(), SPAWN.Event()
    writer = SPAWN.Process(target=writer_main, args=(spec, lock, out, go), daemon=True)
    writer.start()
    ready = out.get(timeout=120)
    assert ready["type"] == "ready", ready.get("trace", ready)
    others, others_out, attached = [], SPAWN.Queue(), SPAWN.Queue()
    for _ in range(readers - 1):
        p = SPAWN.Process(target=reader_process, args=(ready, lock, spec, poll_sleep, timeout, stale_after,
                                                       attached, go, others_out), daemon=True)
        p.start()
        others.append(p)
    ctx = ReaderContext(ready, lock, spec, stale_after)          # every reader is attached before the first frame
    for _ in others:
        attached.get(timeout=120)
    killer = None
    if kill_after is not None:
        killer = threading.Timer(kill_after, writer.kill)
        killer.start()
    on_view, shot = None, []
    if kill_at_rows is not None:
        def on_view(view):                                   # noqa: F811 - the killer rides on the reader's polls
            if not shot and view.committed >= kill_at_rows:
                shot.append(view.committed)
                if kill_jitter > 0:
                    threading.Timer(kill_jitter, writer.kill).start()
                else:
                    writer.kill()
    go.set()
    first = read_loop(ctx, poll_sleep, timeout, on_view=on_view)
    results = [first] + [others_out.get(timeout=timeout) for _ in others]
    summary = {}
    if join_writer:
        try:
            while True:
                message = out.get(timeout=30 if kill_after is None and kill_at_rows is None and not fault else 2)
                if message["type"] == "done":
                    summary = message
                elif message["type"] == "error":
                    summary = {"error": message["error"], "trace": message["trace"]}
                elif message["type"] == "bye":
                    break
        except Exception:
            pass
        writer.join(10)
    if killer is not None:
        killer.cancel()
    for p in others:
        p.join(10)
    sb.sweep_orphans(match=lambda name: f"_{spec['session']}_" in name)     # a killed writer's names (Linux)
    return {"spec": {k: v for k, v in spec.items() if k not in ("session",)}, "writer": summary,
            "readers": results, "writer_exit": writer.exitcode, "ready": ready, "lock": lock,
            "errors": sum(r["n_errors"] for r in results) + ("error" in summary)}


# ══════════════════════════════════════════════════════════════
#  Message-passing litmus (memory ordering)
# ══════════════════════════════════════════════════════════════

LINE = 8                                        # words per 64-byte cache line


def litmus_writer(name_handle, backend, lock, iters, variant, ready, go, out) -> None:
    allocator = sbk.SharedBlockAllocator(registry=fs.BlockRegistry(), backend=backend, session=name_handle, readers=0)
    block = allocator.allocate((iters + 2) * LINE * 8)
    block.touch()
    words = block.frames((iters + 2) * LINE, (), np.int64).reshape(iters + 2, LINE)
    ready.put(block.handle.encode())
    go.wait(60)
    flag = words[0]
    for i in range(1, iters + 1):
        words[i + 1, :] = i                              # the data line first ...
        if variant == "locked":
            lock.acquire(10)
            flag[0] = i                                  # ... then the flag, under the lock (release = barrier)
            lock.release()
        else:
            flag[0] = i                                  # ... then the flag, nothing ordering the two
    allocator.unlink_all()
    out.put({"type": "done"})
    time.sleep(0.5)


def litmus(iters: int = 200000, variant: str = "locked", backend: str | None = None) -> dict:
    """A writer stores a cache line of data, then a flag; a reader that reads the flag and then the
    data must see all of it. ``plain`` has nothing ordering the two stores (x86 gives it for free,
    aarch64 does not); ``locked`` takes the lock around the flag, as the journal does. Returns the
    number of times the reader saw the flag but stale data."""
    lock = jn.PublicationLock.shared()
    ready, go, out = SPAWN.Queue(), SPAWN.Event(), SPAWN.Queue()
    session = f"l{os.getpid()}x{next(_SESSIONS)}"
    proc = SPAWN.Process(target=litmus_writer, args=(session, backend, lock, iters, variant, ready, go, out),
                         daemon=True)
    proc.start()
    handle = sbk.BlockHandle.decode(ready.get(timeout=60))
    block = sbk.attach_block(handle, backend, fs.BlockRegistry())
    words = block.frames((iters + 2) * LINE, (), np.int64).reshape(iters + 2, LINE)
    flag = words[0]
    go.set()
    seen = violations = checked = 0
    first_bad = None
    end = time.monotonic() + 120
    while seen < iters and time.monotonic() < end:
        if variant == "locked":
            lock.acquire(10)
            f = int(flag[0])
            lock.release()
        else:
            f = int(flag[0])
        if f > seen:
            row = words[f + 1]                             # the data of the newest published value
            checked += 1
            if (row != f).any():
                violations += 1
                first_bad = first_bad or {"flag": f, "data": row.tolist()}
            seen = f
    proc.join(10)
    sb.sweep_orphans(match=lambda name: f"_{session}_" in name)
    return {"variant": variant, "iters": iters, "checked": checked, "violations": violations,
            "seen": seen, "writer_exit": proc.exitcode,
            "first_violation": first_bad, "machine": platform.machine()}


# ══════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════

def environment() -> dict:
    return {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "cpus": os.cpu_count(), "backend": os.environ.get("HSI_SHM_BACKEND", "shared_memory")}


def _strip(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in ("lock", "ready")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stress", "latency"):
        p = sub.add_parser(name)
        p.add_argument("--count", type=int, default=100000)
        p.add_argument("--seconds", type=float, default=0, help="with --rate: count = rate * seconds")
        p.add_argument("--rate", type=float, default=0.0, help="frames/s (0 = as fast as possible)")
        p.add_argument("--jitter", type=float, default=0.0)
        p.add_argument("--batch", type=int, default=1, help="rows staged per publication")
        p.add_argument("--frame-kb", type=int, default=8)
        p.add_argument("--payload-max", type=int, default=1500)
        p.add_argument("--readers", type=int, default=1)
        p.add_argument("--backend", default=None, choices=[None, "shared_memory", "mmap"])
        p.add_argument("--poll-sleep", type=float, default=0.0)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--out", default=None, help="write the JSON report here too")
    lit = sub.add_parser("litmus")
    lit.add_argument("--iters", type=int, default=200000)
    lit.add_argument("--variant", choices=["plain", "locked"], default="locked")
    lit.add_argument("--backend", default=None, choices=[None, "shared_memory", "mmap"])
    lit.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "litmus":
        report = {"environment": environment(), "litmus": litmus(args.iters, args.variant, args.backend)}
        lit_result = report["litmus"]               # a writer that died leaves nothing to violate: that is no pass
        failed = ((lit_result["violations"] > 0 and args.variant == "locked")
                  or lit_result["seen"] < args.iters or lit_result["writer_exit"] != 0)
    else:
        count = int(args.rate * args.seconds) if args.seconds and args.rate else args.count
        result = run_scenario(count=count, backend=args.backend, rate_hz=args.rate, jitter=args.jitter,
                              batch=args.batch, frame_kb=args.frame_kb, payload_max=args.payload_max,
                              readers=args.readers, latency=args.cmd == "latency", seed=args.seed,
                              poll_sleep=args.poll_sleep, timeout=max(300.0, count / max(args.rate, 1) * 2))
        report = {"environment": environment(), "result": _strip(result)}
        # a writer killed from outside raises nothing anywhere: every row must have been written and read
        complete = (result["writer_exit"] == 0 and result["writer"].get("published") == count
                    and all(r["seen"] == count for r in result["readers"]))
        failed = result["errors"] > 0 or not complete
        report["result"]["complete"] = complete
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
