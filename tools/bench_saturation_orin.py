# tools/bench_saturation_orin.py
"""Benchmark ไฟล์เดียวสำหรับ Orin + fxo992: scan ทั้งกระบวนการ (CPU / GPU) และวิธีทำ saturation mask A-E

ไม่ต้องต่อกล้องหรือ stage: ใช้โมเดล smile, dark, wavelength และ saturation profile ของกล้องจาก
camera_profiles สร้าง scan สังเคราะห์ชุดเดียว (เส้นไม่อิ่มตัว 40 % / จุดอิ่มตัว 40 แถว 30 % /
อิ่มตัว 25 % ของแถว 20 % / อิ่มตัวทั้งภาพ 10 %) แล้ววัด p50 / p95 / p99 / max เทียบงบ 1 / fps

ส่วนที่ 1  scan ทั้งกระบวนการ รอบ CPU และรอบ GPU เหมือนแอป (SaturationTracker, process_binned,
          crop_keystone_rows, ScanRecorder) จนประกอบ cube แบบ finish_scan แล้วเทียบ cube สองรอบ
          (mask ในส่วนนี้คือของ modules: บรรทัด "module mask" บอกว่าเป็นแบบไหน; รอบ CPU ใช้ mask บน CPU,
          รอบ GPU ให้ modules เลือกเอง (GPU เมื่อผ่านการตรวจเทียบ CPU))
ส่วนที่ 2  วิธีทำ mask A-E โค้ดเต็มอยู่ในไฟล์นี้ (ไม่ใช้ mask ของ modules) วิ่ง scan ชุดเดียวกัน
          ในสภาพเดียวกัน (count -> prep -> mask -> pack) ทุกวิธีต้องตรงกับ A ทุกบิตก่อน
            A  วิธีเดิม (HEAD): bool mask, cv2 dilate + remap                         CPU
            B  levels 0/1/2 + numba ทุก core                                          CPU
            C  B + ข้ามแถว output ที่ไม่มีแหล่ง + ล็อก thread + nogil + buffer ใช้ซ้ำ    CPU
            D  levels บน CuPy (upload raw วัดแยก; ในแอป raw อยู่บน GPU แล้ว)           GPU
            E  C + รวม basic count กับ detect (อ่าน raw รอบเดียว)                      CPU
          และ C ตามจำนวน thread ที่ล็อก แล้วรันวิธี A-E ซ้ำอีกรอบขณะมี process อื่นกิน CPU (--busy)
          ทั้งหมดในคำสั่งเดียว

Usage:
    python tools/bench_saturation_orin.py
    python tools/bench_saturation_orin.py --busy 6                 # รอบมีโหลดใช้ 6 process (ค่าเริ่มต้น 4)
    python tools/bench_saturation_orin.py --busy 0                 # ไม่ต้องรันรอบมีโหลด
    python tools/bench_saturation_orin.py --no-pipeline            # เฉพาะวิธี A-E
    python tools/bench_saturation_orin.py --threads 8 --lines 600
    python tools/bench_saturation_orin.py --prep cpu               # prep ของส่วนที่ 2 บน CPU
    python tools/bench_saturation_orin.py --no-gpu --no-save

Output (โฟลเดอร์ --out, ค่าเริ่มต้น: ที่รัน):
    saturation_bench_<host>_<เวลา>.txt / .json, _cube_cpu.npy / _cube_gpu.npy / _wavelengths.npy
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
import types
from datetime import datetime

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

try:                                             # Windows console: ภาษาไทยไม่พัง
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:                                # noqa: BLE001
    pass

LINES: list = []

#: แบบของเส้นใน scan และสัดส่วน (ตามลำดับ)
SCENARIOS = (("no saturation", 0.4), ("spot 40 rows", 0.3), ("25% rows", 0.2), ("whole frame", 0.1))
FRAME_STAGES = ("count", "prep", "crop", "track", "record", "total")


def say(text: str = "") -> None:
    """พิมพ์และเก็บไว้เขียนลงไฟล์"""
    print(text, flush=True)
    LINES.append(text)


# ── ข้อมูลเครื่อง ─────────────────────────────────────────────────────────

def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        return (out.stdout or out.stderr).strip() or None
    except Exception:                            # noqa: BLE001
        return None


def environment() -> dict:
    import numba
    env = {
        "host": platform.node(), "machine": platform.machine(), "system": platform.platform(),
        "python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__,
        "cpu_count": os.cpu_count(), "numba_threads": numba.config.NUMBA_NUM_THREADS,
        "jetson": _read("/etc/nv_tegra_release"),
        "nvpmodel": _run(["nvpmodel", "-q"]),
        "governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "cpu_max_khz": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"),
    }
    try:
        import cupy as cp
        env["cupy"] = f"{cp.__version__} on {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}"
    except Exception as exc:                     # noqa: BLE001
        env["cupy"] = f"ไม่มี ({type(exc).__name__}: {exc})"[:160]
    return env


# ── สิ่งที่ต้องใช้จาก camera profile ───────────────────────────────────────

def find_profile(path, bin_value):
    if path:
        return os.path.abspath(path)
    hits = sorted(glob.glob(os.path.join(PROJECT_ROOT, "camera_profiles", "*", "*", "smile",
                                         f"smile_model_bin{bin_value}.npz")))
    if not hits:
        raise SystemExit(f"ไม่พบ smile_model_bin{bin_value}.npz ใน camera_profiles: ใส่ --profile")
    genicam = [h for h in hits if os.sep + "genicam" + os.sep in h]
    return os.path.dirname(os.path.dirname((genicam or hits)[0]))


def load_inputs(profile, bin_value, step):
    from modules.smile.calibration import load_calibration
    from modules.spectral_processing import LambdaBinner

    smile = os.path.join(profile, "smile", f"smile_model_bin{bin_value}.npz")
    cal = load_calibration(smile)
    cal.set_backend("cpu")                       # เหมือน SmileRuntime.load
    rows, cols = (int(v) for v in cal.image_shape)

    darks = sorted(glob.glob(os.path.join(profile, "dark", f"dark_b{bin_value}_*.npz")))
    if darks:
        with np.load(darks[0]) as d:
            mean, hot = np.asarray(d["mean"]), np.asarray(d["hot_pixel_map"])
        dark_src = os.path.relpath(darks[0], PROJECT_ROOT)
    else:
        rng = np.random.default_rng(1)
        mean = rng.integers(50, 150, (rows, cols)).astype(np.uint16)
        hot = (rng.random((rows, cols)) < 5e-4).astype(np.uint8)
        dark_src = "สังเคราะห์ (ไม่พบไฟล์ dark)"

    wl = os.path.join(profile, "wavelength", f"wavelength_bin{bin_value}.json")
    if os.path.exists(wl):
        with open(wl, encoding="utf-8") as fh:
            fit = json.load(fh)
        m, c = float(fit["m"]), float(fit["c"])
    else:
        m, c = 800.0 / cols, 900.0
    binner = LambdaBinner(m=m, c=c, step=step).fit(cols)
    info = {"profile": os.path.relpath(profile, PROJECT_ROOT), "smile": os.path.relpath(smile, PROJECT_ROOT),
            "shape": [rows, cols], "interp": str(cal.interp),
            "keystone": bool(getattr(cal, "has_keystone", False)), "dark": dark_src,
            "hot_pixels": int(np.count_nonzero(hot)), "bands": int(len(binner.iL)), "step_nm": step}
    return cal, (mean, hot), binner, info


def dark_processor(dark):
    """DarkProcessor ใหม่ต่อรอบ (ไม่ให้สองรอบใช้ cache ร่วมกัน)"""
    from modules.dark import DarkProcessor
    proc = DarkProcessor()
    proc.set_dark_reference(*dark)
    proc.set_dark_enabled(True)
    return proc


def find_level(profile, bin_value, dark_mean):
    """``(level, ที่มา)``: saturation profile ที่ verified ของ bin นี้ ถ้าไม่มีเดาจากสเกลของ dark"""
    for path in sorted(glob.glob(os.path.join(profile, "saturation", f"saturation_*_bin{bin_value}.json"))):
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        if data.get("status") == "verified" and data.get("level"):
            return int(data["level"]), f"saturation profile {os.path.basename(path)} (verified)"
    if int(dark_mean.max()) > 4095:
        return 65520, "เดา: raw สเกล 16 บิต (ไม่พบ saturation profile ที่ verified) - ใส่ --level ถ้ารู้ค่าจริง"
    return 4095, "เดา: raw สเกล 12 บิต (ไม่พบ saturation profile ที่ verified) - ใส่ --level ถ้ารู้ค่าจริง"


def frames_for(kind, mean, level, count=4, seed=0):
    """เฟรม raw สังเคราะห์ uint16: dark + สัญญาณ (ไม่เกิน ~70 % ของ level) + ส่วนที่อิ่มตัวตาม kind"""
    rng = np.random.default_rng(seed)
    rows, cols = mean.shape
    out = []
    for _ in range(count):
        signal = rng.integers(0, int(0.7 * level), (rows, cols))
        raw = np.clip(mean.astype(np.int64) + signal, 0, level).astype(np.uint16)
        if kind == "spot 40 rows":
            r0 = int(rng.integers(rows // 4, rows // 2))
            c0, c1 = int(cols * 0.1), int(cols * 0.9)
            raw[r0:r0 + 40, c0:c1] = np.where(rng.random((40, c1 - c0)) < 0.9, level, int(0.985 * level))
        elif kind == "25% rows":
            r0 = int(rng.integers(0, rows - rows // 4))
            raw[r0:r0 + rows // 4] = level
        elif kind == "whole frame":
            raw[:] = level
        out.append(raw)
    return out


def scan_plan(lines):
    """แบบของแต่ละเส้นใน scan ตามสัดส่วนของ :data:`SCENARIOS`"""
    plan = []
    for kind, share in SCENARIOS:
        plan += [kind] * int(round(share * lines))
    return (plan + [SCENARIOS[-1][0]] * lines)[:lines]


# ── สถิติ ─────────────────────────────────────────────────────────────────

def stats(ms, period_ms=None):
    a = np.asarray(ms, dtype=float)
    out = {"n": int(a.size), "p50": float(np.median(a)), "p95": float(np.percentile(a, 95)),
           "p99": float(np.percentile(a, 99)), "max": float(a.max()), "mean": float(a.mean())}
    if period_ms:
        out["over_budget"] = float(np.mean(a > period_ms))
    return out


def row(name, s, period_ms=None):
    over = f"  เกินงบ {100 * s['over_budget']:5.1f} %" if period_ms and "over_budget" in s else ""
    return (f"  {name:<14} p50 {s['p50']:7.2f}  p95 {s['p95']:7.2f}  p99 {s['p99']:7.2f}  "
            f"max {s['max']:7.2f} ms{over}")


def busy_worker(stop):
    """กิน CPU เต็มหนึ่ง core: array เล็กที่อยู่ใน cache (แย่ง core ไม่ใช่ memory bandwidth)"""
    a = np.random.default_rng().random(2048)
    while not stop.is_set():
        for _ in range(200):
            a = np.sqrt(a * a + 1.0) - 0.5


def same_saturation(a, b):
    names = ("clipped_mask", "near_saturation_mask", "affected_fraction", "near_affected_fraction")
    return (all(np.array_equal(getattr(a, k), getattr(b, k)) for k in names)
            and a.raw_clipped_fraction == b.raw_clipped_fraction and a.raw_near_fraction == b.raw_near_fraction)


# ── หนึ่งรอบ: scan ทั้งชุดจนเป็น cube ───────────────────────────────────────

def run_scan(requested, args, cal, dark, binner, level, level_src, pool, plan, period):
    """scan หนึ่งชุดด้วย backend ``requested`` แบบ worker + finish_scan; คืน dict ผล (รวม cube)"""
    from modules.acquisition.engine import crop_keystone_rows, keystone_row_margin
    from modules.acquisition.recorder import ScanRecorder
    from modules.acquisition.saturation_tracking import SaturationTracker
    from modules.cube_io.core import create_pushbroom_cube_from_corrected
    from modules.preprocessing import PreprocessingRuntime
    from modules.saturation_mask import LevelEvidence, scan_clipped_map, scan_summary

    proc = dark_processor(dark)
    runtime = PreprocessingRuntime(requested)
    backend = types.SimpleNamespace(info=types.SimpleNamespace(bit_depth=16, image_format="Mono16"),
                                    current_bin=args.bin, gain=1.0)
    evidence = LevelEvidence(level, "measured", level_src, provenance=level_src, profile_id="bench",
                             profile_status="verified")
    tracker = SaturationTracker(backend, shared_preprocessing=True, enabled=True,
                                level_source=lambda _b, _d: evidence)
    propagator = getattr(tracker, "_propagator", None)
    if requested == "cpu" and propagator is not None and hasattr(propagator, "device"):
        propagator.device = "cpu"
    rows = int(cal.image_shape[0])
    margin = keystone_row_margin(cal, rows)
    first = {}

    # ── ครั้งแรก: JIT / โหลด cache / เริ่ม GPU + self-test ──
    t0 = time.perf_counter()
    tracker.warm_up()
    first["warm_up (count + mask)"] = (time.perf_counter() - t0) * 1e3
    raw = pool["spot 40 rows"][0]
    t0 = time.perf_counter()
    counts = tracker.count(raw)
    runtime.process_binned(raw, proc, binner, calibration=cal, inverted=args.inverted)
    first["prep first frame"] = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    tracker.track(raw, runtime.last_prepared, binner, margin, counts=counts)
    first["track first frame"] = (time.perf_counter() - t0) * 1e3
    result = {"requested": requested, "backend": runtime.backend_name,
              "fallback_reason": runtime.fallback_reason, "first_call_ms": first}
    if propagator is not None and hasattr(propagator, "on_gpu"):
        result["mask_device"] = "gpu" if propagator.on_gpu else "cpu"
        result["mask_gpu_reason"] = propagator.gpu_reason

    # อุ่นเครื่องนอกการวัด: ทุกแบบของเฟรม
    for kind, _ in SCENARIOS:
        for raw in pool[kind]:
            counts = tracker.count(raw)
            runtime.process_binned(raw, proc, binner, calibration=cal, inverted=args.inverted)
            tracker.track(raw, runtime.last_prepared, binner, margin, counts=counts)

    # ── scan: ทีละเฟรมแบบ worker ──
    recorder = ScanRecorder()
    recorder.set_recording(True)
    tracker.start_scan() if hasattr(tracker, "start_scan") else None
    times = {k: [] for k in FRAME_STAGES}
    kinds = []
    seen = {kind: 0 for kind, _ in SCENARIOS}
    for kind in plan:
        raw = pool[kind][seen[kind] % len(pool[kind])]
        seen[kind] += 1
        t0 = time.perf_counter()
        raw_count = tracker.count(raw)
        t1 = time.perf_counter()
        emit, _corrected, _grabbed = runtime.process_binned(raw, proc, binner, calibration=cal,
                                                             inverted=args.inverted)
        prepared = runtime.last_prepared
        t2 = time.perf_counter()
        emit = crop_keystone_rows(emit, cal)
        t3 = time.perf_counter()
        saturation = tracker.track(raw, prepared, binner, margin, counts=raw_count)
        t4 = time.perf_counter()
        recorded = recorder.offer(emit, raw, False, None, saturation=saturation, raw_count=raw_count)
        t5 = time.perf_counter()
        tracker.note_frame((t5 - t0) * 1e3, bool(recorded))
        for k, a, b in (("count", t0, t1), ("prep", t1, t2), ("crop", t2, t3), ("track", t3, t4),
                        ("record", t4, t5), ("total", t0, t5)):
            times[k].append((b - a) * 1e3)
        kinds.append(kind)

    # ── finish_scan: ประกอบ cube ──
    t0 = time.perf_counter()
    images = recorder.take_frames()
    records = recorder.take_saturation()
    t1 = time.perf_counter()
    cube = create_pushbroom_cube_from_corrected(images)
    t2 = time.perf_counter()
    mask, unchecked = scan_clipped_map(records, int(images[0].shape[0]))
    summary = scan_summary(records)
    t3 = time.perf_counter()

    kinds = np.asarray(kinds)
    result["frames"] = {k: stats(v, period if k == "total" else None) for k, v in times.items()}
    result["by_kind"] = {}
    for kind, _ in SCENARIOS:
        sel = kinds == kind
        if sel.any():
            result["by_kind"][kind] = {k: stats(np.asarray(times[k])[sel], period if k == "total" else None)
                                       for k in ("track", "total")}
    result["reconstruction_ms"] = {"take": (t1 - t0) * 1e3, "cube": (t2 - t1) * 1e3, "map": (t3 - t2) * 1e3,
                                   "all": (t3 - t0) * 1e3}
    result["cube_shape"] = list(cube.shape)
    result["cube_dtype"] = str(cube.dtype)
    result["cube_mb"] = cube.nbytes / 1e6
    result["clipped_lines"] = int(mask.any(axis=1).sum())
    result["clipped_pixels"] = int(mask.sum())
    result["unchecked_lines"] = int(unchecked)
    result["summary"] = summary if isinstance(summary, (dict, str)) else str(summary)
    result["_cube"], result["_mask"] = cube, mask
    return result


def report_run(r, period, lines):
    label = r["backend"] + ("" if r["backend"] == r["requested"] else f"  (ขอ {r['requested']})")
    say("")
    say(f"══ รอบ {r['run']}: preprocess บน {label} " + "═" * max(0, 50 - len(label)))
    if r["fallback_reason"]:
        say(f"  fallback: {r['fallback_reason']}")
    if r.get("mask_device"):
        why = f" ({r['mask_gpu_reason']})" if r.get("mask_gpu_reason") else ""
        say(f"  mask ของ modules รันบน {r['mask_device'].upper()}{why}")
    say("  ครั้งแรก (ถ้านาน = เฟรมแรกกระตุก):  " + "   ".join(f"{k} {v:.1f} ms" for k, v in r["first_call_ms"].items()))
    say(f"  ต่อเฟรม ({lines} เส้น, งบ {period:.2f} ms)")
    for k in FRAME_STAGES:
        say(row(k, r["frames"][k], period if k == "total" else None))
    say("  แยกตามแบบของเส้น (track = mask + pack)")
    for kind, s in r["by_kind"].items():
        say(f"  {kind:<14} track p99 {s['track']['p99']:6.2f} max {s['track']['max']:6.2f} | "
            f"total p50 {s['total']['p50']:6.2f} p99 {s['total']['p99']:6.2f} max {s['total']['max']:6.2f} ms"
            f"  เกินงบ {100 * s['total']['over_budget']:5.1f} %")
    rc = r["reconstruction_ms"]
    say(f"  reconstruction: take {rc['take']:.1f} + cube {rc['cube']:.1f} + clipped map {rc['map']:.1f} "
        f"= {rc['all']:.1f} ms")
    say(f"  cube {tuple(r['cube_shape'])} (slit, scan, band) {r['cube_dtype']} {r['cube_mb']:.1f} MB; "
        f"clipped {r['clipped_lines']} เส้น {r['clipped_pixels']:,} px; ไม่ได้ตรวจ {r['unchecked_lines']} เส้น")


# ══════════════════════════════════════════════════════════════════════════
#  ส่วนที่ 2: วิธีทำ saturation mask A-E (โค้ดเต็มอยู่ในไฟล์นี้ ไม่ใช้ mask ของ modules)
# ══════════════════════════════════════════════════════════════════════════
#
# ทุกวิธีรับสิ่งเดียวกัน: raw (host uint16), level, counts จาก basic count, ค่าตั้งของเฟรม
# (hot table ของ dark reference, smile/keystone map, inverted) และ binner แล้วคืน MaskOut
# ในรูปเดียวกับ FrameSaturation (bands ของเส้นที่ตัดแถว keystone แล้ว) ทุกวิธีต้องตรงกับ A ทุกบิต
#
#   A  วิธีเดิม (HEAD ก่อนแก้): bool mask แยก near / clipped, hot repair, cv2 dilate + remap, bin numba
#   B  levels uint8 (0/1/2) รอบเดียว + numba ทุก core (ตัวที่ใส่ใน modules ใน working tree)
#   C  B + ข้ามแถว output ที่ไม่มีแหล่งอิ่มตัว + ล็อกจำนวน thread + nogil + buffer ใช้ซ้ำ
#   D  levels บน GPU (CuPy): upload raw, detect / hot / remap / bin เป็น CUDA kernel, ดาวน์โหลดผล
#   E  C + รวม basic count กับ detect เป็น kernel เดียว (อ่าน raw รอบเดียว; count ไม่ต้องรันแยก)

import numba                                     # noqa: E402
from numba import njit, prange                   # noqa: E402

NEAR_RATIO = 0.98
TAPS = {"linear": (2, 0), "cubic": (4, 1), "lanczos": (8, 3)}
_TAB = 32
METHODS = ("A", "B", "C", "D", "E")
METHOD_NAMES = {"A": "เดิม cv2 (reference)", "B": "levels numba", "C": "levels numba + skip + lock",
                "D": "levels CuPy (GPU)", "E": "C + count รวม detect"}


class MaskOut:
    """ผลของหนึ่งเฟรม: (rows - crop, bands) แบบ FrameSaturation"""

    __slots__ = ("clip_any", "near_any", "clip_frac", "near_frac", "n_clip", "n_near")

    def __init__(self, clip_any, near_any, clip_frac, near_frac, n_clip, n_near):
        self.clip_any, self.near_any, self.clip_frac, self.near_frac = clip_any, near_any, clip_frac, near_frac
        self.n_clip, self.n_near = int(n_clip), int(n_near)

    def same_as(self, other) -> bool:
        return (self.n_clip == other.n_clip and self.n_near == other.n_near
                and all(np.array_equal(getattr(self, k), getattr(other, k))
                        for k in ("clip_any", "near_any", "clip_frac", "near_frac")))


class Geometry:
    """map ของ smile/keystone ในรูป fixed-point ที่ intensity pipeline ใช้ (prepare_maps) - สร้างครั้งเดียว"""

    def __init__(self, cal, inverted):
        from modules.preprocessing.maps import prepare_maps
        self.interp = str(cal.interp)
        if self.interp not in TAPS:
            raise SystemExit(f"benchmark รองรับ linear / cubic / lanczos เท่านั้น (โมเดลเป็น {self.interp})")
        self.shape = tuple(int(v) for v in cal.image_shape)
        h, w = self.shape
        _x, _y, fixed, fractions, _flag = prepare_maps(cal, bool(inverted))
        self.x0 = np.ascontiguousarray(fixed[..., 0], dtype=np.int32)
        self.y0 = np.ascontiguousarray(fixed[..., 1], dtype=np.int32)
        fractions = np.zeros(self.shape, np.uint16) if fractions is None else np.asarray(fractions)
        fx = np.asarray(fractions & (_TAB - 1))
        fy = np.asarray((fractions >> 5) & (_TAB - 1))
        self.moves_x = np.ascontiguousarray(fx != 0)
        self.moves_y = np.ascontiguousarray(fy != 0)
        self.taps, self.origin = TAPS[self.interp]
        support = tap_support(self.interp)
        base_only = np.zeros(self.taps, dtype=bool)
        base_only[self.origin] = True
        if not (np.array_equal(support[0], base_only) and support[1:].all()):
            raise SystemExit(f"tap table ของ {self.interp} ไม่อยู่ในรูป dilation: benchmark นี้ไม่รองรับ")
        # A: base map ใน padded image (HEAD GeometryMask)
        pad = self.taps + 1
        self.pad = pad
        xy = np.stack([self.x0 + pad, self.y0 + pad], axis=-1)
        limit = np.iinfo(np.int16)
        self.base_map = np.clip(xy, limit.min, limit.max).astype(np.int16)
        self.any_y = bool(self.moves_y.any())
        # C / E: ช่วงแถวต้นทางที่แต่ละแถว output อ่านได้ (ว่าง = lo > hi)
        lo = np.where(self.moves_y, self.y0 - self.origin, self.y0).min(axis=1)
        hi = np.where(self.moves_y, self.y0 - self.origin + self.taps - 1, self.y0).max(axis=1)
        lo, hi = np.clip(lo, 0, h - 1), np.clip(hi, -1, h - 1)
        empty = (hi < 0) | (lo > h - 1)
        self.row_lo = np.ascontiguousarray(np.where(empty, 1, lo), dtype=np.int32)
        self.row_hi = np.ascontiguousarray(np.where(empty, 0, hi), dtype=np.int32)


def tap_weights(interp):
    """น้ำหนัก 1-D ของ OpenCV (32 fraction x taps) วัดจาก cv2.remap บน impulse (เหมือน HEAD)"""
    import cv2
    flags = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}
    taps, origin = TAPS[interp]
    x = (origin + np.arange(_TAB, dtype=np.float32) / _TAB).reshape(1, _TAB)
    y = np.zeros_like(x)
    return np.stack([cv2.remap(np.eye(taps, dtype=np.float32)[k:k + 1], x, y, flags[interp],
                               borderMode=cv2.BORDER_CONSTANT)[0] for k in range(taps)], axis=1)


def tap_support(interp):
    return tap_weights(interp) != 0


def _crop(a, crop):
    top, bottom = crop
    return a if top + bottom <= 0 else a[top:a.shape[0] - bottom]


def _empty_out(rows, bands, crop, n_clip=0, n_near=0):
    shape = (rows - crop[0] - crop[1], bands)
    z = np.zeros(shape, np.bool_)
    f = np.zeros(shape, np.float32)
    return MaskOut(z, z, f, f, n_clip, n_near)


# ── A: วิธีเดิม (HEAD) ──────────────────────────────────────────────────────

@njit(parallel=True, cache=True)
def _a_bin_any_count(mask, il, ir, width):
    rows, cols = mask.shape
    n_bins = il.shape[0]
    hit = np.zeros((rows, n_bins), dtype=np.bool_)
    fraction = np.zeros((rows, n_bins), dtype=np.float32)
    for r in prange(rows):
        if mask[r].max() == 0:
            continue
        for k in range(n_bins):
            count = 0
            for j in range(il[k], ir[k]):
                count += mask[r, j]
            if count:
                hit[r, k] = True
                fraction[r, k] = count / width[k]
    return hit, fraction


class MethodA:
    def __init__(self, geo, binner):
        self.geo = geo
        self.il = np.ascontiguousarray(binner.iL, dtype=np.int32)
        self.ir = np.ascontiguousarray(binner.iR, dtype=np.int32)
        self.w = np.ascontiguousarray(binner.w, dtype=np.int32)

    def _hot(self, mask, hot, enabled):
        out = np.array(mask, dtype=bool, copy=True)
        coords = getattr(hot, "_hot_coords", None) if hot is not None else None
        if not enabled or coords is None or len(coords) == 0:
            return out
        neighbours = np.asarray(mask, dtype=bool)[hot._hot_ys, hot._hot_xs] & hot._hot_valid
        out[coords[:, 0], coords[:, 1]] = neighbours.any(axis=1)
        return out

    def _geometry(self, mask):
        import cv2
        g = self.geo
        if not mask.any():
            return np.zeros(g.shape, dtype=bool)
        h, w = g.shape
        pad, taps, origin = g.pad, g.taps, g.origin
        padded = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.uint8)
        padded[pad:pad + h, pad:pad + w] = mask

        def read(image):
            return cv2.remap(image, g.base_map, None, cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)

        def dilate(kw, kh):
            return cv2.dilate(padded, np.ones((kh, kw), np.uint8),
                              anchor=(origin if kw > 1 else 0, origin if kh > 1 else 0),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0)

        out = np.where(g.moves_x, read(dilate(taps, 1)), read(padded))
        if g.any_y:
            both = read(dilate(taps, taps))
            column = read(dilate(1, taps))
            out = np.where(g.moves_y, np.where(g.moves_x, both, column), out)
        return out

    def frame(self, raw, level, counts, hot, enabled, crop):
        rows = raw.shape[0]
        n_clip, n_near = counts
        if n_near == 0:
            return _empty_out(rows, self.il.shape[0], crop)
        near = raw >= NEAR_RATIO * level
        clipped = near if n_clip == n_near else raw >= level
        near_c = self._geometry(self._hot(near, hot, enabled))
        if clipped is near:
            clip_c = near_c
        elif n_clip > 0:
            clip_c = self._geometry(self._hot(clipped, hot, enabled))
        else:
            clip_c = np.zeros(near_c.shape, dtype=bool)
        near_any, near_frac = _a_bin_any_count(np.ascontiguousarray(near_c.view(np.uint8)), self.il, self.ir, self.w)
        if clip_c is near_c:
            clip_any, clip_frac = near_any, near_frac
        else:
            clip_any, clip_frac = _a_bin_any_count(np.ascontiguousarray(clip_c.view(np.uint8)), self.il, self.ir,
                                                   self.w)
        return MaskOut(_crop(clip_any, crop), _crop(near_any, crop), _crop(clip_frac, crop),
                       _crop(near_frac, crop), n_clip, n_near)


# ── B: levels + numba ทุก core (ตัวใน working tree) ────────────────────────

@njit(cache=True)
def _b_detect_row(row, threshold, level, out):
    n_near = 0
    n_clip = 0
    for c in range(row.shape[0]):
        v = row[c]
        if v >= threshold:
            n_near += 1
            if v >= level:
                n_clip += 1
                out[c] = 2
            else:
                out[c] = 1
        else:
            out[c] = 0
    return n_clip, n_near


@njit(parallel=True, cache=True)
def _b_detect(raw, threshold, level):
    rows, cols = raw.shape
    levels = np.empty((rows, cols), dtype=np.uint8)
    row_any = np.zeros(rows, dtype=np.bool_)
    near_rows = np.zeros(rows, dtype=np.int64)
    clip_rows = np.zeros(rows, dtype=np.int64)
    for r in prange(rows):
        counted = _b_detect_row(raw[r], threshold, level, levels[r])
        clip_rows[r] = counted[0]
        near_rows[r] = counted[1]
        row_any[r] = counted[1] > 0
    return levels, row_any, clip_rows.sum(), near_rows.sum()


@njit(cache=True, nogil=True)
def _remap_row(levels, row_any, x0, y0, moves_x, moves_y, taps, origin, out):
    rows, cols = levels.shape
    found = False
    for c in range(out.shape[0]):
        bx = x0[c]
        by = y0[c]
        sx0, nx = bx, 1
        if moves_x[c]:
            sx0, nx = bx - origin, taps
        sy0, ny = by, 1
        if moves_y[c]:
            sy0, ny = by - origin, taps
        best = 0
        for j in range(ny):
            sy = sy0 + j
            if sy < 0 or sy >= rows or not row_any[sy]:
                continue
            for k in range(nx):
                sx = sx0 + k
                if 0 <= sx < cols:
                    v = levels[sy, sx]
                    if v > best:
                        best = v
        out[c] = best
        if best:
            found = True
    return found


@njit(parallel=True, cache=True)
def _b_remap(levels, row_any, x0, y0, moves_x, moves_y, taps, origin):
    rows, cols = x0.shape
    out = np.zeros((rows, cols), dtype=np.uint8)
    out_any = np.zeros(rows, dtype=np.bool_)
    for r in prange(rows):
        out_any[r] = _remap_row(levels, row_any, x0[r], y0[r], moves_x[r], moves_y[r], taps, origin, out[r])
    return out, out_any


@njit(cache=True, nogil=True)
def _bin_row(row, il, ir, width, near_hit, near_fraction, clip_hit, clip_fraction):
    for k in range(il.shape[0]):
        n_near = 0
        n_clip = 0
        for j in range(il[k], ir[k]):
            v = row[j]
            if v:
                n_near += 1
                if v == 2:
                    n_clip += 1
        if n_near:
            near_hit[k] = True
            near_fraction[k] = n_near / width[k]
            if n_clip:
                clip_hit[k] = True
                clip_fraction[k] = n_clip / width[k]


@njit(parallel=True, cache=True)
def _b_bin(levels, row_any, il, ir, width):
    rows = levels.shape[0]
    n_bins = il.shape[0]
    near_hit = np.zeros((rows, n_bins), dtype=np.bool_)
    near_fraction = np.zeros((rows, n_bins), dtype=np.float32)
    clip_hit = np.zeros((rows, n_bins), dtype=np.bool_)
    clip_fraction = np.zeros((rows, n_bins), dtype=np.float32)
    for r in prange(rows):
        if row_any[r]:
            _bin_row(levels[r], il, ir, width, near_hit[r], near_fraction[r], clip_hit[r], clip_fraction[r])
    return near_hit, near_fraction, clip_hit, clip_fraction


def _hot_levels(levels, row_any, hot, enabled):
    """hot repair บน levels (in place): hot pixel = level สูงสุดของเพื่อนบ้านที่ valid (อ่านก่อนแก้)"""
    coords = getattr(hot, "_hot_coords", None) if hot is not None else None
    if not enabled or coords is None or len(coords) == 0:
        return
    neighbours = np.where(hot._hot_valid, levels[hot._hot_ys, hot._hot_xs], 0)
    values = (neighbours.max(axis=1) if neighbours.shape[1] else np.zeros(len(coords))).astype(np.uint8)
    levels[coords[:, 0], coords[:, 1]] = values
    row_any[coords[values > 0, 0]] = True


class MethodB(MethodA):
    def frame(self, raw, level, counts, hot, enabled, crop):
        rows = raw.shape[0]
        if counts[1] == 0:
            return _empty_out(rows, self.il.shape[0], crop)
        g = self.geo
        levels, row_any, n_clip, n_near = _b_detect(raw, NEAR_RATIO * level, level)
        _hot_levels(levels, row_any, hot, enabled)
        out, out_any = _b_remap(levels, row_any, g.x0, g.y0, g.moves_x, g.moves_y, g.taps, g.origin)
        near_any, near_frac, clip_any, clip_frac = _b_bin(out, out_any, self.il, self.ir, self.w)
        return MaskOut(_crop(clip_any, crop), _crop(near_any, crop), _crop(clip_frac, crop),
                       _crop(near_frac, crop), n_clip, n_near)


# ── C: B + ข้ามแถวที่ไม่มีแหล่ง + ล็อก thread + nogil + buffer ใช้ซ้ำ ─────────

@njit(parallel=True, cache=True, nogil=True)
def _c_detect(raw, threshold, level, levels, row_any, near_rows, clip_rows):
    rows = raw.shape[0]
    for r in prange(rows):
        counted = _b_detect_row(raw[r], threshold, level, levels[r])
        clip_rows[r] = counted[0]
        near_rows[r] = counted[1]
        row_any[r] = counted[1] > 0
    return clip_rows.sum(), near_rows.sum()


@njit(parallel=True, cache=True, nogil=True)
def _c_remap(levels, row_any, x0, y0, moves_x, moves_y, taps, origin, row_lo, row_hi, cum, out, out_any):
    rows = x0.shape[0]
    cum[0] = 0
    for r in range(levels.shape[0]):             # แถวต้นทางที่มีค่า สะสม
        cum[r + 1] = cum[r] + (1 if row_any[r] else 0)
    for r in prange(rows):
        lo = row_lo[r]
        hi = row_hi[r]
        if hi < lo or cum[hi + 1] - cum[lo] == 0:
            out[r, :] = 0
            out_any[r] = False
            continue
        out_any[r] = _remap_row(levels, row_any, x0[r], y0[r], moves_x[r], moves_y[r], taps, origin, out[r])


@njit(parallel=True, cache=True, nogil=True)
def _c_bin(levels, row_any, il, ir, width, near_hit, near_fraction, clip_hit, clip_fraction):
    rows = levels.shape[0]
    for r in prange(rows):
        near_hit[r, :] = False
        near_fraction[r, :] = 0
        clip_hit[r, :] = False
        clip_fraction[r, :] = 0
        if row_any[r]:
            _bin_row(levels[r], il, ir, width, near_hit[r], near_fraction[r], clip_hit[r], clip_fraction[r])


@njit(parallel=True, cache=True, nogil=True)
def _e_fused(raw, threshold, level, levels, row_any, near_rows, clip_rows):
    """E: basic count + levels ในการอ่าน raw รอบเดียว"""
    rows = raw.shape[0]
    for r in prange(rows):
        counted = _b_detect_row(raw[r], threshold, level, levels[r])
        clip_rows[r] = counted[0]
        near_rows[r] = counted[1]
        row_any[r] = counted[1] > 0
    return clip_rows.sum(), near_rows.sum()


class _Threads:
    def __init__(self, n):
        self.n = max(1, min(int(n), numba.config.NUMBA_NUM_THREADS))

    def __enter__(self):
        self.previous = numba.get_num_threads()
        numba.set_num_threads(self.n)

    def __exit__(self, *exc):
        numba.set_num_threads(self.previous)


class MethodC(MethodA):
    fused = False

    def __init__(self, geo, binner, threads):
        super().__init__(geo, binner)
        self.threads = int(threads)
        h, w = geo.shape
        n = self.il.shape[0]
        self.levels = np.empty((h, w), np.uint8)
        self.row_any = np.zeros(h, np.bool_)
        self.near_rows = np.zeros(h, np.int64)
        self.clip_rows = np.zeros(h, np.int64)
        self.cum = np.zeros(h + 1, np.int64)
        self.out = np.zeros((h, w), np.uint8)
        self.out_any = np.zeros(h, np.bool_)
        self.bins = (np.zeros((h, n), np.bool_), np.zeros((h, n), np.float32),
                     np.zeros((h, n), np.bool_), np.zeros((h, n), np.float32))

    def frame(self, raw, level, counts, hot, enabled, crop):
        rows = raw.shape[0]
        if counts is not None and counts[1] == 0:
            return _empty_out(rows, self.il.shape[0], crop)
        g = self.geo
        with _Threads(self.threads):
            kernel = _e_fused if self.fused else _c_detect
            n_clip, n_near = kernel(raw, NEAR_RATIO * level, level, self.levels, self.row_any,
                                    self.near_rows, self.clip_rows)
            if n_near == 0:
                return _empty_out(rows, self.il.shape[0], crop, n_clip, n_near)
            _hot_levels(self.levels, self.row_any, hot, enabled)
            _c_remap(self.levels, self.row_any, g.x0, g.y0, g.moves_x, g.moves_y, g.taps, g.origin,
                     g.row_lo, g.row_hi, self.cum, self.out, self.out_any)
            near_hit, near_frac, clip_hit, clip_frac = self.bins
            _c_bin(self.out, self.out_any, self.il, self.ir, self.w, near_hit, near_frac, clip_hit, clip_frac)
        # ผลออกไปจาก method (record เก็บต่อ) จึง copy ส่วนที่ตัดแถวแล้ว
        return MaskOut(_crop(clip_hit, crop).copy(), _crop(near_hit, crop).copy(), _crop(clip_frac, crop).copy(),
                       _crop(near_frac, crop).copy(), n_clip, n_near)


class MethodE(MethodC):
    """C ที่ count กับ detect เป็น kernel เดียว: เรียกโดยไม่มี counts (count ไม่ต้องรันแยก)"""
    fused = True

    def count_and_mask(self, raw, level, hot, enabled, crop):
        out = self.frame(raw, level, None, hot, enabled, crop)
        return (out.n_clip, out.n_near), out


# ── D: levels บน GPU (CuPy) ────────────────────────────────────────────────

_CUDA_SRC = r'''
extern "C" __global__ void remap_levels(const unsigned char* lv, const int* x0, const int* y0,
        const bool* mx, const bool* my, int rows, int cols, int taps, int origin, unsigned char* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= rows * cols) return;
    int bx = x0[i], by = y0[i];
    int sx0 = bx, nx = 1, sy0 = by, ny = 1;
    if (mx[i]) { sx0 = bx - origin; nx = taps; }
    if (my[i]) { sy0 = by - origin; ny = taps; }
    unsigned char best = 0;
    for (int j = 0; j < ny; j++) {
        int sy = sy0 + j;
        if (sy < 0 || sy >= rows) continue;
        for (int k = 0; k < nx; k++) {
            int sx = sx0 + k;
            if (sx < 0 || sx >= cols) continue;
            unsigned char v = lv[sy * cols + sx];
            if (v > best) best = v;
        }
    }
    out[i] = best;
}
extern "C" __global__ void bin_levels(const unsigned char* lv, const int* il, const int* ir, const int* w,
        int cols, int nb, int top, int out_rows, bool* nh, float* nf, bool* ch, float* cf) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= out_rows * nb) return;
    int r = i / nb + top, k = i % nb;
    const unsigned char* row = lv + (size_t)r * cols;
    int nn = 0, nc = 0;
    for (int j = il[k]; j < ir[k]; j++) {
        unsigned char v = row[j];
        if (v) { nn++; if (v == 2) nc++; }
    }
    nh[i] = nn > 0;
    nf[i] = nn ? (float)((double)nn / (double)w[k]) : 0.0f;
    ch[i] = nc > 0;
    cf[i] = nc ? (float)((double)nc / (double)w[k]) : 0.0f;
}
'''


class MethodD(MethodA):
    """raw ขึ้น GPU แล้วทำทุกขั้นบน GPU; ในแอป raw อยู่บน GPU อยู่แล้ว (CuPy backend) - upload วัดแยก"""

    def __init__(self, geo, binner):
        super().__init__(geo, binner)
        import cupy as cp
        self.cp = cp
        module = cp.RawModule(code=_CUDA_SRC)
        self.k_remap = module.get_function("remap_levels")
        self.k_bin = module.get_function("bin_levels")
        self.k_detect = cp.ElementwiseKernel("T x, float64 t, float64 L", "uint8 y",
                                             "y = x >= L ? 2 : (x >= t ? 1 : 0)", "sat_levels")
        self.d_x0, self.d_y0 = cp.asarray(geo.x0), cp.asarray(geo.y0)
        self.d_mx, self.d_my = cp.asarray(geo.moves_x), cp.asarray(geo.moves_y)
        self.d_il, self.d_ir, self.d_w = cp.asarray(self.il), cp.asarray(self.ir), cp.asarray(self.w)
        h, w = geo.shape
        self.d_out = cp.empty((h, w), cp.uint8)
        self._hot_key = None
        self.upload_ms = 0.0

    def _hot_tables(self, hot):
        key = id(hot)
        if key != self._hot_key:
            cp = self.cp
            self._hot = (cp.asarray(hot._hot_coords[:, 0]), cp.asarray(hot._hot_coords[:, 1]),
                         cp.asarray(hot._hot_ys), cp.asarray(hot._hot_xs), cp.asarray(hot._hot_valid))
            self._hot_key = key
        return self._hot

    def frame(self, raw, level, counts, hot, enabled, crop):
        cp = self.cp
        rows, cols = raw.shape
        self.upload_ms = 0.0
        n_clip, n_near = counts
        if n_near == 0:
            return _empty_out(rows, self.il.shape[0], crop)
        t0 = time.perf_counter()
        d_raw = cp.asarray(raw)
        cp.cuda.Stream.null.synchronize()
        self.upload_ms = (time.perf_counter() - t0) * 1e3
        levels = self.k_detect(d_raw, float(NEAR_RATIO * level), float(level))
        coords = getattr(hot, "_hot_coords", None) if hot is not None else None
        if enabled and coords is not None and len(coords):
            cy, cx, ys, xs, valid = self._hot_tables(hot)
            values = cp.where(valid, levels[ys, xs], 0).max(axis=1).astype(cp.uint8)
            levels[cy, cx] = values
        g = self.geo
        n = rows * cols
        self.k_remap(((n + 255) // 256,), (256,),
                     (levels, self.d_x0, self.d_y0, self.d_mx, self.d_my, np.int32(rows), np.int32(cols),
                      np.int32(g.taps), np.int32(g.origin), self.d_out))
        top, bottom = crop
        out_rows = rows - top - bottom
        nb = self.il.shape[0]
        nh, ch = cp.empty((out_rows, nb), cp.bool_), cp.empty((out_rows, nb), cp.bool_)
        nf, cf = cp.empty((out_rows, nb), cp.float32), cp.empty((out_rows, nb), cp.float32)
        m = out_rows * nb
        self.k_bin(((m + 255) // 256,), (256,),
                   (self.d_out, self.d_il, self.d_ir, self.d_w, np.int32(cols), np.int32(nb), np.int32(top),
                    np.int32(out_rows), nh, nf, ch, cf))
        return MaskOut(ch.get(), nh.get(), cf.get(), nf.get(), n_clip, n_near)


# ── วัดทุกวิธีในสภาพเดียวกัน ────────────────────────────────────────────────

METHOD_STAGES = ("count", "prep", "mask", "pack", "total")


def build_methods(geo, binner, threads, want_gpu):
    methods = {"A": MethodA(geo, binner), "B": MethodB(geo, binner), "C": MethodC(geo, binner, threads),
               "E": MethodE(geo, binner, threads)}
    skipped = {}
    if want_gpu:
        try:
            methods["D"] = MethodD(geo, binner)
        except Exception as exc:                 # noqa: BLE001
            skipped["D"] = f"{type(exc).__name__}: {exc}"[:160]
    else:
        skipped["D"] = "ปิดด้วย --no-gpu"
    return {k: methods[k] for k in METHODS if k in methods}, skipped


def run_methods(args, cal, dark, binner, level, pool, plan, period, crop):
    """ทุกวิธีวิ่ง scan ชุดเดียวกัน: count -> prep (backend --prep) -> mask ของวิธีนั้น -> pack"""
    from modules.preprocessing import PreprocessingRuntime
    from modules.saturation_mask import FrameSaturation, RawCounter, SaturationRecord

    geo = Geometry(cal, args.inverted)
    methods, skipped = build_methods(geo, binner, args.threads, not args.no_gpu)
    counter = RawCounter()
    counter.warm_up()
    proc = dark_processor(dark)
    runtime = PreprocessingRuntime(args.prep)
    runtime.process_binned(pool["spot 40 rows"][0], proc, binner, calibration=cal, inverted=args.inverted)
    out = {"prep_backend": runtime.backend_name, "threads_C_E": args.threads, "skipped": skipped,
           "equal_to_A": {}, "first_call_ms": {}, "frames": {}, "by_kind": {}, "upload_ms": None}
    rows = geo.shape[0]
    size = float(geo.shape[0] * geo.shape[1])

    def settings(raw):
        runtime.process_binned(raw, proc, binner, calibration=cal, inverted=args.inverted)
        p = runtime.last_prepared
        return p.hot, p.enabled

    # ── ครั้งแรก (JIT / โหลด cache / คอมไพล์ CUDA) ──
    raw = pool["spot 40 rows"][0]
    hot, enabled = settings(raw)
    counts = counter.count(raw, level)
    for key, m in methods.items():
        t0 = time.perf_counter()
        m.frame(raw, level, counts, hot, enabled, crop)
        out["first_call_ms"][key] = (time.perf_counter() - t0) * 1e3

    # ── ตรงกับ A ทุกบิตไหม (ทุกแบบของเส้น ทุกเฟรมใน pool) ──
    for key in methods:
        out["equal_to_A"][key] = True
    for kind, _ in SCENARIOS:
        for raw in pool[kind]:
            hot, enabled = settings(raw)
            counts = counter.count(raw, level)
            ref = methods["A"].frame(raw, level, counts, hot, enabled, crop)
            for key, m in methods.items():
                if key == "A":
                    continue
                got = m.frame(raw, level, counts, hot, enabled, crop)
                if not got.same_as(ref):
                    out["equal_to_A"][key] = False

    # ── scan เดียวกันทุกวิธี ──
    for key, m in methods.items():
        times = {k: [] for k in METHOD_STAGES}
        uploads, kinds = [], []
        seen = {kind: 0 for kind, _ in SCENARIOS}
        for kind, _ in SCENARIOS:
            raw = pool[kind][0]
            hot, enabled = settings(raw)
            m.frame(raw, level, counter.count(raw, level), hot, enabled, crop)
        for kind in plan:
            raw = pool[kind][seen[kind] % len(pool[kind])]
            seen[kind] += 1
            t0 = time.perf_counter()
            counts = None if key == "E" else counter.count(raw, level)
            t1 = time.perf_counter()
            runtime.process_binned(raw, proc, binner, calibration=cal, inverted=args.inverted)
            p = runtime.last_prepared
            t2 = time.perf_counter()
            if key == "E":
                counts, res = m.count_and_mask(raw, level, p.hot, p.enabled, crop)
            else:
                res = m.frame(raw, level, counts, p.hot, p.enabled, crop)
            t3 = time.perf_counter()
            fs = FrameSaturation(res.clip_any, res.near_any, res.clip_frac, res.near_frac,
                                 res.n_clip / size, res.n_near / size, level, NEAR_RATIO)
            SaturationRecord.from_frame(fs, binner.w)
            t4 = time.perf_counter()
            for k, a, b in (("count", t0, t1), ("prep", t1, t2), ("mask", t2, t3), ("pack", t3, t4),
                            ("total", t0, t4)):
                times[k].append((b - a) * 1e3)
            if key == "D":
                uploads.append(m.upload_ms)
            kinds.append(kind)
        out["frames"][key] = {k: stats(v, period if k == "total" else None) for k, v in times.items()}
        kinds = np.asarray(kinds)
        out["by_kind"][key] = {}
        for kind, _ in SCENARIOS:
            sel = kinds == kind
            if sel.any():
                out["by_kind"][key][kind] = {k: stats(np.asarray(times[k])[sel], period if k == "total" else None)
                                             for k in ("mask", "total")}
        if key == "D" and uploads:
            busy = [u for u in uploads if u > 0]
            out["upload_ms"] = stats(busy) if busy else None
    out["_methods"], out["_settings"], out["_counter"] = methods, settings, counter
    return out


def report_methods(r, period, lines, title):
    say("")
    say("═" * 78)
    say(f"{title}: วิธีทำ mask A-E ใน scan ชุดเดียวกัน ({lines} เส้น), prep บน {r['prep_backend']}, "
        f"C/E ล็อก {r['threads_C_E']} thread")
    say("═" * 78)
    for key, why in r["skipped"].items():
        say(f"  {key} ข้าม: {why}")
    say("  ตรงกับ A ทุกบิต:  " + "   ".join(
        f"{k} {'ตรง' if ok else 'ไม่ตรง !!'}" for k, ok in r["equal_to_A"].items() if k != "A"))
    say("  ครั้งแรก (ms):    " + "   ".join(f"{k} {v:.1f}" for k, v in r["first_call_ms"].items()))
    say("")
    say("  mask ต่อเฟรม แยกตามแบบของเส้น: p50 / p99 / max (ms)")
    header = "  " + f"{'วิธี':<30}" + "".join(f"{kind:>21}" for kind, _ in SCENARIOS)
    say(header)
    for key, kinds in r["by_kind"].items():
        cells = "".join(f"{kinds[k]['mask']['p50']:6.2f}/{kinds[k]['mask']['p99']:6.2f}/{kinds[k]['mask']['max']:6.2f}"
                        .rjust(21) for k, _ in SCENARIOS if k in kinds)
        say(f"  {key} {METHOD_NAMES[key]:<28}{cells}")
    if r.get("upload_ms"):
        u = r["upload_ms"]
        say(f"  (D รวม upload raw ขึ้น GPU p50 {u['p50']:.2f} / p99 {u['p99']:.2f} ms - ในแอป raw อยู่บน GPU แล้ว)")
    say("")
    say(f"  ทั้งเฟรม (count + prep + mask + pack) เทียบงบ {period:.2f} ms  (count / prep = p50)")
    for key, s in r["frames"].items():
        t = s["total"]
        say(f"  {key} {METHOD_NAMES[key]:<28} count {s['count']['p50']:5.2f}  prep {s['prep']['p50']:5.2f}  "
            f"pack p99 {s['pack']['p99']:5.2f}  total p50 {t['p50']:6.2f}  p99 {t['p99']:6.2f}  max {t['max']:6.2f}  เกินงบ {100 * t['over_budget']:5.1f} %")


def sweep_threads(r, args, binner, level, pool, crop):
    """mask ของ C ตามจำนวน thread (เส้นแบบ spot 40 rows) ไว้เลือกค่าที่ล็อก"""
    m = r["_methods"].get("C")
    if m is None:
        return {}
    settings, counter = r["_settings"], r["_counter"]
    frames = pool["spot 40 rows"]
    hot, enabled = settings(frames[0])
    counts = [counter.count(f, level) for f in frames]
    result = {}
    say("")
    say("  C ตามจำนวน thread ที่ล็อก (เส้นแบบ spot 40 rows)")
    limit = numba.config.NUMBA_NUM_THREADS
    saved = m.threads
    try:
        for threads in sorted({1, 2, 4, 6, 8, 12, limit} & set(range(1, limit + 1))):
            m.threads = threads
            for f, c in zip(frames, counts):
                m.frame(f, level, c, hot, enabled, crop)
            ms = []
            for i in range(300):
                t0 = time.perf_counter()
                m.frame(frames[i % len(frames)], level, counts[i % len(frames)], hot, enabled, crop)
                ms.append((time.perf_counter() - t0) * 1e3)
            s = stats(ms)
            result[threads] = s
            say(f"  {threads:>4} thread  p50 {s['p50']:6.2f}  p99 {s['p99']:6.2f}  max {s['max']:6.2f} ms")
    finally:
        m.threads = saved
    return result


# ── main ──────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Benchmark scan pipeline (CPU/GPU) และวิธีทำ saturation mask A-E")
    ap.add_argument("--lines", type=int, default=240, help="จำนวนเส้นของ scan ต่อรอบ (ค่าเริ่มต้น 240)")
    ap.add_argument("--fps", type=float, default=121.6, help="อัตราเฟรมกล้อง ใช้คิดงบเวลา (ค่าเริ่มต้น 121.6)")
    ap.add_argument("--profile", help="โฟลเดอร์ camera profile (ค่าเริ่มต้น: หาเองใน camera_profiles)")
    ap.add_argument("--bin", type=int, default=2, help="hardware bin ของโมเดล (ค่าเริ่มต้น 2)")
    ap.add_argument("--level", type=int, default=None,
                    help="ค่าที่พิกเซล clipped อ่านได้ (ค่าเริ่มต้น: จาก saturation profile ถ้าไม่มีเดาจาก dark)")
    ap.add_argument("--step", type=float, default=5.0, help="ความกว้าง band (nm) ของ binner (ค่าเริ่มต้น 5)")
    ap.add_argument("--gpu", default="cupy_cuda", choices=("cupy_cuda", "opencv_cuda"),
                    help="backend ของรอบ GPU ในส่วนที่ 1 (ค่าเริ่มต้น cupy_cuda)")
    ap.add_argument("--prep", default="auto", choices=("auto", "cpu", "cupy_cuda", "opencv_cuda"),
                    help="backend ของ prep ในส่วนที่ 2 (ค่าเริ่มต้น auto แบบในแอป)")
    ap.add_argument("--threads", type=int, default=4, help="จำนวน thread ที่ C / E ล็อก (ค่าเริ่มต้น 4)")
    ap.add_argument("--inverted", type=int, default=1, help="raw_inverted (ค่าเริ่มต้น 1 ตาม config)")
    ap.add_argument("--busy", type=int, default=4,
                    help="จำนวน process ที่กิน CPU ในรอบมีโหลดของวิธี A-E (ค่าเริ่มต้น 4; 0 = ไม่ต้องรันรอบนี้)")
    ap.add_argument("--no-pipeline", action="store_true", help="ข้ามส่วนที่ 1 (scan CPU/GPU จนได้ cube)")
    ap.add_argument("--no-methods", action="store_true", help="ข้ามส่วนที่ 2 (วิธี A-E)")
    ap.add_argument("--no-gpu", action="store_true", help="ไม่ใช้ GPU เลย (ข้ามรอบ GPU และวิธี D)")
    ap.add_argument("--no-sweep", action="store_true", help="ไม่ต้องวัด C ตามจำนวน thread")
    ap.add_argument("--no-save", action="store_true", help="ไม่ต้องเขียนไฟล์ cube (.npy)")
    ap.add_argument("--out", default=".", help="โฟลเดอร์เก็บผล (ค่าเริ่มต้น: ที่รัน)")
    args = ap.parse_args()
    args.inverted = bool(args.inverted)
    period = 1000.0 / args.fps

    from modules.acquisition.engine import keystone_row_margin

    env = environment()
    profile = find_profile(args.profile, args.bin)
    cal, dark, binner, inputs = load_inputs(profile, args.bin, args.step)
    if args.level is not None:
        level, level_src = int(args.level), "--level"
    else:
        level, level_src = find_level(profile, args.bin, dark[0])
    inputs["level"], inputs["level_source"] = level, level_src
    margin = tuple(int(v) for v in keystone_row_margin(cal, inputs["shape"][0]))
    stamp = datetime.now()

    say(f"Scan pipeline + saturation mask methods benchmark  {stamp:%Y-%m-%d %H:%M:%S}")
    say("=" * 78)
    for k in ("host", "machine", "system", "python", "numpy", "numba", "cpu_count", "numba_threads",
              "jetson", "nvpmodel", "governor", "cpu_max_khz", "cupy"):
        if env.get(k):
            say(f"  {k:<14} {str(env[k]).splitlines()[0]}")
    say(f"  {'profile':<14} {inputs['profile']}  ({inputs['shape'][0]}x{inputs['shape'][1]}, "
        f"{inputs['interp']}, keystone {inputs['keystone']}, {inputs['bands']} bands)")
    say(f"  {'dark':<14} {inputs['dark']}  hot {inputs['hot_pixels']} px")
    say(f"  {'level':<14} {level}  ({level_src})")
    say(f"  {'orientation':<14} inverted {args.inverted}  keystone row crop {margin}")
    say(f"  {'scan':<14} {args.lines} เส้นต่อรอบ: " + ", ".join(f"{k} {int(100 * s)} %" for k, s in SCENARIOS))
    say(f"  {'budget':<14} {period:.2f} ms ต่อเฟรม ที่ {args.fps:g} fps")
    from modules.saturation_mask import SaturationPropagator
    if hasattr(SaturationPropagator, "_cpu_levels"):
        code, text = "C / D", "แบบ C บน CPU และ D บน GPU (เลือกเองเมื่อ GPU ผ่านการตรวจ)"
    elif hasattr(SaturationPropagator, "_frame_levels"):
        code, text = "B", "แบบ B (fast path รุ่นก่อน)"
    else:
        code, text = "A", "แบบ A (HEAD)"
    inputs["module_mask_code"] = code
    say(f"  {'module mask':<14} ส่วนที่ 1 ใช้ mask ของ modules = {text}")

    pool = {kind: frames_for(kind, dark[0], level, 4, seed=i + 1) for i, (kind, _) in enumerate(SCENARIOS)}
    plan = scan_plan(args.lines)

    if not args.no_methods and args.busy > 0:
        say(f"  {'busy':<14} รอบมีโหลด: {args.busy} process กิน CPU ระหว่างวัดวิธี A-E อีกรอบ")

    stop = mp.Event()
    workers = []
    result = {"env": env, "inputs": inputs, "args": vars(args), "budget_ms": period, "runs": []}
    runs = []
    method_runs = []                             # (ชื่อรอบ, ผล)
    try:
        # ── ส่วนที่ 1: scan CPU / GPU จนได้ cube ──
        if not args.no_pipeline:
            say("")
            say("═" * 78)
            say("ส่วนที่ 1: scan ทั้งกระบวนการจนได้ cube (worker + finish_scan, mask ของ modules)")
            say("═" * 78)
            backends = [("CPU", "cpu")] + ([] if args.no_gpu else [("GPU", args.gpu)])
            for name, requested in backends:
                r = run_scan(requested, args, cal, dark, binner, level, level_src, pool, plan, period)
                r["run"] = name
                if name == "GPU" and r["backend"] == "cpu":
                    say("")
                    say(f"══ รอบ GPU: ข้าม - ไม่มี GPU backend ใช้ได้ ({r['fallback_reason'] or 'ไม่มี CUDA'}) ══")
                    result["runs"].append({"run": "GPU", "skipped": r["fallback_reason"] or "no GPU backend"})
                    continue
                report_run(r, period, args.lines)
                runs.append(r)
                result["runs"].append({k: v for k, v in r.items() if not k.startswith("_")})
            if len(runs) == 2:
                a, b = runs[0]["_cube"], runs[1]["_cube"]
                say("")
                if a.shape != b.shape:
                    say(f"cube CPU {a.shape} กับ GPU {b.shape} ขนาดไม่เท่ากัน !!")
                    result["cube_compare"] = {"same_shape": False}
                else:
                    diff = np.abs(a.astype(np.int64) - b.astype(np.int64))
                    masks_equal = bool(np.array_equal(runs[0]["_mask"], runs[1]["_mask"]))
                    result["cube_compare"] = {"same_shape": True, "identical": bool(not diff.any()),
                                              "max_abs_diff": int(diff.max()),
                                              "pixels_differ": int(np.count_nonzero(diff)),
                                              "clipped_map_equal": masks_equal}
                    say(f"cube CPU เทียบ GPU: {'ตรงกันทุกค่า' if not diff.any() else 'ต่างกัน'}"
                        f"  (ต่างสูงสุด {int(diff.max())} counts ใน {int(np.count_nonzero(diff)):,} ค่า;"
                        f" ระบบยอมให้ GPU ต่างจาก CPU ได้ 1 count), clipped map "
                        f"{'ตรงกัน' if masks_equal else 'ไม่ตรง !!'}")

        # ── ส่วนที่ 2: วิธี A-E ──
        if not args.no_methods:
            methods = run_methods(args, cal, dark, binner, level, pool, plan, period, margin)
            report_methods(methods, period, args.lines, "ส่วนที่ 2 (ปกติ)")
            if not args.no_sweep:
                methods["sweep_C"] = sweep_threads(methods, args, binner, level, pool, margin)
            method_runs.append(("ปกติ", methods))
            result["methods"] = {k: v for k, v in methods.items() if not k.startswith("_")}

            # ── ส่วนที่ 3: วิธี A-E อีกรอบ ขณะมี process อื่นกิน CPU ──
            if args.busy > 0:
                workers = [mp.Process(target=busy_worker, args=(stop,), daemon=True) for _ in range(args.busy)]
                for w in workers:
                    w.start()
                time.sleep(0.5)                  # ให้ process โหลดเริ่มวิ่งก่อน
                loaded = run_methods(args, cal, dark, binner, level, pool, plan, period, margin)
                label = f"มีโหลด {args.busy} process"
                report_methods(loaded, period, args.lines, f"ส่วนที่ 3 ({label})")
                if not args.no_sweep:
                    loaded["sweep_C"] = sweep_threads(loaded, args, binner, level, pool, margin)
                method_runs.append((label, loaded))
                result["methods_loaded"] = {k: v for k, v in loaded.items() if not k.startswith("_")}
    finally:
        stop.set()
        for w in workers:
            w.join(timeout=2)
            if w.is_alive():
                w.terminate()

    # ── สรุป ──
    say("")
    say(f"สรุป (total ต่อเฟรม เทียบงบ {period:.2f} ms; ยังไม่รวมเวลาอ่านกล้อง)")
    say("  เกณฑ์: ผ่าน = p99 < 70 % ของงบ, เสี่ยง = 70-100 %, ไม่ผ่าน = เกินงบ")
    verdicts = {}

    def verdict(p99):
        return "ผ่าน" if p99 < 0.7 * period else "เสี่ยง" if p99 < period else "ไม่ผ่าน"

    for r in runs:
        s = r["frames"]["total"]
        verdicts[f"pipeline {r['run']}"] = v = verdict(s["p99"])
        say(f"  ส่วนที่ 1 {r['run']} ({r['backend']:<9}) total p99 {s['p99']:6.2f} ms "
            f"({100 * s['p99'] / period:5.1f} %)  cube {r['reconstruction_ms']['all']:.0f} ms  -> {v}")
    for label, m in method_runs:
        for key, s in m["frames"].items():
            t = s["total"]
            ok = m["equal_to_A"].get(key, True)
            verdicts[f"method {key} ({label})"] = v = verdict(t["p99"]) if ok else "ผลไม่ตรง A"
            say(f"  {key} {METHOD_NAMES[key]:<28} {label:<16} mask p99 {max(k['mask']['p99'] for k in m['by_kind'][key].values()):6.2f}"
                f"  total p99 {t['p99']:6.2f} ms ({100 * t['p99'] / period:5.1f} %)  -> {v}")
    result["verdict"] = verdicts

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"saturation_bench_{env['host'] or 'host'}_{stamp:%Y%m%d_%H%M%S}")
    saved = []
    if not args.no_save and runs:
        for r in runs:
            path = f"{stem}_cube_{r['run'].lower()}.npy"
            np.save(path, r["_cube"])
            saved.append(path)
        np.save(f"{stem}_wavelengths.npy", np.asarray(binner.lambda_out))
        saved.append(f"{stem}_wavelengths.npy")
    result["saved"] = saved
    with open(stem + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, default=str)
    print(f"\nบันทึกผล: {stem}.txt / .json" + (f" และ cube {len(saved) - 1} ไฟล์" if saved else ""))


if __name__ == "__main__":
    main()
