"""Per-frame cost of recording into fresh arrays (today) vs into memory reserved and touched before the scan.

Shapes as on the Orin at bin 2: binned (1006, 159) uint16, reflectance float32 of it, raw (1024, 1280) uint16.
Each case records FRAMES frames and keeps them all (as a scan does). Prints p50 / p99 / max per frame,
page faults per frame (psutil) and the time to reserve + touch the block before the scan.
"""
import sys, time
import numpy as np, psutil

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 730
proc = psutil.Process()
def faults():
    m = proc.memory_info()
    return getattr(m, "num_page_faults", None) or getattr(proc, "_faults", lambda: 0)()
try:
    import resource
    def faults():  # noqa: F811  (Linux: minor + major)
        r = resource.getrusage(resource.RUSAGE_SELF); return r.ru_minflt + r.ru_majflt
except ImportError:
    pass

src_binned = (np.random.default_rng(0).random((1006, 159)) * 4000).astype(np.uint16)
factors = np.random.default_rng(1).random((1006, 159)).astype(np.float32)
src_raw = (np.random.default_rng(2).random((1024, 1280)) * 4000).astype(np.uint16)

def run(name, step):
    kept, times = [], []
    f0 = faults()
    for i in range(FRAMES):
        t = time.perf_counter_ns(); kept.append(step(i)); times.append((time.perf_counter_ns() - t) / 1e6)
    per = (faults() - f0) / FRAMES
    t = np.array(times)
    print(f"{name:42s} p50 {np.median(t):6.3f}  p99 {np.percentile(t, 99):6.3f}  max {t.max():7.3f} ms"
          f"   page faults/frame {per:7.1f}")
    del kept

def reserve(shape, dtype):
    t = time.perf_counter(); block = np.empty((FRAMES,) + shape, dtype); block.fill(0)
    return block, (time.perf_counter() - t) * 1e3

print(f"{FRAMES} frames ({psutil.virtual_memory().total / 2**30:.0f} GB RAM machine)")
run("binned uint16: new array (today)", lambda i: src_binned.copy())
b, ms = reserve(src_binned.shape, np.uint16)
run(f"binned uint16: into reserved slot", lambda i: np.copyto(b[i], src_binned) or b[i])
print(f"{'':42s} reserve+touch {ms:.0f} ms for {b.nbytes / 2**20:.0f} MB"); del b
run("reflectance float32: new array (today)", lambda i: np.multiply(src_binned, factors, dtype=np.float32))
b, ms = reserve(src_binned.shape, np.float32)
run("reflectance float32: into reserved slot", lambda i: np.multiply(src_binned, factors, out=b[i], dtype=np.float32))
print(f"{'':42s} reserve+touch {ms:.0f} ms for {b.nbytes / 2**20:.0f} MB"); del b
run("raw uint16 (Keep Spectrogram): copy (today)", lambda i: src_raw.copy())
b, ms = reserve(src_raw.shape, np.uint16)
run("raw uint16: into reserved slot", lambda i: np.copyto(b[i], src_raw) or b[i])
print(f"{'':42s} reserve+touch {ms:.0f} ms for {b.nbytes / 2**20:.0f} MB"); del b
b = np.empty((FRAMES,) + src_raw.shape, np.uint16)
run("raw uint16: np.empty block, NOT touched", lambda i: np.copyto(b[i], src_raw) or b[i]); del b
