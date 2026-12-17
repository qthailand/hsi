"""Read what the operating system says about memory a scan depends on: the memory-lock limit,
swap, page faults and the GPU pool. Everything here only reads; nothing changes a setting.

Used by :mod:`modules.acquisition.frame_store` (lock limit) and the ``Scan memory:`` log line
(counters taken when recording is armed and when it is taken). Every function returns
``None`` (or leaves a key out) for what the platform does not report, and never raises.

Platform notes:
    Linux reports minor/major faults (``getrusage``), swap-in/out pages (``/proc/vmstat``),
    locked memory (``VmLck`` in ``/proc/self/status``), ``RLIMIT_MEMLOCK`` and the swap
    devices (``/proc/swaps``; JetPack sets up ``zram`` swap: compressed, in RAM, but a page
    swapped there still costs time to get back). Windows reports only the total page-fault
    count of the process (``psutil``).
"""
from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)

LINUX = sys.platform.startswith("linux")


def memlock_limit():
    """The soft ``RLIMIT_MEMLOCK`` in bytes, ``None`` when unlimited or not a POSIX limit
    (Windows: locking is bounded by the working set instead)."""
    try:
        import resource
    except ImportError:
        return None
    try:
        soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    except (AttributeError, ValueError, OSError):
        return None
    if soft == resource.RLIM_INFINITY or soft < 0:
        return None
    return int(soft)


def can_lock_beyond_rlimit() -> bool:
    """True when ``RLIMIT_MEMLOCK`` does not bind this process: Linux root, or ``CAP_IPC_LOCK``
    in the effective capabilities (bit 14 of ``CapEff``)."""
    if not LINUX:
        return False
    try:
        import os
        if os.geteuid() == 0:
            return True
    except AttributeError:
        return False
    status = _read("/proc/self/status") or ""
    for line in status.splitlines():
        if line.startswith("CapEff:"):
            try:
                return bool(int(line.split()[1], 16) & (1 << 14))
            except (IndexError, ValueError):
                return False
    return False


def _read(path):
    try:
        with open(path, "r", encoding="ascii", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def swap_info() -> dict:
    """``total``/``used`` swap bytes, ``swappiness`` and ``devices`` (``/proc/swaps`` names; a
    ``zram`` device is compressed RAM). Keys the platform does not report are left out."""
    info = {}
    try:
        import psutil
        swap = psutil.swap_memory()
        info.update(total=int(swap.total), used=int(swap.used))
    except Exception:
        total, free = _meminfo("SwapTotal"), _meminfo("SwapFree")
        if total is not None and free is not None:
            info.update(total=total, used=total - free)
    if LINUX:
        text = _read("/proc/sys/vm/swappiness")
        if text and text.strip().isdigit():
            info["swappiness"] = int(text.strip())
        swaps = _read("/proc/swaps")
        if swaps:
            info["devices"] = [line.split()[0] for line in swaps.splitlines()[1:] if line.strip()]
    return info


def describe_swap(info: dict) -> str:
    """One line for the log: ``swap 4.0 GB (0.1 GB used), swappiness 60, devices zram0..zram5``."""
    if not info:
        return "swap unknown"
    parts = []
    if "total" in info:
        parts.append(f"swap {info['total'] / 1e9:.1f} GB ({info.get('used', 0) / 1e9:.1f} GB used)"
                     if info["total"] else "no swap")
    if "swappiness" in info:
        parts.append(f"swappiness {info['swappiness']}")
    devices = info.get("devices")
    if devices:
        parts.append("devices " + ", ".join(devices[:4]) + (" ..." if len(devices) > 4 else ""))
    return ", ".join(parts) or "swap unknown"


def counters() -> dict:
    """Process and system memory counters now: ``minor_faults``, ``major_faults``,
    ``page_faults`` (Windows total), ``swap_in``/``swap_out`` (pages, system-wide since boot)
    and ``locked_bytes`` (``VmLck``). Absent keys are not reported by the platform."""
    out = {}
    if LINUX:
        try:
            import resource
            usage = resource.getrusage(resource.RUSAGE_SELF)
            out.update(minor_faults=int(usage.ru_minflt), major_faults=int(usage.ru_majflt))
        except Exception:
            pass
        vmstat = _read("/proc/vmstat")
        if vmstat:
            for line in vmstat.splitlines():
                key, _, value = line.partition(" ")
                if key in ("pswpin", "pswpout") and value.strip().isdigit():
                    out["swap_in" if key == "pswpin" else "swap_out"] = int(value)
        status = _read("/proc/self/status")
        if status:
            for line in status.splitlines():
                if line.startswith("VmLck:"):
                    fields = line.split()
                    if len(fields) >= 2 and fields[1].isdigit():
                        out["locked_bytes"] = int(fields[1]) * 1024
    else:
        try:
            import psutil
            out["page_faults"] = int(psutil.Process().memory_info().num_page_faults)
        except Exception:
            pass
    return out


def delta(before: dict, after: dict) -> dict:
    """``after - before`` of the counters both report (``locked_bytes`` is taken as is from
    ``after``: a level, not a count)."""
    out = {}
    for key, value in (after or {}).items():
        if key == "locked_bytes":
            out[key] = value
        elif key in (before or {}):
            out[key] = value - before[key]
    return out


def gpu_memory() -> dict:
    """CuPy's memory pool, when CuPy is already loaded (never imported here): ``pool_used``
    and ``pool_total`` bytes and ``integrated`` (True on Jetson, where the GPU shares the RAM
    the scan is recorded in, so this pool is part of what ``MemAvailable`` no longer has)."""
    cp = sys.modules.get("cupy")
    if cp is None:
        return {}
    try:
        pool = cp.get_default_memory_pool()
        out = {"pool_used": int(pool.used_bytes()), "pool_total": int(pool.total_bytes())}
    except Exception:
        return {}
    try:
        out["integrated"] = bool(cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id).get("integrated"))
    except Exception:
        pass
    return out


def _meminfo(key: str):
    """``/proc/meminfo`` field in bytes (Linux), ``None`` when absent."""
    text = _read("/proc/meminfo") if LINUX else None
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith(key + ":"):
            fields = line.split()
            if len(fields) >= 2 and fields[1].isdigit():
                return int(fields[1]) * 1024
    return None


def available_bytes():
    """Free physical memory (``MemAvailable``) in bytes, RAM only: swap never counts.
    From ``psutil``, else ``/proc/meminfo`` (a Jetson without psutil); ``None`` when unknown."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return _meminfo("MemAvailable")


def total_bytes():
    """Physical memory in bytes (``psutil``, else ``/proc/meminfo``); ``None`` when unknown."""
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:
        return _meminfo("MemTotal")


def rss_bytes():
    """Resident memory of this process in bytes (``psutil``, else ``VmRSS``); ``None`` when unknown."""
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        pass
    for line in (_read("/proc/self/status") or "").splitlines():
        if line.startswith("VmRSS:"):
            fields = line.split()
            if len(fields) >= 2 and fields[1].isdigit():
                return int(fields[1]) * 1024
    return None


def peak_rss_bytes():
    """The process's peak resident memory so far, in bytes: ``VmHWM`` on Linux (since the last
    :func:`reset_peak_rss`), the peak working set on Windows (``psutil``, never reset); ``None``
    when unknown. Catches short peaks that sampling ``rss_bytes`` misses (e.g. inside one call
    on the GUI thread)."""
    for line in (_read("/proc/self/status") or "").splitlines() if LINUX else ():
        if line.startswith("VmHWM:"):
            fields = line.split()
            if len(fields) >= 2 and fields[1].isdigit():
                return int(fields[1]) * 1024
    try:
        import psutil
        info = psutil.Process().memory_info()
        return int(getattr(info, "peak_wset", 0)) or None
    except Exception:
        return None


def reset_peak_rss() -> bool:
    """Start :func:`peak_rss_bytes` again from the current RSS (Linux: ``5`` into
    ``/proc/self/clear_refs``). False where it cannot be reset (Windows: the peak working set is
    the process's lifetime peak)."""
    if not LINUX:
        return False
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def trim_heap() -> bool:
    """Give the C heap's free memory back to the operating system (glibc ``malloc_trim(0)``).

    Many medium arrays allocated and freed one by one (the dynamic recorder's per-frame copies,
    a few MB each) stay in glibc's heap after they are freed, so ``MemAvailable`` stays low
    until the process ends. Called before a scan's memory is planned. Linux/glibc only;
    returns True when memory was released, False otherwise (other platforms: nothing to do).
    """
    if not LINUX:
        return False
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim.argtypes = [ctypes.c_size_t]
        libc.malloc_trim.restype = ctypes.c_int
        return bool(libc.malloc_trim(0))
    except Exception:
        return False
