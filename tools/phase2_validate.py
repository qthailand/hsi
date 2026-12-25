#!/usr/bin/env python
"""One command for the whole Phase 2 validation (Phase 2B.5 validation infrastructure).

    python tools/phase2_validate.py                  # everything (about 1.5-2.5 h with a camera)
    python tools/phase2_validate.py --record RUN     # manual results of a finished run (--item ID --result ... --note ...)
    python tools/phase2_validate.py --quick          # short durations: checks the runner and the obvious (~30 min)
    python tools/phase2_validate.py --list           # the checks, and why any would not run here
    python tools/phase2_validate.py --only suite.*   # ids or groups (globs, repeatable)

The profile is chosen by itself: ``production`` on a Jetson, ``development`` elsewhere (the same checks and durations;
only a production run can close section 8.1), ``quick`` with ``--quick``. Every run records a hash of the source files
and, when the working tree is modified, the diff. A permanent validation tool of the project.

It only *runs* what exists: the test files (one ``pytest`` process each, so the known Qt crash at interpreter exit of
several files together cannot happen) and the tools under ``tools/``. It detects the platform, Python, camera, CUDA,
shared-memory backend and free RAM, runs each check in its own process with a timeout, kills what a check leaves
behind, puts ``config/`` and ``camera_profiles/`` back as they were, and writes to ``validation_runs/<time>_<commit>/``:

    summary.md      verdict, every check, section 8.1 / 8.2 coverage, known issues, A/B and memory tables
    results.json    the same, machine readable, with the git commit and the environment
    benchmark.csv   one row per benchmark scan            latency.csv   publication / display / journal latency
    logs/, junit/, reports/                                the raw output of every check

Status of a check: PASS, FAIL, SKIP (does not apply here) or BLOCKED (applies, but something is missing: camera, CUDA,
SDK, memory, a file). SKIP and BLOCKED are never counted as PASS.

Exit code: 0 everything passed; 1 a new failure; 3 no new failure, but something is SKIP, BLOCKED or a known failure;
130 interrupted. Section 8.1 (Pending Orin Validation) can only be closed by a run on a Jetson.

It never moves a stage: every scan is a *free* scan (``config/scan.json`` says ``free`` while the tools run and is put
back afterwards). ``--allow-stage-motion`` adds ``tools/hardware_smoke.py``, which does turn the stage.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import fnmatch
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "validation_runs"
DOC = ROOT / "docs" / "phase2_architecture.md"
GUARDED = ("config", "camera_profiles")
PASS, FAIL, SKIP, BLOCKED = "PASS", "FAIL", "SKIP", "BLOCKED"
#: absolute acceptance: every camera scan reaches this share of the frame rate the camera is configured for
THROUGHPUT_MIN = 0.98
IS_WINDOWS = os.name == "nt"
#: vendor / optional libraries: a test or tool that only fails for want of one is BLOCKED, not FAIL
SDKS = ("cupy", "harvesters", "genicam", "libximc", "ximea", "pyPOACamera", "poa", "h5py", "psutil", "pytest", "cv2",
        "PyQt5", "numba")

#: failures that exist at the baseline and were accepted (docs 8.1.7): reported as FAIL (known), never as PASS.
#: A failure is "known" only for the same test, on the platform where it was seen, failing in the test itself with the
#: same exception message. Any other failure or error in the same file makes the file a new failure.
KNOWN_FAILURES = {
    "tests/test_app_smoke.py::test_every_registered_module_opens_inside_the_shell": (False,
        "Left contains 2 more items, first extra item: 'Focus Map (bar target)'"),
    "tests/test_smile_runtime.py::test_integration_source_order_and_syntax": (True, "charmap"),       # Windows only
    "tests/test_module_contract.py::test_static_rules[radiometric]": (False,
        """assert not ["R2: imports ['acquisition'] but __requires__ does not list them"]"""),
}

PHASE_2A = ["shm_backend", "shared_blocks", "block_ownership", "frame_store", "scan_journal", "journal"]
PHASE_2B = ["deferred_log", "diagnostics", "process_prereqs", "ipc_messages", "acquisition_process", "acquisition_proxy", "blob_outbox", "display_ring",
            "display_process", "camera_process", "recording_process", "recording_parity"]
REGRESSION = ["acquisition", "app_smoke", "basic_saturation_detection", "calibration_provenance", "camera_backends",
              "camera_profile", "correction_status", "crash_guards", "dark_light_leak", "dark_temperature",
              "display_mailbox", "frame_exchange", "line_rate", "live_view_saturation", "module_contract",
              "package_regression", "phase2_validate", "radiometric_auto", "raw_frames", "saturation_measurement",
              "saturation_profile_engine", "saturation_tracking", "scan_header_metadata", "scan_memory_controller",
              "scan_window", "smile_runtime", "spectral_resolution", "stage_device", "stage_failures", "stage_free",
              "wavelength_per_bin", "wavelength_range", "zero_copy"]
SHARED_ENV_FILES = ["frame_store", "raw_frames", "scan_memory_controller"]
#: the five files that, run in ONE interpreter, crash Qt at exit on Python 3.10 (known issue, docs section 8.1.3)
QT_PROBE_FILES = ["acquisition_process", "ipc_messages", "process_prereqs", "crash_guards", "app_icon"]

#: section 8.1 and 8.2 rows -> (distinctive text of the row, checks that are its evidence, what no check can do)
COVERAGE_81 = [
    ("test_shm_backend.py tests/test_shared_blocks.py", ["suite.shm_backend", "suite.shared_blocks", "shared.*"], ""),
    ("ขนาด `/dev/shm`", ["env.shm", "suite.shm_backend"], "ENOSPC and the real ulimit of the application's own session"),
    ("`mlock` ของ block ที่สร้างผ่าน", ["env.memlock", "rec.process.camera"], "the memlock limit against zram"),
    ("track=False", ["repeat.shm_backend.*", "env.py313"], "the Python >= 3.13 attach branch needs such an interpreter"),
    ("test_block_ownership.py` บน Orin", ["suite.block_ownership"], ""),
    ("จำนวน fd ต่อ reader", ["rec.process.camera"], "count the reader's fds with hundreds of blocks"),
    ("เกณฑ์ปิด 2A", ["stress.journal*", "stress.litmus"], ""),
    ("journal_stress.py latency", ["latency.journal"], "with real fxo992 frames (the tool makes its own)"),
    ("test_journal.py` ชุดเต็ม", ["suite.journal"], ""),
    ("date -s", [], "needs root and changes the system clock: by hand"),
    ("HSI_RECORDING_JOURNAL=1", ["journalenv.*", "suite.scan_journal"], ""),
    ("recording_check.py --frames 20000", ["stress.recording*"], ""),
    ("arena พอสำหรับ scan", ["ab.camera.off", "ab.camera.on"], "a scene that saturates heavily"),
    ("test_acquisition_process.py` + `tests/test_ipc_messages", ["suite.acquisition_process", "suite.ipc_messages"], ""),
    ("test_process_prereqs.py` บน Orin", ["suite.process_prereqs"], ""),
    ("ring_stress.py", ["stress.ring*"], ""),
    ("test_display_ring.py tests/test_blob_outbox", ["suite.display_ring", "suite.blob_outbox"], ""),
    ("test_display_process.py` และ", ["suite.display_process", "suite.acquisition_proxy"], ""),
    ("display_latency.py", ["latency.display*"], ""),
    ("A/B thread vs process ที่ 30/60 s", ["ab.camera.off", "ab.camera.off60", "throughput.*"], ""),
    ("CUDA context สองตัว", ["env.cuda", "ab.camera.off"], "GPU memory of the two contexts (tegrastats)"),
    ("process_camera_check.py --seconds 10", ["app.camera_check.camera"], ""),
    ("app_shutdown_check.py --mode both --runs 5", ["app.shutdown.*"], ""),
    ("GPU Runtime / Camera Resource Cleanup", ["env.cuda", "app.shutdown.camera", "app.camera_check.camera"],
     "20 kill + reconnect rounds watching GPU memory"),
    ("GigE: ฆ่า acquisition process", ["app.camera_check.camera"], ""),
    ("process_recording_check.py --mode process --seconds 10", ["rec.*.camera", "rec.process.camera60", "throughput.*"], ""),
    ("test_recording_process.py` (ไฟล์เดี่ยว)", ["suite.recording_process"], ""),
    ("Linux: `rec_ack`", ["suite.recording_process"], ""),
    ("GPU saturation mask / keystone", ["env.cuda", "rec.process.camera", "ab.camera.off"],
     "keystone and saturation-mask calibrations must be present for the GPU paths to run"),
    ("process_ab.py --seconds 30", ["ab.camera.off", "ab.camera.on", "throughput.*"], ""),
    ("process_memory_check.py --seconds 30", ["memory.camera.*"], ""),
    ("test_recording_parity.py` (ไฟล์เดี่ยว)", ["suite.recording_parity"], ""),
]
COVERAGE_82 = [
    ("Display Ring / Blob Pool Memory Accounting", ["memory.*"], ""),
    ("Journal Memory Accounting", ["memory.*"], "the longest scan the system allows, against the RAM edge"),
    ("End-to-end Publication Latency", ["ab.camera.off", "latency.*", "stress.recording*"], ""),
    ("BLAS threads", ["ab.blas*"], ""),
    ("module_audit R2", ["static.module_audit", "suite.module_contract"], ""),
    ("Recording ข้าม process", ["suite.recording_process", "rec.process.camera60"], ""),
    ("Application Shutdown จริง", ["app.shutdown.*"], "a real display (--platform xcb)"),
]
KNOWN_ISSUES = [
    ("Unattached old ring: a replaced display ring the GUI never attached keeps its memory until the process ends",
     [], "no automated check (rare; about one ring)"),
    ("Final ACK purge and data lifetime", ["suite.recording_process", "rec.process.camera"], ""),
    ("Infrastructure memory (journal, ring, blob pool) is under the safety margin, not in the estimate",
     ["memory.*"], ""),
    ("Qt shutdown in tests (several files in one interpreter)", ["probe.qt_shutdown", "app.shutdown.*"], ""),
    ("GUI lag and total RAM higher in process mode", ["ab.*"], "see the A/B table"),
]


# ══════════════════════════════════════════════════════════════
#  small helpers
# ══════════════════════════════════════════════════════════════

def say(text: str) -> None:
    try:
        try:
            print(text, flush=True)
        except UnicodeEncodeError:
            print(text.encode("ascii", "replace").decode(), flush=True)
    except (OSError, ValueError):                 # the terminal is gone (ssh dropped): the reports are on disk
        pass


def interrupt_on_signals() -> None:
    """Ctrl-C, a hangup or a kill request end the run the same way: children killed, configuration restored. A second
    one is ignored so that it cannot cut the cleanup short. A signal already ignored (``nohup``, a background job) stays
    ignored."""
    names = [n for n in ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK")
             if hasattr(signal, n) and signal.getsignal(getattr(signal, n)) != signal.SIG_IGN]

    def stop(signum, frame):
        for name in names:
            signal.signal(getattr(signal, name), signal.SIG_IGN)     # a second one must not cut the cleanup short
        raise KeyboardInterrupt

    for name in names:
        signal.signal(getattr(signal, name), stop)


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30,
                              encoding="utf-8", errors="replace").stdout.strip()
    except Exception:
        return ""


def read(path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip("\x00\n ")
    except Exception:
        return ""


def last_json(text: str):
    """The JSON object a tool printed (the outermost ``{...}`` of its output), or ``None``."""
    start = text.find("\n{")
    start = 0 if text.startswith("{") else (start + 1 if start >= 0 else -1)
    while start >= 0:
        try:
            return json.JSONDecoder().raw_decode(text[start:])[0]
        except ValueError:
            found = text.find("\n{", start + 1)
            start = found + 1 if found >= 0 else -1
    return None


def missing_sdk(line: str) -> str | None:
    """The optional library whose absence this exception line reports, or ``None``.

    Only the line of the exception that ended a check counts: the application logs "No module named 'cupy'" on every
    start of a machine without CUDA, which says nothing about why a check failed."""
    if re.match(r"(E\s+)?FileNotFoundError: POA SDK library not found\b", line):
        return "pyPOACamera"                # its binding loads the native library itself (no aarch64 copy in the tree)
    match = re.search(r"(?:ModuleNotFoundError|ImportError): No module named '([\w.]+)'", line)
    name = match.group(1).split(".")[0] if match else ""
    return name if name in SDKS else None


def exception_line(text: str) -> str:
    """The last line of a traceback or pytest report that names an exception."""
    named = [line for line in text.splitlines() if re.match(r"(E\s+)?[A-Za-z_][\w.]*(Error|Exception)\b", line)]
    return named[-1] if named else ""


def raised_sdk(line: str) -> str | None:
    """:func:`missing_sdk` when the exception of this line *is* the import error (not one that only quotes it)."""
    return missing_sdk(line) if re.match(r"(E\s+)?(ModuleNotFoundError|ImportError|FileNotFoundError):", line) else None


def case_sdk(message: str, text: str) -> str | None:
    """:func:`missing_sdk` of a failed test (junit ``message`` and report)."""
    first = (message.strip().splitlines() or [""])[0]
    wrapped = first in ("collection failure", "test setup failure", "test teardown failure") \
        or first.startswith("failed on ")                          # the older wording is pytest 4's
    return raised_sdk(exception_line(text) if wrapped else first)


def tool_sdk(stdout: str, stderr: str) -> str | None:
    """:func:`missing_sdk` of a failed tool: every FAIL line it printed, else the last line of its traceback."""
    failed = [line for line in stdout.splitlines() if re.match(r"(FAIL|ERROR)\b|worker failed", line)]
    if failed:
        found = [missing_sdk(line) for line in failed]
        return found[0] if all(found) else None
    return raised_sdk(([line for line in stderr.splitlines() if line.strip()] or [""])[-1])


def is_known(nodeid: str, text: str) -> bool:
    entry = KNOWN_FAILURES.get(nodeid)
    return bool(entry) and (IS_WINDOWS or not entry[0]) and entry[1] in text


def clean_env(extra: dict) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HSI_")}
    env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    if sys.platform.startswith("linux") and not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env.update(extra)
    return env


def suite_env(extra: dict) -> dict:
    """:func:`clean_env` for the test files: on Linux offscreen even with a desktop session, so that a window manager
    cannot change a result."""
    env = clean_env(extra)
    if sys.platform.startswith("linux") and "QT_QPA_PLATFORM" not in extra:
        env["QT_QPA_PLATFORM"] = "offscreen"
    return env


# ══════════════════════════════════════════════════════════════
#  environment and camera
# ══════════════════════════════════════════════════════════════

_PROBE = r"""
import json, os, sys
sys.path.insert(0, os.getcwd())
out = {"versions": {}, "missing": []}
for name in ("numpy", "PyQt5", "numba", "cv2", "h5py", "psutil", "pytest", "cupy", "harvesters", "libximc"):
    try:
        module = __import__(name)
        version = getattr(module, "__version__", None)
        if name == "PyQt5":
            from PyQt5.QtCore import QT_VERSION_STR as version
        out["versions"][name] = str(version or "present")
    except Exception as exc:
        out["missing"].append(name)
try:
    import cupy
    out["cuda_devices"] = int(cupy.cuda.runtime.getDeviceCount())
except Exception as exc:
    out["cuda_devices"], out["cuda_reason"] = 0, f"{type(exc).__name__}: {exc}"[:200]
try:
    from modules.acquisition import shm_backend
    backend = shm_backend.create_backend()
    out["shm_backend"] = f"{type(backend).__name__} ({getattr(backend, 'backing', '?')})"
except Exception as exc:
    out["shm_backend_error"] = f"{type(exc).__name__}: {exc}"[:200]
print("@@" + json.dumps(out))
"""

_CAMERA = r"""
import json, os, sys
sys.path.insert(0, os.getcwd())
out = {"ok": False, "errors": []}
try:
    from config import load_app_config
    import modules.camera as cameras
    cfg = load_app_config()
    configured = out["configured"] = str(cfg.camera_backend)
    cti = out["configured_cti"] = getattr(cfg, "cti_path", None)
    for name in [configured] + [n for n in ("genicam", "poa", "ximea") if n != configured]:
        try:
            cfg.camera_backend = name
            # a cti path of another machine would stop the $GENICAM_GENTL64_PATH default
            cfg.cti_path = cti if cti and os.path.exists(cti) else None
            camera = cameras.create_backend(cfg)
            camera.open()
            try:
                info = camera.info
                out.update(ok=True, backend=name, cti_path=cfg.cti_path, width=int(info.width), height=int(info.height),
                           bin=int(camera.current_bin or 1), model=str(camera.model_name() or ""), frame_rate=None)
                try:
                    out["frame_rate"] = float(camera.frame_rate() or 0) or None
                except Exception:
                    pass
            finally:
                camera.close()
            break
        except Exception as exc:
            out["errors"].append(f"{name}: {type(exc).__name__}: {exc}"[:160])
except Exception as exc:
    out["errors"].append(f"{type(exc).__name__}: {exc}"[:300])
if not out["ok"]:
    out["error"] = "; ".join(out["errors"])[:400]
print("@@" + json.dumps(out))
"""


def _probe(python: str, code: str, timeout: float) -> dict:
    try:
        done = subprocess.run([python, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=timeout,
                              env=clean_env({}), encoding="utf-8", errors="replace")
        for line in done.stdout.splitlines():
            if line.startswith("@@"):
                return json.loads(line[2:])
        return {"error": (done.stderr or done.stdout)[-300:]}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def detect(python: str, camera: bool) -> dict:
    env = {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "os": platform.platform(), "machine": platform.machine(), "cpus": os.cpu_count()}
    model = read("/proc/device-tree/model")
    env["jetson"] = bool(model and ("jetson" in model.lower() or "orin" in model.lower())) or os.path.exists("/etc/nv_tegra_release")
    env["device_model"] = model
    env["l4t"] = read("/etc/nv_tegra_release").splitlines()[0] if env["jetson"] and read("/etc/nv_tegra_release") else ""
    env["platform"] = ("jetson" if env["jetson"] else "windows" if IS_WINDOWS
                       else "linux-" + platform.machine() if sys.platform.startswith("linux") else sys.platform)
    env["python_executable"] = python
    env["python"] = _probe(python, "import json,sys;print('@@'+json.dumps({'v':sys.version.split()[0]}))", 60).get("v", "?")
    env.update(_probe(python, _PROBE, 180))
    try:
        import psutil
        vm = psutil.virtual_memory()
        env["ram_total_gb"], env["ram_available_gb"] = round(vm.total / 2 ** 30, 1), round(vm.available / 2 ** 30, 1)
        env["_ram_available"] = vm.available
    except Exception:
        env["ram_total_gb"] = env["ram_available_gb"] = None
        env["_ram_available"] = 4 * 2 ** 30
    env["nvidia_smi"], env["tegrastats"] = bool(shutil.which("nvidia-smi")), bool(shutil.which("tegrastats"))
    if sys.platform.startswith("linux"):
        try:
            usage = shutil.disk_usage("/dev/shm")
            env["dev_shm_total_gb"], env["dev_shm_free_gb"] = round(usage.total / 2 ** 30, 2), round(usage.free / 2 ** 30, 2)
        except OSError:
            env["dev_shm_total_gb"] = None
        import resource
        env["ulimit_nofile"] = list(resource.getrlimit(resource.RLIMIT_NOFILE))
        env["rlimit_memlock"] = list(resource.getrlimit(resource.RLIMIT_MEMLOCK))
        env["swaps"] = read("/proc/swaps")
    env["camera"] = _probe(python, _CAMERA, 120) if camera else {"ok": False, "error": "--no-camera"}
    dirty = [line for line in git("status", "--porcelain").splitlines() if line and "validation_runs" not in line]
    env["git_commit"], env["git_branch"] = git("rev-parse", "HEAD"), git("rev-parse", "--abbrev-ref", "HEAD")
    env["git_dirty"] = dirty
    return env


# ══════════════════════════════════════════════════════════════
#  configuration restoration
# ══════════════════════════════════════════════════════════════

class ConfigGuard:
    """Keeps ``config/`` and ``camera_profiles/`` as they were: changed or new files go to the run's quarantine
    folder, the originals come back. The snapshot is on disk, so the next run repairs a killed one -- but it only
    puts back a file that still holds exactly what the runner wrote into it; anything else is reported and left alone
    (it may be a calibration made since)."""

    POINTER = RUNS / ".unrestored"

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.backup = run_dir / "config_backup"
        self.quarantine = run_dir / "quarantine"
        self.files: dict = {}
        self.forced: dict = {}                  # what force() wrote (ours: not reported as a change)
        self.failed: dict = {}                  # files that could not be put back (yet)
        for name in GUARDED:
            folder = ROOT / name
            if folder.is_dir():
                for path in folder.rglob("*"):
                    if path.is_file():
                        rel = path.relative_to(ROOT).as_posix()
                        self.files[rel] = path.read_bytes()
                        target = self.backup / rel
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(self.files[rel])
        self.POINTER.write_text(str(run_dir), encoding="utf-8")

    @classmethod
    def repair_previous(cls) -> str | None:
        """Put back what an earlier run that was killed had written and not restored."""
        if not cls.POINTER.exists():
            return None
        old = Path(cls.POINTER.read_text(encoding="utf-8").strip())
        backup, forced = old / "config_backup", old / "forced"
        restored, differ = [], []
        if backup.is_dir():
            for path in backup.rglob("*"):
                if not path.is_file():
                    continue
                rel = path.relative_to(backup)
                target, ours = ROOT / rel, forced / rel
                original = path.read_bytes()
                current = target.read_bytes() if target.exists() else None
                if current == original:
                    continue
                if ours.exists() and current == ours.read_bytes():
                    target.write_bytes(original)
                    restored.append(rel.as_posix())
                else:
                    differ.append(rel.as_posix())
        cls.POINTER.unlink()
        if not restored and not differ:
            return None
        return (f"an earlier run was interrupted; restored: {restored or 'nothing'}"
                + (f"\n  changed since (left as they are, originals in {backup}): {differ}" if differ else ""))

    def force(self, rel: str, **values) -> None:
        """Set keys of a JSON configuration file for the tools (restored after each check)."""
        path = ROOT / rel
        try:
            data = json.loads(self.files[rel].decode("utf-8")) if rel in self.files else {}
            data.update(values)
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            self.forced[rel] = path.read_bytes()
            copy = self.run_dir / "forced" / rel
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(self.forced[rel])
        except Exception as exc:
            raise RuntimeError(f"cannot write {sorted(values)} into {path}: {exc}")

    def restore(self, label: str) -> list:
        changed = []
        current = set()
        for name in GUARDED:
            folder = ROOT / name
            if folder.is_dir():
                current.update(p.relative_to(ROOT).as_posix() for p in folder.rglob("*") if p.is_file())
        for rel in current | set(self.files):
            path = ROOT / rel
            original = self.files.get(rel)
            try:
                data = path.read_bytes() if path.exists() else None
                if data == original:
                    self.failed.pop(rel, None)
                    continue
                ours = data is not None and data == self.forced.get(rel)
                if data is not None and not ours:
                    keep = self.quarantine / label / rel
                    keep.parent.mkdir(parents=True, exist_ok=True)
                    keep.write_bytes(data)
                if original is None:
                    path.unlink()
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(original)
                if not ours:
                    changed.append(rel)
                self.failed.pop(rel, None)
            except OSError as exc:              # e.g. still open by a process on Windows: go on with the others
                self.failed[rel] = str(exc)
        # profile folders a check created are empty now
        profiles = ROOT / "camera_profiles"
        if profiles.is_dir():
            for folder in sorted((p for p in profiles.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
                if not any(folder.iterdir()) and not any(r.startswith(folder.relative_to(ROOT).as_posix() + "/") for r in self.files):
                    try:
                        folder.rmdir()
                    except OSError:
                        pass
        return sorted(changed)

    def done(self) -> None:
        """Everything is back: the copy of the configuration is not needed any more."""
        if self.failed:                         # keep the copy and the pointer: the next run tries again
            return
        if self.POINTER.exists():
            self.POINTER.unlink()
        shutil.rmtree(self.backup, ignore_errors=True)
        shutil.rmtree(self.run_dir / "forced", ignore_errors=True)


# ══════════════════════════════════════════════════════════════
#  running one command: timeout, leftovers, shared memory
# ══════════════════════════════════════════════════════════════

def shm_names() -> set:
    try:
        return {n for n in os.listdir("/dev/shm") if n.startswith("hsi_")}
    except OSError:
        return set()


def mapped_somewhere(name: str) -> bool:
    needle = "/dev/shm/" + name
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/maps", encoding="utf-8", errors="replace") as fh:
                    if needle in fh.read():
                        return True
            except OSError:
                pass
    return False


class Watcher(threading.Thread):
    """Remembers every descendant of ``pid`` and the peak of the system's used memory while it runs."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.pid, self.stopped = pid, threading.Event()
        self.children: dict = {}
        self.base = self.peak = None

    def run(self) -> None:
        try:
            import psutil
        except ImportError:
            return
        self.base = psutil.virtual_memory().used
        self.peak = self.base
        while not self.stopped.wait(0.5):
            try:
                self.peak = max(self.peak, psutil.virtual_memory().used)
                for child in psutil.Process(self.pid).children(recursive=True):
                    self.children.setdefault((child.pid, child.create_time()), child)
            except Exception:
                pass

    def survivors(self, wait: float) -> list:
        end = time.time() + wait
        while True:
            alive = []
            for child in list(self.children.values()):
                try:
                    if child.is_running() and child.status() != "zombie":
                        alive.append(child)
                except Exception:
                    pass
            if not alive or time.time() > end:
                return alive
            time.sleep(0.25)


def kill_tree(proc, watcher) -> None:
    if not IS_WINDOWS:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    else:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    try:
        proc.kill()
    except OSError:
        pass
    for child in watcher.survivors(0):
        try:
            child.kill()
        except Exception:
            pass


def wait_interruptibly(proc, timeout: float) -> int:
    """``proc.wait(timeout)`` in short slices: one long wait on Windows holds back Ctrl-C until the child ends."""
    end = time.monotonic() + timeout
    while True:
        try:
            return proc.wait(min(0.5, max(0.01, end - time.monotonic())))
        except subprocess.TimeoutExpired:
            if time.monotonic() >= end:
                raise


STACKS_ASKED = "--- the supervisor asks for this process's stacks before ending it"    # diagnostics.STACKS_ASKED


def app_log_dir(run_dir: Path, check_id: str) -> Path:
    """Where the application's processes of one check write their diagnostics (modules/acquisition/diagnostics.py)."""
    return run_dir / "app_logs" / check_id


def stack_dumps(folder: Path) -> tuple:
    """``(files that say something, a native crash among them)`` of the crash files under ``folder``."""
    files, crashed = [], False
    for path in sorted(folder.rglob("*.crash.log")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if text:
            files.append(path.name)
            own = text.split(STACKS_ASKED)[0]        # what follows was asked for by the supervisor while ending it
            crashed = crashed or "Fatal Python error" in own or "access violation" in own
    return files, crashed


def execute(cmd: list, env: dict, timeout: float, out: Path, err: Path) -> dict:
    """Run one command to files; whatever it leaves behind is killed and reported."""
    before = shm_names()
    scratch = tempfile.mkdtemp(prefix="p2v_")               # short: AF_UNIX socket and Windows path limits
    env = dict(env, TMPDIR=scratch, TEMP=scratch, TMP=scratch)
    env.setdefault("HSI_LOG_DIR", str(app_log_dir(out.parent.parent, out.name.replace(".out.log", ""))))
    started = time.perf_counter()
    kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if IS_WINDOWS else {"start_new_session": True}
    with open(out, "wb") as out_fh, open(err, "wb") as err_fh:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out_fh, stderr=err_fh, stdin=subprocess.DEVNULL, **kwargs)
        watcher = Watcher(proc.pid)
        watcher.start()
        timed_out = False
        try:
            code = wait_interruptibly(proc, timeout)
        except subprocess.TimeoutExpired:
            timed_out, code = True, None
            kill_tree(proc, watcher)
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                pass
        except KeyboardInterrupt:
            kill_tree(proc, watcher)
            raise
        finally:
            watcher.stopped.set()
            watcher.join(2)
    leftovers = []
    for child in watcher.survivors(0 if timed_out else 10):
        try:
            leftovers.append(f"{child.pid}:{child.name()}")
            child.kill()
        except Exception:
            pass
    leaked = sorted(shm_names() - before)
    leaked = [n for n in leaked if not mapped_somewhere(n)]
    for name in leaked:                                   # made during this check and mapped by nobody
        try:
            os.unlink("/dev/shm/" + name)
        except OSError:
            pass
    crash = Path(scratch) / "hsi_pytest_crash.log"           # tests/conftest.py: native crashes, Qt fatal messages
    try:
        if crash.stat().st_size:
            shutil.copyfile(crash, out.with_name(out.name.replace(".out.log", "") + ".crash.log"))
    except OSError:
        pass
    shutil.rmtree(scratch, ignore_errors=True)
    return {"code": code, "timed_out": timed_out, "seconds": round(time.perf_counter() - started, 1),
            "leftover_processes": leftovers, "leaked_shm": leaked,
            "system_ram_peak_delta_mb": None if watcher.peak is None else round((watcher.peak - watcher.base) / 2 ** 20),
            "stdout": out.read_text(encoding="utf-8", errors="replace"),
            "stderr": err.read_text(encoding="utf-8", errors="replace")}


# ══════════════════════════════════════════════════════════════
#  the checks
# ══════════════════════════════════════════════════════════════

class Check:
    def __init__(self, cid, title, kind, args=(), files=(), env=None, timeout=900, needs=(), tool=None,
                 free_stage=False, informational=False, info=None, shortened=""):
        self.id, self.title, self.kind = cid, title, kind          # kind: "pytest", "tool" or "env"
        self.args, self.files, self.env = list(args), list(files), dict(env or {})
        self.timeout, self.needs, self.tool = timeout, tuple(needs), tool
        self.free_stage, self.informational, self.info = free_stage, informational, info
        self.shortened = shortened                                 # ran, but shorter than the validation asks for
        self.status, self.note, self.result = None, "", {}

    @property
    def group(self) -> str:
        return self.id.split(".")[0]


def build_checks(env: dict, args, run_dir: Path) -> list:
    quick = args.quick
    reports = run_dir / "reports"
    cam = env.get("camera") or {}
    checks: list = []
    add = checks.append

    def report(name):
        return str(reports / name)

    def tool(cid, title, script, targs, timeout, needs=(), stage=True, **kw):
        add(Check(cid, title, "tool", [str(ROOT / "tools" / script), *[str(a) for a in targs]], tool=script,
                  timeout=timeout, needs=needs, free_stage=stage, **kw))

    # ── what was found on this machine ──
    add(Check("env.shm", "/dev/shm size against a scan, open files limit", "env", needs=("linux",), info="shm"))
    add(Check("env.memlock", "memory lock limit (mlock of the blocks)", "env", needs=("linux",), info="memlock"))
    add(Check("env.cuda", "a CUDA device and CuPy", "env", needs=("cuda",), info="cuda"))
    add(Check("env.py313", "an interpreter >= 3.13 (track=False attach)", "env", needs=("py313",), info="py313"))

    # ── static ──
    tool("static.compat", "Python 3.10 / NumPy 1.x constructs", "compat_check.py", ["--python", "3.10"], 600, stage=False)
    tool("static.module_audit", "module contract", "module_audit.py", [], 600, stage=False)

    # ── test files, one interpreter each ──
    for group, names in (("phase2a", PHASE_2A), ("phase2b", PHASE_2B), ("regression", REGRESSION)):
        for name in names:
            extra = {"JOURNAL_STRESS_N": "100000"} if name == "journal" and not quick else {}
            add(Check(f"suite.{name}", f"{group}: tests/test_{name}.py", "pytest", files=[name], env=extra,
                      timeout=3600 if name == "journal" else 1200))
    for name in SHARED_ENV_FILES:
        add(Check(f"shared.{name}", f"{name} on shared-memory blocks", "pytest", files=[name],
                  env={"HSI_FRAME_ALLOCATOR": "shared"}))
        add(Check(f"journalenv.{name}", f"{name} with shared blocks and the recording journal", "pytest", files=[name],
                  env={"HSI_FRAME_ALLOCATOR": "shared", "HSI_RECORDING_JOURNAL": "1"}))
    for k in range(1, 2 if quick else 7):
        add(Check(f"repeat.shm_backend.{k}", f"test_shm_backend repeat {k} (flakiness)", "pytest", files=["shm_backend"]))

    # ── stress, ordering, latency ──
    count = 20000 if quick else 100000
    for k in range(1, 2 if quick else 4):
        tool(f"stress.journal.{k}", f"journal stress {count} rows, 2 readers (run {k})", "journal_stress.py",
             ["stress", "--count", count, "--readers", 2, "--seed", k, "--out", report(f"journal_stress_{k}.json")], 1800)
    tool("stress.journal.load", f"journal stress {count} rows with every core busy", "journal_stress.py",
         ["stress", "--count", count, "--readers", 2, "--out", report("journal_stress_load.json")], 2400, info="load")
    tool("stress.litmus", "memory-ordering litmus (locked)", "journal_stress.py",
         ["litmus", "--iters", 20000 if quick else 200000, "--out", report("litmus.json")], 1200)
    seconds = 5 if quick else 60
    for name, extra in (("flat", []), ("read15", ["--read-ms", 15]), ("stall", ["--stall-ms", 120, "--rate", 250]),
                        ("shape", ["--shape", "512x1024"])):
        tool(f"stress.ring.{name}", f"display ring stress: {name}", "ring_stress.py", ["--seconds", seconds, *extra], seconds + 300)
    frames = 2000 if quick else 20000
    tool("stress.recording", f"recorder read by another process, {frames} frames at 124 Hz", "recording_check.py",
         ["--frames", frames, "--rate", 124], int(frames / 124) + 400)
    tool("stress.recording_kill", "the same with the recorder killed mid-way", "recording_check.py",
         ["--frames", frames, "--rate", 124, "--kill-at", frames // 4], int(frames / 124) + 400)
    tool("latency.journal", "journal stage / publish / visibility latency at 124 Hz", "journal_stress.py",
         ["latency", "--rate", 124, "--seconds", 5 if quick else 60, "--out", report("journal_latency.json")], 900)
    shape = f"{cam['height']}x{cam['width']}" if cam.get("ok") else "512x1024"
    for name, extra in (("crc", []), ("nocrc", ["--no-check"])):
        tool(f"latency.display.{name}", f"display path latency {shape} at 124 Hz, {name}", "display_latency.py",
             ["--seconds", 5 if quick else 30, "--rate", 124, "--shape", shape, *extra], 600)

    # ── the application ──
    real = ("camera",)
    for name, extra, needs in (("synthetic", ["--synthetic"], ()), ("camera", [], real)):
        tool(f"app.camera_check.{name}", f"camera in the acquisition process, {name}", "process_camera_check.py",
             [*extra, "--seconds", 4 if quick else 10, "--out", report(f"camera_check_{name}.json"),
              "--png", report(f"camera_check_{name}.png")], 900, needs=needs)
    def cut(cid, used, wanted):
        return f"{cid}: {used} s of {wanted} s (RAM or disk)" if used < wanted else ""

    def rec(cid, title, mode, name, extra, needs, wanted):
        used = scan_seconds(env, name, wanted, share=0.6, exports=3)
        if used is None:
            add(Check(cid, title, "env", info="nomemory", needs=needs))
            return
        tool(cid, f"{title}, {used} s" + (f" (wanted {wanted}: RAM or disk)" if used < wanted else ""),
             "process_recording_check.py", ["--mode", mode, "--seconds", used, *extra, "--out", report(f"{cid}.json"),
             "--png", report(f"{cid}.png")], 1800 + used * 60, needs=needs, shortened=cut(cid, used, wanted))

    for name, extra, needs, wanted in (("synthetic", ["--synthetic"], (), 3 if quick else 6),
                                       ("camera", [], real, 3 if quick else 30)):
        for mode in ("process", "thread"):
            rec(f"rec.{mode}.{name}", f"recording end to end, {mode} mode, {name}", mode, name, extra, needs, wanted)
    if not quick:
        rec("rec.process.camera60", "recording end to end, process mode, camera, long scan", "process", "camera", [], real, 60)
    runs = 1 if quick else 5
    tool("app.shutdown.synthetic", f"application shutdown, process mode, synthetic x{runs}", "app_shutdown_check.py",
         ["--mode", "process", "--runs", runs, "--synthetic"], 300 + 200 * runs)
    tool("app.shutdown.camera", f"application shutdown, both modes, camera x{runs}", "app_shutdown_check.py",
         ["--mode", "both", "--runs", runs, "--png", report("shutdown.png")], 300 + 400 * runs, needs=real)

    # ── memory accounting and leaks ──
    seconds, scans = (4, 3) if quick else (30, 5)
    for name, extra, needs in (("synthetic", ["--synthetic"], ()), ("camera", [], real)):
        for raw in (False, True):
            label = "raw_on" if raw else "raw_off"
            used = scan_seconds(env, name, seconds, raw=raw)
            cid = f"memory.{name}.{label}"
            if used is None:
                add(Check(cid, f"memory accounting, {name}, {label}", "env", info="nomemory", needs=needs))
                continue
            tool(cid, f"memory accounting and leak check, {name}, {label}, {scans} x {used} s", "process_memory_check.py",
                 [*extra, "--seconds", used, "--scans", scans, *(["--raw"] if raw else []),
                  "--out", report(f"memory_{name}_{label}.json")], 600 + scans * (used * 6 + 30), needs=needs,
                 shortened=cut(cid, used, seconds))

    # ── A/B: Keep Spectrogram off is the benchmark, on is the memory stress ──
    def ab(cid, name, raw, seconds, scans, repeat, extra=(), needs=(), env_extra=None, modes="thread,process",
           shortened=""):
        total = scans * repeat * 2
        add_args = ["--seconds", seconds, "--scans", scans, "--repeat", repeat, "--raw", raw, "--modes", modes,
                    "--out", report(f"{cid}.json"), "--md", report(f"{cid}.md"), "--python", env["python_executable"], *extra]
        tool(cid, f"A/B {name}: raw {raw}, {scans} scans x {repeat} workers x {seconds} s ({modes})", "process_ab.py",
             add_args, 600 + total * (seconds * 6 + 60), needs=needs, env=env_extra, shortened=shortened)

    short = 3 if quick else 30
    ab("ab.synthetic.off", "synthetic (frame loss countable)", "off", 3 if quick else 8, 1 if quick else 3,
       1 if quick else 3, ["--synthetic"])
    used = scan_seconds(env, "camera", short, raw=False, share=0.6, held=1 if quick else 2) or 2
    ab("ab.camera.off", "camera, primary benchmark", "off", used, 1 if quick else 3, 1 if quick else 3, needs=real,
       shortened=cut("ab.camera.off", used, short))
    if not quick:
        used = scan_seconds(env, "camera", 60, raw=False, share=0.6, held=1)        # one scan per worker
        if used is None:
            add(Check("ab.camera.off60", "A/B camera, long scans", "env", info="nomemory", needs=real))
        else:
            ab("ab.camera.off60", "camera, long scans", "off", used, 1, 2, needs=real,
               shortened=cut("ab.camera.off60", used, 60))
    for name, extra, needs in (("synthetic", ["--synthetic"], ()), ("camera", [], real)):
        used = scan_seconds(env, name, short)
        if used is None:
            add(Check(f"ab.{name}.on", f"A/B {name}: Keep Spectrogram on", "env", info="nomemory", needs=needs))
        else:
            ab(f"ab.{name}.on", f"{name}, memory stress", "on", used, 1 if quick else 3, 1 if quick else 2, extra, needs=needs,
               shortened=cut(f"ab.{name}.on", used, short))
    if not quick:
        blas_extra, blas_needs = ([], real) if cam.get("ok") else (["--synthetic"], ())
        for threads in ("1", "2", "4", "default"):
            ab(f"ab.blas.{threads}", f"acquisition BLAS threads = {threads}", "off", 10, 2, 1, blas_extra, needs=blas_needs,
               env_extra={} if threads == "default" else {"HSI_ACQ_BLAS_THREADS": threads}, modes="process")

    # ── absolute throughput: judged from the camera scans above ──
    for mode in ("process", "thread"):
        add(Check(f"throughput.{mode}", f"camera scans reach {THROUGHPUT_MIN:.0%} of the configured frame rate, {mode} mode",
                  "derived", needs=real))

    # ── known issue: probe, not part of the verdict ──
    add(Check("probe.qt_shutdown", "known issue: five test files in one interpreter", "pytest", files=QT_PROBE_FILES,
              timeout=1800, informational=True))
    if args.allow_stage_motion:
        backend = str(cam.get("backend") or "poa")
        tool("hw.stage", "PHYSICAL STAGE: real scan with rotation (tools/hardware_smoke.py)", "hardware_smoke.py",
             ["--backend", backend, "--degree", 2, "--dps", 1], 900, needs=real, stage=False)
    return checks


def scan_seconds(env: dict, name: str, wanted: int, raw: bool = True, share: float = 0.5,
                 exports: int = 0, held: int = 2) -> int | None:
    """Scan length that fits the free RAM (at most ``wanted``), ``None`` if not even 2 s.

    The blocks of ``held`` scans (the last scan is held until the next one starts, so two in a process that scans more
    than once) within ``share`` of the free RAM and, on Linux, within 90 % of the free ``/dev/shm`` (process mode): raw
    plus record with Keep Spectrogram, record alone without. ``exports`` full copies must also fit the free disk space."""
    cam = env.get("camera") or {}
    height, width = (cam.get("height") or 1100, cam.get("width") or 1608) if name == "camera" else (552, 804)
    rate = (cam.get("frame_rate") if name == "camera" else 100.0) or 125.0
    frame_bytes = rate * height * width * 2
    per_second = held * frame_bytes * (1.5 if raw else 1.0)
    seconds = int(share * env.get("_ram_available", 4 * 2 ** 30) / per_second)
    if env.get("dev_shm_free_gb") is not None:
        seconds = min(seconds, int(0.9 * env["dev_shm_free_gb"] * 2 ** 30 / per_second))
    if exports:
        seconds = min(seconds, int(0.7 * shutil.disk_usage(tempfile.gettempdir()).free / (frame_bytes * exports)))
    return None if seconds < 2 else min(wanted, seconds)


def unmet(check: Check, env: dict):
    """``(status, reason)`` when the check cannot run here, else ``None``."""
    for need in check.needs:
        if need == "linux" and not sys.platform.startswith("linux"):
            return SKIP, "Linux only"
        if need == "py313" and tuple(int(v) for v in re.findall(r"\d+", env.get("python", "0"))[:2]) < (3, 13):
            return SKIP, f"Python {env.get('python')} (run with --python <3.13+> for this)"
        if need == "cuda" and not env.get("cuda_devices"):
            return (BLOCKED if env.get("jetson") else SKIP), env.get("cuda_reason", "no CUDA device")
        if need == "camera" and not (env.get("camera") or {}).get("ok"):
            return BLOCKED, "no camera: " + str((env.get("camera") or {}).get("error"))[:160]
    if check.kind == "pytest":
        absent = [f"tests/test_{n}.py" for n in check.files if not (ROOT / "tests" / f"test_{n}.py").exists()]
        if absent:
            return BLOCKED, f"not in this checkout: {', '.join(absent)}"
    if check.kind == "tool" and not (ROOT / "tools" / check.tool).exists():
        return BLOCKED, f"not in this checkout: tools/{check.tool}"
    return None


def run_env_check(check: Check, env: dict) -> None:
    if check.info == "nomemory":
        check.status, check.note = BLOCKED, f"not enough free RAM ({env.get('ram_available_gb')} GB) or disk for even a 2 s scan"
    elif check.info == "shm":
        free = env.get("dev_shm_free_gb")
        cam = env.get("camera") or {}
        need = None
        if cam.get("ok"):
            need = (cam.get("frame_rate") or 125) * cam["height"] * cam["width"] * 2 * 1.5 * 60 / 2 ** 30
        check.result = {"dev_shm_free_gb": free, "nofile": env.get("ulimit_nofile"), "scan_60s_gb": need and round(need, 1)}
        if free is None:
            check.status, check.note = BLOCKED, "/dev/shm cannot be read"
        elif need is None:
            check.status, check.note = BLOCKED, f"/dev/shm free {free} GB; no camera to size a scan"
        else:
            check.status = PASS if free >= need else FAIL
            check.note = f"/dev/shm free {free} GB, a 60 s scan with raw needs ~{need:.1f} GB; nofile {env.get('ulimit_nofile')}"
    elif check.info == "memlock":
        soft = (env.get("rlimit_memlock") or [None])[0]
        check.result = {"rlimit_memlock": env.get("rlimit_memlock"), "swaps": env.get("swaps")}
        check.status = PASS if soft == -1 or (soft or 0) >= 2 ** 30 else FAIL
        check.note = f"RLIMIT_MEMLOCK {'unlimited' if soft == -1 else soft} (the recorder locks its blocks: >= 1 GiB wanted)"
    elif check.info == "cuda":
        check.status, check.note = PASS, f"{env.get('cuda_devices')} device(s), cupy {env.get('versions', {}).get('cupy')}"
    else:
        check.status, check.note = PASS, f"Python {env.get('python')}"


def run_pytest(check: Check, env: dict, args, run_dir: Path) -> None:
    junit = run_dir / "junit" / f"{check.id}.xml"
    cmd = [args.python, "-m", "pytest", *[f"tests/test_{n}.py" for n in check.files], "-q", "-rs", "-p",
           "no:cacheprovider", f"--junitxml={junit}"]
    done = execute(cmd, suite_env(check.env), check.timeout, run_dir / "logs" / f"{check.id}.out.log",
                   run_dir / "logs" / f"{check.id}.err.log")
    cases = {"passed": 0, "failed": [], "skipped": 0, "errors": []}
    try:
        for case in ET.parse(junit).getroot().iter("testcase"):
            parts = (case.get("classname") or "").split(".")
            stem = next((p for p in parts if p.startswith("test_")), None)
            name = case.get("name") or ""
            nodeid = f"tests/{stem}.py::{name}" if stem else name
            failure, error, skip = case.find("failure"), case.find("error"), case.find("skipped")
            if failure is not None or error is not None:
                node = failure if failure is not None else error
                message = node.get("message") or ""
                text = message + "\n" + (node.text or "")
                cases["failed" if failure is not None else "errors"].append((nodeid, message, text[-4000:]))
            elif skip is not None:
                cases["skipped"] += 1
            else:
                cases["passed"] += 1
    except (OSError, ET.ParseError):
        cases = None
    qt_warnings = done["stderr"].count("killTimer") + done["stdout"].count("killTimer")
    check.result = {**{k: done[k] for k in ("code", "seconds", "leftover_processes", "leaked_shm", "system_ram_peak_delta_mb")},
                    "qt_killtimer_warnings": qt_warnings}
    if done["timed_out"]:
        check.status, check.note = FAIL, f"timeout after {check.timeout} s"
        return
    if cases is None:
        sdk = raised_sdk(exception_line(done["stdout"])) or tool_sdk("", done["stderr"])
        check.status = BLOCKED if sdk else FAIL
        check.note = f"needs {sdk}" if sdk else f"pytest ended without a report (exit code {done['code']})"
        return
    bad = cases["failed"] + cases["errors"]
    check.result.update(passed=cases["passed"], failed=len(cases["failed"]), errors=len(cases["errors"]),
                        skipped=cases["skipped"], failures=[n for n, _, _ in bad])
    counts = f"{cases['passed']} passed, {len(bad)} failed, {cases['skipped']} skipped"
    # 2 with errors in the report: a file that could not be collected
    crashed = done["code"] not in (0, 1, 5) and not (done["code"] == 2 and cases["errors"])
    if crashed:                             # whatever the tests said, the interpreter did not end normally
        check.status, check.note = FAIL, f"{counts}; the interpreter ended with exit code {done['code']} after the tests"
    elif bad:
        sdks = [case_sdk(message, text) for _, message, text in bad]
        if all(sdks):
            check.status, check.note = BLOCKED, f"{counts}; needs {', '.join(sorted(set(sdks)))}"
        else:
            called = len(cases["failed"])          # an error (setup, teardown, collection) is never a known failure
            new = [n for i, ((n, message, _), s) in enumerate(zip(bad, sdks))
                   if not (s or (i < called and is_known(n, message)))]
            check.status = FAIL
            if new:
                check.result["new_failing_tests"] = new
                check.note = f"{counts}; NEW: {', '.join(n.split('::')[-1] for n in new[:3])}"
            else:
                check.note = f"{counts}; known at the baseline"
                check.result["known"] = True
    elif done["code"] not in (0, 5):
        check.status, check.note = FAIL, f"{counts}; the interpreter ended with exit code {done['code']} after the tests"
    elif cases["passed"] == 0:
        names = re.findall(r"No module named '([\w.]+)'", done["stdout"])
        sdk = next((n.split(".")[0] for n in names if n.split(".")[0] in SDKS), None)
        check.status, check.note = (BLOCKED, f"needs {sdk}") if sdk else (SKIP, f"all {cases['skipped']} tests skipped here")
    else:
        check.status, check.note = PASS, counts
    left_behind(check, done)


def left_behind(check: Check, done: dict) -> None:
    """A process or a shared memory name left behind is a new failure, whatever else the check said."""
    if done["leftover_processes"] or done["leaked_shm"]:
        note = f"left behind: processes {done['leftover_processes']}, shared memory {done['leaked_shm']}"
        check.note = note if check.status == PASS else f"{note}; {check.note}"
        check.status, check.result["known"] = FAIL, False


def known_audit(stdout: str, stderr: str) -> bool:
    """module_audit failed with exactly the accepted issue: one R2 of modules/radiometric and nothing else."""
    module, issues = "", []
    for line in stdout.splitlines():
        if re.match(r"\s+- ", line):
            issues.append((module, line.strip()))
        elif line.split():
            module = line.split()[0]
    return (len(issues) == 1 and issues[0][0] == "radiometric" and issues[0][1].startswith("- R2:")
            and "'acquisition'" in issues[0][1] and "Dependency cycle" not in stdout and "Traceback" not in stderr)


def compare_modes(check: Check, run_dir: Path) -> None:
    """The facts process_recording_check writes must agree between the two modes (its own docstring: compare them)."""
    reports = run_dir / "reports"
    other = reports / f"{check.id.replace('rec.thread.', 'rec.process.')}.json"
    mine = reports / f"{check.id}.json"
    if not (other.exists() and mine.exists()):
        return                              # the process-mode check is not in this run: coverage says so
    thread = json.loads(mine.read_text(encoding="utf-8"))["facts"]
    process = json.loads(other.read_text(encoding="utf-8"))["facts"]
    if "cube_shape" not in thread or "cube_shape" not in process:
        return                              # one of them failed before its scan and says so itself
    differ = [k for k in ("bin", "cube_shape", "cube_dtype", "raw_shape", "raw_dtype", "metadata_keys", "saturation_keys")
              if thread.get(k) != process.get(k)]
    if process.get("line_rate_hz", 0) < 0.95 * thread.get("line_rate_hz", 0):
        differ.append("line rate (process more than 5 % below thread)")
    if differ:
        check.status = FAIL
        check.note = f"process and thread mode disagree: {', '.join(differ)}; {check.note}"


def camera_scans(checks: list, mode: str) -> list:
    """``(check, line rate, configured rate or None)`` of every camera scan of ``mode`` that was measured.

    The configured rate is what the camera reports for its settings (``frame_rate_hz``), never more than its exposure
    time allows."""
    found = []
    for check in checks:
        if check.id.startswith("ab.camera."):
            scans = [s for s in check.result.get("scans", []) if s["mode"] == mode]
        elif check.id.startswith(f"rec.{mode}.camera"):
            scans = [check.result.get("facts") or {}]
        else:
            continue
        for s in scans:
            if not s.get("line_rate_hz"):
                continue
            hz, exposure = s.get("camera_hz"), s.get("exposure_ms")
            expected = min(float(hz), 1000.0 / float(exposure)) if hz and exposure else (float(hz) if hz else None)
            found.append((check, float(s["line_rate_hz"]), expected))
    return found


def run_throughput(check: Check, checks: list) -> None:
    """The absolute criterion: relative A/B alone passes a system where both modes are too slow."""
    mode = check.id.rsplit(".", 1)[1]
    scans = camera_scans(checks, mode)
    judged = [(c, rate, expected) for c, rate, expected in scans if expected]
    check.result = {"minimum_share": THROUGHPUT_MIN,
                    "judged": [{"check": c.id, "line_rate_hz": rate, "configured_hz": expected} for c, rate, expected in scans]}
    check.shortened = "; ".join(sorted({c.shortened for c, _, _ in scans if c.shortened}))
    worst = min(judged, key=lambda s: s[1] / s[2], default=None)
    faster = [(c, rate, expected) for c, rate, expected in judged if rate > (2 - THROUGHPUT_MIN + 0.01) * expected]
    figure = "" if worst is None else (f"lowest {worst[1]:.1f} of {worst[2]:.1f} Hz configured "
                                       f"({worst[1] / worst[2]:.1%}) in {worst[0].id}")
    missing = [name for name, seen in (("ab.camera.off", any(c.id == "ab.camera.off" for c, _, _ in judged)),
                                       (f"rec.{mode}.camera", any(c.id == f"rec.{mode}.camera" for c, _, _ in judged)))
               if not seen]
    if worst is not None and worst[1] < THROUGHPUT_MIN * worst[2]:
        check.status, check.note = FAIL, f"{figure}; {len(judged)} scans"
    elif not scans:
        check.status, check.note = BLOCKED, "no camera scan was measured in this run"
    elif len(judged) < len(scans) or not judged:
        check.status, check.note = BLOCKED, "the camera does not report its frame rate: nothing absolute to compare with"
    elif faster:                    # a value left over from other settings would let a slow system through
        c, rate, expected = faster[0]
        check.status, check.note = BLOCKED, (f"{c.id} ran at {rate:.1f} Hz, above the {expected:.1f} Hz the camera reports: "
                                             "that is not its configuration")
    elif missing:
        check.status, check.note = BLOCKED, f"{figure}; not measured: {', '.join(missing)}"
    else:
        check.status, check.note = PASS, f"{figure}; {len(judged)} scans"


def judge_report(check: Check, done: dict, run_dir: Path) -> None:
    """Extra verdicts from a tool's own JSON report (the numbers are the tool's; the limits are docs 8.1.7)."""
    reports = run_dir / "reports"
    if check.tool == "journal_stress.py" or check.tool in ("display_latency.py", "ring_stress.py"):
        data = last_json(done["stdout"])
        if data:
            check.result["report"] = data
    if check.tool == "process_ab.py":
        path = reports / f"{check.id}.json"
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        scans = [dict(s, mode=r["mode"]) for r in data["runs"] for s in r["scans"]]
        check.result["scans"] = scans
        lost = [s["lost_frames"] for s in scans if s["mode"] == "process" and s["lost_frames"] is not None]
        sat = [(s.get("journal") or {}).get("sat_dropped") for s in scans if (s.get("journal") or {}).get("sat_dropped")]
        rate = {m: [s["line_rate_hz"] for s in scans if s["mode"] == m and s["line_rate_hz"]] for m in ("thread", "process")}
        notes = [f"{sum(s['complete'] for s in scans)}/{len(scans)} scans complete",
                 "frames lost (process): " + (str(sum(lost)) if lost else "not countable")]
        problems = []
        if not all(s["complete"] for s in scans):
            problems.append("incomplete scans")
        if lost and sum(lost):
            problems.append("process mode lost frames")
        if sat:
            problems.append("saturation records dropped (journal arena)")
        if rate["thread"] and rate["process"]:
            thread, process = sum(rate["thread"]) / len(rate["thread"]), sum(rate["process"]) / len(rate["process"])
            notes.append(f"line rate thread {thread:.1f} / process {process:.1f} Hz")
            if not check.id.endswith(".on") and process < 0.95 * thread:
                problems.append("process mode more than 5 % below thread mode")
        check.note = "; ".join(problems + notes)
        if problems:
            check.status = FAIL
    if check.tool == "process_recording_check.py":
        path = reports / f"{check.id}.json"
        if path.exists():
            check.result["facts"] = json.loads(path.read_text(encoding="utf-8")).get("facts", {})
        if check.id.startswith("rec.thread."):
            compare_modes(check, run_dir)
    if check.tool == "process_memory_check.py":
        path = next((Path(a) for a in check.args if a.endswith(".json")), None)
        if path and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            check.result["memory"] = data
            rows = data.get("scans") or []
            if rows:
                extra = max(r["journal_mb"] + r["display_ring_mb"] + r["blob_pool_mb"] for r in rows)
                check.note = (f"journal+ring+blobs <= {extra:.0f} MB, drift {data.get('drift_mb_from_scan_2_to_last')} MB, "
                              f"all counters back to zero: {all(r['clean'] for r in rows)}")
                if extra > 64 + 0.001 * (check.result.get("ram_available_mb") or 0) * 10:
                    check.status, check.note = FAIL, "infrastructure memory above its margin: " + check.note


def run_tool(check: Check, env: dict, args, run_dir: Path, guard: ConfigGuard) -> None:
    load = []
    if check.free_stage:
        guard.force("config/scan.json", stage_type="free")
    cam = env.get("camera") or {}
    moved_cti = cam.get("backend") == "genicam" and cam.get("cti_path") != cam.get("configured_cti")
    if cam.get("ok") and (cam.get("backend") != cam.get("configured") or moved_cti):
        guard.force("config/camera.json", camera_backend=cam["backend"], cti_path=cam.get("cti_path"))
    try:
        if check.info == "load":
            busy = max(1, (os.cpu_count() or 2) - 1)
            spin = f"import time\nend = time.time() + {check.timeout}\nwhile time.time() < end: pass"    # ends by itself
            load = [subprocess.Popen([args.python, "-c", spin]) for _ in range(busy)]
        done = execute([args.python, *check.args], clean_env(check.env), check.timeout,
                       run_dir / "logs" / f"{check.id}.out.log", run_dir / "logs" / f"{check.id}.err.log")
    finally:
        for proc in load:
            proc.kill()
    check.result = {k: done[k] for k in ("code", "seconds", "leftover_processes", "leaked_shm", "system_ram_peak_delta_mb")}
    check.result["ram_available_mb"] = round(env.get("_ram_available", 0) / 2 ** 20)
    locks = re.findall(r"lock (not locked|partly locked|locked|off)\b", done["stderr"] + done["stdout"])
    if locks:
        check.result["memory_lock"] = sorted(set(locks))
    tail = [line for line in (done["stdout"] + done["stderr"]).splitlines() if line.strip()]
    if done["timed_out"]:
        check.status, check.note = FAIL, f"timeout after {check.timeout} s"
    elif done["code"] == 0:
        check.status, check.note = PASS, ""
    else:
        sdk = tool_sdk(done["stdout"], done["stderr"])
        if sdk:
            check.status, check.note = BLOCKED, f"needs {sdk}"
        else:
            failed = [line for line in tail if line.startswith(("FAIL", "ERROR", "worker failed", "NOT"))]
            check.status, check.note = FAIL, f"exit code {done['code']}: " + " | ".join((failed or tail[-2:])[:3])[:300]
            if check.tool == "module_audit.py" and known_audit(done["stdout"], done["stderr"]):
                check.note, check.result["known"] = "R2 of modules/radiometric: known at the baseline", True
    try:
        judge_report(check, done, run_dir)
    except Exception as exc:
        check.status, check.note = FAIL, f"its report cannot be read: {type(exc).__name__}: {exc}"
    left_behind(check, done)


# ══════════════════════════════════════════════════════════════
#  reports
# ══════════════════════════════════════════════════════════════

def combine(statuses: list) -> str:
    for status in (FAIL, BLOCKED, SKIP):
        if status in statuses:
            return status
    return PASS if statuses else BLOCKED


def row_status(row: dict, record: dict | None, env: dict) -> str:
    """Status of a section 8.1 / 8.2 row from its automated evidence and, for a part done by hand, the recorded result.
    A recorded result completes the automated evidence; it never replaces evidence that did not pass."""
    status = row["automated"]
    if row.get("manual"):
        result = record and record["result"]
        if result == FAIL:
            status = FAIL
        elif status == PASS:
            status = result or BLOCKED
    if status == PASS and row["section"] == "8.1" and not env.get("jetson"):
        status = SKIP
    return status


def coverage(checks: list, env: dict, expected: list, quick: bool) -> dict:
    """Every row of sections 8.1 and 8.2 of the architecture document with the status of its evidence.

    ``expected`` are the ids of the full (not quick, not selected) run: evidence with some of them missing, or from a
    quick run, is at best BLOCKED."""

    def evidence_of(patterns):
        used = [c for c in checks if any(fnmatch.fnmatch(c.id, p) for p in patterns)]
        status = combine([c.status or BLOCKED for c in used]) if used else BLOCKED
        wanted = {i for i in expected if any(fnmatch.fnmatch(i, p) for p in patterns)}
        missing = wanted - {c.id for c in used}
        partial = "quick run: short durations" if quick else (f"{len(missing)} of {len(wanted)} checks not run" if missing else "")
        if not quick:
            partial = "; ".join([partial] * bool(partial) + [f"shortened {c.shortened}" for c in used if c.shortened])
        if status == PASS and (partial or not used):
            status = BLOCKED
        return used, status, partial
    text = read(DOC)
    out = {}
    manual_rows = 0
    for key, table, start in (("8.1", COVERAGE_81, "## 8.1 "), ("8.2", COVERAGE_82, "### 8.2 ")):
        a = text.find(start)
        heading = re.compile(r"^#{2,3} ", re.M).search(text, a + len(start)) if a >= 0 else None     # the section ends here
        rows = []
        lines = [ln for ln in text[a:heading.start() if heading else len(text)].splitlines() if ln.startswith("|")] if a >= 0 else []
        for line in lines[2:]:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            entry = next((e for e in table if e[0] in line), None)
            name = (cells[0] + " - " + cells[1]) if key == "8.1" else cells[0]
            if entry is None:
                rows.append({"row": name, "status": BLOCKED, "checks": [], "note": "the runner has no check for this row"})
                continue
            _, patterns, manual = entry
            used, evidence, partial = evidence_of(patterns)
            notes = [partial] if partial else []
            row = {"row": name, "section": key, "evidence": evidence, "checks": [c.id for c in used], "manual": manual,
                   "automated": evidence if patterns else PASS}          # nothing automated to wait for
            if manual:
                manual_rows += 1
                row["id"] = f"M{manual_rows}"
                notes.append("by hand: " + manual)
            if key == "8.1" and not env.get("jetson"):
                notes.append(f"evidence on {env.get('platform')} only ({evidence}); closes on a Jetson")
            row["note"] = "; ".join(notes)
            row["status"] = row_status(row, None, env)
            rows.append(row)
        for entry in table:                 # a row the runner knows and the document lacks: never silently dropped
            if not any(entry[0] in line for line in lines):
                rows.append({"row": f"not in docs/{DOC.name}: {entry[0]}", "status": BLOCKED, "checks": [],
                             "note": "the document has no such row (an old or different copy of it?)"})
        out[key] = rows
    out["known_issues"] = []
    for name, patterns, note in KNOWN_ISSUES:
        used, status, partial = evidence_of(patterns)
        out["known_issues"].append({"issue": name, "status": status, "checks": [c.id for c in used],
                                    "note": "; ".join(n for n in (partial, note) if n)})
    return out


BENCH_COLUMNS = ["check", "platform", "python", "mode", "raw", "blas_threads", "complete", "lines", "line_rate_hz",
                 "lost_frames", "lost_by", "recorder_p50_us", "recorder_p99_us", "recorder_max_us", "processing_p50_us",
                 "processing_p99_us", "processing_max_us", "visible_p50_ms", "visible_p99_ms", "visible_max_ms",
                 "gui_lag_p99_ms", "gui_lag_max_ms", "gui_cpu_pct", "child_cpu_pct", "total_cpu_pct", "rss_gui_mb",
                 "rss_child_mb", "rss_total_mb", "display_fps", "finish_scan_s"]


def bench_rows(checks: list, env: dict) -> list:
    rows = []
    for check in checks:
        for s in check.result.get("scans", []):
            rec, proc, vis, lag = (s.get(k) or {} for k in ("recorder_us", "processing_us", "visible_ms", "gui_lag_ms"))
            rows.append({"check": check.id, "platform": env["platform"], "python": env["python"], "mode": s["mode"],
                         "raw": int(s["raw"]), "blas_threads": check.env.get("HSI_ACQ_BLAS_THREADS", "default"),
                         "complete": int(s["complete"]), "lines": s["lines"], "line_rate_hz": s["line_rate_hz"],
                         "lost_frames": "not countable" if s["lost_frames"] is None else s["lost_frames"],
                         "lost_by": s.get("lost_by") or "", "recorder_p50_us": rec.get("p50"), "recorder_p99_us": rec.get("p99"),
                         "recorder_max_us": rec.get("max"), "processing_p50_us": proc.get("p50"),
                         "processing_p99_us": proc.get("p99"), "processing_max_us": proc.get("max"),
                         "visible_p50_ms": vis.get("p50"), "visible_p99_ms": vis.get("p99"), "visible_max_ms": vis.get("max"),
                         "gui_lag_p99_ms": lag.get("p99"), "gui_lag_max_ms": lag.get("max"), "gui_cpu_pct": s["gui_cpu_pct"],
                         "child_cpu_pct": s["child_cpu_pct"], "total_cpu_pct": round(s["gui_cpu_pct"] + s["child_cpu_pct"], 1),
                         "rss_gui_mb": s["rss_gui_mb"], "rss_child_mb": s["rss_child_mb"],
                         "rss_total_mb": s["rss_gui_mb"] + s["rss_child_mb"], "display_fps": s["display_fps"],
                         "finish_scan_s": s["finish_scan_s"]})
    return rows


def latency_rows(checks: list) -> list:
    rows = []
    for check in checks:
        data = check.result.get("report") or {}
        if check.id.startswith("latency.display"):
            for key in ("publish_us", "wakeup_us", "display_us"):
                if data.get(key):
                    rows.append({"check": check.id, "measure": key[:-3], "unit": "us", **{k: data[key].get(k) for k in ("p50", "p99", "max")}})
        if check.id == "latency.journal":
            result = data.get("result") or {}
            writer, readers = result.get("writer") or {}, result.get("readers") or [{}]
            for measure, value in [*((k, writer.get(k)) for k in ("stage", "publish", "lock_wait")),
                                   ("visibility", readers[0].get("visibility"))]:
                if value and "p99_us" in value:
                    rows.append({"check": check.id, "measure": measure, "unit": "us", "p50": value.get("p50_us"),
                                 "p99": value.get("p99_us"), "max": value.get("max_us")})
    for row in bench_rows(checks, {"platform": "", "python": ""}):
        if row["visible_p50_ms"] is not None:
            rows.append({"check": row["check"], "measure": "host stamp to GUI visibility", "unit": "ms",
                         "p50": row["visible_p50_ms"], "p99": row["visible_p99_ms"], "max": row["visible_max_ms"]})
    return rows


def median(values):
    values = sorted(v for v in values if isinstance(v, (int, float)))
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        value = round(value, 2)
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown(env: dict, args, checks: list, cover: dict, verdict: str, seconds: float) -> str:
    cam = env.get("camera") or {}
    out = [f"# Phase 2 validation: {verdict}", "",
           f"- commit `{env.get('git_commit')}` ({env.get('git_branch')}){', **working tree modified**' if env.get('git_dirty') else ''}",
           f"- {env.get('time')}, {env['platform']} ({env.get('os')}) {env.get('device_model') or ''} {env.get('l4t') or ''}",
           f"- Python {env.get('python')}, {env.get('cpus')} CPUs, RAM {env.get('ram_available_gb')} of {env.get('ram_total_gb')} GB free",
           f"- camera: {cam.get('model')} ({cam.get('backend')}"
           f"{'; config says ' + cam['configured'] if cam.get('configured') != cam.get('backend') else ''}) "
           f"{cam.get('width')}x{cam.get('height')}" if cam.get("ok") else f"- camera: **none** ({cam.get('error')})",
           f"- CUDA devices: {env.get('cuda_devices')}; shared memory: {env.get('shm_backend')}",
           f"- source hash `{env.get('source_hash')}`"
           f"{'; diff of the modified tree in `source/`' if env.get('source_patch') else ''}",
           f"- profile: **{profile_of(env, args.quick)}**"
           f"{' (short durations: not a production measurement)' if args.quick else ''}"
           f"{'; selection: ' + ' '.join(args.only) if args.only else ''}; took {seconds / 60:.1f} min", ""]
    counted = [c for c in checks if not c.informational]
    totals = {s: sum(c.status == s for c in counted) for s in (PASS, FAIL, SKIP, BLOCKED)}
    out += [f"**Checks:** {totals[PASS]} PASS, {totals[FAIL]} FAIL "
            f"({sum(bool(c.result.get('known')) for c in counted)} of them known), {totals[SKIP]} SKIP, {totals[BLOCKED]} BLOCKED. "
            f"SKIP and BLOCKED are not passes.", "",
            f"**Tests inside the test files:** {sum(c.result.get('passed', 0) for c in counted)} passed, "
            f"{sum(c.result.get('failed', 0) + c.result.get('errors', 0) for c in counted)} failed, "
            f"{sum(c.result.get('skipped', 0) for c in counted)} skipped.", ""]
    attention = [c for c in checks if c.status != PASS]
    if attention:
        out += ["## Not passed", "", "| status | check | what |", "|---|---|---|"]
        out += [f"| {c.status}{' (known)' if c.result.get('known') else ''}{' (probe)' if c.informational else ''} "
                f"| `{c.id}` | {cell(c.note)} |" for c in sorted(attention, key=lambda c: (c.status != FAIL, c.status, c.id))]
        out.append("")
    for key, title in (("8.1", "Section 8.1: pending Orin validation"), ("8.2", "Section 8.2: before production")):
        out += [f"## {title}", "", "| status | by hand | item | checks | notes |", "|---|---|---|---|---|"]
        out += [f"| {r['status']} | {r.get('id', '')} | {cell(r['row'])[:150]} | {cell(', '.join(r['checks'][:6]))} "
                f"| {cell(r['note'])} |" for r in cover[key]]
        out.append("")
    records = cover.get("manual_records") or []
    if records:
        out += ["## Manual results (recorded after the run; the latest of an item counts)", "",
                "| item | result | when | by | commit | note |", "|---|---|---|---|---|---|"]
        out += [f"| {m['item']} | {m['result']} | {m['time']} | {cell(m.get('by') or '-')} | {cell(m.get('commit'))} "
                f"| {cell(m['note'])} |" for m in records]
        out.append("")
    out += ["## Known issues (kept open)", "", "| evidence | issue | checks | note |", "|---|---|---|---|"]
    out += [f"| {r['status']} | {r['issue']} | {cell(', '.join(r['checks'][:5]))} | {cell(r['note'])} |" for r in cover["known_issues"]]
    out.append("")
    rows = bench_rows(checks, env)
    if rows:
        metrics = ["line_rate_hz", "lost_frames", "recorder_p99_us", "processing_p99_us", "visible_p99_ms", "gui_lag_p99_ms",
                   "total_cpu_pct", "rss_total_mb", "display_fps", "finish_scan_s"]
        out += ["## A/B (medians per scan; CPU = both processes; RSS counts shared pages twice)", "",
                "| check | mode | scans | " + " | ".join(metrics) + " |", "|---" * (len(metrics) + 3) + "|"]
        for check_id, mode in sorted({(r["check"], r["mode"]) for r in rows}):
            group = [r for r in rows if r["check"] == check_id and r["mode"] == mode]
            values = []
            for metric in metrics:
                if metric == "lost_frames":
                    counted_lost = [r[metric] for r in group if isinstance(r[metric], int)]
                    values.append(str(sum(counted_lost)) if counted_lost else "not countable")
                else:
                    values.append(cell(median(r[metric] for r in group)))
            out.append(f"| {check_id} | {mode} | {len(group)} | " + " | ".join(values) + " |")
        out.append("")
    memory = [c for c in checks if c.result.get("memory")]
    if memory:
        out += ["## Memory accounting (MB, largest scan of each run)", "",
                "| check | journal | record | raw | display ring | blob pool | drift |", "|---|---|---|---|---|---|---|"]
        for c in memory:
            scans = c.result["memory"].get("scans") or []
            if scans:
                big = {k: max(s[k] for s in scans) for k in ("journal_mb", "record_mb", "raw_mb", "display_ring_mb", "blob_pool_mb")}
                out.append(f"| {c.id} | {big['journal_mb']} | {big['record_mb']} | {big['raw_mb']} | {big['display_ring_mb']} | "
                           f"{big['blob_pool_mb']} | {cell(c.result['memory'].get('drift_mb_from_scan_2_to_last'))} |")
        out.append("")
    out += ["## All checks", "", "| status | check | seconds | what | note |", "|---|---|---|---|---|"]
    out += [f"| {c.status} | `{c.id}` | {c.result.get('seconds', '')} | {cell(c.title)} | {cell(c.note)[:220]} |" for c in checks]
    out += ["", "## Criteria", "",
            "- a test file passes when every test that applies here passes; a tool when it exits 0 and leaves no process or "
            "shared memory behind",
            "- A/B: every scan complete, no lost frame in process mode (when countable), Keep Spectrogram off: process-mode "
            "line rate not more than 5 % below thread mode; the other numbers are measurements, compare them with docs 8.1.7",
            f"- absolute throughput: every camera scan at least {THROUGHPUT_MIN:.0%} of the frame rate the camera is "
            "configured for (BLOCKED when the camera does not report it)",
            "- a section 8.1 row closes only on a Jetson; rows with a part no check can do stay BLOCKED until its result is "
            "recorded with --record",
            "- thread mode stays the default and process mode opt-in until production validation on the Orin passes"]
    return "\n".join(out) + "\n"


def profile_of(env: dict, quick: bool) -> str:
    return "quick" if quick else "production" if env.get("jetson") else "development"


def judge_run(checks: list, cover: dict, args) -> tuple:
    """``(new failures, verdict, exit code)`` of the checks and the coverage rows."""
    counted = [c for c in checks if not c.informational]
    rows = [r for k in ("8.1", "8.2") for r in cover[k]]
    failed = [c.id for c in counted if c.status == FAIL and not c.result.get("known")]
    failed += [f"{r['id']} (recorded by hand)" for r in rows
               if r["status"] == FAIL and r.get("id") and r["automated"] != FAIL]
    incomplete = any(c.status != PASS for c in counted) or any(r["status"] != PASS for r in rows) \
        or bool(args.only) or args.quick
    return (failed, *(("FAIL", 1) if failed else ("INCOMPLETE", 3) if incomplete else ("PASS", 0)))


# ══════════════════════════════════════════════════════════════
#  what was validated: source hash and diff
# ══════════════════════════════════════════════════════════════

def git_bytes(*args) -> bytes:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, timeout=60).stdout
    except Exception:
        return b""


def file_digest(path: Path) -> str:
    """sha256 of a text file with LF line endings, so that Windows and Linux checkouts of one commit agree."""
    try:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    except OSError:
        return "missing"


def record_source(run_dir: Path) -> dict:
    """Write ``source/``: a digest of every Python file (tracked or not) and, for a modified tree, the diff against HEAD."""
    def listed(*args):
        return [p for p in git_bytes("ls-files", "-z", *args).decode("utf-8", "replace").split("\0") if p]
    tracked = listed("--", "*.py")
    extra = sorted(set(listed("--others", "--exclude-standard")                        # new files
                       + [p for p in listed("--others", "--ignored", "--exclude-standard", "--", "tools", "tests", "modules",
                                            "controllers", "windows") if p.endswith(".py")]) - {""})
    extra = [p for p in extra if not p.startswith("validation_runs/")]
    names = sorted(set(tracked) | {p for p in extra if p.endswith(".py")})
    if not names:                                              # a copy without git
        names = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.py")
                       if "validation_runs" not in p.parts and "__pycache__" not in p.parts)
    digests = [f"{file_digest(ROOT / name)}  {name}" for name in names]
    folder = run_dir / "source"
    folder.mkdir(parents=True, exist_ok=True)
    listing = "\n".join(digests) + "\n"
    (folder / "files.sha256").write_text(listing, encoding="utf-8")
    patch = git_bytes("diff", "HEAD")
    modified = bool(patch.strip() or extra)
    if modified:
        (folder / "working_tree.patch").write_bytes(patch)
        (folder / "untracked.sha256").write_text("".join(f"{file_digest(ROOT / p)}  {p}\n" for p in extra), encoding="utf-8")
    return {"source_hash": hashlib.sha256(listing.encode()).hexdigest()[:16], "source_patch": modified,
            "source_files": len(names)}


# ══════════════════════════════════════════════════════════════
#  results recorded by hand, after the run
# ══════════════════════════════════════════════════════════════

def record_manual(run_dir: Path, item: str | None, result: str | None, note: str | None, by: str | None) -> int:
    """Add one manual result to a finished run and rewrite its summary and results (nothing is run again)."""
    path = run_dir / "results.json"
    if not path.exists():
        say(f"no results.json in {run_dir}")
        return 2
    data = json.loads(path.read_text(encoding="utf-8"))
    cover, env = data["coverage"], data["environment"]
    rows = {r["id"]: r for k in ("8.1", "8.2") for r in cover[k] if r.get("id")}
    records = cover.get("manual_records") or []
    if item is None:
        latest = {m["item"]: m for m in records}
        for key, row in rows.items():
            done = latest.get(key)
            say(f"  {key:<4} {row['status']:<8} {row['row'][:90]}")
            say(f"       by hand: {row['manual']}" + (f"   [recorded {done['result']} {done['time']}]" if done else ""))
        say(f"{len(rows)} items: --record {run_dir.name} --item ID --result PASS|FAIL|SKIP|BLOCKED --note \"what was seen\"")
        return 0
    if data["verdict"].startswith("RUNNING"):
        say("this run did not finish: record after it has, or run it again")
        return 2
    if item not in rows or (result or "").upper() not in (PASS, FAIL, SKIP, BLOCKED) or not (note or "").strip():
        say(f"need --item (one of {', '.join(rows)}), --result PASS|FAIL|SKIP|BLOCKED and --note")
        return 2
    records.append({"item": item, "row": rows[item]["row"], "result": result.upper(), "note": note.strip(),
                    "by": by, "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                    "commit": git("rev-parse", "--short", "HEAD")})
    cover["manual_records"] = records
    latest = {m["item"]: m for m in records}
    for key, row in rows.items():
        row["status"] = row_status(row, latest.get(key), env)
    checks = []
    for c in data["checks"]:
        check = Check(c["id"], c["title"], "recorded", env=c["env"], informational=c["informational"])
        check.status, check.note, check.result = c["status"], c["note"], c["result"]
        checks.append(check)
    args = argparse.Namespace(quick=data["quick"], only=data["only"])
    failed, verdict, code = judge_run(checks, cover, args)
    if data["verdict"] == "INTERRUPTED":
        verdict, code = "INTERRUPTED", 130
    data.update(verdict=verdict, exit_code=code, new_failures=failed)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    (run_dir / "summary.md").write_text(markdown(env, args, checks, cover, verdict, data["seconds"]), encoding="utf-8")
    say(f"recorded {item} {result.upper()}: the row is {rows[item]['status']}, the run is {verdict}")
    commit = str(env.get("git_commit") or "")
    if commit and not commit.startswith(records[-1]["commit"]):
        say(f"  note: the run validated commit {commit[:7]}, this checkout is at {records[-1]['commit']}")
    return 0


def write_reports(run_dir: Path, env: dict, args, checks: list, seconds: float, expected: list,
                  interrupted: bool = False, running: bool = False) -> tuple:
    if running:                             # a runner that dies must not leave a report that reads as finished
        checks = [c if c.status else copy.copy(c) for c in checks]
    for check in checks:
        if check.status is None:
            check.status, check.note = BLOCKED, "interrupted before it ran" if interrupted else "not run yet"
    cover = coverage(checks, env, expected, args.quick)
    new_failures, verdict, code = judge_run(checks, cover, args)
    if interrupted:
        verdict, code = "INTERRUPTED", 130
    elif running:
        verdict, code = "RUNNING (not finished: the runner stopped here if nothing is running)", 3
    public = {k: v for k, v in env.items() if not k.startswith("_")}
    data = {"verdict": verdict, "exit_code": code, "profile": profile_of(env, args.quick), "quick": args.quick,
            "only": args.only, "environment": public, "seconds": round(seconds), "new_failures": new_failures,
            "checks": [{"id": c.id, "title": c.title, "status": c.status, "note": c.note, "informational": c.informational,
                        "env": c.env, "result": c.result} for c in checks],
            "coverage": cover}
    (run_dir / "results.json").write_text(json.dumps(data, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    (run_dir / "summary.md").write_text(markdown(env, args, checks, cover, verdict, seconds), encoding="utf-8")
    for name, rows, columns in (("benchmark.csv", bench_rows(checks, env), BENCH_COLUMNS),
                                ("latency.csv", latency_rows(checks), ["check", "measure", "unit", "p50", "p99", "max"])):
        with open(run_dir / name, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    return verdict, code


# ══════════════════════════════════════════════════════════════
#  main
# ══════════════════════════════════════════════════════════════

def selected(check: Check, patterns: list) -> bool:
    if not patterns:
        return True
    return any(fnmatch.fnmatch(check.id, p) or check.group == p for p in patterns)


def take_lock() -> Path:
    """One validation at a time (two would fight for the camera and the configuration)."""
    RUNS.mkdir(exist_ok=True)
    lock = RUNS / ".lock"
    if lock.exists():
        try:
            import psutil
            pid = int(lock.read_text())
            if pid != os.getpid() and psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower():
                raise SystemExit(f"another validation run is active (process {pid}); remove {lock} if it is not")
        except (ImportError, ValueError):
            pass
    lock.write_text(str(os.getpid()))
    return lock


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="short durations (never a PASS verdict)")
    ap.add_argument("--only", action="append", default=[], help="check id, glob or group (repeatable)")
    ap.add_argument("--list", action="store_true", help="show the checks and stop")
    ap.add_argument("--python", default=sys.executable, help="interpreter the checks run with")
    ap.add_argument("--out", default=None, help="folder of this run's reports")
    ap.add_argument("--no-camera", action="store_true", help="do not touch the camera (its checks are BLOCKED)")
    ap.add_argument("--allow-stage-motion", action="store_true", help="also run the check that turns the physical stage")
    ap.add_argument("--record", metavar="RUN", default=None,
                    help="folder (or name under validation_runs/) of a finished run: list or add manual results")
    ap.add_argument("--item", default=None, help="manual item id (M1...), with --record")
    ap.add_argument("--result", default=None, help="PASS, FAIL, SKIP or BLOCKED, with --item")
    ap.add_argument("--note", default=None, help="what was done and seen, with --item")
    ap.add_argument("--by", default=None, help="who did it, with --item")
    args = ap.parse_args(argv)

    if args.record:
        folder = Path(args.record)
        return record_manual((folder if folder.is_dir() else RUNS / args.record).resolve(),
                             args.item, args.result, args.note, args.by)

    interrupt_on_signals()
    lock = take_lock()
    guard = None
    try:
        repaired = ConfigGuard.repair_previous()
        if repaired:
            say(repaired)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path(args.out).resolve() if args.out else RUNS / f"{stamp}_{git('rev-parse', '--short', 'HEAD') or 'nogit'}"
        say("detecting the platform, Python, CUDA, shared memory and camera ...")
        env = detect(args.python, camera=not args.no_camera)
        cam = env.get("camera") or {}
        say(f"  {env['platform']}, Python {env.get('python')}, RAM free {env.get('ram_available_gb')} GB, "
            f"CUDA {env.get('cuda_devices')}, {env.get('shm_backend')}, camera "
            f"{(cam.get('model') or cam.get('backend')) if cam.get('ok') else 'none (' + str(cam.get('error'))[:100] + ')'}")
        say(f"  profile: {profile_of(env, args.quick)}" + (" (Jetson detected)" if env.get("jetson") else ""))
        text = read(DOC)
        lacking = sum(entry[0] not in text for table in (COVERAGE_81, COVERAGE_82) for entry in table)
        if lacking:
            say(f"  WARNING: docs/{DOC.name} lacks {lacking} rows the runner knows: an old copy? Section 8 stays BLOCKED")
        if "pytest" in env.get("missing", []):
            say("  pytest is not installed for this interpreter: the test files are BLOCKED")
        if cam.get("ok") and not args.list:
            say("  cap the lens: the recording checks capture a dark reference and fail if light reaches the sensor")
        checks = [c for c in build_checks(env, args, run_dir) if selected(c, args.only)]
        expected = [c.id for c in build_checks(env, argparse.Namespace(**{**vars(args), "quick": False}), run_dir)]
        if not checks:
            say("no check matches --only")
            return 2
        if args.list:
            for c in checks:
                why = unmet(c, env)
                say(f"  {c.id:<34} {c.title}" + (f"   [{why[0]}: {why[1]}]" if why else ""))
            say(f"{len(checks)} checks")
            return 0
        for folder in ("logs", "junit", "reports"):
            (run_dir / folder).mkdir(parents=True, exist_ok=True)
        env.update(record_source(run_dir))                  # before any check touches the configuration
        say(f"{len(checks)} checks -> {run_dir}   (source {env['source_hash']}"
            f"{', modified tree: diff saved' if env['source_patch'] else ''})")
        guard = ConfigGuard(run_dir)
        started = time.perf_counter()
        interrupted = False
        try:
            for index, check in enumerate(checks, 1):
                prefix = f"[{index:>3}/{len(checks)}]"
                why = unmet(check, env)
                if why is None and check.kind == "pytest" and "pytest" in env.get("missing", []):
                    why = BLOCKED, "pytest is not installed"
                if why:
                    check.status, check.note = why
                else:
                    say(f"{prefix} run      {check.id}  (limit {check.timeout // 60} min)")
                    try:
                        if check.kind == "env":
                            run_env_check(check, env)
                        elif check.kind == "pytest":
                            run_pytest(check, env, args, run_dir)
                        elif check.kind == "derived":
                            run_throughput(check, checks)
                        else:
                            run_tool(check, env, args, run_dir, guard)
                    except KeyboardInterrupt:
                        check.status, check.note = BLOCKED, "interrupted while it ran"
                        raise
                    except Exception as exc:              # one check never takes the run down
                        check.status, check.note = FAIL, f"the runner failed: {type(exc).__name__}: {exc}"
                    finally:
                        restored = guard.restore(check.id)
                        if restored:
                            check.result["configuration_restored"] = restored
                        if guard.failed:
                            check.status, check.result["known"] = FAIL, False
                            check.note = f"configuration not restored: {guard.failed}; {check.note}"
                        # a native crash is named even under a PASS; a stall dump only where something failed
                        files, crashed = stack_dumps(app_log_dir(run_dir, check.id))
                        if crashed or (files and check.status == FAIL):
                            check.result["stack_dumps"] = files
                            what = "native crash recorded" if crashed else "stacks"
                            check.note = f"{check.note}; {what} in app_logs/{check.id}".lstrip("; ")
                        if check.status == FAIL and (run_dir / "logs" / f"{check.id}.crash.log").is_file():
                            check.note = f"{check.note}; stacks in logs/{check.id}.crash.log".lstrip("; ")
                known = " (known)" if check.result.get("known") else ""
                took = f"{check.result['seconds']} s" if "seconds" in check.result else ""
                say(f"{prefix} {check.status + known:<8} {check.id}  {took}  {check.note[:150]}")
                if not why and check.kind != "env":
                    write_reports(run_dir, env, args, checks, time.perf_counter() - started, expected,
                                  running=True)                                     # survives a crash
        except KeyboardInterrupt:
            interrupted = True
            say("interrupted: restoring the configuration and writing what there is")
        guard.restore("end")
        guard.done()
        if guard.failed:
            say(f"NOT restored: {guard.failed}\n  originals are in {guard.backup}; the next run tries again")
        seconds = time.perf_counter() - started
        verdict, code = write_reports(run_dir, env, args, checks, seconds, expected, interrupted)
        counted = [c for c in checks if not c.informational]
        say("")
        say(f"{verdict}: " + ", ".join(f"{sum(c.status == s for c in counted)} {s}" for s in (PASS, FAIL, SKIP, BLOCKED))
            + f" in {seconds / 60:.1f} min")
        say(f"summary: {run_dir / 'summary.md'}")
        return code
    finally:
        if guard is not None and guard.POINTER.exists():
            guard.restore("end")
            guard.done()
        try:
            lock.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
