"""The validation runner itself (``tools/phase2_validate.py``): verdicts, timeout, interrupt, restoration, records.

Everything runs in a temporary tree: the real ``config/``, ``camera_profiles/`` and ``validation_runs/`` are never
touched, and no camera, stage or Qt is needed. Python 3.8+ (also runs in the WSL checkout used for Linux checks).
"""
import importlib.util
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[1] / "tools" / "phase2_validate.py"
WINDOWS = os.name == "nt"


def load():
    spec = importlib.util.spec_from_file_location("phase2_validate_under_test", str(RUNNER))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def point_at(module, root):
    module.ROOT = root
    module.RUNS = root / "validation_runs"
    module.ConfigGuard.POINTER = module.RUNS / ".unrestored"


@pytest.fixture
def runner(tmp_path):
    module = load()
    for folder in ("config", "tests", "tools", "validation_runs"):
        (tmp_path / folder).mkdir()
    (tmp_path / "config" / "scan.json").write_text('{"stage_type": "rotation"}', encoding="utf-8")
    point_at(module, tmp_path)
    return module


def run_dir(module, name="run"):
    folder = module.RUNS / name
    for sub in ("logs", "junit", "reports"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    return folder


class Args:
    python, quick, only = sys.executable, False, []


# ── known failures never cover a new one ──────────────────────

KNOWN = "Left contains 2 more items, first extra item: 'Focus Map (bar target)'"
KNOWN_NAME = "test_every_registered_module_opens_inside_the_shell"


def pytest_check(module, body):
    (module.ROOT / "tests" / "test_app_smoke.py").write_text(textwrap.dedent(body), encoding="utf-8")
    check = module.Check("suite.app_smoke", "t", "pytest", files=["app_smoke"], timeout=120)
    module.run_pytest(check, {}, Args(), run_dir(module))
    return check


def test_only_the_accepted_failure_is_known(runner):
    check = pytest_check(runner, f"""
        def {KNOWN_NAME}():
            raise AssertionError({KNOWN!r})

        def test_fine():
            pass
    """)
    assert check.status == runner.FAIL and check.result["known"], check.note


@pytest.mark.parametrize("extra", [
    "def test_new():\n    assert 1 == 2\n",
    "def test_new():\n    raise RuntimeError('broke')\n",
    "import pytest\n@pytest.fixture\ndef bad():\n    raise OSError('x')\ndef test_new(bad):\n    pass\n",
])
def test_a_new_failure_beside_a_known_one_is_new(runner, extra):
    check = pytest_check(runner, f"def {KNOWN_NAME}():\n    raise AssertionError({KNOWN!r})\n\n{extra}")
    assert check.status == runner.FAIL and not check.result.get("known"), check.note
    assert [n.split("::")[-1] for n in check.result["new_failing_tests"]] == ["test_new"]
    assert "NEW: test_new" in check.note


def test_the_known_test_failing_differently_is_new(runner):
    check = pytest_check(runner, f"""
        def {KNOWN_NAME}():
            expected = {KNOWN!r}
            # the accepted message is in the traceback (the source), not in the exception
            raise AssertionError("another menu entry is missing")
    """)
    assert check.status == runner.FAIL and not check.result.get("known"), check.note


def test_the_known_test_failing_in_its_setup_is_new(runner):
    check = pytest_check(runner, f"""
        import pytest

        @pytest.fixture
        def bad():
            raise AssertionError({KNOWN!r})

        def {KNOWN_NAME}(bad):
            pass
    """)
    assert check.status == runner.FAIL and not check.result.get("known"), check.note


def test_a_missing_vendor_library_is_blocked_not_new(runner):
    check = pytest_check(runner, """
        import pytest

        @pytest.fixture
        def camera():
            raise FileNotFoundError("POA SDK library not found at /x/libPlayerOneCamera.so.")

        def test_setup(camera):
            pass

        def test_call():
            raise FileNotFoundError("POA SDK library not found at /x/libPlayerOneCamera.so.")
    """)
    assert check.status == runner.BLOCKED and check.note.endswith("needs pyPOACamera"), check.note


def test_another_missing_file_is_a_failure(runner):
    check = pytest_check(runner, """
        def test_call():
            raise FileNotFoundError("no such file: calibration.npz")
    """)
    assert check.status == runner.FAIL and not check.result.get("known"), check.note


def test_scan_length_counts_the_held_scans_and_dev_shm(runner):
    # an AGX Orin with the fxo992: 63 GB free, 30.7 GB of /dev/shm, 121.6 Hz x 1280 x 1024
    orin = {"_ram_available": 58.7 * 2 ** 30, "dev_shm_free_gb": 30.68,
            "camera": {"height": 1024, "width": 1280, "frame_rate": 121.6}}
    assert runner.scan_seconds(orin, "camera", 30) == 30                          # raw and record, two scans held
    assert runner.scan_seconds(orin, "camera", 60, raw=False, share=0.6, held=1) == 60
    assert runner.scan_seconds(orin, "camera", 60, share=0.6) < 40                # /dev/shm holds no two 60 s scans
    small = dict(orin, dev_shm_free_gb=4.0)
    assert runner.scan_seconds(small, "camera", 30) < 6


def test_the_crash_log_of_a_check_is_kept(runner):
    folder = run_dir(runner)
    code = "import tempfile, os; open(os.path.join(tempfile.gettempdir(), 'hsi_pytest_crash.log'), 'w').write('stack')"
    runner.execute([sys.executable, "-c", code], runner.clean_env({}), 60, folder / "logs" / "x.out.log",
                   folder / "logs" / "x.err.log")
    assert (folder / "logs" / "x.crash.log").read_text() == "stack"


# ── timeout, leftovers, restoration ───────────────────────────

TOOL = """
import json, os, subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
Path("config/scan.json").write_text('{"changed": "by the tool"}')
Path("config/new.json").write_text("{}")
Path("pids.json").write_text(json.dumps([os.getpid(), child.pid]))
time.sleep(120)
"""


def alive(pid):
    try:
        import psutil
    except ImportError:
        try:
            return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def gone(pid, seconds=15):
    end = time.monotonic() + seconds
    while alive(pid):
        if time.monotonic() > end:
            return False
        time.sleep(0.1)
    return True


def stop_all(pids):
    for pid in pids:
        if alive(pid):
            os.kill(pid, signal.SIGTERM)


def test_timeout_kills_the_tree_and_restores_the_configuration(runner):
    (runner.ROOT / "tools" / "hang.py").write_text(TOOL, encoding="utf-8")
    folder = run_dir(runner)
    guard = runner.ConfigGuard(folder)
    done = runner.execute([sys.executable, str(runner.ROOT / "tools" / "hang.py")], runner.clean_env({}), 6,
                          folder / "logs" / "out", folder / "logs" / "err")
    assert done["timed_out"] and done["seconds"] < 40
    pids = json.loads((runner.ROOT / "pids.json").read_text())
    assert all(gone(p) for p in pids), "the tool or its child survived the timeout"
    assert guard.restore("hang") == ["config/new.json", "config/scan.json"]
    guard.done()
    assert (runner.ROOT / "config" / "scan.json").read_text() == '{"stage_type": "rotation"}'
    assert not (runner.ROOT / "config" / "new.json").exists()
    assert (folder / "quarantine" / "hang" / "config" / "new.json").exists()
    assert not runner.ConfigGuard.POINTER.exists() and not guard.backup.exists()


HARNESS = """
import importlib.util, signal, sys
from pathlib import Path
for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK"):    # nohup / a background job pass "ignored" on
    if hasattr(signal, name):
        signal.signal(getattr(signal, name), signal.SIG_DFL)
spec = importlib.util.spec_from_file_location("p2v", sys.argv[1])
m = importlib.util.module_from_spec(spec)
sys.modules["p2v"] = m
spec.loader.exec_module(m)
root = Path(sys.argv[2])
m.ROOT, m.RUNS = root, root / "validation_runs"
m.ConfigGuard.POINTER = m.RUNS / ".unrestored"
m.detect = lambda python, camera: {"platform": "test", "python": "3.10.0", "python_executable": python, "jetson": False,
                                   "missing": [], "camera": {"ok": False, "error": "none"}}
m.build_checks = lambda env, args, run_dir: [m.Check("app.hang", "hang", "tool", [str(root / "tools" / "hang.py")],
                                                     tool="hang.py", timeout=100, free_stage=True)]
sys.exit(m.main([]))
"""


def start_runner(module):
    """The runner in its own process (group), stopped inside its one check."""
    (module.ROOT / "tools" / "hang.py").write_text(TOOL, encoding="utf-8")
    harness = module.ROOT / "harness.py"
    harness.write_text(HARNESS, encoding="utf-8")
    group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {"start_new_session": True}
    proc = subprocess.Popen([sys.executable, str(harness), str(RUNNER), str(module.ROOT)], stdin=subprocess.DEVNULL,
                            stdout=(module.ROOT / "harness.log").open("w"), stderr=subprocess.STDOUT, **group)
    pids = module.ROOT / "pids.json"
    end = time.monotonic() + 60
    while not (pids.exists() and pids.read_text().endswith("]")):
        assert proc.poll() is None and time.monotonic() < end, (module.ROOT / "harness.log").read_text()
        time.sleep(0.1)
    time.sleep(1.0)                                        # the watcher has seen the grandchild
    return proc, json.loads(pids.read_text())              # the tool and its child


SIGNALS = ["CTRL_BREAK_EVENT"] if WINDOWS else ["SIGINT", "SIGTERM", "SIGHUP"]


@pytest.mark.parametrize("name", SIGNALS)
def test_an_interrupt_cleans_up_and_restores(runner, name):
    proc, pids = start_runner(runner)
    try:
        started = time.monotonic()
        try:
            proc.send_signal(getattr(signal, name))
        except OSError as exc:
            pytest.skip(f"cannot send {name} here: {exc}")
        code = proc.wait(60)
        log = (runner.ROOT / "harness.log").read_text()
        assert code == 130, log
        assert time.monotonic() - started < 40, "the interrupt waited for the check to end"
        assert all(gone(p) for p in pids), "the tool or its child survived the interrupt"
        assert (runner.ROOT / "config" / "scan.json").read_text() == '{"stage_type": "rotation"}', log
        assert not (runner.ROOT / "config" / "new.json").exists()
        assert not (runner.RUNS / ".lock").exists() and not runner.ConfigGuard.POINTER.exists()
        summary = next(runner.RUNS.glob("*/summary.md")).read_text(encoding="utf-8")
        assert summary.startswith("# Phase 2 validation: INTERRUPTED"), summary[:200]
        assert "interrupted while it ran" in summary
    finally:
        proc.kill()
        stop_all(pids)


def test_the_next_run_repairs_a_killed_one(runner):
    proc, pids = start_runner(runner)
    try:
        proc.kill()                                        # no chance to clean up
        proc.wait(30)
        assert runner.ConfigGuard.POINTER.exists()
        # the tool overwrote what the runner had forced: that may be somebody's work, so it is left and reported
        first = (runner.ROOT / "config" / "scan.json").read_text()
        message = runner.ConfigGuard.repair_previous()
        assert first == '{"changed": "by the tool"}' and "config/scan.json" in message and "left as they are" in message
        assert (runner.ROOT / "config" / "scan.json").read_text() == first
    finally:
        stop_all(pids)                                     # a killed runner cannot stop what its check started
        assert all(gone(p) for p in pids)


def test_the_next_run_puts_back_what_the_killed_runner_had_forced(runner):
    guard = runner.ConfigGuard(run_dir(runner))
    guard.force("config/scan.json", stage_type="free")
    message = runner.ConfigGuard.repair_previous()         # as if the process had died here
    assert "restored: ['config/scan.json']" in message
    assert (runner.ROOT / "config" / "scan.json").read_text() == '{"stage_type": "rotation"}'


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP")
def test_an_ignored_hangup_stays_ignored(runner):
    names = [n for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n)]
    before = {n: signal.getsignal(getattr(signal, n)) for n in names}
    try:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)       # nohup
        runner.interrupt_on_signals()
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
        assert signal.getsignal(signal.SIGTERM) != before["SIGTERM"]
    finally:
        for name, handler in before.items():
            signal.signal(getattr(signal, name), handler)


# ── absolute throughput ───────────────────────────────────────

def scans(runner, ab_rate, rec_rate, camera_hz=124.0, exposure=8.0, primary=True):
    checks = []
    if primary:
        ab = runner.Check("ab.camera.off", "t", "tool")
        ab.result = {"scans": [{"mode": m, "line_rate_hz": ab_rate, "camera_hz": camera_hz, "exposure_ms": exposure}
                               for m in ("thread", "process")]}
        checks.append(ab)
    rec = runner.Check("rec.process.camera", "t", "tool")
    rec.result = {"facts": {"line_rate_hz": rec_rate, "camera_hz": camera_hz, "exposure_ms": exposure}}
    check = runner.Check("throughput.process", "t", "derived")
    runner.run_throughput(check, checks + [rec])
    return check


def test_throughput_against_the_configured_frame_rate(runner):
    assert scans(runner, 123.9, 123.5).status == runner.PASS
    slow = scans(runner, 123.9, 99.0)                      # both modes this slow would pass the relative A/B
    assert slow.status == runner.FAIL and "99.0 of 124.0" in slow.note
    # a camera that reports more than its exposure allows is held to the exposure
    assert scans(runner, 123.9, 123.9, camera_hz=200.0).status == runner.PASS
    assert scans(runner, 123.9, 123.9, camera_hz=None).status == runner.BLOCKED
    stale = scans(runner, 123.9, 123.9, camera_hz=60.0)    # the camera runs at twice what it reports
    assert stale.status == runner.BLOCKED and "not its configuration" in stale.note
    assert scans(runner, 123.9, 123.9, primary=False).status == runner.BLOCKED
    check = runner.Check("throughput.thread", "t", "derived")
    runner.run_throughput(check, [])
    assert check.status == runner.BLOCKED


def test_a_whole_run_with_measured_camera_scans_is_reported(runner, monkeypatch):
    """main() end to end: the throughput checks judge the scans and every report is still written."""
    env = {"platform": "test", "python": "3.10.0", "python_executable": sys.executable, "jetson": True, "missing": [],
           "camera": {"ok": True, "model": "cam", "backend": "genicam", "configured": "genicam", "width": 8,
                      "height": 8}}
    scan = {"raw": False, "complete": True, "lines": 100, "line_rate_hz": 123.9, "camera_hz": 124.0, "exposure_ms": 8.0,
            "lost_frames": 0, "gui_cpu_pct": 1.0, "child_cpu_pct": 1.0, "rss_gui_mb": 1, "rss_child_mb": 1,
            "display_fps": 30.0, "finish_scan_s": 0.1}

    def build(env_, args, folder):
        real = ("camera",)
        return ([runner.Check("ab.camera.off", "t", "tool", tool="x.py", needs=real),
                 runner.Check("rec.process.camera", "t", "tool", tool="x.py", needs=real)]
                + [runner.Check(f"throughput.{m}", "t", "derived", needs=real) for m in ("process", "thread")])

    def measured(check, env_, args, folder, guard):
        if check.id.startswith("ab."):
            check.result = {"scans": [dict(scan, mode=m) for m in ("thread", "process")]}
        else:
            check.result = {"facts": {"line_rate_hz": 99.0, "camera_hz": 124.0, "exposure_ms": 8.0}}
        check.status, check.note = runner.PASS, "ran"

    (runner.ROOT / "tools" / "x.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(runner, "detect", lambda python, camera: dict(env))
    monkeypatch.setattr(runner, "build_checks", build)
    monkeypatch.setattr(runner, "run_tool", measured)
    monkeypatch.setattr(runner, "interrupt_on_signals", lambda: None)
    folder = runner.RUNS / "whole"
    assert runner.main(["--out", str(folder)]) == 1
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    assert data["profile"] == "production" and data["verdict"] == "FAIL"
    assert data["new_failures"] == ["throughput.process"]          # 99 of 124 Hz; thread mode: no thread recording
    assert [c["status"] for c in data["checks"]] == [runner.PASS, runner.PASS, runner.FAIL, runner.BLOCKED]
    for name in ("summary.md", "benchmark.csv", "latency.csv", "source/files.sha256"):
        assert (folder / name).exists(), name
    assert runner.main(["--record", str(folder)]) == 0


# ── manual results, profile, source ───────────────────────────

def test_profile(runner):
    assert runner.profile_of({"jetson": True}, False) == "production"
    assert runner.profile_of({"jetson": False}, False) == "development"
    assert runner.profile_of({"jetson": True}, True) == "quick"


def test_a_manual_result_never_replaces_automated_evidence(runner):
    env, P, F, B = {"jetson": True}, runner.PASS, runner.FAIL, runner.BLOCKED
    row = lambda auto, manual="x": {"section": "8.1", "automated": auto, "manual": manual}
    record = lambda result: {"result": result}
    assert runner.row_status(row(P), None, env) == B
    assert runner.row_status(row(P), record(P), env) == P
    assert runner.row_status(row(P), record(F), env) == F
    assert runner.row_status(row(B), record(P), env) == B
    assert runner.row_status(row(F), record(P), env) == F
    assert runner.row_status(row(runner.SKIP), record(P), env) == runner.SKIP
    assert runner.row_status(row(P), record(P), {"jetson": False}) == runner.SKIP


def document(runner, leave_out=()):
    """An architecture document with one row for every row the runner knows (not the repository's: an old copy of that
    must not change what these tests see)."""
    def table(title, entries):
        return [title, "", "| step | item |", "|---|---|",
                *[f"| x | {e[0]} |" for e in entries if e[0] not in leave_out], ""]
    path = runner.ROOT / "doc.md"
    path.write_text("\n".join(table("## 8.1 pending", runner.COVERAGE_81) + table("### 8.2 before", runner.COVERAGE_82)
                              + ["## 9. end", ""]), encoding="utf-8")
    runner.DOC = path


def test_the_repository_document_has_every_row_the_runner_knows(runner):
    path = Path(__file__).resolve().parents[1] / "docs" / "phase2_architecture.md"
    if not path.exists():
        pytest.skip("no architecture document in this checkout")
    text = path.read_text(encoding="utf-8")
    lacking = [e[0] for e in runner.COVERAGE_81 + runner.COVERAGE_82 if e[0] not in text]
    assert not lacking, f"docs/phase2_architecture.md is not the runner's: copy it from the repository ({lacking[:3]})"


def test_a_row_the_document_lacks_is_blocked_not_dropped(runner):
    document(runner, leave_out=("date -s",))
    cover = runner.coverage([], {"platform": "test", "jetson": True}, [], False)
    lacking = [r for r in cover["8.1"] if r["row"].startswith("not in docs/")]
    assert [r["status"] for r in lacking] == [runner.BLOCKED] and "date -s" in lacking[0]["row"]
    assert len(cover["8.1"]) == len(runner.COVERAGE_81)


def test_record_adds_a_result_without_running_anything(runner, monkeypatch):
    document(runner)
    folder = run_dir(runner, "20260101-000000_abc")
    env = {"platform": "jetson", "jetson": True, "git_commit": "abc", "python": "3.10", "camera": {"ok": False}}
    ran = runner.Check("suite.journal", "t", "pytest")
    ran.status, ran.note = runner.PASS, "1 passed"
    runner.write_reports(folder, env, Args(), [ran], 1.0, ["suite.journal"])
    monkeypatch.setattr(runner, "execute", None)           # nothing may be run

    def rows():
        data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        return data, {r["id"]: r for k in ("8.1", "8.2") for r in data["coverage"][k] if r.get("id")}
    _, before = rows()
    by_hand_only = next(k for k, r in before.items() if not r["checks"] and r["automated"] == runner.PASS)
    needs_evidence = next(k for k, r in before.items() if r["automated"] == runner.BLOCKED)
    assert before[by_hand_only]["status"] == runner.BLOCKED

    assert runner.main(["--record", str(folder), "--item", by_hand_only, "--result", "pass", "--note", "done"]) == 0
    assert runner.main(["--record", str(folder), "--item", needs_evidence, "--result", "PASS", "--note", "done"]) == 0
    data, after = rows()
    assert after[by_hand_only]["status"] == runner.PASS and after[needs_evidence]["status"] == runner.BLOCKED
    assert data["verdict"] == "INCOMPLETE" and len(data["coverage"]["manual_records"]) == 2
    assert [c["status"] for c in data["checks"]] == [runner.PASS]

    assert runner.main(["--record", str(folder), "--item", by_hand_only, "--result", "FAIL", "--note", "again"]) == 0
    data, after = rows()
    assert after[by_hand_only]["status"] == runner.FAIL and data["verdict"] == "FAIL" and data["exit_code"] == 1
    assert "## Manual results" in (folder / "summary.md").read_text(encoding="utf-8")
    assert runner.main(["--record", str(folder), "--item", "M999", "--result", "PASS", "--note", "x"]) == 2
    assert runner.main(["--record", str(folder), "--item", by_hand_only, "--result", "PASS"]) == 2
    assert runner.main(["--record", str(folder)]) == 0


def test_source_is_recorded_for_a_modified_tree(runner):
    root = runner.ROOT
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *a],
                                    cwd=str(root), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        git("init", "-q")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("no git")
    (root / "a.py").write_bytes(b"x = 1\n")
    (root / ".gitignore").write_text("validation_runs/\n")
    git("add", "a.py", ".gitignore", "config")
    git("commit", "-q", "-m", "one")
    clean = runner.record_source(run_dir(runner, "clean"))
    assert not clean["source_patch"] and clean["source_files"] == 1
    (root / "a.py").write_bytes(b"x = 1\r\n")                          # line endings are not a change of the source
    assert runner.record_source(run_dir(runner, "crlf"))["source_hash"] == clean["source_hash"]
    (root / "a.py").write_bytes(b"x = 2\n")
    (root / "b.py").write_bytes(b"y = 1\n")
    changed = runner.record_source(run_dir(runner, "changed"))
    assert changed["source_patch"] and changed["source_hash"] != clean["source_hash"] and changed["source_files"] == 2
    folder = runner.RUNS / "changed" / "source"
    assert "+x = 2" in (folder / "working_tree.patch").read_text(encoding="utf-8")
    assert "b.py" in (folder / "untracked.sha256").read_text(encoding="utf-8")
