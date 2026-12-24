"""Field diagnostics (modules/acquisition/diagnostics.py): what a crash or a hang leaves in files.

Crashes and stalls run in interpreters of their own: ``install`` is for a whole process.
"""
import json
import os
import subprocess
import sys
import textwrap
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.acquisition import diagnostics                                              # noqa: E402

PRELUDE = f"""
import os, sys, time, logging
sys.path.insert(0, {str(ROOT)!r})
logging.basicConfig(level=logging.INFO)
from modules.acquisition import diagnostics
"""


def run(code, folder, **env):
    environment = dict(os.environ, HSI_LOG_DIR=str(folder), **env)
    return subprocess.run([sys.executable, "-c", PRELUDE + textwrap.dedent(code)], env=environment, cwd=ROOT,
                          capture_output=True, text=True, timeout=120)


def texts(folder, role):
    """The log and the crash file of the one process of ``role`` that wrote into ``folder``."""
    crash = sorted(Path(folder).glob(f"{role}_*.crash.log"))
    log = [p for p in sorted(Path(folder).glob(f"{role}_*.log")) if not p.name.endswith(".crash.log")]
    assert len(crash) == 1 and len(log) == 1, sorted(p.name for p in Path(folder).iterdir())
    return log[0].read_text(encoding="utf-8"), crash[0].read_text(encoding="utf-8", errors="replace")


def test_without_a_folder_nothing_is_done(tmp_path, monkeypatch):
    monkeypatch.delenv(diagnostics.ENV, raising=False)
    assert diagnostics.install("gui") is None and not diagnostics.enabled() and diagnostics.crash_path() is None
    diagnostics.arm_stall_dump(0.01)
    diagnostics.dump_threads("nothing")
    diagnostics.disarm_stall_dump()
    assert diagnostics.ask_for_stacks(os.getpid(), 0.0) is False and list(tmp_path.iterdir()) == []


def test_a_clean_run_leaves_a_log_and_an_empty_crash_file(tmp_path):
    done = run("""
        diagnostics.install("gui")
        logging.getLogger("x").info("the last thing it did")
        """, tmp_path, HSI_ACQUISITION_MODE="process")
    assert done.returncode == 0, done.stderr
    log, crash = texts(tmp_path, "gui")
    assert "the last thing it did" in log and "the interpreter is exiting" in log and "HSI_ACQUISITION_MODE" in log
    assert crash == ""


def test_a_native_crash_leaves_the_stack_also_after_genicam_is_imported(tmp_path):
    done = run("""
        import ctypes, threading
        diagnostics.install("gui")
        try:
            import modules.camera.genicam          # it enables faulthandler only when nobody has
        except ImportError:
            pass
        def the_function_that_crashes():
            ctypes.string_at(0)
        the_function_that_crashes()
        """, tmp_path)
    assert done.returncode != 0
    _, crash = texts(tmp_path, "gui")
    assert "the_function_that_crashes" in crash and ("Fatal Python error" in crash or "access violation" in crash), crash


def test_a_stall_is_dumped_and_a_beating_loop_is_not(tmp_path):
    done = run("""
        diagnostics.install("acquisition")
        for _ in range(10):                        # beats in time: nothing is written
            diagnostics.arm_stall_dump(1.0)
            time.sleep(0.05)
        assert os.path.getsize(diagnostics.crash_path()) == 0
        def the_call_that_hangs():
            time.sleep(1.6)
        the_call_that_hangs()
        diagnostics.disarm_stall_dump()
        """, tmp_path)
    assert done.returncode == 0, done.stderr
    _, crash = texts(tmp_path, "acquisition")
    assert "stall: not armed again for 1." in crash and "the_call_that_hangs" in crash, crash


def test_the_watchdog_stops_writing_after_a_few_dumps(tmp_path):
    done = run("""
        diagnostics.install("acquisition")
        diagnostics.arm_stall_dump(0.05)
        time.sleep(1.5)
        diagnostics.disarm_stall_dump()
        """, tmp_path)
    assert done.returncode == 0, done.stderr
    _, crash = texts(tmp_path, "acquisition")
    assert crash.count("stall: not armed again") == diagnostics.MAX_STALL_DUMPS, crash


def test_the_watchdog_does_not_crash_a_busy_interpreter(tmp_path):
    """faulthandler.dump_traceback_later does on CPython 3.10: it walks running threads without the GIL."""
    done = run("""
        import threading
        diagnostics.MAX_STALL_DUMPS = 10 ** 6
        diagnostics.install("acquisition")
        def leaf(a, b=2): return a + b
        def frame():
            for j in range(20): leaf(j); leaf(j, 3)
        def worker():
            while True:
                time.sleep(0.008)
                for _ in range(40): frame()
        for _ in range(3): threading.Thread(target=worker, daemon=True).start()
        diagnostics.arm_stall_dump(0.02)
        time.sleep(8)
        diagnostics.disarm_stall_dump()
        os._exit(0)
        """, tmp_path)
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    _, crash = texts(tmp_path, "acquisition")
    assert crash.count("stall: not armed again") > 100 and "Fatal Python error" not in crash


def test_a_full_disk_does_not_stop_the_supervisor(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "_crash_fd", 10 ** 6)          # a descriptor that cannot be written
    diagnostics.dump_threads("no room")                             # does not raise


def test_stacks_the_supervisor_asked_for_are_not_a_crash(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("p2v_marker", ROOT / "tools" / "phase2_validate.py")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    shutdown = (ROOT / "tools" / "app_shutdown_check.py").read_text(encoding="utf-8")
    assert runner.STACKS_ASKED == diagnostics.STACKS_ASKED and f'"{diagnostics.STACKS_ASKED}"' in shutdown
    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "acquisition_a.crash.log").write_text(f"{diagnostics.STACKS_ASKED}\nFatal Python error: Segmentation fault\n")
    assert runner.stack_dumps(folder) == (["acquisition_a.crash.log"], False)


def test_an_exception_that_ends_a_thread_is_logged(tmp_path):
    done = run("""
        import threading
        diagnostics.install("gui")
        t = threading.Thread(target=lambda: 1 / 0, name="worker-that-fails")
        t.start(); t.join()
        """, tmp_path)
    assert done.returncode == 0
    log, _ = texts(tmp_path, "gui")
    assert "worker-that-fails" in log and "ZeroDivisionError" in log


def test_old_files_are_removed_but_not_those_that_say_something(tmp_path):
    for i in range(diagnostics.KEEP_PROCESSES + 10):
        for name, content in ((f"gui_old{i:03d}.log", "x"), (f"gui_old{i:03d}.crash.log", "stack" if i == 0 else "")):
            path = tmp_path / name
            path.write_text(content)
            os.utime(path, (1000 + i, 1000 + i))
    (tmp_path / "acquisition_other.log").write_text("x")
    done = run('diagnostics.install("gui")', tmp_path)
    assert done.returncode == 0, done.stderr
    names = {p.name for p in tmp_path.iterdir()}
    assert "gui_old000.crash.log" in names and "gui_old000.log" in names          # the oldest, but it says something
    assert "gui_old001.log" not in names and "gui_old001.crash.log" not in names
    assert "acquisition_other.log" in names
    assert len([n for n in names if n.startswith("gui_") and n.endswith(".crash.log")]) == diagnostics.KEEP_PROCESSES + 1


SUPERVISE = """
from modules.acquisition import ipc
from modules.acquisition.host import HostSpec
from modules.acquisition.host_process import AcquisitionProcess, HostDied
if __name__ == "__main__":
"""


def supervise(tmp_path, body):
    """A supervisor in an interpreter of its own (it installs diagnostics itself, as a check tool does)."""
    script = tmp_path / "supervise.py"
    script.write_text(PRELUDE + SUPERVISE + textwrap.indent(textwrap.dedent(body), "    "), encoding="utf-8")
    folder = tmp_path / "logs"
    done = subprocess.run([sys.executable, str(script)], env=dict(os.environ, HSI_LOG_DIR=str(folder)), cwd=ROOT,
                          capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr[-3000:]
    return folder


def test_a_hung_acquisition_process_leaves_the_stacks_of_both_sides(tmp_path):
    """The real child: it stops beating (as when a camera call does not return) and is ended."""
    folder = supervise(tmp_path, """
        host = AcquisitionProcess(HostSpec(allow_debug=True, heartbeat_interval_s=0.2)).launch()
        try:
            host.call(ipc.DEBUG_HANG, seconds=30.0, timeout=60)
        except HostDied as exc:
            assert "no heartbeat" in str(exc), exc
        else:
            raise AssertionError("not declared dead")
        finally:
            host.shutdown()
        """)
    log, crash = texts(folder, "acquisition")
    assert "command debug_hang" in log
    assert "stall: not armed again" in crash and "_handle" in crash, crash     # the watchdog saw the loop in the command
    own_log, own = texts(folder, "supervisor")
    assert "no heartbeat" in own and "_pump" in own, own
    assert "heartbeat overdue: unread events waiting" in own_log and "last heartbeat" in own_log
    if hasattr(__import__("signal"), "SIGUSR1"):
        assert diagnostics.STACKS_ASKED in crash and "Fatal Python error" not in crash.split(diagnostics.STACKS_ASKED)[0]


def test_the_child_logs_its_commands_and_how_far_closing_got(tmp_path):
    folder = supervise(tmp_path, """
        with AcquisitionProcess(HostSpec(heartbeat_interval_s=0.2)) as host:
            host.call(ipc.START, timeout=60)
            host.send(ipc.REQUEST, name="request_params", args=[42, 10.0])
            time.sleep(0.5)
            host.call(ipc.STOP, timeout=30)
        assert host.exitcode == 0, host.exitcode
        """)
    log, crash = texts(folder, "acquisition")
    for expected in ("command start", "command request request_params [42, 10.0]", "command shutdown", "closing: camera",
                     "closing: done", "ends with code 0"):
        assert expected in log, (expected, log)
    assert crash == ""


def test_the_runner_names_a_crash_even_when_the_check_passed(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("p2v_diag", ROOT / "tools" / "phase2_validate.py")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    folder = runner.app_log_dir(tmp_path, "some.check")
    assert runner.stack_dumps(folder) == ([], False)
    folder.mkdir(parents=True)
    (folder / "gui_a.crash.log").write_text("")
    (folder / "acquisition_b.crash.log").write_text("Timeout (0:00:01.500000)!\n")
    assert runner.stack_dumps(folder) == (["acquisition_b.crash.log"], False)
    (folder / "acquisition_c.crash.log").write_text("Fatal Python error: Segmentation fault\n")
    assert runner.stack_dumps(folder) == (["acquisition_b.crash.log", "acquisition_c.crash.log"], True)
    out = tmp_path / "logs" / "another.check.out.log"
    out.parent.mkdir()
    runner.execute([sys.executable, "-c", "import os; print(os.environ['HSI_LOG_DIR'])"], runner.clean_env({}), 60, out,
                   out.with_name("another.check.err.log"))
    assert Path(out.read_text().strip()) == runner.app_log_dir(tmp_path, "another.check")


def test_a_slow_turn_of_the_acquisition_loop_says_where_the_time_went():
    now, lines = [100.0], []
    log = types.SimpleNamespace(warning=lambda text, *args: lines.append(text % args))
    watch = diagnostics.SlowTurns(log, clock=lambda: now[0])

    def turn(read_s=0.008, process_s=0.001, frame=True):
        watch.turn()
        watch.mark("pending")
        now[0] += read_s
        watch.mark("read")
        if frame:
            watch.got_frame()
        now[0] += process_s
        watch.mark("process")

    turn()
    turn(read_s=0.8)
    assert lines == []                                  # reported at the top of the next turn
    turn(read_s=0.2, frame=False)                       # a read that timed out: the camera is idle, not a pause
    assert len(lines) == 1 and lines[0].startswith("slow frame: 801 ms (pending 0.0, read 800.0, process 1.0, rest 0.0)")
    turn()
    assert len(lines) == 1
    turn(process_s=0.3)                                 # within a second of the last report: counted, not written
    turn(frame=False)
    now[0] += 2.0                                       # the second is over (inside a turn without a frame)
    turn(process_s=0.3)
    turn()
    assert len(lines) == 2 and "process 300.0" in lines[1] and lines[1].endswith("1 more not shown")

