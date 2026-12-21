"""The acquisition process (Phase 2B.1): spawn, handshake, heartbeat, start/stop, shutdown, death, nothing large in IPC.

Every test here spawns a real child (``spawn``) with a synthetic camera; the first ``start`` of a process pays the
engine's one-off numba warm-up (~7 s), so tests share one host where they can.
"""
import os
import time

import psutil
import pytest

from modules.acquisition import ipc
from modules.acquisition.host import HostSpec
from modules.acquisition.host_process import AcquisitionProcess, HostDied
from modules.acquisition.ipc import ChannelClosed, Message

try:
    from config import AppConfig
except Exception:                                                     # pragma: no cover
    AppConfig = None

CONFIG = AppConfig() if AppConfig is not None else None


def wait_for(predicate, timeout, step=0.05):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def spec(**kwargs):
    kwargs.setdefault("config", CONFIG)
    kwargs.setdefault("backend", {"kind": "synthetic", "args": {"rate_hz": 200}})
    kwargs.setdefault("heartbeat_interval_s", 0.2)
    return HostSpec(**kwargs)


def gone(pid):
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@pytest.fixture(scope="module")
def shared():
    """One running host with every message on its pipes recorded."""
    log = []
    host = AcquisitionProcess(spec(), tap=lambda direction, message, size: log.append((direction, message, size)))
    host.launch()
    yield host, log
    host.shutdown()


# ── handshake, heartbeat, round trips ────────────────────────────────

def test_the_handshake_describes_the_child(shared):
    host, _ = shared
    assert host.state == "ready" and host.alive
    assert host.hello["protocol"] == ipc.PROTOCOL_VERSION and host.hello["pid"] == host.pid != os.getpid()
    assert host.hello["name"] == "acquisition"
    perf = time.perf_counter_ns()
    assert 0 < abs(perf - host.hello["t_ns"]) < 60e9                  # one clock (R5), the hello is recent


def test_heartbeats_arrive_at_the_configured_rate(shared):
    host, _ = shared
    before = host.heartbeats
    time.sleep(1.0)
    assert 3 <= host.heartbeats - before <= 7                         # 0.2 s interval
    assert host.heartbeat_age_s < 1.0
    beat = host.last_heartbeat
    assert beat["state"] in ("idle", "running") and beat["uptime_s"] > 0 and beat["seq"] > 1


def test_a_round_trip_is_fast_and_unknown_commands_are_answered(shared):
    host, _ = shared
    assert host.ping() < 0.5
    answer = host.call("nonsense")
    assert answer.data["ok"] is False and "unknown command" in answer.data["error"]
    assert host.call(ipc.DEBUG_EXIT).data["ok"] is False             # test-only commands are refused unless allowed
    assert host.alive


def test_start_runs_the_engine_and_stop_ends_it(shared):
    host, _ = shared
    answer = host.start_engine()
    assert answer.data == {"ok": True, "state": "running"}
    assert host.start_engine().data["ok"] is False                   # not twice
    assert wait_for(lambda: host.last_heartbeat.get("frames", 0) > 5, 90), host.last_heartbeat   # incl. the warm-up
    assert host.last_heartbeat["state"] == "running"
    stopped = host.stop_engine().data
    assert stopped["ok"] and stopped["state"] == "idle" and stopped["frames"] > 5
    assert host.stop_engine().data["state"] == "idle"                # stopping an idle engine is fine
    assert host.alive


def test_the_heartbeat_keeps_running_while_the_engine_is_busy(shared):
    host, _ = shared
    host.start_engine()
    beats = host.heartbeats
    time.sleep(1.0)
    assert host.heartbeats - beats >= 3
    host.stop_engine()


def test_twenty_start_stop_rounds_leave_nothing_behind(shared):
    host, _ = shared
    proc = psutil.Process(host.pid)
    threads_before = proc.num_threads()
    for _ in range(20):
        assert host.start_engine().data["ok"]
        time.sleep(0.05)
        assert host.stop_engine().data["ok"]
    assert host.alive and wait_for(lambda: host.last_heartbeat["state"] == "idle", 2)     # (the next beat says so)
    assert wait_for(lambda: proc.num_threads() <= threads_before + 1, 5), (threads_before, proc.num_threads())
    assert not proc.children()


def test_no_frame_or_large_message_ever_crossed_the_pipes(shared):
    """Everything the tests above sent and received: small, plain, and a lot of it."""
    host, log = shared
    assert len(log) > 50
    assert max(size for _, _, size in log) < ipc.MAX_MESSAGE_BYTES
    kinds = {(direction, message.type) for direction, message, _ in log}
    assert ("recv", "heartbeat") in kinds and ("send", "start") in kinds and ("recv", "reply") in kinds
    assert host._commands.largest < ipc.MAX_MESSAGE_BYTES and host._events.largest < ipc.MAX_MESSAGE_BYTES


# ── a camera that cannot start, a message the child refuses ───────────

def test_a_camera_that_cannot_open_is_reported_and_the_process_survives():
    errors = []
    with AcquisitionProcess(spec(backend={"kind": "synthetic", "args": {"fail_open": True}})) as host:
        host.add_listener(lambda m: errors.append(m) if m.type == ipc.ERROR else None)
        assert host.start_engine().data["ok"] is True              # the camera opens on the worker, so this is a "go"
        assert wait_for(lambda: errors, 90)
        assert errors[0].data["fatal"] is True and "cannot open" in errors[0].data["message"]
        assert wait_for(lambda: host.last_heartbeat.get("state") == "failed", 5)
        assert host.alive and host.ping() < 0.5
        assert host.stop_engine().data["ok"]


def test_a_backend_that_cannot_be_built_is_a_failed_reply():
    with AcquisitionProcess(spec(backend={"kind": "factory", "target": "no_such_module:make"})) as host:
        answer = host.start_engine().data
        assert answer["ok"] is False and "ModuleNotFoundError" in answer["error"]
        assert host.alive and host.ping() < 0.5


# ── ending ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("running", [False, True])
def test_shutdown_is_clean_with_or_without_a_running_engine(running):
    host = AcquisitionProcess(spec()).launch()
    pid = host.pid
    if running:
        host.start_engine()
        time.sleep(0.3)
    assert host.shutdown() == 0
    assert host.state == "closed" and host.dead_reason is None
    assert wait_for(lambda: gone(pid), 5)
    assert host.shutdown() == 0                                      # idempotent
    with pytest.raises(RuntimeError):
        host.call(ipc.PING)


def test_three_spawn_and_shutdown_rounds_leave_no_process():
    me = psutil.Process()
    pids = []
    for _ in range(3):
        with AcquisitionProcess(spec()) as host:
            pids.append(host.pid)
            host.ping()
    assert len(set(pids)) == 3
    assert wait_for(lambda: all(gone(pid) for pid in pids), 5)
    assert not [p for p in me.children(recursive=True) if p.pid in pids and p.status() != psutil.STATUS_ZOMBIE]


def test_a_child_whose_gui_closes_the_command_pipe_stops_itself():
    host = AcquisitionProcess(spec()).launch()
    pid = host.pid
    host.start_engine()
    time.sleep(0.3)
    host._closing = True                                             # (this is the GUI "going away", not a crash)
    host._commands.close()
    assert wait_for(lambda: gone(pid), 90)                           # the engine's stop may wait for the warm-up
    host.shutdown()
    assert host.exitcode == 0


# ── death ────────────────────────────────────────────────────────────

def test_a_killed_child_is_noticed_quickly_and_calls_fail_with_host_died():
    host = AcquisitionProcess(spec()).launch()
    host.start_engine()
    time.sleep(0.2)
    events = []
    host.add_listener(events.append)
    host.kill()
    assert wait_for(lambda: host.state == "dead", 3), host.state
    assert "ended unexpectedly" in host.dead_reason
    assert any(m.type == ipc.ERROR and m.data["kind"] == "host_died" for m in events)
    with pytest.raises(HostDied):
        host.call(ipc.PING)
    with pytest.raises(HostDied):
        host.send(ipc.STOP)
    host.shutdown()
    assert host.state == "dead"                                      # a death is not turned into a clean close


def test_a_pending_call_fails_when_the_child_dies_under_it():
    host = AcquisitionProcess(spec(allow_debug=True)).launch()
    import threading
    threading.Timer(0.3, host.kill).start()
    with pytest.raises(HostDied):
        host.call(ipc.DEBUG_HANG, timeout=20, seconds=15)
    host.shutdown()


def test_an_exit_code_is_reported():
    host = AcquisitionProcess(spec(allow_debug=True)).launch()
    host.send(ipc.DEBUG_EXIT, code=7)
    assert wait_for(lambda: host.state == "dead", 3)
    assert "exit code 7" in host.dead_reason
    host.shutdown()


def test_a_hung_child_is_detected_by_its_missing_heartbeat_and_terminated():
    host = AcquisitionProcess(spec(allow_debug=True), heartbeat_timeout=1.5).launch()
    pid = host.pid
    t0 = time.perf_counter()
    host.send(ipc.DEBUG_HANG, seconds=60)
    assert wait_for(lambda: host.state == "dead", 6)
    took = time.perf_counter() - t0
    assert "no heartbeat" in host.dead_reason and 1.0 < took < 4.5, (took, host.dead_reason)
    assert wait_for(lambda: gone(pid), 5)                            # we started it: it does not stay hung with the camera
    host.shutdown()


def test_a_child_that_never_says_ready_is_given_up_on():
    host = AcquisitionProcess(spec(), start_timeout=0.01)
    with pytest.raises((TimeoutError, HostDied)):
        host.launch()
    assert host.state == "dead"
    host.shutdown()
    assert wait_for(lambda: host._process is None or not host._process.is_alive(), 5)


# ── R9: what the child inherits ──────────────────────────────────────

def test_the_child_gets_its_own_blas_environment_not_the_guis_cap(monkeypatch):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "2")                                # as hsi_app leaves them
    monkeypatch.setenv("HSI_GUI_BLAS_CAP", "2")
    monkeypatch.setenv("HSI_ORIG_OMP_NUM_THREADS", "6")
    monkeypatch.delenv("HSI_ACQ_BLAS_THREADS", raising=False)
    with AcquisitionProcess(spec()) as host:
        env = host.hello["env"]
        assert env == {"OMP_NUM_THREADS": "6", "MKL_NUM_THREADS": None, "OPENBLAS_NUM_THREADS": None}, env
    monkeypatch.setenv("HSI_ACQ_BLAS_THREADS", "3")                  # the benchmark knob
    with AcquisitionProcess(spec()) as host:
        assert set(host.hello["env"].values()) == {"3"}
        assert set(host.hello["blas_threads"]) <= {3}, host.hello["blas_threads"]
    assert os.environ["OMP_NUM_THREADS"] == "2"                      # the GUI's own environment is untouched


def test_a_child_does_not_outlive_a_gui_that_was_killed(tmp_path):
    """The GUI process vanishes without a goodbye (no atexit, no finally; BOTH pipes die at once): the engine in its
    acquisition process is stopped, the camera is closed (a marker file proves it) and the process ends."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    marker = tmp_path / "camera_closed.txt"
    script = (
        "import os, sys, time\n"
        "from config import AppConfig\n"
        "from modules.acquisition.host import HostSpec\n"
        "from modules.acquisition.host_process import AcquisitionProcess\n"
        "if __name__ == '__main__':\n"
        f"    backend = {{'kind': 'synthetic', 'args': {{'rate_hz': 200, 'closed_marker': {str(marker)!r}}}}}\n"
        "    host = AcquisitionProcess(HostSpec(config=AppConfig(), backend=backend, heartbeat_interval_s=0.2)).launch()\n"
        "    assert host.start_engine().data['ok']\n"
        "    t = time.time()\n"
        "    while host.last_heartbeat.get('frames', 0) < 3 and time.time() - t < 90: time.sleep(0.05)\n"
        "    assert host.last_heartbeat.get('frames', 0) >= 3, host.last_heartbeat\n"
        "    print(host.pid, flush=True)\n"
        "    os._exit(0)\n")
    done = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True, timeout=240)
    assert done.returncode == 0, done.stderr[-2000:]
    pid = int(done.stdout.split()[-1])
    assert wait_for(lambda: gone(pid), 60), f"the acquisition process {pid} is still alive"
    assert marker.exists(), "the camera was never closed"


def test_a_shutdown_whose_reply_is_lost_does_not_wait_out_the_call_timeout():
    host = AcquisitionProcess(spec(allow_debug=True)).launch()
    t0 = time.perf_counter()
    host.send(ipc.DEBUG_EXIT, code=3)                                # dies without answering anything
    host.shutdown(timeout=20)
    assert time.perf_counter() - t0 < 8


# ── found by the independent review ──────────────────────────────────

def test_a_stop_right_behind_a_start_is_not_lost():
    """start then stop in the same breath: the engine must end (the stop must not be wiped by the worker's start-up)."""
    with AcquisitionProcess(spec()) as host:
        for _ in range(5):
            assert host.start_engine().data["ok"]
            stopped = host.stop_engine(timeout=30).data
            assert stopped["ok"] and stopped["state"] == "idle", stopped
        t0 = time.perf_counter()
        host.start_engine()
        assert host.shutdown(timeout=30) == 0                     # shutdown right behind a start, too
        assert time.perf_counter() - t0 < 25


def test_a_bad_command_argument_is_an_error_reply_not_the_end_of_the_host():
    with AcquisitionProcess(spec(allow_debug=True)) as host:
        answer = host.call(ipc.DEBUG_HANG, seconds="not a number").data
        assert answer["ok"] is False and "ValueError" in answer["error"]
        assert host.alive and host.ping() < 0.5


def test_a_protocol_version_the_child_does_not_speak_is_refused_at_once(monkeypatch):
    monkeypatch.setattr(ipc, "PROTOCOL_VERSION", ipc.PROTOCOL_VERSION + 1)     # the GUI side "upgraded"; the child did not
    host = AcquisitionProcess(spec(), start_timeout=60)
    t0 = time.perf_counter()
    with pytest.raises(HostDied, match="handshake refused"):
        host.launch()
    assert time.perf_counter() - t0 < 30                         # not the 60 s start timeout
    host.shutdown()


def test_a_process_that_cannot_be_started_leaves_a_clean_supervisor():
    host = AcquisitionProcess(spec(backend={"kind": "factory", "target": "x:y", "args": {"f": lambda: 0}}))
    with pytest.raises(Exception):
        host.launch()                                            # a lambda cannot be pickled into the child
    assert host.state == "dead" and "could not start" in host.dead_reason
    assert host.shutdown() is None                               # nothing to join, nothing raised


def test_two_shutdowns_from_two_threads_both_end_cleanly():
    import threading
    host = AcquisitionProcess(spec()).launch()
    host.start_engine()
    results = []
    threads = [threading.Thread(target=lambda: results.append(host.shutdown(timeout=30))) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert results == [0, 0] and host.state == "closed"


# ── the two races of the review, made deterministic (in this process, no spawn) ──

class _StubConnection:
    """A pipe end for AcquisitionHost: ``send`` fails like a pipe whose reader died; ``poll`` has nothing to say."""

    def __init__(self, dead):
        self.dead = dead

    def send(self, message):
        if self.dead:
            raise BrokenPipeError("the GUI is gone")

    def poll(self, timeout=0.0):
        time.sleep(min(timeout, 0.01))
        return False

    def close(self):
        pass


def _in_process_host(tmp_path, events_dead):
    from modules.acquisition.host import AcquisitionHost
    from modules.acquisition.ipc import Channel
    marker = tmp_path / "closed.txt"
    host = AcquisitionHost(spec(backend={"kind": "synthetic", "args": {"rate_hz": 200, "closed_marker": str(marker)}}),
                           Channel(_StubConnection(False)), Channel(_StubConnection(events_dead)))
    return host, marker


def test_the_engine_is_armed_on_the_loop_thread_before_its_worker_starts(tmp_path, monkeypatch):
    """A stop that reaches the loop right after a start must not be wiped by the worker's own start-up
    (``_prepare_start`` clears the stop flag): so it runs on the loop thread, before the worker exists."""
    import threading
    from modules.acquisition import host as host_module
    calls = []
    real = host_module.AcquisitionEngine._prepare_start

    def spy(self):
        calls.append(threading.current_thread().name)
        return real(self)

    monkeypatch.setattr(host_module.AcquisitionEngine, "_prepare_start", spy)
    host, _ = _in_process_host(tmp_path, False)
    try:
        host._start_engine()
        host._ask_stop()
        assert wait_for(lambda: not host._worker_alive(), 90)
    finally:
        host._ask_stop()
    assert calls == [threading.current_thread().name]


def test_a_dead_event_pipe_stops_the_engine_and_closes_the_camera_before_the_host_leaves(tmp_path):
    """The heartbeat's send fails first (the GUI died): the host must still stop the engine and close the camera."""
    host, marker = _in_process_host(tmp_path, True)
    host._start_engine()
    assert wait_for(lambda: host._sink.frames > 3, 90)
    assert host.serve() == 0                       # ready cannot be sent: the peer is gone
    assert marker.exists(), "the host left with the camera still open"
    assert not host._worker_alive()
