"""The acquisition thread never waits for a log file (``modules/acquisition/deferred_log.py``), and a camera that takes long
to open is not taken for a hung process.

On the Orin a log line blocked on the disk for 0.64 s and 0.86 s; the camera's 64 buffers last 0.53 s, so 15 and 41 frames
were lost (2026-12-24)."""
import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from modules.acquisition import ipc

ROOT = Path(__file__).resolve().parents[1]


class Disk(logging.Handler):
    """A log file on a disk that stops for ``pause`` seconds at every line, and notes who wrote."""

    def __init__(self, pause=0.0):
        super().__init__()
        self.pause, self.lines, self.writers = pause, [], []

    def emit(self, record):
        time.sleep(self.pause)
        self.lines.append(self.format(record))
        self.writers.append(threading.current_thread().name)


@pytest.fixture
def logs():
    """``logs(handler)``: a logger whose records go to ``handler`` as the application's go to its files."""
    from modules.acquisition import deferred_log
    log = logging.getLogger("test.deferred_log")
    log.propagate, log.level = False, logging.INFO
    installed = []

    def install(handler):
        log.addHandler(handler)
        installed.append(deferred_log.install(log))
        return log

    yield install
    deferred_log.uninstall()
    log.handlers.clear()


def in_thread(target, name="acquisition-engine"):
    failed = []

    def run():
        try:
            target()
        except BaseException as exc:                    # noqa: BLE001 - handed to the test
            failed.append(exc)

    thread = threading.Thread(target=run, name=name)
    thread.start()
    thread.join(30)
    assert not thread.is_alive() and not failed, failed


def test_a_realtime_thread_does_not_wait_for_the_disk(logs):
    from modules.acquisition import deferred_log
    disk, took = Disk(pause=0.15), []
    log = logs(disk)

    def acquire():
        with deferred_log.realtime():
            for i in range(4):
                began = time.perf_counter()
                log.info("frame %d", i)
                took.append(time.perf_counter() - began)

    in_thread(acquire)
    assert max(took) < 0.05, took
    assert disk.lines == [f"frame {i}" for i in range(4)]       # in order, all there once the thread left the loop
    assert "acquisition-engine" not in disk.writers


def test_the_other_threads_still_write_at_once(logs):
    """What a thread logged is in the file when the call returns: the last line before a native crash says where it was."""
    disk = Disk()
    log = logs(disk)
    in_thread(lambda: (log.info("closing: camera"), disk.lines.append("(returned)")), name="host")
    assert disk.lines == ["closing: camera", "(returned)"] and disk.writers == ["host"]


def test_a_deferred_line_says_what_was_true_when_it_was_logged(logs):
    from modules.acquisition import deferred_log
    disk = Disk(pause=0.05)
    disk.setFormatter(logging.Formatter("%(threadName)s %(levelname)s %(message)s"))
    log, sizes = logs(disk), [1, 2]

    def acquire():
        with deferred_log.realtime():
            log.info("first")
            log.warning("sizes %s", sizes)
            sizes.append(3)
            try:
                raise ValueError("the reason")
            except ValueError:
                log.exception("failed")
            log.debug("not wanted")

    in_thread(acquire)
    assert disk.lines[1] == "acquisition-engine WARNING sizes [1, 2]"
    assert "ValueError: the reason" in disk.lines[2] and "Traceback" in disk.lines[2] and len(disk.lines) == 3


def test_an_exception_is_logged_without_reading_its_source_files_in_the_loop(logs, monkeypatch):
    """A traceback shows source lines, which are read from the disk that may be the one that stopped."""
    import linecache
    from modules.acquisition import deferred_log
    readers, read = [], linecache.updatecache
    monkeypatch.setattr(linecache, "updatecache",
                        lambda *a, **k: (readers.append(threading.current_thread().name), read(*a, **k))[1])
    linecache.clearcache()
    disk = Disk()
    log = logs(disk)

    def acquire():
        with deferred_log.realtime():
            try:
                raise ValueError("the reason")
            except ValueError:
                log.exception("failed")

    in_thread(acquire)
    assert 'raise ValueError("the reason")' in disk.lines[0] and disk.lines[0].endswith("ValueError: the reason")
    assert readers and "acquisition-engine" not in readers


def test_arming_a_recording_does_not_log_while_the_loop_waits_for_the_recorder(monkeypatch):
    """The GUI's thread writes its own lines: not under the lock every frame takes."""
    from modules.acquisition import recorder as module
    recorder, free = module.ScanRecorder(), []

    class Unfit:
        def fits(self, factors):
            return "another size"

        def __getattr__(self, name):
            return lambda *a, **k: None

    recorder._pending_storage = Unfit()

    def warning(*args):
        in_thread(lambda: free.append(recorder._lock.acquire(timeout=1.0) and (recorder._lock.release() or True)))

    monkeypatch.setattr(module.logger, "warning", warning)
    recorder.set_recording(True)
    assert free == [True]


def test_a_bad_handler_or_line_does_not_end_the_writer(logs, monkeypatch):
    from modules.acquisition import deferred_log
    monkeypatch.setattr(logging, "raiseExceptions", False)
    disk = Disk()
    log = logs(disk)
    broken = logging.Handler()
    broken.handle = lambda record: 1 / 0
    log.addHandler(broken)
    deferred_log.install(log)

    def acquire():
        with deferred_log.realtime():
            log.info("%d", "not a number")
            log.info("still here")

    in_thread(acquire)
    assert disk.lines[-1] == "still here"


def test_a_disk_that_hangs_holds_neither_the_memory_nor_the_end(logs, monkeypatch):
    from modules.acquisition import deferred_log
    monkeypatch.setattr(deferred_log, "MAX_QUEUED", 5)
    monkeypatch.setattr(deferred_log, "DRAIN_S", 0.3)
    release = threading.Event()
    disk = Disk()
    write = disk.emit
    disk.emit = lambda record: (release.wait(10), write(record))
    log, took = logs(disk), []

    def acquire():
        with deferred_log.realtime():
            for i in range(50):
                log.info("line %d", i)
            began = time.perf_counter()
        took.append(time.perf_counter() - began)

    in_thread(acquire)
    assert took[0] < 2.0, "leaving the loop waits for the disk only so long"
    release.set()
    deferred_log.drain(5.0)
    assert len(disk.lines) < 12 and any("not logged" in line for line in disk.lines), disk.lines


def test_nothing_changes_where_it_is_not_installed():
    from modules.acquisition import deferred_log
    with deferred_log.realtime():
        logging.getLogger("test.not_installed").info("fine")
    deferred_log.drain(0.1)


def test_the_engine_reads_the_camera_while_the_log_file_is_blocked(monkeypatch):
    from config import AppConfig
    from modules.acquisition import deferred_log
    from modules.acquisition.engine import AcquisitionEngine
    from modules.acquisition.synthetic_camera import SyntheticCamera

    camera, reads = SyntheticCamera(rate_hz=100.0), []
    fetch = camera._fetch_raw_frame
    monkeypatch.setattr(camera, "_fetch_raw_frame", lambda timeout_ms=1000: (reads.append(time.perf_counter()), fetch(timeout_ms))[1])
    engine = AcquisitionEngine(camera, AppConfig(), profile=False)
    disk = Disk(pause=0.0)
    log = logging.getLogger("modules.acquisition.engine")
    monkeypatch.setattr(log, "propagate", False)
    monkeypatch.setattr(log, "level", logging.INFO)
    log.addHandler(disk)
    deferred_log.install(log)
    worker = threading.Thread(target=engine.run_until_stopped, name="acquisition-engine")
    try:
        worker.start()
        deadline = time.perf_counter() + 30
        while len(reads) < 60 and time.perf_counter() < deadline:       # past the warm-up of the first frames
            time.sleep(0.02)
        assert len(reads) >= 60, "the engine read no frames"
        disk.pause = 0.8
        first = len(reads)
        engine.request_params(3, 2.0)                                   # logs "Apply params" in the loop
        time.sleep(1.5)
        window = reads[first - 1:] + [time.perf_counter()]
        disk.pause = 0.0
    finally:
        disk.pause = 0.0
        engine.request_stop()
        worker.join(20)
        deferred_log.uninstall()
        log.handlers.clear()
    assert not worker.is_alive()
    longest = max(b - a for a, b in zip(window, window[1:]))
    assert longest < 0.4, f"no frame was read for {longest:.2f} s"
    assert any("Apply params" in line for line in disk.lines) and any("Acquisition stopped" in line for line in disk.lines)


# ── the files of the real processes ──

def test_the_acquisition_process_defers_its_own_files(tmp_path):
    script = tmp_path / "supervise.py"
    script.write_text(textwrap.dedent("""
        import time
        from config import AppConfig
        from modules.acquisition import ipc
        from modules.acquisition.host import HostSpec
        from modules.acquisition.host_process import AcquisitionProcess
        if __name__ == "__main__":
            with AcquisitionProcess(HostSpec(config=AppConfig(), heartbeat_interval_s=0.2)) as host:
                host.call(ipc.START, timeout=60)
                deadline = time.monotonic() + 30
                while not host.last_heartbeat.get("frames") and time.monotonic() < deadline:
                    time.sleep(0.05)
                host.send(ipc.REQUEST, name="request_params", args=[42, 10.0])
                time.sleep(1.0)
                host.call(ipc.STOP, timeout=30)
        """), encoding="utf-8")
    folder = tmp_path / "logs"
    done = subprocess.run([sys.executable, str(script)], cwd=ROOT, capture_output=True, text=True, timeout=120,
                          env=dict(os.environ, HSI_LOG_DIR=str(folder), PYTHONPATH=str(ROOT)))
    assert done.returncode == 0, done.stderr[-3000:]
    log = next(p for p in folder.glob("acquisition_*.log") if not p.name.endswith(".crash.log")).read_text(encoding="utf-8")
    assert "log lines of the acquisition loop are written by another thread (2 handlers)" in log
    for text in (log, done.stderr):                     # both the file and stderr, once each
        assert text.count("Apply params: gain=42") == 1 and text.count("Acquisition stopped") == 1
    assert log.index("Apply params: gain=42") < log.index("Acquisition stopped") < log.index("ends with code 0")


# ── a camera that takes long to open ──

def _slow_open(seconds, heartbeat_timeout=1.0):
    from config import AppConfig
    from modules.acquisition.host import HostSpec
    from modules.acquisition.host_process import AcquisitionProcess
    spec = HostSpec(config=AppConfig(), backend={"kind": "synthetic", "args": {"open_s": seconds}}, heartbeat_interval_s=0.2, allow_debug=True)
    return AcquisitionProcess(spec, heartbeat_timeout=heartbeat_timeout).launch()


def test_a_camera_that_opens_slowly_is_not_a_dead_process():
    host = _slow_open(2.5)
    try:
        assert host.connect_camera()["model"] == "Synthetic"
        assert host.state == "ready"
        host.call(ipc.PING)                                  # and it is not declared dead for the silence before the reply
        host.start_engine()
        host.stop_engine()                                   # closes the camera
        host.start_engine()                                  # opens it again: silent as long
        assert host.state == "ready", host.dead_reason
        t0 = time.perf_counter()                             # outside an opening the short limit holds
        host.send(ipc.DEBUG_HANG, seconds=60)
        while host.state != "dead" and time.perf_counter() - t0 < 8:
            time.sleep(0.05)
        assert "no heartbeat" in (host.dead_reason or "") and time.perf_counter() - t0 < 5
    finally:
        host.shutdown()


def test_the_callers_wait_as_long_as_an_opening_may_take():
    """Else the caller is told "failed" while the process goes on and streams."""
    import inspect
    from modules.acquisition.backend_proxy import BackendProxy
    from modules.acquisition.host_process import OPEN_TIMEOUT_S, AcquisitionProcess
    for call in (AcquisitionProcess.connect_camera, AcquisitionProcess.start_engine):
        assert inspect.signature(call).parameters["timeout"].default > OPEN_TIMEOUT_S, call
    waited = []
    proxy = BackendProxy.__new__(BackendProxy)
    proxy.process = type("P", (), {"camera_call": lambda self, *a, timeout=2.0: waited.append(timeout)})()
    proxy.set_bin(2)
    assert waited[0] > OPEN_TIMEOUT_S


def test_an_opening_that_never_ends_is_still_a_death(monkeypatch):
    from modules.acquisition import host_process
    monkeypatch.setattr(host_process, "OPEN_TIMEOUT_S", 2.0)
    host = _slow_open(60)
    try:
        t0 = time.perf_counter()
        with pytest.raises(host_process.HostDied, match="no heartbeat"):
            host.connect_camera()
        assert 1.5 < time.perf_counter() - t0 < 8
    finally:
        host.shutdown()
