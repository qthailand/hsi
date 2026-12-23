"""Stage type "free": a scan without a stage that records for a set time (seconds)."""
import math
import threading
import time
from types import SimpleNamespace

import pytest

from modules.stage import STAGE_TYPES, StageSequence


def _qt_app():
    """The QApplication, kept alive for the whole module (a collected one crashes Qt)."""
    global _APP
    from PyQt5.QtWidgets import QApplication
    _APP = QApplication.instance() or QApplication([])
    return _APP


_APP = None


def _no_stage():
    raise AssertionError("a free scan must not open a stage")


def _free(duration_s, events):
    seq = StageSequence("free", stage_factory=_no_stage,
                        on_before=lambda: events.append(("before", seq.phase)),
                        on_after=lambda: events.append("after"),
                        on_home=lambda: events.append("home"),
                        on_error=lambda message: events.append(("error", message)))
    seq.duration_s = duration_s
    return seq


# ── the sequence (Qt-free) ───────────────────────────────────────

def test_free_is_a_stage_type():
    assert STAGE_TYPES == ("rotation", "linear", "free")


def test_a_free_scan_records_for_its_time_without_opening_a_stage():
    events = []
    seq = _free(0.3, events)
    seq.trim_extra_ms = 50.0                      # stage command latency: not for a free scan
    seq.run()
    assert events == [("before", "scanning"), "after"]          # no homing, no return home
    assert seq.completed and seq.scan_finished and not seq.failed and not seq.cancelled
    assert seq.phase == "idle" and seq.ramp_s == (0.0, 0.0)
    elapsed = (seq.motion_end_ns - seq.motion_start_ns) / 1e9
    assert 0.3 <= elapsed < 0.3 + 0.25
    assert seq.steady_window() == (seq.motion_start_ns, seq.motion_end_ns)   # the whole timed window


def test_a_stop_ends_a_free_scan_early_and_keeps_it():
    events, started = [], threading.Event()
    seq = StageSequence("free", on_before=started.set, on_after=lambda: events.append("after"),
                        on_home=lambda: events.append("home"))
    seq.duration_s = 60.0
    worker = threading.Thread(target=seq.run)
    worker.start()
    assert started.wait(5)
    seq.request_stop()                            # Stop / Esc
    worker.join(5)
    assert not worker.is_alive()
    assert events == ["after"]                    # on_after: the frames so far become the cube
    assert seq.cancelled and seq.scan_finished and seq.completed and not seq.failed
    assert (seq.motion_end_ns - seq.motion_start_ns) / 1e9 < 5


def test_a_shutdown_abort_ends_a_free_scan_too():
    started = threading.Event()
    seq = StageSequence("free", on_before=started.set)
    seq.duration_s = 60.0
    worker = threading.Thread(target=seq.run)
    worker.start()
    assert started.wait(5)
    seq.request_stop(return_home=False)
    worker.join(5)
    assert not worker.is_alive() and seq.cancelled


def test_a_free_scan_stopped_before_it_started_records_nothing():
    events = []
    seq = _free(5.0, events)
    seq.request_stop()
    seq.run()
    assert events == [] and seq.cancelled and not seq.scan_finished and not seq.completed
    assert seq.motion_start_ns is None and seq.phase == "idle"


@pytest.mark.parametrize("duration", [0, -1.0, math.nan, math.inf, "ten"])
def test_a_free_scan_without_a_positive_time_fails_before_recording(duration):
    events = []
    seq = _free(duration, events)
    seq.run()
    assert seq.failed and not seq.completed and seq.phase == "idle"
    assert len(events) == 1 and events[0][0] == "error"           # nothing recorded
    assert "positive" in events[0][1] or "could not convert" in events[0][1]


def test_the_stage_types_still_reject_an_unknown_type():
    events = []
    seq = StageSequence("conveyor", stage_factory=_no_stage, on_error=events.append)
    seq.run()
    assert seq.failed and "rotation, linear or free" in events[0]


def test_a_free_scan_in_a_real_qthread_signals_before_and_after_but_never_home():
    from modules.stage import StageThread
    app = _qt_app()
    worker = StageThread(stage_type="free")
    worker.duration_s = 0.2
    got = []
    worker.stagebefore.connect(lambda: got.append("before"))
    worker.stageafter.connect(lambda: got.append("after"))
    worker.returned_home.connect(lambda: got.append("home"))
    worker.error.connect(got.append)
    worker.start()
    end = time.time() + 10
    while (worker.isRunning() or len(got) < 2) and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert worker.wait(1000)
    assert got == ["before", "after"] and worker.completed


def test_the_command_line_runs_a_free_scan_without_hardware(capsys):
    from modules.stage.__main__ import main
    assert main(["--type", "free", "--seconds", "0.1"]) == 0
    out = capsys.readouterr().out
    assert "scan starts" in out and "scan ended" in out and "returned home" not in out


# ── configuration ────────────────────────────────────────────────

def _settings(tmp_path, drop=(), **updates):
    import json
    from dataclasses import asdict
    from config import AppConfig
    from modules.configuration import ConfigStore
    data = asdict(AppConfig())
    data.update(m=.29, c=400, dark_frame_folder="dark_frames")
    data.update(updates)
    directory = tmp_path / "config"
    ConfigStore(directory).initialize(data)
    scan = directory / "scan.json"
    values = json.loads(scan.read_text())
    for key in drop:
        values.pop(key, None)
    scan.write_text(json.dumps(values))
    return directory


def test_scan_json_selects_the_free_scan_and_its_time(tmp_path):
    from config import load_app_config
    config = load_app_config(str(_settings(tmp_path, stage_type="Free", free_duration_s=2.5)))
    assert config.stage_type == "free" and config.free_duration_s == 2.5


def test_an_older_scan_json_without_the_free_time_still_loads(tmp_path):
    from config import load_app_config
    config = load_app_config(str(_settings(tmp_path, drop=("free_duration_s",))))
    assert config.stage_type == "rotation" and config.free_duration_s == 10.0


@pytest.mark.parametrize("updates", [{"stage_type": "conveyor"}, {"free_duration_s": 0},
                                     {"free_duration_s": -3.0}, {"free_duration_s": 0.05},
                                     {"free_duration_s": 100000.0}])
def test_an_unknown_stage_type_or_a_bad_free_time_refuses_to_start(tmp_path, updates):
    from config import load_app_config
    with pytest.raises(ValueError):
        load_app_config(str(_settings(tmp_path, **updates)))


# ── scan window ──────────────────────────────────────────────────

def _window(stage_type, **values):
    import config as app_config
    from windows.scan_window import ScanWindow
    _qt_app()
    config = app_config.AppConfig(stage_type=stage_type, **values)
    return ScanWindow(config)


def test_the_scan_window_shows_only_the_scan_time_for_a_free_scan(monkeypatch):
    import windows.scan_window as scan_window_module
    from controllers.scan_controller import STAGE_SETTING_KEYS
    win = _window("free", free_duration_s=12.5)
    assert not win.free_group.isHidden() and win.rotation_group.isHidden() and win.linear_group.isHidden()
    assert win.free_duration_s() == 12.5 and win.expected_scan_seconds() == 12.5
    spins = win.stage_spins()
    assert len(spins) == len(STAGE_SETTING_KEYS) == 5
    assert dict(zip(STAGE_SETTING_KEYS, spins))["free_duration_s"] is win.free_duration_spin
    now = [100.0]
    monkeypatch.setattr(scan_window_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    assert win.free_countdown_label.text() == "—" and win.free_scan_remaining() is None
    win.set_scanning(True)                                     # Start: the recording is not armed yet
    assert win.free_countdown_label.text() == "12.5 s" and win.free_scan_remaining() is None
    win.start_scan_clock()                                     # the recording starts
    assert not win.free_duration_spin.isEnabled()              # the time is locked while scanning ...
    assert win.free_group.isEnabled()                          # ... the countdown stays readable
    assert win.scan_settings_summary().endswith("12.50 s free scan (no stage), 12.5 s left")
    now[0] = 103.0
    assert "Scan 3.0 s / 12.5 s (9.5 s left)" in win.status_info()
    win._update_countdown()                                    # the folded pane hides the box: the
    assert win.cube_preview_group.title().endswith("12.50 s free scan (no stage), 9.5 s left")   # title counts too
    win.set_calibration_warning("2 calibration warnings: " + "x" * 300)
    line = win.status_info()                                   # long warnings never push the time out of view
    assert line.index("(9.5 s left)") < line.index("2 calibration warnings")
    win.set_calibration_warning("")
    win._update_countdown()                                    # what the timer does every 100 ms
    assert win.free_scan_remaining() == 9.5 and win.free_countdown_label.text() == "9.5 s"
    now[0] = 120.0                                             # past the time, before the scan ended
    win._update_countdown()
    assert win.free_countdown_label.text() == "0.0 s" and "(0.0 s left)" in win.status_info()
    win.set_scanning(False)
    assert win.free_duration_spin.isEnabled() and win.free_countdown_label.text() == "—"
    assert not win._countdown_timer.isActive()
    assert win.cube_preview_group.title() == scan_window_module.CUBE_PREVIEW_TITLE
    win.close()


def test_a_long_free_scan_shows_hours_in_one_format(monkeypatch):
    import windows.scan_window as scan_window_module
    win = _window("free", free_duration_s=3700.0)
    now = [0.0]
    monkeypatch.setattr(scan_window_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    win.set_scanning(True)
    win.start_scan_clock()
    now[0] = 65.0
    assert "Scan 1:05 / 1:01:40 (1:00:35 left)" in win.status_info()
    win.set_scanning(False)
    win.close()


@pytest.mark.parametrize("seconds, text", [(5.0, "5.0 s"), (65.9, "1:05"), (3700.0, "1:01:40"), (86400.0, "24:00:00")])
def test_the_scan_clock_shows_hours_from_an_hour(seconds, text):
    from windows.scan_window import _format_duration
    assert _format_duration(seconds) == text


def test_the_countdown_timer_runs_only_while_a_free_scan_records():
    win = _window("free", free_duration_s=2.0)
    win.set_scanning(True)
    assert not win._countdown_timer.isActive()                 # waits for the recording start
    win.start_scan_clock()
    assert win._countdown_timer.isActive() and win._countdown_timer.interval() == 50   # half a tenth
    from PyQt5.QtCore import Qt
    assert win._countdown_timer.timerType() == Qt.PreciseTimer   # a coarse one skips tenths on Windows
    win.set_scanning(False)                                    # time up, Stop or an error
    assert not win._countdown_timer.isActive()
    win.close()
    stage = _window("rotation")
    stage.set_scanning(True)
    stage.start_scan_clock()
    assert not stage._countdown_timer.isActive() and stage.free_scan_remaining() is None
    assert "/ ~" in stage.status_info() and "left" not in stage.status_info()   # stage scans unchanged
    stage.set_scanning(False)
    stage.close()


@pytest.mark.parametrize("seconds, text", [
    (12.5, "12.5 s"), (9.51, "9.6 s"), (0.04, "0.1 s"), (0.0, "0.0 s"), (-1.0, "0.0 s"),
    (59.95, "1:00"), (61.2, "1:02"), (600.0, "10:00"), (3600.0, "1:00:00"), (86400.0, "24:00:00"),
])
def test_the_countdown_rounds_up_and_reads_zero_only_at_the_end(seconds, text):
    from windows.scan_window import _format_countdown
    assert _format_countdown(seconds) == text


def test_a_stage_scan_window_hides_the_free_scan_time():
    for stage_type, shown in (("rotation", "rotation_group"), ("linear", "linear_group")):
        win = _window(stage_type)
        assert win.free_group.isHidden() and not getattr(win, shown).isHidden()
        win.close()


# ── controller: metadata and status ──────────────────────────────

def _controller():
    from controllers.scan_controller import ScanController
    from modules.acquisition import ScanSession

    class Controller(ScanController):
        def __init__(self):
            self.session = ScanSession()
            self.reference_preview_ready = None
            self.reference_preview_failed = None
    return Controller()


def test_the_free_scan_time_goes_into_the_scan_metadata_and_the_cube_header(monkeypatch):
    import controllers.scan_controller as module
    from modules.cube_io.writers import metadata_from_header, metadata_header_lines
    c = _controller()
    c.win = SimpleNamespace(stage_type=lambda: "free", free_duration_s=lambda: 7.5)
    monkeypatch.setattr(module, "build_raw_metadata", lambda **kw: dict(kw["scan"]))
    c.backend, c.config = None, None
    c.preview_thread = SimpleNamespace(binning_info=lambda: None, correction_info=lambda: {})
    c.camera_profile = SimpleNamespace(pixel_pitch_um=None)
    c._raw_metadata = c._collect_raw_metadata()
    assert c._raw_metadata == {"stage_type": "free", "duration_s": 7.5}
    c.stage = SimpleNamespace(stage_type="free", degree_per_second_achieved=None)
    assert c._note_achieved_speed() is None and c._raw_metadata == {"stage_type": "free", "duration_s": 7.5}
    c.last_scan_temperatures = {}
    monkeypatch.setattr(c, "calibration_warnings", lambda: [])
    header = c._scan_header_metadata()
    assert header == {"stage_type": "free", "duration_s": 7.5}
    lines = metadata_header_lines(header)
    assert "stage type = free" in lines and "free scan time set (s) = 7.5" in lines
    header = {**header, "duration_s_recorded": 2.034}          # stopped after 2 s (finish_scan)
    lines = metadata_header_lines(header)
    assert "free scan time recorded (s) = 2.034" in lines
    parsed = dict(line.split(" = ", 1) for line in lines)
    assert metadata_from_header(parsed) == header             # an opened cube keeps both


def test_the_recorded_time_of_a_free_scan_ends_at_its_time_or_at_a_stop(monkeypatch):
    import controllers.scan_controller as module
    c = _controller()
    c.stage = SimpleNamespace(stage_type="free", motion_start_ns=1_000_000_000, motion_end_ns=4_000_400_000)
    assert c._free_scan_recorded_seconds() == 3.0              # the time was up (rounded to 1 ms)
    c.stage.motion_end_ns = None                              # Stop: the worker has not woken yet
    monkeypatch.setattr(module.time, "perf_counter_ns", lambda: 3_034_000_000)
    assert c._free_scan_recorded_seconds() == 2.034
    c.stage.motion_start_ns = None                            # stopped before it started
    assert c._free_scan_recorded_seconds() is None
    c.stage = SimpleNamespace(stage_type="linear", motion_start_ns=0, motion_end_ns=10)
    assert c._free_scan_recorded_seconds() is None            # a stage scan has no such field
    c.stage = None
    assert c._free_scan_recorded_seconds() is None


def test_a_free_scan_never_says_the_stage_is_returning_home():
    c = _controller()
    c.stage = SimpleNamespace(stage_type="free", isRunning=lambda: True)
    assert not c._stage_returning_home()
    c.stage = SimpleNamespace(stage_type="linear", isRunning=lambda: True)
    assert c._stage_returning_home()
    c.stage = SimpleNamespace(isRunning=lambda: True)         # a stage without a type (test fakes)
    assert c._stage_returning_home()
    c.stage = None
    assert not c._stage_returning_home()
