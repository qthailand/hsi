"""Measured line rate of a scan: recorder times -> engine -> scan metadata / header -> status bar."""
import logging
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

from modules.acquisition import AcquisitionEngine
from modules.acquisition import recorder as recorder_module
from modules.acquisition.recorder import ScanRecorder, line_rate_stats
from modules.cube_io.writers import metadata_from_header, metadata_header_lines

MS = 1_000_000          # ns


# ── line_rate_stats ─────────────────────────────────────────────────────

def test_camera_times_give_the_rate_between_the_first_and_last_frame():
    stamps = [i * 10 * MS for i in range(101)]                       # 100 Hz for 1 s
    assert line_rate_stats(stamps) == {'line_rate_hz': 100.0, 'line_rate_source': 'camera timestamps',
                                       'frames': 101, 'frames_missing': 0}


def test_gaps_count_as_missing_frames_and_lower_the_rate():
    stamps = [i * 10 * MS for i in range(101) if i not in (20, 50, 51, 52)]   # one lost, then three
    info = line_rate_stats(stamps)
    assert info['frames'] == 97 and info['frames_missing'] == 4
    assert info['line_rate_hz'] == pytest.approx(96.0)               # 96 intervals in the same 1 s
    jitter = [i * 10 * MS + (i % 3) * MS for i in range(101)]         # +-2 ms of 10: no frame is missing
    assert line_rate_stats(jitter)['frames_missing'] == 0


def test_host_times_are_used_when_the_camera_has_no_usable_times():
    host = [5_000 * MS + i * 4 * MS for i in range(251)]             # 250 Hz
    expected = {'line_rate_hz': 250.0, 'line_rate_source': 'host time', 'frames': 251}
    assert line_rate_stats([None] * 251, host) == expected           # a camera without frame times
    assert line_rate_stats([3] + [None] * 250, host) == expected     # one unknown is enough
    assert line_rate_stats([7] * 251, host) == expected              # a camera clock that stands still
    assert 'frames_missing' not in line_rate_stats([None] * 251, host)


@pytest.mark.parametrize('camera, host', [([], []), ([5], [9]), ([None, None], []), ([4, 4], [8, 8])])
def test_the_rate_is_unknown_without_two_increasing_times(camera, host):
    assert line_rate_stats(camera, host) == {}


# ── recorder ────────────────────────────────────────────────────────────

def recorded(stamps, host):
    """A recorder that recorded one frame per camera ``stamp``, offered at the ``host`` times."""
    recorder = ScanRecorder()
    recorder.set_recording(True)
    clock = iter(host)
    original, recorder_module.time = recorder_module.time, SimpleNamespace(perf_counter_ns=lambda: next(clock))
    try:
        for i, stamp in enumerate(stamps):
            recorder.offer(np.full((2, 3), i, np.uint16), np.zeros((2, 6), np.uint16), False, stamp)
    finally:
        recorder_module.time = original
    return recorder


def test_the_recorder_measures_the_frames_it_keeps():
    stamps = [i * 10 * MS for i in range(11)]                        # 100 Hz
    recorder = recorded(stamps, host=range(11))
    assert len(recorder.take_frames()) == 11
    assert recorder.last_line_rate['line_rate_hz'] == 100.0 and recorder.last_line_rate['frames'] == 11
    # trimmed to the stage motion: the rate is that of the 5 frames inside the window
    recorder = recorded(stamps, host=range(11))
    assert len(recorder.take_frames((30 * MS, 70 * MS))) == 5
    assert recorder.last_line_rate == {'line_rate_hz': 100.0, 'line_rate_source': 'camera timestamps',
                                       'frames': 5, 'frames_missing': 0}


def test_the_recorder_falls_back_to_the_time_each_frame_was_offered():
    recorder = recorded([None] * 5, host=[i * 20 * MS for i in range(5)])   # 50 Hz, no camera time
    assert len(recorder.take_frames((1, 2))) == 5                   # no camera time: nothing trimmed
    assert recorder.last_line_rate == {'line_rate_hz': 50.0, 'line_rate_source': 'host time', 'frames': 5}


def test_arming_again_forgets_the_times_of_the_last_recording():
    recorder = recorded([None] * 3, host=[0, 10 * MS, 20 * MS])
    recorder.set_recording(False); recorder.set_recording(True)      # re-armed: empty buffers
    recorder.offer(np.zeros((1, 1), np.uint16), np.zeros((1, 1), np.uint16), False, None)
    assert len(recorder.take_frames()) == 1 and recorder.last_line_rate == {}
    assert recorder.take_frames() == [] and recorder.last_line_rate == {}    # nothing recorded


# ── engine ──────────────────────────────────────────────────────────────

def bare_engine(camera_hz=None):
    engine = AcquisitionEngine.__new__(AcquisitionEngine)
    engine._lock = threading.Lock()
    engine.recorder = ScanRecorder()
    engine._clock_offset_ns = None
    engine._armed_ns = None
    engine._record_start_ns = None
    engine._clock_sync_pending = False
    engine._camera_hz = camera_hz
    return engine


def rate_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith('Scan line rate:')]


def test_the_engine_reports_and_logs_the_line_rate_next_to_the_cameras(caplog):
    engine = bare_engine(camera_hz=100.0)
    engine.recorder.set_recording(True)
    for i in [n for n in range(101) if n % 5]:                       # every fifth frame lost
        engine.recorder.offer(np.zeros((1, 1), np.uint16), np.zeros((1, 1), np.uint16), False, i * 10 * MS)
    with caplog.at_level(logging.INFO, logger='modules.acquisition.engine'):
        engine.take_recorded_frames()
    info = engine.line_rate_info()
    assert info['frames'] == 80 and info['frames_missing'] == 19 and info['camera_hz'] == 100.0
    assert info['line_rate_hz'] == pytest.approx(79 / 0.98)
    assert rate_lines(caplog) == ['Scan line rate: 80.612 Hz from camera timestamps over 80 frames, '
                                  '19 missing (camera reports 100.000 Hz: 80.6%)']


def test_the_engine_says_when_the_line_rate_is_unknown(caplog):
    engine = bare_engine()
    engine.recorder.set_recording(True)
    engine.recorder.offer(np.zeros((1, 1), np.uint16), np.zeros((1, 1), np.uint16), False, None)
    with caplog.at_level(logging.INFO, logger='modules.acquisition.engine'):
        engine.take_recorded_frames()
    assert engine.line_rate_info() == {}
    assert rate_lines(caplog) == ['Scan line rate: unknown (fewer than 2 timed frames)']


# ── controller: scan metadata and cube header ───────────────────────────

def controller(info, stage_type, raw):
    from controllers.scan_controller import ScanController
    c = object.__new__(ScanController)
    c.preview_thread = SimpleNamespace(line_rate_info=lambda: info)
    c.stage = None if stage_type is None else SimpleNamespace(stage_type=stage_type)
    c._raw_metadata = raw
    return c


INFO = {'line_rate_hz': 80.0, 'line_rate_source': 'camera timestamps', 'frames': 400,
        'frames_missing': 0, 'camera_hz': 100.0}


def test_a_free_scan_gets_the_line_rate_but_no_step():
    info, meta = controller(INFO, 'free', {'stage_type': 'free'})._take_line_rate()
    assert info == INFO                                             # the status bar gets all of it
    assert meta == {'line_rate_hz': 80.0, 'line_rate_source': 'camera timestamps', 'frames_missing': 0}


def test_a_linear_scan_also_gets_the_along_track_step():
    raw = {'speed_um_s': 1000.0, 'speed_um_s_achieved': 996.0}
    assert controller(INFO, 'linear', raw)._take_line_rate()[1]['along_track_step_um'] == 996.0 / 80.0
    assert controller(INFO, 'linear', {'speed_um_s': 1000.0})._take_line_rate()[1]['along_track_step_um'] == 12.5
    assert 'along_track_step_um' not in controller(INFO, 'linear', {})._take_line_rate()[1]
    assert 'along_track_step_um' not in controller(INFO, 'rotation', raw)._take_line_rate()[1]


def test_an_unknown_line_rate_adds_nothing():
    assert controller({}, 'free', {})._take_line_rate() == ({}, {})
    assert controller({}, None, None)._take_line_rate() == ({}, {})
    c = controller(INFO, 'free', {})
    c.preview_thread = SimpleNamespace()                            # a thread without the method
    assert c._take_line_rate() == ({}, {})
    host = {'line_rate_hz': 50.0, 'line_rate_source': 'host time', 'frames': 90}
    assert controller(host, 'free', {})._take_line_rate()[1] == {'line_rate_hz': 50.0,
                                                                  'line_rate_source': 'host time'}


def test_finish_scan_puts_the_line_rate_in_the_metadata_and_the_status_bar():
    from test_reference_roi import controller as scan_controller
    c = scan_controller()
    shown = []
    c.win.set_line_rate = shown.append
    c.preview_thread.line_rate_info = lambda: INFO
    c._raw_metadata = {'stage_type': 'free', 'duration_s': 5.0}
    c.state = c.SCANNING
    c.finish_scan()
    assert shown == [INFO]
    assert c._raw_metadata['line_rate_hz'] == 80.0 and c._raw_metadata['frames_missing'] == 0
    assert c.last_scan_header['line_rate_hz'] == 80.0
    assert c.last_scan_header['line_rate_source'] == 'camera timestamps'


def test_the_header_writes_the_line_rate_and_reads_it_back():
    meta = {'frame_rate_hz': 100.0, 'line_rate_hz': 80.6122449, 'line_rate_source': 'camera timestamps',
            'frames_missing': 19, 'speed_um_s_achieved': 996.0, 'along_track_step_um': 12.35546875}
    lines = metadata_header_lines(meta)
    assert lines == ['frame rate (Hz) = 100', 'line rate measured (Hz) = 80.6122449',
                     'line rate source = camera timestamps', 'frames missing (estimated) = 19',
                     'linear speed achieved (um/s) = 996', 'along-track step (um/line) = 12.35546875']
    parsed = {name.lower(): value for name, value in (line.split(' = ', 1) for line in lines)}
    assert metadata_from_header(parsed) == meta                     # header keys parse lower-case


# ── scan window / status bar ────────────────────────────────────────────

@pytest.fixture
def win():
    import config as app_config
    from windows.scan_window import ScanWindow
    global _APP                                   # kept: an unreferenced QApplication is deleted at once
    _APP = QApplication.instance() or QApplication([])
    window = ScanWindow(app_config.AppConfig())
    yield window
    window.close()


def test_the_status_line_shows_the_line_rate_of_the_last_scan(win):
    assert 'Line rate' not in win.status_info() and win.status_line_rate_warning() == ''
    win.set_line_rate({'line_rate_hz': 99.6, 'line_rate_source': 'host time', 'frames': 900, 'camera_hz': 100.0})
    assert 'Recorded 0  ·  Line rate 99.6 Hz  ·  Y ' in win.status_info()
    assert win.status_line_rate_warning() == ''                     # within 5% of the camera
    win.set_line_rate(None)                                         # the next scan starts
    assert 'Line rate' not in win.status_info()
    win.set_line_rate({})                                           # a scan too short to measure
    assert 'Line rate' not in win.status_info()


def test_the_warning_names_a_low_line_rate_and_missing_frames(win):
    win.set_line_rate({'line_rate_hz': 82.0, 'frames': 900, 'frames_missing': 1234, 'camera_hz': 100.0})
    assert win.status_line_rate_warning() == ('Line rate 82% of camera (82.0 / 100.0 Hz)  ·  '
                                              '1,234 frames missing')
    win.set_line_rate({'line_rate_hz': 82.0, 'frames': 900})         # the camera reports no frame rate
    assert win.status_line_rate_warning() == ''
    win.set_line_rate({'line_rate_hz': 82.0, 'frames': 20, 'camera_hz': 100.0})   # too short to judge
    assert win.status_line_rate_warning() == ''
    win.set_line_rate({'line_rate_hz': 100.0, 'frames': 20, 'frames_missing': 2, 'camera_hz': 100.0})
    assert win.status_line_rate_warning() == '2 frames missing'      # counted, so always shown


def test_the_main_status_bar_shows_the_warning_in_its_own_label(win):
    from PyQt5.QtWidgets import QMainWindow, QMdiArea
    import windows.main_window as main_window_module

    class Shell(QMainWindow):                                       # the shell's status bar only
        _create_status_timer = main_window_module.MainWindow._create_status_timer
        _update_status_bar = main_window_module.MainWindow._update_status_bar

    host = Shell()
    host.mdi = QMdiArea()
    host.setCentralWidget(host.mdi)
    host._create_status_timer()
    host._status_timer.stop()
    host.mdi.addSubWindow(win).show()
    host.show()
    host.mdi.setActiveSubWindow(host.mdi.subWindowList()[0])
    host._update_status_bar()
    assert not host.line_rate_status.isVisible()
    win.set_line_rate({'line_rate_hz': 82.0, 'frames': 900, 'camera_hz': 100.0})
    host._update_status_bar()
    assert host.line_rate_status.isVisible()
    assert host.line_rate_status.text() == 'Line rate 82% of camera (82.0 / 100.0 Hz)'
    win.set_line_rate(None)
    host._update_status_bar()
    assert not host.line_rate_status.isVisible()
    host.close()
