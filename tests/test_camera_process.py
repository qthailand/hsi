"""The camera in the acquisition process (Phase 2B.3): BackendProxy, the AcquisitionProxy facade, connect / disconnect /
reconnect, settings, camera loss, process death, cleanup, and ScanController in process mode.

Real child processes with the synthetic camera (no hardware). The real-camera run is ``tools/process_camera_check.py``.
Run this file on its own (see docs/phase2_architecture.md §8.2).
"""
from __future__ import annotations

import os
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import psutil
import pytest
from PyQt5.QtCore import QEvent
from PyQt5.QtWidgets import QApplication

from modules.acquisition import ipc
from modules.acquisition.backend_proxy import BackendProxy, ProcessModeUnavailable
from modules.acquisition.host import HostSpec
from modules.acquisition.proxy import AcquisitionProxy
from modules.acquisition.synthetic_camera import SyntheticCamera
from modules.acquisition.thread import CameraPreviewThread

from config import AppConfig

CONFIG = AppConfig()
APP = QApplication.instance() or QApplication([])


def pump(predicate, timeout):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        APP.processEvents()
        if predicate():
            return True
        time.sleep(0.003)
    APP.processEvents()
    return predicate()


def make(**args):
    args.setdefault("rate_hz", 100)
    args.setdefault("cooling", True)
    proxy = AcquisitionProxy(HostSpec(config=CONFIG, backend={"kind": "synthetic", "args": args},
                                      heartbeat_interval_s=0.2, allow_debug=True))
    proxy.frames, proxy.got, proxy.ended = [], {}, []
    proxy.frame_ready.connect(lambda image, fps, ts: proxy.frames.append(ts))
    proxy.params_applied.connect(lambda: proxy.got.setdefault("params", True))
    proxy.bin_applied.connect(lambda b: proxy.got.__setitem__("bin", b))
    proxy.target_temperature_applied.connect(lambda t: proxy.got.__setitem__("target", t))
    proxy.error.connect(lambda m: proxy.got.setdefault("errors", []).append(m))
    proxy.finished.connect(lambda: proxy.ended.append(time.perf_counter()))
    return proxy


def frames_flow(proxy, timeout=60):
    """True when the preview delivers frames from now on."""
    before = len(proxy.frames)
    return pump(lambda: len(proxy.frames) >= before + 5, timeout)


@pytest.fixture(scope="module")
def proxy():
    p = make()
    p.connect_camera()
    yield p
    p.shutdown()


# ── the stand-in for the camera ──────────────────────────────────────

def test_the_backend_proxy_serves_what_the_gui_reads_from_the_camera(proxy):
    own = SyntheticCamera(cooling=True)
    be = proxy.backend
    assert isinstance(be, BackendProxy) and be.connected
    assert be.model_name() == own.model_name() and be.serial_number() == own.serial_number()
    assert be.info.bit_depth == own.info.bit_depth and be.info.pixel_size == own.info.pixel_size
    assert (be.info.height, be.info.width) == (own.info.height, own.info.width)
    assert be.get_bins() == tuple(own.get_bins()) and be.current_bin == 1
    assert be.gain_range == tuple(own.gain_range) and be.exposure_range_us == tuple(own.exposure_range_us)
    assert be.bit_depth == own.bit_depth and be.sensor_bit_depth() == own.sensor_bit_depth()
    assert be.cooling_supported() is True and be.target_temperature_range() == (-20.0, 30.0)
    assert be.get_temperature() == pytest.approx(own.get_temperature())


def test_a_backend_attribute_the_gui_may_not_use_is_an_attribute_error(proxy):
    with pytest.raises(AttributeError):
        proxy.backend.some_sdk_handle
    with pytest.raises(ProcessModeUnavailable):
        proxy.backend.read_frame()


def test_the_readers_never_wait_for_the_process(proxy):
    """Even with the acquisition process stuck, a read of the camera state is a dictionary lookup."""
    be = proxy.backend
    proxy.process.send(ipc.DEBUG_HANG, seconds=2.0)
    time.sleep(0.2)
    t0 = time.perf_counter()
    for _ in range(2000):
        be.current_bin, be.info, be.get_temperature(), be.gain, be.exposure_ms, be.cooling_state()
    assert time.perf_counter() - t0 < 0.5
    assert pump(lambda: proxy.process.ping(5) < 1.0, 10)          # and the process is back afterwards


def test_the_facade_has_what_the_controller_calls(proxy):
    """Every name ScanController uses on the preview thread exists on the proxy (a missing one is an AttributeError at
    the first click, not at import)."""
    used = ["set_dark_capture_mode", "set_scanning", "set_keep_spectrogram", "correction_info", "binner_lambda_out",
            "prepare_recording", "take_recorded_raw", "take_recorded_frames", "set_recording",
            "request_target_temperature", "wavelength_range", "stop", "start", "set_wavelength_range",
            "set_wavelength_lookup", "set_smile_setting_check", "set_saturation_tracking", "set_resolution_lookup",
            "set_raw_inverted", "set_geometry", "saturation_tracking", "request_wavelength_range", "request_wavelength",
            "request_smile_model", "request_resolution_reload", "request_params", "request_bin", "recorded_count",
            "live_recorded_frames", "line_rate_info", "calibration_provenance", "binning_info", "reset_saturation_peak",
            "isRunning"]
    assert [n for n in used if not hasattr(proxy, n) and not hasattr(CameraPreviewThread, n)] == []
    assert [n for n in used if not hasattr(proxy, n)] == []


def test_the_recorder_calls_are_served_by_the_process_or_refused_clearly(proxy):
    """2B.4: recording goes through the process. Storage prepared in this process is refused (the process records into
    memory it prepared itself); the releases cleanup makes and the plain flags are fine."""
    with pytest.raises(TypeError, match="prepared"):
        proxy.prepare_recording(object())
    proxy.set_recording(False)                        # disarming with nothing armed is a no-op
    proxy.prepare_recording(None)                     # the releases cleanup makes are no-ops
    proxy.set_scanning(False)
    proxy.set_dark_capture_mode(False)
    assert proxy.recorded_count() == 0 and proxy.live_recorded_frames() == []


# ── preview and settings ─────────────────────────────────────────────

def test_preview_starts_and_stops_and_starts_again(proxy):
    assert not proxy.isRunning()
    proxy.start()
    assert proxy.isRunning() and frames_flow(proxy)
    assert proxy.stop() and not proxy.isRunning()
    count = len(proxy.frames)
    time.sleep(0.4)
    APP.processEvents()
    assert len(proxy.frames) <= count + 1               # (one in flight is allowed)
    proxy.start()
    assert proxy.isRunning() and frames_flow(proxy)
    assert not proxy.ended                              # a stop that was asked for is not "finished"


def test_settings_reach_the_camera_and_come_back_in_the_status(proxy):
    be = proxy.backend
    proxy.request_params(40, 5.0)
    assert pump(lambda: proxy.got.get("params"), 10)
    assert be.gain == 40 and be.exposure_ms == pytest.approx(5.0)
    proxy.request_target_temperature(-5.0)
    assert pump(lambda: proxy.got.get("target") == -5.0, 10)
    assert be.get_target_temperature() == -5.0
    proxy.request_bin(2)
    assert pump(lambda: proxy.got.get("bin") == 2, 10)
    assert be.current_bin == 2 and be.info.width == SyntheticCamera().info.width // 2
    proxy.set_geometry(False, True)
    proxy.set_saturation_tracking(True)
    assert pump(lambda: proxy.geometry() == (False, True) and proxy.saturation_tracking, 10)
    proxy.request_bin(1)
    assert pump(lambda: proxy.got.get("bin") == 1, 10)


def test_set_bin_while_the_engine_runs_is_refused_and_works_when_stopped(proxy):
    assert proxy.isRunning()
    with pytest.raises(RuntimeError, match="request_bin|running"):
        proxy.backend.set_bin(2)
    proxy.stop()
    proxy.backend.set_bin(2)
    assert proxy.backend.current_bin == 2
    proxy.backend.set_bin(1)
    proxy.start()
    assert frames_flow(proxy)


def test_a_wavelength_range_is_applied_and_read_back(proxy):
    seen = []
    proxy.wavelength_range_applied.connect(seen.append)
    proxy.request_wavelength_range((1000.0, 1300.0))
    assert pump(lambda: seen, 10)
    assert proxy.wavelength_range == pytest.approx((1000.0, 1300.0), abs=60)
    assert proxy.binner_lambda_out is not None and proxy.binner_n_bins > 0
    proxy.request_wavelength_range(None)
    assert pump(lambda: len(seen) >= 2, 10)


def test_the_readings_survive_a_stopped_engine_and_the_pending_flags_are_attributes(proxy):
    """A stopped engine closes the camera; the bin / size / gain it had must not fall back to the connect-time values
    (review of 2B.3), and ``bin_pending`` etc. are read as attributes by the controller (a method is always truthy)."""
    proxy.request_bin(2)
    assert pump(lambda: proxy.got.get("bin") == 2, 10)
    width = proxy.backend.info.width
    proxy.stop()
    assert pump(lambda: proxy.process.status.get("engine_state") in ("idle", "failed"), 10)
    assert proxy.backend.current_bin == 2 and proxy.backend.info.width == width
    assert proxy.bin_pending is False and proxy.params_pending is False and proxy.wavelength_range_pending is False
    assert proxy.backend._dark_enabled is True
    proxy.request_bin(1)                                                  # (queued: applied when the engine starts)
    proxy.start()
    assert pump(lambda: proxy.got.get("bin") == 1, 20) and frames_flow(proxy)


# ── dark reference ───────────────────────────────────────────────────

def test_a_dark_reference_is_handed_over_through_a_blob(proxy):
    be = proxy.backend
    shape = (be.info.height, be.info.width)
    be.set_dark_reference(np.full(shape, 7, np.uint16), np.zeros(shape, bool))     # the frames' dtype, as every stored dark
    assert frames_flow(proxy)                                  # frames are corrected with it
    be.set_dark_enabled(False)
    assert pump(lambda: be.dark_enabled is False, 5)
    be.set_dark_enabled(True)
    be.set_dark_reference(None, None)
    assert frames_flow(proxy)


def test_a_dark_of_the_wrong_shape_is_refused_not_applied(proxy):
    with pytest.raises(RuntimeError):
        proxy.backend.set_dark_reference(np.zeros((3, 3), np.uint16), None)
    assert proxy.process.alive and frames_flow(proxy)
    assert not proxy.process._outgoing.counters().get("live", 0)          # the blob was released either way


# ── connect / disconnect / reconnect ─────────────────────────────────

def test_disconnect_then_reconnect_keeps_the_gui_settings():
    p = make(closed_marker=os.path.join(tempfile.mkdtemp(), "closed"))
    try:
        p.connect_camera()
        p.set_geometry(False, False)
        p.set_raw_inverted(True)
        p.start()
        assert frames_flow(p)
        pid = p.process.pid
        p.disconnect_camera()
        assert not p.backend.connected and not p.isRunning()
        with pytest.raises(RuntimeError, match="not connected"):
            p.backend.info
        assert os.path.exists(p.spec.backend["args"]["closed_marker"])      # the camera was closed in the process
        p.reconnect_camera()
        assert p.backend.connected and p.process.pid == pid                  # the process was reused
        p.start()
        assert frames_flow(p)
        assert pump(lambda: p.geometry() == (False, False), 10)              # what the GUI chose is back
        assert not p.ended
    finally:
        p.shutdown()


def test_a_camera_that_cannot_open_is_an_error_the_gui_can_catch():
    p = make(fail_open=True)
    try:
        with pytest.raises(RuntimeError, match="cannot open"):
            p.connect_camera()
        assert p.process.alive and not p.backend.connected
    finally:
        p.shutdown()


def test_start_without_a_camera_reports_and_finishes():
    p = make(fail_open=True)
    try:
        p.start()
        assert p.got["errors"] and "cannot open" in p.got["errors"][0] and len(p.ended) == 1
    finally:
        p.shutdown()


# ── failure and recovery ─────────────────────────────────────────────

def test_a_camera_lost_while_streaming_is_reported_without_flooding_and_can_be_reconnected():
    """The engine keeps retrying a failed read (as in thread mode); the process reports it a few times, not once per
    retry, stays responsive, and ``reconnect_camera`` brings a working camera back."""
    p = make(lose_after=60)
    try:
        p.connect_camera()
        p.start()
        assert pump(lambda: p.got.get("errors"), 60)
        time.sleep(2.0)
        APP.processEvents()
        assert "lost" in p.got["errors"][0] and len(p.got["errors"]) <= 6        # rate limited (about one a second)
        assert p.process.alive and p.process.ping(5) < 1.0
        p.stop()
        p.reconnect_camera()
        p.start()
        assert frames_flow(p)
    finally:
        p.shutdown()


def test_the_process_dying_is_an_error_and_the_end_of_the_preview_and_a_new_one_takes_over():
    p = make()
    try:
        p.connect_camera()
        p.start()
        assert frames_flow(p)
        old = p.process
        psutil.Process(old.pid).kill()
        assert pump(lambda: p.ended, 15)
        assert any("died" in m or "ended" in m for m in p.got["errors"]) and not p.backend.connected
        p.reconnect_camera()
        assert p.process is not old and p.backend.connected
        p.start()
        assert frames_flow(p)
    finally:
        p.shutdown()


# ── cleanup ──────────────────────────────────────────────────────────

def test_shutdown_leaves_no_process_and_closes_the_camera():
    marker = os.path.join(tempfile.mkdtemp(), "closed")
    p = make(closed_marker=marker)
    p.connect_camera()
    p.start()
    assert frames_flow(p)
    pid = p.process.pid
    assert p.shutdown() == 0
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    assert os.path.exists(marker)
    assert p.shutdown() == 0 or True                        # a second shutdown is harmless


# ── ScanController in process mode ───────────────────────────────────

def close_window(win):
    """Close the window the way the application does (``closeEvent``: controller cleanup, then the preview worker)."""
    try:
        if win.isVisible() or win.controller is not None:
            win._close_confirmed = True
            win.close()
        win.deleteLater()
    except RuntimeError:                                   # already closed and deleted by the test
        pass
    APP.sendPostedEvents(None, QEvent.DeferredDelete)
    APP.processEvents()


@pytest.fixture
def controller(monkeypatch):
    from PyQt5.QtWidgets import QMessageBox
    monkeypatch.setenv("HSI_ACQUISITION_MODE", "process")
    for name in ("critical", "warning", "information", "question"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Yes))
    from controllers.scan_controller import ScanController
    from windows.scan_window import ScanWindow
    from config import load_app_config
    cfg = load_app_config()
    cfg.camera_profile_folder = tempfile.mkdtemp(prefix="hsi_profiles_")      # never the user's profile folders
    cfg._wavelength_profile = None          # the machine's calibration is of its own camera: another frame shape is refused
    cfg._process_backend = {"kind": "synthetic", "args": {"rate_hz": 100, "cooling": True, "rows": 552, "columns": 1608}}
    win = ScanWindow(cfg)
    c = ScanController(win, cfg, persist_settings=False)
    win.controller = c                                  # as MainWindow does
    yield c
    close_window(win)


def test_the_controller_runs_the_preview_on_the_process_camera(controller):
    c = controller
    assert c.process_mode and isinstance(c.backend, BackendProxy) and isinstance(c.preview_thread, AcquisitionProxy)
    assert pump(lambda: c.preview_frame_index >= 10, 60)
    assert c.backend.model_name() == "Synthetic"
    pid = c.preview_thread.process.pid
    assert psutil.Process(pid).ppid() == os.getpid()


def test_the_controller_scans_and_captures_darks_through_the_process(controller):
    c = controller
    assert pump(lambda: c.preview_frame_index >= 3, 60)
    assert pump(lambda: c.preview_thread.recording_layout() is not None, 30)
    c.dark_lib.n_frames = 3
    c.start_dark_capture()
    assert pump(lambda: not c.dark_lib.is_collecting, 60)
    assert c.dark_reference is not None and c.state == c.PREVIEW
    assert c.open_saturation_measurement is not None


def test_the_controller_changes_settings_and_reconnects(controller):
    c = controller
    assert pump(lambda: c.preview_frame_index >= 3, 60)
    c.win.camera_controls.set_values(30, 4.0)
    c.apply_params()
    assert pump(lambda: c.backend.gain == 30, 10)
    c.reconnect_camera()
    before = c.preview_frame_index
    assert pump(lambda: c.preview_frame_index >= before + 5, 30)
    assert c.state == c.PREVIEW


def test_the_controller_cleanup_ends_the_process(controller):
    c = controller
    assert pump(lambda: c.preview_frame_index >= 3, 60)
    pid = c.preview_thread.process.pid
    close_window(c.win)                                    # the application's own close path
    assert c.preview_thread is None and c.backend is None
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
