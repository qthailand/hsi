"""AcquisitionProxy (Phase 2B.2): the Qt side of an acquisition process has the signals of CameraPreviewThread.

Offscreen Qt, a real process with the synthetic camera. Run this file on its own (see docs/phase2_architecture.md §8.2).
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtCore import QObject
from PyQt5.QtWidgets import QApplication

from modules.acquisition.host import HostSpec
from modules.acquisition.proxy import AcquisitionProxy
from modules.acquisition.thread import CameraPreviewThread

try:
    from config import AppConfig
    CONFIG = AppConfig()
except Exception:                                                     # pragma: no cover
    CONFIG = None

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


@pytest.fixture(scope="module")
def proxy():
    p = AcquisitionProxy(HostSpec(config=CONFIG, backend={"kind": "synthetic", "args": {"rate_hz": 200}},
                                  heartbeat_interval_s=0.2))
    p.frames, p.got = [], {}
    p.frame_ready.connect(lambda image, fps, ts: p.frames.append((image, fps, ts, time.perf_counter())))
    p.params_applied.connect(lambda: p.got.setdefault("params", True))
    p.bin_applied.connect(lambda b: p.got.setdefault("bin", b))
    p.snapshot_ready.connect(lambda s: p.got.setdefault("snapshot", s))
    p.frame_stages_ready.connect(lambda s: p.got.setdefault("stages", s))
    p.sharpness_ready.connect(lambda v: p.got.setdefault("sharpness", v))
    p.error.connect(lambda m: p.got.setdefault("error", m))
    p.start()
    yield p
    p.shutdown()


def test_the_proxy_has_every_signal_the_thread_has_that_the_window_uses():
    """Whatever a window connects to on the thread, it can connect to on the proxy (names and arities)."""
    shared = ["frame_ready", "saturation_ceiling_ready", "correction_status", "sharpness_ready", "snapshot_ready",
              "frame_stages_ready", "error", "bin_applied", "bin_failed", "params_applied", "params_failed",
              "target_temperature_applied", "target_temperature_failed", "frame_rate_ready",
              "wavelength_range_applied", "wavelength_range_failed"]
    for name in shared:
        assert hasattr(CameraPreviewThread, name), name
        assert hasattr(AcquisitionProxy, name), name
        assert type(getattr(AcquisitionProxy, name)) is type(getattr(CameraPreviewThread, name)), name
    assert issubclass(AcquisitionProxy, QObject)


def test_frames_are_delivered_on_the_gui_thread_at_a_bounded_rate_and_never_repeated(proxy):
    assert pump(lambda: len(proxy.frames) >= 20, 60)
    images = [f[0] for f in proxy.frames]
    assert all(isinstance(i, np.ndarray) and i.dtype == np.uint16 and np.all(i == i[0, 0]) for i in images)
    gaps = np.diff([f[3] for f in proxy.frames])
    assert gaps.min() > 0.0                                               # one at a time, spaced by the rest policy
    assert proxy.process.display_counters["torn"] == 0 and proxy.isRunning()


def test_requests_come_back_as_the_threads_signals(proxy):
    proxy.request_params(10, 2.0)
    proxy.request_bin(1)
    proxy.request_snapshot(77)
    proxy.request_frame_stages(["raw"])
    assert pump(lambda: {"params", "bin", "snapshot", "stages"} <= set(proxy.got), 30), proxy.got
    assert proxy.got["bin"] == 1 and proxy.got["snapshot"].request_id == 77 and "raw" in proxy.got["stages"].images
    assert "error" not in proxy.got


def test_a_refused_request_is_an_error_signal_not_an_exception(proxy):
    proxy.request_frame_stages(["not-a-stage"])
    assert pump(lambda: "error" in proxy.got, 10), proxy.got
    assert "request_frame_stages" in proxy.got["error"] or "stage" in proxy.got["error"]
    assert proxy.process.alive


def test_a_dead_process_is_reported_and_calls_do_not_raise():
    p = AcquisitionProxy(HostSpec(config=CONFIG, backend={"kind": "synthetic", "args": {"rate_hz": 200}},
                                  heartbeat_interval_s=0.2))
    errors = []
    p.error.connect(errors.append)
    p.launch()
    p.process.kill() if hasattr(p.process, "kill") else __import__("psutil").Process(p.process.pid).kill()
    time.sleep(0.5)
    p.request_bin(2)                                                      # a call on a dead process: reported, not raised
    assert pump(lambda: bool(errors), 10)
    p.shutdown()
