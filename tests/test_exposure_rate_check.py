"""tools/exposure_rate_check.py: tells a camera that skips ticks from one that keeps its rate."""
import importlib.util
import math
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location("exposure_rate_check", Path(__file__).parents[1] / "tools" / "exposure_rate_check.py")
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


class Camera:
    """Frames at the ticks of ``rate``; needs ``gap_us`` besides the exposure. ``fits``: sets the rate as the backend does."""
    FRAME_GAP_US = 250.0

    def __init__(self, gap_us=200.0, fits=True, drop=False):
        self.gap_us, self.fits, self.drop = gap_us, fits, drop
        self.ns, self.id, self.last_frame_info = 0, 0, None

    def set_params(self, gain, exposure_ms):
        self.us = exposure_ms * 1000.0
        self.rate = min(121.6, 1e6 / (self.us + self.FRAME_GAP_US)) if self.fits else 121.6

    def frame_rate(self): return self.rate
    def start_stream(self): pass
    def stop_stream(self): pass

    def read_frame_raw(self, timeout_ms):
        steps = 2 if self.drop and self.id == 10 else 1
        self.id += steps
        self.ns += int(steps * 1e9 / self.rate * math.ceil((self.us + self.gap_us) * self.rate / 1e6 - 1e-9))
        self.last_frame_info = (self.ns, self.id)
        return np.zeros((2, 2), np.uint16)


def run(camera, exposures=(5.0, 10.0, 20.0)):
    lines = []
    return tool.check(camera, exposures, 1, 0.5, lines.append), "\n".join(lines)


def test_a_camera_that_follows_its_exposure_passes():
    fine, text = run(Camera())
    assert fine and text.count("PASS") == 3 and "97.6 Hz" in text


def test_a_skipping_camera_fails_with_its_real_rate():
    fine, text = run(Camera(fits=False))
    assert not fine and "60.8 Hz" in text and "40.5 Hz" in text and text.count("PASS") == 1


def test_the_gap_the_camera_needs_is_found_and_the_setting_kept():
    camera = Camera(gap_us=800.0)
    fine, text = run(camera, (10.0,))
    assert not fine and "FRAME_GAP_US = 1000 is enough" in text and camera.FRAME_GAP_US == 250.0


def test_an_exposure_the_camera_did_not_take_is_not_a_pass():
    camera = Camera()
    change = camera.set_params
    camera.set_params = lambda gain, exposure_ms: change(gain, min(exposure_ms, 8.0))
    fine, text = run(camera, (5.0, 30.0))
    assert not fine and "not applied" in text and text.count("PASS") == 1


def test_a_frame_lost_on_the_way_is_not_a_slow_camera():
    fine, text = run(Camera(drop=True), (10.0,))
    assert fine and " 1  PASS" in text
