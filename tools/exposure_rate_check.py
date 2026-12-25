"""Does the camera deliver the frame rate it reports, at every exposure?

A camera whose frame rate is a timer skips a tick that comes before the exposure is over: at 121.6 Hz an exposure just over
8 ms gives 60.8 Hz. ``GenICamBackend.set_params`` sets the rate that fits the exposure; this measures the result with the
camera's own frame numbers and clock (host time when it has none). Close the application first::

    python3 tools/exposure_rate_check.py                      # about half a minute
    python3 tools/exposure_rate_check.py --exposures 8 10 15

The camera is the one of ``config/camera.json``. Only gain, exposure and frame rate are written; the exposure of the
configuration is put back. When a rate is not reached, longer gaps between exposure and frame are tried and the shortest
that works is printed (``FRAME_GAP_US`` in modules/camera/genicam.py). Exit code 0: every exposure reached its rate.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EXPOSURES_MS = (5.0, 8.0, 8.5, 10.0, 12.0, 15.0, 16.0, 20.0, 30.0)
GAPS_US = (500.0, 1000.0, 2000.0, 4000.0)
REACHED = 0.98                      # of the rate the camera reports


def measure(camera, exposure_ms: float, gain: float, seconds: float):
    """``(reported Hz, delivered Hz, frames lost on the way)`` at ``exposure_ms``."""
    camera.set_params(gain=gain, exposure_ms=exposure_ms)
    reported = camera.frame_rate()
    camera.start_stream()
    try:
        stamps = []
        wanted = max(8, math.ceil(seconds * (reported or 50.0)))
        deadline = time.perf_counter() + 4 * seconds + 5
        for i in range(wanted + 3):                         # the first frames after a start are not regular
            frame = camera.read_frame_raw(timeout_ms=2000)
            info = camera.last_frame_info or (None, None)
            if frame is not None and i >= 3:
                stamps.append((info[0], info[1], time.perf_counter_ns()))
            if time.perf_counter() > deadline:
                break
    finally:
        camera.stop_stream()
    if len(stamps) < 3:
        return reported, 0.0, 0
    first, last = stamps[0], stamps[-1]
    clock = 0 if first[0] is not None and last[0] is not None else 2
    received = len(stamps) - 1
    sent = received if first[1] is None or last[1] is None else last[1] - first[1]
    if sent < received:                                     # the frame number started again
        sent = received
    return reported, sent * 1e9 / (last[clock] - first[clock]), sent - received


def check(camera, exposures, gain: float, seconds: float, say=print) -> bool:
    """Measure every exposure of an open camera; True when each reached its rate."""
    say(f"{'exposure':>10} {'reported':>10} {'delivered':>10} {'possible':>10} {'lost':>5}")
    slow, wrong = [], []
    for exposure in exposures:
        reported, real, lost = measure(camera, exposure, gain, seconds)
        fine = bool(reported) and real >= REACHED * reported and lost <= 0.05 * seconds * reported
        applied = real <= 1.02 * 1000.0 / exposure           # no camera is faster than its exposure
        fine = fine and applied
        say(f"{exposure:>7.1f} ms {reported or 0:>7.1f} Hz {real:>7.1f} Hz {1000.0 / exposure:>7.1f} Hz {lost:>5}  "
            f"{'PASS' if fine else 'FAIL'}{'' if applied else '  (this exposure was not applied)'}")
        if not fine:
            (slow if applied else wrong).append(exposure)
    if slow and hasattr(camera, "FRAME_GAP_US"):
        exposure, before = slow[0], camera.FRAME_GAP_US
        try:
            for gap in GAPS_US:
                camera.FRAME_GAP_US = gap
                reported, real, _ = measure(camera, exposure, gain, seconds)
                say(f"  {exposure} ms with a gap of {gap:.0f} us: reported {reported or 0:.1f} Hz, delivered {real:.1f} Hz")
                if reported and real >= REACHED * reported:
                    say(f"  FRAME_GAP_US = {gap:.0f} is enough")
                    break
        finally:
            camera.FRAME_GAP_US = before
    return not slow and not wrong


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exposures", type=float, nargs="+", default=list(EXPOSURES_MS), metavar="MS")
    parser.add_argument("--seconds", type=float, default=1.5, help="measured per exposure")
    args = parser.parse_args(argv)
    from config import load_app_config
    from modules.camera import create_backend
    config = load_app_config()
    gain, exposure = config.default_gain, config.default_exposure_ms
    camera = create_backend(config)
    camera.open()
    try:
        if camera.frame_rate() is None:
            print("this camera reports no frame rate: nothing to compare")
            return 2
        print(f"{camera.model_name()}  bin {camera.current_bin}  {camera.info.width}x{camera.info.height}  gain {gain}")
        fine = check(camera, args.exposures, gain, args.seconds)
        camera.set_params(gain=gain, exposure_ms=exposure)
    finally:
        camera.close()
    print("ALL PASSED" if fine else "FAILED")
    return 0 if fine else 1


if __name__ == "__main__":
    sys.exit(main())
