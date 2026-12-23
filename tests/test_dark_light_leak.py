"""Dark light-leak check, dark history and the dark identity in the radiometric reference key."""
import os

import numpy as np

from modules.dark.library import DarkFrameLibrary, light_leak
from modules.radiometric.reference import ReferenceKey


def _dark(h=256, w=400, seed=0):
    rng = np.random.default_rng(seed)
    frame = 6400 + rng.normal(0, 30, (h, w)) + rng.normal(0, 20, (1, w))     # offset, noise, column pattern
    return np.clip(frame, 0, 65535).astype(np.uint16)


def _with_lines(frame, columns=(90, 170), height=900.0):
    out = frame.astype(np.float64)
    x = np.arange(frame.shape[1])
    for c in columns:
        out += height * np.exp(-0.5 * ((x - c) / 1.5) ** 2)[None, :]
    return np.clip(out, 0, 65535).astype(np.uint16)


def test_clean_dark_and_hot_column_are_not_a_leak():
    frame = _dark()
    assert light_leak(frame) is None
    hot = frame.copy()
    hot[:, 200] = 20000                                  # one-pixel-wide hot column
    assert light_leak(hot) is None


def test_spectral_lines_are_found():
    leak = light_leak(_with_lines(_dark()))
    assert leak is not None
    assert set(leak["columns"][:2]) == {90, 170}
    assert leak["peak_counts"] > 500


def test_leaky_capture_is_refused_and_replaced_file_goes_to_history(tmp_path):
    lib = DarkFrameLibrary(str(tmp_path), n_frames=2)
    lib.start_capture(2, 8.0, 1.0)
    assert [lib.add_frame(_with_lines(_dark()), 21.0) for _ in range(2)] == [False, True]
    assert lib.last_capture["saved"] is None and lib.last_capture["light_leak"] is not None
    assert lib.load(2, 8.0, 1.0, 21.0) is None           # nothing stored

    for seed in (1, 2):
        lib.start_capture(2, 8.0, 1.0)
        for _ in range(2):
            lib.add_frame(_dark(seed=seed), 21.0)
    assert lib.last_capture["replaced"] is not None
    history = os.listdir(tmp_path / "history")
    assert len(history) == 1 and history[0].startswith("dark_b2_e8.0_g1.0_t+21.")
    loaded = lib.load(2, 8.0, 1.0, 21.0)
    assert loaded["captured_at"] and loaded["filename"] == "dark_b2_e8.0_g1.0_t+21.npz"


def test_reference_key_compares_the_dark_when_both_know_it():
    base = dict(camera_bin=2, exposure_ms=8.0, gain=1.0, dark_corrected=True, dark_file="cam/dark/d.npz")
    ref = ReferenceKey.from_scan({**base, "dark_captured": "2026-11-18T10:05:00+07:00"}, [900.0, 905.0], 10)
    same = ReferenceKey.from_scan({**base, "dark_captured": "2026-11-18T10:05:00+07:00"}, [900.0, 905.0], 10)
    other = ReferenceKey.from_scan({**base, "dark_captured": "2026-11-18T11:00:00+07:00"}, [900.0, 905.0], 10)
    assert ref.mismatch(same) == []
    assert any(p.startswith("dark reference") for p in ref.mismatch(other))
    older = ReferenceKey.from_dict({k: v for k, v in ref.to_dict().items() if k != "dark_reference"})
    assert older.mismatch(other) == []                   # references made before it was recorded
    assert ReferenceKey.from_dict(ref.to_dict()) == ref
