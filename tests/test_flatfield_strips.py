"""Flat-field Detect: the areas running from top to bottom, their boxes and their x."""
import numpy as np
import pytest

from modules.flatfield.strips import find_areas

ROWS, FRAMES = 320, 400


def scene(*bars, board=None):
    """A dark scene with vertical bars ``(x0, x1, level)``, on a board ``(x0, x1, level)`` if given."""
    img = np.full((ROWS, FRAMES), 700.0, np.float32)
    for x0, x1, level in ([board] if board else []) + list(bars):
        img[:, x0:x1] = level
    return img + np.random.default_rng(0).normal(0, 20, img.shape).astype(np.float32)


def spans(areas):
    return sorted(area.box[:2] for area in areas)


def test_a_strip_from_top_to_bottom_is_found():
    (area,) = find_areas(scene((100, 140, 6000)))
    assert area.box[0] == pytest.approx(100, abs=4) and area.box[1] == pytest.approx(139, abs=4)
    assert area.box[2:] == (0, ROWS - 1)


def test_a_grey_bar_and_a_white_one_beside_it_are_two_areas():
    assert len(find_areas(scene((100, 140, 3500), (140, 180, 6000)))) == 2


def test_what_is_no_target():
    short = scene((100, 140, 6000))
    short[250:] = 700
    assert find_areas(short) == []                                   # stops short of the bottom
    assert find_areas(scene(board=(0, FRAMES, 6000))) == []          # a background
    assert find_areas(scene(board=(60, 340, 6000))) == []            # a wide board
    lit = scene(board=(40, 360, 6000))
    lit[:, 40:360] *= np.linspace(0.65, 1.0, 320, dtype=np.float32)
    assert find_areas(lit) == []                                     # no slice of an unevenly lit one
    assert find_areas(np.zeros((ROWS, FRAMES))) == []


def test_a_bar_on_a_wide_board_is_found_without_the_board():
    found = spans(find_areas(scene((150, 190, 3500), board=(100, 360, 6000))))
    assert any(abs(x0 - 150) <= 4 and abs(x1 - 189) <= 4 for x0, x1 in found)
    assert all(x1 - x0 < 100 for x0, x1 in found)
