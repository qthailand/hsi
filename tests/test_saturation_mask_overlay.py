"""The finished scan's clipped pixels as a "Show Mask" layer over the realtime cube preview."""
from types import SimpleNamespace

import numpy as np
from PyQt5.QtWidgets import QApplication

from controllers.scan_controller import ScanController
from modules.cube_preview import RealtimeCubePreviewWidget
from modules.cube_preview.widget import SATURATION_MASK_RGB
from modules.saturation_mask import FrameSaturation, SaturationRecord, scan_clipped_map

ROWS, BANDS = 12, 30
WIDTH = np.full(BANDS, 4)


def _record(clipped=(), near=()):
    """A line whose ``clipped`` (row, band) cells clipped and ``near`` ones were only near."""
    clip = np.zeros((ROWS, BANDS), dtype=bool)
    near_mask = np.zeros((ROWS, BANDS), dtype=bool)
    for y, b in clipped:
        clip[y, b] = near_mask[y, b] = True
    for y, b in near:
        near_mask[y, b] = True
    frame = FrameSaturation(clip, near_mask, clip * np.float32(0.25), near_mask * np.float32(0.5),
                            0.01 if clipped else 0.0, 0.02 if near_mask.any() else 0.0, 4095, 0.98)
    return SaturationRecord.from_frame(frame, WIDTH)


def test_clipped_rows_sparse_and_dense_forms():
    sparse = _record(clipped=[(2, 5), (2, 9), (7, 0)], near=[(4, 4)])
    assert sparse.near_index is not None
    assert np.flatnonzero(sparse.clipped_rows()).tolist() == [2, 7]
    many = [(y, b) for y in range(ROWS) for b in range(0, BANDS, 2)]     # dense: packed positions
    dense = _record(clipped=[c for c in many if c[0] in (1, 10)], near=many)
    assert dense.near_packed is not None
    assert np.flatnonzero(dense.clipped_rows()).tolist() == [1, 10]
    assert not _record(near=[(3, 3)]).clipped_rows().any()                # near only: no mask
    assert not _record().clipped_rows().any()


def test_scan_map_is_one_column_per_line_and_counts_unchecked_lines():
    other_height = SaturationRecord.from_frame(
        FrameSaturation(np.ones((5, BANDS), bool), np.ones((5, BANDS), bool), np.ones((5, BANDS), np.float32),
                        np.ones((5, BANDS), np.float32), 1.0, 1.0, 4095, 0.98), WIDTH)
    records = [_record(clipped=[(3, 1)]), None, _record(), other_height, _record(clipped=[(0, 0), (11, 29)])]
    mask, unchecked = scan_clipped_map(records, ROWS)
    assert mask.shape == (5, ROWS) and unchecked == 2
    assert [np.flatnonzero(m).tolist() for m in mask] == [[3], [], [], [], [0, 11]]


def _preview(lines):
    app = QApplication.instance() or QApplication([])
    preview = RealtimeCubePreviewWidget()
    preview.image_label.resize(200, 120)
    rgb = np.full((ROWS, lines, 3), 0.5, dtype=np.float32)
    preview._on_rgb_ready(rgb, ROWS, lines)
    return app, preview


def _shown(preview):
    return preview.image_label.getPixmap().toImage()


def test_button_only_when_the_scan_clipped_and_layer_only_when_pressed():
    app, preview = _preview(6)
    try:
        button = preview._btn_show_mask
        assert button.isHidden()
        preview.set_saturation_mask(np.zeros((6, ROWS), bool))          # checked, nothing clipped
        assert button.isHidden()
        mask = np.zeros((6, ROWS), bool)
        mask[4, 9] = True                                                # line 4 = column 4, row 9
        preview.set_saturation_mask(mask, "1 px")
        assert not button.isHidden() and not button.isChecked() and button.toolTip() == "1 px"
        grey = _shown(preview).pixelColor(4, 9).name()
        button.setChecked(True)
        assert preview.saturation_mask_shown and button.text() == "Hide Mask"
        hit, clear = _shown(preview).pixelColor(4, 9), _shown(preview).pixelColor(3, 9)
        assert hit.red() > hit.green() + 80 and hit.red() > 150          # tinted towards red
        assert clear.name() == grey
        button.setChecked(False)
        assert _shown(preview).pixelColor(4, 9).name() == grey
        button.setChecked(True)
        preview.reset()                                                  # a new scan
        assert button.isHidden() and not button.isChecked() and not preview.saturation_mask_shown
    finally:
        preview.cleanup()
        preview.close()
        app.processEvents()


def test_mask_on_a_reduced_display_marks_the_column_holding_the_line(monkeypatch):
    import modules.cube_preview.widget as widget
    monkeypatch.setattr(widget, "display_step", lambda lines: 4)
    app = QApplication.instance() or QApplication([])
    preview = RealtimeCubePreviewWidget()
    try:
        preview.image_label.resize(200, 120)
        preview._on_rgb_ready(np.full((ROWS, 3, 3), 128, np.uint8), ROWS, 10)   # worker image: 10 lines in 3
        assert preview.image_label._zp_image_size() == (10, ROWS)                 # clicks map to lines
        mask = np.zeros((10, ROWS), bool)
        mask[9, 2] = True                                                         # line 9 -> column 2
        preview.set_saturation_mask(mask, "1 px")
        preview._btn_show_mask.setChecked(True)
        image = _shown(preview)
        assert image.width() == 3
        hit, clear = image.pixelColor(2, 2), image.pixelColor(1, 2)
        assert hit.red() > hit.green() + 80 and clear.red() == clear.green()
    finally:
        preview.cleanup()
        preview.close()
        app.processEvents()


def test_a_mask_of_another_height_is_not_drawn():
    app, preview = _preview(4)
    try:
        preview.set_saturation_mask(np.ones((4, ROWS + 1), bool))
        preview._btn_show_mask.setChecked(True)
        pixel = _shown(preview).pixelColor(1, 1)
        assert pixel.red() == pixel.green()                              # still grey
        assert SATURATION_MASK_RGB[0] > SATURATION_MASK_RGB[1]
    finally:
        preview.cleanup()
        preview.close()
        app.processEvents()


def _host(records, frames, enabled=True, cost=None):
    given = []
    preview = SimpleNamespace(set_saturation_mask=lambda m, tip="": given.append(("mask", m, tip)),
                              set_saturation_not_checked=lambda tip: given.append(("not_checked", None, tip)))
    host = SimpleNamespace(enable_cube_preview=enabled, win=SimpleNamespace(cube_preview=preview),
                           last_scan_saturation=None if records is None else
                           {"records": records, "cost": {"tracking": True} if cost is None else cost})
    ScanController._offer_saturation_mask(host, frames)
    return given


def test_controller_offers_the_mask_only_for_a_clipped_scan():
    frames = [np.zeros((ROWS, BANDS), np.uint16) for _ in range(3)]
    (kind, mask, tip), = _host([_record(), None, _record(clipped=[(5, 2)])], frames)
    assert kind == "mask" and mask.shape == (3, ROWS) and np.flatnonzero(mask[2]).tolist() == [5]
    assert "1 of 3 lines" in tip and "1 lines not checked" in tip
    assert _host([_record(), _record(), _record()], frames) == []                 # checked, nothing clipped
    assert _host(None, frames) == []                                              # thread does not track
    assert _host([None] * 3, frames, cost={"tracking": False}) == []              # Track Saturation off
    assert _host([_record(clipped=[(1, 1)])] * 3, frames, enabled=False) == []    # no preview


def test_a_scan_that_was_not_checked_says_why_instead_of_looking_clean():
    frames = [np.zeros((ROWS, BANDS), np.uint16) for _ in range(3)]
    why = "no verified saturation profile for fxo992MXGE-T Mono12 bin 2"
    (kind, _, tip), = _host([None] * 3, frames, cost={"tracking": True, "not_checked": {why: 3, "other": 1}})
    assert kind == "not_checked" and "3 of 3 lines not checked" in tip and why in tip
    (kind, _, tip), = _host([_record(), None, None], frames, cost={"tracking": True, "not_checked": {why: 2}})
    assert kind == "not_checked" and "none clipped in the 1 lines checked" in tip
    (kind, _, tip), = _host([_record(clipped=[(1, 1)])] * 2, frames)            # misaligned
    assert kind == "not_checked" and "2 saturation records for 3 lines" in tip


def test_not_checked_button_is_greyed_and_cleared_by_the_next_scan():
    app, preview = _preview(3)
    try:
        button = preview._btn_show_mask
        preview.set_saturation_not_checked("why")
        assert not button.isHidden() and not button.isEnabled()
        assert button.text() == "Mask: not checked" and button.toolTip() == "why"
        assert not preview.saturation_mask_shown
        mask = np.zeros((3, ROWS), bool)
        mask[0, 0] = True
        preview.set_saturation_mask(mask, "tip")
        assert button.isEnabled() and button.text() == "Show Mask"
        preview.set_saturation_not_checked("why")
        preview.reset()
        assert button.isHidden()
    finally:
        preview.cleanup()
        preview.close()
        app.processEvents()
