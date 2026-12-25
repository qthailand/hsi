"""``FlatFieldDialog``: save the scan just finished as the camera's flat-field profile.

The user scanned a target that is uniform along the slit and spans it (a white strip), presses
*Save as Flat-field Profile* and gets this dialog. It is the radiometric reference dialog
(:class:`~modules.radiometric.reference_dialog.RadiometricReferenceDialog`: the same image, ROI
tools, clean-up and keyboard) without the reflectance table: *Create flat-field profile* fits
:func:`~modules.flatfield.core.compute_flatfield` on the effective ROI and stores the profile with
the scan's camera setting in a :class:`~modules.flatfield.store.FlatFieldStore`.

The small plot shows the ROI's brightness along the slit: the falloff the profile will remove, and
joints between pieces of the target as narrow dips.

*Combine with the current flat-field profile* (on when the store has one that fits): after the
scan is stored, :class:`FlatFieldCombineDialog` shows the current profile, the new scan and their
combination (:func:`~modules.flatfield.core.combine_flatfields` of every scan behind the current
profile plus the new one) side by side; *Combine* stores the combination as the newest profile.
Moving the target between scans and combining again takes the joints and the target's blemishes
out of the profile, scan after scan.

Data conventions:
    As the reference dialog: ``cube`` is ``(lines, samples, bands)`` dark-subtracted counts.

Threading:
    GUI thread only; the fit runs when *Create flat-field profile* is pressed.

Example:
    >>> from modules.flatfield.dialog import FlatFieldDialog                    # doctest: +SKIP
    >>> dlg = FlatFieldDialog(cube, wavelengths, metadata, store)               # doctest: +SKIP
    >>> if dlg.exec_():                                                         # doctest: +SKIP
    ...     print(dlg.reference.id)
"""
from __future__ import annotations

import logging
import warnings
from functools import lru_cache
from pathlib import Path
from typing import List

import numpy as np
import qtawesome as qta
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QPalette
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D, offset_copy
from PyQt5.QtWidgets import (QApplication, QCheckBox, QDialog, QDoubleSpinBox, QFormLayout, QFrame, QGroupBox,
                             QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget)

from modules.radiometric import roi_tools as rt
from modules.radiometric.reference import scan_temperature_c
from modules.radiometric.reference_dialog import RadiometricReferenceDialog, _escape

from .core import DEFAULT_LAMP_RESIDUAL, DEFAULT_MIN_COVERAGE, DEFAULT_STEP_THRESHOLD, compute_flatfield
from .quality_panel import LEVEL_ICONS, Alert, Metric, QualityPanel
from .store import (HISTORY_FOLDER, FlatFieldStore, _key_problems, area_columns, area_preview, next_scan_text,
                    plan_for_result)
from .strips import find_areas
from . import workbench_style as ws

_GUIDE_COLOR = "#2A9D8F"
#: One colour per detected area: its box and its ✕ (boxes of side-by-side areas overlap).
_AREA_COLORS = ("#E9A23B", "#2F6DB5", "#B5179E", "#D1495B", "#6A4C93", "#3A7D44")
#: Rows of pixels per scan, and between scans, in the combine window's picture of the areas.
_STRIP_PX, _STRIP_GAP_PX = 48, 6

logger = logging.getLogger(__name__)

__all__ = ["FlatFieldDialog", "FlatFieldViewDialog", "FlatFieldCombineDialog", "DEFAULT_SEAM_PERCENT",
           "FLATFIELD_ROW_GATE_PERCENT"]

_QC_COLORS = {"ok": "#2A9D8F", "warn": "#C77D00", "error": "#D1495B"}

#: Font Awesome 5 (qtawesome) names of every icon in this module's windows.
_TOOL_ICONS = {"rect": "fa5.square", "ellipse": "fa5.circle", "freehand": "fa5s.pencil-alt",
               "detect": "fa5s.magic", "spectral": "fa5s.eye-dropper"}
_CLOSE_ICON = "fa5s.times"
#: Code points of the icons drawn in the plots (``qta.charmap`` needs a running QApplication).
_FA_CODES = {"fa5s.times": 0xF00D, "fa5s.check": 0xF00C}
#: What each ROI tool does, on its button: the window carries no instruction text.
_TOOL_TIPS = {"rect": "Drag a rectangle. Handles resize, arrows move, Ctrl+Z undoes",
              "ellipse": "Drag an ellipse (Shift: circle)",
              "freehand": "Draw round the target. Drag vertices, right-click deletes one, Esc starts over",
              "detect": "Find the areas running from top to bottom",
              "spectral": "Click the target. Ctrl+click adds, Alt+click removes"}


@lru_cache(maxsize=None)
def _fa_outline(name: str) -> MplPath:
    """A solid Font Awesome icon as a path centred on (0, 0), about 10 units across. A path, not text:
    Matplotlib measures text by Latin letters, which the icon font does not have."""
    font = next((Path(qta.__file__).parent / "fonts").glob("fontawesome5-solid-webfont*.ttf"))
    glyph = TextPath((0, 0), chr(_FA_CODES[name]), size=10, prop=FontProperties(fname=str(font)))
    box = glyph.get_extents()
    return MplPath(glyph.vertices - [(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2], glyph.codes)


#: Default joint threshold (%): a slit row this far from what its neighbours predict is interpolated.
DEFAULT_SEAM_PERCENT = 3.0
#: Default row gate (%) of a flat-field ROI. Wider than a reference panel's: a joint across one
#: column of pieces makes its row two-level, and a 5 % gate keeps whichever level holds the row's
#: median - on a real scan often the joint, dropping the clean column. The joint is the joint
#: search's to find (it also measures the curled edges beside it from the clean column).
FLATFIELD_ROW_GATE_PERCENT = 15.0
_NO_STORE = "No camera profile is open: the flat-field profile cannot be stored"


def _fit_to_screen(dialog, width: int, height: int) -> None:
    """Open ``width`` x ``height``, or less where the screen has no room (title bar and panel left out)."""
    screen = QApplication.primaryScreen()
    size = QSize(width, height)
    if screen is not None:
        size = size.boundedTo(screen.availableGeometry().size() - QSize(16, 48))
    dialog.resize(size)


class _MessageLabel(QLabel):
    """A line that is there only while it has something to say."""

    def setText(self, text: str):
        """Set the message; an empty one takes the line away."""
        super().setText(text)
        self.setVisible(bool(text))


class FlatFieldDialog(RadiometricReferenceDialog):
    """Choose the uniform target's pixels in a scan and store the flat-field profile.

    Args:
        cube, wavelengths, metadata, saturation_ceiling, parent: As the reference dialog.
        store: ``FlatFieldStore`` to save into; ``None`` disables *Create flat-field profile*.

    After a successful save, ``reference`` is the stored ``FlatFieldProfile`` (also sent with
    ``reference_saved``).

    *Detect* differs from the reference dialog's: it finds every area that runs from the top to
    the bottom of the image (:func:`~modules.flatfield.strips.find_areas`), selects them all and
    frames each with a box; the box's ✕ deletes that area - box, pixels and all; only *Detect*
    again finds it. Areas of different
    brightness are cleaned one by one and brought to one level before they are fitted together
    (:class:`_LevelledCube`), so the mix of them in a slit row does not matter.
    """

    _areas: dict = {}                   # Detect: {number, left to right: TargetArea} not deleted
    _boxes: tuple = ()                  # ... their artists on the image
    _icons: tuple = ()                  # ... and (area number, x, transform of its button) of each ✕
    _level = None                       # (labels, brightness gain, band gains) with several areas
    _cleaned: dict = {}                 # per area and clean-up setting: its CleanupResult

    def __init__(self, cube, wavelengths, metadata=None, store=None, saturation_ceiling=None, parent=None):
        super().__init__(cube, wavelengths, metadata=metadata, store=store,
                         saturation_ceiling=saturation_ceiling, parent=parent, profiles=[])
        for name, button in self.tool_buttons.items():          # the reference dialog's glyphs -> icons
            button.ensurePolished()                             # so the theme's text colour is known
            button.setIcon(qta.icon(_TOOL_ICONS[name], color=button.palette().color(QPalette.ButtonText)))
            button.setText(button.text().split(" ", 1)[1])
            button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            button.setToolTip(_TOOL_TIPS[name])
        self.setWindowTitle("Save as Flat-field Profile")
        _fit_to_screen(self, self.width(), self.height())

    # ── layout: the reference dialog without the reflectance table ──────
    def _build_ui(self, profiles):
        super()._build_ui(profiles)
        box = self.qc_label.parentWidget()                  # "Quality checks": drawn, not written
        self.quality_panel = QualityPanel(box)
        box.layout().replaceWidget(self.qc_label, self.quality_panel)
        self.qc_label.hide()                                # deleted later it would cover the title till then
        message = _MessageLabel(self)
        message.setWordWrap(True)
        self.layout().replaceWidget(self.hint_label, message)
        self.hint_label.hide()
        self.hint_label = message
        message.setText("")
        self.spectrum_canvas.setMinimumHeight(110)          # a short screen must not squash the plot
        self.ax.callbacks.connect("xlim_changed", lambda _ax: self._icons_in_view())
        hidden = {id(self.profile_combo), id(self.avg_window_spin), id(self.flatfield_box)}
        for row in range(self.form.rowCount()):
            field = self.form.itemAt(row, QFormLayout.FieldRole)
            widgets = ([field.widget()] if field.widget() is not None else
                       [field.layout().itemAt(i).widget() for i in range(field.layout().count())])
            if any(id(w) in hidden for w in widgets):
                label = self.form.itemAt(row, QFormLayout.LabelRole)
                for w in widgets + ([label.widget()] if label is not None else []):
                    if w is not None:
                        w.hide()
        self.gate_spin.blockSignals(True)              # the ROI is cleaned once the dialog is built
        self.gate_spin.setValue(FLATFIELD_ROW_GATE_PERCENT)
        self.gate_spin.blockSignals(False)
        self.gate_spin.setToolTip("Pixels whose brightness differs more than this from the median of their slit "
                                  "row's ROI pixels are left out (shadow, bevel). Wide for a flat-field target: "
                                  "joints between its pieces stay in, for the joint threshold to find.")
        self.seam_spin = QDoubleSpinBox()
        self.seam_spin.setRange(0.0, 50.0)
        self.seam_spin.setDecimals(1)
        self.seam_spin.setSingleStep(0.5)
        self.seam_spin.setValue(DEFAULT_SEAM_PERCENT)
        self.seam_spin.setSuffix(" %")
        self.seam_spin.setSpecialValueText("off")
        self.seam_spin.setToolTip("A slit row whose brightness differs more than this from what its neighbours "
                                  "predict is a joint between pieces of the target (or dirt): it is interpolated "
                                  "from the rows around it. A lasting step between two pieces is not found.")
        self.form.addRow("Joint threshold", self.seam_spin)
        self.combine_base = self._current_profile()
        self.combine_box = QCheckBox("Combine with the current flat-field profile")
        self.advice = None
        advice_text = ""
        if self.combine_base is not None:
            scans = len(self.combine_base.combined_from) or 1
            self.combine_box.setText(f"Combine with {self.combine_base.id} "
                                     f"({scans} scan{'s' if scans != 1 else ''})")
            self.combine_box.setChecked(True)
            try:
                self.advice = self.store.next_scan(self.combine_base)
            except Exception:
                logger.exception("No next-scan advice")
            level, advice_text = next_scan_text(self.advice, self.combine_base.info.get("leave_one_out"),
                                                combined=bool(self.combine_base.combined_from))
            advice_text = f"\n\nAdvice for this scan (green dashes in the plot): {advice_text}" if advice_text else ""
        self.combine_box.setToolTip(
            "After this scan is stored, show the current profile, this scan and the two combined, side by "
            "side, and store the combination if you choose. Move the target along the slit between scans: "
            "where its joints and blemishes lie elsewhere in the other scans they are taken out. Do not "
            "combine after moving a lamp or changing the working distance." + advice_text)
        self.form.addRow("", self.combine_box)
        self.combine_box.setVisible(self.combine_base is not None)
        self.activate_box.setChecked(False)
        self.activate_box.hide()
        self.create_btn.setText("Create flat-field profile")

    def _current_profile(self):
        """The profile the store would use for this scan's setting now (to combine with), or ``None``."""
        if self.store is None or _key_problems(self.key):
            return None
        try:
            return self.store.find(self.key).profile
        except Exception:
            logger.exception("Cannot read the flat-field profiles")
            return None

    # ── Detect: every top-to-bottom area, each with a box and a ✕ ────────
    def _apply_tool_ui(self, tool: str):
        super()._apply_tool_ui(tool)
        self.hint_label.setText("")                         # the tool is explained by its button's tooltip
        if tool == "detect":
            self.shape_combo.hide()

    def _run_detection(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            found = sorted(find_areas(self.brightness), key=lambda area: area.box[0])
        finally:
            QApplication.restoreOverrideCursor()
        self._areas, self._cleaned = dict(enumerate(found)), {}
        self._remove_selector()
        self._seeds, self._spectral, self._roi_note = [], np.zeros(self.shape, dtype=bool), None
        if not self._areas:
            self.hint_label.setText("No area runs from top to bottom: draw the ROI.")
        else:
            self._selector_kind = "areas"
            self._draw_boxes()

    def delete_area(self, number: int) -> None:
        """The box's ✕: detected area ``number`` is gone - box, pixels and all. There is no way back to
        it but *Detect*: the undo history is dropped, or Ctrl+Z would jump past the detection."""
        if self._selector_kind != "areas" or number not in self._areas:
            return
        self._undo.clear()
        self._pending_undo = None
        self._areas = {n: area for n, area in self._areas.items() if n != number}
        self._cleaned = {key: value for key, value in self._cleaned.items() if key[0] != number}
        self._draw_boxes()
        self._update_roi()

    def _draw_boxes(self):
        for artist in self._boxes:
            artist.remove()
        boxes, icons = [], []
        for number, area in sorted(self._areas.items()):         # a number keeps its colour and place
            x0, x1, y0, y1 = area.box
            color = _AREA_COLORS[number % len(_AREA_COLORS)]
            box = Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1, fill=False, zorder=3,
                            edgecolor=color, linewidth=2.0)
            self.ax.add_patch(box)
            # pinned to the top of the view, so zooming never leaves an unseen button; neighbouring
            # boxes can be a few pixels apart, so the buttons step down and never overlap
            x, drop = 0.5 * (x0 + x1), -(13 + 24 * (number % 4))
            place = offset_copy(self.ax.get_xaxis_transform(), fig=self.figure, y=drop, units="points")
            for marker, size, face, edge in (("o", 15, color, "white"), (_fa_outline(_CLOSE_ICON), 8, "white", "none")):
                icon = Line2D([x], [1.0], linestyle="none", marker=marker, markersize=size, markerfacecolor=face,
                              markeredgecolor=edge, markeredgewidth=1.2, transform=place, zorder=4)
                self.ax.add_artist(icon)                        # add_artist: the view's limits stay
                icon.set_clip_on(False)
                boxes.append(icon)
            boxes.append(box)
            icons.append((number, x, place))
        self._boxes, self._icons = tuple(boxes), tuple(icons)
        self._icons_in_view()
        self.canvas.draw_idle()

    def _icons_in_view(self):
        """Hide the buttons of boxes panned or zoomed out of the view sideways."""
        low, high = sorted(self.ax.get_xlim())
        for artist in self._boxes:
            if isinstance(artist, Line2D):
                artist.set_visible(low <= artist.get_xdata()[0] <= high)

    def _icon_at(self, event):
        """The number of the area whose ✕ is under the mouse, or ``None``."""
        reach = 11 * self.figure.dpi / 72.0
        low, high = sorted(self.ax.get_xlim())
        for number, x, place in self._icons:
            px, py = place.transform((x, 1.0))
            if low <= x <= high and np.hypot(event.x - px, event.y - py) <= reach:
                return number
        return None

    def _on_press(self, event):
        if self._selector_kind == "areas" and event.button == 1 and event.inaxes is self.ax and not self.toolbar.mode:
            number = self._icon_at(event)
            if number is not None:
                self.canvas.setFocus()
                self.delete_area(number)
                return
        super()._on_press(event)

    def _remove_selector(self):
        for artist in self._boxes:
            artist.remove()
        self._boxes, self._icons = (), ()
        if self._selector_kind == "areas":
            self._selector_kind = None
            self.canvas.draw_idle()
        super()._remove_selector()

    def _state(self):
        if self._selector_kind == "areas":
            return ("areas", tuple(sorted(self._areas)), [], None)
        return super()._state()

    def _restore_own_selection(self, kind, geometry) -> bool:
        if kind != "areas":
            return False
        self._remove_selector()
        self._seeds, self._spectral = [], np.zeros(self.shape, dtype=bool)
        self._areas = {n: area for n, area in self._areas.items() if n in geometry}    # deleted stay deleted
        self._selector_kind = "areas"
        self._draw_boxes()
        return True

    def _drawn_mask(self):
        if self._selector_kind != "areas":
            return super()._drawn_mask()
        mask = np.zeros(self.shape, dtype=bool)
        for area in self._areas.values():
            mask |= area.mask
        return mask

    def _clean(self, drawn):
        """Several areas: each is cleaned on its own (the row gate and the spectral gate would take
        the grey one for the white one's shadow), and their levels are measured."""
        self._level = None
        if self._selector_kind != "areas" or not self._areas:
            return super()._clean(drawn)
        parts = [self._clean_area(number) for number in sorted(self._areas)]
        if len(parts) == 1:
            return parts[0]
        labels = np.zeros(self.shape, dtype=np.uint8)
        for k, part in enumerate(parts, 1):
            labels[part.mask & (labels == 0)] = k
        self._level = _levels(self.cube, self.brightness, labels, len(parts))
        total = {name: sum(getattr(p, name) for p in parts)
                 for name in ("drawn_px", "saturated_px", "inset_removed_px", "gate_removed_px",
                              "spectral_removed_px", "background_removed_px")}
        rows = labels.any(axis=1)
        return rt.CleanupResult(labels > 0, rows_left_out=tuple(sorted({r for p in parts for r in p.rows_left_out
                                                                        if not rows[r]})), **total)

    def _clean_area(self, index):
        """One detected area cleaned alone; remembered, so that ✕ answers at once."""
        key = (index, self.inset_spin.value(), self.gate_spin.value(), self.spectral_gate_box.isChecked())
        if key not in self._cleaned:
            self._cleaned[key] = super()._clean(self._areas[index].mask)
        return self._cleaned[key]

    def _fit_cube(self):
        """The cube to fit: with several areas, brought to one level."""
        return self.cube if self._level is None else _LevelledCube(self.cube, self._level[0], self._level[2])

    def _fit_brightness(self):
        return self.brightness if self._level is None else self.brightness * self._level[1][self._level[0]]

    def _assess(self):
        return super()._assess(self._fit_cube(), self._fit_brightness())

    def roi_description(self) -> dict:
        """The reference dialog's ROI record; for detected areas, the boxes of those kept."""
        info = super().roi_description()
        if self._selector_kind == "areas":
            info["geometry"] = [list(area.box) for _, area in sorted(self._areas.items())]
            info["levelled"] = self._level is not None
        return info

    def _draw_spectrum(self):
        """The ROI's brightness along the slit (median 1), instead of its mean spectrum."""
        ax = self.spectrum_ax
        ax.clear()
        mask = self.cleanup.mask
        rows = np.where(mask.any(axis=1))[0]
        if rows.size:
            sums = np.where(mask, self._fit_brightness(), 0.0).sum(axis=1)[rows]
            profile = sums / mask.sum(axis=1)[rows]
            ax.plot(rows, profile / np.median(profile), color="#E9A23B", lw=1.2)
            ax.set_xlim(0, self.shape[0] - 1)
        advice = getattr(self, "advice", None)
        if advice and advice.get("shift"):
            for row in advice.get("joints_next") or []:      # where the advice wanted this scan's joints
                ax.axvline(row, color=_GUIDE_COLOR, lw=1.0, ls="--")
        ax.set_title("ROI brightness along the slit (median 1)", fontsize=8, loc="left")
        ax.set_xlabel("slit row", fontsize=7)
        ax.tick_params(labelsize=7)
        self.spectrum_canvas.draw_idle()

    # ── checks ──────────────────────────────────────────────────────────
    def _coverage_items(self) -> List[rt.QcItem]:
        mask = self.cleanup.mask if self.cleanup is not None else None
        if mask is None or not mask.any():
            return []
        rows = np.where(mask.any(axis=1))[0]
        lines = mask.shape[0]
        share = rows.size / lines
        if share < DEFAULT_MIN_COVERAGE:
            return [rt.QcItem("error", f"The ROI covers {rows.size} of {lines} slit rows ({share:.0%}): a flat-field "
                                       f"target must span the slit (at least {DEFAULT_MIN_COVERAGE:.0%})", "coverage")]
        outside = int(rows[0] + lines - 1 - rows[-1])
        if outside:
            return [rt.QcItem("warn", f"Slit rows outside {rows[0]}-{rows[-1]} ({outside} rows) are not measured: "
                                      "they take the nearest measured row's response", "coverage")]
        return [rt.QcItem("ok", f"The ROI spans the slit ({rows.size} of {lines} rows)", "coverage")]

    def problems(self) -> List[str]:
        """Why *Create flat-field profile* is disabled now (empty = it can be pressed)."""
        problems = _key_problems(self.key)
        if self.store is None:
            problems.append(_NO_STORE)
        problems += [i.text for i in self._coverage_items() if i.level == "error"]
        if self.quality is not None:
            problems += self.quality.errors()
        return problems

    def _show_quality(self):
        items = [rt.QcItem("error", t) for t in _key_problems(self.key)]
        if self.store is None:
            items.append(rt.QcItem("error", _NO_STORE))
        items += self._coverage_items() + list(self.quality.items if self.quality else ())
        metrics = self._metrics(items)
        drawn = {code for code, _ in metrics}
        alerts = [Alert(i.level, self._short_text(i), i.text) for i in items if i.level != "ok" and i.code not in drawn]
        alerts.sort(key=lambda alert: alert.level != "error")
        shown = [alert.level for alert in alerts] + [metric.level for _, metric in metrics]
        errors, warnings_ = shown.count("error"), shown.count("warn")
        if errors:
            state = ("error", "Cannot create profile", f"{errors} problem{'s' if errors > 1 else ''} to fix")
        elif warnings_:
            state = ("warn", "Ready to create", f"{warnings_} warning{'s' if warnings_ > 1 else ''}")
        else:
            state = ("ok", "Ready to create", "All checks passed")
        self.quality_panel.show_checks(*state, alerts=alerts, metrics=[metric for _, metric in metrics])
        self.create_btn.setEnabled(not self.problems())

    def _metrics(self, items) -> list:
        """``[(code, Metric), ...]``: the checks of the ROI that have a number, drawn as gauges."""
        numbers = self.quality.numbers if self.quality else {}
        if not numbers.get("rows_covered"):
            return []
        by_code = {}
        for item in items:
            by_code.setdefault(item.code, []).append(item)

        def check(code):
            found = by_code.get(code, [])
            level = max((i.level for i in found), key=("ok", "warn", "error").index, default="ok")
            return level, "\n".join(i.text for i in found if i.level == level)

        lines, covered = numbers["lines"], numbers["rows_covered"]
        level, tip = check("coverage")
        out = [("coverage", Metric("Slit coverage", f"{100 * covered // lines} %", level, covered / lines,
                                   limit=DEFAULT_MIN_COVERAGE, tip=tip))]
        # value against its limit: the tick is the limit, a bar past it is a warning
        for code, name, key, limit, unit, factor in (("evenness", "Row variation", "row_cv", 0.02, "%", 100),
                                                     ("spectral", "Spectral spread", "angle_p99_deg", 1.5, "°", 1)):
            value = numbers.get(key)
            if value is None:
                continue
            level, tip = check(code)
            scale = max(2 * limit, 1.15 * value)
            text = f"{factor * value:.1f} {unit}" if unit == "%" else f"{value:.1f}{unit}"
            out.append((code, Metric(name, text, level, value / scale, limit / scale,
                                     tip=f"{tip}\nLimit {factor * limit:g}{unit}")))
        peak = numbers.get("peak_signal_fraction")
        if peak is not None:
            level, tip = check("signal")
            out.append(("signal", Metric("Peak signal", f"{100 * peak:.0f} %", level, peak, zone=(0.30, 0.90), tip=tip)))
        elif "saturation_unknown" in by_code:
            out.append(("saturation_unknown", Metric("Saturation", "level unknown", "warn",
                                                     tip=check("saturation_unknown")[1])))
        drawn, final = max(numbers.get("drawn_px", 0), 1), numbers.get("final_px", 0)
        tip = "\n".join([f"{final:,} of {drawn:,} drawn pixels are used"] + [
            f"{label}: {numbers.get(key, 0):,}" for label, key in (
                ("saturated", "saturated_px"), ("edge inset", "inset_removed_px"),
                ("background", "background_removed_px"), ("other material", "spectral_removed_px"),
                ("row gate", "gate_removed_px"))])
        gated = check("gated")
        out.append(("gated", Metric("Pixels used", f"{final:,}", gated[0], final / drawn,
                                    tip=f"{gated[1]}\n{tip}".strip())))
        return out

    @staticmethod
    def _short_text(item) -> str:
        """One line for a problem that has no gauge; the full sentence is its tooltip."""
        head = item.text.split(":")[0]
        return {"saturation_unknown": "Saturation level unknown",
                "rows_left_out": "Some slit rows left out", "sparse_rows": "Too few pixels in some rows",
                "short_scan": "Too few scan frames", "empty": "No usable pixels",
                "no_roi": "No ROI yet", "coverage": "Target does not span the slit"
                }.get(item.code) or head[:1].upper() + head[1:]

    # ── create ──────────────────────────────────────────────────────────
    def create_profile(self):
        """Fit the flat-field profile on the effective ROI and store it.

        Returns:
            The stored ``FlatFieldProfile``, or ``None`` when nothing was stored.
        """
        if self.cube is None:                       # closed: its arrays are released
            return None
        problems = self.problems()
        if problems:
            self._report_error("Create flat-field profile", "\n".join(problems))
            return None
        mask = self.cleanup.mask.copy()             # saturated pixels are already left out of it
        seam = self.seam_spin.value() / 100.0
        started = self.metadata.get("started_at")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            result = compute_flatfield(self._fit_cube(), mask, seam_threshold=seam if seam > 0 else None)
        except Exception as exc:
            logger.exception("Flat-field fit failed")
            self._report_error("Create flat-field profile", f"The profile could not be fitted: {exc}")
            return None
        finally:
            QApplication.restoreOverrideCursor()
        row_profile = result["row_profile"]
        notes = []
        if result["seam_rows"]:
            notes.append(f"{len(result['seam_rows'])} slit rows look like joints or dirt (rows "
                         f"{_row_ranges(result['seam_rows'])}) and will be interpolated from their neighbours.")
        combine = self.combine_base is not None and self.combine_box.isChecked()
        if result["steps"]:
            notes.append("WARNING: the brightness jumps and stays at " + _step_text(result["steps"]) + ". "
                         "The pieces of the target do not lie alike there (another height or tilt, a shadow, "
                         "or another material). The profile takes the jump for light and will put the "
                         "opposite jump into every scan calibrated with it: "
                         + ("combining it with scans where the pieces lie elsewhere takes the jump out."
                            if combine else "level the pieces and scan again, or move the target along the "
                                            "slit, scan again and combine the scans."))
        if notes and not self._confirm("Create flat-field profile",
                                       "\n\n".join(notes) + "\n\nStore the profile?"):
            return None
        info = {"source": f"scan {started}" if started else "scan", "roi": self.roi_description(),
                "qc": dict(self.quality.numbers), "seam_threshold": seam if seam > 0 else None,
                "seam_rows": [int(r) for r in result["seam_rows"]],
                "curled": [[int(v) for v in edge] for edge in result.get("curled", [])],
                "steps": [[int(row), round(float(step), 4)] for row, step in result["steps"]],
                "extrapolated_rows": int(result["extrapolated_rows"]),
                "invalid_bands": int(result["invalid_bands"]),
                "response_min": round(float(row_profile.min()), 4), "response_max": round(float(row_profile.max()), 4)}
        try:
            saved = self.store.save(result["profile"], self.key, mask=mask, coverage=result["coverage"],
                                    info=info, acquired_at=started, measured=result["measured"],
                                    preview=None if self.brightness is None else area_preview(self.brightness, mask),
                                    sensor_temperature_c=scan_temperature_c(self.metadata))
        except Exception as exc:
            logger.exception("Flat-field profile could not be stored")
            self._report_error("Create flat-field profile", f"The profile could not be stored: {exc}")
            return None
        if combine:
            saved = self._combine(saved)
        self.reference = saved
        self.reference_saved.emit(saved)
        self.accept()
        return saved

    def _combine(self, saved):
        """Show the current profile, the scan just stored and their combination; the combined profile
        when the user combines, else ``saved`` (the scan alone)."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            dialog = FlatFieldCombineDialog(self.store, self.combine_base, saved, parent=self)
        except Exception as exc:
            logger.exception("Flat-field scans could not be combined")
            self._report_error("Combine flat-field profiles",
                               f"{saved.id} is stored on its own: the scans could not be combined: {exc}")
            return saved
        finally:
            QApplication.restoreOverrideCursor()
        try:
            self._run_combine(dialog)
            return dialog.combined or saved
        finally:
            dialog.deleteLater()

    def _run_combine(self, dialog):
        """Show the combine dialog modally (replaced in tests)."""
        dialog.exec_()


def _scan_strips(scans, lines: int):
    """The area of every scan, one strip above the other with the slit rows across: ``(rgba, centres)``.

    Pixels outside the area are dimmed into the panel. A scan saved without its picture shows its
    area in grey.
    """
    rgba = np.zeros((len(scans) * (_STRIP_PX + _STRIP_GAP_PX) - _STRIP_GAP_PX, lines, 4), dtype=np.float32)
    panel = np.array([int(ws.PANEL[i:i + 2], 16) / 255 for i in (1, 3, 5)], dtype=np.float32)
    centres = []
    for k, scan in enumerate(scans):
        y = k * (_STRIP_PX + _STRIP_GAP_PX)
        centres.append(y + _STRIP_PX / 2)
        try:
            mask = scan.roi_mask()
            picture = scan.preview()
        except (OSError, ValueError):
            continue
        if mask.shape[0] != lines or not mask.any():
            continue
        first, stop = area_columns(mask)
        used = mask[:, first:stop].T
        grey = picture.T / 255.0 if picture is not None and picture.T.shape == used.shape else np.full(used.shape, 0.6)
        pick = np.linspace(0, used.shape[0] - 1, _STRIP_PX).round().astype(int)
        strip = rgba[y:y + _STRIP_PX]
        strip[..., :3] = 0.88 * grey[pick, :, None]
        outside = ~used[pick]
        strip[outside, :3] = 0.75 * panel + 0.25 * strip[outside, :3]
        strip[..., 3] = 1.0
    return rgba, centres


class FlatFieldCombineDialog(QDialog):
    """Compare the current flat-field profile, a new scan and their combination; store it on *Combine*.

    The scans combined are every scan behind ``current`` (its ``combined_from``, or itself) and
    ``new``. Plots: the broadband response along the slit of the three (the new scan's joints and
    the rows left out of it shaded), how many scans each slit row rests on, and how much
    calibrated values change when the combination replaces the current profile.

    Args:
        store: The ``FlatFieldStore`` holding the profiles.
        current: The profile in use now (single or combined).
        new: The single scan just stored.
        parent: Parent widget.

    Raises:
        ValueError: The scans cannot be combined (:meth:`FlatFieldStore.combine`).

    After *Combine*, ``combined`` is the stored profile (``None`` otherwise).
    """

    def __init__(self, store, current, new, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Combine flat-field profiles")
        self.store, self.current, self.new = store, current, new
        self.scans = [s for s in store.scans_of(current) if s.id != new.id] + [new]
        self.result = store.combine(self.scans)
        self.plan = plan_for_result(self.result, len(self.scans) - 1)
        self.combined = None
        self.setStyleSheet(ws.stylesheet())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        self.figure = Figure(figsize=(9, 8), layout="constrained", facecolor=ws.PANEL)
        self.figure.get_layout_engine().set(w_pad=0.06, h_pad=0.05, wspace=0.01, hspace=0.04)
        self.canvas = FigureCanvas(self.figure)
        plots = QFrame()
        plots.setObjectName("plotPanel")
        inside = QVBoxLayout(plots)
        inside.setContentsMargins(4, 4, 4, 4)
        inside.addWidget(self.canvas)
        layout.addWidget(plots, 1)
        self._plot()
        column = QWidget()
        column.setFixedWidth(max(300, self.fontMetrics().horizontalAdvance("0") * 46))
        side = QVBoxLayout(column)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(8)
        layout.addWidget(column)
        scans_box = QGroupBox("Scans")
        self.summary_label = QLabel(self._scan_list())
        self.summary_label.setToolTip(self._summary())
        QVBoxLayout(scans_box).addWidget(self.summary_label)
        side.addWidget(scans_box)
        checks_box = QGroupBox("Quality checks")
        self.quality_panel = QualityPanel()
        QVBoxLayout(checks_box).addWidget(self.quality_panel)
        side.addWidget(checks_box)
        self.qc_items = self._checks()
        self._show_checks()
        side.addStretch(1)
        self.after_label = QLabel("After combining, make the radiometric reference again")
        self.after_label.setWordWrap(True)
        self.after_label.setStyleSheet(f"color: {ws.MUTED};")
        side.addWidget(self.after_label)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.alone_btn = QPushButton("Use new alone")
        self.alone_btn.setToolTip(f"Keep {new.id} on its own (it is already stored): e.g. after moving a lamp")
        self.alone_btn.clicked.connect(self.reject)
        self.combine_btn = QPushButton(f"Combine {len(self.scans)} scans")
        self.combine_btn.setToolTip("Store the combination. Then make the radiometric reference again")
        self.alone_btn.setProperty("scan", "new")              # primary in the new scan's colour
        self.combine_btn.clicked.connect(self.combine)
        buttons.addWidget(self.alone_btn, 2)
        buttons.addWidget(self.combine_btn, 3)
        side.addLayout(buttons)
        # the primary button is the one Enter presses: never what the page advises against
        odd_light = any(item.code == "agree" and item.level == "warn" for item in self.qc_items)
        primary, other = (self.alone_btn, self.combine_btn) if odd_light else (self.combine_btn, self.alone_btn)
        for button, role, icon, color in ((primary, "primary", "fa5s.check", "#08211D"),
                                          (other, "secondary", None, ws.TEXT)):
            button.setObjectName(role)
            button.setCursor(Qt.PointingHandCursor)
            if icon:
                button.setIcon(qta.icon(icon, color=color))
        primary.setDefault(True)
        primary.setFocus()
        _fit_to_screen(self, 1280, 820)
        self.setMinimumWidth(min(1100, self.width()))      # narrower, the legend runs into its plot's title

    def _scan_list(self) -> str:
        """The scans behind the current profile and the new one, numbered as their strips are, with
        the colour their lines have in the plot."""
        def heading(text, color):
            return (f"<tr><td colspan='3' style='padding-top:4px'><span style='background-color:{color}'>"
                    f"&nbsp;&nbsp;</span>&nbsp; <span style='color:{ws.MUTED}; font-weight:600'>{text}</span></td></tr>")

        rows = [heading("CURRENT", ws.CURRENT)]
        for number, (scan, rms) in enumerate(zip(self.scans, self.result["residual_rms"]), 1):
            if number == len(self.scans):
                rows.append(heading("NEW", ws.NEW))
            odd = np.isfinite(rms) and rms > DEFAULT_LAMP_RESIDUAL
            color = ws.WARNING if odd else ws.TEXT
            rows.append(f"<tr><td style='color:{ws.MUTED}' width='22'>{number}</td>"
                        f"<td style='color:{color}'>{_escape(scan.id)}</td>"
                        f"<td style='color:{color}' align='right'>{f'&nbsp;&nbsp;{100 * rms:.1f} %' if odd else ''}</td></tr>")
        return "<table cellspacing='0' cellpadding='1'>" + "".join(rows) + "</table>"

    def _summary(self) -> str:
        lines = []
        for scan in self.scans:
            temp = f", {scan.sensor_temperature_c:.1f} °C" if scan.sensor_temperature_c is not None else ""
            joints = scan.info.get("seam_rows") or []
            lines.append(f"{scan.id} (scanned {scan.acquired_at}{temp}, "
                         f"{'joints ' + _row_ranges(joints) if joints else 'no joint found'})"
                         + ("  ← new" if scan.id == self.new.id else ""))
        return (f"Current profile {self.current.id}"
                + (f" combines {len(self.current.combined_from)} scans" if self.current.combined_from else "")
                + f". Combined with the new scan, {len(self.scans)} scans:\n  " + "\n  ".join(lines))

    def _plot(self):
        current = self.current.profile().astype(np.float64)
        new = self.new.measured().astype(np.float64)
        combined = self.result["profile"].astype(np.float64)
        lines, bands = combined.shape
        wl = np.asarray(self.new.key.wavelengths, dtype=np.float64)
        rows = np.arange(lines)
        # one column for the plots and a sliver for the colour bar: every slit-row axis lines up
        grid = self.figure.add_gridspec(5, 2, width_ratios=[1.0, 0.014],
                                        height_ratios=[2.1, 0.85, min(1.6, 0.55 * len(self.scans)), 0.24, 1.5])
        top, self.next_ax, self.scan_ax, mid, bottom = (self.figure.add_subplot(grid[k, 0]) for k in range(5))
        color_bar = self.figure.add_subplot(grid[4, 1])
        slit = (-0.5, lines - 0.5)

        lines_drawn = []
        for values, color, width, alpha, order, label in (
                (current, ws.CURRENT, 0.9, 0.75, 2, "Current"), (new, ws.NEW, 0.9, 0.75, 3, "New"),
                (combined, ws.COMBINED, 2.0, 1.0, 4, f"Combined ({len(self.scans)})")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                lines_drawn += top.plot(rows, np.nanmedian(values, axis=1), color=color, lw=width, alpha=alpha,
                                        zorder=order, label=label)
        new_index = len(self.scans) - 1
        for k, (a, b) in enumerate(self.result["joints"][new_index]):
            patch = top.axvspan(a - 0.5, b + 0.5, color=ws.ERROR, alpha=0.20, lw=0, label="Joint" if not k else None)
            lines_drawn += [patch] if not k else []
        for k, (a, b) in enumerate(_runs(self.result["strays"][new_index])):
            patch = top.axvspan(a - 0.5, b + 0.5, color=ws.WARNING, alpha=0.14, lw=0,
                                label="Left out" if not k else None)
            lines_drawn += [patch] if not k else []
        steps = [row - 0.5 for row, _ in self.result["steps"]]
        if steps:                                       # ticks along the foot: many steps do not bury the lines
            lines_drawn += top.plot(steps, np.full(len(steps), 0.035), ls="none", marker="|", ms=9, mew=1.6,
                                    color=ws.WARNING, label="Step", transform=top.get_xaxis_transform())
        guides = self.plan.get("joints_next") if self._needs_more() and self.plan.get("shift") else []
        for k, row in enumerate(guides):
            line = top.axvline(row, color=ws.TEXT, lw=0.9, ls=(0, (4, 3)), alpha=0.45,
                               label="Next joint" if not k else None)
            lines_drawn += [line] if not k else []
        top.set_xlim(*slit)
        top.set_ylabel("relative response")
        ws.style_axes(top, "Response along the slit")
        top.grid(color=ws.BORDER, lw=0.7)
        top.legend(handles=lines_drawn, fontsize=ws.SMALL_SIZE, ncol=len(lines_drawn), frameon=False,
                   labelcolor=ws.MUTED, loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2,
                   handlelength=1.3, handletextpad=0.4, columnspacing=0.9)

        draw_next_scan(self.next_ax, self.plan, lines, enough=not self._needs_more(), dark=True)
        ws.style_axes(self.next_ax, "Next scan")
        for side in ("left", "right", "top"):
            self.next_ax.spines[side].set_visible(False)
        self.next_ax.tick_params(left=False)
        self.next_ax.set_xlim(*slit)

        strips, centres = _scan_strips(self.scans, lines)
        self.scan_ax.imshow(strips, aspect="auto", interpolation="nearest",
                            extent=(*slit, strips.shape[0], 0))
        self.scan_ax.set_yticks(centres, [str(k) for k in range(1, len(self.scans) + 1)])
        ws.style_axes(self.scan_ax, "Area used in each scan", frame=False)
        self.scan_ax.tick_params(left=False, bottom=False, labelbottom=False)
        self.scan_ax.set_xlim(*slit)

        counts = np.minimum(np.asarray(self.result["scans_per_row"]), 2)
        mid.imshow(counts[None, :], aspect="auto", cmap=ListedColormap(ws.COUNT_COLORS), vmin=-0.5, vmax=2.5,
                   extent=(*slit, 0, 1), interpolation="nearest")
        for row in guides:
            mid.axvline(row, color=ws.TEXT, lw=0.9, ls=(0, (4, 3)), alpha=0.6)
        mid.set_yticks([])
        mid.set_xlim(*slit)
        ws.style_axes(mid, "Scans per row", frame=False)
        mid.tick_params(bottom=False, labelbottom=False)
        mid.legend(handles=[Rectangle((0, 0), 1, 1, color=color) for color in ws.COUNT_COLORS],
                   labels=["none", "1", "2 or more"], ncol=3, fontsize=ws.SMALL_SIZE, frameon=False,
                   labelcolor=ws.MUTED, loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2,
                   handlelength=1.0, handleheight=0.8, handletextpad=0.4, columnspacing=0.9)

        change = (combined / current - 1.0) * 100.0
        limit = max(1.0, float(np.percentile(np.abs(change), 99)))
        image = bottom.imshow(change.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit,
                              extent=(*slit, wl[0], wl[-1]) if bands > 1 else None,
                              interpolation="nearest")
        bottom.set_xlim(*slit)
        bottom.set_xlabel("slit row")
        bottom.set_ylabel("wavelength (nm)")
        ws.style_axes(bottom, "Change from the current profile (%)")
        bar = self.figure.colorbar(image, cax=color_bar)
        bar.outline.set_edgecolor(ws.BORDER)
        color_bar.tick_params(colors=ws.MUTED, labelsize=ws.SMALL_SIZE, length=2.5)
        self.figure.align_ylabels([top, bottom])
        ws.apply_font(self.figure)

    def _needs_more(self) -> bool:
        """True while another scan with the target moved would still help (see ``next_scan_text``)."""
        return next_scan_text(self.plan, self.result["leave_one_out"], combined=True)[0] == "todo"

    def _checks(self) -> List[rt.QcItem]:
        """One item per check of the combination; ``code`` names the gauge that shows it."""
        items = []
        result = self.result
        rms = result["residual_rms"]
        odd = [(s.id, v) for s, v in zip(self.scans, rms) if np.isfinite(v) and v > DEFAULT_LAMP_RESIDUAL]
        if odd:
            items.append(rt.QcItem("warn", "Light changed? " + ", ".join(f"{i} {100 * v:.1f} %" for i, v in odd)
                                   + " off the others: use the new scan alone", "agree"))
        else:
            items.append(rt.QcItem("ok", f"Scans agree ({100 * np.nanmax(rms):.2f} % RMS)", "agree"))
        loo = result["leave_one_out"]
        if loo is not None:
            items.append(rt.QcItem("ok" if loo <= 0.01 else "warn", f"One scan out changes it {100 * loo:.2f} %",
                                   "leave_one_out"))
        none = int(np.count_nonzero(np.asarray(result["scans_per_row"]) == 0))
        items.append(rt.QcItem("warn" if none else "ok",
                               f"{none} rows no scan measures: filled from the rows around them (red)" if none
                               else "Every row is measured",
                               "rows"))
        steps = result["steps"]
        items.append(rt.QcItem("warn" if steps else "ok",
                               f"Brightness steps left at {_step_text(steps)}: scans calibrated with this profile "
                               "carry the opposite steps" if steps else "No brightness step left", "steps"))
        return items

    def _show_checks(self):
        """The checks as the ring and gauges; the story behind each one is its tooltip."""
        items = {item.code: item for item in self.qc_items}
        result = self.result
        worst = float(np.nanmax(result["residual_rms"]))
        scale = max(2 * DEFAULT_LAMP_RESIDUAL, 1.15 * worst)
        tip = "\n".join([items["agree"].text] + [f"{s.id}: {100 * v:.2f} % RMS left after levelling its pieces"
                                                 for s, v in zip(self.scans, result["residual_rms"])])
        metrics = [Metric("Scans agree", f"{100 * worst:.2f} %", items["agree"].level, worst / scale,
                          DEFAULT_LAMP_RESIDUAL / scale, tip=tip)]
        loo = result["leave_one_out"]
        if loo is not None:
            scale = max(0.02, 1.15 * loo)
            advice = next_scan_text(self.plan, loo, combined=True)[1]
            metrics.append(Metric("One scan out", f"{100 * loo:.2f} %", items["leave_one_out"].level, loo / scale,
                                  0.01 / scale, tip=f"{items['leave_one_out'].text}\n{advice}".strip()))
        per_row = np.asarray(result["scans_per_row"])
        none, single = np.where(per_row == 0)[0], np.where(per_row == 1)[0]
        tip = [items["rows"].text]
        if none.size:
            tip.append(f"Not measured: rows {_row_ranges(none)}")
        if single.size:
            tip.append(f"{single.size} rows from one scan only, not cross-checked: {_row_ranges(single)}")
        strays = result["strays"][len(self.scans) - 1]
        if strays:
            tip.append(f"Left out of the new scan (blemish, curled edge): rows {_row_ranges(strays)}")
        if loo is None:                                     # two scans: no leave-one-out gauge to carry it
            tip.append(next_scan_text(self.plan, loo, combined=True)[1])
        metrics.append(Metric("Rows measured", f"{100 * (per_row.size - none.size) // per_row.size} %",
                              items["rows"].level, 1.0 - none.size / per_row.size,
                              tip="\n".join(line for line in tip if line)))
        largest = max((abs(step) for _, step in result["steps"]), default=0.0)
        scale = max(2 * DEFAULT_STEP_THRESHOLD, 1.15 * largest)
        metrics.append(Metric("Brightness step", f"{100 * largest:.1f} %" if largest else "none", items["steps"].level,
                              largest / scale, DEFAULT_STEP_THRESHOLD / scale,
                              tip=items["steps"].text + "\nLooked for only on rows two scans or more measure"))
        warnings_ = sum(metric.level == "warn" for metric in metrics)
        if items["agree"].level == "warn":
            state = ("warn", "Light changed?", "Use the new scan alone")
        elif warnings_:
            state = ("warn", "Ready to combine", f"{warnings_} warning{'s' if warnings_ > 1 else ''}")
        else:
            state = ("ok", "Ready to combine", "All checks passed")
        self.quality_panel.show_checks(*state, metrics=metrics)

    def combine(self):
        """Store the combination (the newest profile from now on) and close.

        Returns:
            The stored ``FlatFieldProfile``, or ``None`` when it could not be stored.
        """
        try:
            self.combined = self.store.save_combined(self.scans, self.result)
        except Exception as exc:
            logger.exception("Combined flat-field profile could not be stored")
            self.quality_panel.show_checks("error", "Not stored", "The profile could not be written",
                                           alerts=[Alert("error", f"Could not store: {exc}")],
                                           metrics=self.quality_panel.metrics)
            return None
        self.accept()
        return self.combined


class FlatFieldViewDialog(QDialog):
    """Show a stored flat-field profile: the response along the slit at five bands, and the whole
    ``(slit row, band)`` profile as an image. Rows interpolated as joints are marked in red.

    Args:
        profile: A ``FlatFieldProfile``.
        parent: Parent widget.
    """

    def __init__(self, profile, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Flat-field profile {profile.id}")
        self.profile = profile
        values = profile.profile()
        lines, bands = values.shape
        wl = np.asarray(profile.key.wavelengths, dtype=np.float64)
        joints = [int(r) for r in (profile.info.get("seam_rows") or [])]
        steps = [(int(row), float(step)) for row, step in (profile.info.get("steps") or [])]
        layout = QVBoxLayout(self)
        self.summary_label = QLabel(
            f"{profile.key.label()} · rows {profile.span[0]}-{profile.span[1]} of {lines} measured "
            f"({profile.coverage:.0%}) · response {float(values.min()):.2f}-{float(values.max()):.2f} · "
            + ("" if profile.combined_from else f"{len(joints)} joint rows · ")
            + f"scanned {profile.acquired_at}"
            + (f" at {profile.sensor_temperature_c:.1f} °C" if profile.sensor_temperature_c is not None else "")
            + (f"\nCombined of {len(profile.combined_from)} scans: {', '.join(profile.combined_from)}"
               + (f" · leaving one out changes it by up to {100 * float(profile.info['leave_one_out']):.2f} %"
                  if profile.info.get("leave_one_out") is not None else "")
               + (f" · {profile.info.get('single_rows')} rows rest on one scan"
                  if profile.info.get("single_rows") else "")
               if profile.combined_from else "")
            + _advice_line(profile)
            + (f"\nWARNING: brightness steps at {_step_text(steps)}: the pieces of the target did not lie "
               "alike, and scans calibrated with this profile carry the opposite steps" if steps else ""))
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)
        self.figure = Figure(figsize=(9.5, 6.5), layout="tight")
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas, 1)
        plan = _plan_of(profile)
        level = next_scan_text(plan, profile.info.get("leave_one_out"), combined=bool(profile.combined_from))[0]
        if level == "todo" and plan and plan.get("shift"):
            top, self.next_ax, bottom = self.figure.subplots(3, 1, height_ratios=[2.0, 0.7, 2.0])
            draw_next_scan(self.next_ax, plan, lines)
            self.next_ax.set_title("Next scan: move the target so its joints sit on the green lines",
                                   fontsize=9, loc="left")
        else:
            self.next_ax = None
            top, bottom = self.figure.subplots(2, 1)
        rows = np.arange(lines)
        for b in np.unique(np.linspace(0, bands - 1, 5).round().astype(int)):
            top.plot(rows, values[:, b], lw=0.9, label=f"{wl[b]:.0f} nm")
        for r in joints:
            top.axvline(r, color="#D1495B", lw=0.5, alpha=0.6)
        for row, _ in steps:
            top.axvline(row - 0.5, color="#C77D00", lw=1.2, ls="--")
        top.axhline(1.0, color="#7a8699", lw=0.6, ls=":")
        top.set_xlim(0, lines - 1)
        top.set_xlabel("slit row")
        top.set_ylabel("relative response")
        top.set_title("Response along the slit (median 1 per band; red: rows interpolated as joints"
                      + ("; orange dashes: brightness steps)" if steps else ")"),
                      fontsize=9, loc="left")
        top.legend(fontsize=8, ncol=5)
        top.grid(alpha=0.3)
        image = bottom.imshow(values, aspect="auto", cmap="viridis", interpolation="nearest",
                              extent=(wl[0], wl[-1], lines - 1, 0) if bands > 1 else None)
        bottom.set_xlabel("wavelength (nm)")
        bottom.set_ylabel("slit row")
        self.figure.colorbar(image, ax=bottom, label="relative response")
        self.resize(980, 860 if self.next_ax is not None else 760)


def _levels(cube, brightness, labels, count, sample_rows=100):
    """What brings ``count`` areas (``labels`` 1..count) to the level of the brightest one.

    Measured on the slit rows all of them have, row by row, so that the light's fall-off weighs
    the same in every area.

    Returns:
        ``(labels, brightness gain (count + 1,), band gain (count + 1, bands))``; gain 1 for label 0.
    """
    bands = cube.shape[2]
    brightness_gain = np.ones(count + 1)
    band_gain = np.ones((count + 1, bands))
    common = np.ones(labels.shape[0], dtype=bool)
    for k in range(1, count + 1):
        common &= (labels == k).any(axis=1)
    rows = np.where(common)[0]
    if rows.size:
        rows = rows[np.unique(np.linspace(0, rows.size - 1, min(rows.size, sample_rows)).astype(int))]
        means = np.zeros((count, bands))
        level = np.zeros(count)
        for y in rows:
            values = np.asarray(cube[y, :, :], dtype=np.float64)
            for k in range(count):
                cols = labels[y] == k + 1
                means[k] += np.nanmean(values[cols], axis=0)
                level[k] += float(np.nanmean(brightness[y, cols]))
        top = int(np.argmax(level))
        with np.errstate(invalid="ignore", divide="ignore"):
            gain = means[top] / means
            brightness_gain[1:] = np.where(level > 0, level[top] / level, 1.0)
        band_gain[1:] = np.where(np.isfinite(gain) & (gain > 0), gain, 1.0)
    return labels, brightness_gain, band_gain


class _LevelledCube:
    """``cube`` with each labelled area multiplied by its band gain, read lazily (the cube is not
    copied): what :func:`compute_flatfield` and the ROI checks index."""

    ndim = 3

    def __init__(self, cube, labels, band_gain):
        self.cube, self.labels, self.band_gain = cube, labels, band_gain
        self.shape = cube.shape

    def __getitem__(self, key):
        rows, cols, band = key
        return np.asarray(self.cube[key], dtype=np.float64) * self.band_gain[:, band][self.labels[rows, cols]]


def _step_text(steps) -> str:
    """``[(212, 0.021), (340, -0.013)]`` as ``"row 212 (+2.1 %), row 340 (-1.3 %)"`` (at most six)."""
    parts = [f"row {int(row)} ({100.0 * float(step):+.1f} %)" for row, step in steps]
    return ", ".join(parts[:6]) + (", ..." if len(parts) > 6 else "")


_PIECE_COLORS = ("#D5DBE3", "#AEB9C7")


def draw_next_scan(ax, plan, lines, enough=False, dark=False):
    """Draw where to move the flat-field target for the next scan on ``ax``.

    Two bars across the slit: *now* (the latest scan's pieces, red joints) and *next* (the same
    pieces moved by the advised shift), an arrow with the shift in rows between them. With
    ``enough`` a check mark instead. ``dark`` uses the combine window's palette.
    """
    colors = ({"pieces": ("#3B424C", "#4A525E"), "joint": ws.ERROR, "next": ws.TEXT, "arrow": ws.TEXT,
               "ok": ws.COMBINED, "none": ws.MUTED, "size": 13} if dark else
              {"pieces": _PIECE_COLORS, "joint": "#D1495B", "next": _GUIDE_COLOR, "arrow": _GUIDE_COLOR,
               "ok": _QC_COLORS["ok"], "none": "#7a8699", "size": 10})
    ax.set_xlim(-0.5, lines - 0.5)
    ax.set_ylim(0, 2.3)
    if enough or not plan:
        ax.set_yticks([])
        if enough:
            mark = DrawingArea(13, 13)
            outline = _fa_outline(LEVEL_ICONS["ok"]).transformed(Affine2D().scale(1.2).translate(6.5, 6.5))
            mark.add_artist(PathPatch(outline, facecolor=colors["ok"], edgecolor="none"))
            words = TextArea("Enough scans", textprops={"fontsize": 12, "color": colors["ok"]})
            row = HPacker(children=[mark, words], align="center", pad=0, sep=5)
            ax.add_artist(AnnotationBbox(row, (0.5 * lines, 1.15), frameon=False))
        else:
            ax.text(0.5 * lines, 1.15, "No advice", ha="center", va="center", fontsize=12, color=colors["none"])
        ax.set_xticks([])
        return
    shift = int(plan.get("shift") or 0)
    now = [int(c) for c in plan.get("joints_now") or []]
    reach = abs(shift) + 1

    def bar(y, centres, joint_color):
        edges = [-reach] + sorted(centres) + [lines - 1 + reach]
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            ax.add_patch(Rectangle((a, y), b - a, 0.56, facecolor=colors["pieces"][i % 2], edgecolor="none"))
        for c in centres:
            ax.plot([c, c], [y - 0.04, y + 0.60], color=joint_color, lw=2.6, solid_capstyle="butt")

    bar(1.58, now, colors["joint"])
    bar(0.12, [c + shift for c in now], colors["next"])
    ax.set_yticks([1.86, 0.40], ["now", "next"])
    if shift:
        start = 0.5 * lines - 0.5 * shift
        ax.annotate("", xy=(start + shift, 0.92), xytext=(start, 0.92),
                    arrowprops=dict(arrowstyle="-|>", lw=2.4, color=colors["arrow"], mutation_scale=18,
                                    shrinkA=0, shrinkB=0))
        ax.text(max(start, start + shift) + 0.012 * lines, 0.94, f"{abs(shift)} rows", ha="left", va="center",
                fontsize=colors["size"], color=colors["arrow"], fontweight="bold")
    ax.set_xlabel("slit row", fontsize=8)
    ax.tick_params(labelsize=7)


def _plan_of(profile):
    """The next-scan advice for ``profile`` (``FlatFieldStore.next_scan``), or ``None``."""
    try:
        folder = profile.folder.parent                  # the store, or its history/
        return FlatFieldStore(folder.parent if folder.name == HISTORY_FOLDER else folder).next_scan(profile)
    except Exception:
        logger.exception("No next-scan advice for %s", profile.id)
        return None


def _advice_line(profile) -> str:
    """``"\\n<next-scan advice>"`` for ``profile``, or ``""``."""
    _level, text = next_scan_text(_plan_of(profile), profile.info.get("leave_one_out"),
                                  combined=bool(profile.combined_from))
    return f"\n{text}" if text else ""


def _runs(rows):
    """``[3, 4, 5, 9]`` as ``[(3, 5), (9, 9)]``."""
    out = []
    for r in sorted(int(r) for r in rows):
        if out and r == out[-1][1] + 1:
            out[-1][1] = r
        else:
            out.append([r, r])
    return [tuple(run) for run in out]


def _row_ranges(rows) -> str:
    """``[3, 4, 5, 9]`` as ``"3-5, 9"`` (at most six ranges, then ``...``)."""
    rows = sorted(int(r) for r in rows)
    ranges, start, last = [], rows[0], rows[0]
    for r in rows[1:] + [None]:
        if r is not None and r == last + 1:
            last = r
            continue
        ranges.append(str(start) if start == last else f"{start}-{last}")
        if r is not None:
            start = last = r
    return ", ".join(ranges[:6]) + (", ..." if len(ranges) > 6 else "")
