# widgets/cube_preview.py
"""Realtime cube preview: a growing RGB image of a pushbroom scan plus click-to-plot spectra.

Data conventions:
    Cube = ``(slit, scan, wavelength)``; the widget is fed one 2-D
    ``(slit, wavelength)`` frame per exposure, so the displayed image is
    ``(slit rows, scan columns)`` and gets one column wider per frame.
    Wavelengths are in nm (1-D, one per band) or ``None``.  Click coordinates
    are image ``(x, y)`` = ``(scan column, slit row)``.

Threading:
    The widget is GUI-thread only and owns a ``CubeRenderWorker`` thread that
    it starts in the constructor.  The thread is NOT stopped automatically:
    call ``cleanup()`` (for example from ``QApplication.aboutToQuit`` or your
    window's ``closeEvent``).  ``push_frame`` is cheap and may be called at
    camera rate from the GUI thread.

Example:
    >>> import numpy as np
    >>> from modules.cube_preview import RealtimeCubePreviewWidget   # doctest: +SKIP
    >>> w = RealtimeCubePreviewWidget()                              # doctest: +SKIP
    >>> wl = np.linspace(400, 1000, 200)                             # doctest: +SKIP
    >>> for _ in range(50):                                          # doctest: +SKIP
    ...     w.push_frame(np.random.randint(0, 4000, (128, 200)).astype(np.uint16), wl, 200)
    >>> w.show(); w.cleanup()                                        # doctest: +SKIP
"""

from __future__ import annotations

import logging

import numpy as np
import qtawesome as qta
from matplotlib import colormaps

from PyQt5.QtCore import Qt, pyqtSignal, QPointF, QRectF
from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QBrush, QFont, QPolygonF
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHeaderView,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
)

from modules.cube_preview.render import CubeRenderWorker, apply_stretch, display_step, stretch_limits
from modules.cube_preview.shape_check import detect_shapes, summarize_aspects
from modules.ui_kit.range_slider import RangeSlider
from modules.ui_kit.zoom_pan import ZoomPanMixin
logger = logging.getLogger(__name__)
logging.getLogger(__name__).setLevel(logging.WARNING)

RGB_TARGET_WAVELENGTHS_VIS = (645.0, 555.0, 465.0)
RGB_TARGET_WAVELENGTHS_SWIR = (1500.0, 1300.0, 1100.0)


def find_closest_band(wavelengths: np.ndarray, target_nm: float) -> int:
    """Index of the band whose wavelength is closest to a target.

    Args:
        wavelengths: 1-D array of band wavelengths in nm.
        target_nm: Wavelength to look for, in nm.

    Returns:
        int: Index into ``wavelengths``.
    """
    return int(np.argmin(np.abs(wavelengths - target_nm)))


# ══════════════════════════════════════════════════════════════
#  tab20 colormap — shared between label dots + spectrum lines
# ══════════════════════════════════════════════════════════════

_TAB20_COUNT = 20
_tab20_cmap = colormaps["tab20"]
_RADIUS = 2
SHAPE_OVERLAY_COLOR = QColor("#ffd600")
SHAPE_OUTLIER_COLOR = QColor("#ff9100")     # target left out of the W/H summary
SHAPE_SELECTED_COLOR = QColor("#00e5ff")    # target selected in the result table
#: Colour of clipped pixels in the "Show Mask" layer, and how much of it covers the image (0..1).
SATURATION_MASK_RGB = (255, 23, 68)
SATURATION_MASK_ALPHA = 0.75
TAB20_HEX: list[str] = []
TAB20_QCOLORS: list[QColor] = []

for _i in range(_TAB20_COUNT):
    r, g, b, a = _tab20_cmap(_i / _TAB20_COUNT)
    TAB20_HEX.append(f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}")
    TAB20_QCOLORS.append(QColor(int(r * 255), int(g * 255), int(b * 255)))


# ══════════════════════════════════════════════════════════════
#  Centered Pixmap Label (fit + center + dot markers)
# ══════════════════════════════════════════════════════════════

# ★ แทนที่ CenteredPixmapLabel class เดิมใน cube_preview.py

class CenteredPixmapLabel(QLabel, ZoomPanMixin):
    """QLabel-based image view: fit + centre, middle-drag pan, wheel zoom, click dots.

    The pixmap is drawn by ``paintEvent`` using the :class:`ZoomPanMixin`
    transform (zoom 100 % = fit to window).  Left click inside the image emits
    ``clicked`` with image pixel coordinates; double click resets to fit.

    Args:
        parent: Optional parent widget.
        background: Colour around (and before) the image, any ``QColor`` name.

    Signals:
        clicked(int, int): image ``(x, y)`` = ``(column, row)`` of a left click that
            hits the image (none for clicks outside it).
        zoom_changed(float): new zoom in percent whenever zoom changes.
    """

    clicked = pyqtSignal(int, int)
    zoom_changed = pyqtSignal(float)

    def __init__(self, parent=None, background: str = "#0d0d0d"):
        super().__init__(parent)
        self._init_zoom_pan()

        self._pixmap: QPixmap | None = None
        self._image_size: tuple[int, int] | None = None   # (w, h) in image pixels when not the pixmap's
        self._click_points: list[tuple[int, int]] = []
        self._shape_overlays: list[tuple[np.ndarray, str]] = []
        self._shape_flagged: frozenset[int] = frozenset()
        self._shape_selected: int | None = None
        self._background = QColor(background)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(1, 1)
        self.setStyleSheet(f"background-color: {self._background.name()};")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

    # ── ZoomPanMixin overrides ────────────────────────────

    def _zp_image_size(self) -> tuple[int, int]:
        if self._pixmap is None or self._pixmap.isNull():
            return 0, 0
        if self._image_size is not None:
            return self._image_size
        return self._pixmap.width(), self._pixmap.height()

    def _zp_on_zoom_changed(self):
        self.zoom_changed.emit(self.zoom_percent)

    # ── public API ────────────────────────────────────────

    def setPixmapScaled(self, pixmap: QPixmap, image_size: tuple[int, int] | None = None):
        """Set the pixmap to display (kept as given; scaling happens on paint).

        Args:
            pixmap: Image to show; an empty ``QPixmap`` clears the view.
            image_size: ``(width, height)`` of the image it stands for, in the pixels that
                clicks, dots and outlines use, when the pixmap is a reduced copy (it is
                stretched over that size); ``None``: the pixmap's own size.
        """
        self._pixmap = pixmap
        self._image_size = None if image_size is None else (int(image_size[0]), int(image_size[1]))
        self.update()

    def getPixmap(self) -> QPixmap | None:
        """Return the displayed ``QPixmap`` (or ``None`` if none was set)."""
        return self._pixmap

    def add_click_point(self, ix: int, iy: int):
        """Add a numbered-colour dot with an ``(x,y)`` label at an image pixel.

        Args:
            ix: Image column.
            iy: Image row.
        """
        self._click_points.append((ix, iy))
        self.update()

    def clear_click_points(self):
        """Remove all dots."""
        self._click_points.clear()
        self.update()

    def click_points(self) -> list[tuple[int, int]]:
        """The dots' image ``(x, y)`` pixels, in the order they were added (a copy)."""
        return list(self._click_points)

    def set_shape_overlay(self, outline: np.ndarray, text: str = ""):
        """Draw one closed yellow outline (e.g. a detected circle / square) with a label.

        Same as ``set_shape_overlays([(outline, text)])``.

        Args:
            outline: ``(N, 2)`` polygon in image ``(x, y)`` pixel-centre coordinates.
            text: Label drawn above the outline (empty for none).
        """
        self.set_shape_overlays([(outline, text)])

    def set_shape_overlays(self, overlays, flagged=(), selected: int | None = None):
        """Draw closed outlines (e.g. every detected circle / square), each with a label.

        Replaces the outlines shown before.

        Args:
            overlays: List of ``(outline, text)``: ``(N, 2)`` polygon in image ``(x, y)``
                pixel-centre coordinates and the label drawn above it (empty for none).
            flagged: Indices drawn in orange instead of yellow (e.g. targets left out of
                a summary).
            selected: Index drawn thicker in cyan, or ``None``.
        """
        self._shape_overlays = [(np.asarray(o, dtype=np.float64).reshape(-1, 2), str(t))
                                for o, t in overlays]
        self._shape_flagged = frozenset(int(i) for i in flagged)
        self._shape_selected = selected
        self.update()

    def select_shape_overlay(self, index: int | None, text: str | None = None):
        """Highlight one outline (cyan, drawn on top), or none.

        Args:
            index: Index into the current overlays, or ``None`` for no highlight.
            text: New label for that outline (``None`` keeps it).
        """
        if index is not None and not 0 <= index < len(self._shape_overlays):
            index = None
        if index is not None and text is not None:
            self._shape_overlays[index] = (self._shape_overlays[index][0], text)
        self._shape_selected = index
        self.update()

    def shape_overlays(self) -> list[tuple[np.ndarray, str]]:
        """The current ``(outline, text)`` overlays (a copy of the list)."""
        return list(self._shape_overlays)

    def clear_shape_overlay(self):
        """Remove all shape outlines."""
        self._shape_overlays = []
        self._shape_flagged = frozenset()
        self._shape_selected = None
        self.update()

    # ── painting ──────────────────────────────────────────

    def paintEvent(self, event):
        """Qt handler: paint the zoomed/panned pixmap and the click dots with labels."""
        if self._pixmap is None or self._pixmap.isNull():
            painter = QPainter(self)
            painter.fillRect(self.rect(), self._background)
            painter.end()
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), self._background)

        # ★ zoom/pan transform
        ox, oy, sx, sy = self._zp_transform()

        img_w, img_h = self._zp_image_size()
        scaled_w = int(img_w * sx)
        scaled_h = int(img_h * sy)

        if scaled_w > 0 and scaled_h > 0:
            scaled = self._pixmap.scaled(
                scaled_w, scaled_h,
                Qt.IgnoreAspectRatio, Qt.SmoothTransformation,
            )
            painter.drawPixmap(int(ox), int(oy), scaled)

        # draw click dots + labels
        for i, (ix, iy) in enumerate(self._click_points):
            color = TAB20_QCOLORS[i % len(TAB20_QCOLORS)]
            cx, cy = self._zp_map_image_to_widget(ix, iy)

            if cx < -20 or cy < -20 or cx > self.width() + 20 or cy > self.height() + 20:
                continue

            radius = 3
            painter.setPen(QPen(QColor(255, 255, 255, 220), 2))
            painter.setBrush(QBrush(color))
            painter.drawEllipse(QRectF(
                cx - radius, cy - radius,
                2 * radius, 2 * radius,
            ))

            label = f"({ix},{iy})"
            font = painter.font()
            font.setPixelSize(10)
            painter.setFont(font)
            metrics = painter.fontMetrics()

            tw = metrics.horizontalAdvance(label) + 8
            th = metrics.height() + 4
            lx = cx + radius + 4
            ly = cy - th // 2

            if lx + tw > self.width():
                lx = cx - radius - 4 - tw
            if ly < 0:
                ly = 0

            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(0, 0, 0, 160)))
            painter.drawRoundedRect(QRectF(lx, ly, tw, th), 3, 3)

            painter.setPen(QPen(QColor(255, 255, 255, 230)))
            painter.drawText(QRectF(lx, ly, tw, th), Qt.AlignCenter, label)

        if self._shape_overlays:
            self._paint_shape_overlays(painter)

        painter.end()

    def _paint_shape_overlays(self, painter: QPainter):
        # flagged on top of plain ones, the selected one last (on top of all)
        order = sorted(range(len(self._shape_overlays)),
                       key=lambda i: (i == self._shape_selected, i in self._shape_flagged))
        width = 3 if len(self._shape_overlays) == 1 else 2
        for i in order:
            outline, text = self._shape_overlays[i]
            if len(outline) < 2:
                continue
            if i == self._shape_selected:
                color, pen_width = SHAPE_SELECTED_COLOR, 3
            elif i in self._shape_flagged:
                color, pen_width = SHAPE_OUTLIER_COLOR, width
            else:
                color, pen_width = SHAPE_OVERLAY_COLOR, width
            self._paint_shape_overlay(painter, outline, text, color, pen_width)

    def _paint_shape_overlay(self, painter: QPainter, outline: np.ndarray, text: str,
                             color: QColor, pen_width: int):
        # outline points are pixel centres; the zoom/pan mapping gives pixel corners
        poly = QPolygonF([QPointF(*self._zp_map_image_to_widget(x + 0.5, y + 0.5))
                          for x, y in outline])
        painter.setPen(QPen(color, pen_width))
        painter.setBrush(Qt.NoBrush)
        painter.drawPolygon(poly)
        if not text:
            return
        font = painter.font()
        font.setPixelSize(11)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        tw = metrics.horizontalAdvance(text) + 10
        th = metrics.height() + 4
        bounds = poly.boundingRect()
        lx = min(max(0.0, bounds.center().x() - tw / 2), max(0.0, self.width() - tw))
        ly = bounds.top() - th - 4
        if ly < 0:
            ly = min(bounds.bottom() + 4, self.height() - th)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(0, 0, 0, 170)))
        painter.drawRoundedRect(QRectF(lx, ly, tw, th), 3, 3)
        painter.setPen(QPen(color))
        painter.drawText(QRectF(lx, ly, tw, th), Qt.AlignCenter, text)

    # ── coordinate mapping (zoom-aware) ───────────────────

    def map_widget_to_image(self, wx: int, wy: int, img_w: int, img_h: int):
        """Map widget pixel coordinates to image coordinates (zoom/pan aware).

        Args:
            wx: Widget x in pixels.
            wy: Widget y in pixels.
            img_w: Unused (kept for backward compatibility).
            img_h: Unused (kept for backward compatibility).

        Returns:
            tuple: ``(ix, iy)`` ints, or ``(None, None)`` when outside the image.
        """
        return self._zp_map_widget_to_image(wx, wy)

    # ── mouse events ──────────────────────────────────────

    def wheelEvent(self, event):
        """Qt handler: zoom around the cursor."""
        self._zp_wheel_event(event)

    def mouseDoubleClickEvent(self, event):
        """Qt handler: left double click zooms to fit."""
        if self._zp_mouse_double_click(event):
            return

    def mousePressEvent(self, event):
        # middle button → pan
        """Qt handler: middle button starts a pan, left button emits ``clicked``."""
        if self._zp_mouse_press(event):
            return

        # left button → emit clicked signal
        if event.button() == Qt.LeftButton:
            ix, iy = self._zp_map_widget_to_image(event.x(), event.y())
            if ix is not None and iy is not None:
                self.clicked.emit(ix, iy)

    def mouseMoveEvent(self, event):
        """Qt handler: pan while the middle button is held."""
        if self._zp_mouse_move(event):
            return

    def mouseReleaseEvent(self, event):
        """Qt handler: middle button release ends the pan."""
        if self._zp_mouse_release(event):
            return


# ══════════════════════════════════════════════════════════════
#  Realtime Cube Preview Widget (scan mode — frame by frame)
# ══════════════════════════════════════════════════════════════

class RealtimeCubePreviewWidget(QWidget):
    """RGB composite viewer with 1-click-1-spectrum and a tab20-coloured legend.

    Layout::

        +-------------------------------+--------------+
        |  CenteredPixmapLabel (RGB)    | Check Circle |
        |     o (x,y) dot markers       | Check Square |
        |     numbered yellow outlines  | Clear        |
        |     (one per target)          | [Show Mask]  |
        |                               | summary      |
        |                               | # W/H Score  |
        |                               | Copy         |
        +-------------------------------+--------------+
        | [fit] --o====================o--  2.0-98.0%   |   fit + percentile stretch
        +----------------------------------------------+
        |  Frames: 1029  |  Point 2: x=120 y=67 (2)    |
        |  [Clear Spectra]                             |
        +----------------------------------------------+
        |  Pixel spectrum plot with draggable R/G/B    |
        |  band lines (snap to the nearest band)       |
        +----------------------------------------------+

    Feed it with :meth:`push_frame` / :meth:`push_frames`, or point it at a list that
    grows elsewhere with :meth:`set_frame_source`; call :meth:`reset` before a
    new scan and :meth:`cleanup` when done.  The composite uses the three bands
    nearest to ``rgb_target_wavelengths`` initially; the user can drag the R/G/B
    lines in the plot to change them.  The render thread hands over a stretched image at
    most ``render.DISPLAY_MAX_COLUMNS`` wide (longer scans averaged down), so each refresh
    costs the same however long the scan; clicks, dots and outlines stay in scan lines.
    Clicking the image plots the spectrum of that
    pixel (each click adds a curve; "Clear Spectra" removes them).  The 2..98 %
    slider stretches the display per channel; the fit button left of it resets zoom/pan
    (as a double click on the image does).  "Check Circle" / "Check Square" find every
    round / square target in the image before the % stretch (``shape_check.detect_shapes``), outline
    and number them in yellow and show circularity / squareness and the scan/slit ratio
    W/H used to calibrate the stage speed (new speed = speed x W/H).  With several targets
    W/H is their mean (``shape_check.summarize_aspects``; targets far from the others are
    drawn orange and left out), a table lists each target (selecting a row highlights it)
    and "Copy" puts the results on the clipboard; "Clear" removes them.  After a scan with clipped
    pixels (Track Saturation), "Show Mask" tints them red over the image
    (:meth:`set_saturation_mask`); it is not there when nothing clipped.

    Args:
        rgb_target_wavelengths: ``(R, G, B)`` target wavelengths in nm, default
            ``(645, 555, 465)`` (``RGB_TARGET_WAVELENGTHS_SWIR`` is
            ``(1500, 1300, 1100)``).

    Attributes:
        image_label: The :class:`CenteredPixmapLabel`.
        frame_label, pixel_label: ``QLabel`` status texts.
        shape_label: ``QLabel`` with the last shape-check result (summary).
        shape_table: ``QTableWidget`` with one row per target (shown for two or more).
        spec_plot: The ``pyqtgraph.PlotWidget`` with the pixel spectra.

    Signals:
        None of its own (outputs are the public attributes above).

    Note:
        The widget starts a worker thread in the constructor; call :meth:`cleanup`
        before the widget is destroyed.
    """

    def __init__(
        self,
        rgb_target_wavelengths: tuple[float, float, float] = (645.0, 555.0, 465.0),
    ):
        super().__init__()

        self._bands: int = 0
        self._wavelengths: np.ndarray | None = None
        self._current_shape: tuple[int, int] = (0, 0)
        self._rgb_targets = rgb_target_wavelengths
        self._rgb_band_indices: list[int] = [0, 0, 0]
        self._suppress_line_emit = False
        self._direct_rgb: np.ndarray | None = None       # float image given to _on_rgb_ready (not the worker's)
        self._stretched_rgb8: np.ndarray | None = None   # what is shown, before the saturation overlay
        self._pending_click: tuple[int, int] | None = None
        self._fit_on_next_image = True   # the first image of a scan starts fitted to the canvas
        self._source: list | None = None              # list shown via set_frame_source
        self._source_wavelengths: np.ndarray | None = None

        self._spectrum_history: list[tuple[int, int, np.ndarray]] = []
        self._saturation_mask: np.ndarray | None = None  # (lines, slit rows), True = clipped

        import pyqtgraph as pg
        self._pg = pg

        label_style = {"color": "#bdbdbd", "font-size": "9px"}
        title_style = {"color": "#e0e0e0", "font-size": "10px"}

        # worker thread
        self._worker = CubeRenderWorker()
        self._worker.rgb_ready.connect(self._on_rgb_ready)
        self._worker.frames_count_ready.connect(self._on_frames_count)
        self._worker.spectrum_ready.connect(self._on_spectrum_ready)
        self._worker.start()
        # Backstop for hosts that delete the widget without closing it: the callback holds
        # only the worker, never ``self``, so it is safe while the widget is being destroyed.
        worker = self._worker
        self.destroyed.connect(lambda *_: worker.stop())

        # image label
        self.image_label = CenteredPixmapLabel(background="#ffffff")
        self.image_label.setMinimumHeight(150)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.clicked.connect(self._on_image_clicked)

        # shape check (stage-speed calibration): column to the right of the image
        self._btn_check_circle = QPushButton("Check Circle")
        self._btn_check_circle.clicked.connect(lambda: self._check_shape("circle"))
        self._btn_check_square = QPushButton("Check Square")
        self._btn_check_square.clicked.connect(lambda: self._check_shape("square"))
        self._btn_clear_shape = QPushButton("Clear")
        self._btn_clear_shape.clicked.connect(self._clear_shape_check)
        self.shape_label = QLabel("")
        self.shape_label.setWordWrap(True)
        self.shape_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.shape_label.setStyleSheet("font-size: 11px;")
        self.shape_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        # one row per target when several are found; selecting a row highlights it
        self.shape_table = QTableWidget(0, 3)
        self.shape_table.setHorizontalHeaderLabels(["#", "W/H", "Score"])
        self.shape_table.verticalHeader().setVisible(False)
        self.shape_table.verticalHeader().setDefaultSectionSize(18)
        self.shape_table.horizontalHeader().setStretchLastSection(True)
        self.shape_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.shape_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.shape_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.shape_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.shape_table.setStyleSheet("font-size: 10px;")
        self.shape_table.itemSelectionChanged.connect(self._on_shape_row_selected)
        self.shape_table.setVisible(False)
        self._btn_copy_shape = QPushButton("Copy")
        self._btn_copy_shape.setToolTip("Copy the per-target results and the summary (tab separated)")
        self._btn_copy_shape.clicked.connect(self._copy_shape_results)
        self._btn_copy_shape.setEnabled(False)
        # saturation layer of the finished scan: shown only when the scan has clipped pixels
        self._btn_show_mask = QPushButton("Show Mask")
        self._btn_show_mask.setCheckable(True)
        self._btn_show_mask.setStyleSheet(
            "QPushButton { color: #ff5252; border: 1px solid #ff5252; }"
            "QPushButton:checked { color: #ffffff; background: #c62828; border: 1px solid #ff5252; }"
            "QPushButton:disabled { color: #8a8a8a; border: 1px dashed #6a6a6a; background: transparent; }")
        self._btn_show_mask.toggled.connect(self._on_show_mask_toggled)
        self._btn_show_mask.setVisible(False)
        self._shape_results: list = []
        self._shape_summary = None
        self._shape_kind = ""

        shape_col = QVBoxLayout()
        shape_col.setContentsMargins(0, 0, 0, 0)
        shape_col.setSpacing(4)
        for btn in (self._btn_check_circle, self._btn_check_square, self._btn_clear_shape,
                    self._btn_show_mask):
            btn.setFixedHeight(24)
            shape_col.addWidget(btn)
        shape_col.addWidget(self.shape_label)
        shape_col.addWidget(self.shape_table, stretch=1)
        self._btn_copy_shape.setFixedHeight(22)
        shape_col.addWidget(self._btn_copy_shape)
        shape_col.addStretch()
        shape_panel = QWidget()
        shape_panel.setLayout(shape_col)
        shape_panel.setFixedWidth(150)

        image_row = QHBoxLayout()
        image_row.setContentsMargins(0, 0, 0, 0)
        image_row.setSpacing(4)
        image_row.addWidget(self.image_label, stretch=1)
        image_row.addWidget(shape_panel)

        # stretch controls
        self._stretch_label = QLabel("2.0% \u2013 98.0%")
        self._stretch_label.setStyleSheet("font-size: 10px; color: #9e9e9e;")
        self._stretch_label.setFixedWidth(90)

        self._stretch_slider = RangeSlider(low=0.02, high=0.98)
        self._stretch_slider.range_changed.connect(self._on_stretch_changed)
        self._worker.set_stretch(self._stretch_slider.low, self._stretch_slider.high)

        # fit button: same as a double click on the image
        self._btn_fit = QPushButton(qta.icon("fa5b.adn", color="#e0e0e0"), "")
        self._btn_fit.setFixedSize(24, 24)
        self._btn_fit.setToolTip("Fit image to the preview (reset zoom and pan)")
        self._btn_fit.clicked.connect(self.image_label.zoom_fit)

        stretch_row = QHBoxLayout()
        stretch_row.setContentsMargins(0, 0, 0, 0)
        stretch_row.setSpacing(6)
        stretch_row.addWidget(self._btn_fit)
        stretch_row.addWidget(self._stretch_slider, stretch=1)
        stretch_row.addWidget(self._stretch_label)

        # info labels
        self.frame_label = QLabel("Frames: 0")
        self.pixel_label = QLabel("Click image for spectrum")
        self.pixel_label.setStyleSheet("font-size: 11px; color: #9e9e9e;")

        info_row = QHBoxLayout()
        info_row.addWidget(self.frame_label)
        info_row.addStretch()
        info_row.addWidget(self.pixel_label)

        # clear button
        self._btn_clear = QPushButton("Clear Spectra")
        self._btn_clear.setFixedHeight(24)
        self._btn_clear.clicked.connect(self._clear_spectrum_history)

        # spectrum plot
        self.spec_plot = pg.PlotWidget()
        self.spec_plot.setMinimumHeight(100)
        self.spec_plot.setMaximumHeight(200)
        self.spec_plot.showGrid(x=True, y=True, alpha=0.15)
        self.spec_plot.setTitle("Pixel spectrum", **title_style)
        self.spec_plot.setLabel("bottom", "Wavelength (nm)", **label_style)
        self.spec_plot.setLabel("left", "Intensity", **label_style)
        self.spec_plot.addLegend()

        for axis_name in ("bottom", "left"):
            axis = self.spec_plot.getAxis(axis_name)
            axis.setPen(pg.mkPen(color="#616161"))
            axis.setTextPen(pg.mkPen(color="#bdbdbd"))

        # draggable R/G/B band lines
        channels = [
            ("R", "#ef5350", pg.mkPen(color="#ef5350", width=2.0)),
            ("G", "#66bb6a", pg.mkPen(color="#66bb6a", width=2.0)),
            ("B", "#42a5f5", pg.mkPen(color="#42a5f5", width=2.0)),
        ]

        self._rgb_lines: list = []
        for i, (_label, _color, _pen) in enumerate(channels):
            line = pg.InfiniteLine(
                pos=self._rgb_targets[i],
                angle=90, movable=True, pen=_pen,
                label="{value:.1f} nm",
                labelOpts={
                    "position": 0.08, "color": _color,
                    "fill": pg.mkBrush(30, 30, 30, 200),
                    "movable": True,
                },
            )
            line.sigPositionChanged.connect(self._on_line_moved)
            line.setVisible(True)
            self.spec_plot.addItem(line)
            self._rgb_lines.append(line)

        # main layout
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)
        main_layout.addLayout(image_row, stretch=1)
        main_layout.addLayout(stretch_row)
        main_layout.addLayout(info_row)
        main_layout.addWidget(self._btn_clear)
        main_layout.addWidget(self.spec_plot)
        self.setLayout(main_layout)

    # ── public API ────────────────────────────────────────

    def reset(self):
        """Clear image, spectra, click dots and counters before a new scan.

        The next image is shown fitted to the canvas (zoom/pan of the previous scan are dropped).
        """
        self._worker.reset()
        self._bands = 0
        self._wavelengths = None
        self._current_shape = (0, 0)
        self._direct_rgb = None
        self._stretched_rgb8 = None
        self._pending_click = None
        self._fit_on_next_image = True
        self._source = None
        self._source_wavelengths = None
        self._spectrum_history.clear()
        self.set_saturation_mask(None)
        self.frame_label.setText("Frames: 0")
        self.pixel_label.setText("Click image for spectrum")
        self.spec_plot.clear()
        self.spec_plot.addLegend()
        for i, line in enumerate(self._rgb_lines):
            line.setValue(self._rgb_targets[i])
            line.setVisible(False)
            self.spec_plot.addItem(line)
        self.image_label.clear_click_points()
        self._clear_shape_check()
        self.image_label.setPixmapScaled(QPixmap())

    def push_frame(self, frame: np.ndarray, wavelengths: np.ndarray | None, bands: int):
        """Add one camera frame to the preview.

        Args:
            frame: 2-D ``(slit, wavelength)`` array; stored by reference (no copy),
                do not modify it afterwards.
            wavelengths: 1-D band wavelengths in nm (length ``bands``) or ``None``
                (the x axis then shows band indices).
            bands: Number of spectral bands (``frame.shape[1]``).  When it changes
                the wavelength axis and the R/G/B lines are re-initialised.
        """
        if self._bands != bands and bands > 0:
            self._bands = bands
            self._wavelengths = wavelengths
            self._worker.set_wavelengths(wavelengths)
            self._init_band_lines(bands, wavelengths)
        self._worker.push_frame(frame)

    def push_frames(self, frames, wavelengths: np.ndarray | None, bands: int):
        """Batch variant of :meth:`push_frame` (one GUI call for many frames).

        Args:
            frames: Iterable of 2-D ``(slit, wavelength)`` arrays (by reference).
            wavelengths: 1-D wavelengths in nm or ``None``.
            bands: Number of spectral bands.
        """
        if self._bands != bands and bands > 0:
            self._bands = bands
            self._wavelengths = wavelengths
            self._worker.set_wavelengths(wavelengths)
            self._init_band_lines(bands, wavelengths)
        self._worker.push_frames(frames)

    def set_frame_source(self, frames: list, wavelengths: np.ndarray | None = None, shift: int = 0):
        """Show ``frames`` itself: a list its owner keeps appending to (e.g. a scan recording).

        The list is read by reference while it grows (never copied), and can be swapped
        for another list of the same frames - e.g. the finished, trimmed cube - without
        losing the clicked points, spectra, R/G/B bands, zoom or stretch.

        Args:
            frames: List of 2-D ``(slit, wavelength)`` arrays.
            wavelengths: 1-D band wavelengths in nm, or ``None`` (band indices).
            shift: Frames removed from the start since the previous list; clicked
                points and spectra move left by as much (points that leave the image
                are dropped) and a shape-check outline is cleared.
        """
        if shift:
            self._shift_points(shift, len(frames))
        self._source = frames
        if wavelengths is not None:
            self._source_wavelengths = wavelengths
        self._sync_source_bands()
        self._worker.set_frames(frames)

    def _sync_source_bands(self):
        """Set up the band axis once the source list has a frame (as ``push_frames`` does)."""
        frames = self._source
        if not frames:
            return
        bands = int(frames[0].shape[1])
        if self._bands != bands and bands > 0:
            self._bands = bands
            self._wavelengths = self._source_wavelengths
            self._worker.set_wavelengths(self._source_wavelengths)
            self._init_band_lines(bands, self._source_wavelengths)

    def _shift_points(self, shift: int, width: int):
        """Move clicked points and spectra ``shift`` columns left; drop those outside ``width``."""
        points = [(x - shift, y) for x, y in self.image_label.click_points()]
        self.image_label.clear_click_points()
        for x, y in points:
            if 0 <= x < width:
                self.image_label.add_click_point(x, y)
        self._spectrum_history = [(x - shift, y, s) for x, y, s in self._spectrum_history
                                  if 0 <= x - shift < width]
        self._redraw_all_spectra()
        self._clear_shape_check()

    def cleanup(self):
        """Stop the render thread (idempotent).  Also done on ``close()`` and when the widget is destroyed."""
        self._worker.stop()

    def closeEvent(self, event):
        """Stop the render thread when the widget is closed (Qt override)."""
        self.cleanup()
        super().closeEvent(event)

    # ── band line initialization ──────────────────────────

    def _init_band_lines(self, bands: int, wavelengths: np.ndarray | None):
        self._suppress_line_emit = True
        if wavelengths is not None and len(wavelengths) == bands:
            wl = np.asarray(wavelengths, dtype=np.float32)
            for i, target_nm in enumerate(self._targets_for_range(wl)):
                bi = find_closest_band(wl, target_nm)
                self._rgb_band_indices[i] = bi
                self._rgb_lines[i].setValue(float(wl[bi]))
                self._rgb_lines[i].setVisible(True)
            self.spec_plot.setXRange(float(wl[0]), float(wl[-1]), padding=0.02)
        else:
            for i, frac in enumerate([0.25, 0.50, 0.75]):
                bi = int(bands * frac)
                self._rgb_band_indices[i] = bi
                self._rgb_lines[i].setValue(float(bi))
                self._rgb_lines[i].setVisible(True)
            self.spec_plot.setXRange(0, bands, padding=0.02)
        self._suppress_line_emit = False
        self._push_rgb_bands()

    def _targets_for_range(self, wl: np.ndarray) -> tuple[float, float, float]:
        """R/G/B targets that actually fall inside the camera's wavelength range.

        The configured targets are used when they all lie within ``wl``; otherwise
        (e.g. VIS targets on a SWIR camera, which would all snap to band 0) the
        SWIR/VIS preset matching the range is tried, then an even 75/50/25 % spread.
        """
        lo, hi = float(wl.min()), float(wl.max())

        def fits(targets):
            return all(lo <= t <= hi for t in targets)

        preset = RGB_TARGET_WAVELENGTHS_SWIR if hi > 1000.0 else RGB_TARGET_WAVELENGTHS_VIS
        for targets in (self._rgb_targets, preset):
            if fits(targets):
                return tuple(targets)
        return tuple(lo + (hi - lo) * f for f in (0.75, 0.50, 0.25))

    # ── line drag handler ─────────────────────────────────

    def _on_line_moved(self):
        if self._suppress_line_emit:
            return
        for i, line in enumerate(self._rgb_lines):
            raw_x = line.value()
            if self._wavelengths is not None and len(self._wavelengths) == self._bands:
                wl = np.asarray(self._wavelengths, dtype=np.float32)
                bi = int(np.argmin(np.abs(wl - raw_x)))
                snapped = float(wl[bi])
            else:
                bi = max(0, min(self._bands - 1, int(round(raw_x))))
                snapped = float(bi)
            if self._rgb_band_indices[i] != bi:
                self._rgb_band_indices[i] = bi
                self._suppress_line_emit = True
                line.setValue(snapped)
                self._suppress_line_emit = False
                self._push_rgb_bands()
                return

    def _push_rgb_bands(self):
        self._worker.set_rgb_bands(*self._rgb_band_indices)

    # ── spectrum history ──────────────────────────────────

    def clear_spectra(self):
        """Drop the clicked points and their spectra, e.g. when the frames shown change units
        (a scan calibrated while recorded turned back into counts)."""
        self._clear_spectrum_history()

    def _clear_spectrum_history(self):
        self._spectrum_history.clear()
        self.image_label.clear_click_points()
        self._redraw_all_spectra()

    def _redraw_all_spectra(self):
        saved_lines = []
        for line in self._rgb_lines:
            saved_lines.append((line.value(), line.isVisible()))

        self.spec_plot.clear()
        self.spec_plot.addLegend()

        for i, (val, vis) in enumerate(saved_lines):
            color = ["#ef5350", "#66bb6a", "#42a5f5"][i]
            self._rgb_lines[i] = self._pg.InfiniteLine(
                pos=val, angle=90, movable=True,
                pen=self._pg.mkPen(color=color, width=2.0),
                label="{value:.1f} nm",
                labelOpts={
                    "position": 0.08, "color": color,
                    "fill": self._pg.mkBrush(30, 30, 30, 200),
                    "movable": True,
                },
            )
            self._rgb_lines[i].sigPositionChanged.connect(self._on_line_moved)
            self._rgb_lines[i].setVisible(vis)
            self.spec_plot.addItem(self._rgb_lines[i])

        for i, (px, py, spectrum) in enumerate(self._spectrum_history):
            color = TAB20_HEX[i % len(TAB20_HEX)]
            pen = self._pg.mkPen(color=color, width=1.5)

            if self._wavelengths is not None and len(self._wavelengths) == len(spectrum):
                x_data = self._wavelengths
            else:
                x_data = np.arange(len(spectrum), dtype=np.float32)

            self.spec_plot.plot(
                x_data, spectrum, pen=pen,
                name=f"({px},{py})", connect="finite",
            )

        if self._spectrum_history:
            all_spectra = np.stack([s for _, _, s in self._spectrum_history])
            ymin = float(all_spectra.min())
            ymax = float(all_spectra.max())
            if ymax <= ymin:
                ymax = ymin + 1.0
            margin = (ymax - ymin) * 0.08 + 1e-6
            self.spec_plot.setYRange(ymin - margin, ymax + margin, padding=0)

    # ── stretch ───────────────────────────────────────────

    def _on_stretch_changed(self, low: float, high: float):
        self._stretch_label.setText(f"{low*100:.1f}% \u2013 {high*100:.1f}%")
        if self._direct_rgb is None:
            self._worker.set_stretch(low, high)          # the worker maps its image again
            return
        image = self._direct_rgb
        self._stretched_rgb8 = apply_stretch(image, *stretch_limits(image, low, high))
        self._display_rgb(self._stretched_rgb8)

    def set_saturation_mask(self, mask: np.ndarray | None, tooltip: str = ""):
        """Offer a finished scan's clipped pixels as a layer over the preview ("Show Mask").

        The button appears only when ``mask`` has a clipped pixel; the layer is drawn while it is
        pressed (it starts released). A new scan (:meth:`reset`, or ``mask=None``) removes both.

        Args:
            mask: ``bool`` ``(lines, slit_rows)`` - line *i* is image column *i*; ``True`` = some
                band of that pixel averaged in a clipped raw pixel. ``None``: no layer. Drawn only
                when its slit-row count equals the image height.
            tooltip: The button's tooltip (counts, what the mask covers).
        """
        mask = None if mask is None else np.asarray(mask, dtype=bool)
        offer = mask is not None and mask.ndim == 2 and bool(mask.any())
        self._saturation_mask = mask if offer else None
        self._set_mask_button(offer, offer, "Show Mask", tooltip if offer else "")
        self._redisplay()

    def set_saturation_not_checked(self, tooltip: str):
        """The finished scan could not be checked for clipping (no mask is possible): a greyed
        "Mask: not checked" button whose ``tooltip`` says why - never the same as "nothing clipped",
        which shows no button. Removed like the layer (:meth:`set_saturation_mask` ``None``)."""
        self._saturation_mask = None
        self._set_mask_button(True, False, "Mask: not checked", tooltip)
        self._redisplay()

    def _set_mask_button(self, visible: bool, enabled: bool, text: str, tooltip: str):
        button = self._btn_show_mask
        button.blockSignals(True)
        button.setChecked(False)
        button.blockSignals(False)
        button.setText(text)
        button.setEnabled(enabled)
        button.setToolTip(tooltip)
        button.setVisible(visible)

    @property
    def saturation_mask_shown(self) -> bool:
        """Whether the "Show Mask" layer is drawn now."""
        return self._saturation_mask is not None and self._btn_show_mask.isChecked()

    def _on_show_mask_toggled(self, checked: bool):
        self._btn_show_mask.setText("Hide Mask" if checked else "Show Mask")
        self._redisplay()

    def _redisplay(self):
        if self._stretched_rgb8 is not None:
            self._display_rgb(self._stretched_rgb8)

    def _overlay_mask(self, rgb8: np.ndarray) -> np.ndarray:
        """``rgb8`` with the clipped pixels tinted (a copy), or ``rgb8`` itself when not shown."""
        if not self.saturation_mask_shown:
            return rgb8
        h, w = rgb8.shape[:2]
        mask = self._saturation_mask.T            # (slit rows, lines) like the image
        if mask.shape[0] != h:
            return rgb8
        lines = self._current_shape[1] or w
        mask = mask[:, :lines]
        step = display_step(lines) if w < lines else 1
        if step > 1 and mask.shape[1]:             # one display column = ``step`` lines (as the worker)
            mask = np.logical_or.reduceat(mask, np.arange(0, mask.shape[1], step), axis=1)
        cols = min(w, mask.shape[1])
        hit = np.zeros((h, w), dtype=bool)
        hit[:, :cols] = mask[:, :cols]
        if not hit.any():
            return rgb8
        out = rgb8.copy()
        tint = np.array(SATURATION_MASK_RGB, dtype=np.float32) * SATURATION_MASK_ALPHA
        out[hit, :3] = (out[hit, :3].astype(np.float32) * (1.0 - SATURATION_MASK_ALPHA) + tint).astype(np.uint8)
        return out

    def _display_rgb(self, rgb8: np.ndarray):
        display = self._overlay_mask(rgb8)
        h, w, ch = display.shape
        fmt = QImage.Format_RGB888 if ch == 3 else QImage.Format_RGBA8888
        bytes_per_line = ch * w
        display = np.ascontiguousarray(display)
        # fromImage copies the pixels, so the QImage may borrow ``display`` (alive until then)
        pixmap = QPixmap.fromImage(QImage(display.data, w, h, bytes_per_line, fmt))
        ih, iw = self._current_shape
        self.image_label.setPixmapScaled(pixmap, (iw, ih) if iw and ih else None)

    # ── shape check (stage-speed calibration) ─────────────

    def _check_shape(self, kind: str):
        """Detect every circle / square target on the displayed image and show their scores."""
        self._clear_shape_check()
        QApplication.setOverrideCursor(Qt.WaitCursor)      # ~0.2 s, ~1 s on a 6000-frame scan
        try:
            # full resolution and unstretched (the % stretch clips small targets and biases W/H)
            source = self._direct_rgb if self._direct_rgb is not None else self._worker.full_image()
            results = None if source is None else detect_shapes(source, kind)
        finally:
            QApplication.restoreOverrideCursor()
        if source is None:
            self.shape_label.setText("No image yet")
            return
        if not results:
            self.shape_label.setText(f"No {kind} found")
            return
        self._shape_results = results
        self._shape_kind = kind
        self._shape_summary = summary = summarize_aspects(results)
        score_name = "Circularity" if kind == "circle" else "Squareness"
        self.shape_label.setToolTip(
            "1.000 = perfect shape.\n"
            "W/H > 1: target stretched along the scan axis (stage too slow).\n"
            "W/H < 1: target squeezed along the scan axis (stage too fast).\n"
            "New speed = current speed \u00d7 W/H.\n"
            "With several targets W/H is the mean over them; targets far from the\n"
            "others (orange) are left out."
        )
        self._btn_copy_shape.setEnabled(True)
        if len(results) == 1:
            result = results[0]
            self.image_label.set_shape_overlay(
                result.outline, f"{score_name} {result.score:.3f}   W/H {result.aspect:.3f}",
            )
            self.shape_label.setText(
                f"<b>{kind.capitalize()}</b><br>"
                f"{score_name}: <b>{result.score:.3f}</b><br>"
                f"W/H (scan/slit): <b>{result.aspect:.3f}</b><br>"
                f"Size: {result.width} \u00d7 {result.height} px<br>"
                f"Speed \u00d7 {result.aspect:.3f}"
            )
            return
        self.image_label.set_shape_overlays(
            [(r.outline, str(i + 1)) for i, r in enumerate(results)], flagged=summary.outliers,
        )
        scores = [r.score for i, r in enumerate(results) if i not in summary.outliers]
        text = (
            f"<b>{len(results)} {kind}s</b><br>"
            f"W/H (scan/slit): <b>{summary.aspect:.3f}</b><br>"
            f"\u00b1 {summary.std:.3f}, {summary.min:.3f} \u2013 {summary.max:.3f}<br>"
            f"{score_name}: {np.mean(scores):.3f} (min {np.min(scores):.3f})<br>"
            f"Speed \u00d7 <b>{summary.aspect:.3f}</b>"
        )
        if summary.outliers:
            text += (f"<br><span style='color:{SHAPE_OUTLIER_COLOR.name()}'>"
                     f"{len(summary.outliers)} left out (orange)</span>")
        self.shape_label.setText(text)
        self.shape_table.setRowCount(len(results))
        for i, r in enumerate(results):
            cells = (str(i + 1), f"{r.aspect:.3f}", f"{r.score:.3f}")
            for col, value in enumerate(cells):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                if i in summary.outliers:
                    item.setForeground(QBrush(SHAPE_OUTLIER_COLOR))
                self.shape_table.setItem(i, col, item)
        self.shape_table.setVisible(True)

    def _on_shape_row_selected(self):
        rows = self.shape_table.selectionModel().selectedRows() if self.shape_table.selectionModel() else []
        if not rows or not self._shape_results:
            self.image_label.select_shape_overlay(None)
            return
        i = rows[0].row()
        r = self._shape_results[i]
        name = "Circ." if self._shape_kind == "circle" else "Sq."
        self.image_label.select_shape_overlay(i, f"{i + 1}: {name} {r.score:.3f}  W/H {r.aspect:.3f}")

    def _copy_shape_results(self):
        """Copy the per-target results and the summary to the clipboard (tab separated)."""
        if not self._shape_results:
            return
        summary = self._shape_summary
        lines = ["#\tkind\tx\ty\twidth_px\theight_px\tscore\tW/H\tused"]
        for i, r in enumerate(self._shape_results):
            used = "no" if summary is not None and i in summary.outliers else "yes"
            lines.append(f"{i + 1}\t{r.kind}\t{r.center[0]:.2f}\t{r.center[1]:.2f}\t{r.width}\t{r.height}"
                         f"\t{r.score:.4f}\t{r.aspect:.4f}\t{used}")
        if summary is not None:
            lines.append(f"W/H mean of {summary.count}\t{summary.aspect:.4f}\tstd\t{summary.std:.4f}"
                         f"\tmin\t{summary.min:.4f}\tmax\t{summary.max:.4f}")
        QApplication.clipboard().setText("\n".join(lines))

    def _clear_shape_check(self):
        self.image_label.clear_shape_overlay()
        self.shape_label.setText("")
        self._shape_results = []
        self._shape_summary = None
        self._shape_kind = ""
        self.shape_table.clearSelection()
        self.shape_table.setRowCount(0)
        self.shape_table.setVisible(False)
        self._btn_copy_shape.setEnabled(False)

    # ── slots from worker ─────────────────────────────────

    def _on_rgb_ready(self, rgb: np.ndarray, ih: int, iw: int):
        self._current_shape = (ih, iw)
        if self._fit_on_next_image:
            self._fit_on_next_image = False
            self.image_label.zoom_fit()
        if rgb.dtype == np.uint8:
            # the worker's display image: stretched, at most DISPLAY_MAX_COLUMNS wide, a new
            # array every tick (safe to keep)
            self._direct_rgb = None
            self._stretched_rgb8 = rgb
            self._display_rgb(rgb)
            return
        # a full-resolution float image given directly (0..1, or 0..255): stretched here
        rgb = np.asarray(rgb, dtype=np.float32)
        self._direct_rgb = rgb if rgb.size == 0 or rgb.max() <= 1.0 else np.clip(rgb, 0, 255) / 255.0
        self._on_stretch_changed(self._stretch_slider.low, self._stretch_slider.high)

    def _on_frames_count(self, n: int):
        self.frame_label.setText(f"Frames: {n}")
        if self._bands == 0:
            self._sync_source_bands()         # the source list was empty when it was set

    def _on_spectrum_ready(self, x_data, spectrum, img_x, img_y):
        self.pixel_label.setText(f"Pixel  x={img_x}  y={img_y}")

    # ── 1-click spectrum ──────────────────────────────────

    def _on_image_clicked(self, img_x: int, img_y: int):
        # img_x/img_y already come from CenteredPixmapLabel's own
        # left-click handling (zoom/pan-aware mapping, and it only emits
        # this signal when a middle-click pan isn't in progress).
        h, w = self._current_shape
        if h == 0 or w == 0:
            return

        self._pending_click = (img_x, img_y)

        try:
            self._worker.spectrum_ready.disconnect(self._on_spectrum_for_click)
        except TypeError:
            pass
        self._worker.spectrum_ready.connect(self._on_spectrum_for_click)
        self._worker.request_spectrum(img_x, img_y)

    def _on_spectrum_for_click(self, x_data, spectrum, img_x, img_y):
        # NOTE: img_x/img_y from the signal are the coords this particular
        # spectrum was actually computed for. self._pending_click is only
        # used as a "is a click still outstanding?" guard — using it for
        # the coordinates themselves is wrong if the user clicks a second
        # point before the first result comes back (pending_click would
        # already have been overwritten with the newer click).
        if self._pending_click is None:
            return

        self._pending_click = None

        try:
            self._worker.spectrum_ready.disconnect(self._on_spectrum_for_click)
        except TypeError:
            pass

        px, py = img_x, img_y
        self._spectrum_history.append((px, py, spectrum.copy()))
        self.image_label.add_click_point(px, py)

        idx = len(self._spectrum_history)
        self.pixel_label.setText(
            f"Point {idx}: x={px}  y={py}  ({len(self._spectrum_history)} spectra)"
        )
        self._redraw_all_spectra()