"""The *Quality checks* box of the flat-field window, drawn instead of written.

A status header (can the profile be created, how many warnings) with a ring that has one arc per
check, one line per problem that has no number, and one gauge per measured check: its value, a bar,
and the limit it is held against. The full sentences of the checks are in the tooltips.

Data conventions:
    A level is ``"ok"``, ``"warn"`` or ``"error"``. Bar positions (``fill``, ``limit``, ``zone``) are
    fractions of the bar's length, 0 at the left.

Threading:
    GUI thread only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import qtawesome as qta
from PyQt5.QtCore import QEvent, QPointF, QRect, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette, QPen
from PyQt5.QtWidgets import QSizePolicy, QToolTip, QWidget

__all__ = ["Metric", "Alert", "QualityPanel", "LEVEL_COLORS", "LEVEL_ICONS"]

LEVEL_COLORS = {"ok": "#22B866", "warn": "#E8AB38", "error": "#E05C68"}
LEVEL_ICONS = {"ok": "fa5s.check", "warn": "fa5s.exclamation", "error": "fa5s.times"}

_GAP = 6
_BAR = 5


@dataclass(frozen=True)
class Metric:
    """One measured check. ``fill`` ``None`` means it could not be measured."""

    name: str
    value: str
    level: str
    fill: Optional[float] = None
    limit: Optional[float] = None                       # tick: the value the check is held against
    zone: Optional[Tuple[float, float]] = None          # shaded: the good range
    tip: str = ""


@dataclass(frozen=True)
class Alert:
    """One problem without a number: a short line, the full sentence as ``tip``."""

    level: str
    text: str
    tip: str = ""


def _alpha(color, alpha: int) -> QColor:
    c = QColor(color)
    c.setAlpha(alpha)
    return c


class QualityPanel(QWidget):
    """Header, problems and gauges; set them with :meth:`show_checks`."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.level, self.title, self.subtitle = "ok", "", ""
        self.alerts: Tuple[Alert, ...] = ()
        self.metrics: Tuple[Metric, ...] = ()
        self._tips = []                                  # (QRect, text)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    def show_checks(self, level: str, title: str, subtitle: str,
                    alerts: Sequence[Alert] = (), metrics: Sequence[Metric] = ()) -> None:
        """Replace the content; the panel takes the height it needs."""
        self.level, self.title, self.subtitle = level, title, subtitle
        self.alerts, self.metrics = tuple(alerts), tuple(metrics)
        self._fit_height()
        self.update()

    # ── geometry ────────────────────────────────────────────────────────
    def _font(self, scale: float = 1.0, bold: bool = False) -> QFont:
        font = QFont(self.font())
        if font.pointSizeF() > 0:
            font.setPointSizeF(font.pointSizeF() * scale)
        else:
            font.setPixelSize(max(1, round(font.pixelSize() * scale)))
        font.setBold(bold)
        return font

    def _line(self, scale: float = 1.0, bold: bool = False) -> int:
        """Height of a text line in that font (it follows the display's scaling)."""
        return QFontMetrics(self._font(scale, bold)).height()

    def _ring_size(self) -> int:
        return max(48, self._line(1.45, True) + self._line(1.0, True) + 8)

    def _header_height(self) -> int:
        return self._ring_size() + 12                   # ring, then the hairline under it

    def _row_height(self) -> int:
        return max(self._line(), self._line(1.3, True))

    def _metric_height(self) -> int:
        return self._row_height() + _BAR + 9

    def _alert_height(self, alert: Alert, width: int) -> int:
        room = max(width - self._row_height() - 10, 40)
        box = QFontMetrics(self._font()).boundingRect(QRect(0, 0, room, 1000), int(Qt.TextWordWrap), alert.text)
        return max(box.height(), self._row_height()) + 6

    def _fit_height(self) -> None:
        width = max(self.width(), 260)
        height = self._header_height()
        height += sum(self._alert_height(a, width) for a in self.alerts) + (_GAP if self.alerts else 0)
        height += self._metric_height() * len(self.metrics) + (_GAP if self.metrics else 0)
        if height != self.minimumHeight() or height != self.maximumHeight():
            self.setFixedHeight(height)

    def resizeEvent(self, event):
        """Re-measure the height: alert lines wrap with the width."""
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._fit_height()

    # ── drawing ─────────────────────────────────────────────────────────
    def paintEvent(self, _event):
        """Draw header, problems and gauges, and remember where each tooltip belongs."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.TextAntialiasing)
        text = self.palette().color(QPalette.WindowText)
        muted = _alpha(text, 165)
        width = self.width()
        self._tips = []
        y = self._header(painter, width, text, muted)
        if self.alerts:
            y += _GAP
            for alert in self.alerts:
                y = self._alert(painter, alert, y, width, text)
        if self.metrics:
            y += _GAP
            for metric in self.metrics:
                y = self._metric(painter, metric, y, width, text)
        painter.end()

    def _badge(self, painter, level: str, center: QPointF, radius: float) -> None:
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(LEVEL_COLORS[level]))
        painter.drawEllipse(center, radius, radius)
        side = round(radius * 1.15)
        qta.icon(LEVEL_ICONS[level], color="#ffffff").paint(
            painter, QRect(round(center.x() - side / 2), round(center.y() - side / 2), side, side))

    def _header(self, painter, width, text, muted) -> int:
        """A ring with one arc per check in its level's colour, and the verdict beside it."""
        size, color = self._ring_size(), QColor(LEVEL_COLORS[self.level])
        thick = max(4.0, size * 0.11)
        ring = QRectF(1 + thick / 2, 2 + thick / 2, size - thick, size - thick)
        levels = [a.level for a in self.alerts] + [m.level for m in self.metrics] or [self.level]
        step = 360.0 / len(levels)
        gap = 9.0 if len(levels) > 1 else 0.0
        for i, level in enumerate(levels):               # clockwise from the top, in the rows' order
            painter.setPen(QPen(QColor(LEVEL_COLORS[level]), thick, Qt.SolidLine, Qt.FlatCap))
            painter.drawArc(ring, round((90 - i * step - gap / 2) * 16), round(-(step - gap) * 16))
        side = round(size * 0.38)
        qta.icon(LEVEL_ICONS[self.level], color=color.name()).paint(
            painter, QRect(round(1 + (size - side) / 2), round(2 + (size - side) / 2), side, side))
        left, title, line = size + 14, self._line(1.45, True), self._line(1.0, True)
        top = 2 + (size - title - line) // 2
        painter.setPen(text)
        painter.setFont(self._font(1.45, bold=True))
        painter.drawText(QRect(left, top, width - left, title), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        painter.setPen(muted if self.level == "ok" else color)
        painter.setFont(self._font(bold=self.level != "ok"))
        painter.drawText(QRect(left, top + title, width - left, line), Qt.AlignLeft | Qt.AlignVCenter, self.subtitle)
        painter.setPen(QPen(_alpha(text, 34), 1))
        rule = self._header_height() - 3.5
        painter.drawLine(QPointF(0, rule), QPointF(width, rule))
        return self._header_height()

    def _alert(self, painter, alert, y, width, text) -> int:
        height, row = self._alert_height(alert, width), self._row_height()
        radius = 0.5 * row
        self._badge(painter, alert.level, QPointF(radius + 1, y + 3 + radius), radius)
        left = row + 8
        painter.setPen(text)
        painter.setFont(self._font())
        painter.drawText(QRect(left, y + 3, width - left, height - 6), int(Qt.AlignTop | Qt.TextWordWrap), alert.text)
        self._tips.append((QRect(0, y, width, height), alert.tip or alert.text))
        return y + height

    def _metric(self, painter, metric, y, width, text) -> int:
        color = QColor(LEVEL_COLORS[metric.level])
        row, radius = self._row_height(), 0.5 * self._row_height()
        left = 2 * radius + 8.0
        self._badge(painter, metric.level, QPointF(radius + 1, y + 1 + row / 2), radius)
        words = QRect(round(left), y + 1, round(width - left - 2), row)
        painter.setPen(text)
        painter.setFont(self._font())
        painter.drawText(words, Qt.AlignLeft | Qt.AlignVCenter, metric.name)
        painter.setPen(text if metric.level == "ok" else color)
        painter.setFont(self._font(1.3, bold=True))
        painter.drawText(words, Qt.AlignRight | Qt.AlignVCenter, metric.value)
        top, length = y + row + 3.0, width - left - 2.0
        track = QRectF(left, top, length, _BAR)
        painter.setPen(Qt.NoPen)
        painter.setBrush(_alpha(text, 32))
        if metric.fill is None:                                     # not measured: an empty dashed track
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(_alpha(text, 80), 1, Qt.DashLine))
        painter.drawRoundedRect(track, 2.5, 2.5)
        painter.setPen(Qt.NoPen)
        if metric.zone is not None and metric.fill is not None:
            lo, hi = metric.zone
            painter.setBrush(_alpha(LEVEL_COLORS["ok"], 70))
            painter.drawRect(QRectF(left + lo * length, top, (hi - lo) * length, _BAR))
        if metric.fill is not None and metric.fill > 0:
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(left, top, max(min(metric.fill, 1.0) * length, _BAR), _BAR), 2.5, 2.5)
        if metric.limit is not None and metric.fill is not None:
            x = left + metric.limit * length
            painter.setPen(QPen(_alpha(text, 230), 2))
            painter.drawLine(QPointF(x, top - 2), QPointF(x, top + _BAR + 2))
        self._tips.append((QRect(0, y, width, self._metric_height()), metric.tip))
        return y + self._metric_height()

    # ── tooltips ────────────────────────────────────────────────────────
    def event(self, event):
        """Show the tooltip of the card or gauge under the mouse."""
        if event.type() == QEvent.ToolTip:
            for rect, tip in self._tips:
                if tip and rect.contains(event.pos()):
                    QToolTip.showText(event.globalPos(), tip, self, rect)
                    return True
            QToolTip.hideText()
            event.ignore()
            return True
        return super().event(event)
