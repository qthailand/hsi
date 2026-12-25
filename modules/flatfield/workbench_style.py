"""Look of the flat-field *Combine* window: one dark palette for Qt and Matplotlib.

Colours carry one meaning each, in the plots, the scan list and the buttons alike: grey-blue the
current scans, blue the new one, teal the combination, amber a warning, red missing or wrong.

Threading:
    GUI thread only.
"""
from __future__ import annotations

from functools import lru_cache

from matplotlib import font_manager
from matplotlib.text import Text
from PyQt5.QtGui import QRawFont
from PyQt5.QtWidgets import QApplication

__all__ = ["BACKGROUND", "PANEL", "BORDER", "TEXT", "MUTED", "CURRENT", "NEW", "COMBINED", "WARNING", "ERROR",
           "COUNT_COLORS", "PLOT_TITLE_SIZE", "LABEL_SIZE", "SMALL_SIZE", "style_axes", "apply_font",
           "stylesheet"]

BACKGROUND = "#191C20"
PANEL = "#23272D"
BORDER = "#353C45"
TEXT = "#E6EAF0"
MUTED = "#98A2AE"
CURRENT = "#8D99A8"
NEW = "#579DE8"
COMBINED = "#2CBBA5"
WARNING = "#E8AB38"
ERROR = "#E05C68"
#: Scans that measure a slit row: none, one, two or more.
COUNT_COLORS = (ERROR, "#4F6B73", "#2A8C7E")

PLOT_TITLE_SIZE, LABEL_SIZE, SMALL_SIZE = 10, 8.5, 8


@lru_cache(maxsize=None)
def _installed(family: str) -> bool:
    try:
        font_manager.findfont(family, fallback_to_default=False)
    except ValueError:
        return False
    return True


def apply_font(figure) -> None:
    """Every text of ``figure`` in the application's font (Matplotlib's own where it cannot find it)."""
    family = QRawFont.fromFont(QApplication.font()).familyName()     # the face Qt draws, not an alias
    if not _installed(family):
        return
    for text in figure.findobj(Text):
        text.set_fontfamily([family, "DejaVu Sans"])


def style_axes(ax, title=None, frame=True) -> None:
    """Panel background, quiet border and ticks, and the section title of one plot."""
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(0.8)
        if not frame:
            spine.set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=MUTED, labelsize=SMALL_SIZE, length=2.5, width=0.8)
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_color(MUTED)
        label.set_fontsize(LABEL_SIZE)
    if title is not None:
        ax.set_title(title, loc="left", fontsize=PLOT_TITLE_SIZE, fontweight="semibold", color=TEXT, pad=6)


def stylesheet() -> str:
    """Qt rules of the window, over the application's dark theme."""
    return f"""
    QDialog {{ background: {BACKGROUND}; }}
    QLabel {{ color: {TEXT}; background: transparent; }}
    QFrame#plotPanel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; }}
    QGroupBox {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px;
                 margin-top: 24px; padding: 8px 6px 6px 6px; font-weight: 600; }}
    QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 2px; top: 4px;
                        padding: 0; color: {TEXT}; }}
    QPushButton#primary {{ background: {COMBINED}; color: #08211D; border: 1px solid {COMBINED};
                           border-radius: 5px; min-height: 24px; padding: 6px 16px; font-weight: 700; }}
    QPushButton#primary:hover {{ background: #3FD0BA; border-color: #3FD0BA; }}
    QPushButton#primary:pressed {{ background: #24A08D; }}
    QPushButton#primary[scan="new"] {{ background: {NEW}; border-color: {NEW}; }}
    QPushButton#primary[scan="new"]:hover {{ background: #6FADEE; border-color: #6FADEE; }}
    QPushButton#primary[scan="new"]:pressed {{ background: #4585CC; }}
    QPushButton#secondary {{ background: transparent; color: {TEXT}; border: 1px solid #4A535E;
                             border-radius: 5px; min-height: 24px; padding: 6px 12px; }}
    QPushButton#secondary:hover {{ border-color: {MUTED}; background: {PANEL}; }}
    QPushButton#primary:focus, QPushButton#secondary:focus {{ outline: none; border: 2px solid {TEXT}; }}
    """
