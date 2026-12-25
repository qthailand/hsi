# %%
"""HSI System application: the Qt stack, the excepthook, the theme and ``main()``.

Everything that needs Qt, sklearn, pyqtgraph or qdarktheme lives here, not in ``main.py``: the entry
point stays light (``main.py``) because a ``spawn``-ed child process re-imports the ``__main__`` module.
"""


from __future__ import annotations
import os
import sys
# Thread caps for the BLAS/OpenMP pools of THIS (GUI) process: 2 threads, as the GUI always intended. The pools
# read them once when numpy/sklearn load, so this must stay above every other import (a test reads the
# source for that). Before a cap is set, the value the process was started with is kept in
# ``HSI_ORIG_<NAME>`` (absent = it was not set) so a child process that is spawned from here does not
# inherit the GUI's cap by accident: the acquisition process decides its own (modules.acquisition.process_env).
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    if _name in os.environ and "HSI_ORIG_" + _name not in os.environ:
        os.environ["HSI_ORIG_" + _name] = os.environ[_name]
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["HSI_GUI_BLAS_CAP"] = "2"      # marks "these caps are the GUI's" (see process_env)

import sklearn
from modules.ui_kit.theme import ACCENT_DARK, PLOT_BACKGROUND, PLOT_FOREGROUND, dashboard_stylesheet
from PyQt5.QtWidgets import QApplication, QMessageBox
from PyQt5.QtGui import QColor, QIcon, QPalette
from PyQt5.QtCore import QObject, Qt, pyqtSignal
import pyqtgraph as pg
import qdarktheme
import traceback
import logging
from pathlib import Path

print(sys.getswitchinterval())


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


class _ErrorReporter(QObject):
    """Shows uncaught-exception messages in the GUI thread, whichever thread raised."""

    report = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._boxes = []        # open messages, kept referenced while shown
        # Queued even from the GUI thread: the hook may run inside a paint or another slot.
        self.report.connect(self._show, Qt.QueuedConnection)

    def _show(self, text: str):
        """Show ``text`` in a non-modal box; the event loop (and an in-RAM scan) goes on."""
        box = QMessageBox(QMessageBox.Critical, "Unexpected Error",
                          "An unexpected error occurred. The application keeps running; "
                          "save your scan data.\n\n" + text)
        box.setModal(False)
        box.finished.connect(lambda *_: self._boxes.remove(box))
        self._boxes.append(box)
        box.show()


_reporter = None


def _excepthook(exc_type, exc, tb):
    """Log an uncaught exception and report it instead of aborting the process.

    With PyQt5 >= 5.5 an exception escaping a slot calls ``qFatal`` unless
    ``sys.excepthook`` is replaced, which would lose a scan that is only in RAM.
    """
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    logger.critical("Uncaught exception", exc_info=(exc_type, exc, tb))
    if _reporter is not None:
        _reporter.report.emit("".join(traceback.format_exception_only(exc_type, exc)).strip())


def install_excepthook():
    """Route uncaught exceptions to :func:`_excepthook` (call in the GUI thread, before the event loop)."""
    global _reporter
    if _reporter is None:
        _reporter = _ErrorReporter()
    sys.excepthook = _excepthook


def _init_pyqtgraph_theme():
    """Configure pyqtgraph defaults to match the dashboard card colours.

    Must be called before any PlotWidget is constructed.
    """
    pg.setConfigOptions(
        antialias=True,
        background=PLOT_BACKGROUND,
        foreground=PLOT_FOREGROUND,
    )
    _disable_auto_si_prefix()


def _disable_auto_si_prefix():
    """Every pyqtgraph axis shows its values as they are: no SI rescaling of the ticks with an
    ``(x0.001)`` / ``(x1e+03)`` note on the label (hard to read). Idempotent."""
    if getattr(pg.AxisItem, "_hsi_no_si_prefix", False):
        return
    original_init = pg.AxisItem.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.enableAutoSIPrefix(False)

    pg.AxisItem.__init__ = __init__
    pg.AxisItem._hsi_no_si_prefix = True


APP_ICON = Path(__file__).resolve().parent / "assets" / "logo_narit_psu_square.ico"
APP_USER_MODEL_ID = "NARIT.PSU.HSISystem"


def set_taskbar_identity() -> None:
    """Windows: an AppUserModelID of its own, so the taskbar groups and shows this app with its
    icon instead of python.exe's. Before the first window; nothing elsewhere."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except Exception:                                   # an older shell: the python.exe icon stays
        pass


def apply_app_icon(app, path: Path = APP_ICON) -> bool:
    """The NARIT / PSU icon for every window and dialog (title bar, taskbar, Alt+Tab)."""
    if not Path(path).is_file():                       # a QIcon of a missing file is not null
        return False
    icon = QIcon(str(path))
    if not icon.availableSizes():
        return False
    app.setWindowIcon(icon)
    return True


def main():
    install_excepthook()
    # logs/ keeps what a crash or a hang leaves behind (this process and the acquisition process, which inherits the name)
    from modules.acquisition import deferred_log, diagnostics
    os.environ.setdefault(diagnostics.ENV, str(Path(__file__).resolve().parent / "logs"))
    diagnostics.install("gui")
    deferred_log.install()          # thread mode: the acquisition loop of this process must not wait for a log file
    from modules.compute_runtime import initialize_compute
    initialize_compute()
    _init_pyqtgraph_theme()
    from modules.acquisition.shm_backend import sweep_at_startup
    sweep_at_startup()          # shared-memory names a crashed run left in /dev/shm (Linux only)

    set_taskbar_identity()
    app = QApplication(sys.argv)
    apply_app_icon(app)
    app.setStyle("Fusion")
    app.setStyleSheet(dashboard_stylesheet(qdarktheme.load_stylesheet("dark")))
    palette = app.palette()
    # MDI title bars and other Fusion highlights
    palette.setColor(QPalette.Highlight, QColor(ACCENT_DARK))
    app.setPalette(palette)

    from windows.main_window import MainWindow

    # remember camera/stage settings for the next start
    main_win = MainWindow(persist_settings=True)
    main_win.resize(1400, 900)
    main_win.show()

    code = app.exec_()
    logger.info("event loop ended with %s; closing down", code)
    sys.exit(code)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        input("Press Enter...")
