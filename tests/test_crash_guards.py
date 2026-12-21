"""Crash and data-loss guards: export threads, the global exception hook, the unsaved-scan question.

A scan lives only in RAM until it is exported, so a process abort or a silent discard loses it.
"""
import ast
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QMessageBox

ROOT = Path(__file__).resolve().parents[1]


def _app():
    return QApplication.instance() or QApplication([])


def _pump(app, condition, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


# ── Export Datacube dialog ──────────────────────────────────────────

@pytest.fixture
def export_dialog(monkeypatch):
    import modules.cube_viewer.window as window_module
    app = _app()
    monkeypatch.setattr(window_module.QMessageBox, 'information', lambda *a: None)
    errors = []
    monkeypatch.setattr(window_module.QMessageBox, 'critical', lambda *a: errors.append(a[2]))
    cube = (np.arange(8 * 6 * 5) % 4000).astype(np.uint16).reshape(8, 6, 5)
    dialog = window_module.ExportDialog(None, cube, np.linspace(400., 800., 5), {'m': .29, 'c': 400.}, 1)
    yield app, dialog, errors
    dialog.close()
    app.processEvents()


def test_two_exports_in_a_row_do_not_abort(export_dialog, tmp_path):
    """Regression: the second export replaced the first, still running QThread -> qFatal (abort)."""
    app, dialog, errors = export_dialog
    written = []
    dialog.exported.connect(written.append)
    for name in ('first.bip', 'second.bip'):
        dialog._save_path = str(tmp_path / name)
        dialog._export()
        assert not dialog.btn_export.isEnabled()                        # Start is off while it writes
        assert _pump(app, lambda: dialog.btn_export.isEnabled())
    assert errors == []
    assert written == [str(tmp_path / 'first.bip'), str(tmp_path / 'second.bip')]
    assert all((tmp_path / name).exists() for name in ('first.bip', 'second.bip'))
    assert _pump(app, lambda: not dialog._thread.isRunning())         # the thread quit with its worker


def test_export_started_again_while_writing_is_ignored(export_dialog, tmp_path):
    app, dialog, errors = export_dialog
    dialog._save_path = str(tmp_path / 'cube.bip')
    dialog._export()
    thread = dialog._thread
    dialog._export()                                                    # e.g. the E key while busy
    assert dialog._thread is thread
    assert _pump(app, lambda: dialog.btn_export.isEnabled())
    assert errors == []


def test_closing_the_dialog_joins_the_export_thread(export_dialog, tmp_path):
    app, dialog, errors = export_dialog
    dialog._save_path = str(tmp_path / 'cube.bip')
    dialog._export()
    thread = dialog._thread
    dialog.close()
    assert not thread.isRunning() and dialog._thread is None


# ── global exception hook (main.py) ─────────────────────────────────

def test_the_thread_caps_are_set_before_numpy_loads():
    """OPENBLAS/MKL/OMP_NUM_THREADS are read when numpy/sklearn load; set later they do nothing."""
    tree = ast.parse((ROOT / 'hsi_app.py').read_text(encoding='utf-8'))
    first_heavy_import = cap_line = None
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '']
            if first_heavy_import is None and any(n.split('.')[0] not in ('os', 'sys', '__future__') for n in names):
                first_heavy_import = node.lineno
        elif isinstance(node, ast.Assign) and 'NUM_THREADS' in ast.unparse(node):
            cap_line = node.lineno
    assert cap_line is not None and first_heavy_import is not None and cap_line < first_heavy_import


@pytest.fixture
def shown_errors(monkeypatch):
    """The texts the hook would show (a QMessageBox.show() crashes on the offscreen platform)."""
    import main
    shown = []
    monkeypatch.setattr(main._ErrorReporter, '_show', lambda self, text: shown.append(text))
    monkeypatch.setattr(main, '_reporter', None)
    monkeypatch.setattr(sys, 'excepthook', sys.__excepthook__)
    return shown


def test_excepthook_is_installed_and_reports_without_raising(shown_errors):
    app = _app()                                                        # kept: the report is queued to it
    import main
    main.install_excepthook()
    assert sys.excepthook is main._excepthook
    try:
        raise ValueError('slot failed')
    except ValueError:
        sys.excepthook(*sys.exc_info())
    assert shown_errors == []                                           # shown from the event loop
    app.processEvents()
    assert shown_errors == ['ValueError: slot failed']


def test_an_exception_in_a_slot_no_longer_aborts_the_process():
    """With PyQt5 >= 5.5 an exception escaping a slot calls qFatal unless the hook is replaced."""
    script = textwrap.dedent('''
        import sys
        from PyQt5.QtCore import QTimer
        from PyQt5.QtWidgets import QApplication
        import main
        main._ErrorReporter._show = lambda self, text: print('shown:', text)   # no box offscreen
        app = QApplication([])
        main.install_excepthook()
        def slot():
            raise RuntimeError('boom in a slot')
        QTimer.singleShot(0, slot)
        QTimer.singleShot(300, app.quit)
        app.exec_()
        print('survived')
    ''')
    env = {**os.environ, 'QT_QPA_PLATFORM': 'offscreen'}
    done = subprocess.run([sys.executable, '-c', script], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert 'shown: RuntimeError: boom in a slot' in done.stdout and 'survived' in done.stdout
    assert 'boom in a slot' in done.stderr                              # the traceback is logged


# ── unsaved scan result (ScanWindow) ────────────────────────────────

@pytest.fixture
def scan_window(monkeypatch):
    import config as app_config
    import windows.scan_window as scan_window_module
    app = _app()
    answers, asked = [], []
    def warning(parent, title, text, *args):
        asked.append(text)
        return answers.pop(0)
    monkeypatch.setattr(scan_window_module.QMessageBox, 'warning', warning)
    win = scan_window_module.ScanWindow(app_config.AppConfig())
    yield win, answers, asked
    win._result_at_risk = False
    win.close()
    app.processEvents()


def test_nothing_unsaved_means_no_question(scan_window):
    win, answers, asked = scan_window
    assert win.confirm_discard_result('Starting a new scan') and asked == []


def test_cancel_save_and_discard_on_an_unsaved_cube(scan_window):
    win, answers, asked = scan_window
    cube = np.zeros((4, 3, 2), np.uint16)
    win.set_cube_ready(cube, None)
    saves = []
    win.save_result_requested.connect(lambda c, wl: saves.append(c))
    answers.extend([QMessageBox.Cancel, QMessageBox.Save, QMessageBox.Discard])
    assert not win.confirm_discard_result('Starting a new scan')
    assert '4x3x2' in asked[0] and 'Starting a new scan discards it' in asked[0]
    assert not win.confirm_discard_result('Starting a new scan') and saves == [cube]
    assert win.confirm_discard_result('Starting a new scan')
    assert win.confirm_discard_result('Starting a new scan') and len(asked) == 3   # discarded: not asked again


def test_start_lets_go_of_the_last_result(scan_window):
    """Start releases the discarded cube and raw spectrogram before the next scan is planned:
    they would otherwise stay in RAM through the whole next scan (Orin, 60 s + raw: 22 GB)."""
    import gc, weakref
    win, answers, asked = scan_window
    cube = np.zeros((4, 3, 2), np.uint16)
    raw = np.zeros((3, 4, 6), np.uint16)
    win.set_cube_ready(cube, np.arange(2.0))
    win.set_spectrogram_ready(raw, {})
    cube_ref, raw_ref = weakref.ref(cube), weakref.ref(raw)
    del cube, raw
    answers.append(QMessageBox.Discard)
    assert win.confirm_discard_result('Starting a new scan')
    win.release_result()
    gc.collect()
    assert cube_ref() is None and raw_ref() is None
    assert win.counts_cube() is None and win.spectrogram_data() is None and not win.has_unsaved_result()
    assert not win.open_cube_viewer_btn.isEnabled() and not win.open_spectrogram_btn.isEnabled()
    assert win.open_cube_viewer_btn.text() == "Open Cube Viewer"


def test_an_exported_cube_needs_no_question(scan_window):
    win, answers, asked = scan_window
    cube = np.zeros((4, 3, 2), np.uint16)
    win.set_cube_ready(cube, None)
    win.mark_result_saved(np.zeros((4, 3, 2), np.uint16))           # another cube: still at risk
    assert win.has_unsaved_result()
    win.mark_result_saved(cube)
    assert win.confirm_discard_result('Closing the application') and asked == []


def test_closing_the_scan_window_with_an_unsaved_cube_can_be_cancelled(scan_window):
    win, answers, asked = scan_window
    win.show()
    win.set_cube_ready(np.zeros((4, 3, 2), np.uint16), None)
    answers.append(QMessageBox.Cancel)
    assert not win.close() and win.isVisible() and len(asked) == 1


def _start_like_the_controller(win):
    """Stand-in for ScanController.start_scan: asks the window before replacing the result."""
    results = []
    win.viewer.start_scan_requested.connect(
        lambda: results.append(win.confirm_discard_result('Starting a new scan')))
    win.viewer.start_btn.setEnabled(True)
    return results


def test_f6_starts_and_discards_an_unsaved_cube_without_asking(scan_window):
    win, answers, asked = scan_window
    shortcut = win.discard_scan_shortcut
    assert shortcut.key().toString() == 'F6' and shortcut.context() == Qt.WidgetWithChildrenShortcut
    results = _start_like_the_controller(win)
    win.set_cube_ready(np.zeros((4, 3, 2), np.uint16), None)
    win.start_scan_discarding()
    assert results == [True] and asked == [] and not win.has_unsaved_result()


def test_after_f6_the_next_f5_asks_again(scan_window):
    win, answers, asked = scan_window
    results = _start_like_the_controller(win)
    win.set_cube_ready(np.zeros((4, 3, 2), np.uint16), None)
    win.start_scan_discarding()
    win.set_cube_ready(np.zeros((5, 3, 2), np.uint16), None)          # the next scan's result
    answers.append(QMessageBox.Cancel)
    win.viewer.start_btn.click()                                      # F5
    assert results == [True, False] and len(asked) == 1 and win.has_unsaved_result()


def test_f6_while_start_is_disabled_or_refused_keeps_the_cube_protected(scan_window):
    win, answers, asked = scan_window
    win.set_cube_ready(np.zeros((4, 3, 2), np.uint16), None)
    pressed = []
    win.viewer.start_scan_requested.connect(lambda: pressed.append(1))   # refused: never asks
    win.viewer.start_btn.setEnabled(False)
    win.start_scan_discarding()
    assert pressed == []                                              # disabled: nothing
    win.viewer.start_btn.setEnabled(True)
    win.start_scan_discarding()
    assert pressed == [1] and win.has_unsaved_result()                # a refused start discards nothing
    answers.append(QMessageBox.Cancel)
    assert not win.confirm_discard_result('Closing the application') and len(asked) == 1


# ── controller state after worker errors ────────────────────────────

def _controller(monkeypatch, state='PREVIEW'):
    """The real ScanController slots on fakes (no camera, window or stage)."""
    from types import SimpleNamespace
    from controllers.scan_controller import ScanController
    from modules.acquisition import ScanSession

    class Controller(ScanController):
        def __init__(self):
            self.session = ScanSession()

    c = Controller()
    c.state = state
    c.statuses, c.flags, c.started = [], [], []
    c.stage = None
    c._last_temp = -999.0
    c.dark_lib = SimpleNamespace(is_collecting=False)
    c.preview_thread = SimpleNamespace(set_scanning=c.flags.append, set_keep_spectrogram=lambda v: None,
                                       set_recording=lambda *a, **kw: None)
    c.win = SimpleNamespace(set_status=c.statuses.append, set_recorded_count=lambda n: None, set_line_rate=lambda info: None,
                            camera_controls=SimpleNamespace(keep_spectrogram=lambda: False))
    c._set_state = lambda v: setattr(c, 'state', v)
    monkeypatch.setattr(c, '_collect_raw_metadata', lambda: {}, raising=False)
    c._create_and_start_stage = lambda: c.started.append(True)
    c.stop_scan_manually = lambda: (c.flags.append('stopped'), setattr(c, 'state', c.PREVIEW))
    return c


def test_a_non_fatal_error_keeps_preview_and_start_scan_works(monkeypatch):
    c = _controller(monkeypatch)
    c.on_preview_error('Smile model load failed: no such file')
    assert c.state == c.PREVIEW and 'Smile model load failed' in c.statuses[-1]
    c.start_scan()
    assert c.state == c.SCANNING and c.started == [True]


def test_an_error_mid_scan_stops_the_scan(monkeypatch):
    c = _controller(monkeypatch, state='SCANNING')
    c.on_preview_error('read failed')
    assert c.flags == ['stopped'] and c.state == c.PREVIEW and 'scan stopped' in c.statuses[-1]


def test_the_worker_ending_is_fatal_unless_cleanup_stopped_it(monkeypatch):
    c = _controller(monkeypatch, state='SCANNING')
    c._closing = True
    c._on_preview_thread_finished()
    assert c.state == c.SCANNING                                       # shutting down: not an error
    c._closing = False
    c.on_preview_error('preprocessing failed')
    c._on_preview_thread_finished()
    assert c.state == c.ERROR and 'preprocessing failed' in c.statuses[-1]
    c.start_scan()
    assert c.state == c.ERROR and c.started == [] and 'reopen the Scan window' in c.statuses[-1]


def test_start_scan_waits_when_the_unsaved_result_is_kept(monkeypatch):
    c = _controller(monkeypatch)
    actions = []
    c.win.confirm_discard_result = lambda action: actions.append(action) or False
    c.start_scan()
    assert actions == ['Starting a new scan'] and c.state == c.PREVIEW and c.started == []
