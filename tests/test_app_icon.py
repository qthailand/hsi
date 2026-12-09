"""The NARIT / PSU square logo is the icon of every window and dialog (main.py)."""
import pytest
from PyQt5.QtWidgets import QApplication


def test_app_icon_is_the_square_logo_at_every_size(tmp_path):
    import main
    app = QApplication.instance() or QApplication([])
    before = app.windowIcon()
    try:
        assert main.APP_ICON.is_file()
        assert main.apply_app_icon(app)
        sizes = {(s.width(), s.height()) for s in app.windowIcon().availableSizes()}
        assert {(16, 16), (32, 32), (48, 48), (256, 256)} <= sizes
        assert not main.apply_app_icon(app, tmp_path / 'missing.ico')   # no file: nothing changes
        main.set_taskbar_identity()                                     # harmless when called again
    finally:
        app.setWindowIcon(before)


def test_partner_logo_sits_at_the_right_end_of_the_title_bar():
    """NARIT / PSU logo on a white chip at the right end of the title row; the title stays centred."""
    from PyQt5.QtWidgets import QWidget
    from modules.ui_kit.title_bar import IOSTitleBar, LOGO_HEIGHT
    from windows.scan_window import PARTNER_LOGO
    app = QApplication.instance() or QApplication([])
    window = QWidget()
    bar = IOSTitleBar(window, title='HSI System', logo=PARTNER_LOGO)
    bar.resize(1200, bar.sizeHint().height())
    bar.show()
    app.processEvents()
    try:
        logo = bar.logo
        assert logo is not None and logo.isVisible() and not logo.pixmap().isNull()
        pixmap = logo.pixmap()
        assert round(pixmap.height() / pixmap.devicePixelRatio()) == LOGO_HEIGHT
        right = logo.mapTo(bar, logo.rect().topRight()).x()
        assert right > bar.width() - 40                                       # at the right end
        title = bar.title_label.geometry()
        assert abs(title.center().x() - bar.width() / 2) <= 2                 # still centred
    finally:
        bar.close()


def test_title_bar_without_a_logo_file_still_builds(tmp_path):
    from PyQt5.QtWidgets import QWidget
    from modules.ui_kit.title_bar import IOSTitleBar
    app = QApplication.instance() or QApplication([])
    assert IOSTitleBar(QWidget(), logo=tmp_path / 'missing.png').logo is None
    assert IOSTitleBar(QWidget()).logo is None


def test_logo_chip_hugs_the_logo_inside_the_title_row():
    from PyQt5.QtWidgets import QWidget
    from modules.ui_kit.title_bar import IOSTitleBar, LOGO_HEIGHT
    from windows.scan_window import PARTNER_LOGO
    app = QApplication.instance() or QApplication([])
    bar = IOSTitleBar(QWidget(), logo=PARTNER_LOGO)
    bar.resize(1200, bar.sizeHint().height()); bar.show(); app.processEvents()
    try:
        chip = bar.logo.geometry()
        row = bar.logo.parentWidget().parentWidget().geometry()
        assert chip.height() <= LOGO_HEIGHT + 10 < row.height()                     # not the row's full height
        assert abs((chip.top() + chip.bottom()) / 2 - (row.height() - 1) / 2) <= 2  # centred in the row
    finally:
        bar.close()


@pytest.fixture
def scan_window():
    import config as app_config
    from windows.scan_window import ScanWindow
    global _APP                                   # kept: an unreferenced QApplication is deleted at once
    _APP = QApplication.instance() or QApplication([])
    window = ScanWindow(app_config.AppConfig())
    window.resize(1400, 900)
    window.show()
    _APP.processEvents()
    yield window
    window.close()


def test_partner_logo_is_pinned_at_the_top_right_of_the_settings_column(scan_window):
    """NARIT / PSU logo above the settings (Ready list, camera ...), right-aligned, outside the scroll."""
    from windows.scan_window import PARTNER_LOGO_HEIGHT
    logo = scan_window.partner_logo
    assert logo is not None and logo.isVisible() and not logo.pixmap().isNull()
    pixmap = logo.pixmap()
    assert round(pixmap.height() / pixmap.devicePixelRatio()) == PARTNER_LOGO_HEIGHT
    inspector, scroll = scan_window.inspector, scan_window.settings_scroll
    assert not scroll.isAncestorOf(logo)                                              # it does not scroll away
    top_left = logo.mapTo(inspector, logo.rect().topLeft())
    assert top_left.y() + logo.height() <= scroll.mapTo(inspector, scroll.rect().topLeft()).y()   # above
    assert logo.mapTo(inspector, logo.rect().topRight()).x() > inspector.width() - 30            # right end


def test_scan_subwindow_shows_the_app_icon():
    """The Scan / Live Preview sub-window's corner icon is the application's (not a red square)."""
    import main
    from windows.main_window import MainWindow
    app = QApplication.instance() or QApplication([])
    before = app.windowIcon()
    assert main.apply_app_icon(app)
    try:
        window = MainWindow()
        try:
            icon = window.scan_subwindow.windowIcon()
            assert icon.cacheKey() == app.windowIcon().cacheKey()
        finally:
            window.scan_window.confirm_close = lambda *a: True
            window.close()
    finally:
        app.setWindowIcon(before)
