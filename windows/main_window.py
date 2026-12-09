# windows/main_window.py
"""HSI System main window with macOS-style title bar.

The window is a thin application shell: it owns the MDI area, the scan window and the
menus, and it hosts the feature modules through :mod:`windows.integrations` (listed in
:mod:`windows.registry`). It implements the *host* interface those integrations use
(``config``, ``frame_exchange``, ``scan_controller``, ``open_widget``, ``grab_for``,
``show_status``, ``warn``, ``error``, ``ensure_scan_window``, ``parent_widget``).
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QMdiArea,
    QMdiSubWindow,
    QFileDialog,
    QMessageBox,
    QAction,
    QMenuBar,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
)
from PyQt5.QtGui import QPixmap, QColor, QIcon, QBrush


import qtawesome as qta

from config import load_app_config
from modules.cube_io import as_analysis_cube, envi_scan_metadata, envi_value_fields, load_envi_cube_for_viewer
from modules.ui_kit.title_bar import IOSTitleBar
from modules.ui_kit import theme
from windows.scan_window import ScanWindow
from windows.registry import default_integrations
from controllers.scan_controller import ScanController
from modules.ui_kit.resizable_subwindow import ResizableMdiSubWindow

logger = logging.getLogger(__name__)

#: Raw-count fields of a scan (part of a radiometric reference's key): the values recorded when
#: the scan started win over a camera query when the reference is made.
SCAN_BIT_KEYS = ("bit_depth", "sensor_bit_depth", "full_scale")

_STATUS_POLL_MS = 250


class MainWindow(QMainWindow):
    """The application shell (see the module docstring)."""

    def __init__(self, persist_settings: bool = False):
        """Build the shell and open the scan window.

        Args:
            persist_settings: Write camera/stage settings the user changes back to
                ``config/*.json`` for the next start. Only the application entry point
                (``main.py``) sets it, so tests and tools never overwrite the user's settings.
        """
        super().__init__()
        self.persist_settings = bool(persist_settings)

        self.setWindowFlags(Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.setWindowTitle("HSI System")
        from modules.compute_runtime import initialize_compute
        self.compute_capabilities = initialize_compute()
        self.config = load_app_config()
        QTimer.singleShot(0, self._report_config_repairs)     # once the window is up
        from modules.frame_exchange import FrameExchange
        self.frame_exchange = FrameExchange(self)
        self.frame_exchange.capture_requested.connect(self._request_snapshot)

        # Feature modules (Smile, wavelength calibration, ...): wiring lives in windows.integrations
        self.integrations = default_integrations(self)

        # ── 1. actions ───────────────────────────────────────
        self.scan_action = QAction("Scan", self)
        self.scan_action.triggered.connect(self.create_scan_window)

        self.open_envi_action = QAction("Open ENVI", self)
        self.open_envi_action.triggered.connect(self.open_envi_cube)

        self.exit_action = QAction("Exit", self)
        self.exit_action.triggered.connect(self.close)
        # Sensor pixel pitch of the open camera (entered once per camera profile)
        self.pixel_pitch_action = QAction("Camera Pixel Pitch...", self)
        self.pixel_pitch_action.setEnabled(False)            # until a camera is open
        self.pixel_pitch_action.triggered.connect(self.edit_pixel_pitch)

        # ── 2. menubar (สร้างก่อน) ────────────────────────────
        menubar = QMenuBar(self)
        menubar.setNativeMenuBar(False)
        menubar.setStyleSheet(f"""
            QMenuBar {{
                background-color: {theme.SIDEBAR};
                color: #e0e0e0;
                padding: 2px 6px;
            }}
            QMenuBar::item:selected {{
                background-color: {theme.FIELD_HOVER};
                border-radius: 4px;
            }}
            QMenu {{
                background-color: {theme.SIDEBAR};
                color: #e0e0e0;
                border: 1px solid {theme.BORDER};
            }}
            QMenu::item:selected {{
                background-color: {theme.ACCENT};
                color: white;
            }}
        """)

        file_menu = menubar.addMenu("File")
        file_menu.addAction(self.scan_action)
        file_menu.addAction(self.open_envi_action)
        file_menu.addAction(self.pixel_pitch_action)
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)

        modules_menu = menubar.addMenu("Modules")
        for integration in self.integrations:
            for label, callback in integration.menu_entries():
                action = QAction(label, self)
                action.triggered.connect(callback)
                modules_menu.addAction(action)

        # ── 4. ★ ห่อ title bar + menubar ลงใน widget เดียว ★─
        self._top_container = QWidget()
        _top_vbox = QVBoxLayout(self._top_container)
        _top_vbox.setContentsMargins(0, 0, 0, 0)
        _top_vbox.setSpacing(0)

        self.title_bar = IOSTitleBar(self, title="HSI System")
        _top_vbox.addWidget(self.title_bar)
        _top_vbox.addWidget(menubar)          # ← menubar อยู่ใต้ title bar

        self.setMenuWidget(self._top_container)  # ← เซ็ตทั้งก้อน

        # ── 5. MDI area ──────────────────────────────────────
        self.mdi = QMdiArea()

        self.mdi.setViewMode(QMdiArea.SubWindowView)  # ✅ สำคัญมาก
        self.mdi.setOption(QMdiArea.DontMaximizeSubWindowOnActivation, True)
        self.mdi.setBackground(QBrush(QColor(theme.PAGE)))

        self.setCentralWidget(self.mdi)

        # ── 6. state + timers ────────────────────────────────
        self.scan_window = None
        self.scan_subwindow = None

        self._create_status_timer()
        self.create_scan_window()

    # ── host interface for the integrations ───────────────────────

    @property
    def scan_controller(self):
        """The current ``ScanController``, or ``None`` while no scan window is open."""
        return self.scan_window.controller if self.scan_window is not None else None

    @property
    def parent_widget(self) -> QWidget:
        """Widget to use as the parent of dialogs."""
        return self

    def ensure_scan_window(self):
        """Create the scan window if needed, or bring it forward."""
        self.create_scan_window()

    def open_widget(self, widget: QWidget, title: str, size=None) -> QMdiSubWindow:
        """Show ``widget`` in an MDI sub-window.

        Args:
            widget: The widget to embed; the sub-window deletes it when closed.
            title: Sub-window title.
            size: ``(width, height)`` in pixels, or ``None`` to fill the MDI work area.
        """
        sub = QMdiSubWindow()
        sub.setWidget(widget)
        sub.setWindowTitle(title)
        sub.setAttribute(Qt.WA_DeleteOnClose)
        self.mdi.addSubWindow(sub)
        sub.show()
        if size is None:
            sub.resize(self.mdi.size().width() - 20, self.mdi.size().height() - 20)
        else:
            sub.resize(*size)
        return sub

    def grab_for(self, widget) -> None:
        """Ask the camera for one oriented frame on behalf of ``widget`` (``begin_grab``/``snapshot_failed``)."""
        try:
            widget.begin_grab(self.frame_exchange.request())
        except Exception as exc:
            widget.snapshot_failed(None, str(exc))

    def show_status(self, text: str) -> None:
        """Show a message in the status bar."""
        self.statusBar().showMessage(text)

    def warn(self, title: str, text: str) -> None:
        """Show a warning dialog."""
        QMessageBox.warning(self, title, text)

    def _report_config_repairs(self) -> None:
        """Tell the user which deleted settings files were recreated from defaults (if any)."""
        repairs = getattr(self.config, "_config_repairs", None) or []
        if repairs:
            self.warn("Configuration repaired",
                      "These settings files were missing and have been recreated:\n\n- "
                      + "\n- ".join(repairs)
                      + "\n\nCheck the settings (camera, scan, processing) before scanning.")

    def error(self, title: str, text: str) -> None:
        """Show an error dialog."""
        QMessageBox.critical(self, title, text)

    # ── status bar polling ────────────────────────────────────────

    def _create_status_timer(self):
        # Sensor temperature: a permanent widget (qtawesome icon + text) at the right of the
        # status bar, shown while the active window reports one (``status_temperature()``)
        self.temp_status = QWidget()
        temp_lay = QHBoxLayout(self.temp_status)
        temp_lay.setContentsMargins(0, 0, 6, 0)
        temp_lay.setSpacing(3)
        self.temp_status_icon = QLabel()
        self.temp_status_icon.setPixmap(
            qta.icon("fa5s.thermometer-half", color="#ef5350").pixmap(14, 14))
        self.temp_status_text = QLabel()
        temp_lay.addWidget(self.temp_status_icon)
        temp_lay.addWidget(self.temp_status_text)
        self.statusBar().addPermanentWidget(self.temp_status)
        self.temp_status.hide()

        # Line rate: an orange note while the active window's last scan lost frames or ran below
        # the camera's frame rate (``status_line_rate_warning()``)
        self.line_rate_status = QLabel()
        self.line_rate_status.setStyleSheet("color: #ffa726; font-weight: bold;")
        self.statusBar().addPermanentWidget(self.line_rate_status)
        self.line_rate_status.hide()

        # Pixel pitch: an orange chip while the open camera's profile has none (click to enter)
        from modules.camera import PixelPitchStatus
        self.pixel_pitch_status = PixelPitchStatus()
        self.statusBar().addPermanentWidget(self.pixel_pitch_status)

        self._status_timer = QTimer(self)
        self._status_timer.setInterval(_STATUS_POLL_MS)
        self._status_timer.timeout.connect(self._update_status_bar)
        self._status_timer.start()
        self.mdi.subWindowActivated.connect(
            lambda _: self._update_status_bar()
        )

    def _update_status_bar(self):
        sub = self.mdi.activeSubWindow()
        widget = sub.widget() if sub is not None else None
        temp = widget.status_temperature() if hasattr(widget, "status_temperature") else None
        if temp is not None:
            self.temp_status_text.setText(f"{temp:.1f}°C")
        self.temp_status.setVisible(temp is not None)
        scan = getattr(self, "scan_window", None)
        if scan is not None and hasattr(scan, "set_ready_issue"):
            # the camera's missing pixel pitch is a Ready to scan? item too (fix: enter it)
            missing = not self.pixel_pitch_status.isHidden()
            # remembered on the window itself: a reopened window (maybe at the same address) asks anew
            if getattr(scan, "_pitch_issue_shown", None) != missing:
                scan._pitch_issue_shown = missing
                scan.set_ready_issue("pixel_pitch", "Pixel pitch not set" if missing else "", "Set",
                                     self.edit_pixel_pitch)
        line_rate = (widget.status_line_rate_warning()
                     if hasattr(widget, "status_line_rate_warning") else "")
        self.line_rate_status.setText(line_rate)
        self.line_rate_status.setVisible(bool(line_rate))
        if sub is None:
            self.statusBar().showMessage("")
            return
        if hasattr(widget, "status_info"):
            self.statusBar().showMessage(widget.status_info())
        else:
            self.statusBar().showMessage("")

    # ── sensor pixel pitch ────────────────────────────────────────

    def _show_camera_pixel_pitch(self, controller) -> None:
        """Point the pixel-pitch chip and menu entry at the camera ``controller`` opened; the
        chip stays (also after the scan window closes) until that camera's pitch is entered."""
        from modules.contracts import sdk_pixel_pitch_um
        profile = getattr(controller, "camera_profile", None)
        try:
            sdk_pitch = sdk_pixel_pitch_um(controller.backend.info.pixel_size)
        except Exception:
            sdk_pitch = None
        self.pixel_pitch_status.set_profile(profile, sdk_pitch_um=sdk_pitch)
        self.pixel_pitch_action.setEnabled(profile is not None)

    def edit_pixel_pitch(self) -> None:
        """File > Camera Pixel Pitch: enter or change the last opened camera's pitch."""
        self.pixel_pitch_status.open_dialog()

    # ── scan window ───────────────────────────────────────────────

    def create_scan_window(self):
        if self.scan_subwindow is not None:
            try:
                self.mdi.setActiveSubWindow(self.scan_subwindow)
                self.scan_subwindow.showNormal()
                self.scan_subwindow.raise_()
                self.scan_subwindow.activateWindow()
                return
            except RuntimeError as r:
                self.scan_subwindow = None
                self.scan_window = None
                logger.error(r)

        # Re-read config/*.json so a camera changed in camera.json is used when Scan is reopened.
        if self.scan_window is None and getattr(self, "_scan_opened_once", False):
            try:
                self.config = load_app_config()
                self._report_config_repairs()
            except Exception as exc:
                logger.exception("Cannot reload configuration")
                QMessageBox.critical(self, "Configuration", f"Cannot reload config, keeping the previous one:\n{exc}")
        self._scan_opened_once = True
        logger.info("Opening scan window with camera_backend=%s", self.config.camera_backend)

        scan = ScanWindow(config=self.config)
        scan.cube_ready.connect(self._create_scan_cube_viewer)
        scan.save_result_requested.connect(self._save_scan_result)
        scan.status_card_clicked.connect(self._on_status_card_clicked)
        from windows.integrations import RadiometricIntegration
        for integration in self.integrations:
            if isinstance(integration, RadiometricIntegration):
                scan.calibration_requested.connect(
                    lambda cube, wl, integration=integration: integration.open_cube(
                        cube, wl, metadata=self._scan_export_metadata()))
                scan.radiometric_reference_requested.connect(
                    lambda cube, wl, integration=integration: integration.save_reference(
                        cube, wl, metadata=self._scan_reference_metadata()))
                scan.flatfield_profile_requested.connect(
                    lambda cube, wl, integration=integration: integration.save_flatfield(
                        cube, wl, metadata=self._scan_reference_metadata()))
                # the same metadata as a reference made of the scan: the same setting, the same key
                scan.auto_calibration_requested.connect(
                    lambda cube, wl, integration=integration: integration.auto_calibrate(
                        cube, wl, metadata=self._scan_reference_metadata()))
        try:
            scan.controller = ScanController(scan, config=self.config,
                                             persist_settings=self.persist_settings)
        except Exception as exc:
            # No camera (or it failed to open): keep the main window usable, e.g. for Open ENVI.
            logger.exception("Cannot open the camera")
            scan.close()
            scan.deleteLater()
            QMessageBox.critical(self, "Camera Error", f"Cannot open the camera:\n{exc}")
            return
        scan.controller.preview_thread.snapshot_ready.connect(scan.snapshot_ready)
        scan.snapshot_ready.connect(self.frame_exchange.publish)
        scan.snapshot_failed.connect(self.frame_exchange.reject)
        for integration in self.integrations:
            integration.attach_scan(scan.controller)
        self._show_camera_pixel_pitch(scan.controller)

        sub = ResizableMdiSubWindow()
        sub.setWidget(scan)
        sub.setWindowTitle("Scan / Live Preview")
        sub.setAttribute(Qt.WA_DeleteOnClose, True)
        sub.destroyed.connect(
            lambda: setattr(self, "scan_window", None)
            or setattr(self, "scan_subwindow", None)
        )

        self.mdi.addSubWindow(sub)
        app_icon = QApplication.instance().windowIcon()      # the NARIT / PSU icon (main.py), else red
        sub.setWindowIcon(app_icon if not app_icon.isNull() else self.make_icon("#ef5350"))
        sub.showMaximized()

        self.scan_window = scan
        self.scan_subwindow = sub

    # ── ENVI loader ───────────────────────────────────────────────

    def open_envi_cube(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open ENVI Header", "",
            "ENVI Header (*.hdr);;All Files (*)",
        )
        if not path:
            return
        try:
            cube, wavelengths = load_envi_cube_for_viewer(path)
            self.create_cube_viewer(
                cube=cube, wavelengths=wavelengths,
                title=f"ENVI Cube {Path(path).name}",
                source_path=path,
                header_values=envi_value_fields(path),
                camera_bits=envi_scan_metadata(path),     # kept by a re-export
            )
        except Exception as e:
            logger.exception("Failed to open ENVI cube: %s", e)
            QMessageBox.critical(self, "Open ENVI Failed", str(e))

    def _scan_export_metadata(self):
        """The camera's bit depth and the last scan's metadata (``ScanController.last_scan_header``:
        start time, exposure, gain, temperatures, corrections, ...) for export headers, or None."""
        if self.scan_controller is None:
            return None
        camera_bits = None
        try:
            from modules.acquisition import camera_bit_info
            camera_bits = camera_bit_info(self.scan_controller.backend)
        except Exception:
            logger.debug("Camera bit depth unavailable for the export header", exc_info=True)
        return {**(camera_bits or {}), **self.scan_controller.last_scan_header}

    def _on_status_card_clicked(self, key: str):
        """A status card of the scan window was clicked: peek at that module's profile next to the
        card; the peek's *Open ▸* opens the full view. Without anything to peek at (no Smile model:
        the card opens the Smile page) the full view opens directly."""
        controller = self.scan_controller
        window = getattr(controller, "win", None)
        card = window.status_card(key) if window is not None and hasattr(window, "status_card") else None
        try:
            data = self._profile_peek_data(key) if card is not None else None
        except Exception:
            logger.exception("Cannot build the %s peek", key)
            data = None
        if data is None:
            self._open_profile(key)
            return
        from modules.profile_peek import ProfilePeek
        peek = getattr(self, "_profile_peek", None)
        if peek is None:
            peek = self._profile_peek = ProfilePeek(self)
            peek.openRequested.connect(lambda: self._open_profile(peek.property("profile_key")))
            peek.actionRequested.connect(lambda action: self._run_peek_action(peek.property("profile_key"), action))
        peek.setProperty("profile_key", key)
        peek.set_data(data)
        peek.popup(card)

    def _profile_peek_data(self, key: str):
        """:class:`~modules.profile_peek.PeekData` for status card ``key``, or ``None`` (open directly)."""
        from windows.integrations import RadiometricIntegration
        controller = self.scan_controller
        if controller is None:
            return None
        if key == "dark":
            return self._dark_peek_data(controller)
        if key == "saturation":                  # read-only peek; Open ▸ opens the measurement window
            return controller.saturation_peek_data()
        if key == "smile":
            return controller.smile_peek_data()
        if key == "wavelength":
            from modules.profile_peek import text_peek
            card = controller.win.status_card("wavelength")
            # the tooltip starts "WAVELENGTH: <value>": the value is the peek's first line already
            heading = f"{card.title.text()}:"
            details = [line for line in (card.toolTip() or card.detail.text()).splitlines()
                       if not line.strip().startswith(heading)]
            return text_peek("Wavelength", card.value.text(), details, color=card.color_name())
        method = {"flatfield": "flatfield_peek_data", "radiometric": "reference_peek_data"}.get(key)
        for integration in self.integrations:
            if method and isinstance(integration, RadiometricIntegration):
                return getattr(integration, method)()
        return None

    @staticmethod
    def _dark_peek_data(controller):
        """The Dark peek: the loaded dark's profile, or *No dark frame* for the current setting, with
        the scan window's Capture / Reload (Cancel while capturing) and *View ▸* only with a dark."""
        import dataclasses
        from modules.profile_peek import text_peek
        window = controller.win
        actions = window.peek_actions("dark") if hasattr(window, "peek_actions") else ()
        data = controller.dark_peek_data()
        if data is None:
            panel = window.dark_panel
            capturing = panel.is_capturing() if hasattr(panel, "is_capturing") else False
            setting = window.dark_setting_text() if hasattr(window, "dark_setting_text") else ""
            data = text_peek("Dark", "Capturing…" if capturing else "No dark frame",
                             [f"for {setting}" if setting else "",
                              "" if capturing else "Cap the lens (room lights off), then Capture."],
                             color="orange" if capturing else "red", open_label="", actions=actions)
            return data
        return dataclasses.replace(data, actions=tuple(actions))

    def _run_peek_action(self, key: str, action: str):
        """A peek button other than *Open ▸* was pressed: the scan window does it."""
        window = getattr(self.scan_controller, "win", None)
        if window is not None and hasattr(window, "run_peek_action"):
            window.run_peek_action(key, action)

    def _open_profile(self, key: str):
        """Open the full profile view of status card ``key`` (what a card click did before peeks)."""
        from windows.integrations import RadiometricIntegration, SmileIntegration, WavelengthIntegration
        if key == "dark":
            if self.scan_controller is not None:
                self.scan_controller.view_dark()
            return
        if key == "saturation":
            if self.scan_controller is not None:
                self.scan_controller.open_saturation_measurement()
            return
        if key == "smile" and self.scan_controller is not None:
            # the loaded model's viewer, whose button opens the Smile page; no model: the page itself
            if self.scan_controller.view_smile(open_page=lambda: self._open_profile("smile_page")):
                return
        target, method = {"smile": (SmileIntegration, "open"), "smile_page": (SmileIntegration, "open"), "wavelength": (WavelengthIntegration, "open"),
                          "flatfield": (RadiometricIntegration, "view_flatfield"),
                          "radiometric": (RadiometricIntegration, "view_reference")}.get(key, (None, None))
        for integration in self.integrations:
            if target is not None and isinstance(integration, target):
                getattr(integration, method)()
                return

    def _scan_reference_metadata(self):
        """Metadata for a radiometric reference made of the last scan: the export-header metadata
        plus the scan-start metadata it lacks (wavelength m/c at the start, for old headers).

        The bit depth / full scale (part of the reference key) are the ones recorded when the scan
        started: ``_scan_export_metadata`` asks the camera again now, which can differ or fail
        (camera stopped or in error) and would give a key no later scan matches."""
        raw = dict(getattr(self.scan_controller, "_raw_metadata", None) or {})
        meta = dict(raw)
        meta.update(self._scan_export_metadata() or {})
        meta.update({k: raw[k] for k in SCAN_BIT_KEYS if raw.get(k) is not None})
        return meta

    def _create_scan_cube_viewer(self, cube, wavelengths=None):
        """Open a viewer for the cube just scanned, carrying the scan's metadata to its export header.

        An export from this viewer marks the scan result saved (no Save / Discard question).
        The scan's reflectance (automatic radiometric calibration) is exported without the raw-count
        fields and with the reference it was calibrated with.
        Returns the viewer, or None if it could not be opened.
        """
        metadata, title = self._scan_export_metadata(), None
        calibration = getattr(self.scan_window, "calibration_header", None)
        header = calibration(cube) if calibration is not None else None
        if header is not None:
            from modules.radiometric.auto import reflectance_export_metadata
            metadata = reflectance_export_metadata(metadata, header)
            if header.get("flatfield_profile") and not header.get("reflectance_reference"):
                title = f"Flat-fielded Viewer {cube.shape} - {header['flatfield_profile']} (counts evened)"
            else:
                title = (f"Reflectance Viewer {cube.shape} - "
                         f"{header.get('reflectance_reference_cube') or header.get('reflectance_reference')}")
        viewer = self.create_cube_viewer(cube, wavelengths, title=title, camera_bits=metadata)
        if viewer is not None:
            viewer.cube_exported.connect(
                lambda _path, cube=cube: self.scan_window is not None and self.scan_window.mark_result_saved(cube))
        return viewer

    def _save_scan_result(self, cube, wavelengths=None):
        """Save on the unsaved-scan question: open the cube with its export dialog."""
        viewer = self._create_scan_cube_viewer(cube, wavelengths)
        if viewer is not None:
            viewer.open_export_dialog()

    def create_cube_viewer(self, cube, wavelengths=None, title=None, camera_bits=None, source_path=None,
                           header_values=None):
        """Open a Cube Viewer; ``camera_bits`` (``camera_bit_info``) goes into the ENVI export header.

        ``source_path`` (the opened ENVI header) names the viewer's area spectra and its
        default spectra export file; None for a cube that has no file yet.  Returns the
        viewer, or None if it could not be opened.
        """
        from modules.cube_viewer.window import CubeViewerWindow

        # Any source (BIP/BIL/BSQ file, or a scan) -> contiguous BIP for the analysis;
        # BSQ/BIL are transposed once here (about 1 s per 640 MiB), BIP passes through.
        if not cube.flags.c_contiguous:
            self.statusBar().showMessage("Preparing cube for analysis (transposing to BIP)\u2026")
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                cube = as_analysis_cube(cube)
            finally:
                QApplication.restoreOverrideCursor()
                self.statusBar().clearMessage()

        mapper = None
        if self.scan_window is not None:
            try:
                mapper = self.scan_window.display_controls.current_mapper()
            except Exception:
                pass

        # ★ แปลง AppConfig → dict
        cfg = self.config
        if not isinstance(cfg, dict):
            cfg = {}
            for key in ('m', 'c', 'pixel_size', 'resolution',
                        'raw_inverted', 'default_bin',
                        'dark_frame_n_frames',
                        'camera_backend', 'default_gain',
                        'default_exposure_ms'):
                if hasattr(self.config, key):
                    cfg[key] = getattr(self.config, key)
        if header_values:               # the cube's own 'data ignore value' / 'data full scale'
            cfg = {**cfg, **header_values}
        if camera_bits:
            cfg = {**cfg, **camera_bits}

        try:
            viewer = CubeViewerWindow(
                cube,
                wavelengths=wavelengths,
                display_mapper=mapper,
                config=cfg,
                camera_bin=self.scan_controller.camera_bin if self.scan_controller is not None else 1,
                source_path=source_path,
            )
        except Exception as e:
            QMessageBox.critical(self, "Viewer Error", str(e))
            return None

        sub = QMdiSubWindow()
        sub.setWidget(viewer)
        sub.setWindowTitle(title or f"Cube Viewer {cube.shape}")
        sub.setAttribute(Qt.WA_DeleteOnClose)

        self.mdi.addSubWindow(sub)
        sub.resize(1000, 800)
        sub.show()
        sub.raise_()
        sub.activateWindow()
        return viewer

    def make_icon(self, color: str) -> QIcon:
        px = QPixmap(16, 16)
        px.fill(QColor(color))
        return QIcon(px)

    def _request_snapshot(self, request_id):
        if self.scan_window is None:
            self.frame_exchange.reject(request_id, "Open Scan before grabbing a frame")
        else:
            self.scan_window.request_snapshot(request_id)

    def closeEvent(self, event):
        # Ask about a running scan and an unsaved result before anything closes: a cube
        # viewer closed here could hold the only copy the user still wanted to export.
        if self.scan_window is not None and not self.scan_window.confirm_close("Closing the application"):
            event.ignore()
            return
        self.mdi.closeAllSubWindows()
        for sub in self.mdi.subWindowList():
            controller = getattr(sub.widget(), 'controller', None)
            stage = getattr(controller, 'stage', None)
            if stage is not None and stage.isRunning():
                event.ignore()
                return
        super().closeEvent(event)
