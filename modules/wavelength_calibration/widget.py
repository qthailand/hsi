"""Embeddable calibration panel preserving the legacy interactive workflow.

Qt widget :class:`WavelengthCalibrationWidget`: image/row selection, Savitzky-Golay
smoothing controls, peak finding, an editable (pixel, wavelength, residual) table that is
linked to the spectrum (click a peak to add or select it), Auto Calibration against a line
list, fit/residual plots, profile save/load and apply/save-as-default requests to the host. Fitting itself lives in :mod:`modules.wavelength_calibration.core`.
*Apply* hands the profile to the host, which applies it and stores it for the camera
setting (``modules.contracts.CalibrationStore``) so Smile and FWHM load it automatically.
FWHM / spectral resolution is measured by ``modules.spectral_resolution``.

Data conventions:
    Images are ``(slit rows, spectral columns)``; table pixels are spectral-column indices
    (px) at the image's hardware bin, wavelengths are nm. The hardware bin is read-only
    in the UI and always comes from the camera/host.

Threading:
    GUI thread only; the widget starts no threads of its own.

Example:
    >>> # python -m modules.wavelength_calibration     # stand-alone window
    >>> # w = WavelengthCalibrationWidget(); w.set_frame(frame, camera_bin=1)  # doctest: +SKIP
"""
import numpy as np
import cv2
import pyqtgraph as pg
import qtawesome as qta
from PyQt5.QtCore import Qt,QStringListModel,QTimer,pyqtSignal
from PyQt5.QtGui import QColor,QKeySequence
from PyQt5.QtWidgets import QAbstractItemView,QAbstractSpinBox,QCheckBox,QCompleter,QFormLayout,QFrame,QGroupBox,QLineEdit,QScrollArea,QShortcut,QSizePolicy,QSplitter,QStyledItemDelegate,QWidget,QVBoxLayout,QHBoxLayout,QPushButton,QTableWidget,QTableWidgetItem,QSpinBox,QDoubleSpinBox,QLabel,QFileDialog,QMessageBox,QHeaderView
from modules.contracts.geometry import default_reference_row
from modules.image import png_name,save_png
from .core import WavelengthCalibration,fit_wavelength,row_spectrum,detect_peaks,refine_peaks,LEGACY_HGAR,HGAR_LINES,auto_calibrate
from .line_search import load_line_list,search_calibration
from .report import write_report

#: One meaning per colour: an identified line, a peak without a wavelength, the selected point,
#: a residual more than twice the RMS.
_ASSIGNED,_UNASSIGNED,_SELECTED,_OUTLIER='#22c06b','#8a929c','#ffd54f','#e8ab38'
#: Width (px) of every plot's left axis, so their plot areas start and end at the same place.
_AXIS_WIDTH=72
#: Smallest horizontal distance (screen px) between two rotated wavelength labels.
_LABEL_PITCH=13
_PRIMARY_STYLE=("QPushButton#primary{background:#22c06b;color:#08211d;border:1px solid #22c06b;font-weight:700;}"
                "QPushButton#primary:hover{background:#3fd487;}"
                "QPushButton#primary:disabled{background:transparent;color:#6b7079;border-color:#3d4148;}")


def _icon(name,primary=False):
    """Font Awesome icon in the button's text colour."""
    return qta.icon(name,color='#08211d' if primary else _ASSIGNED,color_disabled='#6b7079')


class _WavelengthDelegate(QStyledItemDelegate):
    """Wavelength cell editor: offers the line list, the line nearest the predicted wavelength first."""

    def __init__(self,panel):
        super().__init__(panel);self._panel=panel

    def createEditor(self,parent,option,index):
        editor=QLineEdit(parent);values=list(self._panel.catalog);guess=self._panel._predicted(index.row())
        if guess is not None:
            values.sort(key=lambda v:abs(v-guess));editor.setPlaceholderText(f'≈ {guess:.1f}')
        completer=QCompleter(QStringListModel([f'{v:.3f}' for v in values],editor),editor)
        completer.setMaxVisibleItems(8);editor.setCompleter(completer)
        if guess is not None and not index.data():QTimer.singleShot(0,completer.complete)
        return editor


class WavelengthCalibrationWidget(QWidget):
    """Interactive wavelength-calibration panel (Qt widget, constructible with no arguments).

    Workflow: load or grab a spectral image, then Auto Calibrate with the lamp's line list;
    or find peaks (or click them in the spectrum), type the known wavelengths and press
    Calculate. Then save/apply the profile. Wavelengths typed on one slit row are kept
    when the row changes; they are fitted for the row they were picked on.

    Host contract (the widget never touches the host application directly):

    * Inputs (methods/slots): ``set_frame``, ``set_bin``, ``set_bin_provider``,
      ``set_host_available``, ``set_calibration_source``, ``begin_grab``, ``accept_snapshot``,
      ``snapshot_failed``, ``calibration_applied``, ``calibration_stored``.
    * Outputs (signals): ``grabRequested()``, ``applyRequested(WavelengthCalibration)``,
      ``saveDefaultRequested(WavelengthCalibration)``.

    Data conventions: images are 2-D ``(slit rows, spectral columns)``; pixel positions in the
    table are spectral-column indices (px) at the image's hardware bin; wavelengths are nm.
    The hardware-bin box is read-only: the bin always comes from the camera
    (``set_frame``, ``set_bin`` or the bin provider), never from the user.

    Threading: all methods must be called on the GUI thread; the widget starts no threads.
    """
    grabRequested=pyqtSignal()
    applyRequested=pyqtSignal(object)
    saveDefaultRequested=pyqtSignal(object)
    #: (lines, name) of the last line list loaded in this session, so a reopened window has it.
    _remembered_list=None

    def __init__(self,parent=None):
        """Build the controls and plots.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.frame=None;self.profile=None;self._grab_request_id=None;self._loading=False
        self._points_row=None;self._labels=[];self._fit_labels=[]   # (pixel, TextItem)
        self._outliers=set()
        self.setStyleSheet(_PRIMARY_STYLE)
        self._markers_timer=QTimer(self);self._markers_timer.setSingleShot(True);self._markers_timer.timeout.connect(self._refresh_markers)
        layout=QHBoxLayout(self);centre=QWidget();plots=QVBoxLayout(centre);plots.setContentsMargins(0,0,0,0)
        self._scroll,self._panel,controls=self._column()
        self._side_scroll,self._side_panel,side=self._column()
        # controls | plots | points: both separators drag, and either side column can be folded away
        self._splitter=QSplitter(Qt.Horizontal);self._splitter.setHandleWidth(6);layout.addWidget(self._splitter)
        for part in (self._scroll,centre,self._side_scroll):self._splitter.addWidget(part)
        self._splitter.setStretchFactor(1,1);self._splitter.setCollapsible(1,False);self._columns_sized=False
        self.status=QLabel('Grab from Scan or load an image');self.status.setWordWrap(True);self.status.setMinimumHeight(48)
        self.status.setAlignment(Qt.AlignTop|Qt.AlignLeft);self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)

        # ── 1. Image ────────────────────────────────────────────
        box,form=self._group(controls,'1 · Image')
        row=QHBoxLayout();form.addRow(row)
        self.btn_grab=self._button(row,'Grab',lambda:self.grabRequested.emit(),'fa5s.camera',tip='Grab a frame from the Scan Controller');self.btn_grab.setEnabled(False)
        self._button(row,'Load',self.load_image,'fa5s.folder-open',tip='Load a lamp image (.png, .tif, .npy)')
        self.btn_export_png=self._button(row,'',self.export_png,'fa5s.file-image',tip='Export PNG: the current image (as grabbed), 8/16-bit, values unscaled');self.btn_export_png.setEnabled(False)
        self.row=QSpinBox();self.row.valueChanged.connect(self.update_spectrum);self.row.setToolTip('Slit row whose spectrum is analysed (default: the Smile reference row)')
        self.bin=QSpinBox();self.bin.setRange(1,64);self.bin.valueChanged.connect(self.invalidate)
        self.bin.setReadOnly(True);self.bin.setButtonSymbols(QAbstractSpinBox.NoButtons);self.bin.setFocusPolicy(Qt.NoFocus)
        self.bin.setToolTip('Hardware bin reported by the Scan Controller for this image (not editable)')
        self._pair(form,('Row',self.row),('Bin',self.bin))
        self.lbl_setting=QLabel('Camera setting: —');self.lbl_setting.setWordWrap(True);form.addRow(self.lbl_setting)
        self.lbl_stored=QLabel('');self.lbl_stored.setWordWrap(True);form.addRow(self.lbl_stored)

        # ── 2. Peaks (and the smoothing they are found on) ──────
        box,form=self._group(controls,'2 · Peaks')
        self.smooth=QCheckBox('Savitzky–Golay smoothing');self.smooth.setChecked(True);self.smooth.toggled.connect(self.refresh_smoothing);form.addRow(self.smooth)
        self.sg_window=QSpinBox();self.sg_window.setRange(3,201);self.sg_window.setSingleStep(2);self.sg_window.setValue(7);self.sg_window.setToolTip('Window length in pixels (odd)');self.sg_window.valueChanged.connect(self.refresh_smoothing)
        self.sg_order=QSpinBox();self.sg_order.setRange(1,9);self.sg_order.setValue(2);self.sg_order.setToolTip('Polynomial order (must be smaller than the window)');self.sg_order.valueChanged.connect(self.refresh_smoothing)
        self._pair(form,('Window',self.sg_window),('Order',self.sg_order))
        self.height=QDoubleSpinBox();self.height.setRange(0,100);self.height.setValue(5);self.height.setSuffix(' %');self.height.setToolTip('Ignore peaks lower than this fraction of the strongest one')
        self.distance=QSpinBox();self.distance.setRange(1,10000);self.distance.setValue(5);self.distance.setSuffix(' px');self.distance.setToolTip('Minimum distance between two peaks')
        self._pair(form,('Height',self.height),('Spacing',self.distance))
        row=QHBoxLayout();form.addRow(row)
        self._button(row,'Find peaks',self.find_peaks,'fa5s.search',tip='List every peak of this row in the table')

        # ── 3. Calibrate ────────────────────────────────────────
        box,form=self._group(controls,'3 · Calibrate')
        remembered=type(self)._remembered_list
        self.catalog,self.catalog_name=remembered if remembered else (HGAR_LINES,'Hg-Ar (built-in)')
        self.catalog_label=QLabel();self.catalog_label.setWordWrap(True);self._show_catalog()
        line=QHBoxLayout();line.addWidget(self.catalog_label,1)
        self._button(line,'',self.load_line_list,'fa5s.list-ul',tip='Load a line list: reference wavelengths (nm) from a text file, one per line')
        form.addRow(line)
        self.tolerance_px=QDoubleSpinBox();self.tolerance_px.setRange(.2,10);self.tolerance_px.setDecimals(1);self.tolerance_px.setValue(2.0);self.tolerance_px.setSingleStep(.5);self.tolerance_px.setSuffix(' px')
        self.tolerance_px.setToolTip('Without entered wavelengths: how close (in pixels) a peak must fall to a listed line')
        self.tolerance=QDoubleSpinBox();self.tolerance.setRange(.05,20);self.tolerance.setDecimals(2);self.tolerance.setValue(1.0);self.tolerance.setSingleStep(.1);self.tolerance.setSuffix(' nm')
        self.tolerance.setToolTip('With 3+ entered wavelengths: a peak is matched to a listed line only if the line is this close to the predicted wavelength')
        self._pair(form,('Search',self.tolerance_px),('Match',self.tolerance))
        row=QHBoxLayout();form.addRow(row)
        self.btn_auto=self._button(row,'Auto calibrate',self.auto_calibrate,'fa5s.magic',primary=True,
                                   tip='Identify the lamp lines of the line list and fit. No wavelengths needed; 3 or more entered ones are kept as anchors');self.btn_auto.setEnabled(False)
        row=QHBoxLayout();form.addRow(row)
        self._button(row,'Calculate',self.calculate,'fa5s.calculator',tip='Fit the wavelengths entered in the table')
        self._button(row,'Hg-Ar preset',self.preset,'fa5s.list-ol',tip='Fill wavelengths of a Mercury-Argon lamp by position (verify every line)')
        controls.addWidget(self.status);controls.addStretch(1)

        # ── 4. Points ───────────────────────────────────────────
        box=QGroupBox('4 · Points');inner=QVBoxLayout(box)
        self.table=QTableWidget(0,3);self.table.setHorizontalHeaderLabels(['Pixel','Wavelength (nm)','Residual (nm)']);self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeToContents)
        self.table.verticalHeader().setDefaultSectionSize(22);self.table.setMinimumHeight(170);self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setItemDelegateForColumn(1,_WavelengthDelegate(self))
        self.table.itemChanged.connect(self.invalidate)
        QShortcut(QKeySequence.Delete,self.table,self.remove_points,context=Qt.WidgetShortcut)
        inner.addWidget(self.table,1)
        row=QHBoxLayout();inner.addLayout(row)
        hint=QLabel('Click a peak to add or select');hint.setStyleSheet('color:#8a929c;');row.addWidget(hint,1)
        self._button(row,'',self.add_point,'fa5s.plus',tip='Add an empty point')
        self._button(row,'',self.remove_points,'fa5s.trash-alt',tip='Remove the selected points (Delete)')
        side.addWidget(box,1)

        # ── 5. Result and use ───────────────────────────────────
        box=QGroupBox('5 · Result');inner=QVBoxLayout(box)
        self.lbl_rms=QLabel();self.lbl_rms.setStyleSheet('font-size:24px;font-weight:600;');inner.addWidget(self.lbl_rms)
        self.lbl_fit=QLabel();self.lbl_fit.setWordWrap(True);self.lbl_fit.setTextInteractionFlags(Qt.TextSelectableByMouse);inner.addWidget(self.lbl_fit)
        row=QHBoxLayout();inner.addLayout(row)
        self.apply=self._button(row,'Apply && save',self.apply_profile,'fa5s.check',primary=True,
                                tip='Apply to the live HSI session and store it for this camera setting (camera, bin, orientation, size); Smile and FWHM load it automatically');self.apply.setEnabled(False)
        self.save_default=self._button(row,'Default',self.save_as_default,'fa5s.thumbtack',tip='Save as Default: also use it at start-up');self.save_default.setEnabled(False)
        row=QHBoxLayout();inner.addLayout(row)
        self._button(row,'Save',self.save_profile,'fa5s.save',tip='Save profile (.json)')
        self._button(row,'Load',self.load_profile,'fa5s.folder-open',tip='Load profile (.json)')
        self._button(row,'Report',self.export_report,'fa5s.file-export',tip='Export report: fit, points with residuals and the spectrum, tab-separated text')
        side.addWidget(box)
        self._show_result()

        # ── plots ───────────────────────────────────────────────
        self.image_plot=pg.PlotWidget();self.image=pg.ImageItem(axisOrder='row-major');self.image_plot.addItem(self.image)
        self.image_plot.invertY(True)   # row 0 at the top, as in Smile Analysis (matplotlib imshow)
        self.line=pg.InfiniteLine(pos=0,angle=0,movable=True);self.image_plot.addItem(self.line);self.line.sigPositionChanged.connect(lambda:self.row.setValue(int(round(self.line.value()))))
        self.spectrum_plot=pg.PlotWidget();self.spectrum_plot.setLabel('bottom','Pixel');self.spectrum_plot.setLabel('left','Intensity');self.curve=self.spectrum_plot.plot()
        self.peaks=pg.ScatterPlotItem();self.spectrum_plot.addItem(self.peaks)
        self.spectrum_plot.scene().sigMouseClicked.connect(self._on_spectrum_clicked)
        view=self.spectrum_plot.getPlotItem().getViewBox()
        view.sigXRangeChanged.connect(self._declutter);view.sigResized.connect(self._declutter)
        self.fit_plot=pg.PlotWidget();self.fit_plot.setLabel('bottom','Pixel');self.fit_plot.setLabel('left','Wavelength',units='nm')
        self.residual_plot=pg.PlotWidget();self.residual_plot.setLabel('bottom','Pixel');self.residual_plot.setLabel('left','Residual',units='nm')
        cursor=pg.mkPen(_SELECTED,width=1,style=Qt.DashLine)
        self._image_cursor=pg.InfiniteLine(angle=90,pen=cursor);self._spectrum_cursor=pg.InfiniteLine(angle=90,pen=cursor);self._residual_cursor=pg.InfiniteLine(angle=90,pen=cursor)
        self._fit_cursor=pg.InfiniteLine(angle=90,pen=cursor)
        for plot,item in ((self.image_plot,self._image_cursor),(self.spectrum_plot,self._spectrum_cursor),(self.residual_plot,self._residual_cursor),(self.fit_plot,self._fit_cursor)):
            plot.addItem(item,ignoreBounds=True);item.setVisible(False)
        # The four plots are one column on one pixel axis: equal left margins, x ranges linked to the
        # spectrum's, so a line is at the same horizontal position in all of them.
        for plot,stretch in ((self.image_plot,3),(self.spectrum_plot,6),(self.fit_plot,4),(self.residual_plot,3)):
            plots.addWidget(plot,stretch);plot.setMinimumHeight(110);plot.getAxis('left').setWidth(_AXIS_WIDTH)
            if plot is not self.spectrum_plot:plot.setXLink(self.spectrum_plot)
        for plot in (self.image_plot,self.fit_plot):plot.getAxis('bottom').setStyle(showValues=False)
        for plot in (self.spectrum_plot,self.fit_plot):plot.showLabel('bottom',False)
        self.image_plot.setLabel('left','Row')
        self.residual_plot.getAxis('bottom').setHeight(44)   # room for the one 'Pixel' label
        for plot in [self.fit_plot,self.residual_plot]:   # always plain nm (no 'knm'/'mnm' SI prefixes)
            for side_name in ('left','bottom'):plot.getAxis(side_name).enableAutoSIPrefix(False)
        model=self.table.model()
        for signal in (self.table.itemChanged,model.rowsInserted,model.rowsRemoved,model.modelReset,self.table.itemSelectionChanged):
            signal.connect(self._schedule_markers)
        for signal in (self.table.itemChanged,model.rowsInserted,model.rowsRemoved,model.modelReset):signal.connect(self._update_auto_state)
        self._host=False;self._bin_provider=None;self._store=None;self._setting_provider=None;self.setting=None

    def _column(self):
        """A fixed-width scrolling column of controls; returns ``(scroll_area, panel, layout)``."""
        panel=QWidget();column=QVBoxLayout(panel);column.setContentsMargins(0,0,6,0);column.setSpacing(8)
        scroll=QScrollArea();scroll.setWidget(panel);scroll.setWidgetResizable(True);scroll.setFrameShape(QFrame.NoFrame)
        scroll.setSizePolicy(QSizePolicy.Preferred,QSizePolicy.Expanding);scroll.setMinimumWidth(180)
        return scroll,panel,column

    def _group(self,parent_layout,title):
        """Add a titled group box with a ``QFormLayout`` to ``parent_layout``; returns ``(box, form)``."""
        box=QGroupBox(title);form=QFormLayout(box);form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignLeft);form.setVerticalSpacing(6);parent_layout.addWidget(box);return box,form

    def _pair(self,form,left,right):
        """Add one form row holding two ``(label, widget)`` pairs side by side."""
        line=QHBoxLayout();line.setSpacing(6)
        for label,widget in (left,right):
            line.addWidget(QLabel(label));line.addWidget(widget,1)
        form.addRow(line)

    def showEvent(self,event):
        """Start the side columns at the width of their contents (font dependent), the first time only."""
        super().showEvent(event)
        if self._columns_sized:return
        self._columns_sized=True;bar=self._scroll.verticalScrollBar().sizeHint().width()+8
        left=max(290,self._panel.minimumSizeHint().width()+bar);right=max(340,self._side_panel.minimumSizeHint().width()+bar)
        self._splitter.setSizes([left,max(1,self.width()-left-right),right])

    def _button(self,layout,text,callback,icon,tip='',primary=False):
        """Create a ``QPushButton`` with a Font Awesome ``icon``, connect it and add it to ``layout``."""
        button=QPushButton(_icon(icon,primary),text);button.clicked.connect(lambda _checked=False:callback())
        if tip:button.setToolTip(tip)
        if primary:button.setObjectName('primary')
        if text:layout.addWidget(button)
        else:button.setFixedWidth(34);layout.addWidget(button)
        return button

    def set_bin_provider(self,provider):
        """Callable returning the camera's current hardware bin (or None); used for images loaded from disk."""
        self._bin_provider=provider

    def set_calibration_source(self,store,setting_provider):
        """Where calibrations are stored per camera setting, and how to get the camera's current setting.

        Args:
            store: ``modules.contracts.CalibrationStore`` (or None).
            setting_provider: Callable returning the current ``modules.contracts.CameraSetting`` or None.
        """
        self._store=store;self._setting_provider=setting_provider

    def _frame_setting(self,shape,camera_bin):
        """Camera setting of an image of ``shape`` taken at ``camera_bin`` (None without a provider)."""
        try:setting=self._setting_provider() if self._setting_provider else None
        except Exception:setting=None
        return setting.with_frame(shape,camera_bin) if setting is not None else None

    def _show_setting(self):
        """Show the image's camera setting and what is already stored for it."""
        s=self.setting
        if s is None:
            self.lbl_setting.setText('Camera setting: unknown (no camera connected)');self.lbl_stored.setText('');return
        self.lbl_setting.setText('Camera setting: '+s.label())
        if self._store is None:self.lbl_stored.setText('');return
        try:
            stored=self._store.load_wavelength(s)
            if stored is None:text='Stored for this setting: none yet'
            elif not stored.ok:text='Stored file does not match: '+'; '.join(stored.problems)
            else:
                import time
                p=stored.profile;text=(f'Stored for this setting: {stored.path.name} ({time.strftime("%Y-%m-%d %H:%M",time.localtime(stored.saved_at))}, '
                                       f'{len(p.pixels)} lines, RMS {p.rms_nm:.3g} nm) — Apply replaces it')
        except Exception as exc:text=f'Stored file unreadable: {exc}'
        self.lbl_stored.setText(text)

    def calibration_stored(self,profile,path,label):
        """Host callback: ``profile`` was applied and stored at ``path`` for setting ``label``."""
        if profile is self.profile:
            self.status.setText(self.status.text()+f'\nApplied and saved for {label}: {path}')
        self._show_setting()

    def set_bin(self,value):
        """Programmatic bin update (the user cannot edit it)."""
        self.bin.setValue(int(value))

    def set_host_available(self,value):
        """Tell the widget whether a host can serve snapshots and accept profiles.

        Enables "Grab from Scan" and (after a calculation) "Apply to HSI"/"Save as Default".

        Args:
            value: True when the host is connected.
        """
        self._host=bool(value);self.btn_grab.setEnabled(self._host)

    def invalidate(self,*args):
        """Discard the current fit (unless loading) and disable Apply / Save as Default.

        Connected to every edit of the point table or bin; extra signal arguments are ignored.
        """
        if not self._loading:
            had_fit=self.profile is not None
            self.profile=None;self.apply.setEnabled(False);self.save_default.setEnabled(False)
            self._clear_fit(had_fit)

    def _clear_fit(self,announce=True):
        """Empty the fit and residual plots so they never show a fit that is no longer current.

        Args:
            announce: Also replace the fit summary in the status line (only when a fit was shown).
        """
        self._clear_fit_plot();self._clear_residuals();self._show_result()
        if announce:self.status.setText('Fit cleared: edit the points, then Calculate')

    def set_frame(self,frame,camera_bin=1,setting=None):
        """Show a spectral image and reset the point table.

        The spectrum row is set to the shared reference row
        (``modules.contracts.geometry.default_reference_row``, clamped at 0) so that it
        matches Smile Analysis.

        Args:
            frame: 2-D array ``(slit rows, spectral columns)``; converted with ``np.asarray``
                (no copy for an ndarray).
            camera_bin: Hardware bin of the image (>= 1).
            setting: Its ``CameraSetting``; by default taken from the setting provider (if any).

        Raises:
            ValueError: ``frame`` is not 2-D.
        """
        a=np.asarray(frame)
        if a.ndim!=2:raise ValueError('Image must be 2-D')
        self.table.setRowCount(0);self._points_row=None   # points of the previous image are not carried over
        self.frame=a;self.btn_export_png.setEnabled(a.dtype in (np.uint8,np.uint16));self.bin.setValue(camera_bin);self.row.setMaximum(a.shape[0]-1);self.line.setBounds([0,a.shape[0]-1]);self.image.setImage(a,autoLevels=True);self.image.setPos(-.5,-.5)
        self.spectrum_plot.setLimits(xMin=-.5,xMax=a.shape[1]-.5);self.image_plot.setYRange(-.5,a.shape[0]-.5,padding=.06)
        self.row.setValue(max(0,default_reference_row(a.shape[0])))   # same rule as Smile Analysis, so the rows match
        self.setting=setting if setting is not None else self._frame_setting(a.shape,camera_bin);self._show_setting()
        self.update_spectrum()

    def update_spectrum(self,*args):
        """Recompute and draw the spectrum of the selected row and discard the current fit.

        Points with a wavelength are the operator's work and stay; bare peaks are cleared.
        """
        if self.frame is None:return
        keep=bool(self._table_points())
        self.invalidate()
        if not keep:self.table.setRowCount(0);self._points_row=None
        self.line.setValue(self.row.value())
        self.spectrum=self._spectrum();self._show_spectrum()
        if keep and self._points_row not in (None,self.row.value()):
            self.status.setText(f'Points were picked on row {self._points_row}: return to it, or Find peaks to start on row {self.row.value()}')

    def _show_spectrum(self):
        """Draw ``self.spectrum`` with headroom for the wavelength labels above the peaks."""
        self.curve.setData(self.spectrum)
        low,high=float(np.min(self.spectrum)),float(np.max(self.spectrum));span=(high-low) or 1.0
        self.spectrum_plot.setXRange(-.5,len(self.spectrum)-.5,padding=0);self.spectrum_plot.setYRange(low-.04*span,high+.4*span,padding=0)
        self._schedule_markers()

    def _cell(self,row,column):
        """Number in a table cell, or ``None``."""
        item=self.table.item(row,column)
        try:return float(item.text())
        except (AttributeError,ValueError):return None

    def _schedule_markers(self,*args):
        """Redraw the markers once, after the current round of table changes."""
        self._markers_timer.start(0)

    def _refresh_markers(self):
        """Mark every table point on the spectrum: labelled when it has a wavelength, highlighted when selected."""
        for _,label in self._labels:self.spectrum_plot.removeItem(label)
        self._labels=[];spots=[];cursor=None
        if self.frame is not None:
            selected={i.row() for i in self.table.selectedIndexes()}
            for row in range(self.table.rowCount()):
                x=self._cell(row,0)
                if x is None:continue
                height=float(self.spectrum[int(np.clip(round(x),0,len(self.spectrum)-1))])
                wavelength=self._cell(row,1);chosen=row in selected
                colour=_SELECTED if chosen else (_UNASSIGNED if wavelength is None else _ASSIGNED)
                spots.append({'pos':(x,height),'size':13 if chosen else (8 if wavelength is None else 9),
                              'brush':pg.mkBrush(None) if wavelength is None else pg.mkBrush(colour),'pen':pg.mkPen(colour,width=2 if chosen else 1)})
                if wavelength is not None:
                    label=pg.TextItem(f'{wavelength:.1f}',color=colour,anchor=(-.3 if chosen else -.18,.5),angle=90)
                    label.setPos(x,height);self.spectrum_plot.addItem(label,ignoreBounds=True);self._labels.append((x,label))
                if chosen and cursor is None:cursor=x
        self.peaks.setData(spots)
        for item in self._cursors():
            item.setVisible(cursor is not None)
            if cursor is not None:item.setValue(cursor)
        self._declutter()

    def _cursors(self):
        """The selected point's vertical line in each of the four plots."""
        return (self._image_cursor,self._spectrum_cursor,self._fit_cursor,self._residual_cursor)

    def _clear_fit_plot(self):
        self.fit_plot.clear();self._fit_labels=[];self._outliers=set();self.fit_plot.addItem(self._fit_cursor,ignoreBounds=True)

    def _mark_fit_points(self,x,y,residual,rms):
        """In the fit plot, a dashed line at every point the fit used, labelled with its wavelength."""
        span=float(np.ptp(y)) or 1.0;top=float(np.max(y))+.7*span
        self.fit_plot.setYRange(float(np.min(y))-.08*span,top,padding=0)
        for pixel,wavelength,error in zip(x,y,residual):
            colour=QColor(_OUTLIER if abs(error)>2*rms>0 else _ASSIGNED);faded=QColor(colour);faded.setAlpha(150)
            self.fit_plot.addItem(pg.InfiniteLine(pos=float(pixel),angle=90,pen=pg.mkPen(faded,width=1,style=Qt.DashLine)),ignoreBounds=True)
            label=pg.TextItem(f'{wavelength:.1f}',color=colour,anchor=(1,.5),angle=90)
            label.setPos(float(pixel),top);self.fit_plot.addItem(label,ignoreBounds=True)
            self._fit_labels.append((float(pixel),label))
            if abs(error)>2*rms>0:self._outliers.add(round(float(pixel),2))
        self._declutter()

    def _declutter(self,*args):
        """Hide wavelength labels that would print over each other; zooming in brings them back.

        Placed first: the selected point, outliers, then the taller peaks, so the spectrum and the
        fit plot label the same lines. The lines and dots themselves stay.
        """
        box=self.spectrum_plot.getPlotItem().getViewBox();scale=box.viewPixelSize()[0]
        if not scale>0:return
        chosen=self._spectrum_cursor.value() if self._spectrum_cursor.isVisible() else None
        def priority(entry):
            x=entry[0];index=int(np.clip(round(x),0,len(self.spectrum)-1))
            return (chosen is None or abs(x-chosen)>.01,round(x,2) not in self._outliers,-float(self.spectrum[index]))
        for labels in (self._labels,self._fit_labels):
            shown=[]
            for x,label in sorted(labels,key=priority):
                free=all(abs(x-other)/scale>=_LABEL_PITCH for other in shown)
                label.setVisible(free)
                if free:shown.append(x)

    def _on_spectrum_clicked(self,event):
        """Left click in the spectrum's view box: :meth:`click_at` its x coordinate."""
        if self.frame is None or event.button()!=Qt.LeftButton or event.double():return
        box=self.spectrum_plot.getPlotItem().getViewBox()
        if not box.sceneBoundingRect().contains(event.scenePos()):return
        self.click_at(box.mapSceneToView(event.scenePos()).x(),tolerance=8*box.viewPixelSize()[0])

    def click_at(self,x,tolerance=4.0):
        """Select the point within ``tolerance`` px of ``x``, else add one on the nearest maximum and edit its wavelength."""
        if self.frame is None:return
        near=[(abs(px-x),row) for row in range(self.table.rowCount()) for px in [self._cell(row,0)] if px is not None]
        if near and min(near)[0]<=tolerance:return self.table.selectRow(min(near)[1])
        if self._points_row not in (None,self.row.value()) and self._table_points():
            return self.status.setText(f'Points were picked on row {self._points_row}: return to it to add more')
        centre=int(np.clip(round(x),0,len(self.spectrum)-1));low=max(0,centre-5)
        peak=low+int(np.argmax(self.spectrum[low:centre+6]));pixel=float(refine_peaks(self.spectrum,[peak])[0])
        for row in range(self.table.rowCount()):
            other=self._cell(row,0)
            if other is not None and abs(other-pixel)<1:return self.table.selectRow(row)
        row=sum(1 for r in range(self.table.rowCount()) if (self._cell(r,0) or 0)<pixel)
        self._points_row=self.row.value()
        self.table.insertRow(row);self.table.setItem(row,0,QTableWidgetItem(f'{pixel:.3f}'));self.table.setItem(row,1,QTableWidgetItem(''))
        self.table.selectRow(row);self.table.scrollToItem(self.table.item(row,0))
        self.table.editItem(self.table.item(row,1))

    def _predicted(self,row):
        """Wavelength expected for the pixel of ``row`` from the other identified points, or ``None``."""
        x=self._cell(row,0)
        if x is None:return None
        if self.profile is not None:return self.profile.m*x+self.profile.c
        points=[(self._cell(r,0),self._cell(r,1)) for r in range(self.table.rowCount()) if r!=row]
        points=[(a,b) for a,b in points if a is not None and b is not None]
        if len({a for a,_ in points})<2:return None
        m,c=np.polyfit([a for a,_ in points],[b for _,b in points],1)
        return float(m*x+c)

    def _clear_residuals(self):
        """Empty the residual plot and column (they belong to a fit that is no longer current)."""
        for item in self.residual_plot.listDataItems():self.residual_plot.removeItem(item)
        for item in list(self.residual_plot.getPlotItem().items):
            if isinstance(item,pg.InfiniteLine) and item is not self._residual_cursor:self.residual_plot.removeItem(item)
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):self.table.takeItem(row,2)
        self.table.blockSignals(False)

    def _show_residuals(self):
        """Fill the residual column from ``self.profile``; more than twice the RMS is coloured."""
        p=self.profile;self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            x,y=self._cell(row,0),self._cell(row,1)
            if x is None or y is None:self.table.takeItem(row,2);continue
            value=y-(p.m*x+p.c);item=QTableWidgetItem(f'{value:+.3f}');item.setFlags(Qt.ItemIsEnabled|Qt.ItemIsSelectable)
            if abs(value)>2*p.rms_nm>0:item.setForeground(QColor(_OUTLIER))
            self.table.setItem(row,2,item)
        self.table.blockSignals(False)

    def _show_result(self):
        """Result card: RMS large, the fitted line below; dashes without a fit."""
        p=self.profile
        if p is None:self.lbl_rms.setText('RMS —');self.lbl_fit.setText('No fit yet');return
        self.lbl_rms.setText(f'RMS {p.rms_nm:.3f} nm')
        self.lbl_fit.setText(f'λ = {p.m:.8g} × pixel + {p.c:.8g} nm\n{len(p.pixels)} points · R² {p.r2:.8g} · base m {p.base_m:.8g} (bin {p.camera_bin})')

    def _spectrum(self):
        """Spectrum of the selected row using the current smoothing controls (see ``row_spectrum``)."""
        return row_spectrum(self.frame,self.row.value(),self.sg_window.value(),self.sg_order.value(),self.smooth.isChecked())

    def refresh_smoothing(self,*args):
        """Re-draw the spectrum with the current smoothing; entered points stay valid."""
        enabled=self.smooth.isChecked();self.sg_window.setEnabled(enabled);self.sg_order.setEnabled(enabled)
        if enabled and self.sg_window.value()%2==0:
            self.sg_window.setValue(self.sg_window.value()+1);return   # re-enters with an odd window
        if self.frame is None:return
        self.spectrum=self._spectrum();self._show_spectrum()

    def load_image(self):
        """Ask for a ``.png``/``.tif``/``.tiff``/``.npy`` file and show it.

        The hardware bin is taken from the bin provider (see ``set_bin_provider``) when
        one is set and returns a value; the file is assumed to have been taken at that bin.
        Errors are shown in a message box.
        """
        path,_=QFileDialog.getOpenFileName(self,'Load calibration image','','Images (*.png *.tif *.tiff *.npy)')
        if not path:return
        try:
            a=np.load(path,allow_pickle=False) if path.endswith('.npy') else cv2.imread(path,cv2.IMREAD_UNCHANGED)
            camera_bin=self._bin_provider() if self._bin_provider is not None else None
            self.set_frame(a,camera_bin or self.bin.value())
            note=f'bin {camera_bin} taken from the camera; the file must have been taken at this bin' if camera_bin else 'no camera connected: bin is unchanged'
            self.status.setText(f'Image loaded ({note}); verify line assignments')
        except Exception as exc:self.error(exc)

    def begin_grab(self,token):
        """Mark a snapshot request as pending and disable the Grab button.

        Args:
            token: Opaque request id; only a snapshot carrying the same id is accepted.
        """
        self._grab_request_id=token;self.btn_grab.setEnabled(False);self.status.setText('Waiting for camera frame…')

    def accept_snapshot(self,packet):
        """Receive the frame requested via ``grabRequested``.

        Args:
            packet: Object with ``request_id``, ``image`` (2-D, oriented, before Smile
                correction and binning) and ``camera_bin``. Ignored if ``request_id`` does
                not match the pending request.
        """
        if packet.request_id!=self._grab_request_id:return
        self._grab_request_id=None;self.btn_grab.setEnabled(True);self.set_frame(packet.image,packet.camera_bin);self.status.setText('Grabbed oriented frame before Smile and binning')

    def snapshot_failed(self,token,message):
        """Report a failed snapshot request and re-enable Grab.

        Args:
            token: Id of the failed request (None matches any); ignored if it is not the pending one.
            message: Text shown in the status label.
        """
        if token is not None and token!=self._grab_request_id:return
        self._grab_request_id=None;self.btn_grab.setEnabled(self._host);self.status.setText(message)

    def _table_points(self):
        """(pixel, wavelength) of every row where both cells hold a number."""
        points=[]
        for row in range(self.table.rowCount()):
            a=self.table.item(row,0);b=self.table.item(row,1)
            try:points.append((float(a.text()),float(b.text())))
            except (AttributeError,ValueError):continue
        return points

    def _update_auto_state(self,*args):
        """Enable Auto Calibration whenever an image is loaded (anchored with 3+ wavelengths, else a full search)."""
        self.btn_auto.setEnabled(self.frame is not None)

    def _show_catalog(self):
        """Show the active line list (name, count and range) next to the Load button."""
        c=self.catalog;self.catalog_label.setText(f'{self.catalog_name}\n{len(c)} lines, {min(c):.0f}–{max(c):.0f} nm')
        self.catalog_label.setToolTip(', '.join(f'{v:g}' for v in c))

    def load_line_list(self,path=None):
        """Use the reference wavelengths of a text file (one nm value per line) for Auto Calibration.

        Args:
            path: File to read; asks with a file dialog when omitted.
        """
        if not path:
            path,_=QFileDialog.getOpenFileName(self,'Load line list','','Text (*.txt *.csv *.dat);;All files (*)')
            if not path:return
        try:self.catalog=load_line_list(path)
        except Exception as exc:return self.error(exc)
        import os;self.catalog_name=os.path.basename(path);self._show_catalog()
        type(self)._remembered_list=(self.catalog,self.catalog_name)
        self.status.setText(f'Line list loaded: {self.catalog_name} ({len(self.catalog)} lines)')

    def auto_calibrate(self):
        """Identify the lamp lines of the active line list and fit.

        With 3 or more table rows that have wavelengths, those rows are anchors
        (``auto_calibrate``, tolerance in nm); otherwise a full search finds the best
        assignment of peaks to listed lines on its own (``search_calibration``, tolerance in px). The smoothed spectrum, peak
        height/distance settings, match tolerance (nm), bin and row come from the controls.
        On success the table is refilled with anchors, auto-matched lines and unmatched
        peaks (blank wavelength) and the fit is shown. Errors go to a message box.
        """
        if self.frame is None:return self.error('Load or Grab an image first')
        points=self._table_points() if self._points_row in (None,self.row.value()) else []   # other rows' pixels are no anchors
        common=dict(height_fraction=self.height.value()/100,distance=self.distance.value(),camera_bin=self.bin.value(),
                    frame_shape=self.frame.shape,selected_row=self.row.value())
        try:
            if len(points)>=3:
                mode='anchored on your points'
                result=auto_calibrate(self.spectrum,[p[0] for p in points],[p[1] for p in points],catalog=self.catalog,
                                      tolerance_nm=self.tolerance.value(),**common)
            else:
                mode='full search, no wavelengths entered'
                result=search_calibration(self.spectrum,self.catalog,tolerance_px=self.tolerance_px.value(),**common)
        except Exception as exc:return self.error(exc)
        self._loading=True
        try:
            self.table.setRowCount(0)
            rows=[(x,y) for x,y in zip(result.pixels,result.wavelengths)]+[(x,None) for x in result.unmatched]
            for i,(x,y) in enumerate(sorted(rows,key=lambda r:r[0])):
                self.table.insertRow(i);self.table.setItem(i,0,QTableWidgetItem(f'{x:.3f}'))
                self.table.setItem(i,1,QTableWidgetItem('' if y is None else f'{y:.3f}'))
        finally:self._loading=False
        self._points_row=self.row.value();self.profile=result.calibration;self.render_profile()
        added=sum(s=='auto' for s in result.sources)
        self.status.setText(self.status.text()+f'\nAuto ({mode}, {self.catalog_name}): {added} lines identified, {len(result.unmatched)} peaks left unmatched ({len(result.pixels)} points used)')
        self._update_auto_state()

    def add_point(self):
        """Append an empty row to the point table and invalidate the fit."""
        self.table.insertRow(self.table.rowCount());self.invalidate()

    def remove_points(self):
        """Delete the selected table rows and invalidate the fit."""
        for row in sorted({i.row() for i in self.table.selectedIndexes()},reverse=True):self.table.removeRow(row)
        self.invalidate()

    def find_peaks(self):
        """Detect peaks in the current spectrum and list them (pixel column only) in the table.

        Uses the "Peak height (% maximum)" and "Peak distance (pixels)" controls.
        """
        if self.frame is None:return self.error('Load or Grab an image first')
        peaks=detect_peaks(self.spectrum,self.height.value()/100,self.distance.value());self.table.setRowCount(0)
        for i,x in enumerate(peaks):self.table.insertRow(i);self.table.setItem(i,0,QTableWidgetItem(str(x)))
        self._points_row=self.row.value();self.status.setText(f'{len(peaks)} peaks; enter known wavelengths')

    def preset(self):
        """Fill the wavelength column with the positional legacy Hg-Ar preset (``LEGACY_HGAR``).

        Only valid when the detected peaks line up with the preset; every line must be verified.
        """
        for row in range(self.table.rowCount()):
            value=LEGACY_HGAR[row] if row<len(LEGACY_HGAR) else None
            self.table.setItem(row,1,QTableWidgetItem('' if value is None else str(value)))
        self.status.setText('Legacy positional preset: verify every line; missing/extra peaks shift assignments')

    def calculate(self):
        """Fit the table rows that have a wavelength and show the result.

        Rows without a wavelength are skipped. The fit uses the read-only bin, the image
        shape and the selected row. Errors go to a message box.
        """
        try:
            x=[];y=[]
            for row in range(self.table.rowCount()):
                a=self.table.item(row,0);b=self.table.item(row,1)
                if b is None or not b.text().strip():continue
                if a is None or not a.text().strip():raise ValueError(f'Missing pixel on row {row+1}')
                x.append(float(a.text()));y.append(float(b.text()))
            row=self.row.value() if self._points_row is None else self._points_row
            self.profile=fit_wavelength(x,y,self.bin.value(),() if self.frame is None else self.frame.shape,row);self.render_profile()
        except Exception as exc:
            self.profile=None;self.apply.setEnabled(False);self.save_default.setEnabled(False)
            self._clear_fit(False);self.error(exc)   # never leave the previous fit on screen after a failed Calculate

    def render_profile(self):
        """Draw the fit and residuals (nm) of ``self.profile``, fill the result card and enable the host buttons."""
        p=self.profile;self._clear_fit_plot();self._clear_residuals();x=np.asarray(p.pixels);y=np.asarray(p.wavelengths);order=np.argsort(x)
        residual=y-(p.m*x+p.c)
        brushes=[pg.mkBrush(_OUTLIER if abs(v)>2*p.rms_nm>0 else _ASSIGNED) for v in residual]
        self._mark_fit_points(x,y,residual,p.rms_nm)
        self.fit_plot.plot(x[order],(p.m*x+p.c)[order]);self.fit_plot.plot(x,y,pen=None,symbol='o',symbolBrush=brushes)
        for level,style in ((0.0,Qt.SolidLine),(p.rms_nm,Qt.DotLine),(-p.rms_nm,Qt.DotLine)):
            self.residual_plot.addItem(pg.InfiniteLine(pos=level,angle=0,pen=pg.mkPen(_UNASSIGNED,style=style)),ignoreBounds=True)
        dots=self.residual_plot.plot(x,residual,pen=None,symbol='o',symbolBrush=brushes)
        dots.sigPointsClicked.connect(lambda _item,points,*_:self.click_at(float(points[0].pos().x()),tolerance=1.0))
        self._show_residuals();self._show_result()
        self.status.setText(f'Fitted {len(p.pixels)} points')
        self.apply.setEnabled(self._host)
        self.save_default.setEnabled(self._host)

    def _table_rows(self):
        """Return ``(pixels, wavelengths)`` of every table row with a numeric pixel (wavelength ``None`` if empty)."""
        pixels=[];known=[]
        for row in range(self.table.rowCount()):
            a=self.table.item(row,0);b=self.table.item(row,1)
            try:x=float(a.text())
            except (AttributeError,ValueError):continue
            try:y=float(b.text())
            except (AttributeError,ValueError):y=None
            pixels.append(x);known.append(y)
        return pixels,known

    def export_png(self):
        """Ask for a path and write the current image unchanged as an 8/16-bit PNG (``modules.image.save_png``)."""
        if self.frame is None:return self.error('Load or Grab an image first')
        path,_=QFileDialog.getSaveFileName(self,'Export image',png_name('wavelength',self.bin.value()),'PNG (*.png)')
        if not path:return
        try:save_png(path,self.frame);self.status.setText(f'Image exported: {path} ({self.frame.shape[1]}x{self.frame.shape[0]} px, {self.frame.dtype})')
        except Exception as exc:self.error(exc)

    def export_report(self):
        """Ask for a path and write the calibration report as tab-separated text (see ``report.py``)."""
        if self.frame is None:return self.error('Load or Grab an image first')
        path,_=QFileDialog.getSaveFileName(self,'Export calibration report','wavelength_calibration.txt','Tab-separated text (*.txt *.tsv)')
        if not path:return
        pixels,known=self._table_rows()
        settings={'image_rows':self.frame.shape[0],'image_columns':self.frame.shape[1],'spectrum_row':self.row.value(),
                  'hardware_bin':self.bin.value(),'smoothing':'savitzky-golay' if self.smooth.isChecked() else 'off',
                  'smoothing_window_px':self.sg_window.value(),'smoothing_order':self.sg_order.value(),
                  'peak_min_height_percent':self.height.value(),'peak_min_distance_px':self.distance.value()}
        if self.setting is not None:settings['camera_setting']=self.setting.label()
        try:
            write_report(path,profile=self.profile,pixels=pixels,wavelengths=known,
                         spectrum_raw=row_spectrum(self.frame,self.row.value(),smooth=False),spectrum_smoothed=self.spectrum,settings=settings)
            self.status.setText(f'Report exported: {path}')
        except Exception as exc:self.error(exc)

    def save_profile(self):
        """Ask for a path and write the current profile as JSON (see ``WavelengthCalibration.save``)."""
        if self.profile is None:return self.error('Calculate first')
        path,_=QFileDialog.getSaveFileName(self,'Save wavelength profile','','JSON (*.json)')
        if path:
            try:self.profile.save(path)
            except Exception as exc:self.error(exc)

    def load_profile(self):
        """Ask for a profile JSON, restore its bin and points into the table and show the fit."""
        path,_=QFileDialog.getOpenFileName(self,'Load wavelength profile','','JSON (*.json)')
        if not path:return
        try:
            p=WavelengthCalibration.load(path);self._loading=True
            try:
                self.bin.setValue(p.camera_bin);self.table.setRowCount(len(p.pixels))
                for i,(x,y) in enumerate(zip(p.pixels,p.wavelengths)):
                    self.table.setItem(i,0,QTableWidgetItem(str(x)));self.table.setItem(i,1,QTableWidgetItem(str(y)))
            finally:self._loading=False
            self._points_row=None;self.profile=p;self.render_profile()
        except Exception as exc:self.error(exc)

    def calibration_applied(self, profile):
        """Host callback: note in the status label that ``profile`` was applied (ignored if it is not the current one).

        Args:
            profile: The ``WavelengthCalibration`` that was emitted by ``applyRequested``.
        """
        if profile is self.profile:
            self.status.setText(self.status.text() + "\nApplied to current HSI session")

    def apply_profile(self):
        """Emit ``applyRequested`` with the current profile (no-op without one)."""
        if self.profile is not None:self.applyRequested.emit(self.profile)

    def save_as_default(self):
        """Emit ``saveDefaultRequested`` with the current profile (no-op without one)."""
        if self.profile is not None:self.saveDefaultRequested.emit(self.profile)

    def error(self,exc):
        """Show ``exc`` (an exception or text) in a warning message box."""
        QMessageBox.warning(self,'Wavelength Calibration',str(exc))
