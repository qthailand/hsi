# windows/spectrogram_viewer.py
"""Spectrogram Viewer window — frame-by-frame full-res preview + save.

Opens as an independent top-level window.
Loads spectrogram data from RAM after scan completes.

Keyboard: ◄ ► = ±1 frame, Shift+◄ ► = ±10, Home/End = first/last, Ctrl+S = save.

Data conventions:
    A spectrogram is ``(n, h, v)`` = ``(frames, spatial, spectral)`` of any numeric
    dtype (typically uint16 raw camera frames; a ``numpy.memmap`` or a scan's
    ``FrameSequence`` is fine: only ``shape`` and ``spectrogram[i]`` are used, so
    nothing is stacked).  Each frame is min-max normalised to 8 bit for display.
    The viewer keeps a reference to the data (no copy) until it is closed.  Saving
    writes an HDF5 file via ``modules.cube_io.hdf5.save_hdf5`` (dataset ``"spectrogram"``).

Threading:
    The widget lives in the GUI thread.  Saving runs in an ``HDF5SaveWorker``
    ``QThread`` that keeps itself (and the data) alive until the save ends, so the
    viewer may be closed or replaced meanwhile; the data must not be modified while
    a save is running.  Cancel stops the save at the next frame and removes the
    partial file.

Example:
    >>> import numpy as np
    >>> from modules.spectrogram_viewer import SpectrogramViewer   # doctest: +SKIP
    >>> viewer = SpectrogramViewer()                                # doctest: +SKIP
    >>> viewer.load(np.random.randint(0, 4096, (20, 64, 96), dtype=np.uint16))  # doctest: +SKIP
    >>> viewer.show()                                               # doctest: +SKIP
"""

from __future__ import annotations

import logging
from functools import partial

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QPushButton,
    QFileDialog,
    QMessageBox,
    QProgressDialog
)
from modules.cube_io.hdf5_worker import HDF5SaveWorker
logger = logging.getLogger(__name__)


class _SaveJob:
    """One save started in a viewer. It ends exactly once: ``outcome`` is set by the first
    report of its worker (``saved``, ``failed`` or ``cancelled``) and never changes."""

    __slots__ = ("shape", "worker", "dialog", "cancel_requested", "outcome")

    def __init__(self, shape: tuple):
        self.shape = shape
        self.worker = None
        self.dialog = None
        self.cancel_requested = False
        self.outcome: str | None = None


class SpectrogramViewer(QWidget):
    """Standalone window to browse + export full-res spectrogram frames.

    A ``QWidget`` that can be shown as its own top-level window or placed in any
    layout.  Construct with no arguments, then call ``load``.  The "Save to Disk"
    button (or Ctrl+S) asks for an ``.h5`` path and writes the whole spectrogram
    in the background with a progress dialog; success and failure are reported
    with message boxes.  Each save ends exactly once (``save_outcomes``): saved, failed
    or cancelled, whoever asked for the cancel (the dialog, :meth:`cancel_save`, or
    ``hdf5_worker.cancel_all`` when the application closes).  Closing the window lets go
    of the spectrogram but does not stop a save: its worker keeps its own reference.

    Args:
        parent: Optional parent widget.

    Signals:
        save_ended(): a save started here ended (saved, failed or cancelled).
        closed(): the window was closed (its data let go).

    Usage:
        viewer = SpectrogramViewer()
        viewer.load(spectrogram_array)   # (n, h, v) uint16
        viewer.show()
    """

    save_ended = pyqtSignal()
    closed = pyqtSignal()

    _SAVE_TEXT = "Save to Disk"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Spectrogram Viewer")
        self.resize(1100, 700)
        self.setFocusPolicy(Qt.StrongFocus)

        self._frames = None          # (n, h, v) array or FrameSequence; None once closed
        self._metadata: dict | None = None
        self._index = 0
        self._job: "_SaveJob | None" = None      # the save under way (one at a time)
        self._outcomes: list = []                # how each save ended
        # ── image ────────────────────────────────────────
        self._image_label = QLabel("No data")
        self._image_label.setAlignment(Qt.AlignCenter)
        self._image_label.setMinimumSize(500, 400)
        self._image_label.setStyleSheet("background: #0d1117;")

        # ── slider ───────────────────────────────────────
        self._slider = QSlider(Qt.Horizontal)
        self._slider.setMinimum(0)
        self._slider.setMaximum(0)
        self._slider.valueChanged.connect(self._on_slider)

        # ── info bar ─────────────────────────────────────
        self._info_label = QLabel()
        self._info_label.setStyleSheet("font-size: 12px; color: #aaa;")
        self._info_label.setAlignment(Qt.AlignCenter)

        # ── save button ──────────────────────────────────
        self._save_btn = QPushButton(self._SAVE_TEXT)
        self._save_btn.setEnabled(False)
        self._save_btn.setStyleSheet("""
            QPushButton {
                background-color: #1565c0; color: white;
                border-radius: 6px; padding: 8px 16px;
                font-weight: bold; font-size: 13px;
            }
            QPushButton:hover { background-color: #1e88e5; }
            QPushButton:pressed { background-color: #0d47a1; }
            QPushButton:disabled { background-color: #1a2a40; color: #555; }
        """)
        self._save_btn.clicked.connect(self._on_save)

        # ── bottom row: slider + save ────────────────────
        bottom_row = QHBoxLayout()
        bottom_row.addWidget(self._slider, stretch=1)
        bottom_row.addWidget(self._save_btn)

        # ── layout ───────────────────────────────────────
        layout = QVBoxLayout()
        layout.addWidget(self._info_label)
        layout.addWidget(self._image_label, stretch=1)
        layout.addLayout(bottom_row)
        self.setLayout(layout)

    # ── public API ──────────────────────────────────────

    def load(self, spectrogram: np.ndarray, metadata: dict | None = None) -> None:
        """Load a spectrogram for browsing and jump to the first frame.

        Args:
            spectrogram: ``(n, h, v)`` = ``(frames, spatial, spectral)`` array or
                ``FrameSequence`` of any numeric dtype.  Held by reference, not
                copied, until the viewer is closed; every frame must be 2-D.
                Enables the save button.
        """
        self._frames = spectrogram
        self._metadata = metadata
        self._index = 0

        n = spectrogram.shape[0]
        self._slider.blockSignals(True)
        self._slider.setMaximum(max(0, n - 1))
        self._slider.setValue(0)
        self._slider.blockSignals(False)

        self._save_btn.setEnabled(True)
        self._render()

    # ── save ────────────────────────────────────────────
    @property
    def holds_data(self) -> bool:
        """True from :meth:`load` until the window is closed (:meth:`release`)."""
        return self._frames is not None

    @property
    def saving(self) -> bool:
        """True from the start of a save here until its outcome has been handled."""
        return self._job is not None

    @property
    def save_outcomes(self) -> tuple:
        """The outcome of every save started here, in order: ``"saved"``, ``"failed"`` or
        ``"cancelled"``, one per save."""
        return tuple(self._outcomes)

    def cancel_save(self) -> None:
        """Ask the running save to stop (what the progress dialog's Cancel does); its
        ``cancelled`` outcome arrives from the worker and ends the save."""
        if self._job is not None:
            self._on_save_cancel(self._job)

    def _on_save(self) -> None:
        if self._frames is None or self._job is not None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Save Spectrogram",
            "spectrogram.h5", "HDF5 (*.h5)",
        )
        if not path:
            return

        if not path.endswith(".h5"):
            path += ".h5"

        if self._frames is None or self._job is not None:
            return          # the window was closed (Discard, Start) while the file dialog was open

        self._save_btn.setEnabled(False)

        # ── progress dialog ──────────────────────────
        job = _SaveJob(tuple(self._frames.shape))
        job.dialog = QProgressDialog("Saving spectrogram...", "Cancel", 0, 100, self)
        job.dialog.setWindowTitle("Save")
        job.dialog.setMinimumDuration(500)
        job.dialog.setWindowModality(Qt.WindowModal)
        job.dialog.canceled.connect(partial(self._on_save_cancel, job))

        # ── background worker ────────────────────────
        # no parent: a started worker keeps itself alive until the save ends, even if this
        # viewer is closed or replaced meanwhile
        job.worker = HDF5SaveWorker(path, self._frames, metadata=self._metadata)
        job.worker.progress.connect(partial(self._on_save_progress, job))
        job.worker.finished.connect(partial(self._on_save_ended, job, "saved"))
        job.worker.failed.connect(partial(self._on_save_ended, job, "failed"))
        job.worker.cancelled.connect(partial(self._on_save_ended, job, "cancelled"))
        self._job = job
        job.worker.start()

    def _on_save_progress(self, job: "_SaveJob", percent: int) -> None:
        """Progress of ``job``; ignored once Cancel was asked or the save ended (a value that
        was already queued would show the closed dialog again: disconnecting cannot drop it)."""
        if job.dialog is not None and not job.cancel_requested and job.outcome is None:
            job.dialog.setValue(percent)

    def _on_save_cancel(self, job: "_SaveJob") -> None:
        """Cancel was asked (dialog button, :meth:`cancel_save`): the worker is told to stop
        and the save ends when it reports, so a save that finishes first is reported as saved
        and the file is never left without a word. Nothing blocks the GUI thread."""
        if job.outcome is not None or job.cancel_requested:
            return
        job.cancel_requested = True
        job.dialog.hide()
        self._save_btn.setText("Cancelling...")
        job.worker.requestInterruption()           # checked before each frame and once more at the end

    def _on_save_ended(self, job: "_SaveJob", outcome: str, value: str = "") -> None:
        """The save's worker reported ``outcome`` (``saved`` / ``failed`` / ``cancelled``): the
        job's one and only end. A second report for the same job is ignored."""
        if job.outcome is not None:
            logger.warning("Save ended twice (%s after %s): ignored", outcome, job.outcome)
            return
        job.outcome = outcome
        dialog, job.dialog, job.worker = job.dialog, None, None
        if dialog is not None:
            try:
                dialog.canceled.disconnect()           # closing it emits canceled again
            except TypeError:
                pass
            dialog.close()
            dialog.deleteLater()
        if self._job is job:
            self._job = None
        self._outcomes.append(outcome)
        self._save_btn.setText(self._SAVE_TEXT)
        self._save_btn.setEnabled(self._frames is not None)
        self.save_ended.emit()
        if outcome == "saved":
            late = "\n\n(It finished before Cancel took effect.)" if job.cancel_requested else ""
            QMessageBox.information(
                self, "Saved",
                f"Saved to\n{value}\n\n"
                f"Shape: {job.shape}{late}",
            )
        elif outcome == "failed":
            QMessageBox.critical(self, "Save failed", value)

    def release(self) -> None:
        """Let go of the spectrogram (the window is closed); a save under way keeps its own
        reference until it ends."""
        self._frames = None
        self._metadata = None
        self._index = 0
        self._save_btn.setEnabled(False)
        self._slider.blockSignals(True)
        self._slider.setMaximum(0)
        self._slider.blockSignals(False)
        self._image_label.clear()
        self._image_label.setText("No data")

    def closeEvent(self, event):
        """Closing the window lets go of the spectrogram (Qt override): Spectrogram Viewer
        opens a new viewer on the scan's data."""
        self.release()
        super().closeEvent(event)
        self.closed.emit()
    # ── rendering ───────────────────────────────────────

    def _render(self) -> None:
        if self._frames is None or len(self._frames) == 0:
            return

        frame = self._frames[self._index]
        h, w = frame.shape

        norm = frame.astype(np.float32)
        lo, hi = norm.min(), norm.max()
        if hi > lo:
            norm = (norm - lo) / (hi - lo)
        gray8 = (norm * 255).astype(np.uint8)

        qi = QImage(gray8.data, w, h, w, QImage.Format_Grayscale8)
        pixmap = QPixmap.fromImage(qi)
        self._image_label.setPixmap(pixmap.scaled(
            self._image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        ))

        self._info_label.setText(
            f"Frame {self._index + 1} / {self._frames.shape[0]}"
            f"    ·    {h}×{w}"
            f"    ·    {frame.dtype}"
        )

    def resizeEvent(self, event):
        """Re-render the current frame to fit the new size (Qt override)."""
        super().resizeEvent(event)
        self._render()

    # ── navigation ──────────────────────────────────────

    def _on_slider(self, value: int) -> None:
        self._index = int(value)
        self._render()

    def _go(self, delta: int) -> None:
        if self._frames is None:
            return
        n = self._frames.shape[0]
        new = max(0, min(n - 1, self._index + delta))
        self._slider.setValue(new)

    def keyPressEvent(self, event) -> None:
        """Keyboard navigation (Qt override).

        Left/Right step one frame (ten with Shift), Home/End jump to the first/last
        frame and Ctrl+S starts a save; other keys go to the base class.
        """
        key = event.key()
        step = 10 if event.modifiers() & Qt.ShiftModifier else 1

        if key == Qt.Key_Left:
            self._go(-step)
        elif key == Qt.Key_Right:
            self._go(step)
        elif key == Qt.Key_Home:
            self._go(-self._index)
        elif key == Qt.Key_End:
            self._go(self._frames.shape[0] - 1 - self._index
                     if self._frames is not None else 0)
        elif key == Qt.Key_S and event.modifiers() & Qt.ControlModifier:
            self._on_save()
        else:
            super().keyPressEvent(event)