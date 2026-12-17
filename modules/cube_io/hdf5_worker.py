"""Background HDF5 save — keeps GUI responsive.

Data conventions:
    ``data`` is ``(frames, spatial, spectral)`` of any numeric dtype (an array or a scan's
    ``FrameSequence``, read frame by frame); the file layout is that of
    ``modules.cube_io.hdf5.save_hdf5`` (dataset ``"spectrogram"``).

Threading:
    ``HDF5SaveWorker`` is a ``QThread``: ``start()`` it from the GUI thread and connect
    its signals; the data is read from the worker thread, so do not modify it until
    ``finished`` / ``failed`` / ``cancelled`` fires.  Requires ``h5py``.

Example:
    >>> import numpy as np
    >>> from modules.cube_io.hdf5_worker import HDF5SaveWorker       # doctest: +SKIP
    >>> w = HDF5SaveWorker("out.h5", np.zeros((10, 8, 8), np.uint16))  # doctest: +SKIP
    >>> w.finished.connect(print); w.start()                          # doctest: +SKIP
"""

from __future__ import annotations

import logging

from PyQt5.QtCore import QCoreApplication, QThread, pyqtSignal

logger = logging.getLogger(__name__)


_RUNNING: set = set()      # started workers, kept alive (and their data) until they end


def running() -> list:
    """The saves still running (started and not ended)."""
    return [w for w in _RUNNING if w.isRunning()]


def cancel_all(wait_ms: int = 10000) -> bool:
    """Cancel every running save (each removes its partial file) and wait for them; True when
    none is left running. The caller must not let the application close on False."""
    workers = running()
    for worker in workers:
        worker.requestInterruption()
    stopped = [worker.wait(wait_ms) for worker in workers]       # every one gets its wait
    return all(stopped) and not running()


def _finish_before_quit() -> None:
    """``aboutToQuit`` backstop (the quit cannot be refused any more): cancel what still runs
    and wait without a limit; a thread left running at exit aborts the process."""
    workers = running()
    if not workers:
        return
    logger.warning("Quitting with %d save(s) running: cancelling and waiting for them", len(workers))
    for worker in workers:
        worker.requestInterruption()
    for worker in workers:
        worker.wait()


def install_quit_guard() -> bool:
    """Connect :func:`_finish_before_quit` to the application's ``aboutToQuit`` (once per
    application); True when it is connected. ``HDF5SaveWorker.start`` calls it."""
    app = QCoreApplication.instance()
    if app is None:
        return False
    if not getattr(app, "_hdf5_quit_guard", False):
        app.aboutToQuit.connect(_finish_before_quit)
        app._hdf5_quit_guard = True
    return True


class HDF5SaveWorker(QThread):
    """Save spectrogram to HDF5 in background thread.

    Args:
        path: Output ``.h5`` path (overwritten).
        data: ``(frames, spatial, spectral)`` array or ``FrameSequence``; kept by reference,
            not copied, and let go when the save ends.
        parent: Optional QObject parent. Leave it ``None`` when the parent may be deleted
            while the save runs: a started worker keeps itself alive until it ends.
        metadata: Optional flat dict written as HDF5 root attributes (see ``save_hdf5``).

    Signals:
        progress(int):  percent 0-100
        finished(str):  saved file path
        failed(str):    error message
        cancelled(str): path; the save stopped at an interruption request
            (``requestInterruption``) and the partial file was removed

    ``progress`` fires about every 5 % of the frames and finally with 100; exactly one of
    ``finished``, ``failed`` or ``cancelled`` ends every save. The interruption request is
    checked before each frame.

    Lifetime: ``start`` registers the worker in a module set, so it (and the data it holds)
    outlives a viewer closed or replaced meanwhile; it leaves the set when it ends, and drops
    its reference to the data as soon as the file is written, failed or cancelled.

    Quitting: the application must not close while a worker runs. ``cancel_all`` stops them
    (False when one did not stop in time: refuse the close); ``start`` also connects an
    ``aboutToQuit`` backstop that cancels and waits for any that still run.
    """

    progress = pyqtSignal(int)
    finished = pyqtSignal(str)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal(str)

    def __init__(self, path: str, data, parent=None, metadata=None):
        super().__init__(parent)
        self._path = path
        self._metadata = metadata
        self._data = data            # reference, not copy; dropped when the save ends
        for signal in (self.finished, self.failed, self.cancelled):
            signal.connect(self._forget)

    def start(self, *args):
        install_quit_guard()
        _RUNNING.add(self)
        super().start(*args)

    def _forget(self, *_):
        """The save ended (GUI thread): let the thread finish, then the worker may go."""
        self.wait()
        _RUNNING.discard(self)

    @property
    def holds_data(self) -> bool:
        """True until the save has ended and let go of the data."""
        return self._data is not None

    def run(self):
        """Thread body: write the file, then emit ``finished``, ``failed`` or ``cancelled``
        (do not call directly; use ``start``)."""
        from modules.cube_io.hdf5 import SaveCancelled, save_hdf5
        outcome, value = self.failed, ""
        try:
            save_hdf5(self._path, self._data, self.progress.emit, self._metadata,
                      cancelled=self.isInterruptionRequested)
            outcome, value = self.finished, self._path
        except SaveCancelled:
            logger.info("HDF5 save cancelled: %s (partial file removed)", self._path)
            outcome, value = self.cancelled, self._path
        except Exception as e:
            logger.exception("HDF5 save failed: %s", e)
            value = str(e)
        finally:
            self._data = None        # the spectrogram may go before the receivers run
        outcome.emit(value)
