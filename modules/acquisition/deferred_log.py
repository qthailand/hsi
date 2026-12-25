"""Log lines of a real-time thread, written by another thread.

A log handler writes on the thread that logs. When the disk stops for a moment that thread stops too: on the Orin one line
took 0.64 s and another 0.86 s, longer than the camera's 64 buffers last (0.53 s), and 15 and 41 frames were lost.

:func:`install` puts one handler in front of a logger's handlers. A thread inside :func:`realtime` (the acquisition loop)
only queues its lines, with the text, time and thread name they had; the ``log-writer`` thread writes them. Every other
thread writes at once, as before: the last line in the file before a native crash still says where that thread was.

    >>> logging.basicConfig(level=logging.INFO)
    >>> install(logging.getLogger())        # once the handlers are there; again after adding more
    >>> with realtime():
    ...     logger.info("does not wait for the disk")

Without :func:`install`, :func:`realtime` changes nothing. Handlers added to the logger later are written directly.
"""
from __future__ import annotations

import atexit
import contextlib
import copy
import logging
import queue
import threading
import traceback

MAX_QUEUED = 5000                   # lines waiting for a disk that does not come back; more are counted, not kept
DRAIN_S = 1.0                       # how long leaving the loop (and the end of the process) waits for the disk

logger = logging.getLogger(__name__)

_local = threading.local()
_installed: dict = {}               # logger -> its _Front


class _Writer:
    """The queue and the thread that empties it. ``put`` never waits."""

    def __init__(self):
        self._queue = queue.SimpleQueue()
        self._changed = threading.Condition()
        self._queued = 0                    # only the real-time side adds, under _count
        self._written = 0
        self._dropped = 0
        self._count = threading.Lock()      # held for an addition only, never while writing
        self._thread = None

    def put(self, front: "_Front", record: logging.LogRecord) -> None:
        with self._count:
            if self._queued - self._written >= MAX_QUEUED:
                self._dropped += 1
                return
            self._queued += 1
            self._queue.put((front, record))

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="log-writer", daemon=True)
            self._thread.start()
            atexit.register(self.drain)     # runs before logging closes the handlers (it registered first)

    def _run(self) -> None:
        while True:
            front, record = self._queue.get()
            with self._count:
                dropped, self._dropped = self._dropped, 0
            trace = record.__dict__.pop("_trace", None)
            if trace is not None:
                record.exc_text = _text(trace)
            front.write(record, quiet=True)
            if dropped:
                front.write(logging.LogRecord(__name__, logging.WARNING, __file__, 0,
                                              "%d log lines were not logged: the log could not be written fast enough",
                                              (dropped,), None), quiet=True)
            with self._changed:
                self._written += 1
                self._changed.notify_all()

    def drain(self, timeout: float | None = None) -> bool:
        """Wait until the lines queued so far are written; False when the disk took longer than ``timeout``."""
        wanted = self._queued
        with self._changed:
            return self._changed.wait_for(lambda: self._written >= wanted, DRAIN_S if timeout is None else timeout)


_writer = _Writer()


class _Front(logging.Handler):
    """Stands in for a logger's handlers: queues for a real-time thread, calls them for the others."""

    def __init__(self, targets):
        super().__init__()
        self.targets = list(targets)

    def handle(self, record):               # not emit(): handle() would hold one lock over every thread's writing
        if getattr(_local, "depth", 0):
            _writer.put(self, _snapshot(record))
        else:
            self.write(record)
        return True

    def write(self, record, quiet: bool = False) -> None:
        for target in self.targets:
            if record.levelno < target.level:
                continue
            try:
                target.handle(record)
            except Exception:               # noqa: BLE001 - the writer outlives a broken handler
                if not quiet:
                    raise


def _snapshot(record: logging.LogRecord) -> logging.LogRecord:
    """The record with its text made now: its arguments may change before it is written."""
    kept = copy.copy(record)
    try:
        kept.msg = record.getMessage()
    except Exception:                       # noqa: BLE001 - a wrong format string: say what there is
        kept.msg = f"{record.msg!r} {record.args!r}"
    kept.args = None
    if record.exc_info:
        if not record.exc_text and record.exc_info[0] is not None:      # the source lines are read by the writer
            kept._trace = traceback.TracebackException(*record.exc_info, lookup_lines=False)
        kept.exc_info = None                # the traceback would keep the frames' arrays alive
    return kept


def _text(trace: traceback.TracebackException) -> str | None:
    try:
        return "".join(trace.format()).rstrip("\n")
    except Exception:                       # noqa: BLE001 - the line itself is still written
        return None


def install(log: logging.Logger | None = None) -> None:
    """Put the queue in front of the handlers ``log`` (default: the root logger) has now."""
    log = logging.getLogger() if log is None else log
    front = _installed.get(log)
    if front is None:
        front = _installed[log] = _Front(())
    targets = front.targets + [h for h in log.handlers if h is not front]
    front.targets = targets
    log.handlers = [front]                  # one assignment: a thread that logs meanwhile finds a whole list
    _writer.start()
    logger.info("log lines of the acquisition loop are written by another thread (%d handlers)", len(targets))


def uninstall() -> None:
    """Give every logger its handlers back (tests)."""
    _writer.drain()
    for log, front in list(_installed.items()):
        log.handlers = front.targets + [h for h in log.handlers if h is not front]
        del _installed[log]


def drain(timeout: float | None = None) -> bool:
    """Wait (``DRAIN_S`` by default) until the queued lines are written."""
    return _writer.drain(timeout)


@contextlib.contextmanager
def realtime():
    """This thread does not wait for a log file inside the block; leaving it waits (``DRAIN_S`` at most) for its lines,
    so what the thread logs next comes after them."""
    _local.depth = getattr(_local, "depth", 0) + 1
    try:
        yield
    finally:
        _local.depth -= 1
        if not _local.depth:
            _writer.drain()


__all__ = ["DRAIN_S", "MAX_QUEUED", "drain", "install", "realtime", "uninstall"]
