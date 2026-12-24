"""Field diagnostics: what a crash or a hang leaves behind, in files.

The application and the validation runner name a directory in ``HSI_LOG_DIR``; the GUI process and the acquisition
process each call :func:`install` and write two files there:

* ``<role>_<time>_<pid>.log`` - the process's log records (the last one says what it was doing);
* ``<role>_<time>_<pid>.crash.log`` - empty unless something went wrong: every thread's Python stack is written there
  on a native crash (``faulthandler``), when the command loop stalls (:func:`arm_stall_dump`) and on ``SIGUSR1`` (the
  supervisor asks a hung child for its stack before it ends it).

The stall watchdog is a Python thread that dumps while it holds the GIL, not ``faulthandler.dump_traceback_later``:
on CPython 3.10 that one walks running threads without the GIL and can itself crash the process. So a stall inside a
native call that keeps the GIL is not seen by the watchdog; ``SIGUSR1`` still is (POSIX).

Without ``HSI_LOG_DIR`` nothing here does anything: no file, no handler, no signal.

The crash file is a bare descriptor that is never closed, on purpose: a crash while the interpreter shuts down comes
after every log handler was closed.
"""
from __future__ import annotations

import atexit
import faulthandler
import gc
import logging
import os
import platform
import signal
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

try:
    import resource                 # Linux: what the scheduler did to a thread that was slow
except ImportError:                 # Windows
    resource = None

ENV = "HSI_LOG_DIR"
KEEP_PROCESSES = 30                 # per role: the files of older processes are removed
MAX_LOG_BYTES = 5 * 2 ** 20
MAX_STALL_DUMPS = 5                 # per stall: an orphan stuck for hours must not fill the disk
#: Written into a child's crash file before its supervisor signals it. The signal handler dumps without the GIL, so
#: what follows this line says nothing about the child's own health (tools/phase2_validate.py knows the same text).
STACKS_ASKED = "--- the supervisor asks for this process's stacks before ending it"

logger = logging.getLogger(__name__)

_crash_fd: int | None = None
_crash_path: Path | None = None
_stall_wait: float | None = None            # seconds the watchdog waits for the next arm (None: disarmed)
_stall_rearmed = threading.Event()
_stall_thread: threading.Thread | None = None


def enabled() -> bool:
    """True once :func:`install` has opened the files of this process."""
    return _crash_fd is not None


def crash_path() -> Path | None:
    """This process's crash file (``None`` when not installed)."""
    return _crash_path


def install(role: str, directory=None) -> Path | None:
    """Start writing this process's files; returns the log file, or ``None`` when no directory is named or it cannot be
    written (diagnostics never stop the program). Calling it again changes nothing."""
    global _crash_fd, _crash_path
    directory = directory or os.environ.get(ENV)
    if not directory or _crash_fd is not None:
        return None
    try:
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        _prune(folder, role)
        stem = f"{role}_{time.strftime('%Y%m%d-%H%M%S')}_{os.getpid()}"
        log, crash = folder / f"{stem}.log", folder / f"{stem}.crash.log"
        handler = RotatingFileHandler(log, maxBytes=MAX_LOG_BYTES, backupCount=1, encoding="utf-8")
        _crash_fd = os.open(crash, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        _crash_path = crash
        faulthandler.enable(file=_crash_fd, all_threads=True)
    except (OSError, ValueError, RuntimeError):
        logger.warning("diagnostics not available in %s", directory, exc_info=True)
        return None
    handler.setFormatter(logging.Formatter("%(asctime)s [%(threadName)s] %(name)s %(levelname)s: %(message)s"))
    handler.setLevel(logging.INFO)
    logging.getLogger().addHandler(handler)
    if hasattr(faulthandler, "register") and hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, file=_crash_fd, all_threads=True)
    _log_thread_exceptions()
    atexit.register(logger.info, "%s: the interpreter is exiting", role)
    logger.info("%s pid %d: %s, Python %s on %s; %s", role, os.getpid(), " ".join(sys.argv)[:300],
                platform.python_version(), platform.platform(),
                {k: v for k, v in sorted(os.environ.items()) if k.startswith("HSI_")})
    return log


def _prune(folder: Path, role: str) -> None:
    """Keep the files of the newest ``KEEP_PROCESSES - 1`` processes of ``role``, and every crash file that says
    something (up to as many again)."""
    def newest(pattern):
        found = []
        for path in folder.glob(pattern):
            try:
                found.append((path.stat().st_mtime, path.stat().st_size, path))
            except OSError:
                pass
        return sorted(found, reverse=True)

    said = [p for _, size, p in newest(f"{role}_*.crash.log") if size][:KEEP_PROCESSES]
    keep = {p.name.split(".")[0] for p in said}
    for _, _, path in [f for f in newest(f"{role}_*.log") if not f[2].name.endswith(".crash.log")][:KEEP_PROCESSES - 1]:
        keep.add(path.name.split(".")[0])
    for path in folder.glob(f"{role}_*"):
        if path.name.split(".")[0] not in keep:
            try:
                path.unlink()
            except OSError:                       # in use (Windows) or already gone
                pass


def _log_thread_exceptions() -> None:
    """An exception that ends a thread goes to the log too (by default only to stderr)."""
    previous = threading.excepthook

    def hook(args):
        if args.exc_type is not SystemExit:
            logger.error("thread %s ended by an exception", getattr(args.thread, "name", "?"),
                         exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
        previous(args)

    threading.excepthook = hook


def arm_stall_dump(seconds: float) -> None:
    """(Re-)start the watchdog: unless called again within ``seconds``, every thread's stack goes to the crash file, and
    again every ``seconds`` (at most ``MAX_STALL_DUMPS`` times until the next call)."""
    global _stall_wait, _stall_thread
    if _crash_fd is None:
        return
    _stall_wait = float(seconds)
    _stall_rearmed.set()
    if _stall_thread is None:
        _stall_thread = threading.Thread(target=_watch_for_stalls, name="stall-watchdog", daemon=True)
        _stall_thread.start()


def disarm_stall_dump() -> None:
    """Stop the watchdog of :func:`arm_stall_dump`."""
    global _stall_wait
    _stall_wait = None
    _stall_rearmed.set()


def _watch_for_stalls() -> None:
    dumps, since = 0, time.monotonic()
    while True:
        if _stall_rearmed.wait(_stall_wait if dumps < MAX_STALL_DUMPS else None):
            _stall_rearmed.clear()
            dumps, since = 0, time.monotonic()
        elif _stall_wait is not None:
            dumps += 1
            dump_threads(f"stall: not armed again for {time.monotonic() - since:.1f} s")


def dump_threads(reason: str) -> None:
    """Every thread's stack of THIS process, under a line saying when and why. Never raises (a full disk must not stop
    the supervisor from ending a hung child)."""
    if _crash_fd is None:
        return
    try:
        os.write(_crash_fd, f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {reason}\n".encode("utf-8", "replace"))
        faulthandler.dump_traceback(file=_crash_fd, all_threads=True)
    except (OSError, RuntimeError, ValueError):
        logger.warning("could not write the stacks", exc_info=True)


def ask_for_stacks(pid: int, wait_s: float = 0.3) -> bool:
    """Ask a child that installed diagnostics to write its stacks (``SIGUSR1``; POSIX), marking its crash file first.
    True when asked. Only for a child that is about to be ended. Never raises."""
    if _crash_fd is None or pid is None or not hasattr(signal, "SIGUSR1"):
        return False
    try:
        for path in _crash_path.parent.glob(f"*_{pid}.crash.log"):
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(f"{STACKS_ASKED}\n")
    except OSError:
        logger.warning("could not mark the child's crash file", exc_info=True)
    try:
        os.kill(pid, signal.SIGUSR1)
    except OSError:
        return False
    time.sleep(wait_s)
    return True


SLOW_TURN_S = 0.05                  # a turn of the acquisition loop longer than this is reported (a frame takes 8 ms)


class SlowTurns:
    """Says where the time of a slow turn of the acquisition loop went (frames lost with every stage time normal).

    Call :meth:`turn` at the top of the loop, :meth:`mark` after each step with the step's name and :meth:`got_frame`
    once a frame was read. A turn that brought a frame and took over ``slow_s`` is logged, at most once a second: the
    time of each step, the CPU time of the thread (far below the total: it was waiting, not computing) and, on Linux,
    its context switches and major page faults; ``full gc`` counts Python's full collections meanwhile. Costs a few
    microseconds a turn, and is always on: the pause it is after does not come twice on request.
    """

    def __init__(self, logger, slow_s: float = SLOW_TURN_S, clock=time.perf_counter):
        self._logger, self._slow_s, self._clock = logger, slow_s, clock
        self._marks: list = []
        self._began = None
        self._frame = False
        self._said = 0.0
        self._unsaid = 0

    @staticmethod
    def _usage():
        collections = gc.get_stats()[-1]["collections"]
        if resource is None or not hasattr(resource, "RUSAGE_THREAD"):
            return time.thread_time(), None, collections
        u = resource.getrusage(resource.RUSAGE_THREAD)
        return time.thread_time(), (u.ru_nvcsw, u.ru_nivcsw, u.ru_majflt), collections

    def turn(self) -> None:
        now = self._clock()
        usage = self._usage()
        if self._began is not None and self._frame and now - self._began > self._slow_s:
            self._report(now, usage)
        self._began, self._at_begin, self._frame = now, usage, False
        self._marks.clear()

    def mark(self, step: str) -> None:
        self._marks.append((step, self._clock()))

    def got_frame(self) -> None:
        self._frame = True

    def _report(self, now: float, usage) -> None:
        if now - self._said < 1.0:
            self._unsaid += 1
            return
        previous, steps = self._began, []
        for step, at in self._marks + [("rest", now)]:
            steps.append("%s %.1f" % (step, (at - previous) * 1000.0))
            previous = at
        cpu, switches, collections = usage
        cpu0, switches0, collections0 = self._at_begin
        extra = ""
        if switches is not None and switches0 is not None:
            voluntary, forced, faults = (b - a for a, b in zip(switches0, switches))
            extra = "; switches voluntary %d forced %d; major faults %d" % (voluntary, forced, faults)
        self._logger.warning("slow frame: %.0f ms (%s); cpu %.0f ms; full gc %d%s; %d more not shown",
                             (now - self._began) * 1000.0, ", ".join(steps), (cpu - cpu0) * 1000.0,
                             collections - collections0, extra, self._unsaid)
        self._said, self._unsaid = now, 0

