"""Named, RAM-only shared-memory segments for scan frame storage (Phase 2A).

Standard library only (no numpy), so the same file runs on the Windows PC, the Jetson Orin and
any Linux box. Everything that differs between operating systems lives in this module; the block
layer above (:mod:`modules.acquisition.shared_blocks`) and everything above that never tests the
platform.

**RAM only.** A segment has no file the application owns: on Windows it is a pagefile-backed
section (a named file mapping), on Linux a ``tmpfs`` object under ``/dev/shm`` (checked: if
``/dev/shm`` is not a tmpfs mount the backend refuses to create anything). That is *storage*.
Whether the pages may be swapped out is a separate policy (``mlock``/``VirtualLock``, owned by
``LockBudget``), and tmpfs pages *can* be swapped (the Orin has zram swap) unless the creator
locks them.

Two backends sit behind one interface (:class:`SharedMemoryBackend`, :class:`MmapBackend`):

* ``SharedMemoryBackend`` is built on :mod:`multiprocessing.shared_memory` and works around what
  a technical spike on Python 3.8/3.10 (Linux) and 3.10 (Windows) showed:

  - ``resource_tracker`` keeps one *set* of names per tracker and every ``spawn``-ed child
    shares its parent's tracker. A reader that registers (the stdlib default) is harmless only
    by luck; a reader that *unregisters* (the usual workaround) drops the creator's own
    registration, makes the creator's later ``unlink`` raise ``KeyError`` inside the tracker, and
    leaves the segment behind if the creator dies. A reader in an independent process tree is
    worse: its tracker unlinks the segment when the reader exits (bpo-38119). So an attach never
    touches the tracker at all (``track=False`` on 3.13, a name-filtered suppression of
    ``register`` before that). The creator stays registered, which is the safety net when the
    creator's tree dies.
  - ``SharedMemory.close()`` raises ``BufferError`` while a numpy view of the mapping is alive
    and then leaks the file descriptor. The frame layer needs the opposite: close nothing, let
    the mapping go with its last view (the Phase 1 deferred close). So the mapping and the fd are
    *taken* from the ``SharedMemory`` object (``_mmap``, ``_buf``, ``_fd`` - private, checked by
    :func:`_check_shared_memory_internals`), leaving it a name handle that can only unlink.

* ``MmapBackend`` uses ``mmap`` (a tagged mapping on Windows, ``/dev/shm`` + ``posix_fallocate``
  on Linux) and touches no private attribute and no tracker. It is the fallback when the
  internals of ``SharedMemory`` change, and the reference the backend tests compare against.

Cleanup per OS: on Windows the name disappears with the last handle, so nothing can be orphaned
and :func:`sweep_orphans` is a no-op. On Linux the creator unlinks (normally right after the
reader's acknowledgement), ``resource_tracker`` covers a dead creator tree, and
:func:`sweep_orphans` removes what a ``kill -9`` of everything left in ``/dev/shm``.
"""
from __future__ import annotations

import contextlib
import errno
import logging
import mmap
import os
import sys
import threading
import time

logger = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"
SHM_DIR = "/dev/shm"
NAME_PREFIX = "hsi_"
BACKING_WINDOWS = "pagefile-section"
BACKING_LINUX = "tmpfs"


class SharedMemoryUnavailable(OSError):
    """Shared memory cannot be used here (not a tmpfs, no room, no such backend)."""


# ══════════════════════════════════════════════════════════════
#  Process identity and names
# ══════════════════════════════════════════════════════════════

def _proc_stat(pid: int):
    """Linux: ``(state, start ticks)`` of ``pid`` from ``/proc/<pid>/stat`` (fields 3 and 22), or ``None``.

    ``state`` is the one-letter scheduler state; ``Z`` is a zombie: the process is dead and only waits
    for its parent to reap it (a killed child of a parent that has not yet joined it).
    """
    try:
        with open(f"/proc/{int(pid)}/stat", "rb") as handle:
            data = handle.read().decode("ascii", "replace")
        fields = data[data.rindex(")") + 2:].split()      # skip "pid (comm) ": comm may hold spaces
        return fields[0], int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _proc_start_ticks(pid: int):
    """Linux: start time of ``pid`` in clock ticks since boot (``/proc/<pid>/stat`` field 22), or ``None``.

    Unlike ``psutil``'s ``create_time`` this has no wall-clock term, so a clock that is stepped
    between two processes (an Orin without a battery-backed RTC, NTP after boot) cannot make a live
    creator look dead, or a reused pid look alive.
    """
    stat = _proc_stat(pid)
    return None if stat is None else stat[1]


def process_stamp(pid: int | None = None) -> tuple:
    """``(pid, start)`` of a process: a pid alone is reused, the pair is not (in practice).

    ``start`` is clock ticks since boot on Linux, milliseconds since the epoch (``psutil``) elsewhere.
    """
    pid = os.getpid() if pid is None else int(pid)
    ticks = _proc_start_ticks(pid)
    if ticks is not None:
        return pid, ticks
    try:
        import psutil
        return pid, int(psutil.Process(pid).create_time() * 1000)
    except Exception:
        return pid, int(_IMPORT_TIME * 1000) if pid == os.getpid() else 0


_IMPORT_TIME = time.time()
_STAMP = None


def own_stamp() -> tuple:
    global _STAMP
    if _STAMP is None or _STAMP[0] != os.getpid():       # a fork keeps the module, not the pid
        _STAMP = process_stamp()
    return _STAMP


def make_name(session: str, index: int, stamp: tuple | None = None) -> str:
    """``hsi_<pid>_<start36>_<session>_<index>``: who owns it, so a sweeper can tell if it is dead."""
    pid, start = stamp or own_stamp()
    return f"{NAME_PREFIX}{pid}_{_b36(start)}_{session}_{index}"


def parse_name(name: str):
    """``(pid, start_ms)`` of the creator encoded in ``name``, or ``None`` if it is not ours."""
    if not name.startswith(NAME_PREFIX):
        return None
    parts = name[len(NAME_PREFIX):].split("_")
    if len(parts) < 4:
        return None
    try:
        return int(parts[0]), int(parts[1], 36)
    except ValueError:
        return None


def _b36(value: int) -> str:
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    value = int(value)
    out = ""
    while True:
        value, rest = divmod(value, 36)
        out = digits[rest] + out
        if not value:
            return out


_START_TOLERANCE_MS = 5


def _windows_pid_running(pid: int) -> bool:
    """Existence of a live process on Windows without psutil (``os.kill(pid, 0)`` is no probe there)."""
    try:
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(0x1000, False, int(pid))      # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5                      # access denied: it exists
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259                                 # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    except (OSError, AttributeError, ValueError, ImportError):
        return True                                                  # cannot tell: never claim a death


def owner_alive(pid: int, start) -> bool:
    """Is the process that made a segment still the same live process?

    ``start`` is the second element of :func:`process_stamp` (``0`` = unknown: existence only).
    """
    stat = _proc_stat(pid)
    if stat is not None:                                  # Linux: exact, no clock involved
        state, ticks = stat
        if state in ("Z", "X"):
            return False                                  # a zombie is dead: it only waits to be reaped
        return not start or ticks == start
    if os.path.isdir("/proc") and not IS_WINDOWS:
        return False                                      # no /proc/<pid>: the process is gone
    try:
        import psutil
        try:
            proc = psutil.Process(pid)
        except psutil.NoSuchProcess:
            return False
        if not proc.is_running():
            return False
        # The stamp was made from this very value, so only float rounding may differ: a wide
        # tolerance would accept a recycled pid created within it of the dead process.
        return not start or abs(proc.create_time() * 1000 - start) < _START_TOLERANCE_MS
    except ImportError:
        pass
    if IS_WINDOWS:
        return _windows_pid_running(pid)
    try:
        os.kill(pid, 0)                  # POSIX without /proc or psutil: existence only
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


# ══════════════════════════════════════════════════════════════
#  Platform checks
# ══════════════════════════════════════════════════════════════

def tmpfs_check(path: str = SHM_DIR, mounts: str = "/proc/mounts") -> str | None:
    """``None`` if ``path`` is a tmpfs mount point (RAM), else why it is not.

    A directory ``/dev/shm`` that is only a folder on the root disk would make "shared memory"
    disk-backed, which the scan storage must never be.
    """
    found = None
    try:
        with open(mounts, "r", encoding="ascii", errors="replace") as handle:
            for line in handle:
                fields = line.split()
                if len(fields) >= 3 and fields[1] == path:
                    found = fields[2]                  # a later mount hides an earlier one: keep the last
    except OSError as exc:
        return f"cannot read {mounts} to check that {path} is tmpfs ({exc})"
    if found is None:
        return f"{path} is not a tmpfs mount point: not RAM-only"
    if found in ("tmpfs", "devtmpfs"):
        return None
    return f"{path} is a {found} mount, not tmpfs: not RAM-only"


def free_bytes(path: str = SHM_DIR) -> int | None:
    try:
        stat = os.statvfs(path)
        return int(stat.f_bavail) * int(stat.f_frsize)
    except (OSError, AttributeError):
        return None


def _check_room(size: int, path: str = SHM_DIR) -> None:
    """Refuse a segment the tmpfs cannot hold: a full tmpfs ends in SIGBUS on first touch."""
    free = free_bytes(path)
    if free is not None and size > free:
        raise SharedMemoryUnavailable(
            f"{path} has {free >> 20} MiB free, {size >> 20} MiB requested "
            "(the tmpfs size limit counts against RAM; see `df -h /dev/shm`)")


#: Descriptors kept free for everything else the process opens.
FD_MARGIN = 64


def ensure_descriptors(extra: int = 1) -> None:
    """Make sure ``extra`` more mappings can be opened (POSIX).

    ``mmap.mmap(fd, ...)`` keeps a duplicate of the descriptor open for as long as the mapping
    lives (unlike the anonymous mappings of local storage, which have none). A scan of hundreds of
    blocks therefore needs hundreds of descriptors, in the creator and in the reader. The soft
    limit (often 1024) is raised towards the hard limit when needed; if even that is not enough
    the caller gets a clear :class:`SharedMemoryUnavailable` now, not ``EMFILE`` in the middle of
    a scan.
    """
    try:
        import resource
    except ImportError:                       # Windows: handles are not limited this way
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY:
        return
    try:
        used = len(os.listdir("/proc/self/fd"))
    except OSError:
        used = 0
    need = used + int(extra) + FD_MARGIN
    if need <= soft:
        return
    target = need if hard == resource.RLIM_INFINITY else min(hard, max(need, soft * 4))
    if target > soft:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            soft = target
        except (ValueError, OSError):
            pass
    if need > soft:
        raise SharedMemoryUnavailable(
            f"{used} descriptors are open and the limit is {soft} (hard {hard}); a shared block "
            "keeps one open while it is mapped: raise `ulimit -n` or use larger blocks")


def _fallocate(fd: int, size: int) -> None:
    """Reserve the pages now so a full tmpfs fails here with ENOSPC, not later with SIGBUS."""
    fallocate = getattr(os, "posix_fallocate", None)
    if fallocate is None or fd < 0:
        return
    try:
        fallocate(fd, 0, size)
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, errno.EFBIG):
            raise SharedMemoryUnavailable(f"no room for {size >> 20} MiB in {SHM_DIR} ({exc})") from exc
        if exc.errno not in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL):
            raise


# ══════════════════════════════════════════════════════════════
#  One segment
# ══════════════════════════════════════════════════════════════

class Segment:
    """A mapped, named segment: its name, its mapping (handed over once), and who may unlink it.

    The segment keeps **no reference to the mapping** after :meth:`take_mapping`: the frame views
    own it and it goes away with the last of them (deferred close).
    """

    def __init__(self, name: str, size: int, mapping, created: bool, backing: str, unlinker=None, keeper=None):
        self.name = name
        self.size = int(size)
        self.created = bool(created)
        self.backing = backing
        self.unlinked = False
        self.unlink_error: Exception | None = None
        self._mapping = mapping
        self._unlinker = unlinker
        self._keeper = keeper            # Windows: a second mapping that keeps the *name* alive until unlink (see unlink)

    def take_mapping(self):
        mapping, self._mapping = self._mapping, None
        return mapping

    def unlink(self) -> bool:
        """Remove the name (creator only, idempotent). Existing mappings stay valid.

        Never raises: a failure is kept in :attr:`unlink_error` and logged, because unlink runs on
        release paths that must finish. Returns True if this call removed the name.
        """
        if not self.created or self.unlinked:
            return False
        self.unlinked = True
        keeper, self._keeper = self._keeper, None
        if keeper is not None:
            # A Windows name lives only while some handle is open: the owner's own mapping goes with its last view (the
            # store closes long before the reader attached), so this mapping is what keeps the block attachable until
            # every planned reader acknowledged it. Closing it is the Windows form of "remove the name".
            with contextlib.suppress(Exception):
                keeper.close()
        try:
            if self._unlinker is not None:
                self._unlinker()
        except FileNotFoundError:
            return False                 # somebody (a sweeper, the tracker) removed it already
        except Exception as exc:         # pragma: no cover - platform specific
            self.unlink_error = exc
            logger.warning("unlinking shared segment %s failed: %s", self.name, exc)
            return False
        return True


# ══════════════════════════════════════════════════════════════
#  Backend A: multiprocessing.shared_memory
# ══════════════════════════════════════════════════════════════

_TRACKER_LOCK = threading.Lock()


@contextlib.contextmanager
def _no_tracking(name: str):
    """Attach to ``name`` without telling resource_tracker (Python < 3.13, POSIX)."""
    from multiprocessing import resource_tracker
    wanted = {name, "/" + name}
    with _TRACKER_LOCK:
        original = resource_tracker.register

        def register(resource, rtype):
            if rtype == "shared_memory" and resource in wanted:
                return None
            return original(resource, rtype)

        resource_tracker.register = register
        try:
            yield
        finally:
            resource_tracker.register = original


def _check_shared_memory_internals() -> str | None:
    """``None`` if this Python's ``SharedMemory`` has the private attributes the adapter takes over."""
    from multiprocessing import shared_memory
    cls = shared_memory.SharedMemory
    for attr in ("_mmap", "_buf", "_fd", "_name"):
        if not hasattr(cls, attr):
            return f"SharedMemory has no {attr} (Python {sys.version.split()[0]})"
    return None


def _take_over(shm):
    """Move the mapping (and fd) out of a ``SharedMemory``; it keeps only its name."""
    mapping = shm._mmap
    view = shm._buf
    shm._buf = None
    shm._mmap = None
    if view is not None:
        view.release()                   # the memoryview was the stdlib's own, never exported
    fd = getattr(shm, "_fd", -1)
    if fd is not None and fd >= 0:
        shm._fd = -1
        os.close(fd)                     # the mapping keeps the pages; the fd is not needed
    return mapping


_ATTACH_ONLY = None


def _attach_only_class():
    """``SharedMemory`` whose ``unlink`` does nothing.

    The stdlib's ``SharedMemory.__init__`` calls ``self.unlink()`` when its own ``fstat``/``mmap``
    fails (``ENOMEM``, ``EMFILE``), also when it was only *attaching*: a reader short of memory or
    descriptors would remove the creator's segment before anyone acknowledged it.
    """
    global _ATTACH_ONLY
    if _ATTACH_ONLY is None:
        from multiprocessing import shared_memory

        class AttachOnly(shared_memory.SharedMemory):
            def unlink(self):
                return None

        _ATTACH_ONLY = AttachOnly
    return _ATTACH_ONLY


class SharedMemoryBackend:
    """:mod:`multiprocessing.shared_memory` with the lifetime and tracker adaptations above."""

    name = "shared_memory"

    def __init__(self):
        problem = _check_shared_memory_internals()
        if problem:
            raise SharedMemoryUnavailable(problem)
        if not IS_WINDOWS:
            problem = tmpfs_check()
            if problem:
                raise SharedMemoryUnavailable(problem)
        self.backing = BACKING_WINDOWS if IS_WINDOWS else BACKING_LINUX

    def create(self, name: str, size: int) -> Segment:
        from multiprocessing import shared_memory
        if not IS_WINDOWS:
            _check_room(size)
            ensure_descriptors()
        shm = shared_memory.SharedMemory(name=name, create=True, size=int(size))
        try:
            if not IS_WINDOWS:
                _fallocate(getattr(shm, "_fd", -1), int(size))
            mapping = _take_over(shm)
            keeper = _take_over(_attach_only_class()(name=name)) if IS_WINDOWS else None
        except BaseException:
            with contextlib.suppress(Exception):
                shm.unlink()
            raise
        return Segment(name, size, mapping, True, self.backing, shm.unlink, keeper)

    def attach(self, name: str, size: int) -> Segment:
        attach_only = _attach_only_class()
        if not IS_WINDOWS:
            ensure_descriptors()
        if IS_WINDOWS:
            shm = attach_only(name=name)
        elif sys.version_info >= (3, 13):
            shm = attach_only(name=name, track=False)
        else:
            with _no_tracking(name):
                shm = attach_only(name=name)
        mapping = _take_over(shm)
        if len(mapping) < size:
            raise SharedMemoryUnavailable(f"segment {name} is {len(mapping)} bytes, {size} expected")
        return Segment(name, size, mapping, False, self.backing)


# ══════════════════════════════════════════════════════════════
#  Backend B: mmap directly
# ══════════════════════════════════════════════════════════════

def _win_name_exists(name: str) -> bool:
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    k32.OpenFileMappingW.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k32.OpenFileMappingW(0x0004, False, name)        # FILE_MAP_READ
    if not handle:
        return False
    k32.CloseHandle(handle)
    return True


class MmapBackend:
    """``mmap`` only: no ``SharedMemory`` object, no tracker, no private attribute."""

    name = "mmap"

    def __init__(self):
        if not IS_WINDOWS:
            problem = tmpfs_check()
            if problem:
                raise SharedMemoryUnavailable(problem)
        self.backing = BACKING_WINDOWS if IS_WINDOWS else BACKING_LINUX

    def create(self, name: str, size: int) -> Segment:
        size = int(size)
        if IS_WINDOWS:
            if _win_name_exists(name):
                raise FileExistsError(errno.EEXIST, "shared segment exists", name)
            mapping = mmap.mmap(-1, size, tagname=name)
            return Segment(name, size, mapping, True, self.backing, None, mmap.mmap(-1, size, tagname=name))
        _check_room(size)
        ensure_descriptors()
        path = os.path.join(SHM_DIR, name)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            try:
                _fallocate(fd, size)
                os.ftruncate(fd, size)
                mapping = mmap.mmap(fd, size)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(path)
                raise
        finally:
            os.close(fd)
        return Segment(name, size, mapping, True, self.backing, lambda: os.unlink(path))

    def attach(self, name: str, size: int) -> Segment:
        size = int(size)
        if IS_WINDOWS:
            if not _win_name_exists(name):
                raise FileNotFoundError(errno.ENOENT, "no such shared segment", name)
            mapping = mmap.mmap(-1, size, tagname=name)
        else:
            ensure_descriptors()
            fd = os.open(os.path.join(SHM_DIR, name), os.O_RDWR)
            try:
                have = os.fstat(fd).st_size
                if have < size:
                    raise SharedMemoryUnavailable(f"segment {name} is {have} bytes, {size} expected")
                mapping = mmap.mmap(fd, size)
            finally:
                os.close(fd)
        return Segment(name, size, mapping, False, self.backing)


# ══════════════════════════════════════════════════════════════
#  Selection and cleanup
# ══════════════════════════════════════════════════════════════

BACKENDS = {"shared_memory": SharedMemoryBackend, "mmap": MmapBackend}
DEFAULT_BACKEND = "shared_memory"
#: ``HSI_SHM_BACKEND`` overrides the default (``shared_memory`` or ``mmap``).
ENV_BACKEND = "HSI_SHM_BACKEND"


def create_backend(name: str | None = None):
    """The requested backend, else the default; falls back to ``mmap`` if ``shared_memory`` cannot be adapted."""
    name = name or os.environ.get(ENV_BACKEND) or DEFAULT_BACKEND
    if name not in BACKENDS:
        raise ValueError(f"unknown shared-memory backend {name!r} (have {sorted(BACKENDS)})")
    try:
        return BACKENDS[name]()
    except SharedMemoryUnavailable as exc:
        if name != "shared_memory" or "tmpfs" in str(exc) or "RAM-only" in str(exc):
            raise
        logger.warning("shared_memory backend unusable (%s); using mmap", exc)
        return MmapBackend()


def sweep_orphans(shm_dir: str = SHM_DIR, alive=owner_alive, match=None) -> list:
    """Remove segments whose creator process is gone (Linux; a no-op on Windows).

    Run when the GUI starts and before an acquisition process is spawned. A segment of a live
    process - this one included - is never touched. ``match(name)`` narrows the sweep to some
    names (tests sweep only their own). Returns the names removed.
    """
    if IS_WINDOWS:
        return []                        # a name cannot outlive its handles there
    removed = []
    try:
        entries = os.listdir(shm_dir)
    except OSError:
        return removed
    for entry in entries:
        owner = parse_name(entry)
        if owner is None or (match is not None and not match(entry)) or alive(*owner):
            continue
        try:
            os.unlink(os.path.join(shm_dir, entry))
            removed.append(entry)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("cannot remove orphaned segment %s: %s", entry, exc)
    if removed:
        logger.info("removed %d orphaned shared-memory segment(s)", len(removed))
    return removed


def sweep_at_startup() -> list:
    """The sweep every process start does (the GUI, and later each acquisition process before it
    creates its first block): remove segments whose creator is gone. Never raises - a failed sweep
    must not stop the application - and does nothing where names cannot outlive their handles
    (Windows). Returns the names removed."""
    try:
        return sweep_orphans()
    except Exception as exc:                       # a permission problem, a odd /dev/shm: report, go on
        logger.warning("orphan sweep skipped: %s", exc)
        return []
