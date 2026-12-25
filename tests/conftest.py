"""Crash log for the test suite: Qt critical/fatal messages and faulthandler dumps go to a file.

A Qt ``qFatal`` or a native crash ends the process with exit code 3 (abort) before pytest can
report anything, and pytest's output capture swallows the message. The log file survives that;
its path is printed in the pytest header.
"""
import faulthandler
import os
import sys
import tempfile

import pytest
from PyQt5.QtCore import QtCriticalMsg, QtFatalMsg, qInstallMessageHandler

CRASH_LOG = os.path.join(tempfile.gettempdir(), "hsi_pytest_crash.log")
_log = None
_current = "(no test running)"


def _qt_message(mode, context, message):
    """Print like Qt's default handler; critical and fatal messages also go to the crash log."""
    sys.stderr.write(message + "\n")
    if mode in (QtCriticalMsg, QtFatalMsg):
        _log.write(f"[{_current}] Qt {'fatal' if mode == QtFatalMsg else 'critical'}: {message}\n")
        _log.flush()
        os.fsync(_log.fileno())


def pytest_configure(config):
    """Open the crash log, point faulthandler at it and install the Qt message handler."""
    global _log
    config.addinivalue_line("markers", "local_allocator: about process-local anonymous blocks "
                                       "(skipped when HSI_FRAME_ALLOCATOR=shared)")
    # the tests choose the mode themselves (process mode sets the variable), not the config of this machine
    os.environ.setdefault("HSI_ACQUISITION_MODE", "thread")
    _log = open(CRASH_LOG, "w", encoding="utf-8")
    faulthandler.enable(file=_log, all_threads=True)
    qInstallMessageHandler(_qt_message)


def pytest_report_header(config):
    lines = [f"crash log (Qt fatal messages, faulthandler dumps): {CRASH_LOG}"]
    if os.environ.get("HSI_FRAME_ALLOCATOR"):
        lines.append(f"frame allocator: {os.environ['HSI_FRAME_ALLOCATOR']} (HSI_FRAME_ALLOCATOR)")
    if os.environ.get("HSI_RECORDING_JOURNAL"):
        lines.append("recording journal: on, parity checked at every take_frames (HSI_RECORDING_JOURNAL)")
    return lines


@pytest.fixture(autouse=True)
def frame_allocator_mode(request, monkeypatch):
    """``HSI_FRAME_ALLOCATOR=shared`` runs the existing frame-storage tests on shared-memory blocks.

    The default allocator of every store is swapped for a :class:`SharedBlockAllocator`, so the
    recorder, stores, raw spectrogram and controller tests double as the Phase 2A regression
    (Dynamic and Local Preallocated stay the baseline: the variable unset changes nothing).
    A test that is about *local* anonymous blocks is marked ``local_allocator`` and skipped.
    """
    mode = os.environ.get("HSI_FRAME_ALLOCATOR", "")
    journal = os.environ.get("HSI_RECORDING_JOURNAL", "")
    if journal:
        # Phase 2A.4: every prepared recording also publishes a journal, and at take_frames the recording
        # rebuilt from it must equal the recorder's lists (scan_journal.verify_parity raises otherwise).
        from modules.acquisition import frame_store, scan_journal
        monkeypatch.setattr(frame_store, "DEFAULT_JOURNAL", scan_journal.JournalConfig(verify=True))
    if mode not in ("shared", "shared:mmap", "shared:shared_memory"):
        yield
        return
    if request.node.get_closest_marker("local_allocator"):
        pytest.skip("about process-local anonymous blocks")
    from modules.acquisition import frame_store, shared_blocks
    backend = mode.partition(":")[2] or None

    def factory(registry=frame_store.REGISTRY):
        return shared_blocks.SharedBlockAllocator(registry=registry, backend=backend, readers=0)

    monkeypatch.setattr(frame_store, "LocalBlockAllocator", factory)
    yield



def pytest_runtest_setup(item):
    """Remember the running test; re-point faulthandler (modules/camera/genicam.py re-enables it on stderr)."""
    global _current
    _current = item.nodeid
    faulthandler.enable(file=_log, all_threads=True)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Keep each phase's report on the item (``item.rep_setup``, ``item.rep_call``) so a fixture's
    teardown can see whether its test passed (used by the hardware report files)."""
    outcome = yield
    report = outcome.get_result()
    setattr(item, "rep_" + report.when, report)
