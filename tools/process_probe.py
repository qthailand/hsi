"""Small ``spawn`` targets for the Phase 2B.0 prerequisite tests (``tests/test_process_prereqs.py``).

They are module-level functions of an importable module because a spawned child imports its target by name.
Each sends one dict through ``conn`` and ends; nothing here belongs to the acquisition process itself.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAVY = ("PyQt5", "pyqtgraph", "qdarktheme", "sklearn")


def loaded_heavy() -> list:
    """Top-level names among :data:`HEAVY` that are in ``sys.modules``."""
    return sorted({name.split(".")[0] for name in sys.modules if name.split(".")[0] in HEAVY})


def clock(conn, samples: int = 5) -> None:
    """The child's ``perf_counter_ns`` taken ``samples`` times (the parent brackets them with its own)."""
    conn.send({"pid": os.getpid(), "ns": [time.perf_counter_ns() for _ in range(samples)]})


def imports(conn, modules) -> None:
    """Import ``modules`` as an acquisition process would; report what that loaded."""
    import importlib
    started = time.perf_counter()
    errors = {}
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as exc:                                  # reported, not raised: the test asserts
            errors[name] = f"{type(exc).__name__}: {exc}"
    conn.send({"heavy": loaded_heavy(), "errors": errors, "seconds": time.perf_counter() - started,
               "main_is_light": "hsi_app" not in sys.modules})


def echo(conn, blob) -> None:
    """Send back what was pickled to this child at spawn (arguments of ``Process`` are pickled)."""
    conn.send({"blob": blob, "type": type(blob).__name__, "heavy": loaded_heavy()})
