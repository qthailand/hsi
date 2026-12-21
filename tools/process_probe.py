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


# ── Phase 2B.2: peers that die at the worst moment (tests/test_display_ring.py) ──────────────

def ring_writer_dies_holding_lock(conn, lock, slot_bytes: int = 1 << 16) -> None:
    """A writer process: makes a ring, publishes 3 frames, then dies *holding the publication lock*.

    Protocol: sends ``{"handle", "epoch"}``; waits for ``"die"``; takes the lock and ends without releasing it.
    """
    import numpy as np
    from modules.acquisition.display_ring import DisplayRingWriter
    from modules.acquisition.shared_blocks import SharedBlockAllocator
    allocator = SharedBlockAllocator(session="pw", readers=1)
    ring = DisplayRingWriter.create(allocator, slot_bytes, lock)
    for k in range(3):
        ring.publish(np.full((8, 8), k + 1, np.uint16), 1.0, float(k))
    conn.send({"handle": ring.handle.encode(), "epoch": ring.epoch})
    conn.recv()
    lock.acquire(5.0)
    os._exit(0)


def reader_dies_holding_lock(conn, lock, epoch: int) -> None:
    """A reader process: makes its state block, then dies *holding the publication lock* (as if killed mid-pin).

    Protocol: sends the state block's handle; waits for ``"die"``; takes the lock and ends without releasing it.
    """
    from modules.acquisition.display_ring import create_reader_state
    from modules.acquisition.shared_blocks import SharedBlockAllocator
    block = create_reader_state(SharedBlockAllocator(session="pr", readers=0), epoch)
    conn.send(block.handle.encode())
    conn.recv()
    lock.acquire(5.0)
    os._exit(0)
