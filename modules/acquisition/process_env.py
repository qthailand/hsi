"""The environment an acquisition process starts with (Phase 2B).

The GUI caps its BLAS / OpenMP pools at 2 threads (``hsi_app``: ``OPENBLAS_NUM_THREADS``, ``MKL_NUM_THREADS``,
``OMP_NUM_THREADS``, set before numpy loads). A ``spawn``-ed child inherits ``os.environ`` as it is at
``Process.start()``, so without care the acquisition process would run with the GUI's cap - a number chosen for
the GUI, not measured for the engine. The cap is **not** a requirement of the acquisition process: it gets
whatever the policy below says, and the number is to be settled by benchmark.

Policy (:func:`acquisition_environment`), first match wins, per variable:

1. ``HSI_ACQ_BLAS_THREADS`` (a positive integer) set: that value for all three (the benchmark knob; nothing else
   to configure).
2. The GUI capped this process (``HSI_GUI_BLAS_CAP`` present): the value the GUI was started with
   (``HSI_ORIG_<NAME>``), or the variable removed when it had none - the libraries' own default.
3. Otherwise (not started through the GUI, e.g. a test or a tool): the variable as it is.

The child must have these *before* numpy loads, which for a spawned child means before its first import, so they
are put into the environment around ``Process.start()`` (:func:`child_environment`) rather than set by the child
itself. The marker variables themselves are removed from the child's environment.

Data conventions:
    ``acquisition_environment`` returns ``{NAME: str | None}``; ``None`` = remove the variable.

Threading:
    :func:`child_environment` serialises itself with a lock: ``os.environ`` is process-wide.
"""
from __future__ import annotations

import contextlib
import os
import threading

BLAS_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
ENV_ACQ_THREADS = "HSI_ACQ_BLAS_THREADS"
ENV_GUI_CAP = "HSI_GUI_BLAS_CAP"
ENV_ORIGINAL = "HSI_ORIG_"
_MARKERS = (ENV_GUI_CAP,) + tuple(ENV_ORIGINAL + name for name in BLAS_VARS)
_LOCK = threading.Lock()


def acquisition_threads(environ=None) -> int | None:
    """The explicit thread count for the acquisition process (``HSI_ACQ_BLAS_THREADS``), or ``None``."""
    environ = os.environ if environ is None else environ
    text = str(environ.get(ENV_ACQ_THREADS, "")).strip()
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value > 0 else None


def acquisition_environment(environ=None, threads: int | None = None) -> dict:
    """What to change in the environment of a child about to run the acquisition engine.

    Args:
        environ: The environment to read (default ``os.environ``).
        threads: Explicit thread count; overrides ``HSI_ACQ_BLAS_THREADS`` (``None`` = use the policy).

    Returns:
        ``{name: value or None}`` for the three BLAS variables and the marker variables (``None`` = remove).
    """
    environ = os.environ if environ is None else environ
    if threads is None:
        threads = acquisition_threads(environ)
    capped = ENV_GUI_CAP in environ
    out = {}
    for name in BLAS_VARS:
        if threads is not None:
            out[name] = str(int(threads))
        elif capped:
            out[name] = environ.get(ENV_ORIGINAL + name)         # None: the GUI was started without it
        elif environ.get(name) is not None:
            out[name] = environ[name]                             # unchanged
    for name in _MARKERS:
        out[name] = None
    return out


@contextlib.contextmanager
def child_environment(overrides: dict):
    """Apply ``overrides`` to ``os.environ`` for the duration of the block (put ``Process.start()`` inside).

    The previous values are restored afterwards, also on an exception; the GUI's own caps are untouched
    once the block ends.
    """
    with _LOCK:
        saved = {name: os.environ.get(name) for name in overrides}
        try:
            for name, value in overrides.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = str(value)
            yield
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


__all__ = ["BLAS_VARS", "ENV_ACQ_THREADS", "acquisition_environment", "acquisition_threads", "child_environment"]
