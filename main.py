"""HSI System entry point.

This file is **light on purpose**: with the ``spawn`` start method (Windows and the acquisition process of
Phase 2B) every child process re-imports the ``__main__`` module, here ``main.py``. If it imported Qt,
sklearn, pyqtgraph or qdarktheme at the top (as it used to), each child would load all of them, print and
configure logging again. The application itself is :mod:`hsi_app`; this module only starts it::

    python main.py

For code and tests that use ``import main`` the names of :mod:`hsi_app` (``install_excepthook``,
``apply_app_icon``, ``_reporter`` ...) are still reachable here: reading, assigning and deleting one of them
is forwarded to :mod:`hsi_app` (which is imported on first use).
"""
from __future__ import annotations

import importlib
import sys
import traceback
import types

_APP_MODULE = "hsi_app"
_OWN = frozenset({"main", "importlib", "sys", "traceback", "types", "annotations"})


def _app() -> types.ModuleType:
    return importlib.import_module(_APP_MODULE)


def main() -> None:
    """Start the application (imports the GUI stack here, not at import of this module)."""
    _app().main()


class _EntryModule(types.ModuleType):
    """This module, forwarding every name it does not define to :mod:`hsi_app`."""

    def __getattr__(self, name):                          # only reached when the name is not here
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(_app(), name)

    def __setattr__(self, name, value):
        if name in _OWN or (name.startswith("__") and name.endswith("__")):
            super().__setattr__(name, value)
        else:
            setattr(_app(), name, value)

    def __delattr__(self, name):
        if name in _OWN or (name.startswith("__") and name.endswith("__")):
            super().__delattr__(name)
        else:
            delattr(_app(), name)


sys.modules[__name__].__class__ = _EntryModule


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        input("Press Enter...")
