"""Settings of the smile module (none at present)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SmileConfig:
    """Settings of the smile module.

    Smile models (``smile_model_bin<N>.npz``) are stored in (and read from) the open camera's
    profile only, ``camera_profiles/<backend>/<model>_<serial>/smile`` (see
    :class:`modules.contracts.CameraProfile`), so there is no folder to configure.
    """
