"""Settings for dark-reference storage, owned by the dark module."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DarkConfig:
    """How many frames a dark capture averages.

    Darks are stored in (and read from) the open camera's profile only,
    ``camera_profiles/<backend>/<model>_<serial>/dark`` (see :class:`modules.contracts.CameraProfile`).

    Attributes:
        dark_frame_n_frames: Frames averaged per dark capture.
    """

    dark_frame_n_frames: int = 50
