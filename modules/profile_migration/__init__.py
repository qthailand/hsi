"""One place for every calibration: move older files into camera profiles, keep only what is used.

Every calibration of a camera lives in its profile, ``camera_profiles/<backend>/<model>_<serial>/``
(:class:`modules.contracts.CameraProfile`), and each sub-folder holds only the files in use;
replaced ones are in its ``history/``. Older versions kept files elsewhere (``dark_frames/<backend>``,
``smile_maps/<backend>``, ``calibration/wavelength/...``, ``calibration/reference_roi``) and read
them as a fallback. This package moves those files into the profiles once and tidies profile
folders (:mod:`.core` lists the rules):

* :func:`migrate_camera` - the application calls it when a camera is opened;
* :func:`migrate_project` - every backend at once (``python -m modules.profile_migration``);
* :func:`tidy_profile` - only the profile's own folders.

Nothing is deleted except older folders left empty.

Threading:
    Plain file moves on the calling thread; run while no scan or calibration window uses the files.

Example:
    >>> from modules.profile_migration import migrate_project
    >>> moves = migrate_project('.', 'camera_profiles', dry_run=True)   # doctest: +SKIP
    >>> print(*moves, sep='\n')                                          # doctest: +SKIP
"""
from .core import LEGACY_FOLDERS, Move, migrate_camera, migrate_project, tidy_profile

__all__ = ["Move", "migrate_camera", "migrate_project", "tidy_profile", "LEGACY_FOLDERS"]
__requires__ = ("contracts", "flatfield", "radiometric", "reference_roi")
__widgets__ = ()
