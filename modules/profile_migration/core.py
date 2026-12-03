"""Move calibration files of the older folders into camera profiles, and tidy profile folders.

Rules (see the package docstring for the folders):

* A backend with exactly one camera profile (``camera_profiles/<backend>/<name>/profile.json``)
  gets that backend's older files: a file the profile does not have becomes the profile's file
  (it is what the application read as a fallback until now, so nothing changes); a file the
  profile already has goes to the profile's ``history/`` as ``<stem>.<mtime><ext>``.
* Otherwise (no profile, or several: which camera made a file is unknown) the files go to
  ``camera_profiles/<backend>/history/<older folder>/``; nothing reads them any more.
* ``calibration/wavelength/profile_<uuid>.json`` (older "Save Default" copies) go to history; the
  startup default (``active_wavelength`` in ``config/app.json``) is pointed at the profile's own
  ``wavelength_bin<N>.json`` (adopted from the old copy when the profile has none).
* Inside a profile: radiometric references that are not active, flat-field profiles a newer one
  replaces, reference-ROI files other than the active one, and darks without a temperature that a
  dark with one supersedes move to their folder's ``history/``.

Nothing is deleted except empty older folders.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from modules.contracts import CameraProfile

logger = logging.getLogger(__name__)

__all__ = ["Move", "migrate_project", "migrate_camera", "tidy_profile", "LEGACY_FOLDERS"]

#: Older per-backend folders (relative to the project) -> camera-profile sub-folder.
LEGACY_FOLDERS = {
    "dark_frames": "dark",
    "smile_maps": "smile",
    "calibration/wavelength": "wavelength",
}
#: Folder of the older reference-ROI store (one for all cameras).
LEGACY_REFERENCE_ROI = "calibration/reference_roi"
#: Older "Save Default" wavelength copies.
_DEFAULT_COPY = re.compile(r"^profile_[0-9a-f]{32}\.json$")
_DARK_TAGGED = re.compile(r"^(dark_b\d+_e[\d.]+_g[\d.]+)_t[+-]\d+\.npz$")
HISTORY = "history"


@dataclass(frozen=True)
class Move:
    """One file or folder moved (or, in a dry run, to be moved).

    Attributes:
        source: Where it was.
        target: Where it goes.
        reason: Why, e.g. ``"adopted"``, ``"replaced"``, ``"camera unknown"``.
    """

    source: Path
    target: Path
    reason: str

    def __str__(self) -> str:
        return f"{self.source} -> {self.target} ({self.reason})"


class _Mover:
    """Collects moves; performs them unless ``dry_run``."""

    def __init__(self, dry_run: bool):
        self.dry_run = dry_run
        self.moves: List[Move] = []
        self._taken = set()

    def free(self, target: Path) -> Path:
        """``target``, or ``<stem>_<n><suffix>`` when that name is taken (on disk or in this run)."""
        candidate, n = target, 1
        while candidate.exists() or candidate in self._taken:
            candidate = target.with_name(f"{target.stem}_{n}{target.suffix}")
            n += 1
        return candidate

    def move(self, source: Path, target: Path, reason: str) -> Optional[Move]:
        target = self.free(target)
        self._taken.add(target)
        entry = Move(source, target, reason)
        if not self.dry_run:
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source), str(target))
            except OSError as exc:
                logger.warning("Not moved: %s: %s", entry, exc)
                return None
            logger.info("Calibration file moved: %s", entry)
        self.moves.append(entry)
        return entry


def _stamp(path: Path) -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(path.stat().st_mtime))


def _history_name(folder: Path, path: Path) -> Path:
    """``<folder>/history/<stem>.<mtime><suffix>`` (the name ``CalibrationStore.backup`` uses)."""
    return folder / HISTORY / f"{path.stem}.{_stamp(path)}{path.suffix}"


def _profiles_of(profiles_folder: Path, backend: str) -> List[Path]:
    root = profiles_folder / backend
    return sorted(p for p in root.iterdir() if (p / "profile.json").is_file()) if root.is_dir() else []


def _remove_empty(folder: Path, stop: Path) -> None:
    """Remove ``folder`` and then its parents while they are empty, up to (not including) ``stop``."""
    folder, stop = folder.resolve(), stop.resolve()
    while folder != stop and stop in folder.parents:
        try:
            folder.rmdir()
        except OSError:
            return
        folder = folder.parent


def _files(folder: Path):
    """Files directly in ``folder`` (no sub-folders), sorted."""
    return sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []


def _dark_superseded(name: str, names) -> bool:
    """True when ``name`` is a dark without temperature and ``names`` hold one of its combination with one."""
    if not name.endswith(".npz") or "_t" in name[name.rfind("_g"):]:
        return False
    stem = name[:-4]
    return any((m := _DARK_TAGGED.match(other)) is not None and m.group(1) == stem for other in names)


def _adopt_or_archive(mover: _Mover, source_folder: Path, target_folder: Path) -> None:
    """Move the files of one older folder into one profile folder (see the module rules)."""
    own_names = {p.name for p in _files(target_folder)}
    incoming = _files(source_folder)
    for path in incoming:
        if path.suffix == ".tmp":
            continue
        replaced = path.name in own_names
        if target_folder.name == "dark":
            replaced = replaced or _dark_superseded(path.name, own_names | {p.name for p in incoming})
        if replaced:
            mover.move(path, _history_name(target_folder, path), "replaced by the profile's file")
        else:
            mover.move(path, target_folder / path.name, "adopted (was read as a fallback)")
            own_names.add(path.name)
    for path in _files(source_folder / HISTORY):
        mover.move(path, target_folder / HISTORY / path.name, "history")


def _archive_all(mover: _Mover, source_folder: Path, target_folder: Path, reason: str) -> None:
    for path in sorted(source_folder.rglob("*")):
        if path.is_file():
            mover.move(path, target_folder / path.relative_to(source_folder), reason)


def _default_copies(project_root: Path, backend: str) -> List[Path]:
    """Older ``profile_<uuid>.json`` copies made for ``backend``."""
    found = []
    for path in _files(project_root / "calibration" / "wavelength"):
        if not _DEFAULT_COPY.match(path.name):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if str(data["compatibility"]["camera_backend"]).lower() == backend:
                found.append(path)
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("Older wavelength default %s cannot be read; left in place", path)
    return found


def _migrate_default_copies(mover: _Mover, project_root: Path, backend: str, profile: Optional[CameraProfile],
                            config_store, history: Path) -> None:
    """Archive the ``profile_<uuid>.json`` copies of ``backend``; repoint ``active_wavelength``."""
    copies = _default_copies(project_root, backend)
    if not copies:
        return
    active = None
    manifest = None
    if config_store is not None:
        try:
            manifest = json.loads(Path(config_store.manifest).read_text(encoding="utf-8-sig"))
            name = manifest.get("active_wavelength")
            active = (project_root / name).resolve() if name else None
        except (OSError, ValueError):
            manifest = None
    new_active = None
    for path in copies:
        is_active = active is not None and path.resolve() == active
        if is_active and profile is not None:
            camera_bin = int(json.loads(path.read_text(encoding="utf-8-sig"))["compatibility"]["camera_bin"])
            own = profile.wavelength_folder / f"wavelength_bin{camera_bin}.json"
            if own.exists() or mover.dry_run and any(m.target == own for m in mover.moves):
                new_active = own
                mover.move(path, _history_name(profile.wavelength_folder, path), "older default copy")
            else:
                mover.move(path, own, "older default copy adopted as the profile's file")
                new_active = own
            continue
        target = (_history_name(profile.wavelength_folder, path) if profile is not None
                  else history / "calibration_wavelength" / path.name)
        mover.move(path, target, "older default copy")
        if is_active:
            new_active = None
    if active is not None and any(p.resolve() == active for p in copies) and not mover.dry_run:
        try:
            config_store.set_active_wavelength(new_active)
            logger.info("Startup wavelength default now %s", new_active or "the base m/c")
        except (OSError, ValueError) as exc:     # e.g. camera_profiles outside the project
            logger.warning("Startup wavelength default not repointed (%s); using the base m/c", exc)
            config_store.set_active_wavelength(None)


def _migrate_reference_roi(mover: _Mover, project_root: Path, backend: str,
                           profile: Optional[CameraProfile], history: Path) -> None:
    """Move the older reference-ROI files whose camera is ``backend``."""
    folder = project_root / LEGACY_REFERENCE_ROI
    if not folder.is_dir():
        return
    try:
        active_name = json.loads((folder / "active.json").read_text(encoding="utf-8")).get("active_profile")
    except (OSError, ValueError, AttributeError):
        active_name = None
    target = profile.reference_roi_folder if profile is not None else None
    take_active = target is not None and not (target / "active.json").exists()
    for path in _files(folder):
        if path.name == "active.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if str(data["compatibility"]["camera_backend"]).lower() != backend:
                continue
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if take_active and path.name == active_name:
            mover.move(path, target / path.name, "active reference ROI adopted")
            mover.move(folder / "active.json", target / "active.json", "active reference ROI adopted")
        elif target is not None:
            mover.move(path, target / HISTORY / path.name, "reference ROI not active")
        else:
            mover.move(path, history / "reference_roi" / path.name, "camera unknown")


def migrate_camera(project_root, profile: CameraProfile, config_store=None, dry_run: bool = False) -> List[Move]:
    """Move the older files of ``profile``'s backend (see the module rules) and tidy ``profile``.

    Called when a camera is opened; does nothing once the older folders are gone.

    Args:
        project_root: Folder holding ``dark_frames``, ``smile_maps`` and ``calibration``.
        profile: The open camera's profile (its ``profile.json`` already written).
        config_store: The ``modules.configuration.ConfigStore`` whose ``active_wavelength`` is
            repointed, or ``None``.
        dry_run: Only report what would be moved.

    Returns:
        The moves done (or planned).
    """
    project_root = Path(project_root)
    backend = profile.backend
    profiles_folder = profile.root.parent.parent
    sole = [p.resolve() for p in _profiles_of(profiles_folder, backend)] == [profile.root.resolve()]
    target = profile if sole else None
    history = profiles_folder / backend / HISTORY
    mover = _Mover(dry_run)
    for legacy, sub in LEGACY_FOLDERS.items():
        source = project_root / legacy / backend
        if not source.is_dir():
            continue
        if target is not None:
            _adopt_or_archive(mover, source, getattr(target, f"{sub}_folder"))
        else:
            _archive_all(mover, source, history / legacy.replace("/", "_"), "camera unknown")
        if not dry_run:
            _remove_empty(source / HISTORY, project_root)
            _remove_empty(source, project_root)
    _migrate_default_copies(mover, project_root, backend, target, config_store, history)
    _migrate_reference_roi(mover, project_root, backend, target, history)
    if not dry_run:
        _remove_empty(project_root / LEGACY_REFERENCE_ROI, project_root)
        if not any(p.name != "base.json" for p in (project_root / "calibration" / "wavelength").glob("*")):
            _remove_empty(project_root / "calibration" / "wavelength", project_root)
    mover.moves.extend(tidy_profile(profile, dry_run=dry_run))
    return mover.moves


def tidy_profile(profile: CameraProfile, dry_run: bool = False) -> List[Move]:
    """Move what ``profile``'s folders no longer use into their ``history/`` (see the module rules)."""
    from modules.flatfield import FlatFieldStore
    from modules.radiometric import RadiometricReferenceStore
    from modules.reference_roi import ReferenceROIStore
    moves: List[Move] = []
    mover = _Mover(dry_run)
    names = {p.name for p in _files(profile.dark_folder)}
    for name in sorted(names):
        if _dark_superseded(name, names):
            path = profile.dark_folder / name
            mover.move(path, _history_name(profile.dark_folder, path), "superseded by a dark with a temperature")
    moves.extend(mover.moves)
    radiometric = RadiometricReferenceStore(profile.radiometric_folder)
    moves += [Move(radiometric.folder / i, radiometric.history_folder / i, "radiometric reference not active")
              for i in radiometric.archive_inactive(dry_run=dry_run)]
    flatfield = FlatFieldStore(profile.flatfield_folder)
    moves += [Move(flatfield.folder / i, flatfield.history_folder / i, "flat-field replaced by a newer one")
              for i in flatfield.archive_replaced(dry_run=dry_run)]
    roi = ReferenceROIStore(profile.reference_roi_folder)
    moves += [Move(roi.folder / p.name, roi.folder / roi.HISTORY / p.name, "reference ROI not active")
              for p in roi.archive_unused(dry_run=dry_run)]
    return moves


def migrate_project(project_root, profiles_folder, config_store=None, dry_run: bool = False) -> List[Move]:
    """Migrate every backend found in the older folders (the stand-alone tool).

    A backend with one camera profile is migrated into it (:func:`migrate_camera`); the files of
    any other backend go to ``camera_profiles/<backend>/history/``.
    """
    project_root, profiles_folder = Path(project_root), Path(profiles_folder)
    backends = set()
    for legacy in LEGACY_FOLDERS:
        folder = project_root / legacy
        if folder.is_dir():
            backends |= {p.name.lower() for p in folder.iterdir() if p.is_dir() and p.name != HISTORY}
    for path in _files(project_root / "calibration" / "wavelength"):
        try:
            backends.add(str(json.loads(path.read_text(encoding="utf-8-sig"))["compatibility"]["camera_backend"]).lower())
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if profiles_folder.is_dir():
        backends |= {p.name for p in profiles_folder.iterdir() if p.is_dir()}
    moves: List[Move] = []
    for backend in sorted(backends):
        profiles = _profiles_of(profiles_folder, backend)
        if len(profiles) == 1:
            info = json.loads((profiles[0] / "profile.json").read_text(encoding="utf-8-sig"))
            profile = CameraProfile(profiles[0], backend, info.get("model"), info.get("serial"))
            moves += migrate_camera(project_root, profile, config_store, dry_run)
            continue
        for path in profiles:
            info = json.loads((path / "profile.json").read_text(encoding="utf-8-sig"))
            moves += tidy_profile(CameraProfile(path, backend, info.get("model"), info.get("serial")), dry_run)
        mover = _Mover(dry_run)
        history = profiles_folder / backend / HISTORY
        for legacy in LEGACY_FOLDERS:
            source = project_root / legacy / backend
            if source.is_dir():
                _archive_all(mover, source, history / legacy.replace("/", "_"), "camera unknown")
                if not dry_run:
                    _remove_empty(source / HISTORY, project_root)
                    _remove_empty(source, project_root)
        _migrate_default_copies(mover, project_root, backend, None, config_store, history)
        _migrate_reference_roi(mover, project_root, backend, None, history)
        moves += mover.moves
    if not dry_run:
        for legacy in list(LEGACY_FOLDERS) + [LEGACY_REFERENCE_ROI, "calibration"]:
            _remove_empty(project_root / legacy, project_root)
    return moves
