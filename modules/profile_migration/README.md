# Profile migration

## Overview
Every calibration of a camera is stored in, and read from, its camera profile only:

```
camera_profiles/<backend>/<model>_<serial>/
    profile.json   dark/   smile/   wavelength/   radiometric/   flatfield/   saturation/   reference_roi/
```

Each sub-folder holds only the files in use; a file a new one replaces moves to that folder's
`history/` (never deleted: cubes name the files they were corrected with).

Older versions kept files in `dark_frames/<backend>`, `smile_maps/<backend>`,
`calibration/wavelength/...` and `calibration/reference_roi`, and read them as a fallback. This
module moves them into the profiles once:

* backend with exactly one camera profile: a file the profile lacks is adopted (it is what was
  read as a fallback, so nothing changes); one the profile has goes to its `history/`;
* otherwise (camera unknown): `camera_profiles/<backend>/history/<older folder>/`;
* `calibration/wavelength/profile_<uuid>.json` (older "Save Default" copies) go to history and
  `active_wavelength` in `config/app.json` names the profile's `wavelength_bin<N>.json`;
* inside a profile: inactive radiometric references, flat-field profiles a newer one replaces,
  reference-ROI files other than the active one and darks without a temperature that one with a
  temperature supersedes move to `history/`.

The application runs it when a camera is opened (`ScanController`), so nothing is needed by hand.

## Requirements
None beyond the project.

## Stand-alone use
`python -m modules.profile_migration` lists what would move; `--apply` moves it (every backend).

## Embedding in an application
```python
from modules.profile_migration import migrate_camera
moves = migrate_camera(project_root, camera_profile, config_store)
```

## Data formats / conventions
History names: `<stem>.<YYYYmmdd-HHMMSS><ext>` (file modification time), `_<n>` added when taken.

## API summary
`migrate_camera(project_root, profile, config_store=None, dry_run=False)`,
`migrate_project(project_root, profiles_folder, config_store=None, dry_run=False)`,
`tidy_profile(profile, dry_run=False)` - each returns the list of `Move(source, target, reason)`.

## Threading
Plain file moves on the calling thread, while nothing uses the files.

## Tests
`tests/test_profile_migration.py`.
