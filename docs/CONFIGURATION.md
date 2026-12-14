# Configuration — single source of truth

Settings are split into one JSON file per concern under `config/`. Every calibration (dark,
smile, wavelength, FWHM, radiometric, flat-field, saturation, reference ROI) lives only in the
open camera's profile, `camera_profiles/<backend>/<model>_<serial>/`, and each of its folders
keeps only the files in use: a replaced file moves to that folder's `history/`. Files of the
older folders (`dark_frames/`, `smile_maps/`, `calibration/`) are moved into the profile once
when the camera opens (`modules.profile_migration`; `python -m modules.profile_migration`
lists or, with `--apply`, moves them for every backend). The old `backend.json` is not used: no
runtime code reads or falls back to it. (How this layout came about:
[HISTORY.md](HISTORY.md), patch 4.)

config/app.json: format version, section filenames, baseline wavelength file,
and the selected persistent wavelength profile.
config/camera.json: backend, IDs, exposure, gain and startup hardware bin.
config/scan.json: stage type.
  scan_trim_extra_ms (optional, default 0): with GenICam, the recorded scan keeps only
  frames taken at constant stage speed (the controller's acceleration/deceleration time is
  cut off each end); this extra time in ms is cut off both ends as well.
  stage_device (optional): the stage controller to open, e.g.
  "/dev/serial/by-id/usb-XIMC_..._if00" (Linux; stays the same across reboots, unlike
  /dev/ttyACM0) or a libximc URI ("xi-com:..."). Missing or "" = the device libximc
  enumerates (Windows), else on Linux the first /dev/serial/by-id link naming XIMC.
config/processing.json: orientation, spectral resolution (bin width) and RGB targets.
  resolution: bin width in nm. resolution_source: "config" (default; always use resolution)
  or "fwhm" (bin width = fwhm_step_factor x the median FWHM saved for the camera setting,
  at least 2 spectral pixels; resolution is used when no matching FWHM is saved).
  fwhm_step_factor: default 1.0 (one bin per FWHM; 0.5 = Nyquist).
  wavelength_range_nm (optional): recorded wavelength range per camera backend, e.g.
  {"genicam": [900.0, 1650.0]}. Only the bins whose every pixel lies inside the range are
  binned, shown and recorded (the same bins as without a range, bit for bit); the raw
  spectrogram stays full sensor and the cube's wavelength list gives the kept bands. Missing,
  {} or null = the full calibrated range. Set it with the Wavelength Range box in the Scan
  window (saved for the next start only by main.py, and only after a change you made).
  Scan frame storage (all optional; docs/frame_storage.md):
  record_storage: "preallocated" (default: RAM reserved, touched and locked before the stage
  moves; Start shows "Preparing memory..." and Stop cancels it) or "dynamic" (one new array per
  frame, the earlier recorder, kept for A/B comparison).
  record_slot_policy: "strict" (default; no free slot = the scan stops and is kept as
  incomplete) or "best_effort" (that frame is allocated and counted as late).
  record_lock_policy: "preferred" (default; lock against swap what the limits allow, warn about
  the rest), "required" (a scan that cannot be locked does not start; for production after the
  stress test) or "off". record_max_locked_mib: most a scan may lock, 0 = half of the RAM; on
  Linux RLIMIT_MEMLOCK (ulimit -l, systemd LimitMEMLOCK=) lowers it.
  record_block_mib: smallest block, default 64 (a block holds at least 1 s of frames).
  record_margin: frames reserved beyond the expected scan time, default 0.10 (at least 1 s).
config/dark.json: capture frame count (darks are stored in the camera profile's dark/).
config/smile.json: empty (smile models are stored in the camera profile's smile/).
config/wavelength_base.json: base slope/intercept when no profile is selected (an older
calibration/wavelength/base.json is moved here at startup).
These are project-relative paths, independent of the shell working directory.

The existing AppConfig API remains the in-memory settings object. File reads
occur at startup; there is no file read/write inside the per-frame processing.
Missing files/fields, malformed values or a missing active calibration raise an
explicit error. If the camera/bin/orientation no longer matches the active profile
(for example the camera was changed in camera.json), the profile is not applied:
a warning is logged and wavelength_base.json is used, so the camera change always takes effect.
The selected profile's saved dimensions are checked against actual camera geometry.

Per camera setting: camera_profiles/<backend>/<model>_<serial>/wavelength/wavelength_bin<N>.json, written by
"Apply & Save for this setting". When the scan window starts streaming and after every
bin change, the file of the current backend and bin is used if its camera index,
orientation (raw_inverted) and frame size match; it takes precedence over the m/c above.
If there is no such file (or it does not match), the current m/c are kept and a warning
is logged.

Per camera setting: camera_profiles/<backend>/<model>_<serial>/wavelength/resolution_bin<N>.json, written by
"Save FWHM for this setting" in the FWHM / Spectral Resolution window (median FWHM in nm
over the measured lines). Used only when resolution_source is "fwhm": at stream start,
after every bin change and after a new FWHM is saved (deferred while a scan runs).
A missing, mismatching or invalid file falls back to resolution with a warning. The bin
width used is recorded in the scan metadata (resolution_nm, resolution_source, fwhm_nm).

## Calibration actions
Apply to HSI: session-only change at a worker frame boundary.
Save Profile: export a reusable JSON; it does not select a startup calibration.
Save as Default: apply, wait for worker success, then persist the selected profile.
Restart automatically loads its coefficients and hardware bin. Offline profiles
must use matching camera geometry and orientation; fitting a same-size image does
not establish camera identity. The profile source is the currently connected camera
when saving as default, so users must verify any imported profile belongs to it.

Save as Default stores no copy: app.json's active_wavelength names the camera profile's own
wavelength_bin<N>.json (the file "Apply & Save" just wrote; the one it replaced is in that
folder's history/). It writes the profile's hardware bin as default_bin into camera.json itself, so
camera.json is always the file to edit. (Older versions wrote a generated
camera_<id>.json and pointed app.json at it; such a file is used only until
camera.json is edited after it, and the next Save as Default points app.json back
at camera.json.) Older profile_<uuid>.json copies are moved to the camera
profile's wavelength/history/ when the camera opens. Failures are reported; a successful session apply can
remain active even if persistence fails. No fitting or coefficient updates occur
while scanning/dark capture. The existing m_base=m_fitted/hardware_bin convention
is retained, without additional bin-center offsets.

To clear an incompatible default, set active_wavelength to null in app.json;
the explicit wavelength_base.json calibration is then used. This does not restore a legacy file.

