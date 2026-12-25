# modules/acquisition

Frame acquisition and scan bookkeeping for a pushbroom spectrograph: one camera is run
through *fetch -> dark/hot-pixel -> orientation -> Smile -> spectral binning -> record* and
the results go to a sink (plain callbacks) or to Qt signals. The engine, recorder and
session are Qt-free.

## Overview

| Class | Qt? | Role |
|-------|-----|------|
| `AcquisitionEngine` | no | the pipeline; run `run_until_stopped` on your own thread |
| `AcquisitionSink` | no | base class with no-op callbacks (`frame`, `correction_status`, `sharpness`, `snapshot`, `processed_frame`, `error`, `bin_applied`, `bin_failed`, `params_applied`, `params_failed`, `wavelength_applied`, `wavelength_failed`, `wavelength_range_applied`, `wavelength_range_failed`) |
| `CameraPreviewThread` | yes | the engine on a `QThread`; sink callbacks become signals |
| `ScanRecorder` | no | thread-safe "record every frame" buffers (owned by the engine) |
| `SaturationTracker` | no | per-frame raw saturation: basic detection (counts, peak, mailbox) on every frame, the full mask on/off, level evidence, cost meter (owned by the engine) |
| `ScanSession` / `ScanOutcome` | no | GUI-independent scan state machine |
| `StageProfiler` | no | running per-stage timing |
| `CorrectionStatusDisplay` | yes | two `StatusCard`s (Dark, Smile) fed by the status dict |

## Requirements

numpy and a camera backend from `modules.camera` (passed in). Declared dependencies
(`__requires__`): `dark`, `frame_exchange`, `preprocessing`, `saturation_mask`, `sharpness`, `smile`,
`spectral_processing`, `status_card`. PyQt5 is needed only for `CameraPreviewThread` and
`CorrectionStatusDisplay`; `import modules.acquisition` does not import it.

## Stand-alone use

Headless check, no GUI:

```
python -m modules.acquisition --backend poa --seconds 5 --gain 1 --exposure-ms 10 --bin 1 --record
```

It runs the full pipeline and prints display frames, fps, output shape, recorded frame
count, number of spectral bins, sharpness and errors; exit code 1 if no frame arrived.
Other options: `--index`, `--m`, `--c`, `--resolution`. There is no GUI launcher.

## Embedding

### Headless engine with a sink

```python
import threading
from types import SimpleNamespace
from modules.camera import create_backend
from modules.acquisition import AcquisitionEngine, AcquisitionSink

config = SimpleNamespace(camera_backend="poa", camera_index=0, cti_path=None,
                         default_gain=1, default_exposure_ms=10, default_bin=1,
                         m=0.2903, c=399.791, resolution=2.0,      # nm/px at bin 1, nm, nm per bin
                         smile_map_folder=".", preprocessing_backend="auto")

class Print(AcquisitionSink):                 # called on the WORKER thread
    def frame(self, frame, fps, timestamp):
        print(frame.shape, round(fps))
    def error(self, message):
        print("error:", message)

engine = AcquisitionEngine(create_backend(config), config, sink=Print())
worker = threading.Thread(target=engine.run_until_stopped, daemon=True)
worker.start()
engine.request_params(100, 20.0)              # gain, exposure in ms (queued)
engine.set_recording(True)                    # record EVERY frame from now on
...
engine.set_recording(False)
frames = engine.take_recorded_frames()        # list of (slit, wavelength_bin) uint16
engine.request_stop(); worker.join()
```

### Qt: `CameraPreviewThread`

```python
from modules.acquisition import CameraPreviewThread, CorrectionStatusDisplay

status_display = CorrectionStatusDisplay(parent_widget)   # .dark / .smile cards
thread = CameraPreviewThread(create_backend(config), config)
thread.frame_ready.connect(viewer.set_frame)            # (frame, fps, timestamp), newest only, <= 30/s
thread.sharpness_ready.connect(sharpness_panel.set_value)
thread.correction_status.connect(status_display.update_status)
thread.error.connect(show_error)
thread.start()
...
thread.stop()                                           # True when finished within 2 s
```

Other signals: `snapshot_ready(object)`, `processed_frame_ready(object)` (answer to
`request_processed_frame()`: the preprocessed frame before spectral binning), `bin_applied(int)`, `bin_failed(int, str)`,
`params_applied()`, `params_failed(str)`, `wavelength_applied(object)`, `wavelength_failed(object, str)`,
`wavelength_range_applied(object)` (the bins in use, after every binner fit and range change),
`wavelength_range_failed(object, str)`,
`saturation_ready(object)` (reserved, not emitted yet). The host owns the thread and must
call `stop()` before closing.

### `ScanSession`

```python
from modules.acquisition import ScanSession

session = ScanSession()
session.begin()                              # PREVIEW -> SCANNING, buffers cleared
thread.set_recording(True)                   # arm the worker, move the stage ...
thread.set_recording(False)
outcome = session.finish(thread.take_recorded_frames(), thread.take_recorded_raw())
if outcome.kind == "cube":                   # also "empty", "reference", "reference_failed"
    build_cube(outcome.images)               # modules.cube_io, shape (slit, scan, wavelength)
# on motion failure: session.fail() discards the scan
```

## Data conventions

* Sensor frame `(slit, spectral_pixel)` `uint16`; binned frame `(slit, wavelength_bin)`;
  a cube is `(slit, scan, wavelength)`.
* Exposure in milliseconds, gain in vendor units, wavelengths in nm.
* With Keep Spectrogram (`set_keep_spectrogram(True)`) the raw frames are recorded too,
  index-aligned with the binned ones; `take_recorded_*` return lists the caller owns.
* Dark capture mode (`set_dark_capture_mode`) skips corrections and delivers raw frames.
* Wavelength range (`set_wavelength_range` before start, `request_wavelength_range` in preview):
  only the bins whose every spectral pixel lies inside `(lo, hi)` nm are binned, displayed and
  recorded, as a subset of the full bin grid (bit-identical to the same bins without a range).
  The sensor frame stays full width (dark, Smile, Grab and raw spectrogram are unaffected); the
  range is kept in nm and resolved again after every bin/calibration/bin-width change; changes are
  refused while scanning; `wavelength_range_metadata()` gives the kept slice for the scan metadata.

## API summary

* `AcquisitionEngine(backend, config=None, sink=None, profile=True)`: `run_until_stopped`,
  `request_stop`, `request_params(gain, exposure_ms)`, `request_bin(n)`,
  `request_wavelength(profile)`, `set_wavelength_lookup(lookup)` (stored calibration per bin, used at
  start and after every bin change; with none for the bin the previous m/c is kept and reported on the
  Wavelength card and in `calibration_provenance()`, never silently), `set_smile_setting_check(check)`
  (a Smile model measured at another camera setting is not applied; one that records none is applied
  as "setting unverified"), `calibration_provenance()` (wavelength source / file / m, c and the
  calibration warnings in effect, part of `correction_info()` and so of the cube header), `set_resolution_lookup(lookup)` / `request_resolution_reload()`
  (stored FWHM per bin as the bin width when `config.resolution_source == "fwhm"`: `fwhm_step_factor`
  × FWHM, at least 2 spectral pixels; `config.resolution` when there is none), `binning_info()`
  (bin width in use and its source, stored in the scan metadata), `request_snapshot(id)`, `request_processed_frame()`, `request_smile_model(path)`,
  `set_recording`, `set_scanning`, `set_keep_spectrogram`, `set_raw_inverted`,
  `set_dark_capture_mode`, `recorded_count`, `live_recorded_frames`, `take_recorded_frames`, `line_rate_info` (the line rate the frames just taken reached: `line_rate_hz`, `line_rate_source`, `frames`, `frames_missing`, `camera_hz`; also logged as `Scan line rate:`), `take_recorded_raw`,
  `binner_n_bins`, `binner_lambda_out`, `set_wavelength_range(range)`, `request_wavelength_range(range)`,
  `wavelength_range`, `wavelength_range_pending`, `wavelength_range_metadata()`.
* Saturation level: the **measured** level of a verified saturation profile
  (`modules.saturation_profile.ProfileLevelSource` on `config.camera_profile.saturation_folder`,
  for the active camera, pixel format, bits, bin and a gain inside the verified range). No
  verified profile: every frame is *not checked*. The nominal full scale (`camera_bit_info`) is
  never used for clipping. The profile is read when the configuration changes, not per frame;
  `reload_saturation_profile()` reads it again after a save.
* Saturation measurement through the engine (`saturation_measure.py`): `start_raw_tap(count, target,
  skip)` / `stop_raw_tap()` hand copies of the next raw frames read with `target` `(bin, gain,
  exposure_ms)` applied and nothing pending (after `skip` settling frames) to a `RawTap`; the frames
  still go through the pipeline unchanged. `params_pending` / `bin_pending` say whether a request
  is still queued. `EngineFrameSource` is the `modules.saturation_profile.FrameSource` on a
  running engine: `apply` uses the engine's own requests and waits until they are applied, `grab`
  waits on a tap, `snapshot()` / `restore(snapshot)` put bin, gain and exposure back and return
  the problems (`[]`: restored). The Scan controller also checks the calibration state (dark
  file, Smile / keystone model, wavelength profile, corrections in effect) and keeps scans and dark
  captures locked until it is back.
* Basic saturation detection (always on, no mask): every acquired raw frame is counted before any
  correction against that level (`modules.saturation_mask.RawCounter`: clipped `raw >= level`
  and near `raw >= 0.98 level` in one pass, profile span `sat_count`; kernels warmed up before the
  first frame). `latest_raw_saturation()` is its mailbox (`RawSaturationStats`: the newest frame's
  counts, level and provenance, and since the last reset the peak clipped / near share, the frames
  that clipped, checked / not-checked frames: `window_status` `checked` / `partial` /
  `not_checked`); `reset_saturation_peak()` resets it (Start scan does too). The Scan window's
  Clipped tile reads it at its refresh rate; nothing is queued per frame. `saturation_scan_info()`
  adds the same over the recorded frames (`raw_*`, `count_ms`), logged in `Scan saturation:`.
  `take_recorded_raw_counts()` gives each kept frame's `RawCount` (clipped, near, level, pixels,
  profile id; `None` = not checked) after the recorder's trim; `scan_saturation_metadata()` turns
  them into the cube-header `saturation_*` keys (a level change during the scan is reported as
  mixed).
  Full tracking reuses the count as its fast path (a frame counted clean is not read again).
* Saturation tracking (`config.saturation_tracking`, off by default; the Camera panel's *Track
  Saturation* box): `set_saturation_tracking(on)`, `saturation_tracking`, `latest_saturation()` (newest
  frame's `SaturationLatest`: a mailbox the GUI reads when it wants, nothing queued per frame),
  `saturation_live_info()` (last 2 s: mask ms, worker ms per frame, share of the camera's frame
  period), `saturation_scan_info()` (the same over the recording), `take_recorded_saturation()` (one
  `modules.saturation_mask.SaturationRecord` per frame `take_recorded_frames` returned, `None` = not
  checked; logged as `Scan saturation:`). A frame is checked with the dark-reference snapshot, switch,
  orientation and model its intensities used (`PreprocessingRuntime.last_prepared`), the same binner
  and keystone row crop; it is *not checked* when tracking is off, when the backend corrects its own
  frames, or when there is no verified saturation profile for the configuration. The level
  is asked again when the frame dtype, bin, gain, `info.bit_depth` / `info.image_format` change, after a
  bin or parameter change, a restart or a saved profile, and one second after a failed lookup; every
  scan keeps the levels it was checked against with their provenance and profile id
  (`saturation_scan_info()['levels']`) and the
  reasons frames were not (`['not_checked']`). Live and scan info give the mask's *overhead* apart
  from the whole frame's *load*, and say whether the frame period was `reported` by the camera or
  `measured` (an estimate). Profile spans: `sat_total`, `sat_detect`, `sat_hot`, `sat_remap`,
  `sat_bin`, `sat_pack`. `latest_saturation()` is the newest *tracked* frame: a viewer that draws a
  mask over a displayed frame must pair the two by frame identity, never by reading the display
  mailbox and this one separately.
* `ScanRecorder`: `set_recording(active, factors=None)`, `set_min_stamp`, `offer(..., saturation=None,
  raw_count=None)`, `count`, `live_frames`, `take_frames`, `take_raw`, `take_saturation` / `take_raw_counts`
  (the kept frames' records and counts, trimmed with them), `factors`, `factor_error`. Armed with `factors` (`(slit, bins)` float32,
  e.g. radiometric factors; `engine.set_recording(True, start_ns, factors=F)`), every recorded frame is
  stored as `float32(frame) * factors` (a new array, outside the lock); the offered frame (displayed,
  sharpness) is not changed. The factors are latched for the whole recording; a frame of another
  shape is recorded in counts and noted in `factor_error`.
  Preallocated recordings (`record_storage = "preallocated"`, the default): `prepare(storage)` hands over
  a `frame_store.PreparedStorage` that the next arming consumes; the worker then records each frame as
  one transaction, `begin(stamp, keep_raw)` -> write into `tx.binned_out` (`process_binned(out=...)`)
  -> `commit(tx, frame, raw, saturation=, raw_count=, stamp=, frame_id=)` or `abort(tx)`. A disarm or
  re-arm meanwhile drops the whole frame; slots are never reused; committed frames are read-only views.
  No free slot: `strict` stops the recording (`stop_reason`; the controller keeps the scan as
  incomplete), `best_effort` allocates that frame (`late_frames`). `take_frames` also closes the storage
  (unlock, deferred close) and fills `last_storage_report` (blocks, lock status, recorder latency
  p50..max, also while a block was being added). `offer` stays the dynamic A/B baseline.
* `frame_store` (RAM-resident storage, see `docs/frame_storage.md`): `make_plan`, `estimate_memory`,
  `capacity_problem`, `max_seconds`, `with_budget`, `prepare_storage(plan, cancel=, progress=)`,
  `PreparedStorage`, `FrameStore`, `LocalBlockAllocator` (anonymous `mmap`, no file), `REGISTRY`
  (mappings alive), `LockBudget` (`mlock` / `VirtualLock`). `memory_guard`: `memlock_limit`,
  `swap_info`, `counters` (faults, swap in/out, `VmLck`), `gpu_memory`. Engine: `prepare_recording`,
  `recording_layout`, `recording_stop_reason`, `memory_report`; the `Scan memory:` log line follows
  `Scan saturation:`. `thread.MemoryPreparation`: background preparation with queued signals.
* `ScanSession`: `begin`, `finish`, `fail`, `set_error`, `start_reference_preview`,
  `cancel_reference_preview`, `add_reference_column`.
* `CorrectionStatusDisplay(parent=None)`: `.dark`, `.smile`, `update_status(status)`;
  a `QObject`, so it is documented here rather than listed in `__widgets__`.

## Threading

One worker thread owns the camera: it opens, streams, reads and closes it, and applies
queued parameter/bin/wavelength changes at frame boundaries. Every `request_*` / `set_*`
method may be called from any other thread. **Every frame is recorded** by the worker
(into `ScanRecorder`) regardless of what the GUI shows; only the *display* stream is
throttled to 30 fps (sharpness is computed about every 0.2 s). Sink callbacks run on the
worker thread; `CameraPreviewThread` converts them into queued Qt signals so slots run on
the GUI thread. Display frames are the exception: the worker only replaces the newest frame
in a one-slot mailbox and the GUI thread emits `frame_ready` when it is ready for one, then
rests at least as long as the frame took to handle and paint (`MAX_GUI_DUTY` = 0.5). A slow
GUI therefore skips frames instead of queueing them, and native dialogs keep getting time. `ScanSession` and `CorrectionStatusDisplay` are GUI-thread only.

## Diagnostics of a crash or a hang

`modules/acquisition/diagnostics.py`. Only when `HSI_LOG_DIR` names a folder (the application uses
`logs/`, the validation runner `validation_runs/<run>/app_logs/<check>/`), the GUI process and the
acquisition process write two files each:

- `<role>_<time>_<pid>.log`: the log records, including the commands the acquisition process was
  given, the slow ones, late heartbeats and each step of closing;
- `<role>_<time>_<pid>.crash.log`: empty unless something went wrong. It holds every thread's Python
  stack after a native crash, when the command loop sent no heartbeat for 1.5 s (again every 1.5 s,
  at most five times), and, on Linux, when the supervisor gives up on the process.

A crash inside a vendor or Qt library shows the Python line that was running, not the C stack. The
watchdog is a Python thread: it cannot write while native code holds the interpreter lock.

Frames lost while every stage time looks normal leave a `slow frame:` line, with or without `HSI_LOG_DIR`
(`SlowTurns`): which step of the acquisition loop took the time, the thread's CPU time and, on Linux, its
context switches and major page faults. At most one line a second.

The acquisition loop does not write its own log lines (`modules/acquisition/deferred_log.py`): it queues them and
the `log-writer` thread writes them, in both modes. A disk that stops for longer than the camera's buffers last
(64 frames, 0.53 s at 121.6 Hz) would otherwise cost frames. All other threads write directly.

The supervisor ends a process that sent no heartbeat for 3 s (`HEARTBEAT_TIMEOUT_S`). While a command that may open
the camera runs (`ipc.opens_camera`: connect, start, set_bin) it allows 20 s (`OPEN_TIMEOUT_S`): the GenTL library
holds the interpreter lock until the camera is open.

## Tests

```
PYTHONUTF8=1 python -m pytest -q tests/test_acquisition.py tests/test_app_smoke.py
```
