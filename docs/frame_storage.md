# Scan frame storage: preallocated, RAM-resident (Phase 1) and the way to shared memory (Phase 2)

Status: Phase 1 implemented (architecture review: conditionally approved, 10 adjustments applied).
Code: `modules/acquisition/frame_store.py`, `memory_guard.py`, `recorder.py` (`begin` / `commit` /
`abort`), `engine.py` (acquisition loop), `thread.py` (`MemoryPreparation`),
`controllers/scan_controller.py` (Preparing memory, capacity, incomplete scans).

## Why

The dynamic recorder allocates a new array for every frame (the binned download, the reflectance
product, the raw copy). Every new array is page-faulted in while the scan runs, inside the
acquisition loop. Preallocation moves all of that before the stage starts: the memory a scan needs
is known, reserved, touched and locked against swap first, and the loop only writes into slots.
It does not by itself remove GIL contention, and frame loss is not its only measure of success.

## Layers

| Layer | Phase 1 (this code) | What Phase 2 changes |
| --- | --- | --- |
| Allocation | `LocalBlockAllocator` → `MappedBlock`: anonymous `mmap` (`MAP_PRIVATE | MAP_ANONYMOUS`; on Windows a pagefile-backed section), page-aligned; no path argument exists | `SharedBlockAllocator`: POSIX shared memory (`multiprocessing.shared_memory`, tmpfs on `/dev/shm`), `handle` = the name other processes attach by |
| Ownership | `BlockRegistry` (`REGISTRY`): every mapping alive, by store or by views; `weakref.finalize` on the mapping | Per process: the creator `unlink`s after every side `close`d; a sweeper removes blocks left by a crash at start-up |
| Storage | `FrameStore`: fixed-shape slots in blocks, taken in order, never reused; `Grower` adds blocks under a budget; `PreparedStorage` | The same, created by the acquisition process; readers attach blocks by handle |
| Publication + synchronization | `ScanRecorder` transaction: `begin` reserves slots and records the generation; `commit` publishes data and metadata under one lock, metadata first, the frame last | A cross-process journal: a shared commit counter (written after the data, with a memory barrier or a seqlock) and per-frame metadata in shared int64 arrays; new block handles announced through a queue. **Swapping the allocator alone is not enough.** |

## One frame (acquisition thread, the only writer)

1. `tx = recorder.begin(stamp, keep_raw)`: `None` when not armed, before the steady window, or no
   slot (strict: the recording stops with `stop_reason`).
2. `process_binned(..., out=tx.binned_out)`: CuPy `get(out=slot)` (synchronous), OpenCV CUDA
   `download(stream, slot)` + `waitForCompletion`, CPU `np.copyto`. Counts slots hold the full
   binned height; the keystone crop is a view of the slot.
3. `commit(tx, frame, raw, ...)`: a counts frame already in its slot is not copied; a reflectance
   frame is multiplied into its slot (`np.multiply(out=)`); the raw frame is copied into its slot
   (the driver reuses its buffer). Then, under the lock, the generation is checked and the frame,
   raw frame, stamps, saturation, raw count and frame id are published together, or the frame is
   dropped whole (disarmed or re-armed meanwhile).
4. An exception between `begin` and `commit` → `abort(tx)`. A slot taken is never handed out again,
   so a view the display or a reader holds is never overwritten.

## Ownership and lifetime

* A store owns its blocks while the recording runs. `take_frames` → `PreparedStorage.close()`: the
  grower stops, blocks are unlocked, the store drops its references (deferred close).
* Every published view holds its mapping through numpy's buffer export; Python unmaps it when the
  last view is garbage. Nothing calls `mmap.close()`: a mapping can never be closed while a writer
  or reader holds a view.
* Before a new scan is planned, the previous scan's views (session, cube preview) are let go and
  collected; mappings still alive after that are reported as *outstanding* (a leak check).
* No block reuse across scans in Phase 1.

## Capacity (checked before the stage starts)

`need = reserved blocks (whole blocks, whole pages) + one growth block per stream + cube (one
published frame per reserved frame) + raw stack (np.stack copies every raw frame) + one record
block while reflectance goes back to counts + 64 MiB temporary`; allowed = 0.8 × `MemAvailable`
(RAM only, never swap). A reflectance scan that does not fit is recorded in counts; a scan that
does not fit at all is refused with the longest time that fits. Outstanding mappings and CuPy's
pool (on Jetson the GPU shares the RAM) are reported; both are already missing from
`MemAvailable`, so they are not added again. To check on the Orin: MemAvailable before and after
CuPy allocates, against `gpu_memory()`.

## Growth, policies, locking

* Initial reserve: expected frames + max(10 %, 1 s). Block: max(64 MiB, 1 s of frames).
* The grower adds a block when fewer than 1 s of slots are left; the writer never allocates.
  Each growth is timed, and recorder latency while a block was being added is reported apart.
* `record_slot_policy`: `strict` (default) or `best_effort` (late frames counted).
* `record_lock_policy`: `preferred` during development (lock what `record_max_locked_mib` and
  `RLIMIT_MEMLOCK` allow, warn about the rest), `required` for production after the stress test,
  `off`. No `mlockall`. On the Orin raise the limit (`/etc/security/limits.conf` `memlock`,
  systemd `LimitMEMLOCK=`, or `CAP_IPC_LOCK`). JetPack's zram swap is in RAM but still costs time to
  get a page back; locking avoids it.
* Each scan logs `Scan memory:` (blocks, growth, lock status, late / aborted, recorder latency,
  minor/major faults, swap in/out, `VmLck`) and stores the main figures in the spectrogram
  metadata (`record_*`, `recorder_p99_us`); an incomplete scan carries `scan_incomplete` in the
  cube header.

## Preparation lifecycle

Start → plan and capacity check → `MemoryPreparation` thread (status "Preparing memory... x %")
→ ready → the stage starts. Stop during preparation cancels it (blocks let go, back to PREVIEW);
Start is refused while a scan (or its preparation) runs; failure or refusal returns to PREVIEW
with the reason. Storage prepared but never armed is closed when the recording is taken.

## Benchmark

`tools/bench_frame_store.py` runs the real recorder both ways (dynamic baseline vs preallocated)
at 121.6 Hz with fxo992 bin-2 frames, with Keep Spectrogram and a cube-preview reader on and off,
short and long scans, and a growth run; on the Orin it downloads from a CuPy array. It reports
recorder latency (p50/p95/p99/p99.9/max), end-to-end latency, frames lost, line rate, page
faults, peak RSS during recording and cube build, preparation time, lock status and memory
released after the scan.

## Out of scope for Phase 1

Multiprocessing, pinned memory, a cube-layout redesign (writing frames straight into the cube or a
raw stack that is a view of its blocks), GIL tuning, block reuse across scans, a ring buffer for
displayed counts frames.
