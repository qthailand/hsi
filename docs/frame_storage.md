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
| Allocation | `LocalBlockAllocator` → `MappedBlock`: anonymous `mmap` (`MAP_PRIVATE | MAP_ANONYMOUS`; on Windows a pagefile-backed section), page-aligned; no path argument exists | **Phase 2A.1, implemented:** `SharedBlockAllocator` (`shared_blocks.py`) over `shm_backend.py`: `multiprocessing.shared_memory` (named file mapping on Windows, tmpfs on `/dev/shm` on Linux, checked) with an `mmap` fallback; `handle` = `BlockHandle(name, nbytes)`; readers `attach` read-only |
| Ownership | `BlockRegistry` (`REGISTRY`): every mapping alive, by store or by views; `weakref.finalize` on the mapping | Per process. Creator `unlink`s once every planned reader acknowledged (`unlink_on_ack`); reader mappings are counted apart (`attached_*`), never in `mapped_bytes`, so one block is not counted twice; a sweeper removes what a crash left (Linux; Windows needs none). *2A.1 done; the release handshake is 2A.2.* |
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
published frame per reserved frame) + one record block while reflectance goes back to counts +
64 MiB temporary`; the raw spectrogram adds nothing beyond its own blocks (Phase 1.5, below); allowed = 0.8 × `MemAvailable`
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

## Raw spectrogram without a stacked copy (Phase 1.5)

The raw frames kept by Keep Spectrogram are handed on as a `FrameSequence`
(`modules/acquisition/frame_sequence.py`): a read-only `(frames, spatial, spectral)` sequence over
the recorded frames themselves (the recorder's copies when dynamic, the slot views of the RAM
blocks when preallocated). Before, `np.stack` copied them all when the scan ended (about 20 GB for
60 s at 121.6 Hz with the fxo992, on the GUI thread). Its consumers read one frame at a time: the
scan window (shape), the Spectrogram Viewer (`seq[i]`) and the HDF5 save (`save_hdf5`, chunks of
one frame, byte-for-byte the same file). `np.asarray(seq)` raises instead of copying.

Lifetime: the blocks are unlocked when the scan ends (unchanged) and stay mapped while the result,
an open viewer or a save holds the sequence (deferred close: the mapping goes with its last view).
Who holds it and who lets go:

| Event | What happens |
|---|---|
| Close a viewer | The viewer lets go of its reference. The result (Spectrogram Viewer button) is untouched, so closing a viewer is not a Discard; a save under way goes on. |
| Discard, Start, F6 | The result is let go and every Spectrogram Viewer open on it is closed. Start asks first (the Save / Discard / Cancel question, or Yes / Cancel when only a viewer is open); F6 does not ask. |
| Save under way when its viewer is closed or the result discarded | The `HDF5SaveWorker` keeps itself and the frames alive until the save ends; the closed viewer stays (hidden) to report the outcome and goes with it. It is not cancelled. |
| Start refused for memory while a save holds raw blocks | The scan window asks whether to cancel the save (its partial file is removed) and plans again; without a yes the save goes on and the scan is refused with the reason. |
| Close the window / application | Every question (unsaved result, saves still running) is asked first; Cancel at any of them changes nothing. Only after the last yes are the saves cancelled and the result discarded. A save that does not stop in 10 s keeps the window open; `HDF5SaveWorker.start` also connects `aboutToQuit` to cancel and wait for any worker still running (a quit cannot be refused, a thread left running aborts the process). |

A save ends exactly once: saved, failed or cancelled (`SpectrogramViewer.save_outcomes`). Cancel
(dialog, `cancel_save`, or `hdf5_worker.cancel_all` when closing) asks the worker to stop; the
worker checks before every frame and once more after the file is closed, removes the file and
reports `cancelled`, so a request is never lost to a race at the end of the save. The viewer waits
for that report instead of blocking the GUI thread, and a second report for the same save is
ignored. A save that completes before the request arrives is reported as saved. A save still
running when the next scan is planned keeps its blocks: the registry counts blocks by stream, and
`reclaim` counts only the `record` blocks (the cube preview lets them go) as coming back, so raw
blocks held by a save stay counted as used in both capacity checks.

The binned cube is unchanged (built once, `(slit, scan, wavelength)`, ENVI BIP).

## Benchmark

`tools/bench_frame_store.py` runs the real recorder both ways (dynamic baseline vs preallocated)
at 121.6 Hz with fxo992 bin-2 frames, with Keep Spectrogram and a cube-preview reader on and off,
short and long scans, and a growth run; on the Orin it downloads from a CuPy array. It reports
recorder latency (p50/p95/p99/p99.9/max), end-to-end latency, frames lost, line rate, page
faults, peak RSS during recording and cube build, preparation time, lock status and memory
released after the scan.

## Phase 2 requirements (cross-process; design in `docs/phase2_architecture.md`)

Mandatory, in force before any Phase 2 code is written:

- **Cross-platform.** Windows PC = development and functional validation; Linux / Jetson Orin =
  production and performance validation. Every milestone is working software on the Windows PC with
  the real camera, and does not wait for an Orin result.
- **RAM only.** All scan frame buffers are RAM-resident: no disk-backed storage, temporary files or
  disk-backed mapping during acquisition (Linux shared memory must be tmpfs, checked at start). The
  interface supports process-local RAM and inter-process shared memory.
- **One interface.** `SharedBlockAllocator` sits behind the same platform-independent
  `BlockAllocator`/`Block` interface as `LocalBlockAllocator`, built on
  `multiprocessing.shared_memory`. Journal publication, synchronization, cross-process ownership and
  lifetime hold on both platforms; platform-specific code lives inside the backend (shared-memory
  creation and cleanup, memory lock, orphan sweeper), never in the engine, recorder or proxy.
- **Cleanup per OS.** Windows: the name goes away with the last handle. Linux: unlink after the reader
  acknowledges, `resource_tracker` as a safety net, orphan sweeper for the rest.
- **`spawn` on both OS** for the acquisition process; `AcquisitionProxy` and the IPC contract are the
  same on both; no full-size frame goes through an IPC queue.
- **Baselines kept.** Dynamic and Local Preallocated storage, and the acquisition thread mode, stay as
  the baseline, the fallback and the A/B reference. The acquisition pipeline is not forked per OS.
- **Performance work targets the Orin** (production tuning, memory lock). Windows must be correct, not
  equally fast.

## Out of scope for Phase 1

Multiprocessing, pinned memory, a cube-layout redesign (writing frames straight into the cube; the
raw stack is Phase 1.5 above), GIL tuning, block reuse across scans, a ring buffer for
displayed counts frames.

## Shared blocks (Phase 2A.1)

`HSI_FRAME_ALLOCATOR=shared` (or `shared:shared_memory` / `shared:mmap`) makes the test suite run the existing
frame-storage tests on shared blocks (`tests/conftest.py`): `test_frame_store.py`, `test_raw_frames.py` and
`test_scan_memory_controller.py` pass unchanged on both backends, so Dynamic and Local Preallocated stay the
baseline and the stores do not know which allocator they have. `HSI_SHM_BACKEND=mmap` forces the fallback backend.

* **RAM only, lock and swap are three separate things.** `SharedBlock.residency()` reports them separately:
  `backing` (pagefile section / tmpfs: no file the application owns), `locked` (this process asked the OS to
  keep the pages resident) and `swappable` (an unlocked block may still go to swap, tmpfs included).
* **Roles.** Only the creator writes, touches, locks and unlinks. A reader's arrays are read-only, `touch()` raises
  (it would zero the creator's frames) and `lock()` refuses.
* **Resource tracker (Linux).** An attach never touches `multiprocessing.resource_tracker`: unregistering from
  the reader removes the creator's registration too (the tracker keeps a set of names shared by a whole
  `spawn` tree), and a plain attach from an independent process tree makes its tracker unlink the segment when
  the reader exits. Both were reproduced on Linux; both are tests.
* **Descriptors (Linux).** `mmap` keeps one duplicated file descriptor per live mapping; a scan of hundreds of
  blocks needs hundreds, in the creator and in the reader. `ensure_descriptors()` runs before every create and
  attach: it raises the soft limit towards the hard one, else fails with a clean `SharedMemoryUnavailable`
  (during preparation for the planned blocks; at the block that crosses the limit for blocks added or attached
  mid-scan), never with a raw `EMFILE`.
* **A reader never unlinks, even by accident.** The stdlib's `SharedMemory.__init__` calls `unlink()` itself when
  its own `mmap` fails (`ENOMEM`, `EMFILE`), also for an attach; the attach path uses a subclass whose `unlink` does
  nothing (found by review, reproduced on Linux, tested).
* **Release does not bypass the acknowledge rule.** With readers planned (`readers>0`, `unlink_on_ack`), closing the
  creator's store releases its mappings but leaves the *name* until every planned reader acknowledged (or
  `unlink_all()` on abort/shutdown, the resource tracker, the orphan sweeper). With no reader planned the release
  removes the name. An acknowledge that arrives after the name was removed is recorded, not an error; an
  acknowledge for a block the allocator never made is a `KeyError` that changes nothing.
* **Windows:** a name lives while *any* handle is open. A creator that closed every view of a block before the reader
  attached loses it whatever the unlink policy says; in the real flow the views of committed frames (and the
  attach-before-arm order) keep it. Linux has no such limit: the name lasts until it is unlinked.
* **Process identity** of a segment's creator is `(pid, start)` with `start` in clock ticks since boot on Linux
  (`/proc/<pid>/stat`), so a stepped wall clock cannot make a live creator look dead (psutil's `create_time` adds the
  boot time, which differs between processes after a clock step). A mount stacked over `/dev/shm` is judged by the
  topmost entry of `/proc/mounts`.
* **IPC.** Handles travel as `name:nbytes` text in messages of at most 4 KiB (`chunk_handles`,
  `HandleAssembler`), so a multi-GB scan's block list never becomes a large message.
* **Pending on the Orin:** see `docs/phase2_architecture.md` section 8.1.

## Ownership protocol (Phase 2A.2)

`OwnerSide` (creator, next to its `SharedBlockAllocator`) and `ReaderSide` (the other process) exchange small
dicts (<= 4096 bytes; many handles are chunked, no frame data ever travels) over any transport:

| message | from | meaning | effect |
|---|---|---|---|
| `blocks` | creator | names + sizes of blocks to attach (chunked, batch id unique per sender incarnation) | the blocks now count as *held by the reader* (`BlockRegistry.remote_hold`) |
| `attached` | reader | the whole batch is mapped (read-only) | `allocator.acknowledge`: the name is removed once every planned reader acknowledged |
| `released` | reader | the mapping is really gone (last numpy view dropped) | `remote_free`: the pages are no longer held by the reader |
| `attach_failed` | reader | a block could not be mapped, with the names never tried | their holds are freed; the batch is not acknowledged |

* The reader never sends from a finalizer (GC time, any thread): the unmapping callback only appends the name to a
  list and `flush()` sends from the reader's own loop; a failing transport puts the names back.
* A block announced twice to one reader is one mapping and one `released`.
* **A reader that dies** (`OwnerSide.reader_lost`): the OS unmapped everything it held, so its holds are freed and
  its planned share is dropped: names nobody will ever attach are removed, names the others acknowledged are removed
  too. A reader id the allocator never planned is ignored; a restarted process may reuse a lost id
  (`announce` registers it again). Messages of a reader already written off are void.
* **Accounting** (`BlockRegistry`): blocks a reader process holds are counted once (`remote_held_*`), never
  in `mapped_bytes` (the same pages). `estimate_memory` reports them (`MemoryEstimate.remote_held`) and does not
  count them as reclaimable while this process still maps them: letting go here would not free the RAM.
  A block only the reader maps is already outside `mapped_bytes`, so nothing is subtracted twice.
* **Sweeper:** `shm_backend.sweep_at_startup()` runs when the GUI starts (`main.py`) and is to run before an
  acquisition process creates its first block (2B). It never raises, does nothing on Windows, and never touches
  the names of a live process (identity = pid + start ticks).
