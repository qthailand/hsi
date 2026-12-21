# Scan frame storage: preallocated, RAM-resident (Phase 1) and the way to shared memory (Phase 2)

Status: Phase 1 implemented (architecture review: conditionally approved, 10 adjustments applied).
Phase 2A (shared storage, ownership, journal, recorder on the journal) implemented and closed on the
development side 2026-12-21: see the sections *Shared blocks*, *Ownership protocol*, *Journal* and *Recording on the
journal* below and the closing report in `docs/phase2_architecture.md`. Phase 2B (process isolation) is next; the
Orin checks are listed in section 8.1 / 8.2 there.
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
| Publication + synchronization | `ScanRecorder` transaction: `begin` reserves slots and records the generation; `commit` publishes data and metadata under one lock, metadata first, the frame last | **Phase 2A.3 + 2A.4, implemented:** a cross-process journal (`journal.py`): rows written completely, a commit record published under a lock (the lock is the memory barrier on x86 and aarch64), recovery of the last safe commit after a kill; `ScanRecorder` publishes every committed frame on it (`scan_journal.py`) and keeps its lists as the source of truth; block handles travel in a manifest / the ownership protocol. **Swapping the allocator alone was not enough.** |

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
* **Sweeper:** `shm_backend.sweep_at_startup()` runs when the GUI starts (`hsi_app.main()`, started by `main.py`) and is to run before an
  acquisition process creates its first block (2B). It never raises, does nothing on Windows, and never touches
  the names of a live process (identity = pid + start ticks).

## Journal (Phase 2A.3): publishing a scan to another process

`modules/acquisition/journal.py`. Frames stay in the frame blocks; the **journal** (one more block of the same
allocator, local or shared) says how many rows exist and carries each frame's metadata. A scan is append-only, so a
published row never changes and a reader needs only the number of published rows. One journal per recording
(arming): a new recording makes a new journal (its `generation` is part of every check), nothing is reset in place.

| area | content |
|---|---|
| header (64 words) | magic, version, capacity, arena size, writer `(pid, start)`, generation, header check; the **commit record** `(committed, arena_used, seq, state, check)`; `committed_shadow`; heartbeat; lock holder; writer counters (`stalls`, `repairs`) |
| schema | JSON column names: the block is self-describing (`SCAN_SCHEMA`: camera/host stamps, frame id, op/proc ns, flags, record/raw slot, raw counts) |
| rows | `int64[capacity, ncols]`: user columns, then `row` (ordinal), `payload_off`, `payload_len`, `payload_crc`, `check` |
| arena | 8-byte-aligned payload bytes (a compact `SaturationRecord`, say), each with a CRC |

**One frame**: the caller writes the frame into its slot; `stage()` writes the payload, then the row with its
`check` word **last** (a hash of every column, the row ordinal and the generation: a row of zeros never validates);
`publish()` takes the **publication lock**, writes the commit record and the shadow copy, stamps the heartbeat, and
releases the lock. `publish()` returns `False` instead of waiting past `lock_timeout` (50 ms): the rows stay staged
and the next publication covers them (a stall is logged once per streak, and counted in `stalls`).
`stage()`/`publish()`/`seal()`/`abort()` are serialised inside the writer; `stage(values, payload)` takes any
C-contiguous buffer (bytes, bytearray, memoryview, numpy array) and stores its bytes. The writer's books
(`published`, state) follow the commit record at once, so an exception inside the critical section (a hook, a
`KeyboardInterrupt`) frees the lock, clears the holder word and leaves the books equal to the header: a later
`abort()` can never publish an older count. `abort(reason)` writes the reason inside the critical section, with the
record that aborts.

**Memory ordering (x86 and aarch64).** CPython has no barrier, so none is assumed; the lock is the barrier.
Release orders everything stored before it (frame, payload, row, record) before the release; acquire orders what is
loaded after it behind the acquire. A reader therefore reads the commit record *inside* the lock and the rows it
names afterwards, lock-free. That is correct under TSO (x86, where it would also work without the lock) and under
the weak aarch64 model, because `sem_wait`/`sem_post` (Linux) and the Windows semaphore carry acquire/release
semantics by definition. Not observable on a PC: `tools/journal_stress.py` (stress with full verification,
`litmus`) is the evidence to collect on the Orin.

**Reading.** `JournalReader.poll()` returns a `JournalView` (`committed`, `state`, `writer` = `alive` / `finished` /
`dead`, `busy`, `recovered`, `abort_reason`); only rows below `committed` can be read (`IndexError` otherwise), each
verified against its check on `read()`. The reader's mapping is read-only; it never releases the lock and never
writes. A scan that ended normally stays `finished` even when the lock later gets stuck (a reader killed inside it)
and the writer process is gone: the writer is only declared dead while the journal is still open.

**Crash consistency and recovery.** A killed process leaves a *prefix of the stores it executed, in program order*,
so: a row whose check matches is complete; a published row is valid; a commit record torn by the kill fails its
own check. `recover()` returns the **last known safe commit**: the longest prefix of rows that validate (check,
ordinal, payload bounds and CRC), bounded by what was published (record, else the shadow copy), plus `tail_rows`
(complete rows nobody could have seen, adopted only with `adopt_tail=True`), `torn_row`, `died_holding_lock` and
`corrupt` (a *published* row failed: data damage, or the reader had consumed more than validates). Frame bytes are
covered by order, not by checksum (a pass over every frame would cost more than the frame).

**A killed lock holder.** `multiprocessing` locks are not robust: a holder killed inside the critical section leaves
the lock held for good. Nobody waits for it: every acquire has a timeout; "writer dead" is decided from the writer's
process identity (never from the lock) when the lock is busy or the heartbeat is stale (a hung writer that is alive
is `busy`, not dead); the dead writer's journal is then read lock-free as above. A reader never releases the lock. The
writer, told by the owner (`holder_is_dead`) that every reader that could hold it is dead, releases it: a reader's
critical section only reads. `JournalReader.mark_writer_dead()` is for the owner that learns it by other means
(pipe closed, `Process.is_alive()`); a zombie (killed, not yet joined) counts as dead (`owner_alive` fix, and a
Windows start stamp must match to within 5 ms: a pid recycled within a second is not the writer).
`RecoveryReport.lock_stuck` is set when a reader finds the lock held for good by a dead writer (the holder word alone
cannot show a kill between clearing it and releasing the lock).
**Known limit:** repair needs the owner to answer "every reader that could hold the lock is dead". With one reader
(the GUI) that is exact. With several readers a dead one holding the lock cannot be told apart from a live one, so the
writer keeps its rows staged (nothing is lost, `stalls` grows, a warning is logged) until the owner can answer; the
policy for more than one reader belongs to the process-isolation milestone.

**Timeouts.** `PublicationLock.acquire` takes any timeout (`inf`, nan, negative) and waits in slices of at most 10 ms
against a monotonic deadline: `sem_timedwait` takes an absolute wall-clock time, so one long wait would follow a
clock step (NTP after boot on a board without an RTC); a step now costs at most one slice.

Tests: `tests/test_journal.py` (format, protocol, every recovery state by writing the block, spawned writer and
readers with full verification, a kill at each named point of the protocol, kills at random instants, a hung writer,
a reader killed holding the lock). Numbers: `python tools/journal_stress.py latency --rate 124 --seconds 60`
(p50/p99/p99.9/max of stage, publish, lock wait and writer-to-reader visibility) and `... stress --count 100000`.

## Recording on the journal (Phase 2A.4): one process records, another rebuilds it

`modules/acquisition/scan_journal.py`. `prepare_storage(plan, journal=JournalConfig(...))` makes one journal per
prepared recording (the same allocator as the frames, so a shared recording has a shared journal; the default is
`frame_store.DEFAULT_JOURNAL`, `None`: no journal, Phase 1 behaviour). `ScanRecorder` keeps its Python lists as the
source of truth (engine, GUI and every existing caller are unchanged) and **also publishes each committed frame as one
row**: `commit()` writes the frame into its slot as before, `journal.record()` stages the row and publishes it, then the
lists are appended. A process that holds none of the lists rebuilds the recording from the journal and the frame blocks.

| column | meaning |
|---|---|
| `camera_ns`, `host_ns`, `frame_id`, `op_ns`, `proc_ns` | the lists' values (`NONE` = `None`); `op_ns` is the recorder time *before* the publication (the journal reports its own stage/publish latency) |
| `flags` | `F_OP_GROWING`, `F_PROC_GROWING`, `F_LATE` (best effort: a heap frame, no slot), `F_SAT_DROPPED` (record not journaled), `F_FRAME_OFF_SLOT` (the frame did not fit its slot) |
| `rec_slot`, `raw_slot` | global slot index in the record / raw store (block = `slot // frames_per_block`); `NONE` = no slot, raw `-1` = kept but not in a slot |
| `rc_*` | the basic detection (`RawCount`); `rc_profile` indexes the profile ids, which travel once, in the payload of the row that first uses them (`-1` none, `-2` lost) |
| payload | the frame's `SaturationRecord` as bytes (`encode_saturation`: every array with dtype and shape; round trip bit for bit) |

**Reader side.** `RecordingReader.from_storage(storage)` (same process) or `RecordingReader.attach(manifest, lock)`
(another process: the manifest names the journal block and the frame blocks by handle, in order; `storage.manifest()`,
`update(manifest)` after the grower added blocks). It maps everything read-only. `poll()`, `metas(a, b)`, `frame(i)`,
`raw_frame(i)`; a frame that is not in a shared slot reads as `None`. `kept_rows(kept, window)` returns the rows
`take_frames(window)` handed over: the journal holds *all* rows; the owner announces how many the recorder kept
(`storage_report['journal']['kept']`; a frame committed as the recording was disarmed can leave one row more, which the
lists dropped) and the same camera-time window is applied by stamp.

**Lifecycle.** Created in `prepare_storage` (touched, best-effort `mlock`); heartbeat at arming; sealed by
`take_frames` (before the check below); aborted when the storage is closed unsealed (re-arm, cancel, error). A frame
that arrives after the seal is dropped (`JournalClosed`). A new arming makes a new journal. A killed recorder leaves
the last safe commit (2A.3): every published row is complete and exact.

**Degradation is explicit, never silent.** Arena full: the frame is journaled *without* its saturation record
(`F_SAT_DROPPED`, `summary()['sat_dropped']`), so it reads as *not checked*, never as "no saturation". Journal full
(only a `best_effort` recording can get there: late frames are heap arrays beyond the memory budget): the scan goes on
exactly as it would without a journal, the journal stops at its last row (`overflow` counts the rest). Strict
recordings cannot exceed it (rows >= slots). A stalled publication (lock busy past 50 ms) keeps the row staged for the
next one. Objects the codec has no encoding for (test stand-ins) are journaled as dropped.

**Size.** Rows: 144 bytes; payload arena 1 KiB per frame, 1-256 MiB; e.g. 9.4 MiB for 124 Hz x 60 s, 167 MiB for
149,000 frames. That is under 1 % of the frames it describes, but it is **not in the memory estimate** (`MemoryEstimate`).

**Test hook.** `HSI_RECORDING_JOURNAL=1` makes every prepared recording of the test suite journaled with
`JournalConfig(verify=True)`: at `take_frames` the recording rebuilt from the journal must equal the lists
(`verify_parity`: stamps, ids, saturation, raw counts, times, frames and raw frames, index for index), else the test
fails. Combined with `HSI_FRAME_ALLOCATOR=shared[:mmap|:shared_memory]` the existing suites double as the 2A.4 regression.
Tests: `tests/test_scan_journal.py`; a recorder in a spawned process read by this one, with kills:
`python tools/recording_check.py --frames 3000 --kill-at 800`.
