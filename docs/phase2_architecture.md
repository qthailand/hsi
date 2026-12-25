# Phase 2 — Cross-process storage และ Acquisition Process Isolation

สถานะ (2026-12-23): **Phase 2A และ 2B — Development ปิดแล้ว; Orin Production Validation — Pending** (ดู §8.3). Thread Mode เป็น default, Process Mode เป็น opt-in จนกว่าจะผ่านบน Orin.
§0–§7 ด้านล่างคือแผนที่เขียนก่อน implement (2026-12-17); สถานะและผลจริงอยู่ใน §8.
ฐาน: commit `e461a57` (Phase 1.5 เสร็จ). ผลวิเคราะห์จาก source จริง ไม่ใช่การเดา.

เป้าหมายหลัก: ย้าย Acquisition (loop, Camera SDK, GPU, Recorder) ออกจาก process ของ GUI เพื่อแก้ GIL contention.
Shared memory เป็นเครื่องมือ ไม่ใช่เป้าหมาย.

กฎตายตัว (จากผู้ใช้): frame buffer ของ scan ต้องอยู่ใน RAM ทั้งหมด ห้ามใช้ disk-backed storage, ไฟล์ชั่วคราว
หรือ disk-backed mmap ระหว่าง acquisition. Interface ต้องรองรับทั้ง process-local และ inter-process.

## Cross-platform (Mandatory Requirement ของ Phase 2)

| Platform | บทบาท | หมายถึง |
|---|---|---|
| Windows PC | Development และ **Functional Validation** | ทุก milestone ต้องรัน end-to-end ได้ รวมกับกล้องจริง (POA) |
| Linux / Jetson Orin | Production และ **Performance Validation** | ตัวเลข performance, memory lock, `/dev/shm` ตัดสินที่นี่ |

กฎการออกแบบที่ผูกกับแผนนี้:

1. interface เดียวร่วมกัน (`BlockAllocator`, journal, IPC contract, `AcquisitionProxy`); **ไม่แยก acquisition pipeline ตาม OS**.
2. โค้ดเฉพาะ OS อยู่ใน backend เท่านั้น: `_SharedMemoryBackend` (shm + cleanup), `locker()` (VirtualLock/mlock, มีอยู่แล้ว),
   sweeper (Linux เท่านั้น; Windows no-op เพราะ OS เก็บกวาดเอง). นอกจากนั้นห้ามมี `if sys.platform` ใน engine/recorder/proxy.
3. `spawn` ทั้งสอง OS (ใช้ `multiprocessing.get_context("spawn")`).
4. Cleanup ตามกลไกของแต่ละ OS: Windows = handle สุดท้ายปิดแล้วชื่อหาย (ไม่มี orphan ถาวร);
   Linux = unlink หลัง ack + resource_tracker + sweeper.
5. การ optimize ประสิทธิภาพและ memory lock **เน้น Orin**; Windows ต้อง *ถูกต้อง* ไม่ต้อง *เร็วเท่า*.
   (บน Windows `VirtualLock` ผูกกับ working set — อนุญาตให้ lock ไม่สำเร็จและรายงานสถานะตามที่ `LockBudget` ทำอยู่แล้ว)
6. ทุก milestone เป็น working software บน Windows PC; **ไม่รอผล Orin** ก่อนเริ่มขั้นถัดไป. test ที่ทำได้เฉพาะ Linux
   (tmpfs, ENOSPC, aarch64 stress) ติดป้าย `linux_only` — ข้ามบน Windows ไม่ใช่ล้ม และมีรายการ "ค้างตรวจบน Orin" แยกชัดในรายงานแต่ละ milestone.

### Matrix การทดสอบ

| ทดสอบ | Windows PC | Linux / Orin |
|---|---|---|
| allocator + reader process (spawn) | ต้องผ่าน | ต้องผ่าน |
| journal correctness | ต้องผ่าน | ต้องผ่าน |
| journal stress / ordering | รันได้ (x86) แต่ไม่ใช่หลักฐานของ aarch64 | **เกณฑ์ปิด 2A** |
| cleanup / orphan | พิสูจน์ว่าไม่มี orphan หลัง kill | sweeper + resource_tracker + unlink-on-ack |
| tmpfs check, ENOSPC | ข้าม | ต้องผ่าน |
| acquisition process + fake backend | ต้องผ่าน | ต้องผ่าน |
| acquisition process + กล้องจริง | **POA บน PC (end-to-end)** | fxo992 (ภายหลัง) |
| A/B thread vs process | เชิงฟังก์ชัน + ตัวเลขอ้างอิง | **ตัวเลข performance ที่ตัดสิน** |

---

## 0. ข้อเท็จจริงจาก source ที่แผนอิงอยู่

| ข้อเท็จจริง | ผลต่อแผน |
|---|---|
| `AcquisitionEngine` (engine.py, 1889 บรรทัด) ไม่พึ่ง Qt, รายงานผ่าน `AcquisitionSink` | ย้ายทั้ง engine ไป process อื่นได้โดยไม่แก้ตรรกะ; ต้องทำ sink ฝั่ง child + proxy ฝั่ง GUI |
| `CameraPreviewThread` คือ adapter ฝั่ง Qt, signal ทั้งหมดมาจาก `_SignalSink` | `AcquisitionProxy` เลียนแบบ signal/method ชุดเดียวกัน → controller แก้น้อยที่สุด |
| `ScanController` สร้างและ `open()` camera backend เอง แล้วเรียก **ตรงจาก GUI thread** หลายจุด (`get_temperature`, `set_bin`, `set_dark_reference`, `_dark_enabled`, `info.pixel_size`, ฯลฯ) | จุดเสี่ยงอันดับ 1 ของ 2B: ต้องมี `BackendProxy` + camera descriptor |
| GUI อ่าน private state ของ engine: `_smile` (runtime + calibration + path), `recorder.factor_error`, `recorder.last_trim` | ต้องเปลี่ยนเป็น API/status ที่ระบุชัดก่อนย้าย |
| `set_smile_setting_check`, `set_wavelength_lookup`, `set_resolution_lookup` ส่ง **callable** เข้า engine | ส่งข้าม process ไม่ได้ → ต้องเปลี่ยนเป็นข้อมูลหรือ RPC (เปิดไว้เป็นคำถาม Q3) |
| ข้อมูลต่อเฟรมใน `ScanRecorder`: stamp กล้อง, stamp host `perf_counter_ns`, frame id, `SaturationRecord` (ขนาดไม่คงที่), `RawCount`, `op_ns`/`proc_ns`, raw frames | journal ต้องแบก metadata ทั้งชุด ไม่ใช่แค่ตัวนับ |
| storage ของ scan เป็น **append-only ต่อ scan** (ไม่มี ring, ไม่เขียนทับเฟรมที่ commit แล้ว) | ได้ผลดี: แถวที่ commit แล้ว immutable → reader ไม่ต้อง seqlock, ต้อง publish แค่ตัวนับ |
| `AppConfig` pickle ได้ (968 bytes, ตรวจแล้ว), มี `psutil` | ส่ง config ให้ child ตอน spawn ได้; วัด USS/PSS ได้ |
| Windows: `mmap.mmap(-1, size, tagname=...)` เปิดข้าม process ได้ (ตรวจแล้ว), และชื่อ **หายเมื่อ handle สุดท้ายปิด** | Windows ไม่มี orphan ถาวร; ไม่ต้อง sweeper บน Windows |
| `main.py` มี import หนัก (sklearn, PyQt5, pyqtgraph, qdarktheme) และ `print`/`logging.basicConfig` ที่ top-level | `spawn` จะ import `__main__` ซ้ำใน child → ช้าและผิด; ต้องทำ main.py ให้เบาก่อน (ข้อ 6.1) |
| GUI process เองก็ใช้ GPU/compute_runtime: `main.py`, `windows/main_window.py`, `saturation_mask/gpu.py`, `smile/calibration.py`, `smile/profile_cmd.py` | หลัง 2B จะมี CUDA context 2 ตัว (GUI + acquisition) บน Orin; ต้องวัด (R4) |
| ปัจจุบัน `MappedBlock.handle = None` และ allocator มีแค่ `allocate(nbytes)` | ช่องว่างที่ Phase 1 ตั้งใจเว้นไว้ — Phase 2A เติม `attach(handle)` |

---

## 1. Architecture Plan

```
GUI process (Qt)                          Acquisition process (spawn)
─────────────────────                     ──────────────────────────────
ScanController, StageThread               AcquisitionHost (command loop, heartbeat)
AcquisitionProxy  ◄── control pipe ──►      AcquisitionEngine (ไม่แก้ตรรกะ)
BackendProxy (descriptor + RPC)               Camera backend (SDK เปิดที่นี่ที่เดียว)
JournalReader, BlockReader                    PreprocessingRuntime / CuPy / SmileRuntime
DisplayReader                                 ScanRecorder  +  JournalWriter
Dark library / factors / HDF5 / viewers       StorageOwner (alloc, touch, mlock, unlink)
            ▲                                          │
            └──────────── shared memory ───────────────┘
              frame blocks · journal · display ring · blob pool
```

ช่องทางข้อมูล 3 แบบ แยกตามขนาด:

1. **Control pipe** (2 เส้นทาง: command GUI→ACQ, event ACQ→GUI): ข้อความเล็ก ≤ ~4 KB เท่านั้น.
2. **Shared frame blocks + journal**: เฟรมที่บันทึก (หลาย GB) และ metadata ต่อเฟรม.
3. **Display ring + blob pool**: ภาพแสดงผล (ล้นไม่ได้, เอาแค่ใหม่สุด) และ payload ใหญ่แบบครั้งคราว.

**ห้าม** ส่งเฟรมเต็มขนาดผ่าน pipe/queue — มี test บังคับ (ข้อ 5).

### 1.1 Storage backend (Phase 2A) — ไม่ผูก POSIX

```
BlockAllocator (protocol)
  allocate(nbytes, tag)  -> Block          # creator
  attach(handle)         -> Block          # reader (ไม่ lock, ไม่ unlink)
Block: handle (opaque str), nbytes, frames(), touch(), lock(), unlock(), release()

LocalBlockAllocator      (มีแล้ว, baseline)       handle=None
SharedBlockAllocator     (ใหม่)  ใช้ multiprocessing.shared_memory.SharedMemory เป็นฐาน
   อยู่หลัง interface เดียว; ส่วนที่ต่าง OS อยู่ใน _SharedMemoryBackend เท่านั้น:
   Windows: named file mapping (ตรวจแล้ว: ข้าม process ได้, ชื่อหายเมื่อ handle สุดท้ายปิด, unlink = no-op)
   Linux  : /dev/shm (tmpfs) + resource_tracker handling + ตรวจ tmpfs + fallocate
```

ข้อตัดสินใจ (ปรับตาม requirement cross-platform; **กลับคำตัดสินใจเดิมที่เสนอให้เขียน backend เอง**):

- **ใช้ `multiprocessing.shared_memory.SharedMemory` เป็นฐาน** (พิสูจน์บน Windows แล้วว่าใช้ข้าม process ได้).
  Interface `BlockAllocator`/`Block` ไม่เปิดเผย `SharedMemory` ออกนอก backend จึงเปลี่ยนฐานภายหลังได้
  ถ้า spike (2A.1) พบว่าไม่พอ — เกณฑ์ตัดสินดูข้อ "ความเสี่ยง R10".
- เปรียบเทียบทางเลือกอื่น ดูหัวข้อ "1.1.1 เปรียบเทียบ backend" ด้านล่าง.
- **Linux: resource_tracker** — *ผลสไปก์ (ทดลองบน Linux จริง Python 3.8 และอ่านซอร์ส 3.10; ดู 2A.1 ด้านล่าง)* แก้ข้อความเดิม:
  แผนเดิมให้ reader `unregister` หลัง attach — **ไม่ปลอดภัย**. tracker เก็บชื่อเป็น *set* ต่อชนิด และ child ที่ `spawn`
  ใช้ tracker ตัวเดียวกับ parent ดังนั้น `unregister` ของ reader ลบ registration ของ creator ไปด้วย →
  `unlink` ของ creator ทำให้ tracker โยน `KeyError` และถ้า creator ตาย segment **รั่ว** (วัดแล้ว: ค้างใน `/dev/shm`).
  reader ที่เป็น process tree แยก (tracker ของตัวเอง) ถ้า attach แบบปกติ tracker จะ unlink segment ตอน reader จบ (bpo-38119, วัดแล้ว).
  ทางที่ถูก: **attach ไม่แตะ tracker เลย** (3.13: `track=False`; ก่อนหน้านั้น ระงับ `register` เฉพาะชื่อนั้นชั่วคราว) และ
  creator คง registration ไว้เป็นตาข่ายนิรภัย. ทั้งสามกรณี (tracker ร่วม, แยก, creator ตาย) มี test.
- **Deferred close**: `SharedMemory.close()` ล้มด้วย `BufferError` ถ้ายังมี numpy view ค้างอยู่ ต่างจาก `MappedBlock`
  ปัจจุบันที่ปล่อยให้ mapping ไปกับ view สุดท้าย → adapter ต้องถือ `SharedMemory` ไว้จนกว่า view สุดท้ายหายแล้วค่อยปิด
  (ผ่าน registry + `weakref.finalize` เดิม) และกัน `__del__` ของ `SharedMemory` ไม่ให้ปิดก่อนเวลา. เป็นเป้าหมายของ spike 2A.1.
- **Linux: ตรวจว่า `/dev/shm` เป็น tmpfs จริงตอนเริ่ม** (อ่าน `/proc/mounts`) ถ้าไม่ใช่ → ปฏิเสธโหมด shared
  (กันการหลุดไป disk-backed ตามกฎ RAM-only).
- **Linux: `posix_fallocate` ตอนจอง** (ผ่าน file descriptor ของ `SharedMemory`; ถ้า runtime ไม่เปิดให้ ใช้ touch + ตรวจพื้นที่ว่าง
  ล่วงหน้าแทน) เพื่อให้ tmpfs เต็มแล้วได้ `ENOSPC` ตั้งแต่ prepare ไม่ใช่ `SIGBUS` กลาง scan.
  ขนาด `/dev/shm` ต้องรวมใน `MemoryBudget` (ค่าเริ่มต้นมักครึ่งหนึ่งของ RAM) — ต้องวัดบน Orin (R3).
- **mlock เป็นของ creator เท่านั้น**; reader map อย่างเดียว ไม่ lock (หน้า tmpfs ที่ถูก lock โดย creator ค้างอยู่ใน RAM).
- ชื่อ block: `hsi-<uid>-<creator_pid>-<creator_start>-<scan_seq>-<kind>-<n>` (start time กัน pid ซ้ำ).

#### 1.1.1 เปรียบเทียบ backend

ตัวเลือกที่พิจารณา (ข้อ ★ = ตรวจจริงบนเครื่องนี้แล้ว; ที่เหลือมาจากความรู้เรื่อง stdlib/OS ยังไม่ได้ทดลอง):

| เกณฑ์ | A. `multiprocessing.shared_memory` | B. `mmap` เอง (`tagname=` บน Windows, `/dev/shm` บน Linux) | C. `memfd_create` + ส่ง fd (Linux) / DuplicateHandle (Windows) | D. `multiprocessing.RawArray`/`heap` | E. ไฟล์ใน ramdisk + `np.memmap` | F. lib ภายนอก (`posix_ipc`, `SharedArray`, Ray/Arrow store) |
|---|---|---|---|---|---|---|
| API เดียวทั้ง Win/Linux | ใช่ ★ (Windows) | ต้องเขียน 2 ทาง แต่บางมาก (~100 บรรทัด) ★ (Windows) | ไม่: Windows ไม่มี memfd, mmap ห่อ handle เดิมไม่ได้ ต้องใช้ ctypes | ใช่ | ไม่: Windows ไม่มี tmpfs ในตัว | ส่วนใหญ่ Linux อย่างเดียว |
| dependency เพิ่ม | ไม่มี | ไม่มี | ไม่มี (แต่ ctypes หนัก) | ไม่มี | ไม่มี | มี (และ aarch64 wheel อาจไม่มี) |
| attach ด้วยชื่อกลาง scan (Grower เพิ่ม block) | ได้ | ได้ | ต้องส่ง fd ผ่าน socket ทุกครั้ง | **ยาก**: ต้องจองก่อน spawn | ได้ | ได้ |
| กฎ RAM-only (ห้ามไฟล์/disk-backed) | ได้: Windows = pagefile section, Linux = tmpfs | ได้ (เหมือน A) + ตรวจ tmpfs เองง่ายกว่า | ได้ (anonymous) | **เสี่ยง**: Linux จำได้ว่าใช้ไฟล์ชั่วคราว ลอง `/dev/shm` ก่อนแล้วถอยไป temp dir (ดิสก์) | **ละเมิด** บน Windows | ขึ้นกับ lib |
| orphan เมื่อ crash | Linux: มี resource_tracker + sweeper; Windows: ไม่มี | Linux: ต้อง sweeper เอง (ไม่มี tracker); Windows: ไม่มี | **ไม่มี orphan เลย** (ปิด fd สุดท้ายคือหาย) | ไม่มี | มี (ไฟล์) | ต่างกัน |
| ผูกกับ lifetime เดิม (view สุดท้ายปิด mapping) | ต้องทำ adapter (BufferError ตอน `close()` ที่มี view) | **ตรงที่สุด** (ใช้รูปแบบ `MappedBlock` เดิมได้เลย) | ตรง | ตรง | ตรง | ไม่แน่ |
| คุม `fallocate`/`mlock`/ตรวจ tmpfs | ผ่าน `_fd`/buffer (ส่วนหนึ่งเป็น private attribute) | **คุมได้เต็ม** | คุมได้เต็ม | ไม่ได้ | ไม่ได้ | ไม่ได้ |
| ความเสี่ยงบน Python 3.10 | bpo-38119 (tracker) ต้อง workaround | ไม่มี | ไม่มี | — | — | — |
| ภาระดูแลโค้ด | ต่ำสุด | ต่ำ-กลาง | **สูง** | ต่ำ แต่ใช้กับงานนี้ไม่ได้ | ต่ำ | กลาง + ภาระ dependency |

ข้อสรุป: **A เป็นฐาน** (ตรง requirement, โค้ดน้อยสุด, ตรวจแล้วบน Windows) และเก็บ **B เป็นแผนสำรองทันที**
ถ้า spike 2A.1 พบว่า adapter ของ A จัดการ lifetime/tracker ไม่สะอาด — B ใช้ interface เดียวกันและต่างกันแค่ภายใน backend.
C น่าสนใจเฉพาะ Linux (ไม่มี orphan) แต่แลกด้วยความซับซ้อนมากและ Windows ใช้ไม่ได้ จึงไม่เลือก.
D และ E ตัดทิ้ง (ติดกฎ RAM-only / จองก่อน spawn). F ตัดทิ้ง (dependency, ไม่ข้ามแพลตฟอร์ม).
CUDA IPC / pinned / unified memory ของ Orin อยู่นอกขอบเขต Phase 2 (เป็นเรื่อง zero-copy ที่ผู้ใช้สั่งไม่รวม).

### 1.2 Journal (Publication และ synchronization)

Journal คือ shared block เดียวต่อ scan:

```
header : magic, version, generation, capacity, committed (int64), state(open/sealed/aborted),
         writer_pid, heartbeat_ns, last_trim, factor_error_code, late/aborted counters
columns: int64[capacity]  camera_ns, host_ns, frame_id, op_ns, proc_ns, flags
         + RawCount columns (clipped, near, level, pixels, profile_id) ขนาดคงที่
arena  : byte arena ต่อท้ายสำหรับ SaturationRecord (variable-size), column offset[capacity]
```

โปรโตคอล publish ต่อเฟรม (writer = recorder ใน acquisition process):

1. เขียนข้อมูลเฟรมลง slot ของ block (เหมือน Phase 1 ที่ `tx.binned_out` เขียนตรง).
2. เขียน metadata แถวที่ n (+ arena ถ้ามี saturation).
3. **เพิ่ม `committed = n+1` เป็นขั้นสุดท้าย** ภายใน publication lock สั้นๆ.

reader อ่าน `committed` แล้วเชื่อเฉพาะแถว `< committed` — แถวเหล่านั้น **immutable** ตลอดชีวิต scan
(append-only) จึงไม่ต้อง seqlock. `generation` ใน header ใช้แทน generation check เดิมของ `begin/commit/abort`.

เรื่อง memory ordering: Orin เป็น aarch64 (weak ordering) แต่ Python เรียก memory barrier ตรงๆ ไม่ได้.
เลือก **`multiprocessing.Lock` ส่งให้ child ตอน spawn เป็น publication lock** (acquire/release มี barrier ตามนิยาม
ทั้งสอง arch; ที่ ~124 Hz ต้นทุนเป็นไมโครวินาที). reader ใช้ `acquire(timeout)`; ถ้า timeout + heartbeat หยุด = writer ตาย.
ทางเลือก: ประกาศ `committed` ผ่าน control pipe เป็นชุดๆ (syscall = barrier ในทางปฏิบัติ) — ไม่ฟันธง
เพราะพิสูจน์ในทางปฏิบัติได้เฉพาะบน Orin (R1).

block handle ใหม่ (Grower ขยาย storage กลาง scan) ประกาศผ่าน event `blocks_added[handles]`;
reader ต้อง ack ก่อน writer เริ่มใช้ block นั้น.

### 1.3 Display ring และ Blob pool

- **Display ring**: 3 slot ขนาดภาพแสดงผลที่ bounded อยู่แล้ว (Cube preview ทำไว้ใน `46b2363`). writer เขียน slot ที่ไม่ถูกอ่าน,
  ตั้ง `seq` ก่อน/หลัง (seqlock ต่อ slot), ส่ง event เล็กๆ `display_ready(slot, seq)` ≤ 30/s. reader copy ออก
  แล้วตรวจ `seq` ซ้ำ ไม่ตรง = ทิ้ง (เอาใหม่สุดเสมอ เหมือน mailbox เดิม).
- **Blob pool**: payload ใหญ่แบบครั้งคราว — snapshot packet, `FrameStages` (raw/dark/geometry/valid/binned),
  dark reference, `factors`, smile calibration. ผู้ส่งจอง shared block ชั่วคราว ส่ง handle ใน message,
  ผู้รับ copy/attach แล้วส่ง `ack`, ผู้ส่งปล่อย block. ขนาดจำกัดเพดาน + นับใน registry.

---

## 2. Process Ownership

| ทรัพยากร | เจ้าของ (สร้าง/ทำลาย) | ผู้ใช้อื่น |
|---|---|---|
| Camera SDK handle, stream | Acquisition | GUI ผ่าน `BackendProxy` เท่านั้น |
| GPU runtime (CuPy), `SmileRuntime` | Acquisition | — |
| Frame blocks (mmap/section) | Acquisition (alloc, touch, mlock) | GUI attach อ่านอย่างเดียว |
| Journal | Acquisition เขียน | GUI อ่าน |
| Display ring | Acquisition เขียน | GUI อ่าน |
| Blob (GUI→ACQ: dark, factors) | GUI | Acquisition copy แล้ว ack |
| Blob (ACQ→GUI: snapshot, stages) | Acquisition | GUI copy แล้ว ack |
| Dark library, ไฟล์ calibration, `AppConfig` | GUI (แหล่งความจริง) | ส่ง snapshot ให้ child ตอน spawn + `config_update` |
| `StageThread`, `ScanController` state machine | GUI | — |
| HDF5 save, viewers, `FrameSequence` | GUI | อ่านจาก shared block ที่ attach แล้ว |
| นาฬิกา `perf_counter_ns` | ร่วม (system-wide) | ต้องพิสูจน์ด้วย test (R5) |

การเปลี่ยนที่ต้องทำกับเจ้าของเดิม: เดิม `ScanController` เป็นเจ้าของ backend → ใน process mode
เป็น `BackendProxy`; เดิม `MemoryPreparation` (QObject) สร้าง `PreparedStorage` ใน GUI → ใน process mode ส่ง
"storage plan" ไปให้ acquisition สร้าง รายงาน progress เป็น event แล้ว GUI attach.

---

## 3. IPC Contract

รูปแบบ: dataclass ที่ pickle ได้, มี `v` (version), `id` (สำหรับ reply), `type`. ห้ามมี numpy array หรือ bytes > 4 KB
(ไปทาง blob). ตรวจด้วย test ที่ดัก pipe.

**Command (GUI → ACQ)** ครอบคลุม engine API ที่ controller ใช้ (สำรวจแล้ว):

| กลุ่ม | ตัวอย่าง |
|---|---|
| วงจรชีวิต | `start`, `stop`, `shutdown`, `ping` |
| ตั้งค่า | `request_params`, `request_bin`, `request_target_temperature`, `request_wavelength(_range)`, `set_geometry`, `set_keep_spectrogram`, `set_scanning`, `set_raw_inverted`, `set_dark_capture_mode`, `set_saturation_tracking`, `config_update` |
| Recording | `prepare_recording(plan)`, `set_recording(active,start_ns,factors_blob)`, `take_recorded_*` (ตอนนี้เป็น "seal + ส่งสรุป" เพราะข้อมูลอยู่ใน shared แล้ว) |
| Snapshot/tap | `request_snapshot`, `request_frame_stages`, `start_raw_tap`, `stop_raw_tap` |
| กล้อง (จาก controller ตรงๆ) | `backend.set_bin`, `set_dark_reference(blob)`, `set_dark_enabled` |

**Reply (ACQ → GUI)** เฉพาะคำสั่งที่ต้องการค่าตอบ (มี timeout, ค่าเริ่มต้น 2 s; ห้ามเรียกจาก GUI thread
สำหรับคำสั่งที่เกิดถี่ — คำสั่งที่เหลือคงรูปแบบ async + `*_applied` เดิม).

**Event (ACQ → GUI)** = signal เดิมทั้งหมดของ `_SignalSink`: `frame` (ผ่าน display ring), `saturation_ceiling`,
`correction_status`, `sharpness`, `snapshot`/`frame_stages` (ผ่าน blob), `bin_applied/failed`, `params_applied/failed`,
`target_temperature_applied/failed`, `frame_rate`, `wavelength_applied/failed`, `wavelength_range_applied/failed`,
`blocks_added`, `prepare_progress/ready/failed/cancelled`, `recording_sealed`, `error`.

**Status snapshot** (ACQ → GUI, 2 Hz และเมื่อเปลี่ยน): ข้อมูลที่ controller ถามถี่แทนการ RPC ทุกครั้ง —
`temperature`, `cooling_state`, `current_bin`, `gain`, `exposure_ms`, `dark_enabled`, `line_rate_info`,
`memory_report`, `recorded_count`, `recording_stop_reason`, `factor_error`, `last_trim`, `smile_info`.

**Camera descriptor** (ส่งครั้งเดียวหลัง `open`, ใน handshake): model, serial, `info` (รวม `pixel_size`), `gain_range`,
`exposure_range_us`, `get_bins`, `bit_depth`, `sensor_bit_depth`, `target_temperature_range`, `cooling_supported`.
`ScanController.__init__` ยังเป็น synchronous (รอ handshake พร้อม progress, timeout 30 s).

**Error/health**: `error(kind, message, fatal)`, heartbeat ทุก 0.5 s (นับใน status), `HostDied` เมื่อ pipe EOF /
`Process.is_alive()==False` / heartbeat ขาด 3 s.

---

## 4. Memory Lifetime

หลักการ: ใช้ `BlockRegistry` + deferred close เดิม **ไม่สร้างระบบ refcount ใหม่**; เพิ่มเฉพาะข้ามขอบ process.

1. **สร้าง**: acquisition `allocate` → `touch` → `lock` (ตามลำดับเดิมของ `PreparedStorage`), ตั้งชื่อ, ส่ง `prepare_ready[handles]`.
2. **Attach**: GUI `attach(handle)` ทุก block (map อย่างเดียว) ส่ง `attach_ack`. เห็นครบแล้ว scan ถึงจะ arm.
3. **Unlink**: Linux — creator `unlink` ชื่อทันทีหลัง `attach_ack` (mapping ที่มีอยู่ยังใช้ได้; เคอร์เนลคืนหน้าเมื่อ mapping สุดท้ายหาย)
   → ไม่มีช่วงเวลาที่ crash แล้วเหลือ orphan ยกเว้นระหว่างสร้างกับ ack. Windows — ชื่อหายเองเมื่อ handle สุดท้ายปิด.
   ตั้งเป็น policy `unlink_on_ack=True` (ปิดได้ถ้าอนาคตต้องการ reader เพิ่มทีหลัง).
4. **ใช้งาน**: เฟรมที่ commit ถูกอ่านเป็น view ผ่าน `FrameSequence` (Phase 1.5) — viewer/HDF5 save ถือ view ของ GUI-side mapping
   → ใช้กฎ lifetime เดิมทั้งหมด (Discard/Start/F6 ปิด viewer, save worker ถือ reference เอง, cancel_all, aboutToQuit).
5. **ปล่อย**: GUI ปล่อย view สุดท้าย → registry ปิด mapping ฝั่ง GUI → ส่ง `release(scan_seq)` ให้ acquisition ปล่อยฝั่งตัวเอง.
   acquisition ปล่อยได้ก็ต่อเมื่อ GUI ack หรือ GUI ตาย. RAM คืนจริงเมื่อ **ทั้งสองฝั่ง** ปิดแล้ว (ต้อง test).
6. **Crash**:
   - Acquisition ตาย: GUI ยังถือ mapping ของเฟรมที่ commit (อ่านถึง `committed` ล่าสุดได้); scan ถูกทำเครื่องหมายว่า incomplete
     ให้ผู้ใช้ Save/Discard ตามนโยบายเดิม. ไม่มีใครเขียนต่อ.
   - GUI ตาย: acquisition เห็น pipe EOF → หยุดกล้อง, ปล่อย block, ออก.
   - Sweeper (Linux): ตอน GUI เริ่ม และตอน spawn acquisition สแกน `/dev/shm/hsi-*` ลบรายการที่ creator (pid+start time) ไม่อยู่แล้ว.
7. **Budget/Accounting**: `peak_rss` ของ GUI จะนับหน้าที่ map ร่วมด้วย → test ใช้ USS/PSS (psutil) และรวม 2 process; `MemoryBudget` นับ `/dev/shm` ด้วย.

---

## 5. Test Plan

### 2A — Storage

| กลุ่ม | ทดสอบ | ผ่านเมื่อ |
|---|---|---|
| Allocator | `SharedBlockAllocator` allocate/attach/frames/touch/lock ใน process เดียว และกับ **reader process จริง (spawn)** | reader อ่านข้อมูลที่ creator เขียน; reader ไม่ unlink ตอนจบ |
| Backend | Windows named section; Linux tmpfs (ข้ามบน Windows, รันบน Orin); ปฏิเสธเมื่อ `/dev/shm` ไม่ใช่ tmpfs | พฤติกรรมตรงกันผ่าน interface เดียว |
| ENOSPC | จอง block ใหญ่กว่า tmpfs | ได้ error ตอน prepare ไม่ใช่ SIGBUS (Orin) |
| Journal | writer process ยิง N เฟรมพร้อม SaturationRecord ขนาดต่างๆ, reader process poll | reader ไม่เคยเห็นแถว `≥ committed`; ข้อมูล = ที่เขียน; ไม่มี torn row |
| Journal stress | สุ่มจังหวะ, ยิง 1e5 commit, reader อ่านพร้อมกัน (รันบน Orin ด้วย) | 0 ความผิดพลาด |
| Generation | abort/begin ซ้ำ | reader ทิ้ง generation เก่า |
| Lifetime | create→attach→unlink→ปล่อยสองฝั่ง; วัด RAM | RAM คืน, ชื่อหาย, ไม่มี handle ค้าง |
| Orphan | kill creator ระหว่าง prepare (ก่อน ack) → รัน sweeper | segment ถูกลบ; ของ process ที่ยังมีชีวิตไม่ถูกแตะ |
| Reader crash | kill reader กลาง scan | writer เดินต่อ/จบได้ ไม่ค้าง |
| Regression | test เดิมทั้งหมดของ frame_store/recorder/raw_frames/controller | ผ่านใน **Dynamic, Local Preallocated, Shared** (parametrize) |
| Baseline | Dynamic/Local ยังเป็นค่าเริ่มต้น พฤติกรรมไม่เปลี่ยน | test เดิมไม่แตะ |

### 2B — Process isolation

| กลุ่ม | ทดสอบ | ผ่านเมื่อ |
|---|---|---|
| Import-light | child import แล้ว `PyQt5` ไม่อยู่ใน `sys.modules` | ผ่าน |
| Contract | `AcquisitionProxy` ต่อกับ child ที่ใช้ fake backend (spawn จริง) ผ่านทุก command/event ในตารางข้อ 3 | proxy ตอบเหมือน `CameraPreviewThread` (ชุด contract test เดียวกันรันกับทั้งสองโหมด) |
| ไม่มีเฟรมใน IPC | ดักทุกข้อความบน pipe ระหว่าง scan | ไม่มีข้อความ > 4 KB / ไม่มี ndarray |
| Startup/Shutdown | start/stop 20 รอบ, shutdown ปกติ, shutdown ตอนกำลัง record | ไม่มี process ค้าง, ไม่มี block รั่ว, รอบสุดท้ายใช้ RAM เท่ารอบแรก |
| Crash | kill child ระหว่าง preview / prepare / record / seal | GUI กลับ PREVIEW พร้อมข้อความ error, ข้อมูลที่ commit ยังอ่านได้, restart ได้ |
| Heartbeat | child ค้าง (sleep) | ตรวจพบภายใน ~3 s |
| Clock | เทียบ `perf_counter_ns` ของสอง process | อยู่ในกรอบที่คาด (R5) |
| Data equality | scan ด้วย fake backend ทั้ง thread mode และ process mode | cube + metadata + HDF5 เท่ากันทุกบิต |
| Fallback | สลับ mode ด้วย config/env | thread mode ทำงานเหมือนเดิม |
| A/B (PC, POA) | thread vs process: line rate, frame-id gap, GUI event-loop latency ขณะ cube preview + viewer เปิด | gap = 0; **GUI latency ดีขึ้นหรือเท่าเดิม** (ถ้าไม่ดีขึ้น = รายงานตรงๆ) |
| A/B (Orin, ภายหลัง) | เหมือนกันที่ 30/60 s | ตามเกณฑ์เดียวกัน |

---

## 6. ลำดับงานและ milestone

### Phase 2A (ประมาณ 5 ขั้น แต่ละขั้น commit ได้อิสระถ้าผู้ใช้สั่ง)

- 2A.1 `Block`/`BlockAllocator` protocol + `attach`; `_SharedMemoryBackend` (Windows/Linux, spike ตาม R10); test กับ reader process จริง
- 2A.2 Ownership/lifetime ข้าม process (unlink_on_ack, release handshake, registry), orphan sweeper
- 2A.3 Journal writer/reader + publication lock + generation; test stress
- 2A.4 ต่อ `ScanRecorder` เข้ากับ journal (โหมด shared) โดยยังรันใน process เดียวได้ — regression 3 โหมด
- 2A.5 `docs/frame_storage.md` อัปเดต + ปิด 2A ด้วยรายงาน

### Phase 2B

- 2B.0 ทำ `main.py` ให้ import เบา; ยืนยัน `AppConfig`/`camera_profile` pickle; test clock
- 2B.1 `AcquisitionHost` + control protocol + spawn/shutdown/heartbeat (fake backend)
- 2B.2 Display ring + blob pool; `AcquisitionProxy` (signal เดียวกับ thread)
- 2B.3 `BackendProxy` + camera descriptor + status snapshot; แก้ controller ให้ใช้ API ที่ระบุชัดแทน private state
- 2B.4 Recording ผ่าน shared storage (prepare ใน acquisition, attach ใน GUI), take/seal, FrameSequence
- 2B.5 Crash recovery + fallback switch + A/B tool (`tools/`) + เอกสาร

ไม่รวม: zero-copy binned cube และการ optimize อื่นที่ไม่เกี่ยวกับ Phase 2.

---

## 7. ความเสี่ยง (เรียงตามผลกระทบ)

| # | ความเสี่ยง | แผนรับมือ |
|---|---|---|
| R1 | memory ordering บน aarch64 ทดสอบบน PC ไม่ได้ | ใช้ lock เป็น barrier ที่ถูกต้องตามนิยาม; stress test บน Orin เป็นเงื่อนไขปิด 2A |
| R2 | controller เรียก backend ตรงหลายจุด (และ private state) | ทำรายการครบแล้ว (ข้อ 3); เปลี่ยนเป็น API/status ก่อนย้าย; contract test คุม |
| R3 | `/dev/shm` ขนาดจำกัด + นับเข้า RAM | ตรวจขนาดตอน prepare, รวมใน `MemoryBudget`, error ชัดเจน; วัดบน Orin |
| R4 | CUDA context 2 ตัว (GUI + acquisition) บน Orin, GPU ฝั่ง GUI (`saturation_mask/gpu.py`, `smile/*`) | วัด RAM/latency; ถ้าแพง ย้ายงาน GPU ของ GUI ไปเรียก acquisition หรือบังคับ CPU ฝั่ง GUI |
| R5 | clock `perf_counter_ns` ข้าม process (ใช้กับ motion window) | ทฤษฎี: QPC/CLOCK_MONOTONIC เป็น system-wide; พิสูจน์ด้วย test บนทั้งสองระบบ |
| R6 | GIL gain อาจไม่มากเท่าที่หวัง (งานหนักของ engine ปล่อย GIL ใน numpy/CuPy อยู่แล้ว) | วัดด้วย A/B ก่อนสรุป; รายงานตัวเลขจริง ไม่รับประกันล่วงหน้า |
| R7 | `spawn` import `__main__` ซ้ำ | 2B.0 ทำ main.py เบา + test import-light |
| R8 | callable ที่ส่งเข้า engine ข้าม process ไม่ได้ | คำถาม Q3 |
| R10 | `SharedMemory` ไม่ตรงกับ lifetime เดิม (BufferError ตอน close ที่มี view ค้าง; resource_tracker บน Linux) | spike 2A.1 พร้อม test: view ค้างแล้ว release ไม่ error, reader จบแล้ว creator ยังใช้ได้, creator ตายแล้วไม่ค้าง. ไม่ผ่านเกณฑ์ → เปลี่ยน backend ภายใน interface เดิม |
| R11 | พฤติกรรมต่าง OS ที่ test บน PC มองไม่เห็น (Linux tmpfs/ENOSPC/aarch64) | test ติดป้าย `linux_only` + รายการค้างตรวจบน Orin ในรายงานทุก milestone; ไม่บล็อกขั้นถัดไป |
| R9 | thread cap ของ BLAS ตั้งหลัง `import sklearn` อยู่แล้ว (test เดิมที่ล้มอยู่ก่อนหน้า) | child ตั้ง env เองก่อน import numpy; ไม่แก้ของเดิมใน Phase นี้ |

## 8. คำตอบที่ได้รับ (2026-12-17)

Plan ผ่านในหลักการ, เริ่ม 2A.1. Q1 `shared_memory` เป็นฐานโดยให้สไปก์ตัดสิน (ผลอยู่ใน 2A.1) · Q2 `unlink_on_ack=True`
โดย reader ที่จำเป็นต้อง attach สำเร็จก่อน unlink และไม่มี attach ที่ไม่ได้วางแผน · Q3 callback → ข้อมูล/RPC โดยรักษาพฤติกรรม ·
Q4 process mode ใช้ shared storage เท่านั้น (thread mode ยังรองรับ Dynamic/Local Preallocated) ·
Q5 ทำ Phase 2 ให้ครบถ้าผ่าน Functional Validation; ผลเร็วขึ้นบน PC ไม่ใช่เงื่อนไขหยุด (เป้าหมายคือ Orin).

### ข้อกำหนดเพิ่มก่อน implement และสถานะ

| # | ข้อกำหนด | Milestone | สถานะ |
|---|---|---|---|
| 1 | ตรวจ resource tracker (Python 3.10, creator/reader ใช้ tracker ร่วม); ห้ามสมมติว่า unregister ฝั่ง reader ปลอดภัย | 2A.1 | **เสร็จ**: ไม่ปลอดภัย พิสูจน์แล้ว; attach ไม่แตะ tracker (`tests/test_shm_backend.py`) |
| 2 | Recovery protocol เมื่อ process ถูก kill ขณะถือ publication lock + กู้ last known safe commit | 2A.3 | **เสร็จใน 2A.3**: `recover()` / `JournalReader.poll()`; kill ทุกจุดของ protocol, kill ขณะถือล็อก, reader ตายขณะถือล็อก (ดู "ผล 2A.3") |
| 3 | Display ring: sync ถูกต้องบน ARM64 และไม่บล็อก acquisition | 2B.2 | ออกแบบด้านล่าง |
| 4 | Memory budget ไม่ double-count shared physical memory + ตรวจ release handshake | 2A.1 (นับ) / 2A.2 (handshake) | **เสร็จใน 2A.2**: `remote_held_*` ใน registry (ไม่ใส่ใน `mapped_bytes`, ไม่นับเป็น reclaimable ขณะ reader ยังถือ), handshake `blocks`/`attached`/`released`, `reader_lost`; test ด้วย process จริง + fault injection |
| 5 | แยก RAM-only storage ออกจาก memory lock และ swap policy | 2A.1 | **เสร็จ**: `backing` / `locked` / `swappable` แยกกัน (`SharedBlock.residency()`), reader ไม่ lock/touch |
| 6 | Fault injection: crash ระหว่าง lock, attach, unlink, release | 2A.1 (attach/unlink/release) / 2A.3 (lock) | **เสร็จ**: attach/unlink/release (2A.1); lock (2A.3): ฆ่า writer ที่ทุกจุดของ protocol (11 จุด), ที่เวลาสุ่ม 3 แบบ, writer ค้างในล็อก, reader ตายในล็อก, ไม่มีคำตัดสิน holder |
| 7 | POA ไม่มี frame id/timestamp: รายงาน frame loss เป็น *not countable* ไม่ใช่ศูนย์ | A/B tool, 2B | บันทึกใน test plan ข้างล่าง |
| 8 | Chunking สำหรับ IPC payload ที่มี block handle จำนวนมาก | 2A.1 | **เสร็จ**: `chunk_handles` / `HandleAssembler` + test |

#### ผลสไปก์ 2A.1 (ย่อ)

- `SharedMemory` **ใช้เป็นฐานได้** แต่ต้องมี adapter 3 อย่าง: (ก) attach ไม่แตะ tracker, (ข) "take over" mmap/fd ออกจากอ็อบเจ็กต์
  `SharedMemory` (ใช้ `_mmap`/`_buf`/`_fd` ซึ่งเป็น private — ตรวจตอนสร้าง backend; ถ้าหาย → ถอยไป `mmap` backend อัตโนมัติ)
  เพื่อให้ปิด mapping ตาม view สุดท้ายแบบ Phase 1 (มิฉะนั้น `close()` ล้ม `BufferError` และ fd รั่ว), (ค) ตรวจ tmpfs + `posix_fallocate`.
- มี backend สำรอง `mmap` (ไม่มี private attribute, ไม่มี tracker) ใช้ interface เดียวกัน; test ทุกข้อรันกับทั้งสอง.
  ข้อเสนอ: คง `shared_memory` เป็นค่าเริ่มต้นตามที่อนุมัติ; **ไม่จำเป็นต้องเปลี่ยน backend** ในตอนนี้ — ความเสี่ยงคือพึ่ง private attribute
  ซึ่งมี self-check + fallback. ถ้าเจอปัญหาบน Orin/Python รุ่นอื่น ให้ตั้ง `HSI_SHM_BACKEND=mmap`.
- **ข้อค้นพบ**: `mmap.mmap(fd, ...)` ของ Python เก็บ fd สำเนาหนึ่งตัวต่อ mapping ตลอดอายุ (anonymous mmap ไม่มี) → scan หลายร้อย block
  ใช้ fd หลายร้อยตัวทั้งฝั่ง creator และ reader; `ulimit -n` ปกติ 1024. จัดการด้วย `ensure_descriptors()` (ยกเพดาน soft ไปหา hard,
  ไม่ได้ก็ล้มอย่างสะอาดตอน prepare สำหรับ block ที่วางแผนไว้ หรือที่ block ที่ข้ามเพดานสำหรับ block ที่เพิ่ม/attach กลาง scan) + test. ควรพิจารณา block ที่ใหญ่ขึ้นในโหมด shared (วัดบน Orin).
- Python บน PC: anaconda base เป็น **3.13.5** ไม่ใช่ 3.10 (ที่ Orin ใช้ 3.10); Python 3.10.11 อยู่ที่ `python3` (Store). ทดสอบทั้งสอง.
  Linux จริงทดสอบผ่าน WSL (Ubuntu 20.04, Python 3.8; ตอนนี้มี numpy 1.17 + pytest 4.6 แล้ว รัน test ของ Phase 2 ได้ทั้งชุดด้วย `--noconftest` + shim ที่ stub โมดูลภายนอก).

#### ผลรีวิวอิสระของ 2A.1 (3 มุม + ผู้พิสูจน์แย้ง) และการแก้

พบและแก้แล้ว (ทุกข้อพิสูจน์ซ้ำได้ มี test ที่ล้มเมื่อย้อนโค้ด — ลอง mutant 6 แบบบน Linux ล้มครบ):
reader ที่ attach ล้ม (`ENOMEM`/`EMFILE`) ทำให้ stdlib unlink ชื่อของ creator · `release()` ของ creator ลบชื่อก่อนที่ reader
ที่วางแผนไว้จะ attach (ขัด `unlink_on_ack`) · bookkeeping ของ `acknowledge` (ack ช้าหลัง unlink เป็น `KeyError`, รายงานชื่อที่ไม่ได้ลบเอง,
`KeyError` กลางรายการทิ้งผลที่ทำไปแล้ว) · `tmpfs_check` ตัดสินจาก mount แรกแทนที่จะเป็น mount บนสุด · `owner_alive` พึ่งเวลา wall-clock
ของ psutil (ใช้ ticks จาก `/proc` แทน) · test ที่ flaky (บันทึก tracker call ที่ไม่เกี่ยว), test ที่ขึ้นกับ `/dev/shm` ส่วนกลาง,
ช่องว่างของ test (fd ตอน attach, `_fallocate`, `ensure_descriptors` ตอน attach, fallback ไป `mmap`, PID reuse).
ข้อที่ผู้พิสูจน์แย้งตีตก: "ล้มก่อน scan เริ่มไม่ได้" (จริงสำหรับ block ที่วางแผน เพราะ `prepare_storage` จองครบก่อนเริ่ม; เอกสารปรับถ้อยคำแล้ว).

#### ผล 2A.2 (ownership protocol) และรีวิวอิสระ

ทำแล้ว: `OwnerSide`/`ReaderSide` (ดู `docs/frame_storage.md` "Ownership protocol"), `allocator.register_reader/drop_reader`,
registry `remote_hold/remote_free`, `estimate_memory` รู้ block ที่ reader ถือ, `sweep_at_startup()` ใน `main.py`.
รีวิวอิสระ (1 reviewer, repro ทุกข้อ) พบและแก้แล้ว: batch id ซ้ำข้าม scan/การรีสตาร์ท reader (reader ทิ้ง announce ของ scan ใหม่เงียบ ๆ) ·
`attach_failed` ไม่คืน hold ของ block ที่ล้ม/ยังไม่ได้ลอง · ack ของ reader ที่ถูกตัดชื่อทิ้งไปแล้วยังนับ (unlink ก่อนที่ reader อื่นจะ attach) ·
attach ซ้ำชื่อเดิมรายงาน released ทั้งที่ยัง map อยู่ · `reader_lost` ของ id ที่ไม่เคยวางแผนลดจำนวน reader · assembler ค้างหลัง handle เสีย ·
`flush` ทำชื่อหายเมื่อ transport ล้ม · test ที่พึ่ง `sleep`. ทุกข้อมี test; mutant 17 แบบถูกฆ่าครบ (ข้อ "ack ของ reader ที่ตายแล้วใน allocator" ซ้ำกับ guard ของ OwnerSide จึงไม่มี test แยก).
ข้อจำกัดที่ยอมรับ: บน Windows `unlink` เป็น no-op จึงทดสอบการ "ปฏิเสธ attach หลัง unlink" ไม่ได้ (Linux เท่านั้น).

#### ผล 2A.3 (journal, recovery, fault injection) และรีวิวอิสระ

ทำแล้ว: `modules/acquisition/journal.py` (ดู `docs/frame_storage.md` "Journal"), `tools/journal_stress.py`, `tests/test_journal.py` (139 test).
หนึ่ง journal ต่อ scan ใน block เดียว (local หรือ shared) · publish = เขียน frame → payload → แถว (check word **เป็นตัวสุดท้าย**) →
ล็อก → commit record + shadow + heartbeat → ปล่อยล็อก · reader อ่าน commit record *ในล็อก* แล้วอ่านแถว `< committed` แบบ lock-free ·
`recover()` ตรวจ prefix ที่ถูกต้องของแถว (check, ordinal, ขอบเขต payload, CRC) อ่านแบบ lock-free ได้โดยไม่ต้องใช้ล็อก.

**ปรับจากแผนเดิม (ไม่เปลี่ยน architecture):** "frame_id ต่อเนื่อง" ใช้ไม่ได้ (frame id ข้ามได้จริงเมื่อกล้องทิ้งเฟรม) จึงใช้ *ลำดับแถว*
(`row` ordinal) ใน check ของแถวแทน; `min(committed, shadow)` กลายเป็น "ค่าที่อ้างถึง (record ถ้าผ่าน check ไม่งั้น shadow) แล้วตัดด้วย prefix ที่ validate ได้";
`lock_owner` เป็น holder word ที่ *writer* เขียน (reader เขียน header ไม่ได้ เพราะ mapping เป็น read-only) — reader ที่ตายขณะถือล็อกจึงกู้ผ่านคำตัดสินของ owner (`holder_is_dead`) ไม่ใช่ผ่าน header.
เจอระหว่างทำ: `owner_alive` มองลูกที่ถูก kill แต่ยังไม่ถูก join (zombie บน Linux) ว่ายังมีชีวิต → แก้ใน `shm_backend` พร้อม test (Linux).

**ผลวัด (Windows 11, 24 CPU; หน่วย µs; `bench` จาก `tools/journal_stress.py`; ทุกรอบ errors = 0, stalls = 0):**

| สถานการณ์ | stage p50 / p99 / p99.9 / max | publish p50 / p99 / p99.9 / max | lock wait max | visibility p50 / p99 / p99.9 / max |
|---|---|---|---|---|
| 124 Hz, เฟรม 2 MB, 60 s (7,440 commit), Py 3.13 | 54 / 418 / 666 / 972 | 15 / 84 / 266 / 881 | 111 | 119 / 769 / 1,200 / 1,575 |
| เหมือนกัน, Py 3.10 | 51 / 368 / 708 / 973 | 15 / 91 / 314 / 1,069 | 317 | 119 / 754 / 1,358 / 1,808 |
| เหมือนกัน, **Linux x86 (WSL, Py 3.8)** | 71 / 532 / 888 / 1,429 | 31 / 132 / 234 / 390 | 278 | 147 / 948 / 1,573 / 2,235 |
| ไม่หน่วง 1e5 commit, 1 reader, Py 3.13 | 18 / 49 / 161 / 445 | 7 / 23 / 74 / 816 | 361 | 40 / 136 / 276 / 659 |
| 1e5 commit, 2 readers, Py 3.10 | 17 / 42 / 130 / 275 | 7 / 32 / 102 / 264 | 220 | 46 / 138 / 272 / 913 |
| 1e5 commit, batch 8 (12,500 publish), Py 3.10 | 14 / 25 / 65 / 954 | 7 / 25 / 80 / 1,534 | 106 | 105 / 231 / 532 / 2,083 |
| 1e5 commit verified (ทุกแถว/payload/frame เทียบกับค่าที่ควรเป็น), 2 readers, Py 3.10 | — | 5 / 19 / 73 / 410 | 394 | — |

(visibility = เวลาจาก writer ประทับ `host_ns` ถึง reader เห็นแถว โดย reader ที่หมุนอ่านอย่างเดียว; ค่า p99.9 ต้องมีตัวอย่าง ≥ 1,000 — รอบ 124 Hz มี 7,440, รอบอื่น 1e5.)
ตารางวัดก่อนแก้จากรีวิว; รอบเร็ว (Py 3.10, 20 s + 20k แถว) *หลังแก้* ได้ค่าระดับเดียวกัน (124 Hz: publish p50 13 / p99 67 / p99.9 241, lock wait max 80, visibility p99.9 561; ไม่หน่วง: publish p99.9 61–70) ยกเว้นรอบ 2 reader ครั้งเดียวที่ visibility p99.9 = 6.1 ms (max 6.8 ms) จาก 20k ตัวอย่าง; รันซ้ำ 5 รอบ × 1e5 commit × 2 reader ไม่เจออีก (p99.9 197–258 µs, max 534–1,872 µs) จึงถือเป็นการแย่ง CPU ครั้งเดียวของเครื่อง ไม่ใช่พฤติกรรมของ protocol — รอบเต็มบน Orin จะยืนยัน.
Litmus message-passing ใต้ล็อก: 0 violation ทั้ง 3 ระบบ (400k รอบ); แบบไม่ล็อกก็ 0 บน x86 ตามที่คาด (TSO) — **หลักฐานของ aarch64 ต้องมาจาก Orin**.

**ผลรีวิวอิสระ** (3 มุม: memory ordering/crash consistency, API/state machine, ความพอเพียงของ test + mutation 55 แบบ; ผู้พิสูจน์แย้งยืนยัน 23 ข้อ, 1 ข้อพิสูจน์บนเครื่องนี้ไม่ได้ (test ที่ใช้ขอบ 20 ms), ตีตก 0 ข้อ, ไม่มี high):
ไม่พบข้อบกพร่องในตรรกะ ordering/recovery. พบและแก้แล้วทุกข้อ (มี test ที่ล้มเมื่อย้อนโค้ด):
exception ใน critical section ทำให้ books ของ writer ตามหลัง header แล้ว `abort()` ทำให้ `committed` ถอยหลัง (reader ได้ `JournalCorrupt`) →
books ตาม commit record ทันที + แปลง holder/ล็อกใน `finally` ·
journal ที่ sealed แล้วถูกรายงาน `dead` เมื่อล็อกค้างหลัง writer จบปกติ → จำสถานะ finished ·
timeout เป็น `inf`/ใหญ่เกินทำให้ `OverflowError`, และ timeout ของล็อกบน Linux เป็นเวลา wall-clock (NTP ขยับนาฬิกาหลัง boot บน Orin ทำให้รอเพี้ยน) → รอเป็น slice ≤ 10 ms กับ deadline แบบ monotonic ·
payload เป็น numpy array/memoryview ที่ item > 1 byte ล้ม → รับ buffer ใดก็ได้ (เก็บเป็น bytes) ·
abort reason เขียนแม้ abort ไม่สำเร็จ และไม่มีใครอ่านได้ → เขียนใน critical section และเปิดใน `JournalView`/`RecoveryReport` ·
`died_holding_lock` ไม่เห็นกรณี kill ระหว่างเคลียร์ holder กับปล่อยล็อก → `RecoveryReport.lock_stuck` จาก reader ·
`owner_alive` บน Windows ยอม start time ต่างได้ 2 วินาที (pid ที่ถูกใช้ซ้ำภายใน 2 วินาทีดูเหมือน writer เดิม — จำลองซ้ำได้ 5/5) → 5 ms, และไม่มี psutil ใช้ `OpenProcess`/`GetExitCodeProcess` แทน `os.kill(pid, 0)` ที่ไม่ใช่การตรวจบน Windows ·
ช่องว่างของ test (mutant ที่รอดจากชุดเดิม): ไม่มี test ว่าอ่าน commit record *ก่อน* ปล่อยล็อก (เพิ่ม test ด้วยล็อกสอดแนม), thread test กลืน exception และไม่มี positive control, harness อ่านแต่ละแถวครั้งเดียว (เพิ่ม audit ท้ายรอบ + tamper control สองแบบ), random-kill ผูกกับนาฬิกา (ล้มบนเครื่องเร็วกว่า 1.4 เท่า → ผูกกับจำนวนแถวที่ reader เห็น), ขอบ arena/capacity, readable หลัง writer ตาย, exception ใน critical section, `wait()`, seq ย้อน, arena_used, tolerance ของ recovery scan และ latency (เพิ่ม bound ด้านขนาดและหน่วย).
Mutant ของการแก้และของ test ใหม่ 23 แบบถูกฆ่าครบ (1 แบบเทียบเท่าโดยตรรกะ จึงตัดโค้ดส่วนเกินทิ้ง; mutant ของ zombie ฆ่าได้เฉพาะบน Linux).

**ข้อจำกัดที่ยอมรับ (บันทึกไว้ ไม่แก้ใน 2A.3):**
(1) reader มากกว่าหนึ่งตัว: ถ้า reader ตัวหนึ่งตายขณะถือล็อก owner ตอบ `holder_is_dead` ไม่ได้ตราบที่ reader อื่นยังอยู่ → writer เก็บแถวไว้เป็น staged (ไม่เสียข้อมูล, มี warning) จนกว่าจะปล่อยหรือ writer จบ; นโยบายสำหรับหลาย reader ไปตัดสินใน 2B (ตอนนี้ reader คือ GUI ตัวเดียว).
(2) fault injection ฆ่าได้เฉพาะระหว่างการเขียน *ทั้ง* commit record (เก็บเป็น slice เดียว) — "record ขาดครึ่ง" ทดสอบโดยเขียน block ตรง ๆ ไม่ใช่โดย kill (ต้องแก้ writer ให้เขียนทีละ word ถึงจะทำได้ ซึ่งผิดจากโค้ดจริง).
(3) ไบต์ของ frame ไม่มี checksum (ครอบคลุมด้วยลำดับ: frame เขียนก่อนแถว); จึงตรวจได้เฉพาะ metadata + payload.

#### ผล 2A.4 (ScanRecorder บน journal) และรีวิวอิสระ

**สิ่งที่ทำ.** `modules/acquisition/scan_journal.py` (ใหม่) + hook ใน `recorder.py` / `frame_store.py`. `prepare_storage(plan, journal=JournalConfig(...))` สร้าง journal 1 ก้อนต่อ 1 การบันทึก (allocator เดียวกับ frame: shared → journal เป็น shared ด้วย). **Recorder ยังถือ list เดิมเป็นแหล่งความจริง (dual write)** engine/GUI/test เดิมจึงไม่ต้องแก้: `commit()` เขียน frame ลง slot → `journal.record()` (stage + publish 1 แถว) → append list. process ที่ไม่มี list สร้างการบันทึกกลับจาก journal + frame block ได้ (`RecordingReader.attach(manifest, lock)`; `storage.manifest()` บอก handle ของ journal และ block ตามลำดับ, `update()` หลัง Grower เพิ่ม block). payload ของแถว = `SaturationRecord` แบบ bytes ที่ round-trip ตรงทุกบิต (ทุก dtype / array ที่เป็น None ได้) และ `profile_id` ส่งครั้งเดียวที่แถวแรกที่ใช้. `HSI_RECORDING_JOURNAL=1` ทำให้ *ทุก* recording ในชุดเทสต์เป็น journaled และเทียบ "สร้างจาก journal" กับ list ทุกช่อง ทุก index ตอน `take_frames` (`verify_parity`) — suite เดิมจึงเป็น regression ของ 2A.4 ไปในตัว.

**ผลตรวจ (หลังแก้ตามรีวิวแล้ว ทุกชุดรันทีละไฟล์).**

| ชุด | Windows Py 3.10 | Windows Py 3.13 |
|---|---|---|
| `test_scan_journal` (ใหม่: codec, 3 โหมด, trim, strict/best-effort/late, off-slot, arena เต็ม, journal เต็ม, attach จาก manifest + Grower, thread อ่านขนาน, ฆ่า recorder process) | 45 ผ่าน | 45 ผ่าน |
| `test_frame_store` / `test_raw_frames` / `test_scan_memory_controller` × {local, shared:shared_memory, shared:mmap} × {journal ปิด, เปิด+parity} | 36/63/17 (local); 35+1 skip/63/17 (shared) ทั้ง 12 ชุดผ่าน | เหมือนกัน |
| `test_shm_backend` / `test_shared_blocks` / `test_block_ownership` / `test_journal` | 39+14s / 31+2s / 31+6s / 139 | เหมือนกัน |

ข้าม (skip) = test เฉพาะ Linux หรือเฉพาะ local-allocator เหมือนเดิม. ข้าม process: `python tools/recording_check.py` — recorder จริงใน process ลูก (spawn), parent map block แบบ read-only แล้วเทียบ *ทุกแถว* (stamp, id, RawCount + profile, SaturationRecord ทุกรูปแบบ, frame binned ที่ crop keystone, raw) กับ source ที่คำนวณซ้ำได้: 300 เฟรม @300 Hz และ 3000 เฟรมเต็มสปีดไม่มี error; ฆ่า recorder กลางทาง 3 seed (kill jitter) — ได้ safe commit ครบ ทุกแถวที่ publish อ่านกลับตรง, writer ถูกตัดสินว่า dead.
Mutant 14 แบบ (slot เลื่อน, codec ผิดความกว้าง, profile index, คอลัมน์ผิด, flag หาย, op_ns เพี้ยน, parity ข้ามการเทียบ frame, ไม่ seal, ไม่ปล่อย mapping, `kept` ถูกเมิน ฯลฯ) ถูกฆ่าครบ — 2 แบบแรกรอด (parity เทียบ frame กับ view ของ slot เดียวกัน = ซ้ำซ้อน; `kept` ไม่มี test) จึงเพิ่ม test ที่แก้ copy / สลับ index / ตรวจ kept_rows.

**รีวิวอิสระ (3 มุม: writer / reader+codec+manifest / compat+resource, พร้อมผู้พิสูจน์แย้ง): 17 finding, ยืนยัน 16, ปัดตก 1 (ขนาด arena — อ่านค่าคงที่ผิด). แก้ครบ:**
- (medium) `best_effort` + journal เต็ม (capacity + 1024) เคย *หยุด scan* ทั้งที่ไม่มี journal ไม่เคยหยุด → ตอนนี้ **degrade**: scan เดินต่อเหมือนเดิม, journal หยุดที่แถวสุดท้ายและบอก (`overflow`).
- (medium) capacity ของ journal คำนวณจาก budget ทั้งก้อน (รวม raw) → ใหญ่เกิน ~10× เมื่อเปิด Keep Spectrogram → ใช้เฉพาะสัดส่วน record.
- (medium) parity ล้ม/seal พังใน `take_frames` ทำให้ `storage.close()` ไม่ถูกเรียก (Grower + block ค้าง) → ปิด storage เสมอ แล้วค่อย raise.
- (medium) reader บอกไม่ได้ว่าแถวไหนคือ "ที่ recorder เก็บจริง" (แถวหางจาก commit ที่ชนกับ disarm, และ window trim) → `journal.kept` + `reader.kept_rows(kept, window)` ใช้กฎ window เดียวกับ `take_frames` (`window_rows`).
- (low) frame ใน slot จริงแต่ raw ไม่มี slot ถูกซ่อน (`F_LATE` ทั้งแถว) → ตัดสินต่อ stream (`rec_slot` NONE ก็ต่อเมื่อ record ไม่มี slot).
- (low) `manifest()` หลัง close พัง → จำ handle ไว้; `update()` ของ reader ในกระบวนการเดียวกัน (from_storage) ใช้ไม่ได้หลัง Grower โต → รองรับ; `_learn` ซ้ำ profile id เมื่ออ่านพลาดกลางคัน → ทำแบบ all-or-nothing; `PROFILE_LOST` ผิดเมื่อ saturation เป็น stand-in แต่ RawCount จริง; parity ว่างเปล่าสำหรับแถวที่ drop และไม่เช็คความยาว list → เข้มขึ้น; parity ก่อน seal ทำให้ล้มเทียมถ้า publish สุดท้ายค้าง → seal ก่อน.
- (low) `take_frames` อาจบล็อกถึง ~2 s เมื่อ lock ค้าง → seal 0.25 s / abort 0.05 s; `report['journal'].state` เป็น `open` ทั้งที่ถูก abort → ปิด journal ก่อนสรุป; journal block ไม่ถูก `mlock` → ล็อกแบบ best effort.

**ข้อจำกัดที่ยอมรับ (บันทึกไว้).**
(1) หน่วยความจำของ journal ไม่อยู่ใน `MemoryEstimate` (แถว 144 B + arena 1 KiB ต่อเฟรม; 9.4 MiB สำหรับ 124 Hz × 60 s, 167 MiB สำหรับ 149,000 เฟรม; <1 % ของเฟรมที่มันอธิบาย) — ถ้าจะนับต้องแก้สูตรของ estimate (ทำใน 2B ถ้าเห็นว่าจำเป็น).
(2) frame ที่ไม่อยู่ใน shared slot (`best_effort` late, หรือ frame ไม่พอดี slot) process อื่นเห็นเป็น `None` — โหมด process ต้องใช้นโยบาย `strict`.
(3) แถว journal คือทุกเฟรมที่ commit; "เฟรมที่เก็บจริง" ต้องมาจากเจ้าของ (`kept` + window) — ใน 2B ส่งไปกับ event หยุด scan ทาง control pipe.
(4) `op_ns` ในโหมด journal วัดก่อน publish (เวลา publish ของ journal รายงานแยกใน `storage_report['journal']`).

#### ออกแบบเพิ่มตามข้อ 2 และ 3 (implement ใน 2A.3 / 2B.2)

**Publication lock ถูก kill (ข้อ 2).** ห้ามให้ใครรอ lock ที่เจ้าของตายแล้ว: ทุกการ acquire มี timeout (reader ~100 ms, writer ~50 ms)
และ journal header เก็บ `lock_owner_pid/start` + `heartbeat_ns`. ถ้า acquire หมดเวลาและเจ้าของตาย/heartbeat ขาด reader *ไม่* ปลดล็อก
แต่ประกาศ writer-dead และอ่านแบบ lock-free ได้ปลอดภัยเพราะ: (ก) แถว `< committed` ไม่เปลี่ยน, (ข) ตัวนับ `committed` เขียนเป็นขั้นสุดท้าย
ของแต่ละเฟรม และอีกสำเนา `committed_shadow` เขียนก่อนเริ่มแถวถัดไป — **last known safe commit** = `min(committed, shadow)` ที่ผ่านการตรวจ
`frame_id` ต่อเนื่องและ checksum ของ metadata ของแถวสุดท้าย (แถวที่ crash กลางทางไม่ผ่านการตรวจจึงถูกตัดทิ้ง).
การตายระหว่างถือ lock จึงทำให้เสียอย่างมากเฟรมที่กำลัง commit เฟรมเดียว และ scan ถูกทำเครื่องหมาย incomplete.

**Display ring บน ARM64 (ข้อ 3).** ทิศทางข้อมูลเป็นทางเดียว (acquisition → GUI) และ writer *ไม่เคยรอ* GUI: มี 3 slot,
writer เขียน slot ที่ไม่ใช่ "latest" และไม่ใช่ slot ที่ reader ประกาศว่ากำลังอ่าน; ถ้าหาไม่ได้ ก็ *ทิ้งเฟรมแสดงผลนั้น* (ไม่บล็อก).
ลำดับ: writer เพิ่ม `seq` เป็นเลขคี่ → เขียนภาพ → เพิ่มเป็นเลขคู่ → ส่ง event `display_ready(slot, seq)` ทาง control pipe.
การ publish ผ่าน pipe (syscall) เป็น barrier ในทางปฏิบัติ; reader ตรวจ `seq` ก่อน/หลัง copy และทิ้งถ้าไม่ตรง.
ความถูกต้องบน aarch64 ตัดสินด้วย stress test บน Orin (อยู่ในรายการ Pending ด้านล่าง); ถ้ามี fence ที่พิสูจน์ได้ใน Python
(เช่น lock ที่เบากว่า) จะเปลี่ยนใน milestone นั้นโดยไม่แตะ interface.

**Frame loss บน POA (ข้อ 7).** POA ไม่ให้ frame id/timestamp: เครื่องมือ A/B และ test รายงาน `frames_lost = None`
("not countable") พร้อมเหตุผล ไม่ใช่ 0; ตัวชี้วัดที่ยังนับได้คือ line rate และจำนวนเฟรมที่ recorder รับ เทียบกับเวลา.
เฉพาะกล้องที่มี id (GigE fxo992) รายงานจำนวน gap จริง.

## 8.1 Pending Orin Validation (แยกรายการ ไม่บล็อก milestone ถัดไป)

| มาจาก | สิ่งที่ต้องตรวจบน Orin (aarch64, Python 3.10) | สถานะ |
|---|---|---|
| 2A.1 | `python3 -m pytest tests/test_shm_backend.py tests/test_shared_blocks.py` (ชุดเต็ม, ไม่ข้าม linux_only) และ `HSI_FRAME_ALLOCATOR=shared` กับ `test_frame_store/test_raw_frames/test_scan_memory_controller` | ค้างบน Orin (ผ่านบน Linux x86 WSL: `test_shm_backend` 51, `test_shared_blocks` 33 รวม linux_only) |
| 2A.1 | ขนาด `/dev/shm` เทียบขนาด scan จริง, พฤติกรรม ENOSPC, `ulimit -n` จริงของ session ที่รันแอป | ค้าง |
| 2A.1 | `mlock` ของ block ที่สร้างผ่าน `/dev/shm` (ขีดจำกัด memlock, ผลกับ zram) | ค้าง |
| 2A.1 | Linux + Python >= 3.13: the `track=False` attach branch (no interpreter available here runs it); Python 3.10 on the Orin: the reader-attach-fails scenario (`ENOMEM`/`EMFILE` must not remove the creator's segment) and `test_shm_backend.py` 6x in a row (a test that recorded unrelated tracker calls was flaky on 3.8) | ค้าง |
| 2A.2 | `python3 -m pytest tests/test_block_ownership.py` บน Orin: การปฏิเสธ attach หลัง unlink, reader ถูก `kill` กลางการ attach, sweeper ลบชื่อของ creator ที่ตาย (`linux_only` 6 test) | ค้างบน Orin (ผ่านบน Linux x86 WSL: 37 test, ไม่ข้ามเลย) |
| 2A.2 | จำนวน fd ต่อ reader เมื่อ scan จริงมีหลายร้อย block + `reader_lost` ตอน process ตายจริง (ไม่ใช่ pipe ปิด) | ค้าง |
| 2A.3 | **เกณฑ์ปิด 2A**: `python3 tools/journal_stress.py stress --count 100000` (verify ทุกแถว/payload/frame, 2 reader) และ `litmus` บน aarch64 ต้อง 0 error / 0 violation; รันซ้ำหลายรอบและตอน CPU โหลด | ค้าง |
| 2A.3 | `python3 tools/journal_stress.py latency --rate 124 --seconds 60` บน Orin กับเฟรม fxo992 จริง: รายงาน p50/p99/p99.9/max ของ stage, publish, lock wait, visibility (เทียบกับตารางของ PC ด้านบน) | ค้าง |
| 2A.3 | `python3 -m pytest tests/test_journal.py` ชุดเต็มบน Orin (kill ทุกจุด, random kill, hung writer, reader ตายในล็อก; รวม zombie `linux_only`) และ `JOURNAL_STRESS_N=100000` | ค้าง (ผ่านบน Linux x86 WSL) |
| 2A.3 | ผลของ clock step: `date -s` ย้อนหลังระหว่างล็อกค้าง — publish/poll ต้องคืนใน ≤ ~1 slice (10 ms) + timeout, ไม่ใช่ตามขนาด step | ค้าง |
| 2A.4 | `HSI_FRAME_ALLOCATOR=shared HSI_RECORDING_JOURNAL=1` กับ `test_frame_store/test_raw_frames/test_scan_memory_controller` และ `python3 -m pytest tests/test_scan_journal.py` บน Orin (รวมทดสอบฆ่า recorder process) | ค้างบน Orin (ผ่านบน Linux x86 WSL Py 3.8: `test_scan_journal` 45 รวม kill 3 seed, `recording_check --kill-at 800` ได้ safe commit 1040 แถวตรงทุกแถว, `/dev/shm` สะอาด) |
| 2A.4 | `python3 tools/recording_check.py --frames 20000 --rate 124` และ `--kill-at 5000` บน Orin: ทุกแถวตรง, recorder latency (`storage_report['journal']` stage/publish p99.9) กับเฟรม fxo992 จริง | ค้าง |
| 2A.4 | arena พอสำหรับ scan ที่ saturate หนักจริง (`sat_dropped` ต้องเป็น 0) และ `mlock` ของ journal block บน Orin | ค้าง |
| 2B.1 | `tests/test_acquisition_process.py` + `tests/test_ipc_messages.py` บน Orin (Py 3.10/aarch64): spawn→ready, heartbeat/kill/hang, parent ถูกฆ่า, ไม่มี zombie; เวลา spawn→ready | ค้าง (ipc ผ่านบน Linux x86; process ผ่านบน Windows) |
| 2B.0 | `python3 -m pytest tests/test_process_prereqs.py` บน Orin: เฉพาะ clock ข้าม process (CLOCK_MONOTONIC บน aarch64) และ import-light บน Py 3.10 จริง | ค้าง (ผ่านบน Linux x86 WSL: clock + main เบา) |
| 2B.2 | `python3 tools/ring_stress.py --seconds 60` (flat-out) และ `--read-ms 15`, `--stall-ms 120 --rate 250`, `--shape 512x1024` บน aarch64: 0 mismatch / torn / stale / seq regression — หลักฐาน memory ordering ของ ring (รันซ้ำหลายรอบ และตอน CPU โหลด) | ค้าง (ผ่านบน Windows และ Linux x86 WSL) |
| 2B.2 | `python3 -m pytest tests/test_display_ring.py tests/test_blob_outbox.py` บน Orin (Py 3.10): reader/writer ตายคาล็อก, POSIX unlink ของ block, stress ข้าม process | ค้าง (ผ่านบน Linux x86 WSL Py 3.8) |
| 2B.2 | `python3 -m pytest tests/test_display_process.py` และ `tests/test_acquisition_proxy.py` (แยกไฟล์) บน Orin Py 3.10; `test_the_ring_was_attached_once_...` ที่ข้ามบน Windows (ชื่อ state block ต้อง attach ซ้ำไม่ได้) | ค้าง |
| 2B.2 | `python3 tools/display_latency.py --seconds 30 --rate 124 --shape <ขนาดเฟรมแสดงผลจริงของ fxo992>` บน Orin: publish p50/p99, wakeup, display latency; แล้ววัดซ้ำด้วย `HostSpec.display_check=False` เพื่อตัดสินว่าต้อง CRC หรือไม่ | ค้าง |
| 2B | A/B thread vs process ที่ 30/60 s ด้วย fxo992 (line rate, frame-id gap, GUI latency) | ค้าง |
| 2B | CUDA context สองตัว (GUI + acquisition) RAM/latency | ค้าง |
| 2B.3 | `python3 tools/process_camera_check.py --seconds 10` กับ fxo992 (GigE/Harvesters) บน Orin: connect → preview → gain/exposure/bin → stop/start → disconnect/reconnect → ฆ่า process แล้วกู้ → ปิด; ต้องผ่านทุกขั้น และกล้องเปิดซ้ำได้ใน process ของ GUI หลังปิด (Harvesters/GenTL producer ปล่อย handle เมื่อ child จบ) | ค้าง (ผ่านบน PC กับ POA Apollo-M MAX และ synthetic, Py 3.10/3.13) |
| 2B.3 | `python3 tools/app_shutdown_check.py --mode both --runs 5` บน Orin (display จริงหรือ offscreen): exit 0, ไม่มี process ค้าง, ไม่มี Qt/QThread noise — ทั้ง thread และ process mode | ค้าง (ผ่านบน PC 3 รอบ × 2 โหมด × Py 3.10/3.13) |
| 2B.3 | **GPU Runtime / Camera Resource Cleanup บน CUDA จริง:** PC เครื่องนี้ไม่มี CUDA/CuPy (`ModuleNotFoundError: cupy`, ไม่มี `nvidia-smi`) จึงตรวจได้เฉพาะ path CPU. บน Orin ตรวจ (1) acquisition process เป็นผู้เดียวที่สร้าง CUDA context ของ engine (GUI ไม่ import cupy ใน process mode) (2) หลังปิดแอป `tegrastats`/`nvidia-smi` memory กลับมาเท่าก่อนเปิด, ไม่มี process ค้างถือ GPU (3) ฆ่า acquisition process กลางสตรีมแล้ว `reconnect_camera()` ซ้ำ 20 ครั้ง: GPU/RAM ไม่โต | ค้าง |
| 2B.3 | GigE: ฆ่า acquisition process แล้วกล้อง GigE ต้อง re-open ได้ทันที (ไม่ค้าง "camera busy" จาก GenTL/โฮสต์ที่ยังถือ stream) และเวลา `reconnect_camera()` จริง | ค้าง |
| 2B.4 | `python3 tools/process_recording_check.py --mode process --seconds 10` และ `--mode thread` กับ fxo992 (GigE) บน Orin: scan ยาว (30/60 s) + Keep Spectrogram, เทียบ line rate / จำนวนเฟรม / metadata / เวลา `rec_take` (ปิด storage หลาย GB) กับ thread mode; ต้องไม่มีเฟรมหาย (frame-id gap) และ heartbeat ไม่ขาดตอน take | ค้าง (ผ่านบน PC กับ POA จริง Py 3.10/3.13 ทั้งสองโหมด) |
| 2B.4 | `python3 -m pytest tests/test_recording_process.py` (ไฟล์เดี่ยว) บน Orin Py 3.10/aarch64: shared memory ข้าม process จริง (`/dev/shm`, unlink หลัง ack), ฆ่า acquisition process กลาง scan แล้วอ่าน journal ต่อ, `held_bytes` กลับเป็น 0 | ค้าง |
| 2B.4 | Linux: `rec_ack` + unlink ชื่อ block ระหว่าง scan ที่ grower เพิ่ม block (manifest ประกาศทุก ≤ 0.25 s) — ตรวจว่า reader attach ทันก่อน child ปิด storage ตอน take. **Windows แก้และมี test แล้วใน 2B.5** (keeper mapping; `test_blocks_added_just_before_the_take_are_all_readable`); บน Linux ชื่อ `/dev/shm` อยู่จน unlink จึงไม่ต้องใช้ keeper — ต้องรัน test เดียวกันบน Orin | ค้าง (Linux เท่านั้น) |
| 2B.4 | CUDA: GPU saturation mask / keystone ใน acquisition process ระหว่าง scan จริง (raw tap + recorder พร้อมกัน), เวลา `memory_report` ต่อเฟรมเทียบ thread mode | ค้าง |
| 2B.5 | `python3 tools/process_ab.py --seconds 30 --scans 3 --repeat 3 --raw both` กับ fxo992 (GigE) 124 Hz บน Orin (raw OFF เป็นหลัก): line rate, เฟรมหาย (frame-id gap), recorder/processing p99, GUI lag, CPU/RSS ของทั้งสอง process, `finish_scan`, publication latency; ผลบน PC: ดู §8.1.7 (GUI lag p99 บน Py 3.13 สูงกว่า thread 3 ms — ตรวจว่ายังเป็นบน Orin) | ค้าง |
| 2B.5 | `python3 tools/process_memory_check.py --seconds 30 --scans 5 --raw` บน Orin: สัดส่วน journal/ring ต่อ budget บน unified memory, drift หลัง scan ซ้ำ, ledger/allocator/ชื่อ = 0 | ค้าง |
| 2B.5 | `python3 -m pytest tests/test_recording_parity.py` (ไฟล์เดี่ยว) บน Orin Py 3.10/aarch64 — parity byte-for-byte ของ raw/cube/HDF5/ENVI BIP | ค้าง |

### 8.1.1 รายงานปิด Phase 2A (2026-12-21)

**ขอบเขตที่ส่งมอบ (ทั้งหมด commit แล้ว: c0e2fba, 04485f4, 6fb089f).**

| ขั้น | ผลลัพธ์ | โค้ด / test หลัก |
|---|---|---|
| 2A.1 | `SharedBlockAllocator` บน `multiprocessing.shared_memory` (มี `mmap` สำรอง), ตรวจ tmpfs, reader attach แบบ read-only โดยไม่แตะ resource tracker, deferred close, chunking ของ handle | `shared_blocks.py`, `shm_backend.py`; `test_shm_backend` 39+14s, `test_shared_blocks` 31+2s |
| 2A.2 | โปรโตคอล ownership: `blocks`/`attached`/`released`, `unlink_on_ack`, `reader_lost`, sweeper ของ orphan, accounting `remote_held_*` ที่ไม่นับซ้ำ | `shared_blocks.py`; `test_block_ownership` 31+6s |
| 2A.3 | journal: publication lock, commit record + shadow, กู้ last safe commit, ตัดสิน writer-dead จาก process identity, fault injection ทุกจุด | `journal.py`, `tools/journal_stress.py`; `test_journal` 139 |
| 2A.4 | `ScanRecorder` publish ทุกเฟรมลง journal (dual write), `RecordingReader`/manifest/`kept_rows`, parity ทุกช่องในเทสต์เดิมด้วย `HSI_RECORDING_JOURNAL=1` | `scan_journal.py`, `tools/recording_check.py`; `test_scan_journal` 45 |

**การตรวจ.** Regression 3 โหมด (Dynamic/Local Preallocated = baseline, Shared, Shared + journal parity) ผ่านทั้งบน Windows Py 3.10 และ 3.13: `test_frame_store` 36 (local) / 35+1s (shared), `test_raw_frames` 63, `test_scan_memory_controller` 17, ครบทั้ง local, `shared:shared_memory`, `shared:mmap`; ชุดเฉพาะของ Phase 2 ผ่านบน Linux x86 (WSL Py 3.8) รวมเคส Linux-only (zombie, sweeper). รีวิวอิสระรวม 4 รอบ (2A.1 …2A.4) ทุก finding ที่ยืนยันแล้วถูกแก้ (2A.3: 23, 2A.4: 16); mutant ของการแก้และของ test ใหม่ถูกฆ่าครบ. Benchmark ของ journal (Windows 124 Hz, 2 MB/เฟรม): publish p50/p99/p99.9 = 15/91/314 µs (Py 3.10).

**ข้อกำหนดที่อนุมัติ — สถานะ.** Q1–Q5 และข้อกำหนดเพิ่ม 8 ข้อ (ตารางข้อ 8) ปิดครบในด้านโค้ดและ test บน PC/Linux x86 ยกเว้นข้อ 3 (display ring, อยู่ใน 2B.2) และ 7 (A/B tool, 2B). ไม่มีการขยาย scope: ไม่แตะ zero-copy binned cube / CUDA IPC.

**ข้อจำกัดที่ยอมรับตลอด 2A (รวม).** (1) journal ที่มี reader มากกว่าหนึ่งตัวซ่อมล็อกที่ reader ตายถือไม่ได้ — ตัดสินใน 2B (ตอนนี้ reader = GUI ตัวเดียว); (2) ไบต์ของ frame ไม่มี checksum (ครอบคลุมด้วยลำดับเขียน); (3) ฆ่าได้เฉพาะระหว่างเขียน commit record ทั้งก้อน; (4) dual write: list ใน recorder ยังเป็นแหล่งความจริง ส่วน journal เป็นสำเนาสำหรับ process อื่น; (5) โหมด process ต้องใช้ slot policy `strict` (frame นอก shared slot อ่านเป็น `None`); (6) `kept_rows`: "เฟรมที่เก็บจริง" มาจากเจ้าของ (`kept` + window) ผ่าน event หยุด scan ใน 2B; (7) `op_ns` โหมด journal วัดก่อน publish; (8) journal ไม่อยู่ใน `MemoryEstimate` → รายการ 8.2.

**เกณฑ์ปิด 2A บน Orin (ไม่บล็อก 2B):** `journal_stress stress --count 100000` + `litmus` บน aarch64 ต้อง 0 error / 0 violation; ชุดที่ค้างอื่นทั้งหมดอยู่ในตาราง 8.1 และ 8.2.

### 8.1.2 ผล 2B.0 (ข้อกำหนดเบื้องต้นของ acquisition process, 2026-12-21)

**main.py เบา (R7).** `spawn` ให้ child import `__main__` ซ้ำ (`runpy.run_path(main.py, run_name="__mp_main__")`) — main.py เดิมโหลด sklearn, PyQt5, pyqtgraph, qdarktheme, `print` และตั้ง `logging.basicConfig` ทุกครั้ง (วัด: ~1 s ต่อ child บน PC และโหลด Qt เข้า acquisition process). แยกเป็น `main.py` (เบา: stdlib อย่างเดียว, 4 ms, ไม่โหลด numpy) + `hsi_app.py` (โค้ด GUI เดิมทั้งหมด ไม่แก้ตรรกะ). `import main` ยังเข้าถึงชื่อทั้งหมดของ `hsi_app` (อ่าน/ตั้ง/ลบถูกส่งต่อ; monkeypatch ใน test เดิมจึงใช้ได้โดยไม่ต้องแก้ ยกเว้น `test_the_thread_caps_...` ที่อ่านไฟล์ซอร์ส ชี้ไป `hsi_app.py` แทน). การรันแอปยังเป็น `python main.py`.

**ฝั่ง engine ไม่มี Qt อยู่แล้ว.** import `modules.acquisition` (engine, recorder, scan_journal, shared_blocks, frame_store), `modules.camera`, `compute_runtime`, `smile`, `dark`, `preprocessing`, `saturation_mask`, `saturation_profile`, `spectral_processing`, `sharpness`, `frame_exchange`, `config` ใน process ใหม่แล้ว `PyQt5`/`pyqtgraph`/`qdarktheme`/`sklearn` ไม่อยู่ใน `sys.modules` (test บังคับ, `CameraPreviewThread`/`CorrectionStatusDisplay` ยัง lazy).

**Pickle.** `AppConfig` (พร้อม `camera_profile` ที่ controller แนบ) และ `CameraProfile` (frozen dataclass + `Path`) pickle ได้ ผ่าน `spawn` จริงแล้วกลับมาเท่ากัน และการ unpickle ไม่โหลด Qt.

**Clock (R5).** `perf_counter_ns` ของ child อยู่ระหว่างค่าของ parent ก่อน/หลัง spawn ทุกครั้ง (3 รอบ) — Windows (QPC) ผ่านทั้ง Py 3.10/3.13, Linux x86 (WSL, CLOCK_MONOTONIC) ผ่าน; ความละเอียดละเอียดกว่า 1 ms. ยังค้างตรวจบน Orin.

**R9 แก้แล้ว (ผู้ใช้อนุมัติ 2026-12-21).** ในโค้ดเดิม `OPENBLAS/MKL/OMP_NUM_THREADS=2` ถูกตั้งหลัง `import sklearn` จึงไม่มีผล (วัดบน Py 3.10: openblas 24 เธรด). ตอนนี้ `hsi_app.py` ตั้งสามค่านี้เหนือ import ทุกตัว (ค่า GUI คง 2 เธรดตามเจตนาเดิม; วัดหลังแก้: openblas/openmp/mkl = 2 ทั้ง Py 3.10 และ 3.13; `test_the_thread_caps_...` ผ่าน). **การสืบทอด env:** child ที่ `spawn` สืบทอด `os.environ` ของ parent ตอน `Process.start()` ดังนั้นก่อนตั้ง cap `hsi_app` เก็บค่าเดิมไว้ที่ `HSI_ORIG_<ชื่อ>` และใส่ marker `HSI_GUI_BLAS_CAP`; `modules/acquisition/process_env.py` คำนวณ env ของ acquisition process: (1) `HSI_ACQ_BLAS_THREADS=N` ถ้ามี (ตัวเลือกสำหรับ benchmark ตัวเดียว ไม่มี UI/config เพิ่ม), (2) ไม่งั้นค่าที่ GUI ถูกเริ่มด้วย (หรือถอดตัวแปรออก = ค่า default ของไลบรารี), (3) ไม่ได้เริ่มผ่าน GUI → ตามที่เป็น. **acquisition ไม่ถูกบังคับให้ใช้ 2 เธรด** — ค่าที่เหมาะต้องตัดสินด้วย benchmark ภายหลัง (รายการ 8.2). `child_environment()` ใส่ env รอบ `Process.start()` (ก่อน child import numpy) แล้วคืนค่าเดิม; marker ไม่รั่วเข้า child.

### 8.1.3 ผล 2B.1 (AcquisitionHost + control protocol + spawn/shutdown/heartbeat, 2026-12-21)

**ไฟล์:** `modules/acquisition/ipc.py` (โปรโตคอล), `host.py` (ฝั่ง child: command loop ครอบ `AcquisitionEngine`), `host_process.py` (ฝั่ง GUI: `AcquisitionProcess`), `process_env.py` (env ของ child), `synthetic_camera.py` (กล้องสังเคราะห์ ไม่ใช้ SDK); test: `tests/test_ipc_messages.py` (16), `tests/test_acquisition_process.py` (28; ส่วนใหญ่ spawn จริง). ยังไม่แตะ `ScanController` / GUI — โหมด thread เดิมไม่เปลี่ยน (ตาม R: fallback).

**โปรโตคอล.** `Message(type, data, id, reply_to, v)`; `data` เป็นค่าธรรมดาเท่านั้น (None/bool/int/float/str, list/tuple/dict ที่คีย์เป็น str, ลึก ≤ 6) และ ≤ 4096 B หลัง pickle; `validate()` ทำงาน **ทั้งตอนส่งและตอนรับ** (ndarray/bytes/set/ออบเจ็กต์ → `ProtocolError` ก่อนถึง pipe; ข้อความจากเวอร์ชันอื่นถูกปฏิเสธ). pipe มี 2 เส้นทางทางเดียว (command / event). คำสั่ง 2B.1: `ping`, `start`, `stop`, `shutdown` (+ `debug_hang`, `debug_exit` เฉพาะเมื่อ spec `allow_debug` — ใช้ทดสอบ); event: `ready`, `heartbeat`, `reply`, `error`, `bye`.

**ฝั่ง child.** command loop **ไม่บล็อกกับ engine** — `start` สร้างกล้อง+engine บน worker thread, `stop`/`shutdown` แค่ขอให้จบแล้วตอบเมื่อ worker จบจริง จึง heartbeat ต่อเนื่องแม้กล้องใช้เวลาปิด (ถ้า heartbeat หยุด = process ค้างจริง). heartbeat = `seq, t_ns, state(idle/running/stopping/failed), frames, uptime_s` ทุก 0.5 s (กำหนดใน `HostSpec`). command pipe EOF (GUI ตาย/ปิด) = shutdown: หยุด engine, ปิดกล้อง, ออก. `ready` แนบ pid, python, ค่า BLAS env และจำนวนเธรดของ pool ที่ numpy โหลดจริง. กล้องที่เปิดไม่ได้ → event `error(kind=camera, fatal)` และ state `failed` โดย process ยังอยู่; backend สร้างไม่ได้ → reply `ok=False`.

**ฝั่ง GUI (`AcquisitionProcess`).** `launch()` (spawn, env ตาม `process_env`, รอ `ready` ≤ 60 s), `call()` (RPC มี timeout), `send()`, `ping()`, `start_engine()`, `stop_engine()`, `shutdown()` (ขอ → รอ → terminate → kill, idempotent). reader thread อ่าน event และเฝ้า: pipe ปิด / `Process` ตาย (รายงาน exit code) / heartbeat เกิน 3 s (child ที่ค้างถูก terminate เพราะถือกล้องอยู่) → `state="dead"`, `dead_reason`, `call` ที่รออยู่ raise `HostDied`, listener ได้ `error(kind=host_died)`. การปิดตามปกติไม่ถูกนับเป็นการตาย.

**ผล (Windows, Py 3.10 และ 3.13):** handshake 0.8 s (cache อุ่น), ping 0.2 ms; heartbeat ตามที่ตั้ง; start/stop 20 รอบแล้ว thread ไม่เพิ่ม ไม่มี child process; spawn/shutdown 3 รอบไม่มี process ค้าง; shutdown ตอน engine กำลังรันได้ exit 0; kill child ตรวจพบ < 3 s (ปกติ ~0.2 s); child ค้าง (`debug_hang`) ตรวจพบด้วย heartbeat ใน 1.0–4.5 s (timeout 1.5 s ในเทสต์) แล้วถูก terminate; GUI ถูกฆ่าแบบ `os._exit` (ไม่มี atexit) → acquisition process จบเอง; ข้อความทั้งหมดบน pipe (ดักด้วย tap) < 4096 B และไม่มี ndarray. Linux x86 (WSL Py 3.8): `test_ipc_messages` ผ่าน (ส่วน process ทดสอบไม่ได้: engine import ต้อง Py ≥ 3.10).

**เรื่องค้างตรวจบน Orin:** `test_acquisition_process.py` ทั้งไฟล์บน Py 3.10 / aarch64 (spawn, terminate/kill เป็น SIGTERM/SIGKILL, EOF ของ pipe เมื่อ parent ถูกฆ่า, zombie), เวลา spawn→ready บน Orin (import ครั้งแรกนาน; ต้องดูว่า 60 s พอ), CUDA context ที่สองใน child (R4, ยังไม่ได้ใช้ GPU ใน 2B.1).

**รีวิวอิสระ (1 รอบ, อ่านอย่างเดียว) แก้แล้วทุกข้อที่ยืนยัน:** (1) `stop` ที่มาถึงทันทีหลัง `start` ถูกล้างโดย `_prepare_start` ที่ worker → ตอนนี้ arm engine บน loop thread ก่อนสร้าง worker; (2) GUI ตายแล้ว heartbeat ส่งไม่ออกทำให้ host ออกโดยไม่ปิดกล้อง → ตอนนี้ event pipe เสียก็เริ่ม shutdown แบบเดียวกับ command pipe EOF และออกหลัง worker จบ; (3) exception ใน command ไม่ล้ม host อีก (ตอบ `ok=False`); (4) `launch()` ล้มเหลว (เช่น pickle ไม่ได้) ไม่รั่ว pipe และ `shutdown()` ไม่ raise; (5) child ที่คุยคนละเวอร์ชัน → ปฏิเสธทันที ไม่รอ 60 s; (6) `shutdown()` ใช้ deadline เดียว และเรียกซ้อนจาก 2 thread ได้; (7) child ไม่รับ Ctrl-C (จบด้วย pipe EOF); (8) stop-timeout ของ child 8 s < ของ GUI 10 s; (9) `validate` รับเฉพาะ type ตรงๆ (np.float64/np.str_ ไม่ผ่าน) และจำกัดจำนวนค่า ≤ 512 ก่อน pickle. race สองข้อแรกมี test แบบกำหนดผลได้ (ไม่ spawn) และ mutation check ฆ่าได้ทั้งคู่.

**Known Issue (ผู้ใช้ยอมรับ 2026-12-21):** รัน 5 ไฟล์รวมกันใน process เดียว (acquisition_process + ipc + prereqs + crash_guards + app_icon) บน Py 3.10 ผ่านทุก test แต่ Qt ล้มตอนปิด interpreter (`access violation` ใน GC) — ไม่เกิดเมื่อรันแยกไฟล์หรือรวมบางส่วน; ใช้ "รันทีละไฟล์" เป็น Development Workaround. **ต้องตรวจการปิดแอปจริง (Application Shutdown) อีกครั้งระหว่าง GUI Integration และก่อน Production Validation** (ลงรายการ 8.2).

**ขอบเขตที่จงใจเว้น (2B.2+):** ยังไม่มี display ring / blob (frame/sharpness/snapshot ยังไม่ส่งออกจาก child — sink นับอย่างเดียว), ยังไม่มี `config_update` และคำสั่งตั้งค่า/recording, ไม่มี camera descriptor/status snapshot, ยังไม่ต่อ `ScanController`.

### 8.1.4 ผล 2B.2 (Display ring + Blob pool + sink bridge, 2026-12-21)

**ไฟล์ใหม่:** `display_ring.py` (ring + reader), `blob_pool.py`, `sink_codec.py` (callback → event/blob), `outbox.py` (ตัวส่ง event pipe), `proxy.py` (`AcquisitionProxy`, Qt, signal ชุดเดียวกับ `CameraPreviewThread`); แก้ `ipc.py` (คำสั่ง `display_attach`/`blob_ack`/`request`, event `display_ring`/`display_attached`/`display_ready`/`blob`/`sink`), `host.py`, `host_process.py`. เครื่องมือ: `tools/ring_stress.py`, `tools/display_latency.py` (+ probe ใน `tools/process_probe.py`). test ใหม่: `test_display_ring.py` (34), `test_blob_outbox.py` (19), `test_display_process.py` (16 + 1 skip บน Windows), `test_acquisition_proxy.py` (5). **`thread.py` ไม่ถูกแก้ — โหมด thread เป็น baseline เดิม.**

**Display ring.** block 2 ก้อน เพราะแต่ละฝั่งเขียนเฉพาะของตัวเอง: ring (writer เป็นเจ้าของ: header + ≥ 3 slot, แต่ละ slot มี header 16 word + pixel จัด 64 B) และ reader-state (reader เป็นเจ้าของ: slot ที่ pin, ตัวนับ). ล็อก `PublicationLock` ร่วม (ส่งให้ child ตอน spawn) เป็น barrier ของ memory ordering: writer เขียน pixel+header **นอกล็อก** (`seq=-1` ก่อน, `seq` ท้ายสุด, header check ไม่รวม `seq`, CRC ของ pixel) แล้วค่อย commit (latest/seq/published/avoid) **ในล็อก** รอได้ ≤ 5 ms ไม่งั้นทิ้งเฟรมแล้วนับ `dropped_busy` — **writer ไม่เคยรอ reader**. reader: อ่าน latest+seq และ pin ในล็อก, copy นอกล็อก, ตรวจ `seq` ของ slot + header check + CRC, unpin ในล็อก; ผิดข้อใดก็ทิ้งและนับ (`torn`/`stale`) ไม่เคยแสดงภาพผิด. writer เลือก slot ที่ไม่ใช่ latest และไม่ใช่ที่ reader pin จึงมี slot ว่างเสมอ (3 slot). **Latest-frame policy:** reader ได้เฉพาะเฟรมใหม่สุด ไม่ซ้ำ ไม่มีคิว (`display_ready` เป็นแค่สัญญาณปลุก coalesce ได้ ภาพถูก *ดึง* บน GUI thread พร้อมนโยบายพัก `MAX_GUI_DUTY`/`MIN_FRAME_INTERVAL` เดิม). reader ตายคาล็อก → writer นับ busy 20 ครั้งติดแล้ว `force_release` เมื่อ `owner_alive` เป็นเท็จ; writer ตายคาล็อก → reader ได้ `WriterGone`.

**Generation.** ทุก ring มี `epoch` สุ่ม 62 บิต; reader ผูกกับ epoch เดียว (`GenerationMismatch` ถ้า block ถูกแทน). เฟรมใหญ่กว่า slot (เปลี่ยน bin/ช่วง) → host สร้าง ring ใหม่ (epoch ใหม่) แจ้ง `display_ring`; GUI attach ring ใหม่เป็น *pending* และเปลี่ยนเมื่อได้ `display_attached` ของ epoch นั้นเท่านั้น (คำตอบของ ring ที่ถูกแทนแล้วถูกเมินเฉย); process ที่ restart = epoch ใหม่เสมอ และ ring เก่าไม่ถูกอ่านอีก. ลำดับ handshake: `display_ring` → GUI attach (read-only) + สร้าง state block → `display_attach` → host attach state, `acknowledge` (unlink ชื่อ) → `display_attached` → GUI unlink ชื่อ state block.

**Blob pool.** ผู้ส่งจอง block ชั่วคราว เขียน `[magic][json][array 64 B-aligned]` + CRC ทั้งก้อน แล้วส่ง descriptor เล็ก (id, kind, handle, nbytes, crc); ผู้รับ attach → ตรวจ CRC → **copy** → ปล่อย → `blob_ack`; ผู้ส่งปล่อย block. เพดาน 16 blob / 256 MiB / ttl 30 s (`BlobPoolFull` = ทิ้งแล้วแจ้ง `error(kind=blob)`; ack ไม่มาครบ ttl = ปล่อยเอง). ส่งทาง blob: `snapshot`, `frame_stages`, `saturation_ceiling` (array); callback แบบค่าธรรมดา (correction_status, sharpness, bin_*, params_*, temperature, frame_rate, wavelength_range_*) ส่งเป็น event `sink`. `wavelength_applied/failed` (profile object) ยังไม่ bridge → 2B.3. **ไม่มี ndarray บน pipe เลย** (test เทียบ type และขนาดทุกข้อความ).

**Outbox.** ใน acquisition process มีแค่ thread เดียวที่เขียน event pipe (`EventOutbox`: คิว ≤ 1024, event ที่มี key — heartbeat / display_ready / sharpness — รวมเหลือล่าสุด, `force` สำหรับ ready/reply/bye/blob/ring/error ร้ายแรง). GUI ที่ไม่อ่าน pipe จึงบล็อกได้แค่ outbox thread ไม่ใช่ engine/command loop/การ stop. คำสั่ง `request` ที่ล้มเหลวแบบไม่มี id (fire-and-forget) กลายเป็น event `error` แทนที่จะหายเงียบ.

**ผล (Windows, Py 3.10 และ 3.13; เฉพาะ 3.10 สำหรับ tools):**

| วัด | ผล |
|---|---|
| Integrity stress (`ring_stress`, 120 KB/เฟรม, flat-out 4 s) | เขียน 36,728 / อ่าน 29,179 / ข้าม 7,549 (newest-wins); pixel ผิด 0, torn 0, stale 0, seq ถอย 0, busy-drop 0 |
| reader ช้า (15–40 ms/เฟรม) และ reader ค้าง (stall 120–300 ms/เฟรม) | writer ไม่ช้าลง ไม่มี busy-drop; reader เห็นเฉพาะเฟรมใหม่ล่าสุด; 0 mismatch / torn / stale |
| ต้นทุน publish ฝั่ง acquisition | 120 KB: p50 38.6 µs, p99 72.9 µs; 1 MiB (512×1024): p50 96.7 µs, p99 179 µs, max 205 µs |
| Publication latency (`display_latency`, 1 MiB) | publish→"รู้" ทาง event (wakeup): p50 170 µs, p99 352 µs; publish→GUI ถือสำเนาพิกเซล (display, รวม poll 0.5 ms + copy + CRC): p50 1.29 ms, p99 1.42 ms (max 13 ms ครั้งเดียวตอนเริ่ม) |
| GUI ไม่อ่าน event pipe เลย + flood 3,000 event | outbox คิว ≤ 1024 ที่เหลือถูกนับทิ้ง; engine **21.2 เฟรม/s เท่ากับตอน GUI ปกติ (21.2)**; ring เผยแพร่ต่อ ไม่มี busy-drop; stop engine ได้ขณะ pipe ยังตัน |
| Linux x86 (WSL Py 3.8, POSIX shm จริง) | `test_display_ring` 34 + `test_blob_outbox` 19 ผ่าน; `ring_stress` 1 MiB × 8 s × 3 สถานการณ์: 0 mismatch/torn/stale/regression; publish p50 0.62 ms (CRC `zlib` เป็นส่วนใหญ่) |

**Mutation check (ฆ่าได้ทุกตัว):** writer ไม่สนใจ pin ของ reader; reader ข้าม CRC; reader ไม่ตรวจ epoch; outbox ไม่ coalesce; supervisor รับ `display_attached` ของ epoch เก่า. test ที่พิสูจน์ว่า pin จำเป็น: ถ้า writer ไม่สน pin แล้ว reader ค้างกลาง copy → ได้ `stale` (ไม่ใช่ภาพผิด).

**บั๊กจริงที่เจอระหว่างทำ (แก้แล้ว):** (1) `launch()` ที่ spec pickle ไม่ได้ทำให้ `Process.start()` ล้มกลางทางและ finalizer ปิด handle เบอร์ที่ process ถัดไปได้ไป → `launch()` ครั้งถัดไป "no handshake" 60 s (เกิดเป็นระยะ ไม่ใช่ทุกครั้ง); ตอนนี้ pickle spec ล่วงหน้าก่อนสร้าง pipe/process; (2) header check ต้องไม่รวม word `seq` (เก็บท้ายสุด); (3) ขนาด descriptor ต้องเทียบกับ block ที่ปัดขึ้นเป็นหน้า.

**รีวิวอิสระ (1 รอบ, อ่านอย่างเดียว):** ไม่พบข้อบกพร่องในตรรกะ slot/pin/seq/header (ไล่ interleaving รวม reader ตายขณะ pin, 3 slot, seq wrap), outbox, blob pool และเส้นทาง shutdown. ข้อที่พบและแก้แล้ว: (1) handler ใน reader thread (`_on_blob` ฯลฯ) ที่ throw นอกชุดที่ดักไว้ฆ่า thread ที่เฝ้า heartbeat ด้วย → `_pump` ดักทุก exception ของ handler และ `_on_blob` ส่ง `blob_ack` เสมอ (try/finally); (2) `display_attach` ซ้ำ/ของ ring ที่ถูกแทนแล้วกลายเป็น error event ที่ผู้ใช้เห็น และ `KeyError` จาก `acknowledge` ทำให้ไม่ส่ง `display_attached` → ตอบเงียบ ๆ; (3) `fps`/`timestamp` อ่านจาก slot สด → อ่านจากสำเนา header ที่ตรวจแล้ว; (4) `launch()` ซ้ำบน proxy ที่ตายแล้วไม่ปล่อย supervisor เก่า, และชื่อ session ของ allocator ฝั่ง GUI ใช้ `id(self)` ที่ซ้ำได้ → ตัวนับเฉพาะ supervisor; (5) proxy ไม่ปลุกเมื่อได้ `display_attached` และยังส่งเฟรมที่ค้างคิวหลัง `stop()` → แก้; `state_block` รั่วเมื่อสร้าง reader ไม่สำเร็จ → แก้. มี test ย้อนหลังสำหรับ (1) และ (2). **ไม่แก้ (บันทึกเป็นข้อตรวจบน Orin):** reader เดินส่วนวิกฤตเป็น bytecode ใต้ GIL — GUI ที่ GIL แน่นอาจถือล็อกร่วมเกิน 5 ms ทำให้ writer ทิ้งเฟรมแบบ `busy` (นับไว้, ไม่ผิดถูก; ดู `dropped_busy` ขณะ GUI โหลดบน Orin); ด่านตรวจ `seq` สุดท้ายไม่มี acquire fence บน aarch64 → ถ้าตัดสินปิด CRC (`display_check=False`) ต้องพิสูจน์ด้วย `ring_stress` บน aarch64 ก่อน; `publish_ns`/`latencies_ns` หยุดเก็บที่ 100k รายการ (p50/p99 ใน heartbeat หยุดอัปเดตหลัง ~55 นาที @30 fps).

**การตัดสินใจ (ผู้ใช้อนุมัติ 2026-12-21):** CRC ของ display ring คงเป็นค่า default (`display_check=True`) จนกว่าจะผ่าน ARM64 Memory Ordering Validation และ Performance Benchmark บน Orin.

**ข้อจำกัดที่ยอมรับ 2B.2:** (1) CRC ของ pixel เป็นต้นทุนหลักของ publish (≈ 0.6 ms/MiB บน x86 WSL) — ปิดได้ด้วย `HostSpec.display_check=False` (การตรวจ seq/header ยังอยู่) ตัดสินด้วยการวัดบน Orin; (2) หลักฐาน memory ordering บน aarch64 ต้องมาจาก Orin (PC ทำให้เห็นไม่ได้) → แถวใน 8.1; (3) `display_ready` ตัวแรกอาจมาก่อน `display_attached` (reader ยังไม่ผูก → `read_display()` คืน `None` แล้วเฟรมถัดไปปลุกใหม่) ไม่เสียเฟรมที่ต้องการเพราะภาพใหม่สุดเสมอ; (4) latency ที่วัดไม่รวมการวาดของ Qt และ rest policy ของ GUI; (5) `AcquisitionProxy` ครอบคลุมเฉพาะ signal/คำขอของ 2B.2 — ที่เหลือ (wavelength, smile, recording, ScanController) = 2B.3/2B.4.

### 8.1.5 ผล 2B.3 (กล้องอยู่ใน acquisition process + BackendProxy + ScanController, 2026-12-21)

**ไฟล์:** ใหม่ `backend_proxy.py` (`BackendProxy`: ตัวแทน backend ฝั่ง GUI, ไม่ใช้ Qt), `camera_status.py` (descriptor + status เป็นค่าธรรมดา); แก้ `ipc.py` (คำสั่ง `connect / disconnect / camera / dark_reference`, event `status / blob_done`, `REQUESTS` เพิ่ม 7 รายการ), `host.py` (กล้องเป็นของ process: สร้าง engine ครั้งเดียวต่อกล้องที่ connect), `host_process.py` (`connect_camera / disconnect_camera / camera_call / set_dark_reference` + status cache), `proxy.py` (`AcquisitionProxy` เป็น facade ของ `CameraPreviewThread` เท่าที่ `ScanController` ใช้), `synthetic_camera.py` (backend ที่ครบขึ้น: model/serial/cooling/`lose_after`), `controllers/scan_controller.py` (เลือกโหมด).

**การเลือกโหมด:** `HSI_ACQUISITION_MODE=process` หรือ (2026-12-25) `"acquisition_mode": "process"` ใน `config/camera.json`; ตัวแปรชนะ config (ค่าเริ่มต้น `thread`; ค่าอื่น = เตือนใน log แล้วข้าม). Thread mode ไม่ถูกแตะ — โค้ดเดิมทำงานเหมือนเดิมทุกบรรทัด (กิ่ง `else`); `test_app_smoke` มี 1 fail เรื่องรายการเมนู "Focus Map" ซึ่งอยู่นอกขอบเขต (ไม่มีไฟล์ใน `windows/` ถูกแก้).

**Camera SDK Ownership.** `connect` ใน process: `create_backend` → `open()` → descriptor (model, serial, bins, gain/exposure range, bit depth, pixel size, cooling) ส่งกลับใน reply; GUI ไม่ถือ handle ของ SDK เลย. `status` event (รวมความถี่ ~2 Hz กับ heartbeat และทันทีก่อน `bin_applied / params_applied / target_temperature_applied / wavelength_range_applied`) ให้ `BackendProxy` อ่าน `current_bin / info / get_temperature() / gain / exposure_ms / cooling_state()` จาก dictionary โดยไม่แตะ pipe (วัด 1.6 µs ต่อ 5 reads) — GUI thread ไม่เคยรอ process (มี test ให้ process ค้าง 2 s แล้วอ่านต่อได้). `set_bin` / `set_dark_enabled` / `set_dark_reference` เป็น RPC ที่มี allow-list (`CAMERA_CALLS`); dark เป็น array ผ่าน blob ฝั่ง GUI→ACQ (ตรวจ shape ใน process, blob ถูกปล่อยเสมอ). engine ที่ถูก `disconnect` ปิดกล้องใน process; process อยู่ต่อ → `reconnect_camera()` ใช้ process เดิม (หรือสร้างใหม่ถ้าตาย) และส่งค่าที่ GUI เลือกไว้ (geometry, raw_inverted, saturation tracking, wavelength range) ใหม่.

**Signal / API Compatibility.** `AcquisitionProxy` มี signal ครบตามที่ `ScanController`/หน้าต่างต่อ (test เทียบชื่อ+arity กับ `CameraPreviewThread`) และ method ที่ controller เรียก: `start/stop/isRunning/finished`, `request_params/bin/target_temperature/wavelength_range`, `set_geometry/raw_inverted/saturation_tracking/wavelength_range`, readers (`saturation_tracking`, `wavelength_range`, `binner_lambda_out`, `correction_info()`, `binning_info()`, `calibration_provenance()`) จาก status. `ScanController.__init__` สร้าง proxy สองตัวแทน backend+thread; `cleanup()` ปิด process; เพิ่ม `reconnect_camera()` (ไม่มี UI ใหม่ — ไม่ขยาย scope).

**สิ่งที่ยังไม่มีใน process mode (ปฏิเสธพร้อมข้อความชัด ไม่ใช่ crash; งานของ 2B.4):** scan/recording (`start_scan`), dark capture, saturation measurement, apply wavelength calibration / Smile model / reload resolution (`ProcessModeUnavailable`), และ callable ฝั่ง GUI (`set_wavelength_lookup`, `set_resolution_lookup`, `set_smile_setting_check`) ถูกรับแต่ไม่มีผล (log ครั้งเดียว) — ต้องเปลี่ยนเป็นข้อมูลตาม Q3. `saturation_ready` ยังไม่ถูกส่ง (ไม่ได้ใช้ใน preview).

**ผลทดสอบ (PC, Windows):**

| ชุด | ผล |
|---|---|
| `tests/test_camera_process.py` (ใหม่, 21 test: ตัวแทน backend, AttributeError ของสิ่งที่ GUI ห้ามใช้, reader ไม่รอ process, facade ครบ, ปฏิเสธ recorder, preview start/stop/start, settings gain/exposure/temp/bin/geometry/range, `set_bin` ตอนรัน, dark ผ่าน blob + shape ผิด, disconnect→reconnect ใช้ process เดิม, เปิดกล้องไม่ได้, กล้องหลุด (rate limit), process ตายแล้ว process ใหม่รับช่วง, shutdown ไม่ทิ้ง process + กล้องถูกปิด, ScanController+ScanWindow ทั้งวงจรรวมปิดผ่าน `closeEvent`) | Py 3.10: 21 ผ่าน (60 s); Py 3.13: 21 ผ่าน (27 s; รอบแรกที่ cold-compile numba ช้ามากจน 2 test timeout — รอบถัดไปผ่าน) |
| regression (แยกไฟล์) | `test_acquisition_process` 28, `test_display_process` 18+1 skip, `test_acquisition_proxy` 5, `test_ipc_messages` 16, `test_blob_outbox` 19, `test_display_ring` 34, `test_process_prereqs` 16, `test_crash_guards` 18, `test_saturation_measurement` 13, `test_raw_frames` 63, `test_basic_saturation_detection` 48, `test_radiometric_auto` 44 และไฟล์อื่นที่ใช้ controller ผ่านหมด; `test_acquisition` 22 ผ่านบน 3.13 |
| `tools/process_camera_check.py` กับ **POA Apollo-M MAX จริง** (3.10 และ 3.13), 15 ขั้น | ผ่านทั้ง 15 ขั้น: connect (804×552, bins 1–4), preview 21.2 fps (3.10) / 25.6 fps (3.13), gain/exposure, bin 2→1→2 ระหว่างสตรีม, stop/start 2 รอบ, disconnect/reconnect, **ฆ่า process กลางสตรีมแล้วกู้** (กล้องเปิดใหม่ใน process ใหม่ได้), shutdown exit 0 ไม่มี process ค้าง, ScanController+ScanWindow (เฟรมไหล, scan ถูกปฏิเสธ, `reconnect_camera()`), ปิดหน้าต่าง 0.19 s, และ **กล้องเปิดซ้ำได้ใน process ของ GUI หลังปิด** (SDK handle ถูกปล่อยโดย child) |
| `tools/app_shutdown_check.py` (แอปจริง `MainWindow`) | ดู §8.2: 12/12 รอบ exit 0 |

**พฤติกรรมที่พบและบันทึกไว้ (ไม่แก้ใน 2B.3):** (1) engine ถือว่า "อ่านเฟรมไม่ได้" เป็น error ไม่ร้ายแรงและลองใหม่ไม่หยุด (เหมือน thread mode) — กล้องที่ถูกถอดจึงไม่จบ preview เอง; ใน process mode error ถูก rate limit (ข้อความเดิม ≤ 1 ครั้ง/วินาที, นับที่ `errors_suppressed`) เพื่อไม่ให้ท่วม pipe และ GUI กู้ด้วย `reconnect_camera()`. (2) บน Py 3.13 pytest ของ `test_camera_process` ท้ายโปรแกรมพิมพ์ `QObject::killTimer: Timers cannot be stopped from another thread` 3 บรรทัด (exit code 0) เฉพาะ test ที่สร้าง `ScanController` (รันทีละ test ก็เกิด); แอปจริง, `process_camera_check.py` และ probe pytest ที่เขียนแยกนอก `tests/` (ไม่มี `conftest.py`) ไม่พิมพ์ — ยังไม่รู้ต้นเหตุ (ไม่กระทบผล, ไม่เกิดบน Py 3.10) จดไว้ให้ตรวจซ้ำบน Orin. (3) ไม่มี CUDA บน PC เครื่องนี้ → GPU cleanup ตรวจไม่ได้ (ดู Pending Orin). (4) การสร้าง process ใหม่ครั้งแรกต้องรอ numba warm-up ~7 s ก่อนเฟรมแรก (เหมือนตอน start thread mode แรก); ScanController ขึ้นพร้อม preview ใน ~4–7 s.

**รีวิวอิสระ (1 รอบ, อ่านอย่างเดียว + repro) — แก้แล้วทั้งหมดที่ยืนยันได้:** (1) `status` ที่ build ก่อนแต่ถูก emit หลังอาจทับ status ใหม่กว่า → emit ภายใน lock; (2) `bin_pending / params_pending / wavelength_range_pending` เป็น property ของ engine แต่ถูกเรียกเป็น method (ไม่เคยส่งไป GUI) และใน proxy เป็น method ที่ truthy เสมอ → จะปฏิเสธ scan ทุกครั้งเมื่อ 2B.4 เปิด `start_scan` — แก้เป็น property; (3) engine หยุดแล้วกล้องถูกปิด status ทิ้งค่า bin/ขนาด/gain → GUI ย้อนไปค่าตอน connect — host เก็บค่าอ่านล่าสุดไว้; (4) `disconnect` ตอน worker ค้างไม่เคยตอบ → ตอบ `ok=False` หลัง `STOP_TIMEOUT`, supervisor ไม่ล้าง descriptor เมื่อถูกปฏิเสธ, `reconnect_camera()` เปลี่ยน process ใหม่เมื่อ disconnect ล้มเหลว; (5) connect ครั้งแรกล้ม (กล้องถอด) ทิ้ง process ว่างค้าง → `ScanController.__init__` shutdown เมื่อ connect/geometry check ล้ม; (6) `calibration_warnings` อ่าน `backend._dark_enabled` ซึ่ง `BackendProxy` ไม่มี → เพิ่ม; (7) blob ของ dark รั่ว (ถึง TTL 30 s) บนทาง "ไม่มีกล้อง" → ส่ง `blob_done`. ไม่พบการเปลี่ยนพฤติกรรมของ thread mode. ที่เหลือ (ไม่แก้): status ที่ใกล้ 4096 B อาจถูก drop (ตอนนี้ `fit()` ครอบหลังเติม key แล้ว); `finished` ที่มาช้าสุด 0.5 s ถ้า engine ตายระหว่าง START reply กับการตั้งสถานะ (หายเองเมื่อ status ถัดไปมา).

**แก้ระหว่างทำ:** profile ของกล้อง (`config.camera_profile`) ถูกตั้งใน GUI หลัง open — process ต้องตั้งเอง (`_set_camera_profile`) ไม่เช่นนั้น saturation level/Smile/dark หาโฟลเดอร์ไม่เจอ ("no camera profile"); `START` กับกล้องที่เปิดไม่ได้ตอนนี้ตอบ `ok=False` พร้อมเหตุผลทันที (เดิม 2B.1: ok แล้วมี fatal error ทีหลัง) — แก้ test 2B.1 ให้ตรงสัญญาใหม่; `module_audit` R2 ของ `acquisition` → เพิ่ม `contracts` ใน `__requires__`.

### 8.1.6 ผล 2B.4 (Recording ข้าม process: ScanRecorder, RecordingReader, Scan / Dark / Saturation / Calibration, 2026-12-22)

**ไฟล์:** ใหม่ `recording_wire.py` (plan/profile เป็นค่าธรรมดา), `recording_host.py` (ฝั่ง acquisition process: เตรียม storage บน worker thread, manifest, ack, arm, take, raw tap, heartbeat ระหว่างปิด storage ใหญ่), `recording_proxy.py` (ฝั่ง GUI: `RecordingClient`, `RemoteStorage`, `ProcessMemoryPreparation`, `RecordedScan`, `HeldBytes`, `RemoteRawTap`), `process_lookups.py` (lookup wavelength/resolution/smile ที่ process สร้างเอง, ไม่ส่ง callable); แก้ `ipc.py`, `host.py`, `host_process.py`, `proxy.py`, `recorder.py` (`last_rows`, `last_manifest`), `frame_store.py` (`final_manifest`), `scan_journal.py` (ledger hook), `camera_status.py`, `sink_codec.py`, `ScanController` (เอา 4 ข้อปฏิเสธใน process mode ออก). ทดสอบ: `tests/test_recording_process.py` (ใหม่, 20 test); เครื่องมือ: `tools/process_recording_check.py`.

**สถาปัตยกรรม (ใช้ของ 2A ที่ commit แล้ว ไม่สร้างกลไกใหม่):** GUI ส่ง plan (dict) → child `rec_prepare` สร้าง storage + journal ใน shared memory (RAM เท่านั้น: `multiprocessing.shared_memory`, ไม่มีไฟล์/disk-backed mmap) → ส่ง manifest เป็น `json` blob + event `rec_ready` → GUI `RecordingReader.attach` แล้ว `rec_ack` (child ลบชื่อ block หลัง ack, `unlink_on_ack`) → grower เพิ่ม block: manifest ใหม่ทุก ≤ 0.25 s → `rec_arm` (factors เป็น blob) → `rec_take` (child trim + ปิด storage, ส่ง manifest สุดท้าย + report แล้วตอบ run ของแถวที่เก็บ) → GUI สร้าง list ของ frame เป็น read-only view ของแถว journal (หนึ่ง object ต่อแถว: list ที่ preview อ่านกับ list สุดท้ายใช้ object เดียวกัน). Frame ไม่ผ่าน pipe เลย.

**Ownership / Lifetime:** ใครถือหน่วยความจำ = `HeldBytes` ledger ฝั่ง GUI (นับ mapping ที่ attach, ลดเมื่อ mapping หายจริง) ใช้ใน `estimate_memory` (outstanding/reclaimable) และ `_offer_cancel_saves`; `take_raw` เป็นจุดปล่อย state ของ scan — หลังจากนั้นมีแต่ list ที่ส่งให้ viewer/save ที่ถือ memory. Save (HDF5) ที่ยังรันอยู่ระหว่าง scan ใหม่ถือ block ของตัวเองต่อไป และ block กลับมาเมื่อ save จบ (ทดสอบ: `held_bytes("raw")` = 0 หลังปล่อย).

**ผล (PC Windows):**

| ชุด | ผล |
|---|---|
| `tests/test_recording_process.py` | 20 ผ่าน บน Py 3.10.11 และ 3.13.5 (ไฟล์เดี่ยว); synthetic camera, process จริง: wire form, ลำดับ/ไม่หาย/ไม่ซ้ำของเฟรม, view read-only, live list = ต้นของ list สุดท้าย, `held_bytes` → 0, Keep Spectrogram, scan ผ่าน `ScanController` ทั้ง thread และ process (cube/spectrogram/metadata keys เหมือนกัน), HDF5 + ENVI BIP, save ข้าม scan ใหม่, dark capture, saturation tap, wavelength (ได้ object เดิมกลับ), smile/resolution, process ถูกฆ่ากลาง scan → เก็บ scan, ติดป้าย incomplete, reconnect, scan ใหม่ปกติ |
| `tools/process_recording_check.py` กับ **POA Apollo-M MAX จริง** | ผ่านทุกขั้นทั้ง `--mode process` และ `--mode thread` บน Py 3.10.11 และ 3.13.5 (free scan, ไม่แตะ stage): cube 552×(~280–370)×233 uint16 + raw 804 px, line rate 82–124 Hz (host time; ขึ้นกับ exposure/ USB), HDF5/ENVI BIP เขียนและตรวจเฟรมตรงไฟล์, save ซ้อน scan ใหม่, tap 4 เฟรม, wavelength/smile, ฆ่า process → เก็บ 51 บรรทัดและ incomplete → reconnect → scan ใหม่ครบ, ปิดหน้าต่างไม่มี process ค้าง |
| regression (แยกไฟล์) | ดูรายงานปิด: ที่ล้มเหลวทั้งหมดเป็นของ environment เดิม (`harvesters`/`libximc` ไม่มีบน Py 3.13, `charmap` ของ Windows, test เวลาที่ไม่นิ่ง, radiometric R2 ที่บันทึกไว้ใน §8.2) |

**Data Parity thread vs process (ที่ตรวจแล้ว):** รูปร่าง/dtype ของ cube และ spectrogram, ชุด key ของ `_raw_metadata` และ `last_scan_saturation` เท่ากันทั้งสองโหมด (test), ค่าเฟรมต่อเนื่อง (synthetic ramp), HDF5/ENVI header เหมือนกัน. ที่ต่างโดยตั้งใจ: process mode บังคับ preallocated + strict slot policy และต้องมีเฟรมที่ประมวลผลแล้ว (รู้ layout/rate) ก่อน scan.

**ข้อจำกัดที่รู้ (บันทึก ไม่แก้ใน 2B.4):** (1) Clipped tile / saturation live ใน process mode อัปเดตตามอัตรา status (~2 Hz) ไม่ใช่ทุกเฟรมแสดงผล; (2) mailbox `latest_saturation` ไม่ส่งข้าม process; (3) แถว journal ที่ arena saturation เต็มให้ saturation = None; (4) `rec_take` ตอบ run ของแถวที่เก็บได้ ≤ 100 run (scan ปกติ 1 run; เกินจะ log error); (5) ถ้า final ack หาย ชื่อ block ฝั่ง child อยู่จน process จบ; (6) GPU/CUDA cleanup อยู่ใน Pending Orin; (7) Qt `killTimer` warning ท้าย pytest (Py 3.13) และ segfault รวม 5 ไฟล์ (Py 3.10) ยังเป็น Known Issue ตามที่ตกลง — ไม่เกิดในแอปจริง.

**รีวิวอิสระ (1 รอบ, อ่านอย่างเดียว):** พบและแก้แล้ว: (1) raw frame เลื่อนเทียบ cube เมื่อ trim ตัดเฟรมต้น (อ่านคอลัมน์ journal ตามจำนวน kept แทนทั้ง journal) + test; (2) `cleanup()` ล้มถ้าปิดหน้าต่างระหว่างเตรียมหน่วยความจำ (`wait` ไม่มี); (3) command loop ปิด storage ใหญ่เกิน 3 s อาจถูกฆ่าเพราะ heartbeat ขาด → heartbeat ต่อเนื่องระหว่าง take/release; (4) `wavelength_applied` อาจหาย (จดโปรไฟล์ก่อนเรียก); (5) ledger รั่วเมื่อ attach ล้ม; (6) `take_frames` ไม่ guard exception และไม่รู้ว่า process ถูกแทน; (7) `rec_release` ไม่มี `seq` → ไปยกเลิกการเตรียมของ scan อื่น, arm ที่ timeout อาจยังทำงานอยู่ → ส่ง disarm; (8) `begin()` timeout ทิ้ง state; (10) ข้อความ stop_reason ยาวเกินขนาด message; (11) race `on_json` กับ `_retire`. ไม่แก้: ข้อ 5b (Windows: block ที่ grower เพิ่มก่อน take ไม่ถึง 0.25 s — พึ่งสัญญา deferred-unlink ของ 2A.2, ยังไม่มี test บังคับ → อยู่ในรายการ Orin/ก่อน Production), ข้อ 9 (ดูข้อจำกัด 5), ข้อ 12 (ไฟล์ของผู้ใช้ใน working tree).

### 8.1.7 ผล 2B.5 (Validation เต็มบน PC: manifest/ack/growth, parity, A/B, GUI load, memory, latency, regression, 2026-12-22)

**ไฟล์:** แก้ `shm_backend.py` (defect จาก 2A: บน Windows ชื่อ mapping หายเมื่อ handle สุดท้ายของเจ้าของปิด — เพิ่ม *keeper mapping* ที่ถือชื่อไว้จนถึง `unlink()`), `recording_host.py` (manifest สำรองเมื่อ `last_manifest` ว่าง, purge allocator ที่ final ack หาย: ตอน `prepare` ถัดไป และหลัง 30 s ใน `poll`, `counters()` ใน heartbeat), `recording_proxy.py` (`recorded_count` ไม่ log error เมื่อแถวถูก publish แต่ block ยังไม่ประกาศ), `host.py` (heartbeat มี `recording`), `camera_status.py` + `proxy.py` (status ส่ง `wavelength_base` = m/c ที่ engine ใช้ แล้ว proxy เขียนกลับ `config.m/c` ฝั่ง GUI — ก่อนหน้านี้ metadata ของ process mode บันทึก m/c เดิมของ config ไม่ใช่ที่ calibration ใช้จริง), `display_ring.py`/`blob_pool.py` (counters มี `bytes` / `outstanding_bytes`), `synthetic_camera.py` (`pattern=True`: เฟรมที่คำนวณซ้ำได้). ใหม่: `tests/test_recording_parity.py` (8 test), `tools/process_ab.py`, `tools/process_memory_check.py`; test ใหม่ใน `tests/test_recording_process.py` (+8: block ก่อน take ×3, ขอบเขต take, final ack หาย, scan ซ้ำ, GUI ค้าง, process ตายระหว่างเตรียม) และ `tests/test_block_ownership.py` (+2).

**(1) Final manifest / block growth / final ACK / `rec_take`:** พบ defect จริงบน Windows — block ที่ grower เพิ่มใน ≤ 0.25 s สุดท้ายก่อน take ถูกปิดโดย child ก่อนที่ GUI จะ attach (`FileNotFoundError ... _r3a84s4_17`) = ข้อมูลหายตอนอ่าน; แก้ด้วย keeper mapping (ทดสอบทั้ง `shared_memory` และ `mmap`: ก่อนแก้ attach ไม่ได้, หลังแก้ได้จนกว่าจะ ack). ทดสอบ: take หลัง block เพิ่ม 1.55/1.7/1.83 s (block 20 เฟรม, raw เปิด) เฟรมครบต่อเนื่อง, ขอบเขต (เตรียมแต่ไม่ arm, arm-disarm ทันที, take ซ้ำ, take โดยไม่มีอะไรเตรียม, เตรียมแล้ว release), final ack หาย → allocator ถูก purge ตอน scan ถัดไป, heartbeat กลับ `active=0 pending=0`, `held_bytes` = 0. ข้อจำกัดที่ยังอยู่: `rec_take` ตอบ run ของแถวที่เก็บ ≤ 100 run.

**(2) Data Parity thread vs process (`tests/test_recording_parity.py`, กล้อง synthetic แบบ pattern ที่ทุกเฟรมคำนวณได้, scan 2 s ต่อโหมด):** ผ่าน 8 test บน Py 3.10 และ 3.13 (รันซ้ำ 2 รอบ): (a) raw frame ตรงกับที่กล้องส่ง *ทุก byte* (ทุก 7 เฟรม + ทั้งหมดใน hash); (b) frame ของ cube / raw / HDF5 / reflectance (factors) เท่ากันทุก byte หลัง align (จำนวนบรรทัดต่างกันได้ ±1 ตามเวลาเริ่ม); (c) metadata ทุก key เท่ากัน (ยกเว้นค่าที่เปลี่ยนตามเวลา/จำนวนเฟรม); (d) `last_scan_saturation` ชุดเดียวกัน; (e) wavelength/provenance เท่ากัน (ต่างไม่เกิน 1e-4 nm: grid float32 vs สร้างใหม่ด้วย float64); (f) ENVI BIP header + data เท่ากัน. defect ที่พบและแก้: m/c ใน metadata (ดูด้านบน).

**(3) A/B Benchmark** (`tools/process_ab.py`: แต่ละโหมดเป็น interpreter ใหม่, สลับ T P P T T P, 3 workers × 3 scans ต่อโหมด, scan 8 s, GUI = `ScanWindow` + `ScanController` จริงพร้อม cube preview; ค่ากลาง; กล้อง POA Apollo-M MAX bin 2 = 804×552 → ไม่มี frame id จึง *นับเฟรมหายไม่ได้*: รายงานว่า "not countable"):

| Keep Spectrogram **OFF** (primary) | POA Py 3.10 thread | POA Py 3.10 process | POA Py 3.13 thread | POA Py 3.13 process | synthetic Py 3.10 thread | synthetic process |
|---|---|---|---|---|---|---|
| line rate (Hz) | 74.5 | **93.8** | 122.5 | 123.8 | 100.00 | 100.01 |
| เฟรมหาย | นับไม่ได้ | นับไม่ได้ | นับไม่ได้ | นับไม่ได้ | 0 | 0 |
| recorder p99 / max (µs) | 87 / 192 | 77 / 176 | 105 / 177 | 108 / 172 | 54 / 111 | 48 / 73 |
| processing p99 (ms) | 22.0 | 12.2 | 16.6 | 6.0 | 0.70 | 0.59 |
| GUI event-loop lag p99 / max (ms) | 10.8 / 255 | 9.8 / 258 | 13.3 / 328 | 16.2 / 288 | 7.9 / 243 | 7.1 / 179 |
| `finish_scan` (s) | 0.24 | 0.24 | 0.34 | 0.29 | 0.23 | 0.16 |
| CPU ของ GUI process (% ของ 1 core) | 1154 | **40** | 236 | **48** | 2298 | 32 |
| display fps | 19.8 | 20.2 | 24.3 | 24.6 | 20.3 | 20.7 |

Keep Spectrogram **ON** (secondary): line rate POA 3.10 = 72.2 vs **92.9**, 3.13 = 121.7 vs 123.9; recorder max 9.1 ms vs 0.63 ms (3.10), 13.8 ms vs 0.71 ms (3.13) — การขยาย block ใน thread mode แย่ง GIL, process mode ไม่; GUI lag p99 11.0 vs 10.2 ms (3.10), 14.1 vs 15.7 ms (3.13); `finish_scan` 0.45 vs 0.48 s; RSS GUI 856 vs 653 MB (3.10) แต่ process ของ acquisition อีก ~1.0 GB (หน่วยความจำของ scan ย้ายไปอยู่ฝั่ง child; shared pages นับในทั้งสองฝั่ง).
**สรุป:** process mode ไม่มี regression ในทุกตัวชี้วัดหลัก: ไม่มีเฟรมหาย (synthetic นับได้ 0/0), line rate เท่ากับ camera rate ที่ synthetic และสูงกว่า thread mode 26% บน POA Py 3.10 (GIL ของ GUI ไม่แย่ง engine แล้ว), recorder max latency ลดลง 14–20× เมื่อ raw เปิด, GUI process ใช้ CPU ลดจาก 236–2300% เหลือ ~30–50%. จุดที่ process mode *ไม่ดีกว่า*: GUI lag p99 บน Py 3.13 สูงกว่า 3 ms (16.2 vs 13.3 ms; ใกล้เคียงกันที่ 3.10) และ RSS รวมสองฝั่งสูงกว่า. ผลบน Orin (aarch64, fxo992 124 Hz) ยังต้องวัดซ้ำ — อยู่ใน Pending Orin. ไฟล์ผลดิบ: `--out` ของ `tools/process_ab.py`.

**(4) GUI load / save พร้อมกัน / scan ซ้ำ / กู้คืนจาก crash:** GUI ค้าง event loop 150 ms ทุก 250 ms ตลอด scan 3 s → ได้ครบทุกบรรทัด line rate 100 Hz ไม่มี outbox drop; scan ซ้ำ 4 ครั้งต่อเนื่องใน process เดิม: `held_bytes`, allocator, ชื่อ, blob outstanding, REGISTRY กลับเป็น 0/พื้นทุกครั้ง; HDF5 save ที่ช้า (10 s) ข้าม scan ใหม่ แล้ว block กลับเมื่อ save จบ (test 2B.4); process ถูกฆ่ากลาง scan → เก็บบรรทัดที่ publish แล้ว, ติด incomplete, reconnect, scan ใหม่ปกติ (2B.4); **ใหม่:** ฆ่า process ระหว่างเตรียมหน่วยความจำ → GUI กลับสู่ ERROR/PREVIEW, reconnect แล้ว scan ได้.

**(5) Memory Accounting (§8.2)** (`tools/process_memory_check.py`: scan ซ้ำ 4–5 ครั้ง, POA จริง, ตัวเลขต่อ scan ที่ 6 s):

| ส่วน | ขนาดที่วัด | กฎ | ผล |
|---|---|---|---|
| Journal | 14.5 MB (raw เปิด) – 37 MB (raw ปิด) | capacity = frame ที่ *budget* หน่วยความจำอนุญาต × (144 B + arena 1 KiB) ≈ 0.35–0.5% ของ budget (ไม่ใช่ของ scan) | ใหญ่สุดที่วัด 37 MB อยู่ใต้ `TEMPORARY_BYTES` (64 MiB); สัดส่วนต่อ budget คงที่ ≈ 0.4% (เพดาน arena 256 MiB) เล็กกว่า margin 10% ของ estimate เสมอ — ตัดสินใจ: ไม่เพิ่มเข้า `MemoryEstimate`/`MemoryBudget` (วัดบน Orin อีกครั้ง: Pending Orin) |
| Display ring | 1.1 MB (วัดจาก heartbeat `display.bytes`) | ≥ 3 slot × max(`display_slot_bytes`, 1.5× ขนาดเฟรมแสดงผล, 64 KiB); ring เก่าอยู่จน reader ปล่อย (ชั่วคราวตอนเฟรมโต) | ไม่นับ (MB เดียว เทียบกับ storage หลายร้อย MB) |
| Blob pool | 0 MB ระหว่าง scan (2 blob เล็ก: manifest json); สูงสุดตามนโยบาย 16 blob / 256 MiB, ttl 30 s | blob ใหญ่เกิดเฉพาะ raw tap ของ saturation measurement ซึ่งทำระหว่าง scan ไม่ได้ (setting ล็อก) | ไม่นับ; `outstanding_bytes` อยู่ใน heartbeat |
| Remote-held blocks | record 191 MB (+ raw 571 MB เมื่อเปิด) | `HeldBytes` ledger ฝั่ง GUI → `estimate_memory(outstanding, reclaimable)` | นับครบอยู่แล้ว: record+journal ที่ cube preview ถือหลัง scan = reclaimable (คงที่ 191 MB ทุก scan ไม่เพิ่ม) |

Leak check (POA, 5 scans, raw เปิด): หลังปล่อยผลของ scan, ledger/allocator/ชื่อ/blob = 0 ทุกครั้ง; RSS GUI หลัง scan 424–427 MB คงที่ (drift scan 2 → 5 = −2.9 MB), RSS ของ acquisition process 69–73 MB หลัง take (ปล่อยหน่วยความจำคืน OS ทั้งหมด; drift +2.5 MB). Py 3.13 raw ปิด 4 scan: drift GUI +1.7 MB, child +0.6 MB; synthetic: −0.2 / +0.5 MB. หมายเหตุ: ผลลัพธ์ของ scan ล่าสุด (record) ถูกถือโดย session/cube preview จนกว่า scan ถัดไปเริ่ม — เป็นพฤติกรรมเดิมของ thread mode ด้วย.

**(6) Latency (end-to-end รวม publication):** เวลาจาก `host_ns` ของเฟรม (เข้า engine) ถึง GUI process มองเห็นแถวใน journal (poller 1 ms ฝั่ง GUI): p50 1.0–1.2 ms, p99 7–14 ms, max 9–21 ms (POA/synthetic, Py 3.10/3.13; p99 ส่วนใหญ่คือ jitter ของ scheduler ของ Windows ที่ resolution ~1 ms/15 ms). ต้นทุนฝั่ง recorder (วัดใน child): stage p50 51 µs / p99 114 µs, publish p50 14.5 µs / p99 26 µs (journal), recorder p99 48–77 µs (raw ปิด) / 0.26–0.42 ms (raw เปิด), processing p99 0.6–12 ms ตามกล้อง. ค่าบน Orin ยังต้องวัด (§8.2 แถว End-to-end Publication Latency).

**(7) Regression vs HEAD:** ทดสอบสามไฟล์ที่เคยล้ม ใน worktree ที่ HEAD (3855bcf, ก่อนแก้ 2B.5) เทียบกับ working tree: `test_app_smoke::test_every_registered_module_opens_inside_the_shell` (module 'Focus Map (bar target)' เกินจาก list ที่ test คาด), `test_smile_runtime::test_integration_source_order_and_syntax` (Windows `charmap` อ่านไฟล์ที่มี UTF-8), `test_module_contract::test_static_rules[radiometric]` (R2 เดิมใน §8.2) → **ล้มเหมือนกันทุกประการที่ HEAD = ไม่ใช่ regression ใหม่ (ไม่ใช่ของ Phase 2 และไม่แก้ใน 2B.5)**. regression ทั้งชุด (ทีละไฟล์, Py 3.10 และ 3.13): **Py 3.13.5: 1255 ผ่าน, 3 ล้ม, 23 skip** (ที่ล้ม = สามข้อข้างบนเท่านั้น); **Py 3.10.11: 1195 ผ่าน, 8 ล้ม, 1 collect error, 24 skip** — ที่ล้ม: สามข้อข้างบน, `harvesters` ไม่มี (acquisition, camera_backends, saturation_tracking อย่างละ 1), `libximc` ไม่มี (collect ของ scan_window), และ camera_process 2 ข้อที่ล้มในรอบรวมขณะมีงานอื่นรันพร้อมกัน แต่รันเดี่ยวผ่าน 22/22 (test ที่ไวต่อเวลา).

**ตรวจปิดหลังแก้ครั้งสุดท้าย:** `tools/process_recording_check.py` กับ POA จริง ผ่านทุกขั้น (process บน 3.10 และ 3.13, thread บน 3.10; line rate 86–123 Hz, ฆ่า process แล้วกู้คืนได้); `tools/app_shutdown_check.py --mode both --runs 2` ผ่าน 8/8 (3.10 และ 3.13, exit 0, ไม่มี process ค้าง).

**รีวิวอิสระ (1 รอบ, อ่านอย่างเดียว):** ไม่พบ bug ร้ายแรง. แก้แล้ว: take ที่เตรียมไว้แต่ไม่เคย arm ไม่ประกาศ manifest สำรองเป็น final (ใช้ manifest สำรองเฉพาะเมื่อมีแถวที่เก็บ). บันทึกไม่แก้: (1) ring รุ่นเก่าที่ถูกแทนก่อน GUI attach ไม่ถูก unlink (ของเดิมบน Linux; บน Windows keeper ทำให้หน่วยความจำของ ring นั้น ~1 MB อยู่จน host จบ — พบน้อย); (2) final ack ที่ช้าเกิน 30 s หรือ `rec_prepare` ถัดไปมาก่อน ทำให้ attach ช้าล้ม (ไม่พบในทางปฏิบัติ: ack ตามหลัง manifest ใน pipe เดียวกัน); (3) `wavelength_base` เขียน `config.m/c` จาก thread ตัวอ่านของ process: เขียนสองคำสั่ง และ scan ที่เริ่มภายในไม่กี่ ms หลัง Apply อาจใช้ค่าเก่า (test รอ 1 s) — ผลกระทบเล็ก, ไม่มีที่ไหนบันทึกค่านี้ลงดิสก์; (4) `tools/process_memory_check.py` รายงาน RSS (working set นับ shared page ทั้งสองฝั่ง) ไม่ใช่ private bytes.


### 8.2 รายการตรวจสอบก่อน Production Validation (บันทึกตามคำสั่ง 2026-12-21; ไม่แก้ 2A.4 ตอนนี้)

| รายการ | สิ่งที่ต้องตรวจ | ที่มา |
|---|---|---|
| **Display Ring / Blob Pool Memory Accounting** | หน่วยความจำของ display ring (≥ 3 slot × max(`display_slot_bytes`, 1.5× ขนาดเฟรม, 64 KiB) และสร้างใหม่เมื่อเฟรมโตเกิน — ring เก่าอยู่จนกว่า reader ปล่อย), reader-state (1 หน้า) และ blob pool (สูงสุด 16 blob / 256 MiB ต่อ process, ttl 30 s) ยังไม่อยู่ใน `MemoryEstimate` / `MemoryBudget` / lock budget; ตัดสินร่วมกับ Journal Memory Accounting โดยวัดบน Orin กับเฟรมแสดงผลจริง และยืนยันด้วย heartbeat (`display.bytes`, `blobs.outstanding_bytes`). **วัดบน PC ใน 2B.5:** ring 1.1 MB, blob 0 MB ระหว่าง scan — ตัดสินใจไม่นับ (ดู §8.1.7) | อนุมัติ 2B.2 (2026-12-21) |
| **Journal Memory Accounting** | หน่วยความจำของ journal (แถว 144 B + arena 1 KiB ต่อเฟรม, 1–256 MiB; 9.4 MiB @124 Hz × 60 s, 167 MiB @149,000 เฟรม) ยังไม่อยู่ใน `MemoryEstimate` / `MemoryBudget` / lock budget. ก่อน production: ตัดสินใจว่าจะนับเข้า estimate (`estimate_memory`, `with_budget`, `max_scan_seconds`) หรือไม่ โดยวัดบน Orin กับ scan ยาวที่สุดที่ระบบอนุญาต แล้วเทียบกับขอบ RAM จริง; ยืนยันด้วย `storage_report['journal']`. **วัดบน PC ใน 2B.5:** 14–37 MB ต่อ scan (≈ 0.4% ของ budget ไม่ใช่ของ scan), ตัดสินใจไม่นับ (ดู §8.1.7) — ยืนยันบน Orin | ข้อจำกัดที่ยอมรับของ 2A.4 ข้อ (1) |
| **End-to-end Publication Latency** | ความหน่วง *จากเฟรมถึงที่ process อื่นมองเห็น*: host stamp ของ commit → reader เห็นแถว publish (ตาราง visibility ของ 2A.3 วัดกับเฟรมสังเคราะห์) ต้องวัดซ้ำกับ recorder จริง (`commit` ครบ: เขียน slot + stage + publish) บน Orin กับ fxo992 124 Hz ทั้งโหมด thread และ process, รายงาน p50/p99/p99.9/max และผลต่อ recorder time (`op_ns` ที่วัดก่อน publish ไม่รวมเวลา publish; รายงานแยกใน `storage_report['journal']` stage/publish) | ข้อจำกัดที่ยอมรับของ 2A.4 ข้อ (4) + 2B |
| **BLAS threads ของ acquisition process** | ตอนนี้ใช้ค่าที่ GUI ถูกเริ่มด้วย (หรือ default ของไลบรารี) ไม่ใช่ 2; วัด line rate / GUI latency ที่ `HSI_ACQ_BLAS_THREADS` = 1, 2, 4, default บน PC และ Orin แล้วตัดสินค่า | R9 (2B.0) |
| **module_audit R2 (พบระหว่าง 2B.2, ไม่ใช่ของ 2B.2)** | `modules/radiometric/auto.py:284` import `modules.acquisition.memory_guard` (มาจาก e7181f1, Phase 1) แต่ `radiometric` ไม่ได้ประกาศ `acquisition` ใน `__requires__` → `tools/module_audit.py` รายงาน R2 1 ข้อ; **แก้แล้ว 2026-12-25:** `radiometric` ประกาศ `acquisition` ใน `__requires__` และ runner ไม่มีข้อยกเว้นสำหรับข้อนี้แล้ว | audit 2026-12-21 |
| **Recording ข้าม process: take ใหญ่ / final ack / block ใหม่ก่อน take** | ตรวจแล้วใน 2B.5 (PC): block ที่ grower เพิ่มก่อน take อ่านได้ครบ (แก้ defect Windows ด้วย keeper mapping), final ack หาย → purge ตอน scan ถัดไป/หลัง 30 s, ขอบเขต take, manifest สำรอง. ยังเหลือ: วัดเวลา `rec_take` จริงที่ 30/60 s บน Orin; `rec_take` ตอบ ≤ 100 run | 2B.4 → 2B.5 |
| **Application Shutdown จริง (Qt access violation ตอนปิด interpreter)** | ตรวจแล้วใน 2B.3 (2026-12-21) ด้วย `tools/app_shutdown_check.py`: แอปจริง (`MainWindow` → Scan → ปิดหน้าต่าง → `sys.exit(app.exec_())`) บน PC กับ POA จริง, Py 3.10 และ 3.13, thread และ process mode × 3 รอบ = exit 0 ทั้ง 12 รอบ, ไม่มี process ค้าง, ไม่มี Qt/QThread noise, ปิดภายใน 0.1–0.25 s หลังกดปิด. Known Issue (pytest 5 ไฟล์ใน process เดียวบน Py 3.10) **ไม่เกิดในแอปจริง** (ยังเกิดใน pytest 5 ไฟล์รวม — ตรวจซ้ำ 2026-12-21: segfault ตอนจบ interpreter; ทุก test ผ่านเมื่อรันทีละไฟล์). ยังต้องตรวจซ้ำ: บน Orin (Linux, display จริง) และก่อน Production; ใช้ `--platform xcb` กับจอจริงบน PC ได้ด้วย | 2B.1 (Known Issue) → 2B.3 |

### 8.3 สถานะปิด Phase 2 (อนุมัติ 2026-12-23)

- **Phase 2A — Development: ปิด.** Orin Production Validation: **Pending** (แถว 2A.* ใน §8.1).
- **Phase 2B — Development: ปิด** (2B.1–2B.5; PC Development Validation ผ่านตาม §8.1.7, commit `915ad93`). Orin Production Validation: **Pending** (แถว 2B.* ใน §8.1 และ §8.2).
- ยอมรับผล A/B Benchmark, Data Parity, Memory Validation และ Regression ตาม §8.1.7.
- **Thread Mode เป็น default, Process Mode เป็น opt-in** (`HSI_ACQUISITION_MODE=process`) จนกว่าจะผ่าน Orin Production Validation.
  ระหว่างรอ Orin: ไม่เปิด phase ใหม่ ไม่ขยาย scope ไม่เพิ่ม feature.

**Known Issues ที่คงไว้**

1. **Ring รุ่นเก่าที่ GUI ไม่ได้ attach**: ring ที่ถูกแทนก่อน GUI attach ไม่ถูก unlink (Linux: ค้างเป็นชื่อใน `/dev/shm`; Windows: keeper ถือหน่วยความจำ ~1 MB จน host จบ) — เกิดยาก แต่สะสมได้ถ้าเฟรมแสดงผลโตซ้ำ ๆ; ยังไม่มีการตรวจอัตโนมัติ.
2. **Final ACK purge และ lifetime ของข้อมูล**: ถ้า final ack หาย allocator ถูก purge ตอน `prepare` ถัดไปหรือหลัง 30 s; ack ที่ช้ากว่านั้นทำให้ attach ที่ช้าล้ม (ไม่พบในทางปฏิบัติ: ack ตามหลัง manifest ใน pipe เดียวกัน).
3. **Infrastructure memory** (journal, display ring, blob pool) อยู่ใต้ safety margin ไม่ได้อยู่ใน `MemoryEstimate` (PC: journal 14–37 MB, ring 1.1 MB, blob 0) — ยืนยันบน Orin.
4. **Qt test shutdown**: pytest หลายไฟล์ใน interpreter เดียว segfault ตอนจบ (Py 3.10) / `killTimer` warning (Py 3.13); ไม่เกิดในแอปจริง — รัน test ทีละไฟล์.
5. **GUI lag และ RAM รวมที่เพิ่มขึ้นใน process mode** (Py 3.13: lag p99 16.2 vs 13.3 ms; RSS สองฝั่งรวมสูงกว่า thread mode).

**Auto Validation (ส่วนหนึ่งของ 2B.5): `tools/phase2_validate.py`**

```
python3 tools/phase2_validate.py            # ครบทุกหัวข้อที่ทำอัตโนมัติได้
python3 tools/phase2_validate.py --list     # รายการ check และเหตุที่จะไม่รันบนเครื่องนี้
python3 tools/phase2_validate.py --quick    # ตรวจว่า runner และเครื่องพร้อม (ไม่นับเป็นผล production)
python3 tools/phase2_validate.py --only 'stress.*' --only suite.journal
python3 tools/phase2_validate.py --record validation_runs/<run>                  # รายการที่ต้องทำมือ
python3 tools/phase2_validate.py --record validation_runs/<run> --item M3 --result PASS --note "..." --by "..."
```

runner เป็น **permanent validation tool** ของโครงการ (ใช้ต่อหลังปิด Phase 2; test ของตัว runner อยู่ใน `tests/test_phase2_validate.py`).

- ใช้ test และ tool เดิมทั้งหมด (ไม่มี test logic ใหม่); test แต่ละไฟล์เป็น `pytest` คนละ process; ทุก check มี timeout, ฆ่า process ที่ค้าง, ลบ `/dev/shm` `hsi_*` ที่ไม่มีใคร map, ใช้ temp folder ของตัวเอง.
- **ไม่ขยับ stage**: tool รันด้วย stage type `free` (เขียน `config/scan.json` ชั่วคราวแล้วคืนค่า; `config/` และ `camera_profiles/` ถูกคืนหลังทุก check). `--allow-stage-motion` เท่านั้นที่เพิ่มการตรวจด้วย stage จริง.
- ผลอยู่ใน `validation_runs/<เวลา>_<commit>/`: `summary.md`, `results.json`, `benchmark.csv`, `latency.csv`, `logs/`, `junit/`, `reports/`.
- **Profile เลือกเอง**: บน Jetson = `production`, เครื่องอื่น = `development` (check และเวลาเท่ากัน ต่างที่ production เท่านั้นปิดแถว §8.1 ได้), `--quick` = `quick`.
- **Absolute throughput** (`throughput.process`, `throughput.thread`): ทุก scan ของกล้องจริง (A/B และ recording check) ต้องได้ line rate ≥ 98% ของ frame rate ที่กล้องรายงานตาม configuration (`AcquisitionFrameRate`, ไม่เกิน 1000/exposure_ms). BLOCKED ถ้ากล้องไม่รายงาน (POA บน PC), รายงานต่ำกว่าที่วิ่งจริง หรือ scan หลักขาด. ค่าที่ fxo992 รายงานยังไม่ได้เทียบกับกล้องจริง — ตรวจตัวเลข `configured_hz` ใน `results.json` ในการรันแรกบน Orin.
- **Source**: ทุกการรันบันทึก `source/files.sha256` (hash ของไฟล์ `.py`; `source_hash` อยู่ใน summary) และถ้า working tree ถูกแก้ บันทึก `source/working_tree.patch` + `untracked.sha256` ก่อนเริ่ม check.
- **Manual result**: `--record` เพิ่มผลเข้า run เดิมและเขียน `summary.md` / `results.json` ใหม่โดยไม่รันอะไร. ผลมือเติมได้เฉพาะส่วนที่ทำมือ — แถวที่ผลอัตโนมัติไม่ PASS ยังไม่ PASS, และแถว §8.1 จากเครื่องที่ไม่ใช่ Jetson ปิดไม่ได้. บันทึก FAIL ทำให้ verdict เป็น FAIL.
- **Known failure**: ถือว่า known เมื่อเป็น test เดิม, ล้มในตัว test เอง (ไม่ใช่ setup/collection) และ exception message ตรงกัน; failure หรือ error อื่นในไฟล์เดียวกันทำให้เป็น failure ใหม่ (`NEW: ...` ใน note).
- **Ctrl-C / SIGTERM / SIGHUP**: ฆ่า process ของ check, คืน configuration, เขียนรายงาน INTERRUPTED (exit 130). ถ้า runner ถูก `kill -9` การรันครั้งถัดไปคืนไฟล์ที่ runner เขียนเอง และรายงานไฟล์อื่นที่ต่างไปโดยไม่ทับ. process ของ check ที่กำลังรันตอนถูก `kill -9` ยังทำงานต่อ (อยู่คนละ process group) — ปิดเองก่อนรันใหม่.
- สถานะ: PASS / FAIL / SKIP (ไม่เกี่ยวกับเครื่องนี้) / BLOCKED (เกี่ยว แต่ขาดกล้อง, CUDA, SDK, หน่วยความจำ, disk หรือไฟล์). SKIP และ BLOCKED ไม่นับเป็น PASS. Exit code: 0 ผ่านทั้งหมด, 1 มี failure ใหม่, 3 ยังไม่ครบ, 130 ถูกหยุด.
- แถว §8.1 ปิดได้จากการรันบน Jetson เท่านั้น; ส่วนที่ต้องทำมือ (clock step, จำนวน fd, scene ที่ saturate หนัก, 20× kill+reconnect ดู GPU memory, ฯลฯ) จะแสดงเป็น BLOCKED พร้อมเหตุผล.
- เตรียมบน Orin: `git pull`; Python 3.10 ที่มี numpy, PyQt5, numba, h5py, psutil, pytest, cupy, harvesters; `GENICAM_GENTL64_PATH` (runner ลอง backend อื่นถ้า backend ใน `config/camera.json` เปิดไม่ได้); พื้นที่ว่างใน temp สำหรับ export ของ scan จริง (หลายสิบ GB ถ้าจะได้ scan 30/60 s เต็ม ไม่เช่นนั้น runner ย่อเวลา scan); ปิดแอปก่อนรัน; ถ้ามี Python >= 3.13 ให้รันเพิ่มด้วย `--python`.
- **ปิดฝาเลนส์ระหว่างรัน**: recording check เก็บ dark (ลงสำเนาของ profile ไม่ใช่ของจริง) ถ้าแสงเข้า sensor แอปจะปฏิเสธ dark และ check จะ FAIL.
- scan ที่ runner ย่อเวลาเพราะ RAM หรือ disk ยังรันและรายงานผล แต่แถว §8.1/§8.2 ที่เกี่ยวข้องเป็น BLOCKED (บอกจำนวนวินาทีที่ได้จริง).
- บนกล้องจริง `app.camera_check.camera` ไม่เขียน cooler set-point (การเขียนจะเปิด cooler ค้างไว้) — ครอบคลุมด้วยการรัน synthetic.

## 9. คำถามที่เหลือ (เดิม — ตอบแล้วในข้อ 8)

- **Q1** (ปรับแล้ว) ใช้ `multiprocessing.shared_memory` เป็นฐานตาม requirement; ยืนยันเกณฑ์ spike 2A.1:
  ถ้า deferred close / resource_tracker จัดการให้ถูกต้องไม่ได้ภายใน adapter → ค่อยเปลี่ยน backend ภายใน interface เดิม (แจ้งก่อน)?
- **Q2** ยืนยัน `unlink_on_ack` เป็นค่าเริ่มต้น (reader เพิ่มทีหลังต้องเปิด policy ปิด)?
- **Q3** `set_smile_setting_check` / `set_wavelength_lookup` / `set_resolution_lookup`: ขออนุญาตเปลี่ยนเป็นข้อมูลที่ GUI ส่งให้ (เช่นตาราง/ผลตรวจ) แทน callback ข้าม process — ต้องเปิดดูว่าแต่ละตัวใช้ทำอะไรก่อนฟันธง.
- **Q4** process mode ใช้ได้เฉพาะ shared storage (Dynamic recorder ข้าม process ไม่ได้) — ยอมรับ?
- **Q5** ถ้า A/B บน PC พบว่า process mode ไม่ดีกว่า thread mode อย่างมีนัยสำคัญ ให้หยุดรายงานก่อน 2B.4 หรือทำต่อจนครบ?
