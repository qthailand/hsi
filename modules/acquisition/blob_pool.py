"""Blob pool: occasional large payloads between the two processes, through temporary shared blocks (Phase 2B.2).

A control message holds at most 4 KB, so a snapshot, a ``FrameStages`` packet, a dark reference or a per-pixel
ceiling goes through a block of its own: the **sender** allocates a block, writes the payload and sends a small
*descriptor* (``id``, ``kind``, block handle, size, CRC) in a message; the **receiver** attaches it, verifies and
**copies** the payload out, drops the attachment and sends back an *acknowledgement* (``id``); the sender then
releases the block. Nobody keeps a view of a block that is about to be released: the receiver's result is a copy.

Bounds (the pool never grows without limit, and never blocks): at most ``max_blobs`` outstanding and ``max_bytes``
in total (:class:`BlobPoolFull`, the caller drops the payload and says so); a blob whose acknowledgement does not come
within ``ttl_s`` is released anyway (:meth:`BlobSender.expire`: the receiver is dead or stuck). Blocks come from the
ordinary allocator, so they are counted in the registry and removed by the same sweeper if their owner dies.

Payload format (one block)::

    [magic 8][json length 8][json][pad to 64][array 0][pad][array 1] ...

``json`` = ``{"meta": {...plain...}, "arrays": [{"name", "dtype", "shape", "offset", "nbytes"}, ...]}``; arrays are
C-contiguous copies. ``meta`` is plain JSON (the caller turns tuples into lists and back).

Threading:
    :class:`BlobSender` is thread-safe (the engine thread sends, the control loop acknowledges).
    :class:`BlobReceiver` has no state.
"""
from __future__ import annotations

import itertools
import json
import struct
import threading
import time
import zlib

import numpy as np

from .shared_blocks import BlockHandle, attach_block

MAGIC = 0x48534C4F42_0001            # "HSLOB" v1
ALIGN = 64
DEFAULT_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_BLOBS = 16
DEFAULT_TTL_S = 30.0


class BlobError(RuntimeError):
    """A blob could not be read (missing, wrong size, CRC mismatch, not a blob)."""


class BlobPoolFull(BlobError):
    """The pool is at its bound: the payload is not sent."""


def _round_up(value: int) -> int:
    return (int(value) + ALIGN - 1) // ALIGN * ALIGN


def pack_size(meta: dict, arrays: dict) -> tuple:
    """``(total_bytes, json_bytes, entries)`` of the payload format."""
    entries = []
    offset = 0
    parts = []
    for name, array in arrays.items():
        array = np.ascontiguousarray(array)
        parts.append(array)
        entries.append({"name": str(name), "dtype": array.dtype.str, "shape": list(array.shape), "offset": offset,
                        "nbytes": int(array.nbytes)})
        offset += _round_up(array.nbytes)
    # the JSON holds offsets relative to the start of the data region, which begins after the (aligned) JSON
    blob = json.dumps({"meta": meta, "arrays": entries}, separators=(",", ":")).encode("utf-8")
    head = _round_up(16 + len(blob))
    return head + offset, blob, entries, parts, head


class BlobSender:
    """Allocates, tracks and releases the blocks of outgoing blobs.

    Args:
        allocator: A :class:`~modules.acquisition.shared_blocks.SharedBlockAllocator` (``readers=1``).
        reader: The id the receiver acknowledges as (see ``SharedBlockAllocator.acknowledge``).
    """

    def __init__(self, allocator, reader: str = "gui", max_bytes: int = DEFAULT_MAX_BYTES,
                 max_blobs: int = DEFAULT_MAX_BLOBS, ttl_s: float = DEFAULT_TTL_S):
        self.allocator = allocator
        self.reader = reader
        self.max_bytes = int(max_bytes)
        self.max_blobs = int(max_blobs)
        self.ttl_s = float(ttl_s)
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._out: dict = {}                     # id -> (block, nbytes, deadline)
        self.sent = 0
        self.acknowledged = 0
        self.refused = 0
        self.expired = 0

    @property
    def outstanding(self) -> int:
        return len(self._out)

    @property
    def outstanding_bytes(self) -> int:
        return sum(nbytes for _, nbytes, _ in self._out.values())

    def send(self, kind: str, meta: dict, arrays: dict | None = None) -> dict:
        """Write a payload into a new block and return its descriptor (plain, a few hundred bytes).

        Raises:
            BlobPoolFull: too many or too many bytes outstanding (nothing was allocated).
        """
        total, blob, entries, parts, head = pack_size(meta, arrays or {})
        with self._lock:
            if len(self._out) >= self.max_blobs or self.outstanding_bytes + total > self.max_bytes:
                self.refused += 1
                raise BlobPoolFull(f"{kind}: {len(self._out)} blobs / {self.outstanding_bytes} bytes outstanding")
            blob_id = next(self._ids)
            block = self.allocator.allocate(total)
            self._out[blob_id] = (block, total, time.monotonic() + self.ttl_s)
        try:
            u8 = block._u8
            struct.pack_into("<QQ", u8, 0, MAGIC, len(blob))
            u8[16:16 + len(blob)] = np.frombuffer(blob, dtype=np.uint8)
            for entry, array in zip(entries, parts):
                start = head + entry["offset"]
                u8[start:start + entry["nbytes"]] = array.view(np.uint8).reshape(-1)
            crc = zlib.crc32(u8[:total]) & 0xFFFFFFFF
        except BaseException:
            self._drop(blob_id)
            raise
        self.sent += 1
        return {"id": blob_id, "kind": str(kind), "handle": block.handle.encode(), "nbytes": int(total), "crc": int(crc)}

    def _drop(self, blob_id: int, acknowledged: bool = False) -> bool:
        with self._lock:
            entry = self._out.pop(blob_id, None)
        if entry is None:
            return False
        block = entry[0]
        if acknowledged:
            try:
                self.allocator.acknowledge([block.handle], self.reader)     # removes the name (and tidies the ledger)
            except KeyError:
                pass
        block.unlink()                                                      # idempotent
        block.release()
        return True

    def ack(self, blob_id: int) -> bool:
        """The receiver has its copy: release the block. ``False`` for an id not outstanding (late or repeated)."""
        done = self._drop(int(blob_id), acknowledged=True)
        if done:
            self.acknowledged += 1
        return done

    def expire(self, now: float | None = None) -> list:
        """Release the blobs whose acknowledgement is overdue; returns their ids."""
        now = time.monotonic() if now is None else now
        with self._lock:
            late = [i for i, (_, _, deadline) in self._out.items() if deadline <= now]
        gone = [i for i in late if self._drop(i)]
        self.expired += len(gone)
        return gone

    def close(self) -> int:
        """Release everything outstanding (shutdown): returns how many."""
        with self._lock:
            ids = list(self._out)
        return sum(1 for i in ids if self._drop(i))

    def counters(self) -> dict:
        return {"sent": self.sent, "acknowledged": self.acknowledged, "refused": self.refused,
                "expired": self.expired, "outstanding": self.outstanding, "outstanding_bytes": self.outstanding_bytes}


class BlobReceiver:
    """Reads a blob named by a descriptor (stateless)."""

    def __init__(self, backend=None, registry=None):
        self.backend = backend
        self._registry = registry

    def take(self, descriptor: dict) -> tuple:
        """Attach, verify and copy the payload out; returns ``(meta, {name: array})``. The attachment is dropped.

        Raises:
            BlobError: the block is gone, is not the announced size, fails its CRC or is not a blob.
        """
        try:
            handle = BlockHandle.decode(descriptor["handle"])
            if int(descriptor["nbytes"]) > handle.nbytes:
                raise BlobError("the payload is larger than its block")
            kwargs = {} if self._registry is None else {"registry": self._registry}
            block = attach_block(handle, backend=self.backend, **kwargs)
        except BlobError:
            raise
        except Exception as exc:
            raise BlobError(f"{descriptor.get('kind')}: cannot attach ({type(exc).__name__}: {exc})") from exc
        try:
            u8 = block._u8
            total = int(descriptor["nbytes"])
            if (zlib.crc32(u8[:total]) & 0xFFFFFFFF) != int(descriptor["crc"]):
                raise BlobError(f"{descriptor.get('kind')}: CRC mismatch")
            magic, length = struct.unpack_from("<QQ", u8, 0)
            if magic != MAGIC or 16 + length > total:
                raise BlobError("not a blob")
            document = json.loads(bytes(u8[16:16 + length]).decode("utf-8"))
            head = _round_up(16 + length)
            arrays = {}
            for entry in document["arrays"]:
                start = head + int(entry["offset"])
                nbytes = int(entry["nbytes"])
                if start + nbytes > total:
                    raise BlobError("an array reaches past the end of the blob")
                flat = np.array(u8[start:start + nbytes])                    # the copy
                arrays[entry["name"]] = flat.view(np.dtype(entry["dtype"])).reshape(entry["shape"])
            return document["meta"], arrays
        finally:
            block.release()


__all__ = ["BlobError", "BlobPoolFull", "BlobReceiver", "BlobSender", "DEFAULT_MAX_BLOBS", "DEFAULT_MAX_BYTES",
           "DEFAULT_TTL_S", "pack_size"]
