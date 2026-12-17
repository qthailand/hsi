"""A scan's raw spectrogram as a sequence of frames, never stacked into one array.

Keep Spectrogram records one ``(spatial, spectral)`` sensor frame per scan line. These used to be
stacked with ``np.stack`` when the scan ended, which copied every frame into a new array (about
20 GB for 60 s at 121.6 Hz on the fxo992). :class:`FrameSequence` gives the viewer and the HDF5
writer the same ``(frames, spatial, spectral)`` shape, dtype and frame-by-frame indexing over the
recorded frames themselves:

* dynamic recording: the recorder's own frame copies;
* preallocated recording: views of the slots of the RAM blocks. Each view keeps its block
  mapped (``frame_store.BlockRegistry``). The blocks are unlocked when the scan ends, as before.

Ownership: the sequence keeps its own list of the frames. The scan window, the viewer and a
save worker each hold the sequence, and the frames stay in RAM while any of them does. The frames
are handed out read-only.

A full-size copy is never made implicitly: ``np.asarray(sequence)`` raises ``TypeError``.
Code that really needs one array must write ``np.stack(list(sequence))``.
"""
from __future__ import annotations

from typing import Iterator, Sequence

import numpy as np


class FrameSequence:
    """Read-only ``(frames, height, width)`` sequence of same-shape 2-D frames, not stacked.

    Args:
        frames: The frames, in order: 2-D arrays of one shape and dtype. They are not copied.
        frame_shape, dtype: Shape and dtype of an empty sequence (used when ``frames`` is
            empty; ignored otherwise).

    Raises:
        ValueError: a frame is not 2-D, or the frames differ in shape or dtype, or the
            sequence is empty with no ``frame_shape``.

    Supports ``len``, iteration, ``seq[i]`` (a read-only 2-D frame, negative ``i`` allowed),
    ``seq[a:b:c]`` (a new :class:`FrameSequence` over the same frames) and ``seq[i, ...]``
    (indexing inside frame ``i``), with ``shape``, ``dtype``, ``ndim``, ``size``, ``nbytes``
    like an array.
    """

    __slots__ = ("_frames", "_frame_shape", "_dtype")

    def __init__(self, frames: Sequence[np.ndarray], frame_shape: tuple | None = None, dtype=None):
        frames = list(frames)
        if frames:
            first = frames[0]
            if not isinstance(first, np.ndarray) or first.ndim != 2:
                raise ValueError(f"raw frames must be 2-D arrays, got {getattr(first, 'shape', type(first))}")
            shape, kind = first.shape, first.dtype
            for i, frame in enumerate(frames):
                if not isinstance(frame, np.ndarray) or frame.shape != shape or frame.dtype != kind:
                    raise ValueError(f"raw frame {i} is {getattr(frame, 'shape', type(frame))} "
                                     f"{getattr(frame, 'dtype', '')}, frame 0 is {shape} {kind}")
        elif frame_shape is None:
            raise ValueError("an empty FrameSequence needs frame_shape")
        else:
            shape, kind = tuple(int(n) for n in frame_shape), np.dtype(dtype or np.uint16)
        self._frames = frames
        self._frame_shape = tuple(shape)
        self._dtype = np.dtype(kind)

    # ── array-like description ───────────────────────────
    @property
    def shape(self) -> tuple:
        return (len(self._frames), *self._frame_shape)

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def ndim(self) -> int:
        return 3

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def nbytes(self) -> int:
        return self.size * self._dtype.itemsize

    def __len__(self) -> int:
        return len(self._frames)

    def __repr__(self) -> str:
        return f"FrameSequence(shape={self.shape}, dtype={self._dtype})"

    # ── access ───────────────────────────────────────────
    def __getitem__(self, index):
        if isinstance(index, slice):
            return FrameSequence(self._frames[index], self._frame_shape, self._dtype)
        if isinstance(index, tuple):
            if not index:
                raise TypeError("FrameSequence[()] would be the whole spectrogram as one array: "
                                "index it frame by frame")
            first, rest = index[0], index[1:]
            if not isinstance(first, (int, np.integer)):
                raise TypeError("FrameSequence: the first index must be one frame number")
            return self[first][rest]
        if isinstance(index, (int, np.integer)):
            return _read_only(self._frames[int(index)])
        raise TypeError(f"FrameSequence indices must be integers, slices or (frame, ...) tuples, "
                        f"not {type(index).__name__}")

    def __iter__(self) -> Iterator[np.ndarray]:
        for frame in self._frames:
            yield _read_only(frame)

    def __array__(self, dtype=None, copy=None):
        raise TypeError(
            "FrameSequence is not turned into one array implicitly (that copies the whole raw "
            "spectrogram): read it frame by frame, or write np.stack(list(seq)) when a full copy "
            "is really meant")


def _read_only(frame: np.ndarray) -> np.ndarray:
    if not frame.flags.writeable:
        return frame
    view = frame.view()
    view.flags.writeable = False
    return view
