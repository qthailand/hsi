"""Standalone HDF5 spectrogram writer with the original compression/chunking.

Data conventions:
    ``data`` is ``(frames, spatial, spectral)`` of any numeric dtype.  The file
    holds one dataset ``"spectrogram"`` of the same shape/dtype (gzip level 4,
    chunks of one frame) and root attributes ``shape``, ``dtype``, ``format_version`` (1),
    ``axes`` (``"frame,slit,spectral"``) and, when given, the scan metadata (camera bin,
    exposure, gain, ``raw_inverted``, m/c ... see ``modules.acquisition.metadata``).
    ``data`` is read one frame at a time (``data[i]``): an array, a ``numpy.memmap`` or a
    scan's ``FrameSequence`` (its recorded frames, never stacked) are all written alike.

Threading:
    Blocking call; run it in a worker thread.  ``progress`` is invoked on the
    calling thread.  Requires ``h5py`` (imported lazily).

Example:
    >>> import numpy as np, os, tempfile
    >>> from modules.cube_io.hdf5 import save_hdf5     # doctest: +SKIP
    >>> path = save_hdf5(os.path.join(tempfile.mkdtemp(), "s.h5"),
    ...                  np.zeros((4, 3, 5), np.uint16))   # doctest: +SKIP
"""
import os


class SaveCancelled(Exception):
    """The save was cancelled; the partial file has been removed."""


def save_hdf5(path, data, progress=None, metadata=None, cancelled=None):
    """Write a spectrogram to an HDF5 file.

    Args:
        path: Output file path (overwritten).
        data: ``(frames, spatial, spectral)`` array, ``numpy.memmap`` or ``FrameSequence``;
            read frame by frame (``data[i]``), never as one array.
        progress: Optional callable receiving an int percentage (0-100); called
            roughly every ``max(1, frames // 20)`` frames and finally with 100.
        metadata: Optional flat dict stored as root attributes (``str``, numbers, ``bool``,
            sequences of numbers). ``None`` values are skipped; ``shape``, ``dtype``,
            ``format_version`` and ``axes`` are reserved and cannot be overridden.
        cancelled: Optional callable checked before each frame and once more after the file is
            closed; when it returns True the file is closed and removed and
            :class:`SaveCancelled` is raised. A request made at any time before the function
            returns therefore ends the save as cancelled, never as written.

    Returns:
        The ``path`` that was written.

    Raises:
        ImportError: ``h5py`` is not installed.
        OSError: the file cannot be created or written.
        SaveCancelled: ``cancelled`` returned True (no file is left).
    """
    import h5py
    progress = progress or (lambda value: None)
    n_frames = data.shape[0]
    chunk_size = max(1, n_frames // 20)  # 20 progress updates

    stopped = False
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "spectrogram",
            shape=data.shape,
            dtype=data.dtype,
            compression="gzip",
            compression_opts=4,
            chunks=(1, *data.shape[1:]),
        )

        for i in range(n_frames):
            if cancelled is not None and cancelled():
                stopped = True
                break
            ds[i] = data[i]
            if (i + 1) % chunk_size == 0:
                pct = int((i + 1) / n_frames * 100)
                progress(pct)

        if not stopped:
            for key, value in (metadata or {}).items():
                if value is None or key in ("shape", "dtype", "format_version", "axes"):
                    continue
                f.attrs[key] = value
            f.attrs["shape"] = data.shape
            f.attrs["dtype"] = str(data.dtype)
            f.attrs["format_version"] = 1
            f.attrs["axes"] = "frame,slit,spectral"

    # last look, with the file closed: a request that came while the attributes were written or
    # the file was flushed still cancels (the complete file is removed), so a save that was
    # asked to stop never ends as "saved" because the request came late
    if not stopped and cancelled is not None and cancelled():
        stopped = True
    if stopped:
        try:
            os.remove(path)
        except OSError:
            pass
        raise SaveCancelled(path)
    progress(100)
    return path
