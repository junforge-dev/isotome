"""Storage shared by source volumes and derived display grids."""
from math import prod
import mmap
import sys

import numpy as np


_MAPPING_MIN_BYTES = 128 * 1024 * 1024


def empty_voxel_grid(shape, dtype=np.float32) -> np.ndarray:
    """Allocate a writable, C-contiguous grid with the lifetime of its last view."""
    dtype = np.dtype(dtype)
    if sys.platform == "darwin" and not dtype.hasobject:
        # macOS can keep multi-gigabyte allocations resident long after a study
        # closes. A private anonymous mapping needs no files or explicit close.
        size = prod(int(n) for n in shape) * dtype.itemsize
        if size >= _MAPPING_MIN_BYTES:
            try:
                buffer = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE)
            except OSError:
                pass  # The ordinary allocator may still be able to serve this request.
            else:
                return np.ndarray(shape, dtype=dtype, buffer=buffer)
    return np.empty(shape, dtype=dtype)
