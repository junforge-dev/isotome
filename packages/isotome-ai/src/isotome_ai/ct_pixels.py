"""Prepare calibrated CT for local inference without changing quantitative source pixels."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from isotome_core.errors import IsotomeValueError


def unpack_padding_region(packed: bytes, shape_yx: tuple[int, int],
                          rows=slice(None), columns=slice(None)) -> np.ndarray:
    """Read a rectangular region of a row-packed, big-bit-order stored-pixel mask."""
    height, width = shape_yx
    start, stop, step = columns.indices(width)
    if step != 1:
        raise ValueError("Padding regions require contiguous columns")
    data = np.frombuffer(packed, dtype=np.uint8).reshape(height, (width + 7) // 8)
    bits = np.unpackbits(data[rows, start // 8:(stop + 7) // 8], axis=1)
    return bits[:, start % 8:start % 8 + max(0, stop - start)].view(bool)


def prepare_inference_hu(
    hu_zyx: np.ndarray,
    padding_hu_ranges: Sequence[tuple[float, float] | None] = (),
    *,
    stored_padding_planes: Mapping[int, bytes] | None = None,
    invalid_code: str = "invalid-inference-hu",
) -> np.ndarray:
    """Validate and sanitize a calibrated KJI CT volume for external inference runtimes."""
    result = hu_zyx
    valid = False
    for k, plane in enumerate(hu_zyx):
        if np.isinf(plane).any():
            raise IsotomeValueError(invalid_code)
        missing = np.isnan(plane)
        padding = padding_hu_ranges[k] if padding_hu_ranges else None
        if stored_padding_planes and k in stored_padding_planes:
            missing |= unpack_padding_region(stored_padding_planes[k], plane.shape)
        elif padding is not None:
            missing |= (plane >= padding[0]) & (plane <= padding[1])
        valid |= not bool(missing.all())
        if missing.any():
            if result is hu_zyx:
                result = np.array(result)
            result[k][missing] = -1024
    if not valid:
        raise IsotomeValueError(invalid_code)
    return result
