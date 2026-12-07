"""Prepare calibrated CT for local inference without changing quantitative source pixels."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from radforge_core.errors import RadForgeValueError


def prepare_inference_hu(
    hu_zyx: np.ndarray,
    padding_hu_ranges: Sequence[tuple[float, float] | None] = (),
    *,
    invalid_code: str = "invalid-inference-hu",
) -> np.ndarray:
    """Validate and sanitize a calibrated KJI CT volume for external inference runtimes."""
    result = hu_zyx
    valid = False
    for k, plane in enumerate(hu_zyx):
        if np.isinf(plane).any():
            raise RadForgeValueError(invalid_code)
        missing = np.isnan(plane)
        padding = padding_hu_ranges[k] if padding_hu_ranges else None
        if padding is not None:
            missing |= (plane >= padding[0]) & (plane <= padding[1])
        valid |= not bool(missing.all())
        if missing.any():
            if result is hu_zyx:
                result = np.array(result)
            result[k][missing] = -1024
    if not valid:
        raise RadForgeValueError(invalid_code)
    return result
