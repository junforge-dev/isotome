"""Reconstruct parallel PET source planes at uniformly spaced physical centers."""
from dataclasses import dataclass

import numpy as np

from isotome_core.messages import message
from isotome_core.render_cancellation import check_render_cancelled


@dataclass(frozen=True)
class PetGridPlan:
    order: np.ndarray
    origin_patient: tuple[float, float, float]
    slice_spacing: float
    source_distances_mm: np.ndarray
    target_distances_mm: np.ndarray
    requires_resampling: bool


# Far below DICOM position precision; recognize coincident oblique planes after projection.
_COINCIDENT_MM = 1e-8


def plan_pet_grid(orientation, positions) -> PetGridPlan:
    """Plan a grid with the same first/last centers and slice count as the input.

    The caller verifies each frame uses the same orientation, in-plane sampling,
    matrix and frame of reference. Disallow gaps, lateral shifts and progressive
    longitudinal drift. Only bounded jitter in the normal direction is corrected.
    """
    orientation = np.asarray(orientation, dtype=np.float64)
    if orientation.shape != (6,) or not np.isfinite(orientation).all():
        raise ValueError(message('text.0229'))
    directions = orientation.reshape(2, 3)
    if not np.allclose(directions @ directions.T, np.eye(2), atol=1e-4, rtol=0):
        raise ValueError(message('text.0229'))
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError(message('text.0230'))
    if len(positions) < 2:
        raise ValueError(message('text.0227'))
    normal = np.cross(*directions)
    normal /= np.linalg.norm(normal)
    order = np.argsort(positions @ normal, kind='stable')
    origin = positions[order[0]]
    offsets = positions[order] - origin
    source = offsets @ normal
    steps = np.diff(source)
    spacing = float(source[-1] / (len(source) - 1))
    target = np.linspace(0, source[-1], len(source))
    error = np.abs(source - target)
    lateral = offsets - np.outer(source, normal)
    if (np.any(steps <= 1e-6) or np.max(np.abs(steps - spacing)) > .05 * spacing + _COINCIDENT_MM
            or np.max(error) > .05 * spacing + _COINCIDENT_MM
            or np.max(np.linalg.norm(lateral, axis=1)) > 1e-3 + spacing * 1e-3):
        raise ValueError(message('text.0231'))
    return PetGridPlan(order, tuple(map(float, origin)), spacing, source, target,
                       bool(np.any(error > _COINCIDENT_MM)))


def resample_pet_planes(sorted_pixels, plan: PetGridPlan) -> np.ndarray:
    """Interpolate physical scalar values (after per-frame calibration) along IPP.

    Padding is represented by NaN. Both contributors must be valid except at an
    acquired plane center, where its value is copied directly. No extrapolation.
    """
    pixels = np.asarray(sorted_pixels)
    if pixels.ndim != 3 or len(pixels) != len(plan.order):
        raise ValueError('PET pixel volume and slice positions do not match')
    if not np.issubdtype(pixels.dtype, np.floating):
        pixels = pixels.astype(np.float32)
    if not plan.requires_resampling:
        return pixels
    result = np.empty_like(pixels)
    source = plan.source_distances_mm
    for index, target in enumerate(plan.target_distances_mm):
        check_render_cancelled()
        high = int(np.searchsorted(source, target))
        low = max(high - 1, 0)
        if abs(source[high] - target) <= _COINCIDENT_MM:
            result[index] = pixels[high]
        elif abs(target - source[low]) <= _COINCIDENT_MM:
            result[index] = pixels[low]
        else:
            weight = (target - source[low]) / (source[high] - source[low])
            result[index] = pixels[low] * float(1 - weight) + pixels[high] * float(weight)
    return result
