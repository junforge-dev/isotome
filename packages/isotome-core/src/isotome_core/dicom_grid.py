"""Geometry of a regular classic DICOM stack, including linearly tilted stacks."""
from dataclasses import dataclass
from itertools import permutations

import numpy as np


@dataclass(frozen=True)
class StandardizedAxisMapping:
    # DICOM's row direction follows increasing pixel column.
    row_direction: np.ndarray
    column_direction: np.ndarray
    slice_direction: np.ndarray
    patient_axes: tuple[int, int, int]
    canonical_signs: tuple[int, int, int]
    transpose_order: tuple[int, int, int]


def get_standardized_axis_mapping(orientation: np.ndarray) -> StandardizedAxisMapping | None:
    """Assign three distinct LPS axes, including oblique directions tied at 45 degrees."""
    iop = np.asarray(orientation, dtype=np.float64)
    if iop.shape != (6,) or not np.isfinite(iop).all():
        return None
    lengths = np.linalg.norm(iop.reshape(2, 3), axis=1)
    if np.any(lengths < 1e-6):
        return None
    row, column = iop.reshape(2, 3) / lengths[:, None]
    if abs(np.dot(row, column)) > 1e-3:
        return None
    normal = np.cross(row, column)
    normal /= np.linalg.norm(normal)
    vectors = (normal, column, row)
    # A one-to-one assignment preserves every voxel under transpose/flip.
    axes = max(permutations(range(3)), key=lambda p: sum(abs(v[a]) for v, a in zip(vectors, p)))
    order = tuple(axes.index(a) for a in (2, 1, 0))
    signs = tuple(1 if vectors[i][axes[i]] >= 0 else -1 for i in order)
    return StandardizedAxisMapping(row, column, normal, axes, signs, order)


def standardized_stack_affine(
    mapping: StandardizedAxisMapping,
    ordered_positions: np.ndarray,
    pixel_spacing: tuple[float, float],
    native_shape: tuple[int, int, int],
    single_slice_spacing: float,
) -> np.ndarray | None:
    """Map standardized KJI pixel centers to LPS. Positions follow increasing slice normal."""
    positions = np.asarray(ordered_positions, dtype=np.float64)
    if positions.shape != (native_shape[0], 3) or not positions.size or not np.isfinite(positions).all():
        return None
    if not np.isfinite(pixel_spacing).all() or min(pixel_spacing) <= 0 or min(native_shape) <= 0:
        return None
    if len(positions) == 1:
        if not np.isfinite(single_slice_spacing) or single_slice_spacing <= 0:
            return None
        step = mapping.slice_direction * single_slice_spacing
    else:
        step = (positions[-1] - positions[0]) / (len(positions) - 1)
        spacing = float(step @ mapping.slice_direction)
        if spacing <= 1e-3:
            return None
        predicted = positions[0] + np.arange(len(positions))[:, None] * step
        if np.max(np.linalg.norm(positions - predicted, axis=1)) > max(.1, .05 * spacing):
            return None
    native_axes = (step, mapping.column_direction * pixel_spacing[0],
                   mapping.row_direction * pixel_spacing[1])
    affine = np.eye(4)
    affine[:3, 3] = positions[0]
    for index, (axis, sign) in enumerate(zip(mapping.transpose_order, mapping.canonical_signs)):
        affine[:3, index] = native_axes[axis] * sign
        if sign < 0:
            affine[:3, 3] += native_axes[axis] * (native_shape[axis] - 1)
    return affine
