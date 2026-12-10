"""Stateless planar and curved sampling primitives with explicit geometry contracts."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Literal

import numpy as np

from isotome_core.cpr_geometry import sample_centerline
from isotome_core.cpr_reslicer import _centered_offsets, _check_budget
from isotome_core.errors import IsotomeValueError
from isotome_core.model.cpr import CprPath, CprSettings, readonly_array
from isotome_core.model.dicom_core import Vector3
from isotome_core.model.dicom_types import PixelSpacing
from isotome_core.render_cancellation import check_render_cancelled
from isotome_core.volume_sampling import sample_volume

_MAX_PLANE_PIXELS = 4096 * 4096
_PLANE_BLOCK_POINTS = 16384


def _validate_homogeneous_affine(matrix: np.ndarray, *, code: str) -> np.ndarray:
    affine = np.asarray(matrix, dtype=np.float64)
    if (
        affine.shape != (4, 4)
        or not np.isfinite(affine).all()
        or not np.allclose(affine[3], (0.0, 0.0, 0.0, 1.0), atol=1e-9, rtol=0.0)
    ):
        raise IsotomeValueError(code)
    singular = np.linalg.svd(affine[:3, :3], compute_uv=False)
    if singular[-1] <= 0 or singular[0] / singular[-1] > 1e8:
        raise IsotomeValueError(code)
    return affine


def kji_to_ijk_affine(affine_kji: np.ndarray) -> np.ndarray:
    """Convert a (slice, row, col) -> LPS affine into an (col, row, slice) -> LPS affine."""
    affine = _validate_homogeneous_affine(affine_kji, code="geometry.invalid_kji_affine")
    return affine[:, [2, 1, 0, 3]].copy()


def ijk_to_kji_affine(affine_ijk: np.ndarray) -> np.ndarray:
    """Convert a (col, row, slice) -> LPS affine into a (slice, row, col) -> LPS affine."""
    affine = _validate_homogeneous_affine(affine_ijk, code="geometry.invalid_ijk_affine")
    return affine[:, [2, 1, 0, 3]].copy()


def pixel_to_patient_point(
    pixel_to_patient: np.ndarray,
    col: float,
    row: float,
) -> Vector3:
    """Map continuous pixel-center (col, row) coordinates to patient LPS mm."""
    affine = _validate_homogeneous_affine(pixel_to_patient, code="geometry.invalid_plane_affine")
    point = affine @ np.array((float(col), float(row), 0.0, 1.0), dtype=np.float64)
    return (float(point[0]), float(point[1]), float(point[2]))


def patient_to_pixel_point(
    patient_to_pixel: np.ndarray,
    patient_lps: Vector3 | np.ndarray,
) -> tuple[float, float]:
    """Map patient LPS mm coordinates back to continuous pixel-center (col, row)."""
    affine = _validate_homogeneous_affine(patient_to_pixel, code="geometry.invalid_plane_affine")
    pt = np.asarray(patient_lps, dtype=np.float64)
    if pt.shape != (3,) or not np.isfinite(pt).all():
        raise IsotomeValueError("geometry.invalid_patient_point")
    pixel = affine @ np.array((float(pt[0]), float(pt[1]), float(pt[2]), 1.0), dtype=np.float64)
    return (float(pixel[0]), float(pixel[1]))


@dataclass(frozen=True, slots=True)
class PlanarGeometry:
    """2D planar or orthogonal CPR cross-section backed by a true 4x4 LPS affine."""

    width: int
    height: int
    pixel_to_patient: np.ndarray
    patient_to_pixel: np.ndarray
    spacing: PixelSpacing
    frame_of_reference_uid: str | None = None
    kind: Literal["planar"] = "planar"


@dataclass(frozen=True, slots=True)
class CurvedGeometry:
    """Unfolded curved CPR whose local center and basis vary column by column."""

    width: int
    height: int
    path_id: str
    path_revision: int
    centers: np.ndarray
    laterals: np.ndarray
    distances_mm: np.ndarray
    offsets_mm: np.ndarray
    frame_of_reference_uid: str | None = None
    pixel_to_patient: None = None
    patient_to_pixel: None = None
    kind: Literal["curved"] = "curved"


@dataclass(frozen=True, slots=True)
class UnreferencedGeometry:
    """Stack image lacking valid 3D patient LPS geometry; bound to its source frame."""

    width: int
    height: int
    source_frame_id: str
    spacing: PixelSpacing | None = None
    pixel_to_patient: None = None
    patient_to_pixel: None = None
    kind: Literal["unreferenced"] = "unreferenced"


GeometryResult = PlanarGeometry | CurvedGeometry | UnreferencedGeometry


@dataclass(frozen=True, slots=True)
class SampledPlane:
    """Typed output of stateless reslicing carrying pixels and its explicit geometry variant."""

    pixels: np.ndarray
    geometry: GeometryResult
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class PlanePose:
    """Stateless 2D plane sampling pose in patient LPS mm."""

    center_patient: Vector3
    row_direction_patient: Vector3
    col_direction_patient: Vector3
    normal_patient: Vector3
    width: int
    height: int
    spacing: PixelSpacing


@dataclass(frozen=True, slots=True)
class MipConfig:
    """Symmetric thick-slab projection configuration centered on the target plane."""

    mode: Literal["thin", "maximum", "minimum", "average", "sum"] = "thin"
    thickness_mm: float = 0.0
    max_samples: int | None = None


def _unit_vector(vector: Vector3 | np.ndarray, *, code: str) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise IsotomeValueError(code)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 1e-9:
        raise IsotomeValueError(code)
    return arr / norm


def _validate_volume_and_affine(volume_kji: np.ndarray, voxel_to_patient_kji: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    volume = np.asarray(volume_kji)
    if (
        volume.ndim != 3
        or any(dim <= 0 for dim in volume.shape)
        or volume.dtype.kind not in "fiu"
    ):
        raise IsotomeValueError("sampling.invalid_volume", shape=tuple(int(d) for d in volume.shape))
    affine_kji = _validate_homogeneous_affine(voxel_to_patient_kji, code="geometry.invalid_kji_affine")
    patient_to_kji = np.linalg.inv(affine_kji)
    if not np.isfinite(patient_to_kji).all():
        raise IsotomeValueError("geometry.invalid_kji_affine")
    return volume, patient_to_kji


def _slab_offsets_mm(
    patient_to_kji: np.ndarray,
    normal_unit: np.ndarray,
    mip: MipConfig | None,
) -> np.ndarray:
    if mip is None or mip.mode == "thin":
        return np.asarray([0.0], dtype=np.float64)
    thickness = float(mip.thickness_mm)
    if not np.isfinite(thickness) or thickness < 0.0 or thickness > 100.0:
        raise IsotomeValueError("sampling.invalid_thickness", thickness_mm=thickness)
    if thickness == 0.0:
        return np.asarray([0.0], dtype=np.float64)
    kji_step = patient_to_kji[:3, :3] @ normal_unit
    kji_norm = float(np.linalg.norm(kji_step))
    step_mm = max(1e-6, 1.0 / max(kji_norm, 1e-9))
    sample_count = max(1, int(np.ceil(thickness / step_mm)))
    if sample_count == 1:
        return np.asarray([0.0], dtype=np.float64)
    offsets = (np.arange(sample_count, dtype=np.float64) - (sample_count - 1) / 2.0) * step_mm
    if mip.max_samples is not None:
        cap = max(1, int(mip.max_samples))
        if offsets.size > cap:
            if cap == 1:
                return np.asarray([0.0], dtype=np.float64)
            offsets = np.linspace(float(offsets[0]), float(offsets[-1]), num=cap, dtype=np.float64)
    return offsets


def _sample_nearest(
    volume: np.ndarray,
    k_coords: np.ndarray,
    j_coords: np.ndarray,
    i_coords: np.ndarray,
) -> np.ndarray:
    finite = np.isfinite(k_coords) & np.isfinite(j_coords) & np.isfinite(i_coords)
    k_clean = np.where(finite, k_coords, 0.0)
    j_clean = np.where(finite, j_coords, 0.0)
    i_clean = np.where(finite, i_coords, 0.0)
    k_max, j_max, i_max = (dim - 1 for dim in volume.shape)
    eps = 1e-6
    valid = (
        finite
        & (k_clean >= -eps) & (k_clean <= k_max + eps)
        & (j_clean >= -eps) & (j_clean <= j_max + eps)
        & (i_clean >= -eps) & (i_clean <= i_max + eps)
    )
    k_idx = np.clip(np.floor(k_clean + 0.5), 0, k_max).astype(np.intp)
    j_idx = np.clip(np.floor(j_clean + 0.5), 0, j_max).astype(np.intp)
    i_idx = np.clip(np.floor(i_clean + 0.5), 0, i_max).astype(np.intp)
    sampled = volume[k_idx, j_idx, i_idx].astype(np.float32, copy=False)
    valid = valid & np.isfinite(sampled)
    out = np.full(sampled.shape, np.nan, dtype=np.float32)
    out[valid] = sampled[valid]
    return out


def _aggregate_step(
    accumulator: np.ndarray | None,
    sample: np.ndarray,
    mode: Literal["thin", "maximum", "minimum", "average", "sum"],
    valid_count: np.ndarray | None,
    ignore_invalid: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    if accumulator is None:
        acc = sample.astype(np.float64, copy=True)
        counts = np.isfinite(acc).astype(np.int32) if ignore_invalid else None
        if ignore_invalid and mode in ("average", "sum"):
            acc = np.where(np.isfinite(acc), acc, 0.0)
        return acc, counts

    if ignore_invalid and valid_count is not None:
        valid = np.isfinite(sample)
        valid_count += valid
        if mode == "minimum":
            np.fmin(accumulator, sample, out=accumulator)
        elif mode in ("average", "sum"):
            accumulator += np.where(valid, sample, 0.0)
        else:
            np.fmax(accumulator, sample, out=accumulator)
        return accumulator, valid_count

    if mode == "minimum":
        np.minimum(accumulator, sample, out=accumulator)
    elif mode in ("average", "sum"):
        accumulator += sample
    else:
        np.maximum(accumulator, sample, out=accumulator)
    return accumulator, valid_count


def reslice_plane(
    volume_kji: np.ndarray,
    voxel_to_patient_kji: np.ndarray,
    pose: PlanePose,
    mip: MipConfig | None = None,
    *,
    interpolation_order: int = 1,
    boundary_mode: Literal["constant", "nearest"] = "constant",
    boundary_cval: float = np.nan,
    ignore_invalid: bool = False,
    renormalize_missing: bool = True,
    frame_of_reference_uid: str | None = None,
    unit: str | None = None,
) -> SampledPlane:
    """Sample in bounded blocks. Nearest half-voxel ties select the higher index.

    A finite constant fills each exterior sample before slab projection. Missing
    source voxels remain distinct from exterior. Linear interpolation can either
    renormalize finite neighbors or propagate missing values. `ignore_invalid`
    controls only the subsequent slab reduction.
    """
    volume, patient_to_kji = _validate_volume_and_affine(volume_kji, voxel_to_patient_kji)
    if (
        type(pose.width) is not int or type(pose.height) is not int
        or pose.width <= 0 or pose.height <= 0
        or pose.width * pose.height > _MAX_PLANE_PIXELS
    ):
        raise IsotomeValueError("sampling.invalid_shape", width=pose.width, height=pose.height)
    row_spacing = float(pose.spacing.row)
    col_spacing = float(pose.spacing.column)
    if (
        not np.isfinite(row_spacing) or not np.isfinite(col_spacing)
        or row_spacing <= 0 or col_spacing <= 0
    ):
        raise IsotomeValueError("sampling.invalid_spacing", row=row_spacing, column=col_spacing)
    if interpolation_order not in (0, 1):
        raise IsotomeValueError("sampling.invalid_interpolation_order", order=interpolation_order)
    if boundary_mode not in ("constant", "nearest"):
        raise IsotomeValueError("sampling.invalid_boundary_mode", boundary_mode=boundary_mode)

    center = np.asarray(pose.center_patient, dtype=np.float64)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise IsotomeValueError("geometry.invalid_patient_point")
    row_dir = _unit_vector(pose.row_direction_patient, code="sampling.invalid_basis")
    col_dir = _unit_vector(pose.col_direction_patient, code="sampling.invalid_basis")
    normal_dir = _unit_vector(pose.normal_patient, code="sampling.invalid_basis")

    # Build canonical pixel-center -> patient LPS 4x4 affine where (col, row, 0, 1) -> LPS mm
    origin_00 = (
        center
        - ((pose.width - 1) / 2.0) * col_spacing * col_dir
        - ((pose.height - 1) / 2.0) * row_spacing * row_dir
    )
    pixel_to_patient = np.eye(4, dtype=np.float64)
    pixel_to_patient[:3, 0] = col_dir * col_spacing
    pixel_to_patient[:3, 1] = row_dir * row_spacing
    pixel_to_patient[:3, 2] = normal_dir
    pixel_to_patient[:3, 3] = origin_00
    singular = np.linalg.svd(pixel_to_patient[:3, :3], compute_uv=False)
    if singular[-1] <= 0 or singular[0] / singular[-1] > 1e8:
        raise IsotomeValueError("sampling.degenerate_plane_basis")
    patient_to_pixel = np.linalg.inv(pixel_to_patient)

    lin = patient_to_kji[:3, :3]
    center_kji = lin @ center + patient_to_kji[:3, 3]
    row_step = lin @ row_dir
    col_step = lin @ col_dir
    normal_step = lin @ normal_dir
    limits = (np.asarray(volume.shape, dtype=np.float64) - 1)[:, None]
    slab_offsets = _slab_offsets_mm(patient_to_kji, normal_dir, mip)
    mode = "thin" if mip is None else mip.mode

    def sample_offset(base: np.ndarray, offset: float) -> np.ndarray:
        coords = base + normal_step[:, None] * offset
        if boundary_mode == "nearest":
            np.clip(coords, 0.0, limits, out=coords)
        if interpolation_order == 0:
            sample = _sample_nearest(volume, *coords)
        else:
            sample = sample_volume(volume, *coords, renormalize_missing=renormalize_missing)
        if boundary_mode == "constant" and np.isfinite(boundary_cval):
            outside = np.any((coords < -1e-6) | (coords > limits + 1e-6), axis=0)
            sample[outside] = boundary_cval
        return sample

    pixels = np.empty((pose.height, pose.width), dtype=np.float32)
    flat = pixels.reshape(-1)
    for start in range(0, flat.size, _PLANE_BLOCK_POINTS):
        check_render_cancelled()
        block = flat[start:start + _PLANE_BLOCK_POINTS]
        row, col = np.divmod(np.arange(start, start + block.size), pose.width)
        row_mm = (row - (pose.height - 1) / 2.0) * row_spacing
        col_mm = (col - (pose.width - 1) / 2.0) * col_spacing
        base = center_kji[:, None] + col_step[:, None] * col_mm + row_step[:, None] * row_mm
        if slab_offsets.size == 1:
            block[:] = sample_offset(base, slab_offsets[0])
            continue
        accumulator = valid_count = None
        for offset in slab_offsets:
            accumulator, valid_count = _aggregate_step(
                accumulator, sample_offset(base, offset), mode, valid_count, ignore_invalid
            )
        if mode == "average":
            if valid_count is None:
                accumulator /= slab_offsets.size
            else:
                np.divide(accumulator, valid_count, out=accumulator, where=valid_count > 0)
        if valid_count is not None:
            accumulator[valid_count == 0] = np.nan
        block[:] = accumulator

    geometry = PlanarGeometry(
        width=pose.width,
        height=pose.height,
        pixel_to_patient=readonly_array(pixel_to_patient),
        patient_to_pixel=readonly_array(patient_to_pixel),
        spacing=PixelSpacing(row=row_spacing, column=col_spacing),
        frame_of_reference_uid=frame_of_reference_uid,
    )
    return SampledPlane(pixels=readonly_array(pixels), geometry=geometry, unit=unit)


def build_cpr_grid(
    control_points_lps: tuple[Vector3, ...] | np.ndarray,
    *,
    path_id: str = "cpr-path",
    path_revision: int = 1,
    step_mm: float = 0.5,
    width_mm: float = 40.0,
    angle_radians: float = 0.0,
):
    """Sample a parallel-transported CPR grid along a 3D patient LPS path."""
    points_arr = np.asarray(control_points_lps, dtype=np.float64)
    if (
        points_arr.ndim != 2
        or points_arr.shape[1] != 3
        or not 2 <= len(points_arr) <= 4096
        or not np.isfinite(points_arr).all()
    ):
        raise IsotomeValueError("cpr.invalid_path")
    diffs = np.linalg.norm(np.diff(points_arr, axis=0), axis=1)
    if np.any(diffs < 1e-4):
        raise IsotomeValueError("cpr.degenerate_path")
    points_tuple = tuple(tuple(float(v) for v in p) for p in points_arr)
    path = CprPath(path_id=path_id, name=path_id, control_points=points_tuple, revision=path_revision)
    settings = CprSettings(step_mm=step_mm, width_mm=width_mm, angle_radians=angle_radians)
    line = sample_centerline(path, settings)
    offsets = _centered_offsets(settings.width_mm, settings.step_mm)
    return line, offsets


def reslice_cpr(
    volume_kji: np.ndarray,
    voxel_to_patient_kji: np.ndarray,
    control_points_lps: tuple[Vector3, ...] | np.ndarray,
    *,
    path_id: str,
    path_revision: int = 1,
    step_mm: float = 0.5,
    width_mm: float = 40.0,
    angle_radians: float = 0.0,
    projection: Literal["thin", "mean", "mip"] = "thin",
    thickness_mm: float = 0.0,
    section_column: int | None = None,
    frame_of_reference_uid: str | None = None,
    unit: str | None = None,
    block_points: int = 16384,
) -> SampledPlane:
    """Statelessly sample either an unfolded CurvedGeometry CPR or an orthogonal PlanarGeometry cross-section."""
    check_render_cancelled()
    volume, patient_to_kji = _validate_volume_and_affine(volume_kji, voxel_to_patient_kji)
    points_tuple = tuple(tuple(float(v) for v in p) for p in np.asarray(control_points_lps, dtype=np.float64))
    path = CprPath(path_id=path_id, name=path_id, control_points=points_tuple, revision=path_revision)
    settings = CprSettings(
        step_mm=step_mm,
        width_mm=width_mm,
        angle_radians=angle_radians,
        projection=projection,
        thickness_mm=thickness_mm,
    )
    line = sample_centerline(path, settings)
    offsets = _centered_offsets(settings.width_mm, settings.step_mm)

    if section_column is not None:
        if (
            isinstance(section_column, bool)
            or not isinstance(section_column, Integral)
            or not 0 <= section_column < len(line.distances_mm)
        ):
            raise IsotomeValueError("cpr.invalid_section_column", column=section_column)
        col_idx = int(section_column)
        size = len(offsets)
        _check_budget(size, size, 1)
        step = float(offsets[1] - offsets[0]) if size > 1 else settings.step_mm
        pose = PlanePose(
            center_patient=tuple(float(v) for v in line.points_patient[col_idx]),
            row_direction_patient=tuple(float(v) for v in line.binormals_patient[col_idx]),
            col_direction_patient=tuple(float(v) for v in line.laterals_patient[col_idx]),
            normal_patient=tuple(float(v) for v in line.tangents_patient[col_idx]),
            width=size,
            height=size,
            spacing=PixelSpacing(row=step, column=step),
        )
        return reslice_plane(
            volume,
            voxel_to_patient_kji,
            pose,
            mip=None,
            interpolation_order=1,
            frame_of_reference_uid=frame_of_reference_uid,
            unit=unit,
        )

    affine_kji = _validate_homogeneous_affine(voxel_to_patient_kji, code="geometry.invalid_kji_affine")
    singular = np.linalg.svd(affine_kji[:3, :3], compute_uv=False)
    source_step = float(singular[-1])
    slab_count = 1
    if settings.projection != "thin" and settings.thickness_mm > 0:
        slab_step = min(settings.step_mm, source_step)
        slab_count = 2 * int(np.ceil(settings.thickness_mm / (2 * slab_step))) + 1
    rows, columns = len(offsets), len(line.distances_mm)
    _check_budget(rows, columns, slab_count)
    slabs = (
        np.linspace(-settings.thickness_mm / 2, settings.thickness_mm / 2, slab_count)
        if slab_count > 1
        else np.array([0.0], dtype=np.float64)
    )
    output = np.empty(rows * columns, dtype=np.float32)
    for start in range(0, output.size, block_points):
        check_render_cancelled()
        stop = min(output.size, start + block_points)
        row_idx, col_idx = np.divmod(np.arange(start, stop), columns)
        pts = line.points_patient[col_idx] + offsets[row_idx, None] * line.laterals_patient[col_idx]
        count = np.zeros(len(pts), dtype=np.int32)
        agg = np.full(len(pts), -np.inf, dtype=np.float64) if settings.projection == "mip" else np.zeros(len(pts), dtype=np.float64)
        for slab_off in slabs:
            check_render_cancelled()
            coords = (pts + slab_off * line.binormals_patient[col_idx]) @ patient_to_kji[:3, :3].T + patient_to_kji[:3, 3]
            sampled = sample_volume(volume, *coords.T)
            valid = np.isfinite(sampled)
            count += valid
            if settings.projection == "mip":
                agg[valid] = np.maximum(agg[valid], sampled[valid])
            else:
                agg[valid] += sampled[valid]
        if settings.projection == "mean":
            np.divide(agg, count, out=agg, where=count > 0)
        agg[count == 0] = np.nan
        output[start:stop] = agg.astype(np.float32)

    geometry = CurvedGeometry(
        width=columns,
        height=rows,
        path_id=line.path_id,
        path_revision=line.path_revision,
        centers=readonly_array(line.points_patient.astype(np.float64)),
        laterals=readonly_array(line.laterals_patient.astype(np.float64)),
        distances_mm=readonly_array(line.distances_mm.astype(np.float64)),
        offsets_mm=readonly_array(offsets.astype(np.float64)),
        frame_of_reference_uid=frame_of_reference_uid,
    )
    return SampledPlane(pixels=readonly_array(output.reshape(rows, columns)), geometry=geometry, unit=unit)
