"""Validate an external detector's patient-space results against the active CT."""
from itertools import product
import math
import re
from typing import Any, Sequence

from radforge_core.errors import RadForgeValueError
from radforge_core.messages import message

import numpy as np

from radforge_ai.ct_inference import prepare_ct_inference_pixels as prepare_detection_pixels

NODULE_BUNDLE_VERSION = "0.6.10"
NODULE_SCORE_THRESHOLD = 0.02
NODULE_NMS_THRESHOLD = 0.22
NODULE_SLIDING_WINDOW_OVERLAP = 0.25
NODULE_MAX_CANDIDATES = 300
NODULE_FINEST_SPACING_MM = 0.703125
_NODULE_SELF_TEST_CENTER = np.array([45, 22, 43], dtype=np.float64)


def _numbers(value, shape):
    values = np.asarray(value)
    if values.shape != shape or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(message("analysis.invalidNumber"))
    return values.astype(float)


def validate_candidates(result, voxel_to_patient, shape):
    """Return candidates sorted by score, verifying the original (k,j,i) grid."""
    if (not isinstance(result, dict) or result.get("protocol") != 1
            or result.get("model") != "lung_nodule_ct_detection"
            or result.get("coordinate_system") != "LPS" or result.get("units") != "mm"
            or not isinstance(result.get("candidates"), list) or len(result["candidates"]) > 300):
        raise ValueError(message("analysis.invalidDetection"))
    matrix = _numbers(voxel_to_patient, (4, 4))
    size = _numbers(shape, (3,))
    if np.any(size < 1) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError(message("analysis.sourceGeometry"))
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError(message("analysis.sourceGeometry")) from exc

    validated = []
    for item in result["candidates"]:
        if not isinstance(item, dict):
            raise ValueError(message("analysis.invalidCandidate"))
        score = float(_numbers(item.get("score"), ()))
        bounds = _numbers(item.get("box_lps_mm"), (6,))
        center = _numbers(item.get("center_lps_mm"), (3,))
        low, high = bounds[:3], bounds[3:]
        if (not 0 <= score <= 1 or np.any(high <= low)
                or not np.allclose(center, (low + high) / 2, atol=1e-4, rtol=0)):
            raise ValueError(message("analysis.candidateScore"))
        # The LPS enclosing box of an oblique detection can extend beyond
        # the CT. Check its actual oriented corners, when supplied.
        points = _numbers(item.get("corners_lps_mm", list(product(*zip(low, high)))), (8, 3))
        # The viewer joins vertices differing by one binary index bit.
        edges = points[[4, 2, 1]] - points[0]
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= 0):
            raise ValueError(message("analysis.degenerateBox"))
        axes = edges / lengths[:, None]
        expected = points[0] + np.array(list(product((0, 1), repeat=3))) @ edges
        voxels = points @ inverse[:3, :3].T + inverse[:3, 3]
        if (not np.allclose(points, expected, atol=1e-4, rtol=0)
                or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-4, rtol=0)
                or not np.allclose(points.min(axis=0), low, atol=1e-4, rtol=0)
                or not np.allclose(points.max(axis=0), high, atol=1e-4, rtol=0)
                or np.any(voxels < -0.5001) or np.any(voxels > size - 0.4999)):
            raise ValueError(message("analysis.candidateGrid"))
        validated.append(dict(box_lps_mm=bounds.tolist(), center_lps_mm=center.tolist(),
                              corners_lps_mm=points.tolist(), score=score))
    return sorted(validated, key=lambda item: item["score"], reverse=True)


def check_nodule_volume_limits(
    shape_zyx: tuple[int, ...], ijk_to_lps: np.ndarray, *, max_voxels: int
) -> None:
    """Validate raw voxel count and 0.703125 mm resampled allocation budget."""
    if len(shape_zyx) != 3 or min(shape_zyx) < 1 or math.prod(shape_zyx) > max_voxels:
        raise RadForgeValueError("nodule-volume-limit")
    affine = np.asarray(ijk_to_lps, dtype=np.float64)
    extent = (np.array(shape_zyx[::-1]) - 1) * np.linalg.norm(affine[:3, :3], axis=0)
    if (
        not np.isfinite(extent).all()
        or math.prod(math.ceil(x / NODULE_FINEST_SPACING_MM) + 2 for x in extent) > max_voxels
    ):
        raise RadForgeValueError("nodule-volume-limit")


def project_ijk_boxes_to_lps(
    boxes: Any,
    shape_zyx: tuple[int, int, int],
    ijk_to_lps: np.ndarray,
    *,
    max_candidates: int = NODULE_MAX_CANDIDATES,
) -> list[dict[str, Any]]:
    """Validate 7-element IJK box rows, clip to [-0.5, size-0.5], project corners to LPS."""
    if not isinstance(boxes, list) or len(boxes) > max_candidates:
        raise RadForgeValueError("nodule-invalid-result")
    affine = np.asarray(ijk_to_lps, dtype=np.float64)
    size = np.array(shape_zyx[::-1], dtype=np.float64)
    result: list[dict[str, Any]] = []
    for row in boxes:
        if (
            not isinstance(row, list)
            or len(row) != 7
            or any(type(x) not in (float, int) or abs(x) > 1e12 or not math.isfinite(x) for x in row)
        ):
            raise RadForgeValueError("nodule-invalid-result")
        if not 0 <= row[6] <= 1 or np.any(np.less(row[3:6], row[:3])):
            raise RadForgeValueError("nodule-invalid-result")
        lo = np.maximum(row[:3], -0.5)
        hi = np.minimum(row[3:6], size - 0.5)
        if np.any(hi <= lo):
            continue
        points = np.array(list(product(*zip(lo, hi)))) @ affine[:3, :3].T + affine[:3, 3]
        result.append(
            {
                "score": float(row[6]),
                "corners_lps_mm": points.tolist(),
                "center_lps_mm": points.mean(axis=0).tolist(),
                "box_lps_mm": np.r_[points.min(axis=0), points.max(axis=0)].tolist(),
            }
        )
    return sorted(result, key=lambda item: item["score"], reverse=True)


def validate_nodule_worker_metadata(
    doc: Any, *, run_id: str, requested_device: str
) -> dict[str, Any]:
    """Validate the subprocess result.json envelope before projecting boxes."""
    patch = doc.get("infer_patch_size_voxels") if isinstance(doc, dict) else None
    if (
        not isinstance(doc, dict)
        or not isinstance(patch, list)
        or len(patch) != 3
        or any(
            type(n) is not int or n <= 0 or n > limit or n % step
            for n, limit, step in zip(patch, (192, 192, 96), (16, 16, 8))
        )
        or doc.get("run_id") != run_id
        or doc.get("device") not in ("cpu", "cuda")
        or (requested_device != "auto" and doc["device"] != requested_device)
        or type(doc.get("sliding_window")) is not bool
        or any(
            not isinstance(doc.get(k), str)
            or not re.fullmatch(r"[0-9][0-9a-zA-Z._+\-]{0,63}", doc[k])
            for k in ("torch_version", "monai_version")
        )
    ):
        raise RadForgeValueError("nodule-invalid-result")
    return doc


def build_nodule_self_test_phantom() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (hu_zyx, ijk_to_lps, expected_center_lps) for the off-center lung sphere phantom."""
    k, j, i = np.ogrid[:65, :65, :65]
    center = _NODULE_SELF_TEST_CENTER.copy()
    sphere = (i - center[0]) ** 2 + (j - center[1]) ** 2 + (k - center[2]) ** 2 < 36
    hu_zyx = np.where(sphere, np.float32(50), np.float32(-850))
    return hu_zyx, np.eye(4), center


def verify_nodule_self_test_candidates(
    candidates: Sequence[dict[str, Any]], expected_center: np.ndarray
) -> None:
    """Require a localized detection above score > 0.2 within 2 mm of phantom center."""
    best = next(iter(candidates), None)
    if (
        best is None
        or float(best["score"]) <= 0.2
        or float(np.linalg.norm(np.asarray(best["center_lps_mm"]) - expected_center)) >= 2.0
    ):
        raise RadForgeValueError("nodule-self-test-failed")
