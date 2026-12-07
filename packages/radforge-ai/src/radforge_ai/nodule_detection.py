"""Validate an external detector's patient-space results against the active CT."""
from itertools import product

from radforge_core.messages import message

import numpy as np

from radforge_ai.ct_inference import prepare_ct_inference_pixels as prepare_detection_pixels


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
