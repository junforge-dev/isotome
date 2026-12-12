"""Prepare and validate native-grid, segment-based CT radiomics."""
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

from isotome_core.errors import IsotomeValueError
from isotome_core.messages import message

import numpy as np

from isotome_ai.local_segmentation import same_grid
from isotome_ai.ct_pixels import unpack_padding_region
from isotome_core.utils import csv_cell as cell
from isotome_core.nrrd_exchange import write_nrrd
from isotome_core.utils import MAX_MASK_VOXELS, atomic_write
from isotome_ai.radiomics_bridge import FEATURES, PRESET, SETTINGS


LIMITATIONS = (
    "Native-grid texture uses a distance of one voxel. Physical neighbor distances depend "
    "on acquisition spacing. Features depend on reconstruction and segmentation. Mesh "
    "volume and voxel-count volume use different boundary definitions."
)


def mask_digest(mask):
    return sha256(np.packbits(mask)).hexdigest()


def mask_on_ct_grid(volume, record, *, modality, phase):
    """Validate source identity and geometry before sampling a selected mask."""
    if modality != "CT" or volume.pixel_value_meta.unit.upper() != "HU":
        raise ValueError(message("analysis.huRequired"))
    if (record.get("kind") != "segmentation" or not record.get("id")
            or record.get("series") != volume.series_uid or record.get("phase") != phase):
        raise ValueError(message("analysis.selectSavedMask"))
    auto_source = record.get("automatic_segmentation", {}).get("source_fingerprint")
    if auto_source and auto_source != volume.fingerprint:
        raise ValueError(message("analysis.differentSource"))

    pixels = volume.modality_pixels
    affine = volume.geometry.voxel_to_patient
    basis = affine[:3, :3]
    spacing = np.linalg.norm(basis, axis=0)
    mask = np.asarray(record.get("mask"))
    offset = np.asarray(record.get("mask_offset"))
    if (pixels.ndim != 3 or not np.isfinite(affine).all() or np.any(spacing <= 0)
            or not np.allclose((basis / spacing).T @ (basis / spacing), np.eye(3), atol=1e-5, rtol=0)
            or not same_grid(pixels.shape, np.asarray(record.get("mask_affine")), pixels.shape, affine)
            or mask.dtype != bool or mask.ndim != 3 or not all(mask.shape)
            or math.prod(n + 2 for n in mask.shape) > MAX_MASK_VOXELS
            or offset.shape != (3,) or offset.dtype.kind not in "iu"
            or any(a < 0 or int(a) + b > n for a, b, n in zip(offset, mask.shape, pixels.shape))):
        raise ValueError(message("analysis.maskGrid"))
    crop = pixels[tuple(slice(int(a), int(a) + n) for a, n in zip(offset, mask.shape))]
    return crop, mask, offset, spacing


def foreground_counts(mask):
    """Number of occupied source slices, rows and columns in native grid order."""
    return [int(np.count_nonzero(mask.any(axis=axes))) for axes in ((1, 2), (0, 2), (0, 1))]


def validate_foreground(crop, mask):
    if min(foreground_counts(mask)) < 2:
        raise ValueError(message("analysis.maskExtent"))
    # Reduction over the selected voxels avoids a full copy in the GUI.
    bounds = np.iinfo(crop.dtype) if np.issubdtype(crop.dtype, np.integer) else np.finfo(crop.dtype)
    lower = np.min(crop, where=mask, initial=bounds.max)
    upper = np.max(crop, where=mask, initial=bounds.min)
    if not np.isfinite([lower, upper]).all():
        raise ValueError(message("analysis.invalidSamples"))
    # PyRadiomics allocates a dense square GLCM indexed by the full bin range.
    bin_width = SETTINGS["binWidth"]
    if math.floor(float(upper) / bin_width) - math.floor(float(lower) / bin_width) >= 512:
        raise ValueError(message("analysis.binLimit"))


def prepare_inputs(folder, volume, record, *, modality, phase=None, cancelled=lambda: False):
    """Write one explicitly selected segmentation and its matching CT HU samples."""
    folder = Path(folder)
    if cancelled():
        raise InterruptedError()
    crop, mask, offset, spacing = mask_on_ct_grid(volume, record, modality=modality, phase=phase)
    validate_foreground(crop, mask)
    affine = volume.geometry.voxel_to_patient
    # Always include background, even for a filled cuboid touching the source edge.
    # Only foreground HU contribute to Original-image segment features.
    image = np.zeros(tuple(n + 2 for n in mask.shape), dtype=crop.dtype)
    np.copyto(image[1:-1, 1:-1, 1:-1], crop, where=mask)
    binary = np.pad(mask.astype(np.uint8), 1)
    cropped_affine = affine.copy()
    cropped_affine[:3, 3] = (affine @ [*(offset.astype(int) - 1), 1])[:3]
    write_nrrd(folder / "source.nrrd", image, cropped_affine, cancelled=cancelled)
    write_nrrd(folder / "mask.nrrd", binary, cropped_affine, cancelled=cancelled)
    source = {
        "run_id": uuid4().hex, "series_uid": volume.series_uid, "phase": phase,
        "source_fingerprint": volume.fingerprint, "segmentation_id": str(record["id"]),
        "segmentation_name": str(record.get("name", "")), "voxel_count": int(np.count_nonzero(mask)),
        "mask_offset_kji": offset.tolist(), "mask_shape_kji": list(mask.shape),
        "mask_sha256": mask_digest(mask),
        "spacing_kji_mm": spacing.tolist(), "voxel_to_lps_mm": affine.tolist(),
    }
    atomic_write(folder / "request.json", json.dumps({
        "protocol": 1, "preset": PRESET, "run_id": source["run_id"],
    }).encode("utf-8"))
    return source


def read_result(folder, provenance):
    data = json.loads((Path(folder) / "result.json").read_text(encoding="utf-8"))
    units = {f"original_{group}_{name}": unit for group, features in FEATURES.items()
             for name, unit in features.items()}
    values = data.get("features")
    if (data.get("protocol") != 1 or data.get("preset") != PRESET or data.get("engine") != "PyRadiomics"
            or data.get("run_id") != provenance["run_id"] or not isinstance(values, dict)
            or set(values) != set(units)
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in values.values())
            or not all(isinstance(data.get(k), str) and data[k]
                       for k in ("version", "simpleitk_version", "numpy_version", "completed_at"))):
        raise ValueError(message("analysis.invalidFeatures"))
    return {
        **data, "source": provenance, "settings": {**SETTINGS, "imageType": "Original"},
        "limitations": LIMITATIONS,
        "features": [{"name": name, "value": values[name], "unit": unit} for name, unit in units.items()],
    }


def export_csv(path, result):
    """Write each numeric feature with its source, ROI, engine and preset."""
    context = {k: result[k] for k in ("engine", "version", "simpleitk_version", "numpy_version",
                                      "preset", "completed_at", "limitations")}
    context.update(result["source"])
    context["settings"] = result["settings"]
    context = {k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else cell(v)
               for k, v in context.items()}
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=["name", "value", "unit", *context])
    writer.writeheader()
    for feature in result["features"]:
        writer.writerow({**feature, **context})
    atomic_write(Path(path), output.getvalue().encode("utf-8-sig"))


RADIOMICS_SELF_TEST_SHAPE = (3, 3, 4)
RADIOMICS_SELF_TEST_EXPECTED: dict[str, float] = {
    "VoxelVolume": 50.4,
    "Mean": -12.5,
    "Variance": 156.25,
    "Entropy": 1.0,
    "Contrast": 9 / 13,
}


def build_radiomics_self_test_phantom() -> tuple[np.ndarray, np.ndarray]:
    """Return (hu_zyx, ijk_to_lps) for the 4-plane alternating HU GLCM self-test cube."""
    pixels = np.broadcast_to(np.array([-25, 0, -25, 0], np.float32), RADIOMICS_SELF_TEST_SHAPE)
    affine = np.diag([0.8, 0.7, 2.5, 1.0])
    return pixels, affine


def verify_radiomics_self_test(feature_values: dict[str, float], *, rel_tol: float = 1e-6) -> None:
    """Verify exact self-test feature invariants; raise IsotomeValueError on drift."""
    for name, expected in RADIOMICS_SELF_TEST_EXPECTED.items():
        actual = feature_values.get(name)
        if actual is None or not math.isclose(float(actual), expected, rel_tol=rel_tol):
            raise IsotomeValueError("radiomics-self-test-failed")


def prepare_radiomics_crop(
    hu_zyx: np.ndarray,
    roi_zyx: np.ndarray,
    offset_zyx: tuple[int, int, int],
    ijk_to_lps: np.ndarray,
    *,
    padding_hu_ranges: Sequence[tuple[float, float] | None] = (),
    stored_padding_planes: Mapping[int, bytes] | None = None,
    max_voxels: int = MAX_MASK_VOXELS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, int]:
    """Build 1-voxel-padded CT and mask crops with finite HU, padding, and 25-HU bin guards."""
    roi = np.asarray(roi_zyx, dtype=bool)
    padded_shape = tuple(n + 2 for n in roi.shape)
    if min(roi.shape) < 2:
        raise IsotomeValueError("radiomics-requires-3d-mask")
    if math.prod(padded_shape) > max_voxels:
        raise IsotomeValueError("radiomics-crop-limit")

    region = tuple(slice(start, start + n) for start, n in zip(offset_zyx, roi.shape))
    crop = hu_zyx[region]
    image = np.zeros(padded_shape, dtype=np.float32)
    low, high = math.inf, -math.inf
    for k, selected in enumerate(roi):
        values = np.asarray(crop[k])[selected]
        if not values.size:
            continue
        source_k = offset_zyx[0] + k
        pad = padding_hu_ranges[source_k] if padding_hu_ranges else None
        if stored_padding_planes and source_k in stored_padding_planes:
            invalid = unpack_padding_region(stored_padding_planes[source_k], hu_zyx.shape[1:], *region[1:])
            includes_padding = np.any(invalid[selected])
        else:
            includes_padding = pad is not None and np.any((values >= pad[0]) & (values <= pad[1]))
        if not np.isfinite(values).all() or includes_padding:
            raise IsotomeValueError("radiomics-invalid-hu")
        low, high = min(low, float(values.min())), max(high, float(values.max()))
        image[k + 1, 1:-1, 1:-1][selected] = values

    bin_width = SETTINGS["binWidth"]
    if math.floor(high / bin_width) - math.floor(low / bin_width) >= 512:
        raise IsotomeValueError("radiomics-bin-limit")

    affine = np.array(ijk_to_lps, dtype=np.float64)
    affine[:3, 3] = (affine @ [*(n - 1 for n in reversed(offset_zyx)), 1])[:3]
    binary = np.pad(roi.astype(np.uint8), 1)
    return image, binary, affine, mask_digest(roi), int(roi.sum())


def validate_radiomics_worker_result(
    doc: Any, *, run_id: str
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Validate worker result.json schema and return (versions, feature_rows)."""
    if not isinstance(doc, dict):
        raise IsotomeValueError("radiomics-invalid-result")
    values, versions = doc.get("values"), doc.get("versions")
    keys = {f"original_{group}_{name}" for group, names in FEATURES.items() for name in names}
    if (
        doc.get("run_id") != run_id
        or not isinstance(values, dict)
        or set(values) != keys
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in values.values())
        or not isinstance(versions, dict)
        or set(versions) != {"PyRadiomics", "SimpleITK", "numpy"}
        or any(not isinstance(v, str) or not 0 < len(v) <= 128 for v in versions.values())
    ):
        raise IsotomeValueError("radiomics-invalid-result")
    features = [
        {"group": g, "name": n, "unit": u, "value": values[f"original_{g}_{n}"]}
        for g, names in FEATURES.items()
        for n, u in names.items()
    ]
    return versions, features
