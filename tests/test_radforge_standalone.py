"""Standalone contract and dependency isolation tests for the RadForge workspace."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian
import pytest

from radforge_core.dicom_scanner import DicomFolderScanner
from radforge_core.errors import RadForgeValueError
from radforge_core.model.dicom_types import PixelSpacing
from radforge_core.nrrd_exchange import ExchangeLimits, read_nrrd, write_nrrd
from radforge_core.ramp_fwhm import compute_ramp_fwhm
from radforge_core.sampling import (
    CurvedGeometry,
    MipConfig,
    PlanarGeometry,
    PlanePose,
    SampledPlane,
    UnreferencedGeometry,
    ijk_to_kji_affine,
    kji_to_ijk_affine,
    patient_to_pixel_point,
    pixel_to_patient_point,
    reslice_cpr,
    reslice_plane,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "contracts" / "geometry_and_quant_v1.json").read_text(encoding="utf-8"))
SLICE_SCHEMA = json.loads((ROOT / "contracts" / "slice_v1.schema.json").read_text(encoding="utf-8"))
VOLUME_SCHEMA = json.loads((ROOT / "contracts" / "volume_v1.schema.json").read_text(encoding="utf-8"))


def _package_dir(module_name: str) -> Path:
    spec = importlib.util.find_spec(module_name)
    assert spec is not None and spec.origin is not None, f"Could not locate {module_name}"
    return Path(spec.origin).resolve().parent


def _top_module(name: str | None) -> str:
    return (name or "").split(".", 1)[0]


def _imported_roots(py_file: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    all_roots: set[str] = set()
    top_level_roots: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                all_roots.add(_top_module(alias.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            all_roots.add(_top_module(node.module))

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_roots.add(_top_module(alias.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            top_level_roots.add(_top_module(node.module))

    return all_roots, top_level_roots


def test_radforge_core_dependency_isolation() -> None:
    core_dir = _package_dir("radforge_core")
    assert not (core_dir / "data").exists(), "radforge_core must not bundle natural-language UI catalogs"
    forbidden = {
        "PySide6",
        "shiboken6",
        "voxplane",
        "fastapi",
        "radforge_pacs",
        "radforge_ai",
        "pynetdicom",
        "scipy",
    }
    for py_file in sorted(core_dir.rglob("*.py")):
        all_roots, top_roots = _imported_roots(py_file)
        core_forbidden = forbidden - ({"scipy"} if py_file.name == "connected_components.py" else set())
        assert not (all_roots & core_forbidden), f"{py_file} imports forbidden {all_roots & core_forbidden}"
        assert not (top_roots & {"vtk", "vtkmodules", "scipy"}), f"{py_file} has top-level optional-backend import"
        if py_file.name != "connected_components.py":
            assert not (all_roots & {"vtk", "vtkmodules"}), f"{py_file} directly imports VTK"


def test_radforge_pacs_dependency_isolation() -> None:
    pacs_dir = _package_dir("radforge_pacs")
    forbidden = {"PySide6", "shiboken6", "voxplane", "fastapi", "radforge_ai", "vtk", "vtkmodules", "scipy"}
    for py_file in sorted(pacs_dir.rglob("*.py")):
        all_roots, _ = _imported_roots(py_file)
        assert not (all_roots & forbidden), f"{py_file} imports forbidden {all_roots & forbidden}"


def test_radforge_ai_dependency_isolation() -> None:
    ai_dir = _package_dir("radforge_ai")
    forbidden = {"PySide6", "shiboken6", "voxplane", "fastapi", "radforge_pacs", "vtk", "vtkmodules", "scipy"}
    for py_file in sorted(ai_dir.rglob("*.py")):
        all_roots, _ = _imported_roots(py_file)
        assert not (all_roots & forbidden), f"{py_file} imports forbidden {all_roots & forbidden}"


def test_headless_packages_run_with_blocked_ui_vtk_scipy_fastapi() -> None:
    script = """
import importlib.abc
import sys
import tempfile
from pathlib import Path
import numpy as np

BLOCKED = {"PySide6", "shiboken6", "voxplane", "vtk", "vtkmodules", "scipy", "fastapi"}

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ImportError(f"Blocked by standalone test: {fullname}")
        return None

sys.meta_path.insert(0, Blocker())

import radforge_core
import radforge_core.bead_mtf as bead_mtf
import radforge_core.connected_components as cc
import radforge_core.deidentify as deidentify
import radforge_core.errors as errors
import radforge_core.gsps as gsps
import radforge_core.messages as messages
import radforge_core.nrrd_exchange as nrrd
import radforge_core.pet_quantification as pet_quant
import radforge_core.pixel_codecs as pixel_codecs
import radforge_core.pseudocolor as pseudocolor
import radforge_core.ramp_fwhm as ramp_fwhm
import radforge_core.sampling as sampling
import radforge_core.water_qa as water_qa
from radforge_core.model.dicom_types import PixelSpacing
import radforge_pacs
import radforge_pacs.client
import radforge_pacs.dimse_client as dimse
import radforge_ai
import radforge_ai.ct_pixels as ct_pixels
import radforge_ai.process_supervisor as sup

assert messages.bundled_locales() == ()
err = errors.RadForgeValueError("sampling.invalid_shape", width=0, height=5)
assert errors.error_code(err) == "sampling.invalid_shape"

# 4-connected components pure-Python fallback
mask = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.uint8)
labels = cc.label_components_2d(mask)
assert labels[0, 0] != labels[1, 2] and labels[1, 2] == labels[2, 2] > 0

# Stateless sampling (PlanarGeometry, CurvedGeometry, build_cpr_grid)
vol = np.arange(4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
affine = np.eye(4, dtype=np.float64)
pose = sampling.PlanePose((3.5, 3.5, 1.5), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 6, 6, PixelSpacing(1.0, 1.0))
plane = sampling.reslice_plane(vol, affine, pose)
assert isinstance(plane.geometry, sampling.PlanarGeometry) and plane.pixels.shape == (6, 6)
cpr = sampling.reslice_cpr(vol, affine, [(1.0, 3.5, 1.5), (6.0, 3.5, 1.5)], path_id="p1", step_mm=1.0, width_mm=4.0)
assert isinstance(cpr.geometry, sampling.CurvedGeometry) and cpr.geometry.pixel_to_patient is None
line, offsets = sampling.build_cpr_grid([(1.0, 3.5, 1.5), (6.0, 3.5, 1.5)], step_mm=1.0, width_mm=4.0)
assert len(line.distances_mm) >= 2 and len(offsets) >= 3

# Pseudocolor & Scalar NRRD roundtrip + ExchangeLimits
assert pseudocolor.build_lut("hotiron").shape == (256, 3)
with tempfile.TemporaryDirectory() as td:
    nrrd_path = Path(td) / "mask.nrrd"
    nrrd.write_scalar_nrrd(
        nrrd_path,
        nrrd.ScalarNrrdVolume(
            data=np.ones((2, 3, 4), dtype=np.uint8),
            ijk_to_lps=affine,
            fields={"encoding": "raw"},
        ),
    )
    loaded = nrrd.read_scalar_nrrd(nrrd_path, max_total_bytes=1024)
    assert loaded.data.shape == (2, 3, 4)

# PACS & AI helpers + packaged assets
assert dimse.safe_sop_instance_uid("1.2.840.10008.1") == "1.2.840.10008.1"
prepared = ct_pixels.prepare_inference_hu(np.array([[[-1000.0, 40.0]]], dtype=np.float32))
assert prepared.shape == (1, 1, 2)
assert sup.OutputCollector().diagnostic() == ""
assert "TMPDIR" in sup.build_worker_environment(Path("/tmp"))
assert radforge_ai.bridge_path("totalsegmentator_bridge.py").is_file()
assert radforge_ai.bridge_path("radiomics_bridge.py").is_file()
assert radforge_ai.bridge_path("nodule_detection_bridge.py").is_file()
assets_dir = Path(radforge_ai.__file__).resolve().parent / "managed_ai_assets"
assert (assets_dir / "pyradiomics-3.1.0-cp39-cp39-macosx_11_0_arm64.whl").is_file()
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"STDOUT:\\n{proc.stdout}\\nSTDERR:\\n{proc.stderr}"


def test_contracts_json_schema_declares_three_geometry_variants() -> None:
    variants = SLICE_SCHEMA["properties"]["geometry"]["oneOf"]
    refs = [entry["$ref"] for entry in variants]
    assert refs == [
        "#/$defs/planarGeometry",
        "#/$defs/curvedGeometry",
        "#/$defs/unreferencedGeometry",
    ]
    assert SLICE_SCHEMA["$defs"]["curvedGeometry"]["properties"]["pixelToPatient"]["type"] == "null"
    assert SLICE_SCHEMA["$defs"]["unreferencedGeometry"]["properties"]["pixelToPatient"]["type"] == "null"


def test_contracts_volume_v1_schema_declares_lod_and_affine_fields() -> None:
    assert VOLUME_SCHEMA["properties"]["protocol"]["const"] == "volume-v1"
    for key in ("lodStrideKji", "kjiToPatient", "patientToKji", "quantitativeFullResRequired"):
        assert key in VOLUME_SCHEMA["required"]
        assert key in VOLUME_SCHEMA["properties"]


def test_absolute_pixel_center_mapping_and_kji_ijk_conversion() -> None:
    case = GOLDEN["affine_pixel_center_case"]
    pixel_to_patient = np.eye(4, dtype=np.float64)
    pixel_to_patient[:3, 0] = np.asarray(case["col_direction_lps"]) * case["col_spacing_mm"]
    pixel_to_patient[:3, 1] = np.asarray(case["row_direction_lps"]) * case["row_spacing_mm"]
    pixel_to_patient[:3, 2] = np.asarray(case["normal_direction_lps"])
    pixel_to_patient[:3, 3] = np.asarray(case["origin_lps_mm"])
    patient_to_pixel = np.linalg.inv(pixel_to_patient)

    mapped = pixel_to_patient_point(pixel_to_patient, case["pixel_col"], case["pixel_row"])
    assert mapped == pytest.approx(tuple(case["expected_lps_mm"]), abs=case["tolerance_mm"])
    roundtrip = patient_to_pixel_point(patient_to_pixel, mapped)
    assert roundtrip == pytest.approx((case["pixel_col"], case["pixel_row"]), abs=1e-9)

    angle = 0.42
    rot = np.array([
        [math.cos(angle), -math.sin(angle), 0.0],
        [math.sin(angle), math.cos(angle), 0.0],
        [0.0, 0.0, -1.0],
    ])
    spacings_kji = np.array([2.5, 0.9, 0.4])
    affine_kji = np.eye(4, dtype=np.float64)
    affine_kji[:3, :3] = rot * spacings_kji[None, :]
    affine_kji[:3, 3] = np.array([10.0, 20.0, 30.0])

    affine_ijk = kji_to_ijk_affine(affine_kji)
    np.testing.assert_allclose(affine_ijk[:3, 0], affine_kji[:3, 2])
    np.testing.assert_allclose(affine_ijk[:3, 1], affine_kji[:3, 1])
    np.testing.assert_allclose(affine_ijk[:3, 2], affine_kji[:3, 0])
    np.testing.assert_allclose(affine_ijk[:3, 3], affine_kji[:3, 3])
    np.testing.assert_allclose(ijk_to_kji_affine(affine_ijk), affine_kji)


def test_stateless_reslice_plane_and_oblique_anisotropic_geometry() -> None:
    vol = np.zeros((10, 12, 16), dtype=np.float32)
    k_grid, j_grid, i_grid = np.ogrid[:10, :12, :16]
    affine_kji = np.eye(4, dtype=np.float64)
    affine_kji[:3, 0] = np.array([0.0, 0.0, 2.5])
    affine_kji[:3, 1] = np.array([0.0, 0.9, 0.0])
    affine_kji[:3, 2] = np.array([0.4, 0.0, 0.0])
    affine_kji[:3, 3] = np.array([10.0, 20.0, 30.0])
    vol[:] = (
        (10.0 + 0.4 * i_grid)
        + 2.0 * (20.0 + 0.9 * j_grid)
        + 3.0 * (30.0 + 2.5 * k_grid)
    )

    pose = PlanePose(
        center_patient=(10.0 + 0.4 * 7.0, 20.0 + 0.9 * 5.0, 30.0 + 2.5 * 4.0),
        row_direction_patient=(0.0, 1.0, 0.0),
        col_direction_patient=(1.0, 0.0, 0.0),
        normal_patient=(0.0, 0.0, 1.0),
        width=5,
        height=5,
        spacing=PixelSpacing(row=0.9, column=0.4),
    )
    sampled = reslice_plane(vol, affine_kji, pose, mip=MipConfig(mode="thin"))
    assert isinstance(sampled.geometry, PlanarGeometry)
    assert sampled.pixels.shape == (5, 5)
    lps = pixel_to_patient_point(sampled.geometry.pixel_to_patient, 4, 1)
    expected_val = lps[0] + 2.0 * lps[1] + 3.0 * lps[2]
    assert float(sampled.pixels[1, 4]) == pytest.approx(expected_val, abs=1e-4)
    assert patient_to_pixel_point(sampled.geometry.patient_to_pixel, lps) == pytest.approx((4.0, 1.0), abs=1e-8)


def test_stateless_reslice_cpr_curved_vs_planar_and_unreferenced_variant() -> None:
    vol = np.zeros((24, 30, 32), dtype=np.float32)
    k_grid, j_grid, i_grid = np.ogrid[:24, :30, :32]
    affine_kji = np.eye(4, dtype=np.float64)
    affine_kji[:3, 0] = np.array([0.0, 0.0, 2.0])
    affine_kji[:3, 1] = np.array([0.0, 1.0, 0.0])
    affine_kji[:3, 2] = np.array([0.5, 0.0, 0.0])
    vol[:] = 0.5 * i_grid + 10.0 * j_grid + 100.0 * (2.0 * k_grid)

    bent_path = [(4.0, 10.0, 10.0), (10.0, 10.0, 10.0), (10.0, 18.0, 20.0)]
    unfolded = reslice_cpr(
        vol,
        affine_kji,
        bent_path,
        path_id="bent-1",
        path_revision=2,
        step_mm=0.5,
        width_mm=6.0,
    )
    geom = unfolded.geometry
    assert isinstance(geom, CurvedGeometry)
    assert geom.pixel_to_patient is None and geom.patient_to_pixel is None
    assert geom.path_id == "bent-1" and geom.path_revision == 2

    cols = [0, geom.width // 2, geom.width - 1]
    off_row = 2
    offset_mm = float(geom.offsets_mm[off_row])
    for col in cols:
        p_lps = geom.centers[col] + offset_mm * geom.laterals[col]
        expected_val = float(p_lps[0] + 10.0 * p_lps[1] + 100.0 * p_lps[2])
        assert float(unfolded.pixels[off_row, col]) == pytest.approx(expected_val, abs=1e-2)

    section = reslice_cpr(
        vol,
        affine_kji,
        bent_path,
        path_id="bent-1",
        path_revision=2,
        step_mm=0.5,
        width_mm=6.0,
        section_column=geom.width // 2,
    )
    assert isinstance(section.geometry, PlanarGeometry)
    assert section.geometry.pixel_to_patient is not None
    center_lps = pixel_to_patient_point(
        section.geometry.pixel_to_patient,
        (section.geometry.width - 1) / 2.0,
        (section.geometry.height - 1) / 2.0,
    )
    np.testing.assert_allclose(center_lps, geom.centers[geom.width // 2], atol=1e-6)

    stack = SampledPlane(
        pixels=np.zeros((8, 8), dtype=np.float32),
        geometry=UnreferencedGeometry(width=8, height=8, source_frame_id="frame-001"),
    )
    assert isinstance(stack.geometry, UnreferencedGeometry)
    assert stack.geometry.pixel_to_patient is None


def test_ramp_fwhm_gaussian_phantom_golden_and_swapped_spacing_guard() -> None:
    case = GOLDEN["ramp_fwhm_gaussian_phantom"]
    n = case["sample_count"]
    center = (n - 1) / 2.0
    x = np.arange(n, dtype=np.float64) - center
    profile = np.exp(-0.5 * (x / case["sigma_px"]) ** 2) * 1000.0 + 50.0
    roi = np.tile(profile, (case["rows"], 1))

    half_height_res = compute_ramp_fwhm(
        roi,
        case["row_spacing_mm"],
        case["column_spacing_mm"],
        direction="x",
        analysis_method="direct_fft",
    )
    assert half_height_res.analysis_method == "half_height"
    assert half_height_res.fwhm == pytest.approx(
        case["half_height_expected_mm"], abs=case["half_height_tolerance_mm"]
    )

    gaussian_res = compute_ramp_fwhm(
        roi,
        case["row_spacing_mm"],
        case["column_spacing_mm"],
        direction="x",
        analysis_method="gaussian",
    )
    assert gaussian_res.analysis_method == "gaussian"
    assert gaussian_res.fwhm == pytest.approx(
        case["theoretical_fwhm_mm"], abs=case["gaussian_fit_tolerance_mm"]
    )

    swapped_res = compute_ramp_fwhm(
        roi,
        case["column_spacing_mm"],
        case["row_spacing_mm"],
        direction="x",
        analysis_method="direct_fft",
    )
    assert swapped_res.fwhm == pytest.approx(
        case["swapped_spacing_half_height_expected_mm"], abs=case["swapped_spacing_tolerance_mm"]
    )


def test_nrrd_exchange_limits_reject_before_allocation_without_partial_files(tmp_path: Path) -> None:
    data = np.ones((2, 3, 4), dtype=np.int16)
    affine = np.eye(4, dtype=np.float64)
    valid_path = tmp_path / "valid.nrrd"
    write_nrrd(valid_path, data, affine)

    with pytest.raises(RadForgeValueError) as exc_voxels:
        read_nrrd(valid_path, limits=ExchangeLimits(max_voxels=12))
    assert exc_voxels.value.code == "nrrd.voxel_limit_exceeded"

    with pytest.raises(RadForgeValueError) as exc_bytes:
        read_nrrd(valid_path, limits=ExchangeLimits(max_uncompressed_bytes=32))
    assert exc_bytes.value.code == "nrrd.byte_limit_exceeded"

    with pytest.raises(RadForgeValueError) as exc_header:
        read_nrrd(valid_path, limits=ExchangeLimits(max_header_bytes=32))
    assert exc_header.value.code == "nrrd.header_limit_exceeded"

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    with pytest.raises(RadForgeValueError) as exc_write:
        write_nrrd(out_dir / "blocked.nrrd", data, affine, limits=ExchangeLimits(max_voxels=10))
    assert exc_write.value.code == "nrrd.voxel_limit_exceeded"
    assert list(out_dir.iterdir()) == []


def test_duplicate_sop_instance_uid_conflicts_preserved_regardless_of_order(tmp_path: Path) -> None:
    case = GOLDEN["duplicate_sop_identity_case"]
    paths: list[Path] = []
    for idx, entry in enumerate(case["instances"]):
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = CTImageStorage
        file_meta.MediaStorageSOPInstanceUID = entry["media_storage_sop_instance_uid"]
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        path = tmp_path / f"slice_{idx}.dcm"
        ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = case["sop_instance_uid"]
        ds.StudyInstanceUID = "2.25.888"
        ds.SeriesInstanceUID = case["series_instance_uid"]
        ds.Modality = "CT"
        ds.Rows = 4
        ds.Columns = 4
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelSpacing = [1.0, 1.0]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.ImagePositionPatient = [0.0, 0.0, entry["slice_location_z_mm"]]
        ds.InstanceNumber = entry["instance_number"]
        ds.PixelData = np.full((4, 4), entry["pixel_value"], dtype=np.int16).tobytes()
        ds.save_as(path, enforce_file_format=False)
        paths.append(path)

    forward = list(DicomFolderScanner().scan_files(paths, folder=tmp_path, can_publish=lambda: False))[-1]
    reverse = list(DicomFolderScanner().scan_files(list(reversed(paths)), folder=tmp_path, can_publish=lambda: False))[-1]
    for result in (forward, reverse):
        assert len(result.series) == 1
        instances = result.series[0].instances
        assert len(instances) == 2
        assert {inst.media_storage_sop_instance_uid for inst in instances} == {
            "2.25.101",
            "2.25.102",
        }
        assert [inst.image_position_patient[2] for inst in instances] == [3.0, 6.0]
