# Isotome (衡层)

[English](README.md) | [简体中文](README.zh-CN.md)

**Headless, Deterministic Medical Imaging Computation, PACS, and Local AI Kernel in Python**

`Apache-2.0` · `Python 3.11–3.14` · `uv workspace` · Zero Qt / FastAPI / UI Dependencies

Isotome serves as the single-source-of-truth scientific and DICOM computation kernel shared by the native Qt desktop workstation **[VoxPlane](https://github.com/junforge-dev/voxplane)** and the cross-platform client/server suite **[DicomVision](https://github.com/junforge-dev/DicomVisionClient)** ([Server](https://github.com/junforge-dev/DicomVisionServer) · [iOS](https://github.com/junforge-dev/DicomVisionIOS)).

## Design Principles

- **Strictly Headless & UI-Agnostic:** Zero dependencies on Qt, FastAPI, Electron, or browser APIs. All imaging math, codecs, PACS protocols, and AI supervisors execute cleanly in CLI tools, desktop backends, and web services.
- **Canonical Patient-Space Geometry:** Enforces explicit 4x4 LPS patient-coordinate affines and unambiguous KJI `(slice, row, col)` / IJK `(col, row, slice)` grid contracts across 2D, MPR, CPR, VOI, and hybrid volume transport.
- **Cross-Language Golden Baselines:** Ships versioned JSON schemas and exact physical-truth numerical invariants in [`contracts/`](contracts/README.md) to keep Python kernels and WebGL2 / Metal client renderers mathematically aligned.
- **Bounded & Safe Execution:** Validates archive paths, entry limits, NRRD allocation caps (`ExchangeLimits`), HU/mask eligibility, and sandboxed local AI subprocess execution before heavy compute runs.

## Architecture

```mermaid
flowchart TB
    A1["VoxPlane (Qt 6 / OpenGL Workstation)"] --> P1["isotome-ai"]
    A1 --> P2["isotome-pacs"]
    A1 --> P3["isotome-core"]
    A2["DicomVisionServer (FastAPI / VTK Backend)"] --> P1
    A2 --> P2
    A2 --> P3
    A3["Custom Python / Research Pipelines"] --> P3
    P1 --> P3
    P2 --> P3
    P3 -. "Verified against" .-> C["contracts/ (slice-v1, volume-v1, geometry_and_quant_v1)"]
```

## Packages & Module Reference

| Package | Version | Dependencies & Extras | Core Responsibilities & Modules |
| --- | --- | --- | --- |
| [`isotome-core`](packages/isotome-core) | `0.2.1` | Core: `pydicom`, `highdicom`, `numpy`, `pyjpegls`, `pylibjpeg`, `pylibjpeg-openjpeg`, `python-gdcm`, `py7zr`, `unrar2-cffi`<br>Extras: `qa` (`scipy>=1.14`), `vtk` (`vtk>=9.5`) | • **Ingestion & Codecs:** `pixel_codecs`, `codec_check`, `dicom_loader`, `dicom_scanner`, `dicom_tag_reader`, `local_import`, `series_import`, `rar_archive`, `enhanced_frames`, `mr_frames`<br>• **Geometry, Reslicing & Volumes:** `geometry_2d`, `patient_orientation`, `sampling`, `mpr_reslicer`, `mpr_rotation`, `mpr_voi`, `cpr_geometry`, `cpr_reslicer`, `cpr_session`, `volume_manager`, `volume_sampling`, `volume_edit`, `volume_render_data`, `volume_view`<br>• **Quantitative & Display:** `ct`, `ct_display`, `mr`, `pet`, `pet_quantification`, `pet_fusion`, `pet_reconstruction`, `pet_timing`, `scalar_display`, `display_mapping`, `color_image`, `color_maps`, `pseudocolor`, `presets/*`<br>• **Physical QA:** `bead_mtf`, `mtf_quality`, `ramp_fwhm`, `water_qa`<br>• **Segmentation, Measurements & Export:** `segmentation_masks`, `segmentation_refine`, `segmentation_import`, `segmentation_display`, `connected_components`, `nrrd_exchange`, `freehand_roi`, `curve_geometry`, `measurement_geometry`, `measurement_format`, `measurement_hit_test`, `sr`, `gsps`, `deidentify`, `dicom_anonymizer`, `confidentiality_profile`, `dicom_results`, `errors`, `messages`, `render_cancellation` |
| [`isotome-pacs`](packages/isotome-pacs) | `0.2.1` | `isotome-core`, `pynetdicom` | • **DICOMweb & DIMSE Clients:** `dicomweb`, `dimse_client`, `dimse_receiver` (`C-ECHO`, `C-FIND`, `C-GET`, `C-MOVE`), `client`, `config`, `importer`, `transport` |
| [`isotome-ai`](packages/isotome-ai) | `0.2.1` | `isotome-core` | • **Local AI Supervision & Preprocessing:** `managed_ai`, `model_download`, `process_supervisor`, `posix_inference_supervisor`, `windows_inference_job`, `windows_slot`, `local_inference_process`, `ai_tasks`, `ct_pixels`, `ct_inference`, `ct_analysis_state`<br>• **Domain Workflows:** `local_segmentation`, `local_segmentation_environment`, `existing_totalseg`, `totalsegmentator_bridge`, `renal_cysts`, `nodule_detection`, `nodule_detection_bridge`, `ct_radiomics`, `radiomics_bridge` |

## Cross-Language Contracts

Machine-readable schemas and canonical verification fixtures live in [`contracts/`](contracts/README.md):

| Artifact | Purpose |
| --- | --- |
| [`contracts/slice_v1.schema.json`](contracts/slice_v1.schema.json) | Versioned `slice-v1` and `Remote` frame header schema covering `planar` 4x4 LPS affines, unfolded `curved` CPR planes, `unreferenced` source-bound Stack planes, frame identity (`frameId`, `dataVersion`, `generation`), and `maskPlane` binding. |
| [`contracts/volume_v1.schema.json`](contracts/volume_v1.schema.json) | Versioned `volume-v1` binary transfer header covering KJI layouts (`shapeKji`, `fullShapeKji`, `lodStrideKji`), 4x4 LPS affines (`kjiToPatient`, `patientToKji`), calibration/polarity (`unit`, `rescaleSlope`, `rescaleIntercept`, `monochrome1`), and `quantitativeFullResRequired`. |
| [`contracts/geometry_and_quant_v1.json`](contracts/geometry_and_quant_v1.json) | Canonical numerical baselines: absolute LPS pixel-center mapping (`(col=3, row=2) -> (11.2, 21.8, 30.0) mm`), KJI/IJK transforms, 41-point Gaussian wire-ramp FWHM truth (`2.83611 mm` baseline), duplicate `SOPInstanceUID` conflict fixture, and bounded NRRD `ExchangeLimits`. |

## HTJ2K decoding

The shared reader decodes complete DICOM frames with the existing pylibjpeg-openjpeg plugin. It supports lossless HTJ2K (`.201`), lossless RPCL (`.202`) and unrestricted HTJ2K (`.203`, possibly lossy). See [DICOM PS3.5 §10.18](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_10.18.html). The decoder preserves the source and compression history. It does not encode new frames or use partial-resolution pixels for measurement.

The first WADO request lists the usual native representation first, followed by lossless `.201` and `.202`. This lets a PACS send stored lossless HTJ2K directly. Only HTTP 406 triggers one retry restricted to those two lossless syntaxes. The client checks instance identity on both attempts and the returned syntax on retry. It never requests a lossy transcode. The offline [codec checks](packages/isotome-core/src/isotome_core/codec_check.py) use synthetic OpenJPH codestreams. The [generator](scripts/generate_htj2k_vectors.py) has no runtime dependency in either viewer.

DIMSE C-GET offers independent native and HTJ2K storage contexts for classic CT and MR, so a server can return mixed representations without transcoding. Classic PET has a native context and one additional compressed context, with one HTJ2K syntax selected by the peer per association. Received files are staged until the complete transfer succeeds. Wrong study, series or instance identities, duplicates, failed stores and incomplete transfers fail the import.

## Selecting a PACS study

Pass the row selected from `client.studies(...)` as `selected_study` to [import_series](packages/isotome-pacs/src/isotome_pacs/importer.py), including when retrieval uses a fresh connection. This binds the selection to the returned identifiers before any files enter the catalog. Without this argument the importer only has the selected series, instance responses and downloaded files to compare.

Patient ID, local issuer and available [issuer qualifiers](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_10.15.html) are checked per study. If either patient ID is missing, a conflicting name can stop the transfer. Absent fields cannot verify identity. Keep the selected record in memory and avoid logging patient data.

## Anonymous DICOM copies

[`Anonymizer.apply`](packages/isotome-core/src/isotome_core/dicom_anonymizer.py) checks the native pixel layout, RLE segments, frame indexes and JPEG metadata before changing any tags. Stop the export and discard the staged batch on `export.pixelLength`, `export.compressedMetadata`, `export.unusedBits` or `export.colorProfile`.

A retained [ICC Profile (0028,2000)](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.11.15.html) can contain descriptions and other identifying text. Removing it could change color reproduction. Anonymous DICOM export therefore stops on nonempty profiles, including those inside retained sequence items. A profile in a discarded icon is removed with the icon.

For display, `DicomLoader()` returns 8-bit source RGB(A) by default, without an ICC transform. Pass `color_renderer=render` to convert decoded color frames for your display. The callback receives the decoded array and DICOM header and returns 8-bit RGB(A). Use `color_pixels(pixels, header, output_bits=16)` to keep extra precision through the transform. Grayscale frames bypass this callback.

For JPEG-family copies the compressed frame dimensions, component count and precision must agree with the image header. JPEG 2000 and HTJ2K also encode the sign of each component. During reading, a decoded monochrome sample outside the declared range stops the frame with `codec.sampleRange` before rescaling.

When copying native or RLE integer pixels, the unused bits must be zero throughout an instance or consistently sign-extended for signed samples. This conservative export rule can reject readable images. [DICOM PS3.5 §8.1.1](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/chapter_8.html) leaves the contents of unused bits unspecified. The check preserves the original pixel bytes on success. Review the image for visible text and recognizable features before sharing. [Tests](tests/test_anonymous_pixel_bounds.py)

## Installation

The 0.2.1 workspace includes HTJ2K decoding, exact MR automatic windows and the Stack grayscale LUT contract. The examples below reference the existing v0.1.0 tag. To test 0.2.1 before publication, replace each `tag` with `rev` and the same verified Git commit for all three packages. In the pip URL replace `v0.1.0` with that commit.

### Consume via `uv` (`pyproject.toml`)

```toml
[project]
dependencies = [
    "isotome-core[qa]",
    "isotome-pacs",
    "isotome-ai",
]

[tool.uv.sources]
isotome-core = { git = "https://github.com/junforge-dev/isotome.git", subdirectory = "packages/isotome-core", tag = "v0.1.0" }
isotome-pacs = { git = "https://github.com/junforge-dev/isotome.git", subdirectory = "packages/isotome-pacs", tag = "v0.1.0" }
isotome-ai = { git = "https://github.com/junforge-dev/isotome.git", subdirectory = "packages/isotome-ai", tag = "v0.1.0" }
```

### Consume via `pip`

```bash
pip install "isotome-core[qa] @ git+https://github.com/junforge-dev/isotome.git@v0.1.0#subdirectory=packages/isotome-core"
```

## Development & Verification

```bash
uv sync
uv run pytest
```

## Scope & Disclaimer

Isotome provides reusable computational primitives for medical imaging applications, quantitative QA tooling, and research pipelines. It is not a certified medical device or standalone clinical diagnostic product; downstream applications remain responsible for clinical validation, regulatory compliance, and user-facing review workflows.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
