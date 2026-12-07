# RadForge Cross-Language Contracts & Golden Verification Baselines

This directory defines the canonical, language-agnostic schemas and golden test expectations shared by `radforge-core`, `VoxPlane`, and `DicomVision` (`DicomVisionServer`, `DicomVisionClient`, `DicomVisionIOS`).

## Files

- `slice_v1.schema.json`: Versioned `slice-v1` and `Remote` frame header schema covering the 3 explicit sampling geometry variants (`planar` 4x4 LPS affine, unfolded `curved` CPR with `pixelToPatient = null`, and `unreferenced` source-bound Stack with `pixelToPatient = null`), frame identity (`frameId`, `dataVersion`, `generation`), and `maskPlane` binding.
- `volume_v1.schema.json`: Versioned `volume-v1` Hybrid-Volume binary transfer header schema covering KJI voxel layout (`shapeKji`, `fullShapeKji`, `lodStrideKji`), 4x4 LPS affines (`kjiToPatient`, `patientToKji`), calibration/polarity (`unit`, `rescaleSlope`, `rescaleIntercept`, `monochrome1`), and `quantitativeFullResRequired`.
- `geometry_and_quant_v1.json`: Canonical numerical baselines and tolerances:
  - Absolute LPS pixel-center mapping check `(col=3, row=2) -> (11.2, 21.8, 30.0) mm` (preventing mutually-inverse wrong matrices from passing roundtrip tests);
  - KJI `(slice, row, col)` <-> IJK `(col, row, slice)` affine conversion fixtures;
  - 41-point Gaussian wire-ramp FWHM phantom (`sigma=3 px`, `column_spacing=0.4 mm`): `half_height = 2.83611 mm` baseline vs theoretical Gaussian `~2.82578 mm`, plus swapped-spacing guard `~6.38125 mm`;
  - Duplicate `SOPInstanceUID` (`2.25.100`) conflict fixture with distinct `MediaStorageSOPInstanceUID` (`2.25.101`, `2.25.102`), positions (`3 mm`, `6 mm`), and values (`100`, `200`);
  - Configurable `ExchangeLimits` NRRD pre-allocation limits.
