# RadForge

Headless open-source medical imaging computation, PACS, and local AI workspace shared by desktop (`qt-dicom-viewer`) and server/client (`DicomVision`) applications.

## Packages

- `radforge-core` ([packages/radforge-core](packages/radforge-core)): Headless DICOM codecs, pixel/affine geometry, MPR/CPR reslicing, PET multi-unit quantification (`SUVbw`, `SUVbsa`, `SUL`, `kBqml`, `%ID/g`), pseudocolor LUTs, quantitative QA (ramp FWHM, point-source MTF, water phantom QA), GSPS & de-identification, and bounded NRRD exchange.
- `radforge-pacs` ([packages/radforge-pacs](packages/radforge-pacs)): Headless DICOMweb and DIMSE (`C-ECHO`, `C-FIND`, `C-GET`, `C-MOVE`) client and series importer.
- `radforge-ai` ([packages/radforge-ai](packages/radforge-ai)): Headless local medical imaging AI runtime supervision, sandboxed worker bridges, HU preprocessing, and radiomics/nodule workflows.

## Contracts

Canonical machine-readable schemas and cross-implementation test fixtures live in [contracts/](contracts/README.md):

- [contracts/geometry_and_quant_v1.json](contracts/geometry_and_quant_v1.json)
- [contracts/slice_v1.schema.json](contracts/slice_v1.schema.json)

## Development

```bash
uv sync
uv run pytest
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
