"""Standalone PyRadiomics worker for the managed interpreter."""
import datetime
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

PRESET = "CT-native-25HU-v1"
FEATURES = {
    "shape": {"VoxelVolume": "mm³", "MeshVolume": "mm³", "SurfaceArea": "mm²", "Sphericity": "1"},
    "firstorder": {
        "Minimum": "HU", "10Percentile": "HU", "Mean": "HU", "Median": "HU",
        "90Percentile": "HU", "Maximum": "HU", "Variance": "HU²", "Entropy": "bit",
    },
    "glcm": {"Contrast": "bin²", "JointEnergy": "1"},
}
SETTINGS = {
    "binWidth": 25, "normalize": False, "resampledPixelSpacing": None,
    "distances": [1], "force2D": False, "minimumROIDimensions": 3, "label": 1,
    "correctMask": False, "symmetricalGLCM": True, "weightingNorm": None,
    "voxelArrayShift": 0, "additionalInfo": False,
}


def run(folder):
    from radiomics.featureextractor import RadiomicsFeatureExtractor

    request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    if request["preset"] != PRESET or request["protocol"] != 1:
        raise ValueError("Unsupported radiomics request")
    extractor = RadiomicsFeatureExtractor(**SETTINGS)
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.disableAllFeatures()
    extractor.enableFeaturesByName(**{key: list(features) for key, features in FEATURES.items()})
    values = extractor.execute(str(folder / "source.nrrd"), str(folder / "mask.nrrd"))
    measured = {name: float(value) for name, value in values.items() if name.startswith("original_")}
    for name, value in measured.items():
        if not math.isfinite(value):
            raise ValueError(f"Feature {name} is undefined for this segmentation")
    result = {
        "protocol": 1, "preset": PRESET, "run_id": request["run_id"],
        "engine": "PyRadiomics", "version": version("pyradiomics"),
        "simpleitk_version": version("SimpleITK"), "numpy_version": version("numpy"),
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "features": measured,
    }
    temporary = folder / "result.tmp"
    temporary.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    temporary.replace(folder / "result.json")


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]))
    except Exception as error:
        print("VOXPLANE_EVENT " + json.dumps({"event": "error", "reason": str(error)}), flush=True)
        raise
