"""Validate the source transform separately from any stored-value RWVM."""
from dataclasses import dataclass
from math import isfinite


def apply_modality_transform(stored, dataset):
    """Subtract a LUT origin in a type wide enough for both input endpoints."""
    from pydicom.pixels import apply_modality_lut
    if dataset.get("ModalityLUTSequence"):
        # pydicom builds its clipped LUT index in the input dtype.
        # For example, int16(32767) - (-32768) must map to the last entry.
        stored = stored.astype("int32" if stored.dtype.itemsize <= 2 else "int64", copy=False)
    return apply_modality_lut(stored, dataset)


def linear_rescale(dataset) -> tuple[float, float] | None:
    # A populated Modality LUT takes precedence over the linear pair.
    if dataset.get("ModalityLUTSequence"):
        return None
    try:
        slope, intercept = float(dataset.RescaleSlope), float(dataset.RescaleIntercept)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    if not isfinite(slope) or not isfinite(intercept) or slope == 0:
        return None
    return slope, intercept


def invalid_pet_mr_rescale(dataset) -> bool:
    modality = str(dataset.get("Modality", "")).upper()
    if modality == "MR":
        # An ordinary MR stack need not supply a transform. A partial
        # transform or a physical unit without its transform is different.
        from isotome_core.enhanced_frames import is_enhanced_mr
        if dataset.get("ModalityLUTSequence") and not is_enhanced_mr(dataset):
            return len(dataset.ModalityLUTSequence) != 1
        required = is_enhanced_mr(dataset) and dataset.get("PhotometricInterpretation") == "MONOCHROME2"
        if (not required and "RescaleSlope" not in dataset and "RescaleIntercept" not in dataset
                and not dataset.get("ModalityLUTSequence")
                and str(dataset.get("RescaleType", "") or "").strip().upper() in ("", "US", "UNSPECIFIED")):
            return False
    elif modality != "PT":
        return False
    return linear_rescale(dataset) is None


def invalid_scalar_rescale(dataset) -> bool:
    """Validate fallback monochrome images without inventing a transform."""
    modality = str(dataset.get("Modality", "")).strip().upper()
    if modality == "CT":
        return False  # CT has separate stored-value and RWVM paths.
    if modality in ("PT", "MR"):
        return invalid_pet_mr_rescale(dataset)
    lut = dataset.get("ModalityLUTSequence")
    if lut:
        return len(lut) != 1
    if "RescaleSlope" in dataset or "RescaleIntercept" in dataset:
        return linear_rescale(dataset) is None
    return str(dataset.get("RescaleType") or "").strip().upper() not in ("", "US", "UNSPECIFIED")


def fallback_unit(dataset) -> str:
    """The displayed unit must describe the transform that was applied."""
    lut = dataset.get("ModalityLUTSequence")
    unit = (lut[0].get("ModalityLUTType") if lut else dataset.get("RescaleType")) or ""
    unit = str(unit).strip()
    return "" if unit.upper() in ("US", "UNSPECIFIED") else unit


@dataclass(frozen=True, slots=True)
class FallbackCalibration:
    """Compare output units, not the per-frame slope and intercept."""
    unit: str
    native_units: str
    valid: bool


def fallback_calibration(dataset) -> FallbackCalibration:
    if str(dataset.get("Modality", "")).upper() == "CT":
        # Used only as a windowing key for CT outside the HU domain. CT
        # value display and volume eligibility still go through ct.py.
        from isotome_core.ct import ct_uses_stored_values
        return FallbackCalibration(fallback_unit(dataset), "", not ct_uses_stored_values(dataset))
    return FallbackCalibration(fallback_unit(dataset), str(dataset.get("Units") or "").strip(),
                               not invalid_scalar_rescale(dataset))


def scalar_domain_issue(instances, *, mr: bool) -> str:
    """Compare all planes, including planes belonging to different phases."""
    expected = None
    for instance in instances:
        calibration = instance.fallback_calibration
        if calibration is None:
            continue  # Earlier records are checked again during frame loading.
        if not calibration.valid:
            return "pixel.invalidRescale"
        if expected is not None and calibration != expected:
            return "mr.mixedUnits" if mr else "pixel.mixedUnits"
        expected = calibration
    return ""


def mapping_unit(mapping) -> tuple[str, str] | None:
    """A real-world mapping has exactly one coded unit. Never use CodeMeaning."""
    units = mapping.get("MeasurementUnitsCodeSequence") or ()
    if len(units) != 1:
        return None
    code = units[0]
    scheme = str(code.get("CodingSchemeDesignator") or "").strip()
    tokens = [str(code.get(name) or "").strip() for name in ("CodeValue", "LongCodeValue", "URNCodeValue")
              if name in code]
    if not scheme or len(tokens) != 1 or not tokens[0]:
        return None
    return scheme, tokens[0]


# DICOM CID 301 and PS3.3 C.11.1.1.2. Preserve the measured scale.
# A multiplier in a Rescale Type (e.g. 10^-2MGML) must not be stripped.
_REPORT_UNITS = {
    "a.u.": ("[arb'U]", "UCUM", "arbitrary unit"),
    "mg/mL": ("mg/ml", "UCUM", "milligram per milliliter"),
    "mg/ml": ("mg/ml", "UCUM", "milligram per milliliter"),
    "mg/cm3": ("mg/cm3", "UCUM", "milligram per cubic centimeter"),
    "ED": ("10*23/ml", "UCUM", "Electron density per milliliter"),
    "EDW": ("{ratio}", "UCUM", "Electron density relative to water"),
    "Z_EFF": ("129320", "DCM", "Effective Atomic Number"),
    "HU_MOD": ("129321", "DCM", "Modified Hounsfield Unit"),
    "ms": ("ms", "UCUM", "millisecond"),
    "s": ("s", "UCUM", "second"),
    "1/s": ("1/s", "UCUM", "per second"),
    "[hnsf'U]": ("[hnsf'U]", "UCUM", "Hounsfield unit"),
    "[arb'U]": ("[arb'U]", "UCUM", "arbitrary unit"),
    "10*23/ml": ("10*23/ml", "UCUM", "Electron density per milliliter"),
    "{ratio}": ("{ratio}", "UCUM", "ratio"),
}


def report_unit_code(unit: str | None) -> tuple[str, str, str] | None:
    return _REPORT_UNITS.get(unit)
