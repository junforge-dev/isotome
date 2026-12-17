"""Validate the source transform separately from any stored-value RWVM."""
from math import isfinite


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
        required = is_enhanced_mr(dataset) and dataset.get("PhotometricInterpretation") == "MONOCHROME2"
        if (not required and "RescaleSlope" not in dataset and "RescaleIntercept" not in dataset
                and not dataset.get("ModalityLUTSequence")
                and str(dataset.get("RescaleType", "") or "").strip().upper() in ("", "US", "UNSPECIFIED")):
            return False
    elif modality != "PT":
        return False
    return linear_rescale(dataset) is None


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
