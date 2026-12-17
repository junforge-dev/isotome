"""Multi-unit PET quantitative scaling (`source`, `kBq/ml`, `SUVbw`, `SUVbsa`, Janmahasatian `SUL`, `%ID/g`)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from math import exp, floor, isclose, isfinite, log, log10
import re
from typing import TYPE_CHECKING, Iterable, Iterator

import numpy as np

from isotome_core.pixel_calibration import invalid_pet_mr_rescale, linear_rescale, mapping_unit
from isotome_core.pet_timing import (
    dataset_utc_offset, pet_scan_start, pet_scan_start_candidate,
    radiopharmaceutical_start_datetime, scan_start_key,
)

if TYPE_CHECKING:
    from pydicom.dataset import Dataset


PET_UNIT_SOURCE = "source"
PET_UNIT_KBQML = "kBqml"
PET_UNIT_SUV_BW = "SUVbw"
PET_UNIT_SUV_BSA = "SUVbsa"
PET_UNIT_SUL = "SUL"
PET_UNIT_PERCENT_ID_G = "percentIDg"

PET_UNIT_ORDER = (
    PET_UNIT_SOURCE,
    PET_UNIT_KBQML,
    PET_UNIT_SUV_BW,
    PET_UNIT_SUV_BSA,
    PET_UNIT_SUL,
    PET_UNIT_PERCENT_ID_G,
)

PET_UNIT_LABELS: dict[str, str] = {
    PET_UNIT_SOURCE: "Source",
    PET_UNIT_KBQML: "kBq/ml",
    PET_UNIT_SUV_BW: "g/ml (SUVbw)",
    PET_UNIT_SUV_BSA: "cm²/ml (SUVbsa)",
    PET_UNIT_SUL: "g/ml (SUL, Janmahasatian)",
    PET_UNIT_PERCENT_ID_G: "%ID/g",
}


@dataclass(frozen=True)
class PetLinearMapping:
    scale: float
    offset: float
    label: str
    provenance: str


@dataclass(frozen=True)
class PetUnitOption:
    unit: str
    label: str
    available: bool
    reason: str | None = None
    provenance: str | None = None


@dataclass(frozen=True)
class PetQuantificationContext:
    source_units: str
    source_unit_label: str
    suv_type: str | None
    mappings: dict[str, PetLinearMapping]
    unit_options: tuple[PetUnitOption, ...]
    warnings: tuple[str, ...] = ()
    quantitative: bool = False
    tracer_name: str | None = None
    is_fdg: bool = False
    support_status: str = "static-supported"
    support_reason: str | None = None
    mapping_provenance: str | None = None
    photometric_interpretation: str | None = None

    def mapping_for(self, unit: str) -> PetLinearMapping | None:
        return self.mappings.get(normalize_pet_unit(unit))

    def option_for(self, unit: str) -> PetUnitOption:
        normalized = normalize_pet_unit(unit)
        return next(
            (item for item in self.unit_options if item.unit == normalized),
            PetUnitOption(normalized, PET_UNIT_LABELS.get(normalized, normalized), False, "Unsupported PET unit"),
        )

    def preferred_unit(self) -> str:
        for unit in (PET_UNIT_SUV_BW, PET_UNIT_SUL, PET_UNIT_SUV_BSA, PET_UNIT_KBQML, PET_UNIT_SOURCE):
            if self.option_for(unit).available:
                return unit
        return PET_UNIT_SOURCE


def normalize_pet_unit(value: object | None) -> str:
    # Absence of a requested unit must never imply SUVbw.  The caller may
    # explicitly choose context.preferred_unit() after capability validation.
    text = str(value or PET_UNIT_SOURCE).strip()
    aliases = {
        "RAW": PET_UNIT_SOURCE,
        "SOURCE": PET_UNIT_SOURCE,
        "BQML": PET_UNIT_SOURCE,
        "KBQ/ML": PET_UNIT_KBQML,
        "KBQML": PET_UNIT_KBQML,
        "UPTAKE": PET_UNIT_KBQML,
        "SUV": PET_UNIT_SUV_BW,
        "SUVBW": PET_UNIT_SUV_BW,
        "GML": PET_UNIT_SUV_BW,
        "SUVBSA": PET_UNIT_SUV_BSA,
        "SUL": PET_UNIT_SUL,
        "%ID/G": PET_UNIT_PERCENT_ID_G,
        "PERCENTIDG": PET_UNIT_PERCENT_ID_G,
    }
    return aliases.get(text.upper(), PET_UNIT_SOURCE)


def safe_float(value: object | None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def _first_sequence_item(dataset: Dataset | None, name: str) -> Dataset | None:
    if dataset is None:
        return None
    sequence = getattr(dataset, name, None)
    try:
        return sequence[0] if sequence else None
    except Exception:
        return None


def _sequence_items(dataset: Dataset | None, name: str) -> tuple[Dataset, ...]:
    if dataset is None:
        return ()
    sequence = getattr(dataset, name, None)
    if not sequence:
        return ()
    try:
        return tuple(item for item in sequence if item is not None)
    except Exception:
        return ()


def _parse_timezone_offset(value: object | None) -> timezone | None:
    text = str(value or "").strip()
    if len(text) != 5 or text[0] not in "+-" or not text[1:].isdigit():
        return None
    hours = int(text[1:3])
    minutes = int(text[3:5])
    if hours > 14 or minutes > 59:
        return None
    delta = timedelta(hours=hours, minutes=minutes)
    return timezone(delta if text[0] == "+" else -delta)


def _parse_dicom_datetime(
    date_value: object | None,
    time_value: object | None = None,
    *,
    default_timezone: timezone | None = None,
) -> datetime | None:
    original_date = str(date_value or "").strip()
    date_text = "".join(char for char in original_date if char.isdigit())
    raw_time = str(time_value or "").strip()
    if time_value is None and len(date_text) > 8:
        match = re.fullmatch(
            r"(?P<body>\d{4,14})(?:\.(?P<fraction>\d{1,6}))?(?P<offset>[+-]\d{4})?",
            original_date,
        )
        if match is None:
            return None
        datetime_text = match.group("body")[:14].ljust(14, "0")
        fraction = match.group("fraction") or ""
        try:
            parsed = datetime.strptime(datetime_text, "%Y%m%d%H%M%S")
            parsed_timezone = _parse_timezone_offset(match.group("offset"))
            return parsed.replace(
                microsecond=int(fraction.ljust(6, "0") or "0"),
                tzinfo=parsed_timezone or default_timezone,
            )
        except ValueError:
            return None
    if len(date_text) < 8:
        return None
    time_head, _, time_fraction = raw_time.partition(".")
    time_text = "".join(char for char in time_head if char.isdigit())[:6].ljust(6, "0")
    try:
        parsed = datetime.strptime(f"{date_text[:8]}{time_text}", "%Y%m%d%H%M%S")
        microsecond = int("".join(char for char in time_fraction if char.isdigit())[:6].ljust(6, "0") or "0")
        return parsed.replace(microsecond=microsecond, tzinfo=default_timezone)
    except ValueError:
        return None


def _whole_body_start(dataset: Dataset) -> bool:
    types = getattr(dataset, "SeriesType", ())
    first = types.split("\\")[0] if isinstance(types, str) else next(iter(types), "")
    return str(first).strip().upper() == "WHOLE BODY" and getattr(dataset, "DecayCorrection", "") == "START"


def _start_candidate(dataset: Dataset, *, allow_series: bool) -> datetime | None:
    try:
        return pet_scan_start(dataset, dataset_utc_offset(dataset), check_all_beds=allow_series)
    except (TypeError, ValueError, OverflowError):
        return None


def whole_body_reference_key(dataset: Dataset) -> str | None:
    """Series-wide comparison key for START, including static multi-bed acquisitions."""
    if str(dataset.get("DecayCorrection", "")).strip().upper() != "START":
        return None
    return pet_scan_start_candidate(dataset)


def resolve_decay_corrected_dose_bq(
    dataset: Dataset | None, *, series_reference: str | None = None
) -> tuple[float | None, str | None]:
    radiopharmaceutical = _first_sequence_item(dataset, "RadiopharmaceuticalInformationSequence")
    if dataset is None or radiopharmaceutical is None:
        return None, "Missing Radiopharmaceutical Information Sequence"
    dose = safe_float(getattr(radiopharmaceutical, "RadionuclideTotalDose", None))
    if dose is None or dose <= 0.0:
        return None, "Missing or invalid injected dose"

    flags = getattr(dataset, "CorrectedImage", ()) or ()
    if isinstance(flags, str):
        flags = flags.split("\\")
    corrections = {str(flag).strip().upper() for flag in flags}
    if "DECY" not in corrections:
        return None, "PET pixels are not marked as decay corrected"
    if "ATTN" not in corrections:
        return None, "PET pixels are not marked as attenuation corrected"
    decay_correction = str(getattr(dataset, "DecayCorrection", "") or "").strip().upper()
    if decay_correction == "ADMIN":
        return float(dose), None
    if decay_correction != "START":
        return None, "Decay Correction must identify START or ADMIN"

    half_life = safe_float(getattr(radiopharmaceutical, "RadionuclideHalfLife", None))
    if half_life is None or half_life <= 0.0:
        return None, "Missing or invalid radionuclide half-life"

    try:
        offset = dataset_utc_offset(dataset)
        scan = pet_scan_start(dataset, offset, check_all_beds=series_reference is not None)
        if scan is None or (series_reference is not None and scan_start_key(scan) != series_reference):
            return None, "Missing or inconsistent PET decay reference time"
        injection = radiopharmaceutical_start_datetime(radiopharmaceutical, scan, offset)
        if injection is None:
            return None, "Missing injection or acquisition time"
        elapsed_seconds = (scan - injection).total_seconds()
    except (TypeError, ValueError, OverflowError):
        return None, "Injection and reference time offsets are inconsistent"
    if elapsed_seconds < 0.0 or elapsed_seconds > 14 * 24 * 3600:
        return None, "Injection and acquisition times are inconsistent"
    return float(dose) * exp(-log(2.0) * elapsed_seconds / float(half_life)), None


def _rwvm_unit(item: Dataset) -> tuple[str | None, float, str]:
    code = mapping_unit(item)
    if not code or code[0] != "UCUM":
        return None, 1., ""
    value = code[1]
    # UCUM prefixes are case sensitive. MBq and mBq differ by nine orders of magnitude.
    activity = re.fullmatch(r"([kmM]?)Bq(?:/m[lL]|\.m[lL]-1)", value)
    if activity:
        scale = {"": 1., "k": 1e3, "m": 1e-3, "M": 1e6}[activity[1]]
        return "BQML", scale, "Bq/ml"
    # DICOM CID 85. A generic concentration or different normalization
    # cannot become SUVbw just because its human-readable name mentions it.
    unit = {
        "g/ml{SUVbw}": PET_UNIT_SUV_BW, "g/mL{SUVbw}": PET_UNIT_SUV_BW,
        "cm2/ml{SUVbsa}": PET_UNIT_SUV_BSA, "cm2/mL{SUVbsa}": PET_UNIT_SUV_BSA,
        "g/ml{SUVlbm(Janma)}": PET_UNIT_SUL, "g/mL{SUVlbm(Janma)}": PET_UNIT_SUL,
        "%{ID}/g": PET_UNIT_PERCENT_ID_G, "%ID/g": PET_UNIT_PERCENT_ID_G,
    }.get(value)
    return unit, 1., PET_UNIT_LABELS[unit] if unit else ""


def _rwvm_bounds(item: Dataset, *, allow_unbounded: bool) -> tuple[float, float] | None:
    first = item.get("DoubleFloatRealWorldValueFirstValueMapped", item.get("RealWorldValueFirstValueMapped"))
    last = item.get("DoubleFloatRealWorldValueLastValueMapped", item.get("RealWorldValueLastValueMapped"))
    if first is None and last is None and allow_unbounded:
        # Metadata-only callers may describe an unbounded linear calibration.
        return -float("inf"), float("inf")
    low, high = safe_float(first), safe_float(last)
    return (low, high) if low is not None and high is not None and low <= high else None


def _measurement_units_from_rwvm(
    dataset: Dataset | None, stored_range: tuple[float, float] | None = None,
) -> Iterator[tuple[str, float, float, str]]:
    """Each unit needs one affine covering all potentially sampled stored values."""
    items = _sequence_items(dataset, "RealWorldValueMappingSequence")
    if not items or dataset is None:
        return
    bits = safe_float(dataset.get("BitsStored"))
    integer = bits is not None and bits.is_integer() and 1 <= bits <= 64
    if stored_range is None and integer:
        signed = dataset.get("PixelRepresentation", 0) == 1
        limit = 2 ** (int(bits) - int(signed))
        stored_range = (-limit if signed else 0, limit - 1)
    domain = stored_range if stored_range is not None else (-float("inf"), float("inf"))
    if domain[0] > domain[1]:
        return

    groups = {}
    for item in items:
        unit, factor, label = _rwvm_unit(item)
        if unit is None:
            continue
        pieces = groups.setdefault(unit, [])
        bounds = _rwvm_bounds(item, allow_unbounded=bits is None and "PixelData" not in dataset)
        if bounds is None:
            pieces.append((domain[0], domain[1], None, label))
            continue
        first, last = max(domain[0], bounds[0]), min(domain[1], bounds[1])
        if first > last:
            continue
        slope, intercept = safe_float(item.get("RealWorldValueSlope")), safe_float(item.get("RealWorldValueIntercept"))
        affine = None
        if slope and intercept is not None and "RealWorldValueLUTData" not in item:
            affine = (slope * factor, intercept * factor)
        pieces.append((first, last, affine, label))

    for unit, pieces in groups.items():
        if not pieces:
            continue
        pieces.sort(key=lambda piece: piece[0])
        first, covered, affine, label = pieces[0]
        if affine is None or first > domain[0]:
            continue
        for low, high, other, _ in pieces[1:]:
            if low > covered + int(integer) or other != affine:
                break
            covered = max(covered, high)
        else:
            if covered >= domain[1]:
                yield unit, *affine, label


def _measurement_unit_from_rwvm(
    dataset: Dataset | None, stored_range: tuple[float, float] | None = None,
) -> tuple[str | None, float, float, str | None]:
    return next(_measurement_units_from_rwvm(dataset, stored_range), (None, 1., 0., None))


def _mapping_from_stored_to_cached(dataset: Dataset, rwv_slope: float, rwv_intercept: float,
                                   stored_range=None) -> tuple[float, float] | None:
    if dataset.get("ModalityLUTSequence"):
        return None
    # Match the loader's actual cache domain for missing and invalid pairs.
    calibration = linear_rescale(dataset)
    slope, intercept = calibration or (1., 0.)
    scale = rwv_slope / slope
    offset = rwv_intercept - intercept * scale
    # The cached representation and unit switching both use float32.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if not np.isfinite(np.float32(scale)) or not np.float32(scale) or not np.isfinite(np.float32(offset)):
            return None
        if stored_range is not None:
            low, high = stored_range
            cached = (np.asarray(stored_range, dtype=np.float64) * slope + intercept).astype(np.float32)
            converted = cached * np.float32(scale) + np.float32(offset)
            if not np.isfinite(converted).all() or (low != high and converted[0] == converted[1]):
                return None
    return scale, offset


def _valid_positive(value: float | None) -> bool:
    return value is not None and value > 0.0 and isfinite(value)


def _valid_adult_anthropometrics(weight_kg: float | None, height_m: float | None) -> bool:
    return (
        weight_kg is not None
        and height_m is not None
        and 20.0 <= weight_kg <= 350.0
        and 1.2 <= height_m <= 2.3
    )


def _janmahasatian_lbm_kg(weight_kg: float, height_m: float, sex: str) -> float | None:
    bmi = weight_kg / (height_m * height_m)
    if sex == "M":
        result = 9270.0 * weight_kg / (6680.0 + 216.0 * bmi)
    elif sex == "F":
        result = 9270.0 * weight_kg / (8780.0 + 244.0 * bmi)
    else:
        return None
    return result if 0.0 < result <= weight_kg * 1.25 else None


def _radiopharmaceutical_name(dataset: Dataset | None) -> str | None:
    item = _first_sequence_item(dataset, "RadiopharmaceuticalInformationSequence")
    if item is None:
        return None
    for attribute in ("Radiopharmaceutical", "RadiopharmaceuticalCodeMeaning"):
        value = str(getattr(item, attribute, "") or "").strip()
        if value:
            return value
    code_item = _first_sequence_item(item, "RadiopharmaceuticalCodeSequence")
    value = str(getattr(code_item, "CodeMeaning", "") or "").strip()
    return value or None


def _is_fdg_name(value: str | None) -> bool:
    normalized = "".join(char for char in str(value or "").upper() if char.isalnum())
    return "FDG" in normalized or "FLUORODEOXYGLUCOSE" in normalized or "18FFDG" in normalized


def build_pet_quantification_context(
    dataset: Dataset | None, *, series_reference: str | None = None,
    stored_range: tuple[float, float] | None = None,
) -> PetQuantificationContext:
    source_units = str(getattr(dataset, "Units", "") or "").strip().upper() if dataset is not None else ""
    suv_type = str(getattr(dataset, "SUVType", "") or "").strip().upper() or None if dataset is not None else None
    warnings: list[str] = []
    if dataset is not None and invalid_pet_mr_rescale(dataset):
        warnings.append("Invalid PET rescale. Only independent stored-value mappings can provide physical units.")
        source_units, suv_type = "", None
    source_label = source_units or "stored value"
    photometric = str(getattr(dataset, "PhotometricInterpretation", "") or "").strip().upper() if dataset is not None else ""
    if photometric and photometric != "MONOCHROME2":
        warnings.append(
            f"PET Photometric Interpretation is {photometric}; quantitative values are preserved and inversion is display-only"
        )
    counts = [safe_float(dataset.get(key, 1)) if dataset is not None else 1.0
              for key in ("NumberOfFrames", "NumberOfTimeSlices", "NumberOfTimeSlots")]
    number_of_frames, number_of_time_slices, number_of_time_slots = (
        int(value) if value is not None and value.is_integer() and value >= 1 else 0 for value in counts
    )
    series_type_value = getattr(dataset, "SeriesType", []) if dataset is not None else []
    series_type = (
        str(series_type_value)
        if isinstance(series_type_value, str)
        else "\\".join(str(value) for value in (series_type_value or []))
    )
    unsupported_reason: str | None = None
    if 0 in (number_of_frames, number_of_time_slices, number_of_time_slots):
        unsupported_reason = "PET frame or temporal dimensions are invalid"
    elif number_of_frames > 1:
        unsupported_reason = "Enhanced or multi-frame PET is not supported"
    elif number_of_time_slices > 1 or "DYNAMIC" in series_type.upper():
        unsupported_reason = "Dynamic PET is not supported"
    elif number_of_time_slots > 1 or hasattr(dataset, "GatedInformationSequence"):
        unsupported_reason = "Gated PET is not supported"
    if unsupported_reason:
        warnings.append(unsupported_reason)
    mappings: dict[str, PetLinearMapping] = {
        PET_UNIT_SOURCE: PetLinearMapping(1.0, 0.0, source_label, "DICOM source values")
    }

    for rwvm_unit, rwvm_slope, rwvm_intercept, rwvm_label in _measurement_units_from_rwvm(dataset, stored_range):
        cached_mapping = _mapping_from_stored_to_cached(dataset, rwvm_slope, rwvm_intercept, stored_range)
        if cached_mapping is None:
            continue
        rwvm_scale, rwvm_offset = cached_mapping
        label = rwvm_label or PET_UNIT_LABELS.get(rwvm_unit, rwvm_unit)
        mappings[rwvm_unit] = PetLinearMapping(rwvm_scale, rwvm_offset, label, "Real World Value Mapping")
    if "BQML" in mappings:
        activity = mappings["BQML"]
        mappings[PET_UNIT_KBQML] = replace(activity, scale=activity.scale * 0.001,
                                          offset=activity.offset * 0.001, label=PET_UNIT_LABELS[PET_UNIT_KBQML])

    native_suv_unit: str | None = None
    if source_units in {"GML", "SUV", "SUVBW"}:
        if suv_type in {None, "", "BW"}:
            native_suv_unit = PET_UNIT_SUV_BW
            if not suv_type:
                warnings.append("SUV Type is absent; DICOM GML is interpreted as SUVbw")
        elif suv_type == "BSA":
            native_suv_unit = PET_UNIT_SUV_BSA
        elif suv_type == "LBMJANMA":
            native_suv_unit = PET_UNIT_SUL
        elif suv_type in {"LBM", "LBMJAMES", "LBMJAMES128"}:
            warnings.append(f"Native SUV Type {suv_type} is not relabelled as Janmahasatian SUL")
        else:
            warnings.append(f"Unsupported native SUV Type: {suv_type}")
    if native_suv_unit is not None and native_suv_unit not in mappings:
        mappings[native_suv_unit] = PetLinearMapping(
            1.0,
            0.0,
            PET_UNIT_LABELS[native_suv_unit],
            f"Native DICOM {source_units}{f' / {suv_type}' if suv_type else ''}",
        )

    # PS3.3 C.8.9.4 requires zero intercept for native PET. A separate
    # activity RWVM maps stored samples directly and remains independent.
    bqml_mapping = mappings.get("BQML")
    native = linear_rescale(dataset) if dataset is not None else None
    nonzero_intercept = native is not None and native[1] != 0
    if nonzero_intercept and source_units in {"BQML", "GML"}:
        warnings.append("A nonzero PET rescale intercept cannot be used to derive SUV.")
    if source_units == "BQML":
        if bqml_mapping is None and not nonzero_intercept:
            bqml_mapping = PetLinearMapping(1.0, 0.0, "Bq/ml", "Native DICOM BQML")
        mappings.setdefault(
            PET_UNIT_KBQML,
            PetLinearMapping(0.001, 0.0, PET_UNIT_LABELS[PET_UNIT_KBQML], "Native DICOM BQML"),
        )

    dose_bq, dose_reason = resolve_decay_corrected_dose_bq(dataset, series_reference=series_reference)
    weight_kg = safe_float(getattr(dataset, "PatientWeight", None)) if dataset is not None else None
    height_m = safe_float(getattr(dataset, "PatientSize", None)) if dataset is not None else None
    sex = str(getattr(dataset, "PatientSex", "") or "").strip().upper() if dataset is not None else ""

    if bqml_mapping is not None and _valid_positive(dose_bq):
        if _valid_positive(weight_kg):
            factor = weight_kg * 1000.0 / float(dose_bq)
            mappings.setdefault(
                PET_UNIT_SUV_BW,
                PetLinearMapping(
                    bqml_mapping.scale * factor,
                    bqml_mapping.offset * factor,
                    PET_UNIT_LABELS[PET_UNIT_SUV_BW],
                    "BQML + decay-corrected dose + body weight",
                ),
            )
        if _valid_adult_anthropometrics(weight_kg, height_m):
            height_cm = float(height_m) * 100.0
            bsa_cm2 = 0.007184 * height_cm**0.725 * float(weight_kg) ** 0.425 * 10000.0
            factor = bsa_cm2 / float(dose_bq)
            mappings.setdefault(
                PET_UNIT_SUV_BSA,
                PetLinearMapping(
                    bqml_mapping.scale * factor,
                    bqml_mapping.offset * factor,
                    PET_UNIT_LABELS[PET_UNIT_SUV_BSA],
                    "BQML + Du Bois body-surface area",
                ),
            )
            lbm_kg = _janmahasatian_lbm_kg(float(weight_kg), float(height_m), sex)
            if lbm_kg is not None:
                factor = lbm_kg * 1000.0 / float(dose_bq)
                mappings.setdefault(
                    PET_UNIT_SUL,
                    PetLinearMapping(
                        bqml_mapping.scale * factor,
                        bqml_mapping.offset * factor,
                        PET_UNIT_LABELS[PET_UNIT_SUL],
                        "BQML + Janmahasatian lean body mass",
                    ),
                )

    if source_units == "BQML" and bqml_mapping is None and nonzero_intercept:
        dose_reason = "Cannot derive SUV from a nonzero PET rescale intercept"
    reasons: dict[str, str] = {}
    if PET_UNIT_KBQML not in mappings:
        reasons[PET_UNIT_KBQML] = "Requires native BQML or a reliable Real World Value Mapping"
    if PET_UNIT_SUV_BW not in mappings:
        reasons[PET_UNIT_SUV_BW] = dose_reason or "Requires BQML, valid body weight, dose and decay timing"
    if PET_UNIT_SUV_BSA not in mappings:
        reasons[PET_UNIT_SUV_BSA] = (
            "Requires adult-range height and weight plus reliable BQML dose/timing metadata"
        )
    if PET_UNIT_SUL not in mappings:
        reasons[PET_UNIT_SUL] = (
            "Requires sex, adult-range height and weight plus reliable BQML dose/timing metadata"
        )
    if PET_UNIT_PERCENT_ID_G not in mappings:
        reasons[PET_UNIT_PERCENT_ID_G] = "Requires an explicit reliable %ID/g Real World Value Mapping"

    options = tuple(
        PetUnitOption(
            unit=unit,
            label=(
                f"Source ({source_label})"
                if unit == PET_UNIT_SOURCE
                else mappings[unit].label if unit in mappings else PET_UNIT_LABELS[unit]
            ),
            available=unit in mappings,
            reason=None if unit in mappings else reasons.get(unit),
            provenance=mappings[unit].provenance if unit in mappings else None,
        )
        for unit in PET_UNIT_ORDER
    )
    tracer_name = _radiopharmaceutical_name(dataset)
    return PetQuantificationContext(
        source_units=source_units or "UNKNOWN",
        source_unit_label=source_label,
        suv_type=suv_type,
        mappings=mappings,
        unit_options=options,
        warnings=tuple(warnings),
        quantitative=any(unit in mappings for unit in PET_UNIT_ORDER[1:]),
        tracer_name=tracer_name,
        is_fdg=_is_fdg_name(tracer_name),
        support_status="unsupported" if unsupported_reason else "static-supported",
        support_reason=unsupported_reason,
        mapping_provenance=(
            mappings[next(iter(unit for unit in PET_UNIT_ORDER if unit in mappings and unit != PET_UNIT_SOURCE))].provenance
            if any(unit in mappings for unit in PET_UNIT_ORDER if unit != PET_UNIT_SOURCE)
            else mappings[PET_UNIT_SOURCE].provenance
        ),
        photometric_interpretation=photometric or None,
    )


def shared_pet_quantification_context(
    reference: PetQuantificationContext, frames: Iterable[PetQuantificationContext]
) -> PetQuantificationContext:
    """Select unit conversions representable by one affine on a series of source values."""
    frames = tuple(frames)
    if not frames:
        return reference
    unsupported = next((frame for frame in frames if frame.support_status == "unsupported"), None)
    if unsupported is not None:
        return unsupported

    mixed_source = any(frame.source_units != reference.source_units for frame in frames)
    reason = "PET calibration differs between source frames"
    mappings = dict(reference.mappings)
    for unit, mapping in reference.mappings.items():
        if unit == PET_UNIT_SOURCE:
            continue
        for frame in frames:
            other = frame.mappings.get(unit)
            if (mixed_source or other is None
                    or not isclose(other.scale, mapping.scale, rel_tol=1e-10)
                    or not isclose(other.offset, mapping.offset, rel_tol=1e-10, abs_tol=1e-12)):
                del mappings[unit]
                break
    if not mixed_source and len(mappings) == len(reference.mappings):
        return reference
    source_label = "mixed source units" if mixed_source else reference.source_unit_label
    if mixed_source:
        mappings[PET_UNIT_SOURCE] = replace(mappings[PET_UNIT_SOURCE], label=source_label)
    options = []
    for option in reference.unit_options:
        if option.unit == PET_UNIT_SOURCE and mixed_source:
            option = replace(option, label=f"Source ({source_label})")
        elif option.available and option.unit not in mappings:
            option = replace(option, available=False, reason=reason, provenance=None)
        options.append(option)
    preferred = next((unit for unit in PET_UNIT_ORDER[1:] if unit in mappings), PET_UNIT_SOURCE)
    return replace(reference, mappings=mappings, unit_options=tuple(options),
                   source_units="MIXED" if mixed_source else reference.source_units,
                   source_unit_label=source_label, quantitative=preferred != PET_UNIT_SOURCE,
                   warnings=(*reference.warnings, reason), mapping_provenance=mappings[preferred].provenance)


def apply_pet_mapping(volume: np.ndarray, mapping: PetLinearMapping) -> np.ndarray:
    source = np.asarray(volume, dtype=np.float32)
    if abs(mapping.scale - 1.0) <= 1e-12 and abs(mapping.offset) <= 1e-12:
        return source
    return source * np.float32(mapping.scale) + np.float32(mapping.offset)


def derive_pet_auto_range(volume: np.ndarray, unit: str) -> tuple[float, float]:
    finite = np.asarray(volume, dtype=np.float32)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    positive = finite[finite > 0.0]
    values = positive if positive.size else finite
    high = float(np.nanpercentile(values, 99.5))
    low = 0.0 if float(np.nanmin(finite)) >= 0.0 else float(np.nanpercentile(finite, 1.0))
    if not isfinite(high) or high <= low:
        high = low + 1.0
    return low, high


def derive_pet_control_range_max(auto_high: float, unit: str) -> float:
    """Return a stable UI control ceiling without changing the display ceiling."""
    high = float(auto_high) if isfinite(float(auto_high)) and float(auto_high) > 0 else 1.0
    normalized = normalize_pet_unit(unit)
    if normalized in {PET_UNIT_SUV_BW, PET_UNIT_SUV_BSA, PET_UNIT_SUL}:
        return max(30.0, high)

    exponent = floor(log10(high))
    magnitude = 10.0**exponent
    normalized_high = high / magnitude
    step = next((candidate for candidate in (1.0, 2.0, 5.0, 10.0) if normalized_high <= candidate), 10.0)
    ceiling = step * magnitude
    return max(high, ceiling, 1e-6)


def serialize_pet_unit_options(options: Iterable[PetUnitOption]) -> list[dict[str, object]]:
    return [
        {
            "unit": option.unit,
            "label": option.label,
            "available": option.available,
            "reason": option.reason,
            "provenance": option.provenance,
        }
        for option in options
    ]
