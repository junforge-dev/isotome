"""DICOM Structured Report (Enhanced SR / Comprehensive 3D SR) builder."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
import io
import math
import re
from typing import Callable, Sequence as TypingSequence
import unicodedata

from pydicom import dcmwrite
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import (
    Comprehensive3DSRStorage,
    EnhancedSRStorage,
    ExplicitVRLittleEndian,
    PYDICOM_IMPLEMENTATION_UID,
    generate_uid,
)

from isotome_core.errors import IsotomeValueError

MEASUREMENT_LABEL_VALUE_PATTERN = re.compile(
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*([^\s,;]*)"
)

_QUANTITATIVE_UNITS: dict[str, tuple[str, str]] = {
    "kBq/ml": ("kBq/ml", "kilobecquerel per milliliter"),
    "Bq/ml": ("Bq/ml", "becquerel per milliliter"),
    "g/ml (SUVbw)": ("g/ml", "gram per milliliter"),
    "g/ml (SUL, Janmahasatian)": ("g/ml", "gram per milliliter"),
    "cm²/ml (SUVbsa)": ("cm2/ml", "square centimeter per milliliter"),
    "%ID/g": ("%{ID}/g", "percent injected dose per gram"),
    "px2": ("{pixel}2", "square pixel"),
    "1": ("1", "no units"),
}

_STANDARD_UNITS: dict[str, tuple[str, str, str]] = {
    "": ("1", "UCUM", "no units"),
    "mm": ("mm", "UCUM", "millimeter"),
    "cm": ("cm", "UCUM", "centimeter"),
    "m": ("m", "UCUM", "meter"),
    "mm2": ("mm2", "UCUM", "square millimeter"),
    "cm2": ("cm2", "UCUM", "square centimeter"),
    "deg": ("deg", "UCUM", "degree"),
    "degree": ("deg", "UCUM", "degree"),
    "degrees": ("deg", "UCUM", "degree"),
    "px": ("{pixel}", "UCUM", "pixel"),
    "pixel": ("{pixel}", "UCUM", "pixel"),
    "pixels": ("{pixel}", "UCUM", "pixel"),
    "%": ("%", "UCUM", "percent"),
    "hu": ("[hnsf'U]", "UCUM", "Hounsfield unit"),
}

_COPIED_REFERENCE_TAGS = (
    "PatientName",
    "PatientID",
    "TypeOfPatientID",
    "IssuerOfPatientID",
    "IssuerOfPatientIDQualifiersSequence",
    "PatientBirthDate",
    "PatientSex",
    "StudyInstanceUID",
    "StudyID",
    "AccessionNumber",
    "StudyDate",
    "StudyTime",
    "ReferringPhysicianName",
    "InstitutionName",
)


@dataclass(frozen=True)
class SrQuantity:
    """Explicit numeric measurement quantity exported inside a Measurement Group."""

    name: str
    value: float
    unit: str | None = None


@dataclass(frozen=True)
class SrMeasurement:
    """Canonical measurement payload for DICOM Structured Report encoding."""

    measurement_id: str
    tool_type: str
    points: tuple[tuple[float, float], ...] = ()
    label_lines: tuple[str, ...] = ()
    graphic_points: tuple[tuple[float, float], ...] | None = None
    patient_points: tuple[tuple[float, float, float], ...] | None = None
    frame_of_reference_uid: str | None = None
    quantities: tuple[SrQuantity, ...] | None = None


@dataclass(frozen=True)
class SrDocumentMetadata:
    """Host-configurable DICOM SR provenance and private coding scheme."""

    manufacturer: str = "Isotome"
    series_description: str = "Isotome Measurement Report"
    coding_scheme: str = "99ISOTOME"
    series_number: int = 1001
    instance_number: int = 1


def build_measurement_sr_bytes(
    measurements: TypingSequence[SrMeasurement],
    reference_dataset: Dataset | None,
    *,
    reference_size: tuple[int, int] | None = None,
    metadata: SrDocumentMetadata = SrDocumentMetadata(),
    curve_flattener: Callable[[tuple[tuple[float, float], ...]], tuple[tuple[float, float], ...]] | None = None,
    timestamp: datetime | None = None,
) -> bytes:
    """Serialize measurements into a Part-10 Enhanced SR or Comprehensive 3D SR byte buffer."""
    items = list(measurements)
    if not items:
        raise IsotomeValueError("sr.noMeasurements", message="No measurements available for DICOM SR export")

    now = timestamp or datetime.now()
    sop_class = Comprehensive3DSRStorage if any(item.patient_points for item in items) else EnhancedSRStorage

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = sop_class
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID

    dataset = Dataset()
    dataset.file_meta = file_meta

    if reference_dataset is not None:
        for attribute in _COPIED_REFERENCE_TAGS:
            value = getattr(reference_dataset, attribute, None)
            if value not in (None, ""):
                setattr(dataset, attribute, deepcopy(value))

    # Type 2 elements are required even when their source values are unknown.
    for attribute in ("PatientName", "PatientID", "PatientBirthDate", "PatientSex",
                      "StudyID", "AccessionNumber", "ReferringPhysicianName", "StudyDate", "StudyTime"):
        if attribute not in dataset:
            setattr(dataset, attribute, "")
    dataset.ReferencedPerformedProcedureStepSequence = Sequence([])
    dataset.PerformedProcedureCodeSequence = Sequence([])

    content_date = now.strftime("%Y%m%d")
    content_time = now.strftime("%H%M%S")
    dataset.SpecificCharacterSet = "ISO_IR 192"
    dataset.SOPClassUID = sop_class
    dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    dataset.StudyInstanceUID = getattr(dataset, "StudyInstanceUID", None) or generate_uid()
    dataset.SeriesInstanceUID = generate_uid()
    dataset.Modality = "SR"
    dataset.SeriesNumber = metadata.series_number
    dataset.InstanceNumber = metadata.instance_number
    dataset.SeriesDescription = metadata.series_description
    dataset.Manufacturer = metadata.manufacturer
    dataset.ContentDate = content_date
    dataset.ContentTime = content_time
    dataset.InstanceCreationDate = content_date
    dataset.InstanceCreationTime = content_time
    dataset.CompletionFlag = "COMPLETE"
    dataset.VerificationFlag = "UNVERIFIED"
    dataset.ValueType = "CONTAINER"
    dataset.ContinuityOfContent = "SEPARATE"
    dataset.ConceptNameCodeSequence = _code_sequence("126000", "DCM", "Imaging Measurement Report")

    referenced_sop = _build_referenced_sop_item(reference_dataset)
    evidence_sequence = _build_current_requested_evidence_sequence(reference_dataset, referenced_sop)
    if evidence_sequence is not None:
        dataset.CurrentRequestedProcedureEvidenceSequence = evidence_sequence

    resolved_size = _resolve_sr_graphic_reference_size(reference_size, reference_dataset)
    dataset.ContentSequence = Sequence(
        [
            _build_sr_measurement_group_item(
                measurement,
                index=index,
                reference_size=resolved_size,
                referenced_sop=referenced_sop,
                coding_scheme=metadata.coding_scheme,
                curve_flattener=curve_flattener,
            )
            for index, measurement in enumerate(items, start=1)
        ]
    )

    output = io.BytesIO()
    dcmwrite(output, dataset, enforce_file_format=True)
    return output.getvalue()


def _build_sr_measurement_group_item(
    measurement: SrMeasurement,
    *,
    index: int,
    reference_size: tuple[int, int],
    referenced_sop: Dataset | None,
    coding_scheme: str,
    curve_flattener: Callable[[tuple[tuple[float, float], ...]], tuple[tuple[float, float], ...]] | None,
) -> Dataset:
    group = Dataset()
    group.RelationshipType = "CONTAINS"
    group.ValueType = "CONTAINER"
    group.ContinuityOfContent = "SEPARATE"
    group.ConceptNameCodeSequence = _code_sequence("125007", "DCM", "Measurement Group")

    content_items: list[Dataset] = [
        _build_text_content_item("MEAS_INDEX", coding_scheme, "Measurement Index", str(index)),
        _build_text_content_item("MEAS_ID", coding_scheme, "Measurement ID", measurement.measurement_id),
        _build_text_content_item("MEAS_TOOL", coding_scheme, "Measurement Tool", measurement.tool_type),
    ]

    graphic_item = _build_spatial_coordinate_content_item(
        measurement,
        reference_size,
        referenced_sop,
        coding_scheme=coding_scheme,
        curve_flattener=curve_flattener,
    )
    if graphic_item is not None:
        content_items.append(graphic_item)

    for label in measurement.label_lines:
        clean_label = str(label).strip()
        if clean_label:
            content_items.append(_build_text_content_item("MEAS_LABEL", coding_scheme, "Measurement Label", clean_label))
            if measurement.quantities is None:
                numeric_item = _build_numeric_content_item(clean_label, coding_scheme=coding_scheme)
                if numeric_item is not None:
                    content_items.append(numeric_item)

    for quantity in measurement.quantities or ():
        value = _measured_value(quantity.value, quantity.unit, coding_scheme)
        numeric = Dataset()
        numeric.RelationshipType = "CONTAINS"
        numeric.ValueType = "NUM"
        numeric.ConceptNameCodeSequence = (
            _code_sequence("131191004", "SCT", "Perimeter")
            if quantity.name.strip().casefold() == "perimeter"
            else _private_code_sequence(quantity.name, coding_scheme=coding_scheme)
        )
        numeric.MeasuredValueSequence = Sequence([value])
        content_items.append(numeric)

    group.ContentSequence = Sequence(content_items)
    return group


def _build_spatial_coordinate_content_item(
    measurement: SrMeasurement,
    reference_size: tuple[int, int],
    referenced_sop: Dataset | None,
    *,
    coding_scheme: str,
    curve_flattener: Callable[[tuple[tuple[float, float], ...]], tuple[tuple[float, float], ...]] | None,
) -> Dataset | None:
    graphic_type, graphic_data = _build_sr_graphic_data(
        measurement, reference_size, curve_flattener=curve_flattener
    )
    if graphic_type is None or not graphic_data:
        return None

    item = Dataset()
    item.RelationshipType = "CONTAINS"
    item.ValueType = "SCOORD3D" if measurement.patient_points else "SCOORD"
    item.ConceptNameCodeSequence = _code_sequence("MEAS_GEOM", coding_scheme, "Measurement Geometry")
    item.GraphicType = graphic_type
    item.GraphicData = graphic_data
    if measurement.patient_points:
        item.ReferencedFrameOfReferenceUID = measurement.frame_of_reference_uid
    elif referenced_sop is not None:
        image = Dataset()
        image.RelationshipType = "SELECTED FROM"
        image.ValueType = "IMAGE"
        image.ReferencedSOPSequence = Sequence([deepcopy(referenced_sop)])
        item.ContentSequence = Sequence([image])
    return item


def _build_sr_graphic_data(
    measurement: SrMeasurement,
    reference_size: tuple[int, int],
    *,
    curve_flattener: Callable[[tuple[tuple[float, float], ...]], tuple[tuple[float, float], ...]] | None,
) -> tuple[str | None, list[float]]:
    explicit = measurement.patient_points or measurement.graphic_points
    if explicit:
        return "POINT" if len(explicit) == 1 else "POLYLINE", [v for point in explicit for v in point]
    columns, rows = reference_size
    raw_points = [
        _normalized_point_to_pixel(point[0], point[1], columns, rows)
        for point in measurement.points
    ]
    points = [point for point in raw_points if point is not None]
    if not points:
        return None, []
    if len(points) == 1:
        return "POINT", [points[0][0], points[0][1]]

    if measurement.tool_type == "rect" and len(points) >= 2:
        (x1, y1), (x2, y2) = points[0], points[1]
        points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)]
    elif measurement.tool_type == "ellipse" and len(points) >= 2:
        points = _ellipse_outline_points(points[0], points[1])
    elif measurement.tool_type == "curve" and curve_flattener is not None:
        points = list(curve_flattener(tuple(points)))
    elif measurement.tool_type == "freeform" and len(points) > 2 and points[0] != points[-1]:
        points = [*points, points[0]]

    return "POLYLINE", [coordinate for point in points for coordinate in point]


def _normalized_point_to_pixel(raw_x: object, raw_y: object, columns: int, rows: int) -> tuple[float, float] | None:
    try:
        x = float(raw_x)
        y = float(raw_y)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    px = min(max(x, 0.0), 1.0) * max(float(columns - 1), 1.0)
    py = min(max(y, 0.0), 1.0) * max(float(rows - 1), 1.0)
    return px, py


def _ellipse_outline_points(
    first_corner: tuple[float, float],
    opposite_corner: tuple[float, float],
    *,
    segments: int = 32,
) -> list[tuple[float, float]]:
    x1, y1 = first_corner
    x2, y2 = opposite_corner
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    radius_x = abs(x2 - x1) / 2.0
    radius_y = abs(y2 - y1) / 2.0
    points = [
        (
            center_x + radius_x * math.cos((2.0 * math.pi * index) / segments),
            center_y + radius_y * math.sin((2.0 * math.pi * index) / segments),
        )
        for index in range(segments)
    ]
    return [*points, points[0]]


def _measured_value(number: float, unit: str | None, coding_scheme: str) -> Dataset:
    """Preserve the double and fit the corresponding DS in its 16-byte field."""
    number = float(number)
    if not math.isfinite(number):
        raise IsotomeValueError("sr.invalidQuantity", message="SR measurement must be finite")

    # A sign, a leading zero or a three-digit exponent can push .12g past
    # the DS limit. Rounding near the largest double can also overflow.
    for precision in range(12, 0, -1):
        text = format(number, f".{precision}g")
        if len(text) <= 16 and math.isfinite(float(text)):
            value = Dataset()
            value.NumericValue = text
            value.FloatingPointValue = number
            value.MeasurementUnitsCodeSequence = _unit_code_sequence(unit, coding_scheme=coding_scheme)
            return value
    raise IsotomeValueError("sr.invalidQuantity", message="SR measurement cannot be represented")


def _build_numeric_content_item(label: str, *, coding_scheme: str) -> Dataset | None:
    match = MEASUREMENT_LABEL_VALUE_PATTERN.search(label)
    if match is None:
        return None

    value_text, unit_text = match.groups()
    try:
        numeric_value = float(value_text)
    except ValueError:
        return None

    concept_name = label[: match.start()].strip(" :-") or "Measurement Value"
    if not math.isfinite(numeric_value):
        return None
    measured_value = _measured_value(numeric_value, unit_text, coding_scheme)

    item = Dataset()
    item.RelationshipType = "CONTAINS"
    item.ValueType = "NUM"
    item.ConceptNameCodeSequence = _private_code_sequence(concept_name, coding_scheme=coding_scheme)
    item.MeasuredValueSequence = Sequence([measured_value])
    return item


def _build_text_content_item(code_value: str, coding_scheme: str, code_meaning: str, text: str) -> Dataset:
    item = Dataset()
    item.RelationshipType = "CONTAINS"
    item.ValueType = "TEXT"
    item.ConceptNameCodeSequence = _code_sequence(code_value, coding_scheme, code_meaning)
    item.TextValue = str(text)
    return item


def _private_code_sequence(code_meaning: str, *, coding_scheme: str) -> Sequence:
    normalized = unicodedata.normalize("NFKD", code_meaning).encode("ascii", "ignore").decode("ascii")
    words = re.findall(r"[A-Za-z0-9]+", normalized.upper())
    code_value = "_".join(words)[:16].strip("_") or "MEAS_VALUE"
    return _code_sequence(code_value, coding_scheme, code_meaning[:64] or "Measurement Value")


def _unit_code_sequence(unit_text: str | None, *, coding_scheme: str) -> Sequence:
    from isotome_core.pixel_calibration import report_unit_code
    if code := report_unit_code(unit_text):
        return _code_sequence(*code)
    if unit_text in _QUANTITATIVE_UNITS:
        code, meaning = _QUANTITATIVE_UNITS[unit_text]
        return _code_sequence(code, "UCUM", meaning)
    normalized = _normalize_unit_text(unit_text)
    code_value, scheme, code_meaning = _STANDARD_UNITS.get(
        normalized, (normalized or "1", coding_scheme, unit_text or "no units")
    )
    return _code_sequence(code_value[:16], scheme, code_meaning[:64])


def _normalize_unit_text(unit_text: str | None) -> str:
    # Degree symbol is dropped by ASCII NFKD transliteration; preserve UCUM "deg".
    source = (unit_text or "").replace("°", "deg")
    normalized = unicodedata.normalize("NFKD", source).encode("ascii", "ignore").decode("ascii")
    normalized = normalized.strip().strip(".").lower().replace("^2", "2")
    if normalized.startswith("sq") and len(normalized) > 2:
        return f"{normalized[2:]}2"
    return normalized


def _code_sequence(code_value: str, coding_scheme: str, code_meaning: str) -> Sequence:
    code_item = Dataset()
    code_item.CodeValue = code_value
    code_item.CodingSchemeDesignator = coding_scheme
    code_item.CodeMeaning = code_meaning
    return Sequence([code_item])


def _build_referenced_sop_item(reference_dataset: Dataset | None) -> Dataset | None:
    if reference_dataset is None:
        return None
    sop_class_uid = getattr(reference_dataset, "SOPClassUID", None)
    sop_instance_uid = getattr(reference_dataset, "SOPInstanceUID", None)
    if not sop_class_uid or not sop_instance_uid:
        return None

    item = Dataset()
    item.ReferencedSOPClassUID = sop_class_uid
    item.ReferencedSOPInstanceUID = sop_instance_uid
    return item


def _build_current_requested_evidence_sequence(
    reference_dataset: Dataset | None,
    referenced_sop: Dataset | None,
) -> Sequence | None:
    if reference_dataset is None or referenced_sop is None:
        return None

    study_uid = getattr(reference_dataset, "StudyInstanceUID", None)
    series_uid = getattr(reference_dataset, "SeriesInstanceUID", None)
    if not study_uid or not series_uid:
        return None

    series_item = Dataset()
    series_item.SeriesInstanceUID = series_uid
    series_item.ReferencedSOPSequence = Sequence([deepcopy(referenced_sop)])

    study_item = Dataset()
    study_item.StudyInstanceUID = study_uid
    study_item.ReferencedSeriesSequence = Sequence([series_item])
    return Sequence([study_item])


def _resolve_sr_graphic_reference_size(
    fallback_size: tuple[int, int] | None, reference_dataset: Dataset | None
) -> tuple[int, int]:
    columns = _positive_int(getattr(reference_dataset, "Columns", None) if reference_dataset else None)
    rows = _positive_int(getattr(reference_dataset, "Rows", None) if reference_dataset else None)
    fallback_cols = _positive_int(fallback_size[0]) if fallback_size else None
    fallback_rows = _positive_int(fallback_size[1]) if fallback_size else None
    return columns or fallback_cols or 1, rows or fallback_rows or 1


def _positive_int(value: object) -> int | None:
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None
