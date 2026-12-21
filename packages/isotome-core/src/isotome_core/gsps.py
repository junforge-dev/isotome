"""Pure-pydicom DICOM Grayscale Softcopy Presentation State (GSPS) read & write."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
import io
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from pydicom import dcmwrite
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import (
    ExplicitVRLittleEndian,
    GrayscaleSoftcopyPresentationStateStorage,
    PYDICOM_IMPLEMENTATION_UID,
    generate_uid,
)

from isotome_core.errors import IsotomeValueError
from isotome_core.model.dicom_types import VoiLut

GSPS_SOP_CLASS_UIDS = frozenset({str(GrayscaleSoftcopyPresentationStateStorage)})
GSPS_MEASUREMENT_LAYER = "MEASURE"
GSPS_ANNOTATION_LAYER = "ANNOT"
MEASUREMENT_LAYER_NAMES = frozenset({"MEASURE", "MEASUREMENT", "MEASUREMENTS"})
ANNOTATION_LAYER_NAMES = frozenset({"ANNOT", "ANNOTATION", "ANNOTATIONS"})


@dataclass(frozen=True, slots=True)
class GspsPoint:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class GspsMeasurement:
    measurement_id: str
    tool_type: str
    points: tuple[GspsPoint, ...]
    label_lines: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GspsAnnotation:
    annotation_id: str
    tool_type: str
    points: tuple[GspsPoint, ...]
    text: str = ""
    color: str = "#ffd166"
    size: str = "md"


@dataclass(frozen=True, slots=True)
class GspsPresentationState:
    path: Path
    sop_instance_uid: str | None
    referenced_sop_instance_uid: str
    measurements: tuple[GspsMeasurement, ...] = ()
    annotations: tuple[GspsAnnotation, ...] = ()


@dataclass(frozen=True, slots=True)
class GspsOverlayInput:
    """Normalized or explicit pixel graphic item to encode into GSPS."""

    overlay_id: str
    tool_type: str
    points: tuple[tuple[float, float], ...] = ()
    graphic_points: tuple[tuple[float, float], ...] | None = None
    label_lines: tuple[str, ...] = ()
    text: str = ""


def is_gsps_dataset(dataset: Any) -> bool:
    """Return True when a DICOM dataset represents a Grayscale Softcopy Presentation State."""
    sop_class_uid = str(getattr(dataset, "SOPClassUID", "") or "").strip()
    modality = str(getattr(dataset, "Modality", "") or "").strip().upper()
    return sop_class_uid in GSPS_SOP_CLASS_UIDS or modality == "PR"


def parse_gsps_dataset(
    dataset: Any,
    path: Path,
    *,
    pixel_center: float = 0.5,
) -> list[GspsPresentationState]:
    """Parse image-wide GSPS overlays into records keyed by referenced SOPInstanceUID."""
    records_by_sop_uid: dict[str, dict[str, list[Any]]] = {}
    series_references = [
        image
        for series in _sequence_items(getattr(dataset, "ReferencedSeriesSequence", None))
        for image in _sequence_items(getattr(series, "ReferencedImageSequence", None))
    ]
    default_sop_uids, restricted_sop_uids = _image_sop_uids(series_references)
    state_scope = set(default_sop_uids) if default_sop_uids or restricted_sop_uids else None
    gsps_sop_uid = _safe_text(getattr(dataset, "SOPInstanceUID", None))

    for annotation_index, annotation_item in enumerate(
        _sequence_items(getattr(dataset, "GraphicAnnotationSequence", None))
    ):
        image_references = _sequence_items(
            getattr(annotation_item, "ReferencedImageSequence", None)
        )
        if image_references:
            sop_uids, _ = _image_sop_uids(image_references)
            # A graphic narrows the state's scope. Older files may supply only graphic references.
            if state_scope is not None:
                sop_uids = tuple(uid for uid in sop_uids if uid in state_scope)
        else:
            sop_uids = default_sop_uids
        if not sop_uids:
            continue

        layer_name = _safe_text(getattr(annotation_item, "GraphicLayer", None)).upper()
        text_records = _collect_text_records(annotation_item, pixel_center)
        graphic_records = _collect_graphic_records(annotation_item, pixel_center)
        measurements = []
        annotations = []

        for graphic_index, graphic in enumerate(graphic_records):
            text = text_records[graphic_index].text if graphic_index < len(text_records) else ""
            overlay_id = _build_overlay_id(gsps_sop_uid, annotation_index, graphic_index)
            if layer_name in ANNOTATION_LAYER_NAMES:
                annotation = _build_annotation_record(overlay_id, graphic.points, text)
                if annotation is not None:
                    annotations.append(annotation)
                continue

            measurement = _build_measurement_record(overlay_id, graphic, text)
            if measurement is not None:
                measurements.append(measurement)

        for text_index, text_record in enumerate(
            text_records[len(graphic_records):], start=len(graphic_records)
        ):
            annotation = _build_text_only_annotation_record(
                _build_overlay_id(gsps_sop_uid, annotation_index, text_index),
                text_record,
            )
            if annotation is not None:
                annotations.append(annotation)

        for uid in sop_uids:
            target = records_by_sop_uid.setdefault(uid, {"measurements": [], "annotations": []})
            target["measurements"].extend(measurements)
            target["annotations"].extend(annotations)

    return [
        GspsPresentationState(
            path=path,
            sop_instance_uid=gsps_sop_uid or None,
            referenced_sop_instance_uid=sop_uid,
            measurements=tuple(value["measurements"]),
            annotations=tuple(value["annotations"]),
        )
        for sop_uid, value in records_by_sop_uid.items()
        if value["measurements"] or value["annotations"]
    ]


def build_gsps_dicom_bytes(
    *,
    measurements: Iterable[GspsOverlayInput],
    annotations: Iterable[GspsOverlayInput],
    reference_dataset: Dataset | None,
    voi_lut: VoiLut | None = None,
    fallback_size: tuple[int, int] = (1, 1),
    manufacturer: str = "Isotome",
    content_label: str = "ISOTOME",
    content_description: str = "Isotome annotations and measurements",
    content_creator_name: str = "Isotome",
    series_description: str = "Isotome Presentation State",
    implementation_version_name: str = "RF_GSPS_2",
    curve_sampler: Callable[[tuple[tuple[float, float], ...]], Iterable[tuple[float, float]]] | None = None,
) -> bytes:
    """Encode a canonical PS3.3 GSPS dataset for a single reference DICOM image."""
    measurement_list = list(measurements)
    annotation_list = list(annotations)
    if not measurement_list and not annotation_list:
        raise IsotomeValueError("gsps.empty_overlays")

    referenced_sop = _build_referenced_sop_item(reference_dataset)
    if reference_dataset is None or referenced_sop is None:
        raise IsotomeValueError("gsps.missing_reference")

    study_uid = getattr(reference_dataset, "StudyInstanceUID", None)
    series_uid = getattr(reference_dataset, "SeriesInstanceUID", None)
    if not study_uid or not series_uid:
        raise IsotomeValueError("gsps.missing_study_or_series_uid")

    columns = _positive_int(getattr(reference_dataset, "Columns", None)) or _positive_int(fallback_size[0]) or 1
    rows = _positive_int(getattr(reference_dataset, "Rows", None)) or _positive_int(fallback_size[1]) or 1
    reference_size = (columns, rows)

    now = datetime.now()
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = GrayscaleSoftcopyPresentationStateStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID
    file_meta.ImplementationVersionName = implementation_version_name

    dataset = Dataset()
    dataset.file_meta = file_meta
    for attribute in (
        "PatientName",
        "PatientID",
        "TypeOfPatientID",
        "IssuerOfPatientID",
        "IssuerOfPatientIDQualifiersSequence",
        "PatientBirthDate",
        "PatientSex",
        "StudyID",
        "AccessionNumber",
        "StudyDate",
        "StudyTime",
        "ReferringPhysicianName",
        "InstitutionName",
    ):
        value = getattr(reference_dataset, attribute, None)
        if value not in (None, ""):
            setattr(dataset, attribute, deepcopy(value))

    dataset.SpecificCharacterSet = "ISO_IR 192"
    dataset.SOPClassUID = GrayscaleSoftcopyPresentationStateStorage
    dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    dataset.StudyInstanceUID = study_uid
    dataset.SeriesInstanceUID = generate_uid()
    dataset.Modality = "PR"
    dataset.SeriesNumber = 1002
    dataset.InstanceNumber = 1
    dataset.SeriesDescription = series_description
    dataset.Manufacturer = manufacturer
    dataset.PresentationCreationDate = now.strftime("%Y%m%d")
    dataset.PresentationCreationTime = now.strftime("%H%M%S")
    dataset.ContentLabel = content_label
    dataset.ContentDescription = content_description
    dataset.ContentCreatorName = content_creator_name
    dataset.PresentationLUTShape = "IDENTITY"

    series_item = Dataset()
    series_item.SeriesInstanceUID = series_uid
    series_item.ReferencedImageSequence = Sequence([deepcopy(referenced_sop)])
    dataset.ReferencedSeriesSequence = Sequence([series_item])

    if voi_lut is not None:
        # Expand the displayed gray levels exactly. OW also fits a 65536-entry
        # table in explicit VR, where US has a 16-bit value length.
        table = Dataset()
        values = np.frombuffer(voi_lut.values, dtype=np.uint8).astype("<u2") * 257
        descriptor = [values.size % 65536, voi_lut.first, 16]
        table.add_new(0x00283002, "SS" if voi_lut.first < 0 else "US", descriptor)
        table.add_new(0x00283006, "OW", values.tobytes())
        voi = Dataset()
        voi.VOILUTSequence = Sequence([table])
        voi.ReferencedImageSequence = Sequence([deepcopy(referenced_sop)])
        dataset.SoftcopyVOILUTSequence = Sequence([voi])
        if getattr(reference_dataset, "PhotometricInterpretation", "") == "MONOCHROME1":
            dataset.PresentationLUTShape = "INVERSE"
        for attr in ("RescaleSlope", "RescaleIntercept", "RescaleType", "ModalityLUTSequence"):
            if hasattr(reference_dataset, attr):
                setattr(dataset, attr, deepcopy(getattr(reference_dataset, attr)))

    area_item = Dataset()
    area_item.ReferencedImageSequence = Sequence([deepcopy(referenced_sop)])
    area_item.DisplayedAreaTopLeftHandCorner = [1, 1]
    area_item.DisplayedAreaBottomRightHandCorner = [columns, rows]
    area_item.PresentationSizeMode = "SCALE TO FIT"
    dataset.DisplayedAreaSelectionSequence = Sequence([area_item])

    layers = []
    for layer_name, order in ((GSPS_MEASUREMENT_LAYER, 1), (GSPS_ANNOTATION_LAYER, 2)):
        layer_item = Dataset()
        layer_item.GraphicLayer = layer_name
        layer_item.GraphicLayerOrder = order
        layers.append(layer_item)
    dataset.GraphicLayerSequence = Sequence(layers)

    items: list[Dataset] = []
    m_item = _build_measurement_annotation_item(measurement_list, reference_size, referenced_sop, curve_sampler)
    if m_item is not None:
        items.append(m_item)
    a_item = _build_free_annotation_item(annotation_list, reference_size, referenced_sop, curve_sampler)
    if a_item is not None:
        items.append(a_item)
    dataset.GraphicAnnotationSequence = Sequence(items)

    output = io.BytesIO()
    dcmwrite(output, dataset, enforce_file_format=True)
    return output.getvalue()


@dataclass(frozen=True, slots=True)
class _TextRecord:
    text: str
    anchor: GspsPoint | None


@dataclass(frozen=True, slots=True)
class _GraphicRecord:
    graphic_type: str
    points: tuple[GspsPoint, ...]


def _build_overlay_id(gsps_sop_uid: str, annotation_index: int, item_index: int) -> str:
    return f"{gsps_sop_uid or 'gsps'}:{annotation_index}:{item_index}"


def _build_measurement_record(overlay_id: str, graphic: _GraphicRecord, text: str) -> GspsMeasurement | None:
    tool_type, points = _resolve_measurement_tool_and_points(graphic)
    if tool_type is None or len(points) < 2:
        return None
    label_lines = tuple(line.strip() for line in text.splitlines() if line.strip())
    return GspsMeasurement(
        measurement_id=f"gsps-measure-{overlay_id}",
        tool_type=tool_type,
        points=points,
        label_lines=label_lines,
    )


def _build_annotation_record(
    overlay_id: str, points: tuple[GspsPoint, ...], text: str
) -> GspsAnnotation | None:
    if len(points) < 2:
        return None
    return GspsAnnotation(
        annotation_id=f"gsps-annotation-{overlay_id}",
        tool_type="arrow",
        points=(points[0], points[-1]),
        text=text,
    )


def _build_text_only_annotation_record(overlay_id: str, text_record: _TextRecord) -> GspsAnnotation | None:
    if not text_record.text or text_record.anchor is None:
        return None
    anchor = text_record.anchor
    return GspsAnnotation(
        annotation_id=f"gsps-text-{overlay_id}",
        tool_type="arrow",
        points=(anchor, GspsPoint(anchor.x + 1.0, anchor.y + 1.0)),
        text=text_record.text,
    )


def _resolve_measurement_tool_and_points(
    graphic: _GraphicRecord,
) -> tuple[str | None, tuple[GspsPoint, ...]]:
    points = graphic.points
    if len(points) < 2:
        return None, ()
    if graphic.graphic_type in {"ELLIPSE", "CIRCLE"}:
        return "ellipse", _bbox_diagonal_points(points)
    if graphic.graphic_type != "POLYLINE":
        return None, ()
    if len(points) == 2:
        return "line", points
    if points[0] != points[-1]:
        return "polyline", points
    if _is_axis_aligned_closed_rectangle(points):
        return "rect", (points[0], points[2])
    return "freeform", points


def _bbox_diagonal_points(points: tuple[GspsPoint, ...]) -> tuple[GspsPoint, ...]:
    return (
        GspsPoint(min(p.x for p in points), min(p.y for p in points)),
        GspsPoint(max(p.x for p in points), max(p.y for p in points)),
    )


def _is_axis_aligned_closed_rectangle(points: tuple[GspsPoint, ...]) -> bool:
    if len(points) != 5:
        return False
    if abs(points[0].x - points[-1].x) > 1e-3 or abs(points[0].y - points[-1].y) > 1e-3:
        return False
    return len({round(p.x, 3) for p in points[:-1]}) == 2 and len({round(p.y, 3) for p in points[:-1]}) == 2


def _collect_graphic_records(annotation_item: Any, pixel_center: float) -> list[_GraphicRecord]:
    records: list[_GraphicRecord] = []
    for graphic_item in _sequence_items(getattr(annotation_item, "GraphicObjectSequence", None)):
        units = _safe_text(getattr(graphic_item, "GraphicAnnotationUnits", None)).upper()
        if units and units != "PIXEL":
            continue
        graphic_type = _safe_text(getattr(graphic_item, "GraphicType", None)).upper()
        graphic_data = _numeric_list(getattr(graphic_item, "GraphicData", None))
        if len(graphic_data) < 2:
            continue
        points = tuple(
            GspsPoint(float(graphic_data[idx]) - pixel_center, float(graphic_data[idx + 1]) - pixel_center)
            for idx in range(0, len(graphic_data) - 1, 2)
        )
        if points:
            records.append(_GraphicRecord(graphic_type=graphic_type, points=points))
    return records


def _collect_text_records(annotation_item: Any, pixel_center: float) -> list[_TextRecord]:
    records: list[_TextRecord] = []
    for text_item in _sequence_items(getattr(annotation_item, "TextObjectSequence", None)):
        text = _safe_text(getattr(text_item, "UnformattedTextValue", None))
        if not text:
            continue
        anchor = None
        units = _safe_text(getattr(text_item, "AnchorPointAnnotationUnits", None)).upper()
        anchor_data = _numeric_list(getattr(text_item, "AnchorPoint", None))
        if (not units or units == "PIXEL") and len(anchor_data) >= 2:
            anchor = GspsPoint(float(anchor_data[0]) - pixel_center, float(anchor_data[1]) - pixel_center)
        records.append(_TextRecord(text=text, anchor=anchor))
    return records


def _image_sop_uids(references: Iterable[Any]) -> tuple[tuple[str, ...], set[str]]:
    whole_images: dict[str, None] = {}
    frame_restricted = set()
    for item in references:
        uid = _safe_text(getattr(item, "ReferencedSOPInstanceUID", None))
        if not uid:
            continue
        if getattr(item, "ReferencedFrameNumber", None) is None:
            whole_images[uid] = None
        else:
            frame_restricted.add(uid)
    # The SOP-level return type cannot represent a subset of an image's frames.
    return tuple(whole_images), frame_restricted.difference(whole_images)


def _build_measurement_annotation_item(
    measurements: list[GspsOverlayInput],
    reference_size: tuple[int, int],
    referenced_sop: Dataset,
    curve_sampler: Callable[[tuple[tuple[float, float], ...]], Iterable[tuple[float, float]]] | None,
) -> Dataset | None:
    graphic_objects = []
    text_objects = []
    for item in measurements:
        graphic = (
            _explicit_graphic_object(item.graphic_points)
            if item.graphic_points
            else _build_graphic_object(item.tool_type, item.points, reference_size, curve_sampler)
        )
        if graphic is not None:
            graphic_objects.append(graphic)
        label = "\n".join(line for line in item.label_lines if line.strip()).strip()
        anchor = item.graphic_points[-1] if item.graphic_points else _resolve_text_anchor(item.points, reference_size)
        if label and anchor is not None:
            text_objects.append(_build_text_object(label, anchor))
    return _build_graphic_annotation_item(
        GSPS_MEASUREMENT_LAYER, referenced_sop, graphic_objects=graphic_objects, text_objects=text_objects
    )


def _build_free_annotation_item(
    annotations: list[GspsOverlayInput],
    reference_size: tuple[int, int],
    referenced_sop: Dataset,
    curve_sampler: Callable[[tuple[tuple[float, float], ...]], Iterable[tuple[float, float]]] | None,
) -> Dataset | None:
    graphic_objects = []
    text_objects = []
    for item in annotations:
        graphic = (
            _explicit_graphic_object(item.graphic_points)
            if item.graphic_points
            else _build_graphic_object(item.tool_type, item.points, reference_size, curve_sampler)
        )
        if graphic is not None:
            graphic_objects.append(graphic)
        anchor = item.graphic_points[-1] if item.graphic_points else _resolve_text_anchor(item.points, reference_size)
        text = item.text.strip()
        if text and anchor is not None:
            text_objects.append(_build_text_object(text, anchor))
    return _build_graphic_annotation_item(
        GSPS_ANNOTATION_LAYER, referenced_sop, graphic_objects=graphic_objects, text_objects=text_objects
    )


def _build_graphic_annotation_item(
    layer_name: str,
    referenced_sop: Dataset,
    *,
    graphic_objects: list[Dataset],
    text_objects: list[Dataset],
) -> Dataset | None:
    if not graphic_objects and not text_objects:
        return None
    item = Dataset()
    item.GraphicLayer = layer_name
    item.ReferencedImageSequence = Sequence([deepcopy(referenced_sop)])
    if graphic_objects:
        item.GraphicObjectSequence = Sequence(graphic_objects)
    if text_objects:
        item.TextObjectSequence = Sequence(text_objects)
    return item


def _explicit_graphic_object(points: Iterable[tuple[float, float]]) -> Dataset:
    point_list = list(points)
    item = Dataset()
    item.GraphicAnnotationUnits = "PIXEL"
    item.GraphicDimensions = 2
    item.NumberOfGraphicPoints = len(point_list)
    item.GraphicData = [v for point in point_list for v in point]
    item.GraphicType = "POINT" if len(point_list) == 1 else "POLYLINE"
    item.GraphicFilled = "N"
    return item


def _build_graphic_object(
    tool_type: str,
    points: tuple[tuple[float, float], ...],
    reference_size: tuple[int, int],
    curve_sampler: Callable[[tuple[tuple[float, float], ...]], Iterable[tuple[float, float]]] | None,
) -> Dataset | None:
    columns, rows = reference_size
    pixel_points = [
        p for point in points if (p := _normalized_point_to_pixel(point, columns, rows)) is not None
    ]
    if not pixel_points:
        return None
    if len(pixel_points) == 1:
        graphic_type, graphic_data = "POINT", [pixel_points[0][0], pixel_points[0][1]]
    else:
        if tool_type == "rect" and len(pixel_points) >= 2:
            (x1, y1), (x2, y2) = pixel_points[0], pixel_points[1]
            pixel_points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)]
        elif tool_type == "ellipse" and len(pixel_points) >= 2:
            pixel_points = _ellipse_outline_points(pixel_points[0], pixel_points[1])
        elif tool_type == "curve" and curve_sampler is not None:
            pixel_points = list(curve_sampler(tuple(pixel_points)))
        elif tool_type == "freeform" and len(pixel_points) > 2 and pixel_points[0] != pixel_points[-1]:
            pixel_points = [*pixel_points, pixel_points[0]]
        graphic_type = "POLYLINE"
        graphic_data = [coord for pt in pixel_points for coord in pt]

    item = Dataset()
    item.GraphicAnnotationUnits = "PIXEL"
    item.GraphicDimensions = 2
    item.NumberOfGraphicPoints = len(graphic_data) // 2
    item.GraphicData = graphic_data
    item.GraphicType = graphic_type
    item.GraphicFilled = "N"
    return item


def _build_text_object(text: str, anchor: tuple[float, float]) -> Dataset:
    item = Dataset()
    item.UnformattedTextValue = text
    item.AnchorPointAnnotationUnits = "PIXEL"
    item.AnchorPoint = [anchor[0], anchor[1]]
    item.AnchorPointVisibility = "Y"
    return item


def _resolve_text_anchor(
    points: tuple[tuple[float, float], ...], reference_size: tuple[int, int]
) -> tuple[float, float] | None:
    if not points:
        return None
    return _normalized_point_to_pixel(points[-1], reference_size[0], reference_size[1])


def _normalized_point_to_pixel(
    point: tuple[float, float], columns: int, rows: int
) -> tuple[float, float] | None:
    try:
        x, y = float(point[0]), float(point[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    return (
        0.5 + min(max(x, 0.0), 1.0) * max(float(columns - 1), 0.0),
        0.5 + min(max(y, 0.0), 1.0) * max(float(rows - 1), 0.0),
    )


def _ellipse_outline_points(
    first_corner: tuple[float, float],
    opposite_corner: tuple[float, float],
    *,
    segments: int = 32,
) -> list[tuple[float, float]]:
    x1, y1 = first_corner
    x2, y2 = opposite_corner
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    rx, ry = abs(x2 - x1) / 2.0, abs(y2 - y1) / 2.0
    points = [
        (
            cx + rx * float(np.cos((2.0 * np.pi * idx) / segments)),
            cy + ry * float(np.sin((2.0 * np.pi * idx) / segments)),
        )
        for idx in range(segments)
    ]
    return [*points, points[0]]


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


def _sequence_items(value: Any) -> list[Any]:
    if value is None:
        return []
    try:
        return list(value)
    except TypeError:
        return []


def _numeric_list(value: Any) -> list[float]:
    try:
        values = list(value)
    except TypeError:
        return []
    numbers: list[float] = []
    for item in values:
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            numbers.append(number)
    return numbers


def _positive_int(value: object) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _safe_text(value: Any) -> str:
    return str(value or "").strip()
