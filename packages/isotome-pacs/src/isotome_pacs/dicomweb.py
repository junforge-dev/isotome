"""Transport-agnostic DICOMweb QIDO/WADO protocol, parsing, and thumbnail rasterization."""
from __future__ import annotations

import io
from email.message import Message
import re
from typing import Any
from urllib.parse import quote, urljoin

import numpy as np
import pydicom
from pydicom.multival import MultiValue
from pydicom.uid import UID

from isotome_core.pixel_codecs import decode_pixels
from isotome_pacs.client import HTJ2K_LOSSLESS_ACCEPT, PacsError

DICOMWEB_ACCEPT_HEADER = "application/dicom+json, application/json"
DICOMWEB_DICOM_ACCEPT_HEADER = f'application/dicom, multipart/related; type="application/dicom", {HTJ2K_LOSSLESS_ACCEPT}'
DICOMWEB_RENDERED_ACCEPT_HEADER = "image/png, image/jpeg;q=0.9, image/*;q=0.8"

TAG_TRANSFER_SYNTAX_UID = "00020010"
TAG_AVAILABLE_TRANSFER_SYNTAX_UID = "00083002"
TAG_SOP_CLASS_UID = "00080016"
TAG_SOP_INSTANCE_UID = "00080018"
TAG_MODALITY = "00080060"
TAG_MODALITIES_IN_STUDY = "00080061"
TAG_STUDY_DATE = "00080020"
TAG_STUDY_TIME = "00080030"
TAG_ACCESSION_NUMBER = "00080050"
TAG_STUDY_DESCRIPTION = "00081030"
TAG_SERIES_DESCRIPTION = "0008103E"
TAG_PATIENT_NAME = "00100010"
TAG_PATIENT_ID = "00100020"
TAG_BODY_PART_EXAMINED = "00180015"
TAG_STUDY_INSTANCE_UID = "0020000D"
TAG_SERIES_INSTANCE_UID = "0020000E"
TAG_SERIES_NUMBER = "00200011"
TAG_STUDY_RELATED_SERIES = "00201206"
TAG_STUDY_RELATED_INSTANCES = "00201208"
TAG_SERIES_RELATED_INSTANCES = "00201209"
TAG_PHOTOMETRIC_INTERPRETATION = "00280004"
TAG_NUMBER_OF_FRAMES = "00280008"
TAG_ROWS = "00280010"
TAG_COLUMNS = "00280011"


def join_dicomweb_url(base_url: str, service_path: str | None, resource_path: str) -> str:
    """Resolve a QIDO/WADO resource URL relative to base_url and optional service path."""
    base = base_url.strip().rstrip("/") + "/"
    cleaned_service = (service_path or "").strip().strip("/")
    if cleaned_service:
        base = urljoin(base, cleaned_service + "/")
    return urljoin(base, resource_path.lstrip("/"))


def instance_resource_path(study_instance_uid: str, series_instance_uid: str, sop_instance_uid: str | None = None) -> str:
    study_uid = quote(study_instance_uid, safe="")
    series_uid = quote(series_instance_uid, safe="")
    base = f"studies/{study_uid}/series/{series_uid}/instances"
    if sop_instance_uid is None:
        return base
    return f"{base}/{quote(sop_instance_uid, safe='')}"


def normalize_dicom_date(value: str | None) -> str | None:
    if not value:
        return None
    stripped = value.strip().replace("-", "")
    return stripped if len(stripped) == 8 and stripped.isdigit() else None


def dicom_date_range(start: str | None, end: str | None) -> str | None:
    start_value = normalize_dicom_date(start)
    end_value = normalize_dicom_date(end)
    if start_value and end_value:
        return f"{start_value}-{end_value}"
    if start_value:
        return f"{start_value}-"
    if end_value:
        return f"-{end_value}"
    return None


def build_study_query_params(
    *,
    limit: int,
    offset: int = 0,
    study_instance_uid: str | None = None,
    patient_id: str | None = None,
    patient_name: str | None = None,
    accession_number: str | None = None,
    study_description: str | None = None,
    modality: str | None = None,
    study_date_from: str | None = None,
    study_date_to: str | None = None,
) -> dict[str, str]:
    params: dict[str, str] = {"limit": str(limit)}
    if offset:
        params["offset"] = str(offset)
    if study_instance_uid:
        params["StudyInstanceUID"] = study_instance_uid.strip()
    if patient_id:
        params["PatientID"] = patient_id.strip()
    if patient_name:
        params["PatientName"] = patient_name.strip()
    if accession_number:
        params["AccessionNumber"] = accession_number.strip()
    if study_description:
        params["StudyDescription"] = study_description.strip()
    if modality:
        params["ModalitiesInStudy"] = modality.strip()
    date_range = dicom_date_range(study_date_from, study_date_to)
    if date_range:
        params["StudyDate"] = date_range
    return params


def build_series_query_params(
    *,
    limit: int,
    offset: int = 0,
    series_instance_uid: str | None = None,
    modality: str | None = None,
    series_description: str | None = None,
    body_part_examined: str | None = None,
) -> dict[str, str]:
    params: dict[str, str] = {"limit": str(limit)}
    if offset:
        params["offset"] = str(offset)
    if series_instance_uid:
        params["SeriesInstanceUID"] = series_instance_uid.strip()
    if modality:
        params["Modality"] = modality.strip()
    if series_description:
        params["SeriesDescription"] = series_description.strip()
    if body_part_examined:
        params["BodyPartExamined"] = body_part_examined.strip()
    return params


def stringify_dicom_json_value(value: Any) -> str | None:
    if isinstance(value, dict):
        person_name = value.get("Alphabetic") or value.get("Ideographic") or value.get("Phonetic")
        return str(person_name) if person_name is not None else None
    if value is None:
        return None
    return str(value)


def dicom_json_values(record: dict[str, Any], tag: str) -> list[str]:
    attribute = record.get(tag)
    if not isinstance(attribute, dict):
        return []
    raw_values = attribute.get("Value")
    if not isinstance(raw_values, list):
        return []
    values: list[str] = []
    for item in raw_values:
        parsed = stringify_dicom_json_value(item)
        if parsed:
            values.append(parsed)
    return values


def dicom_json_value(record: dict[str, Any], tag: str) -> str | None:
    values = dicom_json_values(record, tag)
    return values[0] if values else None


def dicom_json_int(record: dict[str, Any], tag: str) -> int | None:
    value = dicom_json_value(record, tag)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def dicom_json_unique_values(records: list[dict[str, Any]], tag: str) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    for record in records:
        for value in dicom_json_values(record, tag):
            if value in seen:
                continue
            seen.add(value)
            values.append(value)
    return values


def parse_study_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "studyInstanceUid": dicom_json_value(record, TAG_STUDY_INSTANCE_UID) or "",
        "patientName": dicom_json_value(record, TAG_PATIENT_NAME),
        "patientId": dicom_json_value(record, TAG_PATIENT_ID),
        "studyDate": dicom_json_value(record, TAG_STUDY_DATE),
        "studyTime": dicom_json_value(record, TAG_STUDY_TIME),
        "accessionNumber": dicom_json_value(record, TAG_ACCESSION_NUMBER),
        "studyDescription": dicom_json_value(record, TAG_STUDY_DESCRIPTION),
        "modalitiesInStudy": dicom_json_values(record, TAG_MODALITIES_IN_STUDY),
        "numberOfStudyRelatedSeries": dicom_json_int(record, TAG_STUDY_RELATED_SERIES),
        "numberOfStudyRelatedInstances": dicom_json_int(record, TAG_STUDY_RELATED_INSTANCES),
        "raw": record,
    }


def parse_series_record(record: dict[str, Any], fallback_study_uid: str) -> dict[str, Any]:
    return {
        "studyInstanceUid": dicom_json_value(record, TAG_STUDY_INSTANCE_UID) or fallback_study_uid,
        "seriesInstanceUid": dicom_json_value(record, TAG_SERIES_INSTANCE_UID) or "",
        "seriesNumber": dicom_json_value(record, TAG_SERIES_NUMBER),
        "modality": dicom_json_value(record, TAG_MODALITY),
        "seriesDescription": dicom_json_value(record, TAG_SERIES_DESCRIPTION),
        "bodyPartExamined": dicom_json_value(record, TAG_BODY_PART_EXAMINED),
        "numberOfSeriesRelatedInstances": dicom_json_int(record, TAG_SERIES_RELATED_INSTANCES),
        "raw": record,
    }


def is_compressed_transfer_syntax(value: str) -> bool:
    try:
        return bool(UID(value).is_compressed)
    except (TypeError, ValueError):
        return False


def summarize_series_preview_records(
    records: list[dict[str, Any]],
    *,
    first_instance_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    first_record = records[0] if records else {}
    metadata_record = first_instance_metadata or {}
    sop_instance_uid = dicom_json_value(first_record, TAG_SOP_INSTANCE_UID)
    summary_record = {**first_record, **metadata_record}
    summary_records = records + ([metadata_record] if metadata_record else [])
    frame_counts = [
        count
        for record in summary_records
        if (count := dicom_json_int(record, TAG_NUMBER_OF_FRAMES)) is not None
    ]
    number_of_frames = max(frame_counts) if frame_counts else None
    transfer_syntaxes = dicom_json_unique_values(summary_records, TAG_TRANSFER_SYNTAX_UID)
    photometric_interpretations = dicom_json_unique_values(summary_records, TAG_PHOTOMETRIC_INTERPRETATION)
    return {
        "instance_count": len(records),
        "rows": dicom_json_int(summary_record, TAG_ROWS),
        "columns": dicom_json_int(summary_record, TAG_COLUMNS),
        "number_of_frames": number_of_frames,
        "has_multi_frame_instances": any(count > 1 for count in frame_counts),
        "transfer_syntaxes": transfer_syntaxes,
        "is_compressed": any(is_compressed_transfer_syntax(value) for value in transfer_syntaxes),
        "photometric_interpretations": photometric_interpretations,
        "sop_instance_uid": sop_instance_uid,
    }


def extract_dicom_multipart_payload(content: bytes, content_type: str) -> bytes:
    """Extract the first DICOM Part-10 body from a multipart/related WADO-RS response."""
    if "multipart/related" not in content_type.lower():
        return content

    header = Message()
    header["Content-Type"] = content_type
    boundary = header.get_boundary()
    if not boundary:
        raise PacsError("DICOMweb WADO multipart response is missing a boundary.")
    try:
        marker = re.escape(boundary.encode("ascii"))
    except UnicodeEncodeError as exc:
        raise PacsError("DICOMweb WADO multipart response has an invalid boundary.") from exc

    # The CRLF immediately before a delimiter belongs to MIME. All earlier
    # bytes, including CR/LF, spaces and inline boundary lookalikes, are data.
    delimiter = re.compile(rb"(?:\A|\r?\n)--" + marker + rb"(?P<close>--)?[ \t]*(?:\r?\n|\Z)")
    header_end = re.compile(rb"\r?\n\r?\n")
    start = None
    for match in delimiter.finditer(content):
        if start is not None:
            separator = header_end.search(content, start, match.start())
            if separator is not None and separator.end() < match.start():
                return content[separator.end():match.start()]
        if match.group("close"):
            break
        start = match.end()

    raise PacsError("DICOMweb WADO multipart response did not contain a DICOM part.")


def _first_finite_number(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, MultiValue):
        if not value:
            return None
        value = value[0]
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def _resolve_thumbnail_window(
    pixels: np.ndarray,
    window_width: float | None,
    window_center: float | None,
) -> tuple[float, float]:
    if window_width is not None and window_width > 0 and window_center is not None:
        return float(window_center - window_width / 2.0), float(window_center + window_width / 2.0)

    finite = np.asarray(pixels[np.isfinite(pixels)], dtype=np.float32)
    if finite.size == 0:
        return 0.0, 1.0

    low = float(np.percentile(finite, 1.0))
    high = float(np.percentile(finite, 99.0))
    if high <= low:
        low = float(np.min(finite))
        high = float(np.max(finite))
    if high <= low:
        high = low + 1.0
    return low, high


def render_dicom_thumbnail_array(content: bytes) -> np.ndarray:
    """Decode DICOM bytes and normalize the representative frame to uint8 (H, W) or (H, W, 3)."""
    try:
        dataset = pydicom.dcmread(io.BytesIO(content), force=True)
        pixels = decode_pixels(dataset, raw=False)
    except Exception as exc:
        raise PacsError(f"Failed to decode DICOM pixels: {exc}") from exc

    if pixels.ndim == 4:
        pixels = pixels[0]
    if pixels.ndim == 3 and pixels.shape[-1] not in (3, 4):
        pixels = pixels[0]

    if pixels.ndim == 2:
        work = np.asarray(pixels, dtype=np.float32)
        slope = _first_finite_number(getattr(dataset, "RescaleSlope", None))
        intercept = _first_finite_number(getattr(dataset, "RescaleIntercept", None))
        work = work * (slope if slope is not None else 1.0) + (intercept if intercept is not None else 0.0)
        if getattr(dataset, "PhotometricInterpretation", "") == "MONOCHROME1":
            work = -work
        low, high = _resolve_thumbnail_window(
            work,
            _first_finite_number(getattr(dataset, "WindowWidth", None)),
            _first_finite_number(getattr(dataset, "WindowCenter", None)),
        )
        scale = high - low
        if scale <= 0:
            raise PacsError("DICOM thumbnail window has no display range.")
        clipped = np.clip(work, low, high)
        return ((clipped - low) * (255.0 / scale)).astype(np.uint8)

    if pixels.ndim == 3 and pixels.shape[-1] in (3, 4):
        color = np.asarray(pixels)
        if color.dtype != np.uint8:
            finite = np.asarray(color[np.isfinite(color)], dtype=np.float32)
            if finite.size == 0:
                raise PacsError("DICOM color pixel data has no finite values.")
            low = float(np.min(finite))
            high = float(np.max(finite))
            scale = high - low
            if scale <= 0:
                raise PacsError("DICOM color pixel data has no display range.")
            color = ((np.clip(color, low, high) - low) * (255.0 / scale)).astype(np.uint8)
        return color[..., :3]

    raise PacsError("DICOM pixel data is not a renderable 2D image.")
