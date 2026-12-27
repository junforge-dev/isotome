from __future__ import annotations

from isotome_core.messages import message as _msg
import errno
from hashlib import sha256
from math import dist
import os
import re
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Iterator, cast

from isotome_core.ct import ct_energy_kev, ct_frame_domains, ct_series_error, has_voi_declaration, volume_domain
from isotome_core.mr import read_mr_parameters
from isotome_core.pet_timing import pet_scan_start_candidate
from isotome_core.pet import pet_2d_support_error
from isotome_core.pixel_calibration import fallback_calibration, invalid_pet_mr_rescale
from isotome_core.model import (
    DicomFolderScanSnapshot,
    DicomInstanceMeta,
    DicomPhaseRecord,
    DicomSeriesRecord,
    PixelSpacing,
)
from isotome_core.errors import IsotomeValueError
from isotome_core.patient_identity import is_linkable_uid, patient_id_scope
from isotome_core.header_recovery import coalesce_observations, matches_header, observe_header
from isotome_core.source_identity import (
    SourceFrameIndex, file_revision, require_consistent_series, require_unique_series_studies,
)
from isotome_core.utils import (
    _as_float,
    _as_float_tuple,
    _as_int,
    _as_str,
    _transfer_syntax_name,
)


if TYPE_CHECKING:
    import pydicom


# Ordered from explicit temporal identifiers to cautious acquisition-time
# fallbacks. Cross-series geometry validation is required for every source.
_PHASE_VALUE_KEYWORDS: tuple[str, ...] = (
    "TemporalPositionIdentifier",
    "TemporalPositionIndex",
    "PhaseNumber",
    "FrameAcquisitionNumber",
    "NominalPercentageOfCardiacPhase",
    "NominalPercentageOfRespiratoryPhase",
    "RespiratoryCyclePosition",
    "CardiacCyclePosition",
    "TemporalPositionTimeOffset",
    "TriggerTime",
    "ImageTriggerDelay",
    "TriggerTimeOffset",
    "NominalCardiacTriggerDelayTime",
    "NominalCardiacTriggerTimePriorToRPeak",
    "ActualCardiacTriggerTimePriorToRPeak",
    "ActualCardiacTriggerDelayTime",
    "NominalRespiratoryTriggerDelayTime",
    "ActualRespiratoryTriggerDelayTime",
    "FrameReferenceTime",
    "PhaseDelay",
    "PhaseDescription",
    "AcquisitionNumber",
    "FrameAcquisitionDateTime",
    "AcquisitionDateTime",
    "AcquisitionTime",
    "ContentTime",
)

_INTEGER_PHASE_KEYWORDS = frozenset({
    "TemporalPositionIdentifier",
    "TemporalPositionIndex",
    "PhaseNumber",
    "FrameAcquisitionNumber",
    "PhaseDelay",
    "AcquisitionNumber",
})
_TEXT_PHASE_KEYWORDS = frozenset({
    "RespiratoryCyclePosition",
    "CardiacCyclePosition",
    "PhaseDescription",
    "FrameAcquisitionDateTime",
    "AcquisitionDateTime",
    "AcquisitionTime",
    "ContentTime",
})

_SERIES_DESCRIPTION_PHASE_PATTERN = re.compile(
    r"^(?P<base>.+?)[\s_-]*(?:phase|ph)[\s_-]*"
    r"(?P<value>\d+(?:\.\d+)?)(?:\s*%)?$",
    re.IGNORECASE,
)


_GATED_DESCRIPTION_PATTERN = re.compile(
    r"^(?P<base>.+?),\s*Gated,\s*(?P<value>\d+(?:\.\d+)?)\s*%\s*(?P<suffix>[A-Z]?)$",
    re.IGNORECASE,
)


def _optional_str(value: object) -> str | None:
    text = _as_str(value).strip()
    return text or None


def _header_reader(dataset):
    """Use the header's tag keys to skip missing optional fields without AttributeError.

    Keep pydicom conversion lazy. Flattened frame attributes and non-dictionary
    keywords still use normal attribute lookup.
    """
    from pydicom.datadict import tag_for_keyword

    keys = dataset.keys()

    def read(keyword):
        tag = tag_for_keyword(keyword)
        if tag is None:
            return getattr(dataset, keyword, None)
        return dataset[tag].value if tag in keys else None

    return read


def _read_phase_values(
    dataset: pydicom.dataset.Dataset,
) -> tuple[tuple[str, int | float | str], ...]:
    read = _header_reader(dataset)
    values: list[tuple[str, int | float | str]] = []
    for keyword in _PHASE_VALUE_KEYWORDS:
        raw_value = read(keyword)
        if raw_value is None:
            continue
        if keyword in _INTEGER_PHASE_KEYWORDS:
            value = _as_int(raw_value)
        elif keyword in _TEXT_PHASE_KEYWORDS:
            value = _optional_str(raw_value)
        else:
            value = _as_float(raw_value)
        if value is not None:
            values.append((keyword, value))
    return tuple(values)


def stack_phase_key(instance: DicomInstanceMeta, series: DicomSeriesRecord):
    """Identify temporal bins without treating each slice acquisition time as a phase."""
    temporal_keywords = _PHASE_VALUE_KEYWORDS[:_PHASE_VALUE_KEYWORDS.index("AcquisitionNumber")]
    keys = tuple((key, value) for key, value in instance.phase_values
                 if key == series.phase_source_keyword or
                 (key in temporal_keywords and key != "FrameAcquisitionNumber"))
    if not keys and max(instance.number_of_temporal_positions or 0, instance.number_of_phases or 0) > 1:
        return None
    return keys


def _string_values(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)):
        text = str(value).strip()
        return (text,) if text else ()
    try:
        return tuple(
            text
            for item in value
            if (text := str(item).strip())
        )
    except TypeError:
        text = str(value).strip()
        return (text,) if text else ()


def _iter_visible_files(folder: Path, *, checkpoint=lambda: None, onerror=None):
    for root, dirnames, filenames in os.walk(folder, onerror=onerror):
        # Check even empty directories so large trees remain cancellable.
        checkpoint()
        dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
        for filename in sorted(filenames):
            checkpoint()
            if not filename.startswith("."):
                yield Path(root) / filename


def _ct_reconstruction(dataset):
    # DS values compare numerically. "120", "120." and "120.00" are the same kVp.
    def number(name):
        value = dataset.get(name)
        parsed = _as_float(value)
        return parsed if parsed is not None else str(value or "").strip()

    def text(name, default=""):
        return str(dataset.get(name, default)).strip().upper()

    return (text("ImageType"), text("ConvolutionKernel"), text("ReconstructionAlgorithm"),
            text("MultienergyCTAcquisition", "NO"), number("KVP"), number("ReconstructionDiameter"),
            text("PhotometricInterpretation"), ct_energy_kev(dataset))


def _read_instance(file_path: Path, dataset=None, *, revision=None) -> DicomInstanceMeta | None:
    import pydicom
    if dataset is None:
        try:
            dataset = pydicom.dcmread(file_path, stop_before_pixels=True)
        except Exception:
            return None

    read = _header_reader(dataset)
    study_uid = _as_str(read("StudyInstanceUID"))
    series_uid = _as_str(read("SeriesInstanceUID"))
    sop_instance_uid = read("SOPInstanceUID")

    # A list of UIDs must never become a single source identity via str().
    if not series_uid or not isinstance(sop_instance_uid, str) or not sop_instance_uid.strip():
        return None

    image_position = _as_float_tuple(
        read("ImagePositionPatient"),
        expected_length=3,
    )
    image_orientation = _as_float_tuple(
        read("ImageOrientationPatient"),
        expected_length=6,
    )
    spacing_values = _as_float_tuple(
        read("PixelSpacing"),
        expected_length=2,
    )

    pixel_spacing = None
    if spacing_values is not None:
        row_spacing, column_spacing = spacing_values
        if row_spacing > 0 and column_spacing > 0:
            pixel_spacing = PixelSpacing(
                row=row_spacing,
                column=column_spacing,
            )

    modality = _as_str(read("Modality"))
    sop_class_uid = _as_str(read("SOPClassUID"))
    number_of_frames = max(
        1,
        _as_int(read("NumberOfFrames")) or 1,
    )
    photometric_interpretation = _as_str(read("PhotometricInterpretation"))
    pet_series_type = _string_values(read("SeriesType"))
    pet_support_error = pet_2d_support_error(
        modality=modality,
        sop_class_uid=sop_class_uid,
        number_of_frames=number_of_frames,
        photometric_interpretation=photometric_interpretation,
        series_type=pet_series_type,
    )

    from isotome_core.image_facts import image_facts, pixel_identity_flag
    facts = image_facts(dataset)
    domain, hu_pixels = ct_frame_domains(dataset) if not facts and modality.upper() == "CT" else ("", False)
    return DicomInstanceMeta(
        path=file_path, source_revision=revision,
        patient_name=_as_str(read("PatientName")),
        patient_id=_as_str(read("PatientID")),
        study_description=_as_str(read("StudyDescription")),
        study_instance_uid=study_uid,
        series_description=_as_str(read("SeriesDescription")),
        series_instance_uid=series_uid,
        series_number=_as_int(read("SeriesNumber")),
        instance_number=_as_int(read("InstanceNumber")),
        modality=modality,
        rows=_as_int(read("Rows")),
        columns=_as_int(read("Columns")),
        transfer_syntax=_transfer_syntax_name(dataset),
        sop_instance_uid=str(sop_instance_uid),
        media_storage_sop_instance_uid=_as_str(
            getattr(getattr(dataset, "file_meta", None), "MediaStorageSOPInstanceUID", "")
        ).strip(),
        image_orientation_patient=cast(
            tuple[float, float, float, float, float, float] | None,
            image_orientation,
        ),
        image_position_patient=cast(
            tuple[float, float, float] | None,
            image_position,
        ),
        pixel_spacing=pixel_spacing,
        slice_thickness=_as_float(read("SliceThickness")),
        study_date=_as_str(read("StudyDate")),
        study_time=_as_str(read("StudyTime")),
        patient_id_issuer=_as_str(read("IssuerOfPatientID")),
        patient_id_scope=patient_id_scope(dataset),
        sop_class_uid=sop_class_uid,
        invalid_pet_mr_rescale=modality in ("PT", "MR") and invalid_pet_mr_rescale(dataset),
        # Keep non-HU CT window scales distinct even when neither plane
        # is eligible for spatial reconstruction. HU and PET have separate paths.
        fallback_calibration=(fallback_calibration(dataset)
                              if not facts and not hu_pixels and modality.upper() != "PT" else None),
        ct_hu_supported=domain == "HU",
        ct_hu_pixels=hu_pixels,
        ct_hu_without_voi=(hu_pixels and sop_class_uid == pydicom.uid.CTImageStorage
                           and not has_voi_declaration(dataset)),
        image_facts=facts,
        burned_in_annotation=(facts.burned_in if facts else pixel_identity_flag(dataset, "BurnedInAnnotation")),
        recognizable_visual_features=(facts.recognizable if facts else
                                      pixel_identity_flag(dataset, "RecognizableVisualFeatures") == "YES"),
        ct_scalar_domain=domain if domain != "HU" else "",
        ct_reconstruction=_ct_reconstruction(dataset) if modality.upper() == "CT" else (),
        number_of_frames=number_of_frames,
        samples_per_pixel=_as_int(read("SamplesPerPixel")) or 1,
        mr_parameters=read_mr_parameters(dataset),
        frame_index=getattr(dataset, "_voxplane_frame_index", None),
        photometric_interpretation=photometric_interpretation,
        pet_series_type=pet_series_type,
        pet_units=_as_str(read("Units")),
        pet_suv_type=_as_str(read("SUVType")),
        pet_corrected_image=_string_values(read("CorrectedImage")),
        pet_scan_start_candidate=(pet_scan_start_candidate(dataset)
                                  if modality.upper() == "PT" and dataset.get("DecayCorrection") == "START" else ""),
        pet_decay_correction=_as_str(read("DecayCorrection")),
        pet_2d_supported=modality.upper() == "PT" and not pet_support_error,
        pet_2d_support_error=pet_support_error,
        frame_of_reference_uid=_as_str(read("FrameOfReferenceUID")),
        phase_values=_read_phase_values(dataset),
        number_of_temporal_positions=_as_int(read("NumberOfTemporalPositions")),
        number_of_phases=_as_int(read("NumberOfPhases")),
        patient_sex=_as_str(read("PatientSex")),
        patient_age=_as_str(read("PatientAge")),
        acquisition_datetime=_acquisition_datetime(dataset),
        kvp=_as_float(read("KVP")),
        tube_current_ma=_as_float(
            getattr(dataset, "_voxplane_tube_current_ma", read("XRayTubeCurrent"))
        ),
    )


class _UnreadableHeader(Exception):
    """The source could not be read. No part of it can enter the frame index."""

    def __init__(self, group=None, identity=None):
        super().__init__()
        self.group = group
        self.identity = identity
        self.observation = ""


def _failed_source_key(path, revision):
    # Only on malformed headers. A retry of an unchanged file, including a
    # freshly extracted archive member, must not create a second missing slice.
    # Bound the extra read for large objects. A changed revision is ambiguous.
    if isinstance(revision.change, str):
        return revision.change
    if revision.size <= 4 * 1024 * 1024:
        try:
            with path.open("rb") as stream:
                data = stream.read(revision.size + 1)
            if len(data) != revision.size:
                raise IsotomeValueError("results.changedSource")
            return sha256(data).hexdigest()
        except OSError as exc:
            if _system_failure(exc):
                raise
    return sha256(repr(revision).encode()).hexdigest()


def _header_failure(dataset, errors, *, observation=None):
    # Only re-read individual identity fields from the in-memory header. A
    # broken tag must not leak its payload, name or path into an error message.
    def read(source, name):
        try:
            return source.get(name) if source is not None else None
        except IsotomeValueError:
            raise
        except errors as exc:
            if isinstance(exc, OSError) and _system_failure(exc):
                raise
            return None

    def uid(source, name):
        value = read(source, name)
        if not isinstance(value, str) or len(value) > 128:
            return ""
        value = value.strip()
        return value if re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", value) else ""

    series = uid(dataset, "SeriesInstanceUID")
    if not series:
        return _UnreadableHeader()
    group = uid(dataset, "StudyInstanceUID"), series
    sop = uid(dataset, "SOPInstanceUID")
    media = uid(getattr(dataset, "file_meta", None), "MediaStorageSOPInstanceUID")
    failure = _UnreadableHeader(group, (sop or media, media or sop))
    if observation is not None:
        try:
            scope = patient_id_scope(dataset)
        except IsotomeValueError:
            raise
        except errors as exc:
            if isinstance(exc, OSError) and _system_failure(exc):
                raise
            scope = None
        failure.observation = observe_header(observation(), lambda name: read(dataset, name), scope=scope)
    return failure


def _system_failure(exc):
    return isinstance(exc, InterruptedError) or exc.errno in (errno.ENOMEM, errno.EMFILE, errno.ENFILE)


def _verify_scan_revision(file_path, revision):
    try:
        current = file_revision(file_path)
    except OSError as exc:
        if _system_failure(exc):
            raise
        raise IsotomeValueError("results.changedSource") from exc
    if current != revision:
        raise IsotomeValueError("results.changedSource")


def _read_frames(file_path, *, validate_payload=None):
    import pydicom
    from struct import error as StructError
    from zlib import error as DeflateError

    try:
        revision = file_revision(file_path)
    except OSError as exc:
        if _system_failure(exc):
            raise
        raise _UnreadableHeader from exc
    # pydicom decodes VRs and nested sequences on first access, after dcmread.
    # Keep this boundary inside one source, never around identity/series merging.
    dataset = None
    errors = (OSError, EOFError, StructError, DeflateError, pydicom.errors.BytesLengthException,
              NotImplementedError, ValueError, OverflowError)
    try:
        if validate_payload is None:
            dataset = pydicom.dcmread(file_path, stop_before_pixels=True)
        else:
            # Completed network transfers can verify the pixel element framing
            # on the same stream. Local browsing still reads only metadata.
            with file_path.open("rb") as stream:
                dataset = pydicom.dcmread(stream, stop_before_pixels=True)
                validate_payload(stream, dataset)
        _verify_scan_revision(file_path, revision)
        return _expand_frames(file_path, dataset, revision)
    except pydicom.errors.InvalidDicomError:
        _verify_scan_revision(file_path, revision)
        return ()
    except IsotomeValueError:
        raise
    except errors as exc:
        if isinstance(exc, OSError) and _system_failure(exc):
            raise
        # A concurrent rewrite can also present as a malformed header.
        observation = (lambda: _failed_source_key(file_path, revision)) if validate_payload is None else None
        failure = _header_failure(dataset, errors, observation=observation)
        _verify_scan_revision(file_path, revision)
        raise failure from exc


def _expand_frames(file_path, dataset, revision):
    from isotome_core.enhanced_frames import is_enhanced_image, is_enhanced_ct, frame_metadata, dimension_indices
    from isotome_core.ct import ct_frame_group

    # Explicit VR files can claim a number in place of a multi-valued string
    # or sequence. Do not let malformed structure turn into a Python type error.
    keys = dataset.keys()
    for tag, vr in ((0x00080008, "CS"), (0x00189364, "SQ"), (0x00286100, "SQ")):
        if tag in keys and dataset[tag].VR != vr:
            raise ValueError("Invalid image type or sequence VR")
    base = _read_instance(file_path, dataset, revision=revision)
    if base is None or not base.rows or not base.columns:
        # A damaged image may lose its class or even both dimensions. Look
        # only at the top level so a nested icon does not flag a report.
        sop = dataset.get("SOPClassUID")
        media = getattr(dataset.file_meta, "MediaStorageSOPClassUID", None)
        image_class = any("Image Storage" in getattr(uid, "name", "") for uid in (sop, media))
        # Only infer an image from the pixel module when the mandatory
        # identity was lost. Non-image objects can have ancillary pixel tags.
        pixel_layout = (("Rows" in dataset and "Columns" in dataset)
                        or all(tag in dataset for tag in ("SamplesPerPixel", "PhotometricInterpretation",
                                                          "BitsAllocated")))
        if image_class or (base is None and pixel_layout):
            raise ValueError("Missing image identity or matrix")
    if base is None:
        return ()
    if not is_enhanced_image(dataset):
        facts = base.image_facts
        count = facts.frame_count if facts and not facts.reason else 1
        if count > 1:
            from isotome_core.cine_timing import cine_timing
            base = replace(base, cine_timing=cine_timing(dataset, count))
            return tuple(replace(base, frame_index=index) for index in range(count))
        return (base,)
    try:
        frames = []
        for index in range(base.number_of_frames):
            metadata = frame_metadata(dataset, index)
            item = _read_instance(file_path, metadata, revision=revision)
            dimensions = dimension_indices(dataset, metadata)
            grouping = ({"ct_dimension_indices": dimensions, "ct_frame_group": ct_frame_group(metadata)}
                        if is_enhanced_ct(dataset) else {"mr_dimension_indices": dimensions})
            frames.append(replace(item, transfer_syntax=base.transfer_syntax,
                                  media_storage_sop_instance_uid=base.media_storage_sop_instance_uid,
                                  **grouping))
        return tuple(frames)
    except (ValueError, TypeError, AttributeError, IndexError) as exc:
        # Keep the source accessible in Tag instead of silently dropping it.
        from isotome_core.messages import Message
        ct_error = (exc.args[0] if exc.args and isinstance(exc.args[0], Message)
                    else _msg("ct.invalidFrames"))
        if is_enhanced_ct(dataset):
            return (replace(base, ct_support_error=ct_error),)
        return (replace(base, mr_support_error=_msg("mr.invalidFrames")),)


def _acquisition_datetime(dataset) -> str:
    """Return a compact, human-readable acquisition timestamp."""
    read = _header_reader(dataset)
    combined = _as_str(read("AcquisitionDateTime"))
    if combined:
        date_value = combined[:8]
        time_value = combined[8:]
    else:
        date_value = (
            _as_str(read("AcquisitionDate"))
            or _as_str(read("SeriesDate"))
            or _as_str(read("StudyDate"))
        )
        time_value = (
            _as_str(read("AcquisitionTime"))
            or _as_str(read("SeriesTime"))
            or _as_str(read("StudyTime"))
        )

    date_text = date_value
    if len(date_value) >= 8 and date_value[:8].isdigit():
        date_text = (
            f"{date_value[:4]}.{date_value[4:6]}.{date_value[6:8]}"
        )

    main_time = time_value.split(".", 1)[0]
    time_text = time_value
    if len(main_time) >= 2 and main_time[:2].isdigit():
        components = [main_time[:2]]
        if len(main_time) >= 4 and main_time[2:4].isdigit():
            components.append(main_time[2:4])
        if len(main_time) >= 6 and main_time[4:6].isdigit():
            components.append(main_time[4:6])
        time_text = ":".join(components)

    return " ".join(
        value for value in (date_text, time_text) if value
    )


def _build_series_record(
    instances: list[DicomInstanceMeta], *, preserve_order: bool = False
) -> DicomSeriesRecord:
    """Use a caller-verified display order when rebuilding an existing series."""
    ordered = tuple(instances) if preserve_order else tuple(sorted(instances, key=_instance_sort_key))
    first = ordered[0]

    pet_support_error = next(
        (
            instance.pet_2d_support_error
            for instance in ordered
            if instance.pet_2d_support_error
        ),
        "",
    )
    pet_series_types = {
        tuple(value.upper() for value in instance.pet_series_type)
        for instance in ordered
    }
    if (
        not pet_support_error
        and first.modality.upper() == "PT"
        and len(pet_series_types) != 1
    ):
        pet_support_error = _msg('text.0102')

    pet_starts = {instance.pet_scan_start_candidate for instance in ordered
                  if instance.pet_decay_correction == "START"}
    # A partial series is viewable but cannot identify another series automatically.
    same_owner = all(i.patient_id == first.patient_id and i.patient_id_issuer == first.patient_id_issuer
                     and i.patient_id_scope == first.patient_id_scope and i.patient_name == first.patient_name
                     for i in ordered)
    return DicomSeriesRecord(
        pet_series_start=pet_starts.pop() if len(pet_starts) == 1 else "",
        patient_name=first.patient_name,
        patient_id=first.patient_id,
        study_description=first.study_description,
        study_instance_uid=first.study_instance_uid,
        series_description=first.series_description,
        series_instance_uid=first.series_instance_uid,
        series_number=first.series_number,
        modality=first.modality,
        instances=ordered,
        study_date=first.study_date,
        study_time=first.study_time,
        patient_id_issuer=first.patient_id_issuer,
        patient_id_scope=first.patient_id_scope if same_owner else None,
        sop_class_uid=first.sop_class_uid,
        number_of_frames=max(instance.number_of_frames for instance in ordered),
        photometric_interpretation=first.photometric_interpretation,
        pet_series_type=first.pet_series_type,
        pet_units=first.pet_units,
        pet_suv_type=first.pet_suv_type,
        pet_corrected_image=first.pet_corrected_image,
        pet_decay_correction=first.pet_decay_correction,
        pet_2d_supported=(
            first.modality.upper() == "PT" and not pet_support_error
        ),
        pet_2d_support_error=pet_support_error,
        # Keep individual frames browsable without authorizing a spatial
        # link on the strength of a single slice's Frame of Reference UID.
        frame_of_reference_uid=(first.frame_of_reference_uid
                                if all(i.frame_of_reference_uid == first.frame_of_reference_uid
                                       for i in ordered) else ""),
    )


def _ordered_phase_values(
    source_keyword: str,
    phase_values: Iterable[int | float | str],
) -> list[int | float | str]:
    values = list(phase_values)
    if all(isinstance(value, (int, float)) for value in values):
        return sorted(values, key=float)
    if source_keyword in {
        "FrameAcquisitionDateTime",
        "AcquisitionDateTime",
        "AcquisitionTime",
        "ContentTime",
    }:
        return sorted(values, key=str)
    return values


def _instance_geometry_signature(
    instance: DicomInstanceMeta,
) -> tuple[object, ...] | None:
    position = instance.image_position_patient
    orientation = instance.image_orientation_patient
    spacing = instance.pixel_spacing
    if (
        instance.rows is None
        or instance.columns is None
        or position is None
        or orientation is None
        or spacing is None
    ):
        return None

    return (
        instance.rows,
        instance.columns,
        *(round(value, 4) for value in position),
        *(round(value, 6) for value in orientation),
        round(spacing.row, 6),
        round(spacing.column, 6),
    )


def _explicit_time(instances):
    for key in ("TemporalPositionIndex", "TemporalPositionIdentifier"):
        if any(i.phase_value(key) is not None for i in instances):
            return key
    return None


_CT_WEAK_TIMES = frozenset({"AcquisitionNumber", "FrameAcquisitionNumber", "ContentTime",
                            "FrameAcquisitionDateTime", "AcquisitionDateTime", "AcquisitionTime"})


def _consistent_ct_indices(candidates):
    # Two explicit indices may have different numbering, but must describe
    # the same partition. A missing or contradictory slice invalidates it.
    order = None
    for key in ("TemporalPositionIndex", "TemporalPositionIdentifier",
                "NominalPercentageOfRespiratoryPhase", "NominalPercentageOfCardiacPhase"):
        bins = [{i.phase_value(key) for i in record.instances} for _, record in candidates]
        if all(values == {None} for values in bins):
            continue
        if any(len(values) != 1 or None in values for values in bins):
            return False
        indices = [next(iter(values)) for values in bins]
        if key.startswith("NominalPercentage"):
            if not all(0 <= x <= 100 for x in indices):
                return False
            continue
        if len(set(indices)) != len(indices) or (key == "TemporalPositionIndex" and min(indices) < 1):
            return False
        ranked = sorted(range(len(indices)), key=indices.__getitem__)
        if order is not None and ranked != order:
            return False
        order = ranked
    return True


_CT_TEMPORAL_HINT = re.compile(r"(?:^|[^a-z0-9])(?:4d(?:ct)?|dynamic|gated|cine)(?:$|[^a-z0-9])", re.I)


def _phase_partition(groups):
    return frozenset(frozenset((i.series_instance_uid, i.frame_identity) for i in group.instances)
                     for group in groups)


def _compatible_ct_phases(candidates, keyword, *, saved_partitions=()):
    from isotome_core.volume_view import validate_volume_series
    if not _same_phase_owner(candidates):
        return False
    values = [value for value, _ in candidates]
    if len(set(values)) != len(values) or not _consistent_ct_indices(candidates):
        return False
    if keyword in _CT_WEAK_TIMES:
        # Ordinary reconstructions often have different content/acquisition
        # times. Require independent evidence before forming a time series.
        declared = any((i.number_of_temporal_positions or 0) > 1 or (i.number_of_phases or 0) > 1
                       for _, r in candidates for i in r.instances)
        if not declared and not all(_CT_TEMPORAL_HINT.search(r.series_description) for _, r in candidates):
            if not saved_partitions or _phase_partition(r for _, r in candidates) not in saved_partitions:
                return False
    # A second tag cannot repair an incomplete ordinal series. Percentage
    # phases are allowed to have non-uniform intervals. Same-series frames
    # may all share the one label, so only compare distinct source series.
    if len({r.instances[0].series_instance_uid for _, r in candidates}) > 1:
        labels = [r.series_description for _, r in candidates]
        markers = [_series_description_phase_marker(label) for label in labels]
        if all(markers):
            numbers = [m[0] for m in markers]
            percent = ["%" in label for label in labels]
            if len(set(percent)) > 1 or len(set(numbers)) != len(numbers):
                return False
            if all(percent):
                if not all(0 <= n <= 100 for n in numbers):
                    return False
            elif all(isinstance(n, int) for n in numbers) and max(numbers) - min(numbers) + 1 != len(numbers):
                return False
    first = candidates[0][1]
    reference = first.frame_of_reference_uid
    signature = _series_geometry_signature(first)
    if (not reference or not first.study_instance_uid or not signature
            or not _matches_expected_phase_count(tuple(record for _, record in candidates))):
        return False
    domains = set()
    for _, record in candidates:
        if len(record.instances) != len(signature) or ct_series_error(record, volume=True):
            return False
        try:
            validate_volume_series(record)
        except ValueError:
            return False
        for i, anchor in zip(record.instances, first.instances):
            # Compare the unrounded LPS positions, independently of origin.
            # Each stack still has to pass the regular-grid check above.
            if (i.frame_of_reference_uid != reference or not volume_domain(i)
                    or dist(i.image_position_patient, anchor.image_position_patient) > 1e-3
                    or i.image_orientation_patient != first.instances[0].image_orientation_patient
                    or i.pixel_spacing != first.instances[0].pixel_spacing
                    or i.rows != first.rows or i.columns != first.columns):
                return False
            # Only the time dimension may vary between enhanced groups.
            dimensions = tuple(v for v in i.ct_dimension_indices if v[0] != "(0020,9128)")
            domains.add((i.sop_class_uid, volume_domain(i), i.ct_reconstruction, dimensions,
                         dict(i.ct_frame_group).get("StackID")))
    return len(domains) == 1


def _phase_identifiers(values):
    # Floating point offsets and percentages are not ordinal IDs. Assign
    # stable 1-based IDs to the entire group, never mix ordinals and indices.
    integers = all(isinstance(value, int) for value in values)
    return {value: value if integers else index for index, value in enumerate(values, start=1)}


def _link_internal_ct(records):
    """Keep all source slices in 2D. Partition only complete, repeated spatial grids."""
    if not records or records[0].modality.upper() != "CT":
        return records
    instances = [item for record in records for item in record.instances]
    keyword = _explicit_time(instances)
    if not keyword:
        for key in ("PhaseNumber", "TemporalPositionTimeOffset", "NominalPercentageOfCardiacPhase",
                    "NominalPercentageOfRespiratoryPhase", "TriggerTime"):
            if len({i.phase_value(key) for i in instances}) > 1:
                keyword = key
                break
    if not keyword:
        return records
    bins = defaultdict(list)
    for item in instances:
        value = item.phase_value(keyword)
        if not isinstance(value, (int, float)):
            return records
        bins[value].append(item)
    if len(bins) < 2 or any(len(items) < 2 for items in bins.values()):
        return records
    candidates = [(value, _build_series_record(items)) for value, items in sorted(bins.items())]
    if not _compatible_ct_phases(candidates, keyword):
        return records
    if len(records) > 1:
        by_time = {r.instances[0].phase_value(keyword): r for r in records}
        if len(by_time) != len(records) or any(by_time.get(value) is None or
                by_time[value].instances != record.instances for value, record in candidates):
            return records
    ids = _phase_identifiers(list(sorted(bins)))
    phases = tuple(DicomPhaseRecord(ids[value], record.instances) for value, record in candidates)
    return [replace(record, phases=phases, phase_source_keyword=keyword) for record in records]


def _ct_family(series):
    marker = _series_description_phase_marker(series.series_description)
    base = marker[1] if marker else series.series_description.strip()
    return (series.study_instance_uid, series.frame_of_reference_uid, series.modality, base.casefold(), 0)


def _link_cross_series_phases(
    series_records: list[DicomSeriesRecord], *, saved_ct_phases=(),
) -> list[DicomSeriesRecord]:
    records_by_uid = {
        series.series_instance_uid: series
        for series in series_records
    }
    linked_uids = {s.series_instance_uid for s in series_records if s.phases}
    explicit_keys = {s.series_instance_uid: _explicit_time(s.instances)
                     for s in series_records if s.modality.upper() == "CT"}
    saved_partitions = {_phase_partition(group) for group in saved_ct_phases if group}
    # Build the candidate population *before* filtering by tag. Otherwise
    # a single bad slice in one series silently removes that entire phase.
    ct_families = defaultdict(set)
    for series in series_records:
        if series.modality.upper() == "CT" and not series.phases:
            ct_families[_ct_family(series)].add(series.series_instance_uid)
    candidate_sources = (
        # Explicit phase descriptions outrank acquisition/content timestamps:
        # a timestamp may be repeated across phases and split one cycle.
        *_PHASE_VALUE_KEYWORDS[:_PHASE_VALUE_KEYWORDS.index("AcquisitionNumber")],
        "SeriesDescriptionPhaseSuffix",
        *_PHASE_VALUE_KEYWORDS[_PHASE_VALUE_KEYWORDS.index("AcquisitionNumber"):],
    )
    for source_keyword in candidate_sources:
        groups: dict[
            tuple[str, str, str, str, int],
            list[tuple[int | float | str, DicomSeriesRecord]],
        ] = defaultdict(list)

        for original_series in series_records:
            series_uid = original_series.series_instance_uid
            if (original_series.unreadable_instances or original_series.modality.upper() == "MR"
                    or series_uid in linked_uids):
                continue

            if original_series.modality.upper() == "CT":
                if not original_series.frame_of_reference_uid or not original_series.study_instance_uid:
                    continue
                # Never fall back to a suffix or acquisition time when explicit
                # temporal indices are contradictory or incomplete.
                explicit = explicit_keys[series_uid]
                if explicit and explicit != source_keyword:
                    continue
                if (source_keyword in _PHASE_VALUE_KEYWORDS[_PHASE_VALUE_KEYWORDS.index("AcquisitionNumber"):]
                        and _series_description_phase_marker(original_series.series_description)):
                    continue
            marker = _cross_series_phase_marker(
                original_series,
                source_keyword=source_keyword,
            )
            if marker is None:
                continue
            phase_value, description_base = marker

            groups[
                (
                    original_series.study_instance_uid,
                    original_series.frame_of_reference_uid,
                    original_series.modality,
                    description_base.casefold(),
                    0 if original_series.modality.upper() == "CT" else len(original_series.instances),
                )
            ].append((phase_value, original_series))

        for group_key, candidate_series in groups.items():
            if len(candidate_series) < 2:
                continue

            if candidate_series[0][1].modality.upper() == "CT":
                if (len(candidate_series) == len(ct_families[group_key])
                        and _compatible_ct_phases(candidate_series, source_keyword, saved_partitions=saved_partitions)):
                    _apply_cross_series_group(phase_series=candidate_series, source_keyword=source_keyword,
                                              records_by_uid=records_by_uid, linked_uids=linked_uids)
                continue
            geometry_groups: dict[
                tuple[tuple[object, ...], ...],
                list[tuple[int | float | str, DicomSeriesRecord]],
            ] = defaultdict(list)
            for phase_value, original_series in candidate_series:
                geometry = _series_geometry_signature(original_series)
                if geometry is not None:
                    geometry_groups[geometry].append(
                        (phase_value, original_series)
                    )

            for phase_series in geometry_groups.values():
                if len(phase_series) < 2:
                    continue
                _apply_cross_series_group(
                    phase_series=phase_series,
                    source_keyword=source_keyword,
                    records_by_uid=records_by_uid,
                    linked_uids=linked_uids,
                )

    return [
        records_by_uid[series.series_instance_uid]
        for series in series_records
    ]


def _same_phase_owner(candidates):
    # A repeated placeholder is neither a shared study nor a coordinate system.
    # Compare every source, including later slices with a missing UID.
    owners = {(i.patient_id, i.patient_id_issuer, i.patient_id_scope, i.patient_name,
               i.study_instance_uid, i.frame_of_reference_uid)
              for _, series in candidates for i in series.instances}
    if len(owners) != 1:
        return False
    _, _, scope, _, study, frame = next(iter(owners))
    return scope is not None and is_linkable_uid(study) and is_linkable_uid(frame)


def _apply_cross_series_group(
    *,
    phase_series: list[tuple[int | float | str, DicomSeriesRecord]],
    source_keyword: str,
    records_by_uid: dict[str, DicomSeriesRecord],
    linked_uids: set[str],
) -> None:
    # Never join a subset of a conflicting cycle or infer ownership from
    # its first slice. Preserve the separate 2D series for inspection.
    if not _same_phase_owner(phase_series):
        return
    series_by_value = {
        phase_value: series
        for phase_value, series in phase_series
    }
    if len(series_by_value) != len(phase_series):
        return
    if not _matches_expected_phase_count(
        tuple(series_by_value.values())
    ):
        return

    source_values = _ordered_phase_values(
        source_keyword,
        series_by_value,
    )
    phase_identifiers = _phase_identifiers(source_values)
    phases = tuple(
        DicomPhaseRecord(
            phase_identifier=phase_identifiers[source_value],
            instances=series_by_value[source_value].instances,
        )
        for source_value in source_values
    )
    for _, original_series in phase_series:
        series_uid = original_series.series_instance_uid
        records_by_uid[series_uid] = replace(
            original_series,
            phases=phases,
            phase_source_keyword=source_keyword,
        )
        linked_uids.add(series_uid)


def _cross_series_phase_marker(
    series: DicomSeriesRecord,
    *,
    source_keyword: str,
) -> tuple[int | float | str, str] | None:
    description_marker = _series_description_phase_marker(
        series.series_description
    )
    if source_keyword == "SeriesDescriptionPhaseSuffix":
        return description_marker

    source_values: set[int | float | str] = set()
    for instance in series.instances:
        source_value = instance.phase_value(source_keyword)
        if source_value is None:
            return None
        if isinstance(source_value, float):
            source_value = round(source_value, 6)
        source_values.add(source_value)
        if len(source_values) > 1:
            return None

    if not source_values:
        return None
    description_base = (
        description_marker[1]
        if description_marker is not None
        else series.series_description.strip()
    )
    if not description_base:
        return None
    return next(iter(source_values)), description_base


def _series_description_phase_marker(
    series_description: str,
) -> tuple[int | float, str] | None:
    match = _SERIES_DESCRIPTION_PHASE_PATTERN.fullmatch(
        series_description.strip()
    )
    if match is None:
        gated = _GATED_DESCRIPTION_PATTERN.fullmatch(series_description.strip())
        if gated is None or not 0 <= float(gated.group("value")) < 100:
            return None
        base = re.sub(r"\^I\d+$", "", gated.group("base").strip(), flags=re.IGNORECASE)
        if not base:
            return None
        return round(float(gated.group("value")), 6), base + ", Gated, %" + gated.group("suffix").upper()

    description_base = match.group("base").rstrip(" _-")
    if not description_base:
        return None
    raw_value = match.group("value")
    phase_value: int | float = (
        int(raw_value)
        if "." not in raw_value
        else round(float(raw_value), 6)
    )
    return phase_value, description_base


def _series_geometry_signature(
    series: DicomSeriesRecord,
) -> tuple[tuple[object, ...], ...] | None:
    if len(series.instances) < 2 or any(
        instance.number_of_frames != 1 and instance.frame_index is None
        for instance in series.instances
    ):
        return None
    signature = tuple(
        _instance_geometry_signature(instance)
        for instance in series.instances
    )
    if any(item is None for item in signature):
        return None
    if len(set(signature)) != len(signature):
        return None
    return cast(tuple[tuple[object, ...], ...], signature)


def _matches_expected_phase_count(
    series_records: tuple[DicomSeriesRecord, ...],
) -> bool:
    expected_counts = {
        expected_count
        for series in series_records
        for instance in series.instances
        for expected_count in (
            instance.number_of_temporal_positions,
            instance.number_of_phases,
        )
        if expected_count is not None
    }
    return (
        len(expected_counts) <= 1
        and (
            not expected_counts
            or next(iter(expected_counts)) == len(series_records)
        )
    )


def series_gaps(group, unreadable, evidence, instances=()):
    """Resolve damaged siblings for one original series, including a lost study UID."""
    if not unreadable:
        return (), ()
    groups = (group, ("", group[1])) if group[0] else (group,)
    missing = {pair for key in groups for pair in unreadable.get(key, ())}
    if not missing:
        return (), ()
    observations = {entry for key in groups for entry in evidence.get(key, ())} if evidence else set()
    observations = coalesce_observations(observations)
    # Split display series and retries can repeat one observation. Different
    # observations under one UID pair must survive a single-file replacement.
    if len({(a, b) for a, b, _ in observations}) < len(observations):
        missing.add(("", ""))
    if ("", "") in missing:
        # This series requires a fresh scan anyway. Do not accumulate a
        # growing history of failures on further retries.
        observations.clear()
    elif observations:
        # A verified replacement may coexist with the same damaged member in
        # a retained ZIP. A different failure, even at the same position, stays.
        for instance in instances:
            if not (stamp := instance.repaired_observation):
                continue
            pair = instance.file_identity[:2]
            entry = (*pair, stamp)
            if entry not in observations or not matches_header(instance, stamp):
                continue
            # The replacement may have disappeared or been overwritten with
            # the original damage since its approval. Check only exact retries.
            try:
                if instance.source_revision != file_revision(instance.path):
                    continue
            except OSError as exc:
                if _system_failure(exc):
                    raise
                continue
            missing.discard(pair)
            observations.remove(entry)
    return tuple(sorted(missing)), tuple(sorted(observations))


def _has_display_group(instance):
    """Only these sources already have a distinct ID in a separate scan."""
    from isotome_core.enhanced_frames import ENHANCED_CT_CLASSES
    modality = instance.modality.upper()
    return not instance.image_facts and (modality == "MR" or
            (modality == "CT" and instance.sop_class_uid in ENHANCED_CT_CLASSES))


def is_legacy_capture_stack(instances):
    """Older workspaces kept these distinct groups in one 2D-only stack."""
    return (bool(instances) and instances[0].modality.upper() in ("MR", "CT")
            and any(i.image_facts for i in instances)
            and any(_has_display_group(i) for i in instances))


def _display_records(instances, legacy_capture_uids, *, link_ct):
    from isotome_core.mr import split_mr_series
    from isotome_core.ct import split_ct_series

    modality = instances[0].modality.upper()
    if any(i.image_facts for i in instances):
        # Preserve the presentation stack's original UID without swallowing
        # stable MR echo or enhanced CT groups seen in a separate scan.
        if modality not in ("CT", "MR") or instances[0].series_instance_uid in legacy_capture_uids:
            yield _build_series_record(instances)
            return
        raw, grouped = [], []
        for item in instances:
            (grouped if _has_display_group(item) else raw).append(item)
        yield _build_series_record(raw)
        if not grouped:
            return
        instances = grouped
    if modality == "CT":
        records = split_ct_series(instances, _build_series_record)
        yield from _link_internal_ct(records) if link_ct else records
    else:
        yield from split_mr_series(instances, _build_series_record)


def _build_series_from_map(
    series_map: dict[tuple[str, str], list[DicomInstanceMeta]],
    *,
    link_cross_series: bool = True, saved_ct_phases=(), legacy_capture_uids=(),
    unreadable=None, evidence=None,
) -> list[DicomSeriesRecord]:
    require_unique_series_studies(series_map)
    for instances in series_map.values():
        require_consistent_series(instances)
    series = []
    for group, instances in series_map.items():
        missing, observations = series_gaps(group, unreadable, evidence, instances)
        records = _display_records(instances, legacy_capture_uids, link_ct=link_cross_series and not missing)
        if missing:
            # Never infer a temporal peer or reconstruct through a known gap.
            series.extend(replace(s, unreadable_instances=missing, unreadable_evidence=observations,
                                  phases=(), phase_source_keyword=None)
                          for s in records)
        else:
            series.extend(records)
    return (
        _link_cross_series_phases(series, saved_ct_phases=saved_ct_phases)
        if link_cross_series
        else series
    )


class DicomFolderScanner:
    def scan(self, folder_path, *, cancelled=lambda: False,
             can_publish=lambda: True, validate_payload=None) -> Iterator[DicomFolderScanSnapshot]:
        folder = Path(folder_path).expanduser()
        if not folder.exists():
            raise FileNotFoundError(f"Folder does not exist: {folder}")

        if not folder.is_dir():
            raise NotADirectoryError(f"Path is not a folder: {folder}")

        yield from self.scan_files(_iter_visible_files(folder), folder=folder,
                                   cancelled=cancelled, can_publish=can_publish,
                                   validate_payload=validate_payload)

    def scan_files(self, files, *, folder, cancelled=lambda: False,
                   snapshot_interval=0.0, can_publish=lambda: True,
                   progress=lambda processed, dicom, skipped: None,
                   image_found=lambda path: None, validate_payload=None):
        """Group a mixed file selection with the same spatial/4D rules as folders."""
        folder = Path(folder)
        total_file_count = 0
        skipped_file_count = 0
        duplicate_file_count = 0
        unreadable_file_count = 0
        unreadable = defaultdict(set)
        evidence = defaultdict(set)
        source_index = SourceFrameIndex()
        file_count = 0
        seen = set()

        def snapshot(*, final):
            return DicomFolderScanSnapshot(
                folder=folder,
                total_file_count=total_file_count,
                dicom_file_count=file_count,
                skipped_file_count=skipped_file_count,
                duplicate_file_count=duplicate_file_count,
                unreadable_file_count=unreadable_file_count,
                unreadable_sources=frozenset((*group, *pair) for group, pairs in unreadable.items()
                                             for pair in pairs),
                unreadable_evidence=frozenset((*group, *entry) for group, entries in evidence.items()
                                              for entry in entries),
                series=_build_series_from_map(source_index.series_map(), link_cross_series=final,
                                              unreadable=unreadable, evidence=evidence),
            )

        last_snapshot = time.monotonic()
        for file_path in files:
            if cancelled():
                break
            file_path = Path(file_path)
            resolved = file_path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            total_file_count += 1
            try:
                frames = (_read_frames(file_path) if validate_payload is None
                          else _read_frames(file_path, validate_payload=validate_payload))
            except _UnreadableHeader as failure:
                unreadable_file_count += 1
                if failure.group:
                    identities = unreadable[failure.group]
                    if failure.identity in identities and (not failure.observation
                            or (*failure.identity, failure.observation) not in evidence[failure.group]):
                        # Two damaged sources can reuse both UIDs. No subsequent
                        # single file can prove both gaps were repaired.
                        identities.add(("", ""))
                    identities.add(failure.identity)
                    if failure.observation:
                        evidence[failure.group].add((*failure.identity, failure.observation))
                frames = ()
            instance = frames[0] if frames else None
            if instance is not None:
                image_found(file_path)
            if frames:
                new_frame = False
                for frame in frames:
                    new_frame = source_index.add(frame) or new_frame
                if new_frame:
                    file_count += 1
                else:
                    duplicate_file_count += 1
                    skipped_file_count += 1
            else:
                skipped_file_count += 1

            progress(total_file_count, file_count, skipped_file_count)
            if time.monotonic() - last_snapshot < snapshot_interval or not can_publish():
                continue
            yield snapshot(final=False)
            # Start the interval after aggregation/consumer work, not before it.
            last_snapshot = time.monotonic()

        progress(total_file_count, file_count, skipped_file_count)
        yield snapshot(final=True)


def _instance_sort_key(
    instance: DicomInstanceMeta,
) -> tuple[int, float, int, str]:
    instance_number = (
        instance.instance_number if instance.instance_number is not None else 1_000_000
    )
    orientation = instance.image_orientation_patient
    position = instance.image_position_patient

    if orientation is not None and position is not None:
        row_x, row_y, row_z, column_x, column_y, column_z = orientation
        normal = (
            row_y * column_z - row_z * column_y,
            row_z * column_x - row_x * column_z,
            row_x * column_y - row_y * column_x,
        )
        spatial_position = sum(
            normal_component * position_component
            for normal_component, position_component in zip(normal, position)
        )
        return 0, spatial_position, instance_number, str(instance.path)

    return 1, float(instance_number), instance_number, str(instance.path)
