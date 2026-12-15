"""CT display groups and HU/geometry eligibility.

Keep source UIDs and frame indices intact. HU analysis and volume tools require
HU grayscale frames; derived scalar/color frames may use the 2D pipeline.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from math import isfinite
from typing import TYPE_CHECKING

from isotome_core.model.dicom_types import PixelValueMeta
from isotome_core.enhanced_frames import ENHANCED_CT_CLASSES, is_enhanced_ct
from isotome_core.messages import message as _msg


if TYPE_CHECKING:
    from pydicom.dataset import Dataset


# Acquisition timestamps/exposure vary per slice and are deliberately excluded.
# Unknown declared non-spatial dimensions are included separately by the scanner.
_GROUP_ATTRIBUTES = (
    "StackID", "TemporalPositionIdentifier", "TemporalPositionTimeOffset",
    "NominalPercentageOfCardiacPhase", "NominalPercentageOfRespiratoryPhase",
    "NominalCardiacTriggerDelayTime", "NominalRespiratoryTriggerDelayTime",
    "FrameType", "ImageType", "PixelPresentation", "VolumetricProperties",
    "VolumeBasedCalculationTechnique", "AcquisitionType", "ConvolutionKernel",
    "ConvolutionKernelGroup", "ReconstructionAlgorithm", "ReconstructionDiameter",
    "ReconstructionFieldOfView", "RescaleType", "MultienergyCTAcquisition",
)


def _values(value):
    if value is None:
        return ()
    if isinstance(value, str) or not hasattr(value, "__iter__"):
        return (str(value),)
    return tuple(str(v) for v in value)


def ct_rescale(dataset) -> tuple[float, float] | None:
    """Return the linear transform of this classic instance or flattened Enhanced frame."""
    # DICOM modality processing applies a populated LUT before considering a
    # slope/intercept pair. Such pixels do not represent this linear transform.
    if dataset.get("ModalityLUTSequence"):
        return None
    try:
        slope, intercept = float(dataset.RescaleSlope), float(dataset.RescaleIntercept)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    if not isfinite(slope) or not isfinite(intercept) or slope == 0:
        return None
    return slope, intercept


def ct_uses_stored_values(dataset) -> bool:
    return (str(dataset.get("Modality", "")).upper() == "CT"
            and not dataset.get("ModalityLUTSequence") and ct_rescale(dataset) is None)


def uncalibrated_ct_values() -> PixelValueMeta:
    return PixelValueMeta(unit="a.u.", quantification="unavailable", warning=_msg("ct.invalidRescale"))


def _image_type(dataset):
    return tuple(v.strip().upper() for v in _values(getattr(dataset, "ImageType", None)))


def ct_frame_group(dataset):
    attributes = []
    for name in _GROUP_ATTRIBUTES:
        if name in dataset:
            element = dataset.data_element(name)
            values = _values(element.value)
            if element.VR == "CS" or (name == "RescaleType" and
                                      str(element.value).strip().upper() == "HU"):
                values = tuple(v.strip().upper() for v in values)
            attributes.append((name, values))
    return tuple(attributes)


def validate_ct_dataset(dataset):
    """Check whether the Enhanced frame can be displayed, independently of HU eligibility."""
    if not is_enhanced_ct(dataset):
        return
    frame = getattr(dataset, "_voxplane_frame_index", None)
    if frame is None or not 0 <= frame < int(getattr(dataset, "NumberOfFrames", 0)):
        raise ValueError(_msg("ct.invalidFrames"))
    if (str(getattr(dataset, "Modality", "")).upper() != "CT"
            or int(getattr(dataset, "SamplesPerPixel", 0)) != 1
            or str(getattr(dataset, "PhotometricInterpretation", "")) != "MONOCHROME2"
            or int(getattr(dataset, "Rows", 0)) < 1 or int(getattr(dataset, "Columns", 0)) < 1):
        raise ValueError(_msg("ct.unsupportedPixels"))
    presentation = str(getattr(dataset, "PixelPresentation", "MONOCHROME")).strip().upper()
    if presentation == "COLOR":
        from isotome_core.ct_display import palette_lut
        try:
            palette_lut(dataset)
        except (AttributeError, TypeError, ValueError):
            raise ValueError(_msg("ct.unsupportedPixels")) from None
    elif presentation != "MONOCHROME":
        raise ValueError(_msg("ct.unsupportedPixels"))


def classic_ct_value_meta(dataset: Dataset) -> PixelValueMeta:
    """Identify the modality-rescaled domain for single-frame CT images."""
    from pydicom.uid import CTImageStorage
    if ct_rescale(dataset) is None:
        return uncalibrated_ct_values()
    source = str(getattr(dataset, "RescaleType", "") or "").strip()
    if source:
        unit = {"HU": "HU", "MGML": "mg/mL", "US": "a.u.", "UNSPECIFIED": "a.u."}.get(
            source.upper(), source)
        return PixelValueMeta(unit=unit, source_unit=source)

    image_type = _image_type(dataset)
    energy = str(getattr(dataset, "MultienergyCTAcquisition", "NO")).strip().upper()
    classic = str(getattr(dataset, "SOPClassUID", "")) == CTImageStorage
    original = (len(image_type) >= 3 and image_type[0] == "ORIGINAL"
                and image_type[2] not in ("", "LOCALIZER", "SCOUT"))
    # Older classic stacks may omit ImageType entirely. Retain their historical
    # HU interpretation only with a valid single-frame grayscale calibration.
    legacy = (not image_type and not any(k in dataset for k in
              ("DerivationDescription", "DerivationCodeSequence", "SourceImageSequence"))
              and str(getattr(dataset, "NumberOfFrames", 1)) == "1"
              and str(getattr(dataset, "SamplesPerPixel", "")) == "1"
              and getattr(dataset, "PhotometricInterpretation", "") in ("MONOCHROME1", "MONOCHROME2"))
    return PixelValueMeta(unit="HU" if classic and energy == "NO" and (original or legacy) else "a.u.")


def ct_dataset_supports_hu(dataset: Dataset) -> bool:
    from pydicom.uid import CTImageStorage
    if (str(getattr(dataset, "Modality", "")).strip().upper() != "CT"
            or set(_image_type(dataset)) & {"SCOUT", "LOCALIZER"}
            or str(getattr(dataset, "SamplesPerPixel", "")) != "1"
            or getattr(dataset, "PhotometricInterpretation", "") not in ("MONOCHROME1", "MONOCHROME2")):
        return False
    if is_enhanced_ct(dataset):
        return (getattr(dataset, "_voxplane_frame_index", None) is not None
                and ct_rescale(dataset) is not None
                and str(getattr(dataset, "RescaleType", "")).strip().upper() == "HU"
                and str(getattr(dataset, "PixelPresentation", "MONOCHROME")).strip().upper() == "MONOCHROME")
    return (getattr(dataset, "SOPClassUID", "") == CTImageStorage
            and classic_ct_value_meta(dataset).unit == "HU")


def ct_hu_tools_supported(series):
    if series.modality.upper() != "CT":
        return True  # Non-CT tools have their own modality-specific capability rules.
    return bool(series.instances) and all(i.ct_hu_supported for i in series.instances)


def ct_series_error(series, *, volume=False):
    if series.modality.upper() != "CT":
        return ""
    enhanced = [i for i in series.instances if i.sop_class_uid in ENHANCED_CT_CLASSES]
    for item in enhanced:
        if item.ct_support_error:
            return item.ct_support_error
        if item.frame_index is None or not 0 <= item.frame_index < item.number_of_frames:
            return _msg("ct.invalidFrames")
    if not volume:
        return ""
    if not ct_hu_tools_supported(series):
        return _msg("ct.unsupportedUnits")
    if not enhanced:
        return ""
    first = enhanced[0]
    if len(enhanced) != len(series.instances):
        return _msg("ct.geometry")
    for item in enhanced:
        if (item.ct_frame_group != first.ct_frame_group
                or item.ct_dimension_indices != first.ct_dimension_indices
                or item.rows != first.rows or item.columns != first.columns
                or item.pixel_spacing is None or item.pixel_spacing != first.pixel_spacing
                or item.image_orientation_patient != first.image_orientation_patient
                or item.frame_of_reference_uid != first.frame_of_reference_uid):
            return _msg("ct.geometry")
        group = dict(item.ct_frame_group)
        if (set(group.get("ImageType", ())) & {"LOCALIZER", "SCOUT"}
                or group.get("VolumetricProperties", ("VOLUME",)) != ("VOLUME",)):
            return _msg("ct.geometry")
    try:
        from isotome_core.volume_view import validate_volume_series
        validate_volume_series(series)
    except ValueError:
        return _msg("ct.geometry")
    return ""


def ct_view_error(series, view):
    if series is None or view == "tag":
        return ""
    return ct_series_error(series, volume=view in ("mpr", "cpr", "3d", "comparempr", "fusion", "petctfusion", "4d"))


def split_ct_series(instances, build):
    if not instances:
        return []
    if not any(i.sop_class_uid in ENHANCED_CT_CLASSES for i in instances):
        return [build(instances)]
    groups = defaultdict(list)
    for item in instances:
        key = (item.sop_class_uid, item.ct_frame_group, item.ct_dimension_indices,
               bool(item.ct_support_error))
        groups[key].append(item)
    records = []
    for key, members in groups.items():
        record = build(members)
        digest = sha256((record.series_instance_uid + repr(key)).encode()).digest()[:16]
        values = dict(members[0].ct_frame_group)
        parts = []
        for name, label in (("StackID", "stack"), ("TemporalPositionIdentifier", "t"),
                            ("ConvolutionKernel", "kernel"),
                            ("NominalPercentageOfCardiacPhase", "cardiac%"),
                            ("NominalPercentageOfRespiratoryPhase", "resp%")):
            if values.get(name):
                parts.append(label + "=" + "/".join(values[name]))
        if members[0].ct_dimension_indices:
            parts.append("dim=" + "/".join(str(v[-1]) for v in members[0].ct_dimension_indices))
        description = record.series_description + (" [" + " · ".join(parts) + "]" if parts else "")
        records.append(replace(record, series_instance_uid="2.25." + str(int.from_bytes(digest, "big")),
                               series_description=description))
    return records
