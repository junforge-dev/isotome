"""CT display groups and HU/geometry eligibility.

Keep source UIDs and frame indices intact. Volume eligibility is independent of HU analysis.
A volume must have a single supported grayscale domain.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from math import isfinite
from typing import TYPE_CHECKING

from isotome_core.model.dicom_types import PixelValueMeta
from isotome_core.pixel_calibration import linear_rescale as ct_rescale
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


def ct_uses_stored_values(dataset) -> bool:
    return (str(dataset.get("Modality", "")).upper() == "CT"
            and not dataset.get("ModalityLUTSequence") and ct_rescale(dataset) is None)


def uncalibrated_ct_values() -> PixelValueMeta:
    return PixelValueMeta(unit="a.u.", ct_unit_basis="invalid", quantification="unavailable", warning=_msg("ct.invalidRescale"))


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


def ct_rescale_unit(source: str) -> str:
    """Use the same display label for both CT IODs. Keep scaled units intact."""
    return {"HU": "HU", "MGML": "mg/mL", "PCT": "%", "US": "a.u.",
            "UNSPECIFIED": "a.u.", "": "a.u."}.get(source.strip().upper(), source.strip())


def classic_ct_value_meta(dataset: Dataset) -> PixelValueMeta:
    """Identify the modality-rescaled domain for single-frame CT images."""
    from pydicom.uid import CTImageStorage
    if ct_rescale(dataset) is None:
        return uncalibrated_ct_values()
    source = str(getattr(dataset, "RescaleType", "") or "").strip()
    image_type = _image_type(dataset)
    energy = str(getattr(dataset, "MultienergyCTAcquisition", "NO")).strip().upper()
    classic = str(getattr(dataset, "SOPClassUID", "")) == CTImageStorage
    original = (classic and energy == "NO" and len(image_type) >= 3
                and image_type[0] == "ORIGINAL" and image_type[2] not in ("", "LOCALIZER", "SCOUT"))
    if source:
        unit = ct_rescale_unit(source)
        conflict = original and unit != "HU"
        return PixelValueMeta(unit=unit, source_unit=source,
                              ct_unit_basis="conflict" if conflict else "unspecified" if unit == "a.u." else "explicit",
                              warning=_msg("ct.unitConflict") if conflict else None)
    if original:
        return PixelValueMeta(unit="HU", ct_unit_basis="standard")
    # An absent required ImageType cannot establish HU, even with a valid transform.
    return PixelValueMeta(unit="a.u.", ct_unit_basis="missing", warning=_msg("ct.unitUnknown"))


_PROJECTIONS = frozenset({"SCOUT", "LOCALIZER", "MIP", "MINIP", "MAX_IP", "MIN_IP",
                          "3D", "VOLUME_RENDER", "VOLUME_RENDERING", "VR"})


def ct_energy_kev(dataset) -> float | None:
    """VMI energy is nested in the same macro in classic CT and flattened frames."""
    sequence = dataset.get("MultienergyCTCharacteristicsSequence") or ()
    if len(sequence) != 1:
        return None
    try:
        energy = float(sequence[0].MonoenergeticEnergyEquivalent)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return energy if isfinite(energy) and energy > 0 else None


def _is_section(dataset) -> bool:
    """A projection can be expressed in HU without representing a voxel."""
    image_type = _image_type(dataset)
    if (_PROJECTIONS.intersection(image_type)
            or ("VMI" in image_type and ct_energy_kev(dataset) is None)
            or str(dataset.get("VolumeBasedCalculationTechnique", "")).strip().upper() in _PROJECTIONS
            or str(dataset.get("VolumetricProperties", "VOLUME")).strip().upper() != "VOLUME"):
        return False
    return is_enhanced_ct(dataset) or str(dataset.get("NumberOfFrames", 1)) == "1"


def has_voi_declaration(dataset: Dataset) -> bool:
    """Check top-level WC/WW or a LUT without decoding the table during a scan."""
    def present(tag):
        item = dataset.get_item(tag)
        if item is None:
            return False
        return bool(item.length) if item.is_raw else not item.is_empty

    return ((present(0x00281050) and present(0x00281051)) or present(0x00283010))


def ct_frame_domains(dataset: Dataset) -> tuple[str, bool]:
    """Return the volume domain and plane HU eligibility in a single header pass.

    A localizer may have HU without representing a voxel. A secondary capture
    can carry both Modality=CT and RescaleType=HU without being a CT image.
    """
    from pydicom.uid import CTImageStorage
    enhanced = is_enhanced_ct(dataset)
    if (str(dataset.get("Modality", "")).strip().upper() != "CT"
            or (not enhanced and dataset.get("SOPClassUID") != CTImageStorage)
            or str(dataset.get("SamplesPerPixel", "")) != "1"
            or dataset.get("PhotometricInterpretation") not in ("MONOCHROME1", "MONOCHROME2")):
        return "", False
    if enhanced:
        if (getattr(dataset, "_voxplane_frame_index", None) is None
                or str(dataset.get("PixelPresentation", "MONOCHROME")).strip().upper() != "MONOCHROME"
                or ct_rescale(dataset) is None):
            return "", False
        unit = str(dataset.get("RescaleType", "")).strip().upper()
        has_hu = unit == "HU"
    else:
        if str(dataset.get("NumberOfFrames", 1)) != "1":
            return "", False
        meta = classic_ct_value_meta(dataset)
        has_hu = meta.unit == "HU"
    if not _is_section(dataset):
        return "", has_hu
    if has_hu:
        return "HU", True
    if (dataset.get("Modality") != "CT" or dataset.get("SamplesPerPixel") != 1
            or dataset.get("RealWorldValueMappingSequence")
            or dataset.get("MultienergyCTAcquisition", "NO") != "NO"):
        return "", False
    if enhanced:
        if (unit == "US" and dataset.get("PixelPresentation") == "MONOCHROME"
                and dataset.get("VolumetricProperties") == "VOLUME"
                and _image_type(dataset)[:1] == ("DERIVED",)):
            return "US", False
    elif meta.ct_unit_basis == "unspecified":
        return "US", False
    elif meta.ct_unit_basis == "missing" and not _image_type(dataset) and not any(
            k in dataset for k in ("DerivationDescription", "DerivationCodeSequence", "SourceImageSequence")):
        return "legacy", False
    return "", False


def ct_has_hu_pixels(dataset: Dataset) -> bool:
    """Per-frame CT readout, independent of eligibility for volumetric tools."""
    return ct_frame_domains(dataset)[1]


def ct_dataset_supports_hu(dataset: Dataset) -> bool:
    return ct_volume_domain(dataset) == "HU"


def ct_volume_domain(dataset):
    """Empty for unsupported volumes. US is a source domain, never inferred HU."""
    return ct_frame_domains(dataset)[0]


def volume_domain(instance):
    return "HU" if instance.ct_hu_supported else instance.ct_scalar_domain


def ct_hu_tools_supported(series):
    if series.modality.upper() != "CT":
        return True  # Non-CT tools have their own modality-specific capability rules.
    return bool(series.instances) and all(i.ct_hu_supported for i in series.instances)


# Only identifiers and nominal bins describe a common time coordinate.
# Per-slice acquisition times and actual trigger delays can legitimately vary.
_CT_BIN_KEYS = frozenset({"TemporalPositionIndex", "TemporalPositionIdentifier", "PhaseNumber",
                          "TemporalPositionTimeOffset", "NominalPercentageOfCardiacPhase",
                          "NominalPercentageOfRespiratoryPhase"})


def _ct_bin(instance):
    result = tuple((name, value) for name, value in instance.phase_values if name in _CT_BIN_KEYS)
    if not result and max(instance.number_of_temporal_positions or 0, instance.number_of_phases or 0) > 1:
        # Without a stronger index, the only available trigger bins cannot
        # be combined into one grid when the acquisition declares phases.
        return tuple((k, v) for k, v in instance.phase_values if k == "TriggerTime")
    return result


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
    domains = {volume_domain(i) for i in series.instances}
    if not domains or "" in domains or len(domains) != 1:
        return _msg("ct.unsupportedUnits")
    # Uniform slice spacing does not prove the samples belong to one acquisition.
    if (len({i.ct_reconstruction for i in series.instances}) != 1
            or len({_ct_bin(i) for i in series.instances}) != 1
            or (series.phases and any(len(p.instances) < len(series.instances) for p in series.phases))):
        return _msg("ct.geometry")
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


def _spatial_view_error(series):
    if error := ct_series_error(series, volume=True):
        return error
    if series.instances[0].sop_class_uid not in ENHANCED_CT_CLASSES:
        # Classic slices also need consistent directions, spacing and positions.
        # Use the builder's checks without allocating a volume or decoding data.
        from isotome_core.volume_manager import VolumeBuildError, VolumeManager
        try:
            VolumeManager.validate_reconstruction_grid(series)
        except (ValueError, VolumeBuildError):
            return _msg("ct.geometry")
    return ""


def ct_view_error(series, view):
    if series is None or series.modality.upper() != "CT" or view == "tag":
        return ""
    if view in ("fusion", "petctfusion") and not ct_hu_tools_supported(series):
        return _msg("ct.unsupportedUnits")
    if view == "4d" and series.phases:
        # Same-Series 4D retains the original interleaved 2D stack. Only
        # a single temporal bin may be submitted for spatial reconstruction.
        for phase in series.phases:
            if error := _spatial_view_error(replace(series, instances=phase.instances, phases=())):
                return error
        return ""
    if view in ("mpr", "cpr", "3d", "comparempr", "fusion", "petctfusion", "4d"):
        return _spatial_view_error(series)
    return ct_series_error(series)


def _ct_group_key(item):
    return (item.sop_class_uid, item.ct_frame_group, item.ct_dimension_indices, bool(item.ct_support_error))


def _ct_group_uid(uid, key):
    digest = sha256((uid + repr(key)).encode()).digest()[:16]
    return "2.25." + str(int.from_bytes(digest, "big"))


def legacy_classic_ct_uid(series):
    """Recognize classic CT IDs saved by earlier mixed classic/enhanced scans."""
    from pydicom.uid import CTImageStorage
    if series.modality.upper() != "CT" or not series.instances:
        return None
    # A later secondary capture can precede the original slices in display
    # order. Only a classic CT instance can establish the historical ID.
    for item in series.instances:
        if item.sop_class_uid == CTImageStorage and item.frame_index is None and not item.image_facts:
            return _ct_group_uid(item.series_instance_uid, _ct_group_key(item))
    return None


def split_ct_series(instances, build):
    if not instances:
        return []
    if not any(i.sop_class_uid in ENHANCED_CT_CLASSES for i in instances):
        return [build(instances)]
    groups = defaultdict(list)
    for item in instances:
        # A classic stack can already be visible when the first enhanced
        # object arrives. Only the enhanced groups need derived display IDs.
        key = _ct_group_key(item) if item.sop_class_uid in ENHANCED_CT_CLASSES else None
        groups[key].append(item)
    records = []
    for key, members in groups.items():
        record = build(members)
        if key is None:
            records.append(record)
            continue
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
        records.append(replace(record, series_instance_uid=_ct_group_uid(record.series_instance_uid, key),
                               series_description=description))
    return records
