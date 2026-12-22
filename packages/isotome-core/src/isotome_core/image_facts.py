"""Header-only facts for presentation images. No patient or pixel data here."""
from dataclasses import dataclass
from math import isfinite

from pydicom import uid
from pydicom.datadict import tag_for_keyword
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

from isotome_core.ordinary_frames import (
    SC_PLANES, SC_RGB, US_MULTI, ordinary_frame_count, sc_plane_aspect, supported_color_layout,
)
from isotome_core.errors import IsotomeValueError
from isotome_core.projection_position import Positioner, positioner


_KINDS = {
    uid.ComputedRadiographyImageStorage: "CR",
    uid.DigitalXRayImageStorageForPresentation: "DX",
    uid.DigitalXRayImageStorageForProcessing: "DX",
    uid.VLEndoscopicImageStorage: "ES",
    uid.VLPhotographicImageStorage: "XC",
    uid.VideoEndoscopicImageStorage: "ES",
    uid.VideoPhotographicImageStorage: "XC",
    uid.SecondaryCaptureImageStorage: "SC",
    **dict.fromkeys(SC_PLANES, "SC"),
    uid.MultiFrameSingleBitSecondaryCaptureImageStorage: "SC",
    uid.UltrasoundImageStorage: "US",
    US_MULTI: "US",
    uid.XRayAngiographicImageStorage: "XA",
    uid.XRayRadiofluoroscopicImageStorage: "RF",
    uid.EnhancedXAImageStorage: "XA",
    uid.EnhancedXRFImageStorage: "RF",
}


@dataclass(frozen=True, slots=True)
class ImageFacts:
    sop_class_uid: str
    modality: str
    kind: str
    intent: str
    frame_count: int
    reason: str
    burned_in: str
    view_position: str
    laterality: str
    pixel_aspect: float
    spacing_basis: str
    calibration_description: str
    recognizable: bool
    ultrasound_regions: bool
    derived: bool
    has_mask_operation: bool
    subtraction_requested: bool
    positioner: Positioner | None
    planar_rgb_capture: bool = False

    @property
    def calibrated(self):
        return self.spacing_basis in ("fiducial", "geometry", "image")


def _optional(ds, keyword):
    # Sparse ES/XC headers omit most projection and US attributes. Test the
    # tag key first to avoid an AttributeError per absent field and photo.
    tag = tag_for_keyword(keyword)
    return ds[tag].value if tag in ds.keys() else None


def _spacing(ds, kind, modality):
    """PS3.3 10.7: row then column. Display aspect does not assert a length."""
    for tag, basis in (("PixelSpacing", "uncalibrated"), ("ImagerPixelSpacing", "imager"),
                       ("NominalScannedPixelSpacing", "scanner"), ("PixelAspectRatio", "aspect")):
        pair = _optional(ds, tag)
        if pair is None or isinstance(pair, (bytes, str)):
            continue
        try:
            row, column = map(float, pair)
            aspect = row / column
            if not all(isfinite(v) and v > 0 for v in (row, column, aspect)):
                continue
        except (ZeroDivisionError, TypeError, ValueError, OverflowError):
            continue
        description = ""
        if tag == "PixelSpacing":
            if kind in ("DX", "CR"):
                calibration = _code(ds, "PixelSpacingCalibrationType")
                text = _optional(ds, "PixelSpacingCalibrationDescription")
                description = text.strip() if isinstance(text, str) else ""
                if description.upper() == "ANONYMIZED":  # earlier metadata-only exports
                    description = ""
                if calibration in ("FIDUCIAL", "GEOMETRY") and description:
                    basis = calibration.lower()
            elif (kind == "SC" and modality == "OT" and not _optional(ds, "SequenceOfUltrasoundRegions")
                  and (ds.get("SamplesPerPixel") == 3 or ds.get("PhotometricInterpretation") == "PALETTE COLOR")):
                # Legacy captures with an explicit source-image scale. Never
                # propagate an originating CT/US modality's calibration to SC.
                basis = "image"
        return aspect, basis, description
    return 1.0, "", ""


def _code(ds, key):
    return str(_optional(ds, key) or "").strip().upper()


def pixel_identity_flag(ds, keyword: str) -> str:
    """Read a CS flag consistently at scan, preview and export (PS3.5 6.2).

    A malformed multi-value flag cannot cancel an affirmative warning.
    A missing or ambiguous declaration must never become an explicit NO.
    """
    value = _optional(ds, keyword) if isinstance(ds, Dataset) else getattr(ds, keyword, None)
    if value is None:
        return ""
    items = value if isinstance(value, (MultiValue, tuple, list)) else (value,)
    flags = []
    for item in items:
        if isinstance(item, bytes):
            item = item.decode("ascii", errors="replace")
        flags.extend(v.strip().upper() for v in str(item or "").split("\\"))
    # A misplaced NUL inside a multi-value CS must not hide a warning.
    # Apply this recovery only to YES, never to certify an ambiguous NO.
    if any(v.replace("\x00", "").strip() == "YES" for v in flags):
        return "YES"
    return "NO" if flags == ["NO"] else ""


def _reason(ds, sop, kind, modality, intent, count):
    syntax = str(getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", ""))
    if (sop in (uid.VideoEndoscopicImageStorage, uid.VideoPhotographicImageStorage)
            or syntax in uid.MPEGTransferSyntaxes):
        return "basic.video"
    if sop in (uid.EnhancedXAImageStorage, uid.EnhancedXRFImageStorage):
        return "basic.enhancedProjection"
    # PS3.3 C.7.3.1.1.1 explicitly permits XA objects acquired on RF
    # equipment. The SOP, not the device, defines frame and mask semantics.
    if (kind != "SC" and modality and modality != kind
            and (kind, modality) not in (("XA", "RF"), ("CT", "XA"), ("CT", "RF"))):
        return "basic.modalityConflict"
    if kind in ("DX", "CR"):
        processing = sop == uid.DigitalXRayImageStorageForProcessing
        if intent and intent != ("FOR PROCESSING" if processing else "FOR PRESENTATION"):
            return "basic.intentConflict"
        if processing:
            return "basic.processing"
        # PS3.3 C.8.11.3: an inverse LUT and MONOCHROME1 describe the
        # same polarity. Intensity relationship sign is not a display LUT.
        shape = _code(ds, "PresentationLUTShape")
        expected = "INVERSE" if _code(ds, "PhotometricInterpretation") == "MONOCHROME1" else "IDENTITY"
        if (shape and shape != expected) or _optional(ds, "PresentationLUTSequence"):
            return "basic.polarity"
    if not count or sop == uid.MultiFrameSingleBitSecondaryCaptureImageStorage:
        return "viewer.frameLayoutUnsupported"
    if syntax:
        from isotome_core.pixel_codecs import PLUGINS
        ts = uid.UID(syntax)
        if not ts.is_transfer_syntax or (ts.is_compressed and syntax not in PLUGINS):
            return "basic.encoding"
    try:
        if (int(ds.Rows) <= 0 or int(ds.Columns) <= 0 or int(ds.BitsAllocated) not in (8, 16)
                or not 0 < int(ds.BitsStored) <= int(ds.BitsAllocated)
                or int(ds.HighBit) != int(ds.BitsStored) - 1 or int(ds.PixelRepresentation) not in (0, 1)):
            return "viewer.frameLayoutUnsupported"
        gray = _code(ds, "PhotometricInterpretation") in ("MONOCHROME1", "MONOCHROME2")
        if gray and int(ds.SamplesPerPixel) == 1:
            return ""
        if kind in ("DX", "CR", "XA", "RF", "CT") or gray:
            return "viewer.frameLayoutUnsupported"
        if not supported_color_layout(ds):
            return "viewer.colorEncodingUnsupported"
    except (ValueError, TypeError, AttributeError, OverflowError):
        return "viewer.frameLayoutUnsupported"
    return ""


def image_facts(ds, *, include_positioner=True, frame_index=None) -> ImageFacts | None:
    """Leave CT, MR, PET and other specialized objects on their existing paths."""
    sop = str(ds.get("SOPClassUID", ""))
    kind = _KINDS.get(sop)
    if kind is None:
        # Some angiography systems store a plane using the classic CT IOD.
        # Preserve the declared transform and VOI, without inferring that the
        # plane is a calibrated CT section or a frame of a native XA object.
        if sop != uid.CTImageStorage or _code(ds, "Modality") not in ("XA", "RF"):
            return None
        kind = "CT"
    modality, intent = _code(ds, "Modality"), _code(ds, "PresentationIntentType")
    count = ordinary_frame_count(ds, frame_index=frame_index)
    reason = _reason(ds, sop, kind, modality, intent, count)
    burned = pixel_identity_flag(ds, "BurnedInAnnotation")
    side = _code(ds, "ImageLaterality") or _code(ds, "Laterality")
    projection = kind in ("XA", "RF")
    types = _optional(ds, "ImageType")
    first = types if isinstance(types, str) else types[0] if types else ""
    masks = _optional(ds, "MaskSubtractionSequence") if projection else None
    has_mask = bool(masks and any(_code(item, "MaskOperation") != "NONE" for item in masks))
    spacing = ((sc_plane_aspect(ds), "aspect", "") if not reason and sop in SC_PLANES
               and "SharedFunctionalGroupsSequence" in ds else _spacing(ds, kind, modality))
    return ImageFacts(sop, modality, kind, intent, count, reason, burned,
                      _code(ds, "ViewPosition"), side if side in ("L", "R", "B", "U") else "",
                      *spacing, recognizable=pixel_identity_flag(ds, "RecognizableVisualFeatures") == "YES",
                      ultrasound_regions=bool(_optional(ds, "SequenceOfUltrasoundRegions")),
                      derived=str(first).strip().upper() == "DERIVED", has_mask_operation=has_mask,
                      subtraction_requested=projection and _code(ds, "RecommendedViewingMode") == "SUB",
                      positioner=positioner(ds, kind, count) if include_positioner and projection and not reason else None,
                      planar_rgb_capture=bool(sop == SC_RGB and not reason and ds.get("PlanarConfiguration") == 1
                                              and ds.get("PhotometricInterpretation") == "RGB"))


def check_presentation(ds, *, frame_index=None):
    facts = image_facts(ds, include_positioner=False, frame_index=frame_index)
    if facts and facts.reason:
        raise IsotomeValueError(facts.reason)
    return facts


def presentation_header(ds):
    """Never apply CT/MR/PT calibration, defaults or units to a screen capture.

    Leave the original dataset and all its tags intact for inspection and copying.
    Only the internal view of a capture needs a separate modality element.
    """
    if _KINDS.get(str(ds.get("SOPClassUID", ""))) != "SC" or ds.get("Modality") == "SC":
        return ds
    from copy import copy
    capture = copy(ds)
    capture._dict = ds._dict.copy()
    capture.add_new(0x00080060, "CS", "SC")
    return capture
