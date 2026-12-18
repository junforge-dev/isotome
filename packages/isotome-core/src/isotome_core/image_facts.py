"""Header-only facts for presentation images. No patient or pixel data here."""
from dataclasses import dataclass

from pydicom import uid

from isotome_core.ordinary_frames import SC_GRAY, SC_RGB, US_MULTI, ordinary_frame_count
from isotome_core.errors import IsotomeValueError


_KINDS = {
    uid.ComputedRadiographyImageStorage: "CR",
    uid.DigitalXRayImageStorageForPresentation: "DX",
    uid.DigitalXRayImageStorageForProcessing: "DX",
    uid.VLEndoscopicImageStorage: "ES",
    uid.VLPhotographicImageStorage: "XC",
    uid.VideoEndoscopicImageStorage: "ES",
    uid.VideoPhotographicImageStorage: "XC",
    uid.SecondaryCaptureImageStorage: "SC",
    SC_RGB: "SC",
    **dict.fromkeys(SC_GRAY, "SC"),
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


def _code(ds, key):
    return str(ds.get(key, "") or "").strip().upper()


def _reason(ds, sop, kind, modality, intent, count):
    syntax = str(getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", ""))
    if (sop in (uid.VideoEndoscopicImageStorage, uid.VideoPhotographicImageStorage)
            or syntax in uid.MPEGTransferSyntaxes):
        return "basic.video"
    if sop in (uid.EnhancedXAImageStorage, uid.EnhancedXRFImageStorage):
        return "basic.enhancedProjection"
    if kind != "SC" and modality and modality != kind:
        return "basic.modalityConflict"
    if kind in ("DX", "CR"):
        processing = sop == uid.DigitalXRayImageStorageForProcessing
        if intent and intent != ("FOR PROCESSING" if processing else "FOR PRESENTATION"):
            return "basic.intentConflict"
        if processing:
            return "basic.processing"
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
        if kind in ("DX", "CR", "XA", "RF") or gray:
            return "viewer.frameLayoutUnsupported"
        if int(ds.SamplesPerPixel) not in (1, 3):
            return "viewer.colorEncodingUnsupported"
    except (ValueError, TypeError, AttributeError, OverflowError):
        return "viewer.frameLayoutUnsupported"
    return ""


def image_facts(ds) -> ImageFacts | None:
    """Leave CT, MR, PET and other specialized objects on their existing paths."""
    sop = str(ds.get("SOPClassUID", ""))
    kind = _KINDS.get(sop)
    if kind is None:
        return None
    modality, intent = _code(ds, "Modality"), _code(ds, "PresentationIntentType")
    count = ordinary_frame_count(ds)
    reason = _reason(ds, sop, kind, modality, intent, count)
    burned = _code(ds, "BurnedInAnnotation")
    side = _code(ds, "ImageLaterality") or _code(ds, "Laterality")
    return ImageFacts(sop, modality, kind, intent, count, reason, burned if burned in ("YES", "NO") else "",
                      _code(ds, "ViewPosition"), side if side in ("L", "R", "B", "U") else "")


def check_presentation(ds):
    facts = image_facts(ds)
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
