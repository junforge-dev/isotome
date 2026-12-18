"""Which non-enhanced image objects have directly addressable 2-D frames?"""
from math import isclose, isfinite

from pydicom import uid
from pydicom.datadict import tag_for_keyword

from isotome_core.errors import IsotomeValueError


# This reader builds one record per frame. Bound even malformed color objects
# before allocating the index. This is an implementation limit, not a DICOM limit.
MAX_INDEXED_FRAMES = 16384
US_MULTI = uid.UltrasoundMultiFrameImageStorage
XA_RF = frozenset((uid.XRayAngiographicImageStorage, uid.XRayRadiofluoroscopicImageStorage))
SC_GRAY = {uid.MultiFrameGrayscaleByteSecondaryCaptureImageStorage: 8,
           uid.MultiFrameGrayscaleWordSecondaryCaptureImageStorage: 16}
SC_RGB = uid.MultiFrameTrueColorSecondaryCaptureImageStorage
REQUIRES_COUNT = frozenset((US_MULTI, SC_RGB, *SC_GRAY))

_SC_SHARED = frozenset(map(tag_for_keyword, (
    "PixelMeasuresSequence", "PlaneOrientationSequence", "PixelValueTransformationSequence",
    "UnassignedSharedConvertedAttributesSequence")))
_SC_PLANE = frozenset(map(tag_for_keyword, (
    "FrameContentSequence", "PlanePositionSequence", "UnassignedPerFrameConvertedAttributesSequence")))
_SC_TRANSFORM = frozenset(map(tag_for_keyword, ("RescaleSlope", "RescaleIntercept", "RescaleType")))


def sc_plane_aspect(ds):
    measures, = ds.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence
    row, column = map(float, measures.PixelSpacing)
    if not (row > 0 and column > 0 and isfinite(row / column) and row / column > 0):
        raise ValueError("Invalid SC pixel geometry")
    return row / column


def _simple_sc_planes(ds, count, index):
    """Accept only spatial SC groups with one common 2D display transform.

    At scan/export preflight check the complete object. An indexed read only
    needs the addressed group, avoiding a quadratic walk during playback.
    """
    if (ds.get("FrameIncrementPointer") != 0x52009230 or ds.PhotometricInterpretation != "MONOCHROME2"
            or ds.PixelRepresentation != 0 or ds.get("PresentationLUTShape", "IDENTITY") != "IDENTITY"
            or ds.get("ModalityLUTSequence") or ds.get("PresentationLUTSequence")):
        return False
    shared, = ds.SharedFunctionalGroupsSequence
    frames = ds.PerFrameFunctionalGroupsSequence
    if (len(frames) != count or not shared.keys() <= _SC_SHARED
            or any(shared.get("UnassignedSharedConvertedAttributesSequence", ()))):
        return False
    aspect = sc_plane_aspect(ds)
    for key in ("PixelSpacing", "PixelAspectRatio", "NominalScannedPixelSpacing", "ImagerPixelSpacing"):
        if key in ds:
            row, col = map(float, ds.get(key))
            if row <= 0 or col <= 0 or not isclose(row / col, aspect, rel_tol=1e-5):
                return False
    if (float(ds.get("RescaleSlope", 1)) != 1 or float(ds.get("RescaleIntercept", 0)) != 0
            or ds.get("RescaleType", "US") != "US"):
        return False
    if "PixelValueTransformationSequence" in shared:
        transform, = shared.PixelValueTransformationSequence
        if (transform.keys() != _SC_TRANSFORM or float(transform.RescaleSlope) != 1
                or float(transform.RescaleIntercept) != 0 or transform.RescaleType != "US"):
            return False
    if index is not None:
        if not 0 <= index < count:
            return False
        frames = (frames[index],)
    return all(group.keys() <= _SC_PLANE
               and len(group.PlanePositionSequence) == 1 and len(group.FrameContentSequence) == 1
               and not any(group.get("UnassignedPerFrameConvertedAttributesSequence", ()))
               for group in frames)


def supported_color_layout(ds):
    """An RGB or YBR header must never be interpreted as scalar luminance."""
    pi = str(ds.get("PhotometricInterpretation", "")).strip().upper()
    samples = ds.get("SamplesPerPixel")
    if pi == "PALETTE COLOR":
        return samples == 1 and ds.get("SOPClassUID") != SC_RGB
    # Direct components are unsigned. A signed interpretation turns bright
    # components into negative values that would be clipped to black. A palette
    # index may instead be signed and is resolved by its LUT descriptor above.
    return (samples == 3 and ds.get("PixelRepresentation") == 0
            and pi in ("RGB", "YBR_FULL", "YBR_FULL_422", "YBR_RCT", "YBR_ICT")
            and ds.get("PlanarConfiguration") in (0, 1))


def ordinary_frame_count(ds, *, frame_index=None):
    """Return 1 for stills, the frame count for clips, 0 for unsafe layouts.

    Enhanced images use their own functional group handling. Never interpret
    e.g. NM dimensions, video streams or an invalid count as a cine stack.
    """
    sop = str(ds.get("SOPClassUID", ""))
    if "NumberOfFrames" not in ds:
        return 0 if sop in REQUIRES_COUNT else 1
    try:
        count = int(str(ds.NumberOfFrames))
        if not 1 <= count <= MAX_INDEXED_FRAMES:
            return 0
        if count == 1 and sop not in REQUIRES_COUNT:
            return count
        if "PerFrameFunctionalGroupsSequence" in ds or "SharedFunctionalGroupsSequence" in ds:
            if frame_index is None:
                frame_index = getattr(ds, "_voxplane_frame_index", None)
            if sop not in SC_GRAY or not _simple_sc_planes(ds, count, frame_index):
                return 0
        pi = str(ds.PhotometricInterpretation).strip().upper()
        bits, stored = int(ds.BitsAllocated), int(ds.BitsStored)
        if (int(ds.Rows) <= 0 or int(ds.Columns) <= 0 or bits not in (8, 16)
                or not 0 < stored <= bits or int(ds.HighBit) != stored - 1
                or int(ds.PixelRepresentation) not in (0, 1)):
            return 0
        samples = int(ds.SamplesPerPixel)
        if pi in ("MONOCHROME1", "MONOCHROME2") and samples == 1:
            if sop in XA_RF or sop == US_MULTI or SC_GRAY.get(sop) == bits:
                return count
        # Preserve generic SC files written by legacy color capture devices.
        elif sop in (US_MULTI, SC_RGB, uid.SecondaryCaptureImageStorage) and supported_color_layout(ds):
            return count
    except (ValueError, TypeError, AttributeError, OverflowError, IndexError, ZeroDivisionError):
        pass
    return 0


def check_frame_index(ds, index):
    count = ordinary_frame_count(ds, frame_index=index)
    if not count or (index is None and count != 1) or (index is not None and not 0 <= index < count):
        raise IsotomeValueError("viewer.frameLayoutUnsupported")
