"""Which non-enhanced image objects have directly addressable 2-D frames?"""
from pydicom import uid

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


def supported_color_layout(ds):
    """An RGB or YBR header must never be interpreted as scalar luminance."""
    pi = str(ds.get("PhotometricInterpretation", "")).strip().upper()
    samples = ds.get("SamplesPerPixel")
    if pi == "PALETTE COLOR":
        return samples == 1 and ds.get("SOPClassUID") != SC_RGB
    return (samples == 3 and pi in ("RGB", "YBR_FULL", "YBR_FULL_422", "YBR_RCT", "YBR_ICT")
            and ds.get("PlanarConfiguration") in (0, 1))


def ordinary_frame_count(ds):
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
        if ds.get("PerFrameFunctionalGroupsSequence") or ds.get("SharedFunctionalGroupsSequence"):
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
    except (ValueError, TypeError, AttributeError, OverflowError):
        pass
    return 0


def check_frame_index(ds, index):
    count = ordinary_frame_count(ds)
    if not count or (index is None and count != 1) or (index is not None and not 0 <= index < count):
        raise IsotomeValueError("viewer.frameLayoutUnsupported")
