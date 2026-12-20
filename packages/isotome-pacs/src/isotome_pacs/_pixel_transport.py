"""Check a staged image's pixel element framing without decoding the image."""
from struct import unpack

from pydicom import uid
from pydicom.filereader import data_element_generator

from isotome_core.enhanced_frames import ENHANCED_CT_CLASSES, ENHANCED_MR_CLASSES
from isotome_core.messages import message as _msg
from isotome_core.ordinary_frames import SC_PLANES, US_MULTI, XA_RF
from isotome_core.pixel_codecs import PLUGINS
from isotome_pacs.client import PacsError, check_cancel


# Require local pixel data only for supported image storage classes and
# transfer syntaxes. SR, presentation states and referenced data may omit it.
_IMAGES = {
    uid.CTImageStorage, *ENHANCED_CT_CLASSES, uid.MRImageStorage, *ENHANCED_MR_CLASSES,
    uid.PositronEmissionTomographyImageStorage, uid.ComputedRadiographyImageStorage,
    uid.DigitalXRayImageStorageForPresentation, uid.DigitalXRayImageStorageForProcessing,
    uid.VLEndoscopicImageStorage, uid.VLPhotographicImageStorage,
    uid.SecondaryCaptureImageStorage, *SC_PLANES, uid.UltrasoundImageStorage, US_MULTI, *XA_RF,
}
_NATIVE = frozenset(uid.UncompressedTransferSyntaxes)


def _pixel_element(stream, syntax):
    # dcmread(stop_before_pixels=True) leaves us at the tag. Let the same
    # parser handle byte order and mixed VR, stopping before the value again.
    element = None

    def stop(tag, _vr, length):
        nonlocal element
        if tag in (0x7FE00010, 0x7FE00008, 0x7FE00009):
            element = stream.tell(), length
        return True

    next(data_element_generator(stream, syntax.is_implicit_VR, syntax.is_little_endian,
                                stop_when=stop), None)
    if element is None:
        raise PacsError(_msg('text.0337'))
    return element


def _complete_fragments(stream, offset, end, cancel):
    # PS3.5 A.4: a possibly empty Basic Offset Table, one or more fragments,
    # then a zero-length Sequence Delimitation Item. Trailing tags are legal.
    items = 0
    while offset + 8 <= end:
        check_cancel(cancel)
        stream.seek(offset)
        raw = stream.read(8)
        if len(raw) != 8:
            return False
        group, tag, length = unpack("<HHI", raw)
        if (group, tag) == (0xFFFE, 0xE0DD):
            return items >= 2 and length == 0
        if (group, tag) != (0xFFFE, 0xE000):
            return False
        if (items == 0 and length % 4) or (items and (length < 2 or length % 2)):
            return False
        offset += 8 + length
        items += 1
    return False


def validate_payload(stream, dataset, *, cancel):
    """Reject incomplete transfers. A complete but unrenderable object remains inspectable."""
    meta = dataset.file_meta
    sop = dataset.get("SOPClassUID") or meta.get("MediaStorageSOPClassUID")
    if str(sop) not in _IMAGES:
        return
    syntax = meta.get("TransferSyntaxUID")
    if not isinstance(syntax, str):
        return
    if syntax not in _NATIVE and syntax not in PLUGINS:
        return
    if not isinstance(syntax, uid.UID):
        syntax = uid.UID(syntax)
    check_cancel(cancel)
    if syntax == uid.DeflatedExplicitVRLittleEndian:
        # The scanner has already inflated this dataset into a seekable buffer.
        stream = dataset.buffer
    offset, length = _pixel_element(stream, syntax)
    stream.seek(0, 2)
    end = stream.tell()
    if syntax in _NATIVE:
        complete = 0 < length < 0xFFFFFFFF and offset + length <= end
    else:
        complete = length == 0xFFFFFFFF and _complete_fragments(stream, offset, end, cancel)
    if not complete:
        raise PacsError(_msg('text.0337'))
