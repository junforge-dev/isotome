"""Reject side metadata before copying encoded pixels into a de-identified DICOM.

This is a marker check, not a decoder or detection of text in the image. It
does not run when rendering pixels to a new image without the original stream.
"""
from __future__ import annotations

import re
from struct import error as StructError

from pydicom import uid
from pydicom.encaps import generate_frames

from isotome_core.errors import IsotomeValueError


# Entropy-coded JPEG uses FF 00 for a literal FF. JPEG-LS uses a stuffed
# high bit instead. Skip both and restart markers without walking each byte
# in Python. A further scan or comment can follow entropy-coded data.
_AFTER_SCAN = re.compile(rb"\xff[\x80-\xcf\xd8-\xfe]")
_ENCODER = re.compile(
    rb"\x00\x01(?:"
    rb"(?:Created by (?:GDCM/)?OpenJPEG version |Kakadu-|Creator: JasPer Version )\d{1,3}\.\d{1,3}(?:\.\d{1,3})?"
    rb"|OpenJPH Ver \d{1,3}\.\d{1,3}\.\d{1,3}\.)"
)
_PADDING = (b"", b"\0", b"\xff")


def _segment_end(data: bytes, pos: int) -> int:
    size = int.from_bytes(data[pos + 2:pos + 4], "big")
    end = pos + 2 + size
    if size < 2 or end > len(data):
        raise ValueError
    return end


def _technical_app(marker: int, body: bytes) -> bool:
    # Only fixed-format color/geometry declarations. A JFIF thumbnail is
    # another image, and JFXX, EXIF, XMP, IPTC and ICC can carry free text.
    if marker == 0xE0:
        return len(body) == 14 and body.startswith(b"JFIF\0") and body.endswith(b"\0\0")
    if marker == 0xE8:
        return len(body) == 5 and body.startswith(b"mrfx")
    return marker == 0xEE and (body == b"Adobe" + bytes(5) or (len(body) == 12 and body.startswith(b"Adobe")))


def _jpeg(data: bytes) -> bool:
    if not data.startswith(b"\xff\xd8"):
        return False
    pos = 2
    scanned = False
    while pos + 1 < len(data) and data[pos] == 0xFF:
        marker = data[pos + 1]
        if marker == 0xFF:  # marker fill
            pos += 1
            continue
        if marker == 0xD9:
            return scanned and data[pos + 2:] in _PADDING
        end = _segment_end(data, pos)
        if 0xE0 <= marker <= 0xEF:
            body = data[pos + 4:end]
            if marker == 0xE8 and len(body) == 30 and body.startswith(b"SPIFF\0\x02\0"):
                # JPEG-LS SPIFF header with an empty directory and second SOI.
                # Refuse any directory entries, e.g. copyright or comments.
                terminator = b"\xff\xe8\0\x08\0\0\0\x01\xff\xd8"
                if not data.startswith(terminator, end):
                    return False
                end += len(terminator)
            elif not _technical_app(marker, body):
                return False
        elif marker == 0xDA:  # SOS
            found = _AFTER_SCAN.search(data, end)
            if not found:
                return False
            scanned = True
            end = found.start()
        elif marker not in (0xC0, 0xC1, 0xC2, 0xC3, 0xC4, 0xCC, 0xDB, 0xDC, 0xDD, 0xF7, 0xF8):
            return False  # COM and unrecognized extensions
        pos = end
    return False


def _jpeg2000(data: bytes) -> bool:
    # DICOM uses a raw codestream. JP2 container boxes can carry metadata.
    if not data.startswith(b"\xff\x4f"):
        return False
    pos = 2
    tile_end = None
    scanned = False
    while pos + 1 < len(data) and data[pos] == 0xFF:
        marker = data[pos + 1]
        if marker == 0xD9:
            return scanned and tile_end is None and data[pos + 2:] in _PADDING
        if marker == 0x93:  # SOD. FF 64 can occur in real compressed data.
            if tile_end is None or tile_end < pos + 2:
                return False
            pos, tile_end = tile_end, None
            scanned = True
            continue
        end = _segment_end(data, pos)
        if marker == 0x90:  # SOT. Psot counts from SOT, zero means last tile-part.
            if tile_end is not None or end != pos + 12:
                return False
            size = int.from_bytes(data[pos + 6:pos + 10], "big")
            tile_end = pos + size if size else len(data) - (2 if data.endswith(b"\xff\xd9") else 3)
        elif marker == 0x64 and not _ENCODER.fullmatch(data[pos + 4:end]):
            return False
        pos = end
    return False


def check_encoded_metadata(dataset) -> None:
    if "PixelData" not in dataset:
        return
    syntax = dataset.file_meta.TransferSyntaxUID
    if syntax in uid.UncompressedTransferSyntaxes or syntax == uid.RLELossless:
        return
    if syntax in uid.JPEGTransferSyntaxes or syntax in uid.JPEGLSTransferSyntaxes:
        check = _jpeg
    elif syntax in uid.JPEG2000TransferSyntaxes:
        check = _jpeg2000
    else:
        raise IsotomeValueError("export.compressedMetadata")
    try:
        expected = int(dataset.get("NumberOfFrames", 1))
        count = 0
        # Traverse all fragments, including frames beyond a malformed index.
        for frame in generate_frames(dataset.PixelData, number_of_frames=expected):
            count += 1
            if count > expected or not check(frame):
                raise ValueError
        if count == expected and count:
            return
    except (ValueError, TypeError, IndexError, OverflowError, StructError):
        pass
    raise IsotomeValueError("export.compressedMetadata")
