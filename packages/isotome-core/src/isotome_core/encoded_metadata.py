"""Reject side metadata before copying pixels into a de-identified DICOM.

Check the declared native extent, RLE planes and JPEG markers. This does
not detect text in the image. Rendering into a new image does not copy
the original stream.
"""
from __future__ import annotations

import re
from itertools import pairwise
from struct import Struct, error as StructError

from pydicom import uid
from pydicom.encaps import generate_fragmented_frames
from pydicom.pixels.utils import get_expected_length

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


_FLOAT_BITS = {"FloatPixelData": 32, "DoubleFloatPixelData": 64}


def _native(dataset, syntax, field) -> bool:
    # PS3.5 8.1.1: frame bits are concatenated before padding the field.
    # The pydicom calculation also handles subsampled YBR_FULL_422.
    if ("ExtendedOffsetTable" in dataset or "ExtendedOffsetTableLengths" in dataset
            or int(dataset.get("NumberOfFrames", 1)) < 1):
        return False
    data = dataset[field].value
    size = get_expected_length(dataset)
    if size <= 0 or len(data) < size:
        return False
    if field in _FLOAT_BITS:
        # OF and OD are already word-aligned. No spare bytes or integer
        # layout fields are needed to represent these native samples.
        return (dataset.BitsAllocated == _FLOAT_BITS[field] and dataset.SamplesPerPixel == 1
                and len(data) == size
                and not any(key in dataset for key in ("BitsStored", "HighBit", "PixelRepresentation")))
    if len(data) == size:
        return True
    # Big endian OW pairs put the last 8-bit sample after the pad byte.
    if size % 2 and syntax == uid.ExplicitVRBigEndian and dataset["PixelData"].VR == "OW":
        if data[size - 1]:
            return False
        size += 1
    # Accept old zero-filled buffers. Never copy an unverified tail, or
    # silently reinterpret it as a frame by modifying NumberOfFrames.
    return data.count(b"\0", size) == len(data) - size


_RLE_HEADER = Struct("<16I")


def _rle(data: bytes, samples: int, segments: int) -> bool:
    # PS3.5 G.5: one 64-byte header, followed by a segment per byte plane.
    offsets = _RLE_HEADER.unpack_from(data)
    if (not 1 <= segments <= 15 or offsets[0] != segments or offsets[1] != _RLE_HEADER.size
            or any(offsets[segments + 1:]) or samples <= 0):
        return False
    starts = offsets[1:segments + 1] + (len(data),)
    for pos, end in pairwise(starts):
        if end <= pos or end > len(data) or end % 2:
            return False
        # G.3: count the output of literal and repeat runs without allocating
        # decoded pixels. A decoder may stop after the last expected sample.
        remaining = samples
        while pos < end and remaining > 0:
            prefix = data[pos]
            if prefix < 128:
                remaining -= prefix + 1
                pos += prefix + 2
            elif prefix > 128:
                remaining -= 257 - prefix
                pos += 2
            else:
                return False
        if remaining or pos > end:
            return False
        if pos < end and (end - pos != 1 or data[pos] != 0):
            return False
    return True


_U32 = Struct("<I")
_U64 = Struct("<Q")


def _frames(dataset, expected: int):
    # Decoders need not read every offset. The exported object retains the
    # tables, so account for every byte against the actual fragment layout.
    # PS3.5 A.4 and PS3.3 C.7.6.3.1.8.
    data = dataset.PixelData
    basic_size, = _U32.unpack_from(data, 4)
    if expected < 1 or basic_size not in (0, 4 * expected):
        raise ValueError
    extended = "ExtendedOffsetTable" in dataset or "ExtendedOffsetTableLengths" in dataset
    if extended:
        offsets = dataset.ExtendedOffsetTable
        lengths = dataset.ExtendedOffsetTableLengths
        if basic_size or len(offsets) != expected * 8 or len(lengths) != expected * 8:
            raise ValueError

    base = 8 + basic_size
    pos = base
    frames = generate_fragmented_frames(data, number_of_frames=expected)
    for i, fragments in enumerate(frames):
        if not fragments or i >= expected:
            raise ValueError
        if basic_size and _U32.unpack_from(data, 8 + 4 * i)[0] != pos - base:
            raise ValueError
        if extended:
            if len(fragments) != 1 or _U64.unpack_from(offsets, 8 * i)[0] != pos - base:
                raise ValueError
            length, = _U64.unpack_from(lengths, 8 * i)
            if length + length % 2 != len(fragments[0]):
                raise ValueError
        for fragment in fragments:
            size = len(fragment)
            if size < 2 or size % 2 or size != _U32.unpack_from(data, pos + 4)[0]:
                raise ValueError
            pos += 8 + size
        yield b"".join(fragments)
    if pos != len(data):
        raise ValueError


def check_encoded_metadata(dataset) -> None:
    fields = [key for key in ("PixelData", *_FLOAT_BITS) if key in dataset]
    if not fields:
        return
    syntax = dataset.file_meta.TransferSyntaxUID
    if len(fields) > 1 or (fields[0] in _FLOAT_BITS and syntax not in uid.UncompressedTransferSyntaxes):
        raise IsotomeValueError("export.pixelLength")
    if syntax in uid.UncompressedTransferSyntaxes:
        try:
            if _native(dataset, syntax, fields[0]):
                return
        except (AttributeError, ValueError, TypeError, IndexError, OverflowError):
            pass
        raise IsotomeValueError("export.pixelLength")
    try:
        if syntax == uid.RLELossless:
            samples = int(dataset.Rows) * int(dataset.Columns)
            segments = int(dataset.SamplesPerPixel) * (int(dataset.BitsAllocated) // 8)

            def check(frame):
                return _rle(frame, samples, segments)
        elif syntax in uid.JPEGTransferSyntaxes or syntax in uid.JPEGLSTransferSyntaxes:
            check = _jpeg
        elif syntax in uid.JPEG2000TransferSyntaxes:
            check = _jpeg2000
        else:
            raise ValueError
        expected = int(dataset.get("NumberOfFrames", 1))
        count = 0
        # Traverse all fragments, including frames beyond a malformed index.
        for frame in _frames(dataset, expected):
            count += 1
            if not check(frame):
                raise ValueError
        if count == expected:
            return
    except (AttributeError, ValueError, TypeError, IndexError, OverflowError, StructError):
        pass
    raise IsotomeValueError("export.compressedMetadata")
