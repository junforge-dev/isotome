"""Reject side metadata before copying pixels into a de-identified DICOM.

Check the declared native extent, RLE planes and JPEG markers. This does
not detect text in the image. Rendering into a new image does not copy
the original stream.
"""
from __future__ import annotations

import re
from struct import Struct, error as StructError
from typing import NamedTuple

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


def _sample_bits(dataset):
    allocated, stored = int(dataset.BitsAllocated), int(dataset.BitsStored)
    if (not 1 <= stored <= allocated or (allocated != 1 and allocated % 8)
            or dataset.HighBit != stored - 1 or dataset.PixelRepresentation not in (0, 1)):
        raise ValueError
    return allocated, stored, bool(dataset.PixelRepresentation)


class _Layout(NamedTuple):
    """PS3.5 8.2.1, 8.2.3, 8.2.4 and 8.2.14. Validate before copying.

    The reader may reconcile contradictory headers by discarding bits.
    Copying the compressed bytes would preserve all encoded samples.
    """
    rows: int
    columns: int
    channels: int
    precision: int
    signed: bool

    @classmethod
    def from_dataset(cls, dataset):
        _, stored, signed = _sample_bits(dataset)
        rows, columns = int(dataset.Rows), int(dataset.Columns)
        channels = int(dataset.SamplesPerPixel)
        if min(rows, columns, channels) < 1:
            raise ValueError
        return cls(rows, columns, channels, stored, signed)


_SOF = Struct(">BHHB")
_SIZ = Struct(">IIII")


def _jpeg(data: bytes, layout: _Layout) -> bool:
    if not data.startswith(b"\xff\xd8"):
        return False
    pos = 2
    scanned = False
    header = False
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
        elif marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xF7):  # SOF, including JPEG-LS
            if header or end != pos + 10 + 3 * layout.channels:
                return False
            # JPEG and JPEG-LS carry precision but no signedness flag.
            if _SOF.unpack_from(data, pos + 4) != (layout.precision, layout.rows, layout.columns, layout.channels):
                return False
            header = True
        elif marker == 0xDA:  # SOS
            if not header:
                return False
            found = _AFTER_SCAN.search(data, end)
            if not found:
                return False
            scanned = True
            end = found.start()
        elif marker not in (0xC4, 0xCC, 0xDB, 0xDD, 0xF8):
            return False  # COM and unrecognized extensions
        pos = end
    return False


def _jpeg2000(data: bytes, layout: _Layout) -> bool:
    # DICOM uses a raw codestream. JP2 container boxes can carry metadata.
    if not data.startswith(b"\xff\x4f\xff\x51"):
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
        if marker == 0x51:  # SIZ, shared by JPEG 2000 and HTJ2K
            if pos != 2 or end != pos + 40 + 3 * layout.channels:
                return False
            x, y, x0, y0 = _SIZ.unpack_from(data, pos + 6)
            channels = int.from_bytes(data[pos + 38:pos + 40], "big")
            if (y - y0, x - x0, channels) != (layout.rows, layout.columns, layout.channels):
                return False
            # Ssiz stores precision minus one and the sign in bit 7.
            if layout.precision > 128:
                return False
            expected = (layout.precision - 1) | (0x80 if layout.signed else 0)
            if any(s != expected for s in data[pos + 40:end:3]):
                return False
        elif marker == 0x90:  # SOT. Psot counts from SOT, zero means last tile-part.
            if tile_end is not None or end != pos + 12:
                return False
            size = int.from_bytes(data[pos + 6:pos + 10], "big")
            tile_end = pos + size if size else len(data) - (2 if data.endswith(b"\xff\xd9") else 3)
        elif marker == 0x64 and not _ENCODER.fullmatch(data[pos + 4:end]):
            return False
        pos = end
    return False


_FLOAT_BITS = {"FloatPixelData": 32, "DoubleFloatPixelData": 64}


_BLOCK = 65536
_SIGN = bytes(128) + b"\xff" * 128


class _UnusedBits:
    """One fill convention must explain every unused bit of the instance.

    PS3.5 8.1.1 permits arbitrary contents. Only anonymous *copying* needs
    this restriction. A decoder typically discards these planes, including
    any retired overlays still embedded in them.
    """

    def __init__(self, dataset):
        allocated, stored, self.signed = _sample_bits(dataset)
        self.width = allocated // 8
        # Include the byte containing the sign as well as any whole spare
        # bytes. No inspection or expansion for fully used cells.
        self.planes = 0 if allocated == stored else self.width - (stored - 1) // 8
        if not self.planes:
            return
        top = 1 << ((stored - 1) % 8)
        self.zero_values = bytes(range(2 * top))
        self.sign_values = bytes(range(top)) + bytes(range(256 - top, 256))
        self.zero = True

    def check(self, planes):
        # Most significant first (PS3.5 G.2). Each whole spare byte must
        # agree with the sign of the *same* sample, even across RLE runs.
        *whole, top = planes
        if self.zero:
            self.zero = (not top.translate(None, self.zero_values)
                         and all(p.count(0) == len(p) for p in whole))
        if self.signed:
            self.signed = not top.translate(None, self.sign_values)
            if self.signed and whole:
                expected = top.translate(_SIGN)
                self.signed = all(p == expected for p in whole)
        if not (self.zero or self.signed):
            raise IsotomeValueError("export.unusedBits")

    def native(self, data, size, swap):
        if not self.planes:
            return
        if size % self.width:
            raise ValueError
        # Bound temporary storage even for unusual BitsAllocated values.
        # Keep both cells and 16-bit OW pairs aligned at block boundaries.
        step = (_BLOCK // (2 * self.width)) * 2 * self.width
        offsets = range(self.width - 1, self.width - self.planes - 1, -1)
        for start in range(0, size, step):
            stop = min(start + step, size)
            block = data[start:stop + (stop % 2 if swap else 0)]
            if swap:
                # Big endian OW reverses the two bytes within each word,
                # not the order of consecutive words (PS3.5 8.2).
                block = bytearray(block)
                block[::2], block[1::2] = block[1::2], block[::2]
                if stop % 2:
                    block.pop()
            self.check(block[i::self.width] for i in offsets)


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
    bits = _UnusedBits(dataset)
    big_endian = syntax == uid.ExplicitVRBigEndian
    swap = big_endian and dataset["PixelData"].VR == "OW"
    if not bits.width:  # One-bit frames share the last byte.
        used = get_expected_length(dataset, unit="pixels") % 8
        if used and data[(size - 1) ^ int(swap)] >> used:
            raise IsotomeValueError("export.unusedBits")
    # Big endian OW pairs put the last 8-bit sample after the pad byte.
    if size % 2 and swap and (len(data) == size or data[size - 1]):
        return False
    # Accept old zero-filled buffers. Never copy an unverified tail.
    tail = size + (size % 2 if swap else 0)
    if len(data) != tail and data.count(b"\0", tail) != len(data) - tail:
        return False
    bits.native(data, size, swap)
    return True


_RLE_HEADER = Struct("<16I")


def _segment_blocks(data, pos, end, samples, inspect):
    # PS3.5 G.3. Only expand the byte planes needed to inspect spare bits.
    # Emit at equal sample offsets even when run lengths differ by plane.
    if end <= pos or end > len(data) or end % 2:
        raise ValueError
    buf = bytearray()
    produced = 0
    boundary = _BLOCK
    while pos < end and produced < samples:
        prefix = data[pos]
        if prefix < 128:
            produced += prefix + 1
            if inspect:
                buf.extend(data[pos + 1:pos + prefix + 2])
            pos += prefix + 2
        elif prefix > 128:
            produced += 257 - prefix
            if inspect:
                buf.extend(data[pos + 1:pos + 2] * (257 - prefix))
            pos += 2
        else:
            raise ValueError
        if produced >= boundary:
            yield buf[:_BLOCK]
            del buf[:_BLOCK]
            boundary += _BLOCK
    if produced != samples or pos > end or (pos < end and (end - pos != 1 or data[pos] != 0)):
        raise ValueError
    if produced % _BLOCK:
        yield buf


def _rle(data: bytes, samples: int, segments: int, bits: _UnusedBits) -> bool:
    # PS3.5 G.5: one 64-byte header, followed by a segment per byte plane.
    offsets = _RLE_HEADER.unpack_from(data)
    if (not 1 <= segments <= 15 or offsets[0] != segments or offsets[1] != _RLE_HEADER.size
            or any(offsets[segments + 1:]) or samples <= 0):
        return False
    starts = offsets[1:segments + 1] + (len(data),)
    for channel in range(0, segments, bits.width):
        planes = [_segment_blocks(data, starts[i], starts[i + 1], samples, i - channel < bits.planes)
                  for i in range(channel, channel + bits.width)]
        for group in zip(*planes, strict=True):
            if bits.planes:
                bits.check(group[:bits.planes])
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
        except IsotomeValueError:
            raise
        except (AttributeError, ValueError, TypeError, IndexError, OverflowError):
            pass
        raise IsotomeValueError("export.pixelLength")
    try:
        if syntax == uid.RLELossless:
            samples = int(dataset.Rows) * int(dataset.Columns)
            bits = _UnusedBits(dataset)
            segments = int(dataset.SamplesPerPixel) * bits.width

            def check(frame):
                return _rle(frame, samples, segments, bits)
        else:
            if syntax in uid.JPEGTransferSyntaxes or syntax in uid.JPEGLSTransferSyntaxes:
                validate = _jpeg
            elif syntax in uid.JPEG2000TransferSyntaxes:
                validate = _jpeg2000
            else:
                raise ValueError
            layout = _Layout.from_dataset(dataset)

            def check(frame):
                return validate(frame, layout)
        expected = int(dataset.get("NumberOfFrames", 1))
        count = 0
        # Traverse all fragments, including frames beyond a malformed index.
        for frame in _frames(dataset, expected):
            count += 1
            if not check(frame):
                raise ValueError
        if count == expected:
            return
    except IsotomeValueError:
        raise
    except (AttributeError, ValueError, TypeError, IndexError, OverflowError, StructError):
        pass
    raise IsotomeValueError("export.compressedMetadata")
