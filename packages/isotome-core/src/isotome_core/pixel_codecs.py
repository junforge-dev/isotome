"""A deterministic, shared pixel decoder policy for viewing and export.

Never fall back to Pillow or rewrite the source transfer syntax. Compressed
pixels are decoded by the same bundled plugins on every supported platform.
"""
from pathlib import Path
from struct import unpack

import pydicom
from pydicom.dataset import Dataset
from pydicom.pixels import get_decoder, pixel_array, iter_pixels
from pydicom.uid import HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL, UID

from isotome_core.errors import IsotomeValueError

# Values are pydicom decoder plugin names, not distribution names.
PLUGINS = {
    "1.2.840.10008.1.2.5": "pydicom",  # RLE
    **{f"1.2.840.10008.1.2.4.{n}": "gdcm" for n in (50, 51, 57, 70)},
    **{f"1.2.840.10008.1.2.4.{n}": "pylibjpeg" for n in (90, 91)},
    # Part 15 codestreams use the existing pylibjpeg-openjpeg plugin.
    # RPCL also goes through full-frame decoding, never a reduced-resolution preview.
    **{str(uid): "pylibjpeg" for uid in (HTJ2KLossless, HTJ2KLosslessRPCL, HTJ2K)},
    **{f"1.2.840.10008.1.2.4.{n}": "pyjpegls" for n in (80, 81)},
}


class PixelDecodeError(IsotomeValueError):
    """Safe machine-coded diagnostics, without source paths or patient values."""


def decoder_options(header):
    uid = UID(str(getattr(getattr(header, "file_meta", None), "TransferSyntaxUID", "")))
    if not uid.is_transfer_syntax:
        raise PixelDecodeError("codec.unsupported", syntax=str(uid) or "unknown")
    if not uid.is_compressed:
        return {}, uid
    plugin = PLUGINS.get(str(uid))
    if plugin is None:
        raise PixelDecodeError("codec.unsupported", syntax=uid.name)
    if str(uid) == "1.2.840.10008.1.2.4.51" and int(getattr(header, "BitsStored", 0)) != 8:
        raise PixelDecodeError("codec.precision", syntax=uid.name)
    decoder = get_decoder(uid)
    if plugin not in decoder.available_plugins:
        raise PixelDecodeError("codec.missing", syntax=uid.name, plugin=plugin)
    return {"decoding_plugin": plugin}, uid


def read_pixel_source(source, *, stop_before_pixels=True):
    """Return the header and, only for dataset deflation, an in-memory pixel source."""
    ds = pydicom.dcmread(source, stop_before_pixels=stop_before_pixels)
    if getattr(ds.file_meta, "TransferSyntaxUID", None) != pydicom.uid.DeflatedExplicitVRLittleEndian:
        return ds, None
    # For this syntax pydicom 3.0 inflates the *whole* dataset even for a
    # header probe. Its in-memory reader is parked at the first pixel tag.
    # No values are deferred, so drop that second copy after parsing the tail.
    if stop_before_pixels:
        if isinstance(getattr(ds, "buffer", None), pydicom.filebase.DicomBytesIO):
            ds.update(pydicom.filereader.read_dataset(
                ds.buffer, is_implicit_VR=False, is_little_endian=True,
                parent_encoding=ds.original_character_set,
            ))
        else:
            if hasattr(source, "seek"):
                source.seek(0)
            ds = pydicom.dcmread(source)
    ds.buffer = None
    return ds, ds


def _decoder_inputs(source, header):
    # Only reuse data acquired here. A caller-supplied header may come from
    # a different file or an earlier version of the same path.
    if header is not None:
        return header, None
    if isinstance(source, Dataset):
        return source, None
    if hasattr(source, "seek"):
        source.seek(0)
        try:
            return read_pixel_source(source)
        finally:
            source.seek(0)
    return read_pixel_source(Path(source))


def _pixel_source(source, uid, kwargs, inflated):
    # Deflated Explicit VR compresses the entire dataset. The file-based
    # pydicom pixel APIs expect a readable sequence of *elements*, so let
    # dcmread inflate this syntax and still decode only the requested frames.
    if isinstance(source, Dataset) or not uid.is_deflated:
        return source
    dataset = inflated
    if dataset is None:
        if hasattr(source, "seek"):
            source.seek(0)
        dataset, _ = read_pixel_source(source, stop_before_pixels=False)
    target = kwargs.get("ds_out")
    if isinstance(target, Dataset):
        target.file_meta = dataset.file_meta
        target.set_original_encoding(*dataset.original_encoding)
        extra = set(kwargs.get("specific_tags") or ())
        for tag in dataset.keys():
            if tag in (0x7FE00008, 0x7FE00009, 0x7FE00010):
                continue
            if tag.group == 0x0028 or tag in (0x00080005, 0x7FE00001, 0x7FE00002) or tag in extra:
                target.add(dataset[tag])
    return dataset


def _dataset_fallback(source, kwargs):
    # Some legacy files mix explicit and implicit VR within the same dataset.
    # The streaming pixel reader may misread their Pixel Data element, while
    # dcmread can recover it. Bound encoded memory and retain indexed decoding.
    if isinstance(source, Dataset):
        return None
    if hasattr(source, "seek"):
        source.seek(0, 2)
        size = source.tell()
        source.seek(0)
    else:
        size = Path(source).stat().st_size
    if size > 64 * 1024 * 1024:
        return None
    dataset = pydicom.dcmread(source)
    target = kwargs.get("ds_out")
    if target is not None:
        target.file_meta = dataset.file_meta
        for element in dataset:
            if element.tag not in (0x7FE00010, 0x7FE00008, 0x7FE00009):
                target.add(element)
    return dataset


def native_rgb_layout(stream, header, size):
    """Reuse the pixel position left by dcmread(stop_before_pixels=True).

    Only accept a complete, defined-length 8-bit RGB element. Other layouts
    stay on pydicom's general reader, including mixed VR and encapsulation.
    """
    from pydicom.pixels.utils import as_pixel_options
    from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian

    syntax = getattr(header.file_meta, "TransferSyntaxUID", None)
    if (syntax not in (ExplicitVRLittleEndian, ImplicitVRLittleEndian)
            or "ExtendedOffsetTable" in header
            or header.get("PhotometricInterpretation") != "RGB"
            or header.get("SamplesPerPixel") != 3 or header.get("PlanarConfiguration") not in (0, 1)
            or header.get("BitsAllocated") != 8 or header.get("BitsStored") != 8
            or header.get("PixelRepresentation") != 0):
        return None
    implicit = syntax == ImplicitVRLittleEndian
    if header.original_encoding != (implicit, True):
        return None
    length = 8 if implicit else 12
    element = stream.read(length)
    if len(element) != length or unpack("<HH", element[:4]) != (0x7FE0, 0x0010):
        return None
    explicit_vr = element[4:8] in (b"OB\x00\x00", b"OW\x00\x00")
    if implicit == explicit_vr:
        return None
    options = as_pixel_options(header, pixel_keyword="PixelData")
    expected = 3 * int(header.Rows) * int(header.Columns) * int(options["number_of_frames"])
    declared, = unpack("<I", element[-4:])
    if declared == 0xFFFFFFFF or declared < expected or stream.tell() + expected > size:
        # A streaming decoder relies on the rows/columns/frame count. Do not
        # allow it to treat subsequent DICOM tags as part of a short element.
        raise PixelDecodeError("codec.failed", syntax=syntax.name)
    if declared != expected + expected % 2 or stream.tell() + declared > size:
        return None
    return stream.tell(), options


def _check_samples(values, header, uid):
    # A JPEG-family decoder may use the precision of the compressed frame
    # even if the DICOM header says otherwise. Never mask those samples or
    # turn them into plausible HU by applying a slope and intercept.
    if header.SamplesPerPixel == 1:
        bits = int(header.BitsStored)
        if 0 < bits < values.dtype.itemsize * 8:
            low = -(1 << (bits - 1)) if header.PixelRepresentation else 0
            if int(values.min()) < low or int(values.max()) >= low + (1 << bits):
                raise PixelDecodeError("codec.sampleRange", syntax=uid.name, bits=bits)
    return values


def decode_pixels(source, *, header=None, native_rgb=None, **kwargs):
    header, inflated = _decoder_inputs(source, header)
    options, uid = decoder_options(header)
    try:
        if native_rgb is not None:
            offset, pixel_options = native_rgb
            source.seek(offset)
            # Use the same decoder, validation and planar handling as pixel_array.
            return get_decoder(uid).as_array(source, validate=True, **pixel_options, **kwargs)[0]
        source = _pixel_source(source, uid, kwargs, inflated)
        try:
            values = pixel_array(source, **options, **kwargs)
        except ValueError:
            dataset = _dataset_fallback(source, kwargs)
            if dataset is None:
                raise
            values = pixel_array(dataset, **options, **kwargs)
        return _check_samples(values, header, uid) if options else values
    except (OSError, MemoryError, PixelDecodeError):
        raise
    except Exception as exc:
        raise PixelDecodeError("codec.failed", syntax=uid.name) from exc


def iter_decoded_pixels(source, *, header=None, **kwargs):
    header, inflated = _decoder_inputs(source, header)
    options, uid = decoder_options(header)
    yielded = False
    try:
        source = _pixel_source(source, uid, kwargs, inflated)
        try:
            for frame in iter_pixels(source, **options, **kwargs):
                yielded = True
                yield _check_samples(frame, header, uid) if options else frame
        except ValueError:
            # Never duplicate already emitted frames after a later failure.
            if yielded:
                raise
            dataset = _dataset_fallback(source, kwargs)
            if dataset is None:
                raise
            for frame in iter_pixels(dataset, **options, **kwargs):
                yield _check_samples(frame, header, uid) if options else frame
    except (OSError, MemoryError, PixelDecodeError):
        raise
    except Exception as exc:
        raise PixelDecodeError("codec.failed", syntax=uid.name) from exc
