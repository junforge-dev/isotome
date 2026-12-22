"""Image comments must not hitch a ride in unchanged anonymized Pixel Data."""
from copy import deepcopy
from struct import pack

import numpy as np
import pydicom
from pydicom import uid
from pydicom.encaps import encapsulate, generate_frames
import pytest

from isotome_core.codec_check import htj2k_sample
from isotome_core.dicom_anonymizer import Anonymizer
from isotome_core.errors import IsotomeValueError
from isotome_core.pixel_codecs import decode_pixels, iter_decoded_pixels, PixelDecodeError
from tests.test_source_integrity import write_ct


_PRIVATE = b"TEST-NAME-000042"
_HT = (uid.HTJ2KLossless, uid.HTJ2KLosslessRPCL, uid.HTJ2K)


@pytest.mark.parametrize("nested", [False, True])
def test_retained_icc_profile_cannot_be_copied_as_anonymous(tmp_path, nested):
    ds = pydicom.dcmread(write_ct(tmp_path / "input", 0))
    ds.PatientID = "TEST-42"
    if nested:
        ds.OpticalPathSequence = [pydicom.Dataset(), pydicom.Dataset()]
        source = ds.OpticalPathSequence[-1]
    else:
        source = ds
    # The binary profile can contain localized descriptions. Its internal
    # encoding and the optional color space label do not make it safe to copy.
    ds.ColorSpace = "SRGB"
    source.ICCProfile = _PRIVATE
    pixels = ds.PixelData
    with pytest.raises(IsotomeValueError) as caught:
        Anonymizer().apply(ds)
    assert caught.value.code == "export.colorProfile"
    assert _PRIVATE.decode() not in str(caught.value)
    assert ds.PixelData == pixels and "PatientIdentityRemoved" not in ds


def test_discarded_icon_profile_does_not_block_image_export(tmp_path):
    ds = pydicom.dcmread(write_ct(tmp_path / "input", 0))
    ds.IconImageSequence = [pydicom.Dataset()]
    ds.IconImageSequence[0].ICCProfile = _PRIVATE
    pixels = ds.PixelData
    result = Anonymizer().apply(ds)
    assert "IconImageSequence" not in result
    assert result.PatientIdentityRemoved == "YES" and result.PixelData == pixels


def _sample(tmp_path, syntax):
    if syntax in _HT:
        ds = htj2k_sample(syntax)
    else:
        ds = pydicom.dcmread(write_ct(tmp_path / "input", 0))
        ds.Rows = ds.Columns = 64
        ds.PixelRepresentation, ds.BitsStored, ds.HighBit = 0, 12, 11
        ds.PixelData = np.arange(4096, dtype="<u2").tobytes()
        ds.compress(syntax, generate_instance_uid=False)
    ds.PatientID = "TEST-42"
    ds.BurnedInAnnotation = ds.RecognizableVisualFeatures = "NO"
    return ds


def _reject(ds, stream):
    ds.PixelData = encapsulate([stream], fragments_per_frame=3)
    before = ds.PixelData
    with pytest.raises(IsotomeValueError) as caught:
        Anonymizer().apply(ds)
    assert caught.value.code == "export.compressedMetadata" and _PRIVATE.decode() not in str(caught.value)
    assert ds.PatientID == "TEST-42" and ds.PixelData == before and "PatientIdentityRemoved" not in ds


@pytest.mark.parametrize("syntax", [uid.JPEGLSLossless, uid.JPEG2000Lossless, *_HT])
@pytest.mark.parametrize("field", ["precision", "rows", "columns", "samples", "high-bit"])
def test_anonymous_copy_requires_consistent_compressed_samples(tmp_path, syntax, field):
    ds = _sample(tmp_path, syntax)
    stream, = generate_frames(ds.PixelData, number_of_frames=1)
    if field == "precision":
        ds.BitsStored -= 1
        ds.HighBit -= 1
    elif field == "rows":
        ds.Rows -= 1
    elif field == "columns":
        ds.Columns -= 1
    elif field == "samples":
        ds.SamplesPerPixel = 3
    else:
        ds.HighBit += 1
    _reject(ds, stream)


@pytest.mark.parametrize("syntax", [uid.JPEGLSLossless, uid.JPEG2000Lossless])
def test_anonymous_copy_checks_precision_of_each_compressed_frame(tmp_path, syntax):
    first = _sample(tmp_path, syntax)
    second = pydicom.dcmread(tmp_path / "input")
    second.Rows = second.Columns = 64
    second.PixelRepresentation, second.BitsStored, second.HighBit = 0, 16, 15
    samples = np.arange(4096, dtype="<u2").reshape(64, 64)
    samples[::2, 1::3] |= 0x8000
    second.PixelData = samples.tobytes()
    second.compress(syntax, generate_instance_uid=False)
    second.BurnedInAnnotation = second.RecognizableVisualFeatures = "NO"
    clean = Anonymizer().apply(deepcopy(second))
    np.testing.assert_array_equal(decode_pixels(clean), samples)
    a, = generate_frames(first.PixelData, number_of_frames=1)
    b, = generate_frames(second.PixelData, number_of_frames=1)
    first.NumberOfFrames = 2
    first.PixelData = encapsulate([a, a], fragments_per_frame=2)
    assert Anonymizer().apply(deepcopy(first)).PixelData == first.PixelData
    first.PixelData = encapsulate([a, b], fragments_per_frame=2)
    before = first.PixelData
    with pytest.raises(IsotomeValueError) as caught:
        Anonymizer().apply(first)
    assert caught.value.code == "export.compressedMetadata"
    assert first.PixelData == before and "PatientIdentityRemoved" not in first

    # Returning values above the declared range would propagate them
    # directly into HU scaling, reconstruction and rendered exports.
    good = np.arange(4096, dtype="<u2").reshape(64, 64)
    path = tmp_path / "private-input.dcm"
    first.save_as(path, enforce_file_format=True)
    for source in (first, path):
        np.testing.assert_array_equal(decode_pixels(source, index=0), good)
        for options in ({"index": 1}, {}):
            with pytest.raises(PixelDecodeError, match="codec.sampleRange") as error:
                decode_pixels(source, **options)
            assert "private-input" not in str(error.value)
        frames = iter_decoded_pixels(source)
        np.testing.assert_array_equal(next(frames), good)
        with pytest.raises(PixelDecodeError, match="codec.sampleRange"):
            next(frames)
        with pytest.raises(PixelDecodeError, match="codec.sampleRange"):
            next(iter_decoded_pixels(source, indices=[1]))


@pytest.mark.parametrize("syntax", [uid.JPEG2000Lossless, *_HT])
def test_jpeg2000_sample_sign_must_match_before_copy(tmp_path, syntax):
    ds = _sample(tmp_path, syntax)
    ds.PixelRepresentation ^= 1
    stream, = generate_frames(ds.PixelData, number_of_frames=1)
    _reject(ds, stream)


def test_jpeg2000_checks_all_components_and_accounts_for_nonzero_origin(tmp_path):
    ds = pydicom.dcmread(write_ct(tmp_path / "input", 0))
    ds.PatientID = "TEST-42"
    ds.BurnedInAnnotation = ds.RecognizableVisualFeatures = "NO"
    ds.Rows = ds.Columns = 64
    ds.PixelRepresentation, ds.BitsStored, ds.HighBit = 0, 12, 11
    ds.SamplesPerPixel = 3
    ds.PhotometricInterpretation, ds.PlanarConfiguration = "RGB", 0
    samples = (np.arange(64 * 64 * 3, dtype="<u2") % 4096).reshape(64, 64, 3)
    ds.PixelData = samples.tobytes()
    ds.compress(uid.JPEG2000Lossless, generate_instance_uid=False)
    clean = Anonymizer().apply(deepcopy(ds))
    np.testing.assert_array_equal(clean.pixel_array, samples)
    stream, = generate_frames(ds.PixelData, number_of_frames=1)
    assert stream[2:4] == b"\xff\x51" and stream[42:51:3] == b"\x0b" * 3
    # A translated grid can still describe the same number of samples.
    shifted = (stream[:8] + pack(">4I", 192, 128, 128, 64) + stream[24:32]
               + pack(">2I", 128, 64) + stream[40:])
    ds.PixelData = encapsulate([shifted])
    assert Anonymizer().apply(deepcopy(ds)).PixelData == ds.PixelData
    _reject(ds, stream[:48] + b"\x0f" + stream[49:])


@pytest.mark.parametrize("syntax", [uid.JPEGLSLossless, uid.JPEG2000Lossless, *_HT])
def test_declared_clean_images_reject_private_comments_before_changing_attributes(tmp_path, syntax):
    ds = _sample(tmp_path, syntax)
    before = decode_pixels(deepcopy(ds))
    clean = Anonymizer().apply(deepcopy(ds))
    assert clean.PixelData == ds.PixelData and clean.PatientIdentityRemoved == "YES"
    np.testing.assert_array_equal(decode_pixels(clean), before)

    stream, = generate_frames(ds.PixelData, number_of_frames=1)
    if syntax == uid.JPEGLSLossless:
        offset, marker, value = 2, b"\xff\xfe", _PRIVATE
    else:
        offset, marker, value = stream.index(b"\xff\x90"), b"\xff\x64", b"\x00\x01" + _PRIVATE
    comment = marker + (len(value) + 2).to_bytes(2, "big") + value
    with_comment = stream[:offset] + comment + stream[offset:]
    _reject(ds, with_comment)
    np.testing.assert_array_equal(decode_pixels(ds), before)


@pytest.mark.parametrize("attack", ["tile", "trailing", "bad-length", "extra-frame", "container"])
def test_check_whole_codestream_not_only_main_header(tmp_path, attack):
    ds = _sample(tmp_path, uid.JPEG2000Lossless)
    stream, = generate_frames(ds.PixelData, number_of_frames=1)
    tile = stream.index(b"\xff\x90")
    if attack == "tile":
        value = b"\0\1Created by OpenJPEG version 2.5.2 " + _PRIVATE
        comment = b"\xff\x64" + (len(value) + 2).to_bytes(2, "big") + value
        size = int.from_bytes(stream[tile + 6:tile + 10], "big") + len(comment)
        stream = (stream[:tile + 6] + size.to_bytes(4, "big") + stream[tile + 10:tile + 12]
                  + comment + stream[tile + 12:])
    elif attack == "trailing":
        stream += _PRIVATE
    elif attack == "bad-length":
        stream = stream[:tile] + b"\xff\x64\xff\xff" + _PRIVATE
    elif attack == "extra-frame":
        stream += stream
    else:
        stream = b"\0\0\0\x0cjP  \r\n\x87\n" + stream
    _reject(ds, stream)


@pytest.mark.parametrize("length", ["known", "last"])
def test_jpeg2000_comment_byte_pattern_in_compressed_data_is_not_a_metadata_marker(tmp_path, length):
    ds = _sample(tmp_path, uid.JPEG2000Lossless)
    stream, = generate_frames(ds.PixelData, number_of_frames=1)
    tile = stream.index(b"\xff\x90")
    start = stream.index(b"\xff\x93", tile) + 2
    if length == "last":
        stream = stream[:tile + 6] + bytes(4) + stream[tile + 10:]
    ds.PixelData = encapsulate([stream[:start] + b"\xff\x64" + stream[start + 2:]])
    # Marker boundaries only. No assumption that altered entropy data decodes.
    assert Anonymizer().apply(ds).PatientIdentityRemoved == "YES"
