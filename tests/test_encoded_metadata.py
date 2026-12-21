"""Image comments must not hitch a ride in unchanged anonymized Pixel Data."""
from copy import deepcopy

import numpy as np
import pydicom
from pydicom import uid
from pydicom.encaps import encapsulate, generate_frames
import pytest

from isotome_core.codec_check import htj2k_sample
from isotome_core.dicom_anonymizer import Anonymizer
from isotome_core.errors import IsotomeValueError
from isotome_core.pixel_codecs import decode_pixels
from tests.test_source_integrity import write_ct


_PRIVATE = b"TEST-NAME-000042"
_HT = (uid.HTJ2KLossless, uid.HTJ2KLosslessRPCL, uid.HTJ2K)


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
