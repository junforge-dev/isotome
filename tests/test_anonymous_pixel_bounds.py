"""A decodable image can still carry text beyond the samples a reader returns."""
from copy import deepcopy
from struct import pack, unpack_from

import numpy as np
import pydicom
from pydicom import uid
from pydicom.encaps import encapsulate, generate_frames
import pytest

from isotome_core.dicom_anonymizer import Anonymizer
from isotome_core.errors import IsotomeValueError
from tests.test_source_integrity import write_ct


_MARKER = b"SYNTHETIC-000001"


def _unchanged(ds):
    data = ds.PixelData
    cleaned = Anonymizer().apply(deepcopy(ds))
    assert cleaned.PatientIdentityRemoved == "YES" and cleaned.PixelData == data


def _reject(ds, code="export.compressedMetadata"):
    payload = ds.PixelData
    owner = ds.PatientID
    with pytest.raises(IsotomeValueError) as exc:
        Anonymizer().apply(ds)
    assert exc.value.code == code and _MARKER.decode() not in str(exc.value)
    assert ds.PatientID == owner and ds.PixelData == payload
    assert "PatientIdentityRemoved" not in ds


@pytest.mark.parametrize("syntax", uid.UncompressedTransferSyntaxes)
def test_native_rejects_bytes_past_last_frame_but_accepts_old_zero_fill(tmp_path, syntax):
    ds = pydicom.dcmread(write_ct(tmp_path / "native", 0))
    ds.file_meta.TransferSyntaxUID = syntax
    ds.NumberOfFrames = 2
    ds.PixelData *= 2
    _unchanged(ds)
    ds.PixelData += bytes(48)
    _unchanged(ds)
    ds.PixelData += _MARKER
    _reject(ds, "export.pixelLength")


@pytest.mark.parametrize("bits,channels,photo,rows,cols,frames,nbytes", [
    (1, 1, "MONOCHROME2", 1, 9, 2, 3),  # not two individually padded frames
    (8, 1, "MONOCHROME2", 3, 5, 1, 15),
    (8, 3, "RGB", 3, 5, 1, 45),
    (8, 3, "YBR_FULL_422", 4, 6, 3, 144),
])
def test_native_length_uses_the_encoded_layout(tmp_path, bits, channels, photo, rows, cols, frames, nbytes):
    ds = pydicom.dcmread(write_ct(tmp_path / "native", 0))
    ds.Rows, ds.Columns, ds.NumberOfFrames = rows, cols, frames
    ds.SamplesPerPixel, ds.PhotometricInterpretation = channels, photo
    ds.BitsAllocated = ds.BitsStored = bits
    ds.PixelData = b"\x01" * nbytes + bytes(nbytes % 2)
    _unchanged(ds)
    ds.PixelData += _MARKER
    _reject(ds, "export.pixelLength")


def test_native_big_endian_odd_word_swaps_the_pad_and_last_sample(tmp_path):
    ds = pydicom.dcmread(write_ct(tmp_path / "native", 0))
    ds.file_meta.TransferSyntaxUID = uid.ExplicitVRBigEndian
    ds.Rows, ds.Columns, ds.BitsAllocated = 1, 3, 8
    ds["PixelData"].VR = "OW"
    ds.PixelData = b"\x02\x01\x00\x03"
    _unchanged(ds)
    ds.PixelData += _MARKER
    _reject(ds, "export.pixelLength")


@pytest.mark.parametrize("case", ["reserved", "early_segment", "tail", "truncated", "order", "size"])
def test_rle_checks_last_frame_header_and_each_plane(tmp_path, case):
    ds = pydicom.dcmread(write_ct(tmp_path / "rle", 0))
    ds.NumberOfFrames = 2
    ds.PixelData = np.arange(32, dtype="<i2").tobytes()
    ds.compress(uid.RLELossless, encoding_plugin="pydicom", generate_instance_uid=False)
    _unchanged(ds)
    first, last = generate_frames(ds.PixelData, number_of_frames=2)
    count, start, split = unpack_from("<3I", last)
    assert (count, start) == (2, 64)
    if case == "reserved":
        last = last[:16] + _MARKER + last[16 + len(_MARKER):]
    elif case == "early_segment":
        last = last[:8] + pack("<I", split + len(_MARKER)) + last[12:split] + _MARKER + last[split:]
    elif case == "tail":
        last += _MARKER
    elif case == "truncated":
        last = last[:-2]
    elif case == "order":
        last = last[:8] + pack("<I", start) + last[12:]
    else:
        last = last[:8] + pack("<I", len(last) + 42) + last[12:]
    ds.PixelData = encapsulate([first, last])
    _reject(ds)


@pytest.mark.parametrize("bot", [True, False])
@pytest.mark.parametrize("dtype,channels", [("u1", 1), ("<u2", 1), ("u1", 3), ("<u2", 3)])
def test_rle_preserves_real_literal_repeat_and_odd_pad_bytes(tmp_path, dtype, channels, bot):
    ds = pydicom.dcmread(write_ct(tmp_path / "rle", 0))
    ds.NumberOfFrames, ds.Rows, ds.Columns = 2, 5, 259
    bits = np.dtype(dtype).itemsize * 8
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = bits, bits, bits - 1, 0
    if channels == 3:
        ds.SamplesPerPixel, ds.PhotometricInterpretation, ds.PlanarConfiguration = 3, "RGB", 0
    pixels = np.arange(2 * 5 * 259 * channels, dtype=dtype).reshape(2, 5, -1)
    pixels[:, 0, :] = 8
    pixels[:, 2, 77:139] = 20
    ds.PixelData = pixels.tobytes()
    ds.compress(uid.RLELossless, encoding_plugin="pydicom", generate_instance_uid=False)
    if not bot:
        ds.PixelData = encapsulate(list(generate_frames(ds.PixelData, number_of_frames=2)), has_bot=False)
    _unchanged(ds)
    np.testing.assert_array_equal(pydicom.pixels.pixel_array(ds, decoding_plugin="pydicom").reshape(pixels.shape), pixels)


@pytest.mark.parametrize("case", ["bot", "extended", "lengths", "declared_too_short", "extra_offset"])
def test_encapsulated_frame_index_is_also_copied_to_output(tmp_path, case):
    from pydicom.encaps import encapsulate_extended

    ds = pydicom.dcmread(write_ct(tmp_path / "rle", 0))
    ds.NumberOfFrames = 2
    ds.PixelData *= 2
    ds.compress(uid.RLELossless, encoding_plugin="pydicom", generate_instance_uid=False)
    frames = list(generate_frames(ds.PixelData, number_of_frames=2))
    if case == "bot":
        ds.PixelData = ds.PixelData[:8] + _MARKER[:4] + ds.PixelData[12:]
    else:
        ds.PixelData, ds.ExtendedOffsetTable, ds.ExtendedOffsetTableLengths = encapsulate_extended(frames)
        _unchanged(ds)
        if case == "extended":
            ds.ExtendedOffsetTable = _MARKER
        elif case == "lengths":
            ds.ExtendedOffsetTableLengths = _MARKER
        elif case == "declared_too_short":
            ds.ExtendedOffsetTableLengths = pack("<2Q", len(frames[0]), 1)
        else:
            ds.ExtendedOffsetTable += _MARKER
    _reject(ds)


@pytest.mark.parametrize("keyword,bits", [("FloatPixelData", 32), ("DoubleFloatPixelData", 64)])
@pytest.mark.parametrize("case", ["tail", "mixed", "both_float", "wrong_bits", "compressed", "valid"])
def test_floating_point_payload_must_be_the_only_complete_native_image(tmp_path, keyword, bits, case):
    ds = pydicom.dcmread(write_ct(tmp_path / "float", 0))
    if case != "mixed":
        del ds.PixelData
        ds.BitsAllocated = bits if case != "wrong_bits" else 16
        for key in ("PixelRepresentation", "BitsStored", "HighBit"):
            del ds[key]
    samples = np.arange(16, dtype="<f4" if bits == 32 else "<f8")
    data = samples.tobytes()
    if case in ("tail", "mixed"):
        data += _MARKER
    if case == "both_float":
        second = "DoubleFloatPixelData" if bits == 32 else "FloatPixelData"
        setattr(ds, second, _MARKER)
    if case == "compressed":
        ds.file_meta.TransferSyntaxUID = uid.RLELossless
    setattr(ds, keyword, data)
    if case == "valid":
        output = Anonymizer().apply(ds)
        assert getattr(output, keyword) == data
        np.testing.assert_array_equal(output.pixel_array, samples.reshape(4, 4))
        return
    owner = ds.PatientID
    with pytest.raises(IsotomeValueError) as exc:
        Anonymizer().apply(ds)
    assert exc.value.code == "export.pixelLength" and _MARKER.decode() not in str(exc.value)
    assert "PatientIdentityRemoved" not in ds and ds.PatientID == owner and getattr(ds, keyword) == data
