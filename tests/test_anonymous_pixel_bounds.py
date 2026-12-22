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


@pytest.mark.parametrize("keyword", ["BurnedInAnnotation", "RecognizableVisualFeatures"])
@pytest.mark.parametrize("vr,value", [
    ("CS", "SYNTHETIC_781"), ("CS", ["NO", "SYNTHETIC_781"]),
    ("CS", ["NO", "NO"]), ("OB", b"SYNTHETIC_781\0"),
])
@pytest.mark.parametrize("nested", [False, True])
def test_pixel_flags_cannot_retain_uncontrolled_text(tmp_path, keyword, vr, value, nested):
    from isotome_core.dicom_anonymizer import check_pixel_identity

    path = write_ct(tmp_path / "study", 0)
    ds = pydicom.dcmread(path)
    if nested:
        ds.SourceImageSequence = [pydicom.Dataset()]
        target = ds.SourceImageSequence[0]
        target.ReferencedSOPClassUID = ds.SOPClassUID
        target.ReferencedSOPInstanceUID = "2.25.7734"
    else:
        target = ds
    target.add_new(keyword, vr, value)
    ds.save_as(path, enforce_file_format=True)
    before = path.read_bytes()
    if not nested:
        header = pydicom.dcmread(path, stop_before_pixels=True)
        with pytest.raises(IsotomeValueError, match="export.pixelDeclaration"):
            check_pixel_identity(header)
    source = pydicom.dcmread(path)
    with pytest.raises(IsotomeValueError) as caught:
        Anonymizer().apply(source)
    assert caught.value.code == "export.pixelDeclaration"
    assert "SYNTHETIC" not in str(caught.value) and "PatientIdentityRemoved" not in source
    assert path.read_bytes() == before


@pytest.mark.parametrize("value", [None, "", " NO ", "NO"])
def test_empty_or_clear_pixel_flags_and_discarded_icons_still_export(tmp_path, value):
    ds = pydicom.dcmread(write_ct(tmp_path / "study", 0))
    ds.BurnedInAnnotation = ds.RecognizableVisualFeatures = value
    ds.IconImageSequence = [pydicom.Dataset()]
    ds.IconImageSequence[0].BurnedInAnnotation = "SYNTHETIC_781"
    data = ds.PixelData
    clean = Anonymizer().apply(ds)
    assert clean.PatientIdentityRemoved == "YES" and clean.PixelData == data
    assert "IconImageSequence" not in clean
    assert clean.BurnedInAnnotation == clean.RecognizableVisualFeatures == value


@pytest.mark.parametrize("keyword", ["PixelData", "FloatPixelData", "DoubleFloatPixelData"])
@pytest.mark.parametrize("container", ["ReferencedImageSequence", "SourceImageSequence",
                                      "IconImageSequence", "OriginalAttributesSequence"])
def test_only_top_level_pixel_data_can_survive_anonymous_copy(tmp_path, keyword, container):
    ds = pydicom.dcmread(write_ct(tmp_path / "study", 0))
    ds.BurnedInAnnotation = "NO"
    pixels = ds.PixelData
    ref = pydicom.Dataset()
    ref.ReferencedSOPClassUID = ds.SOPClassUID
    ref.ReferencedSOPInstanceUID = "2.25.7734"
    ref.BurnedInAnnotation = "YES"
    setattr(ref, keyword, _MARKER)
    setattr(ds, container, [ref])
    if container in ("IconImageSequence", "OriginalAttributesSequence"):
        cleaned = Anonymizer().apply(ds)
        assert container not in cleaned and cleaned.PixelData == pixels
    else:
        with pytest.raises(IsotomeValueError) as exc:
            Anonymizer().apply(ds)
        assert exc.value.code == "export.pixelLength"
        assert "PatientIdentityRemoved" not in ds and ds.PixelData == pixels


def test_anonymous_copy_keeps_ordinary_nested_references(tmp_path):
    ds = pydicom.dcmread(write_ct(tmp_path / "study", 0))
    pixels = ds.PixelData
    ref = pydicom.Dataset()
    ref.ReferencedSOPClassUID = ds.SOPClassUID
    ref.ReferencedSOPInstanceUID = "2.25.7734"
    ds.SourceImageSequence = [ref]
    cleaned = Anonymizer().apply(ds)
    ref = cleaned.SourceImageSequence[0]
    assert ref.ReferencedSOPClassUID == cleaned.SOPClassUID
    assert ref.ReferencedSOPInstanceUID != "2.25.7734" and cleaned.PixelData == pixels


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


@pytest.mark.parametrize("syntax", [uid.ExplicitVRLittleEndian, uid.ExplicitVRBigEndian, uid.RLELossless])
@pytest.mark.parametrize("allocated,stored", [(8, 6), (16, 12), (16, 8), (16, 7), (32, 20)])
@pytest.mark.parametrize("mode", ["unsigned", "low", "sign"])
def test_anonymous_copy_checks_undeclared_planes_across_frames(tmp_path, syntax, allocated, stored, mode):
    ds = pydicom.dcmread(write_ct(tmp_path / "planes", 0))
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = allocated, stored, stored - 1
    ds.PixelRepresentation = int(mode != "unsigned")
    ds.NumberOfFrames = 2
    dtype = f"<u{allocated // 8}"
    # The sign is always set in these samples. Mixing zero fill and sign
    # extension also carries a signal, even if every word alone looks normal.
    low = np.arange(32, dtype=np.uint64) | (1 << (stored - 1))
    spare = (1 << allocated) - (1 << stored)
    if mode == "sign":
        low |= spare

    def encode(words):
        sample = deepcopy(ds)
        sample.PixelData = words.astype(dtype).tobytes()
        if syntax == uid.RLELossless:
            # Use complete byte planes. Some encoders reduce to one byte
            # for <= 8 stored bits and refuse 32-bit cells altogether.
            frames = []
            for frame in words.reshape(2, 4, 4):
                planes = np.moveaxis(frame.astype(dtype).view("u1").reshape(4, 4, -1), -1, 0)[::-1]
                count = len(planes)
                header = pack("<16I", count, *(64 + 20 * i for i in range(count)), *([0] * (15 - count)))
                frames.append(header + b"".join(b"\x03" + row.tobytes() for p in planes for row in p))
            sample.file_meta.TransferSyntaxUID = syntax
            sample.PixelData = encapsulate(frames)
        else:
            sample.file_meta.TransferSyntaxUID = syntax
            if syntax == uid.ExplicitVRBigEndian:
                sample["PixelData"].VR = "OW"
                sample.PixelData = np.frombuffer(sample.PixelData, "<u2").byteswap().tobytes()
        return sample

    _unchanged(encode(low))
    low[-16:] ^= spare if mode != "unsigned" else 1 << (allocated - 1)
    _reject(encode(low), "export.unusedBits")


@pytest.mark.parametrize("syntax", [uid.ExplicitVRLittleEndian, uid.RLELossless])
def test_anonymous_copy_checks_lowest_spare_bit_of_last_color_component(tmp_path, syntax):
    ds = pydicom.dcmread(write_ct(tmp_path / "color", 0))
    ds.SamplesPerPixel, ds.PhotometricInterpretation, ds.PlanarConfiguration = 3, "RGB", 0
    ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 12, 11, 0
    words = np.arange(48, dtype="<u2")
    words[-1] |= 1 << 12
    ds.PixelData = words.tobytes()
    if syntax == uid.RLELossless:
        ds.compress(syntax, encoding_plugin="pydicom", generate_instance_uid=False)
    _reject(ds, "export.unusedBits")


@pytest.mark.parametrize("syntax", [uid.ExplicitVRLittleEndian, uid.RLELossless])
@pytest.mark.parametrize("stored", [7, 8, 12, 15])
def test_sign_extension_matches_each_sample_across_literal_repeat_and_block_boundaries(tmp_path, syntax, stored):
    ds = pydicom.dcmread(write_ct(tmp_path / "signed", 0))
    ds.Rows, ds.Columns = 257, 259
    values = np.resize(np.array([-1, 5, -63, 0, 3, -8, -8, -8, -8], dtype="<i2"), (257, 259))
    values[:3] = 1  # No choice between zero fill and sign extension yet.

    def encode(words):
        sample = deepcopy(ds)
        # Compress full words, including the high bits hidden by the reader.
        sample.PixelData = words.tobytes()
        if syntax == uid.RLELossless:
            sample.compress(syntax, encoding_plugin="pydicom", generate_instance_uid=False)
        sample.BitsStored, sample.HighBit = stored, stored - 1
        return sample

    _unchanged(encode(values))
    for index in (32767, 32768, 65535, 65536, values.size - 1):
        changed = values.copy().view("<u2")
        changed.flat[index] ^= (1 << 16) - (1 << stored)
        _reject(encode(changed), "export.unusedBits")


@pytest.mark.parametrize("syntax", [uid.ExplicitVRLittleEndian, uid.ExplicitVRBigEndian])
@pytest.mark.parametrize("rows", [1, 3])
def test_one_bit_checks_only_padding_after_last_frame(tmp_path, syntax, rows):
    ds = pydicom.dcmread(write_ct(tmp_path / "one", 0))
    ds.Rows, ds.Columns, ds.NumberOfFrames = rows, 11, 2
    ds.BitsAllocated = ds.BitsStored = 1
    ds.HighBit, ds.PixelRepresentation = 0, 0
    ds.file_meta.TransferSyntaxUID = syntax
    ds["PixelData"].VR = "OW"
    count = rows * 11 * 2
    cells = bytearray(np.packbits(np.ones(count, "u1"), bitorder="little").tobytes())
    cells += bytes(len(cells) % 2)
    for bad in (False, True):
        if bad:
            cells[(count - 1) // 8] |= 0x80
        ds.PixelData = (bytes(cells) if syntax != uid.ExplicitVRBigEndian
                        else np.frombuffer(cells, "<u2").byteswap().tobytes())
        if bad:
            _reject(ds, "export.unusedBits")
        else:
            _unchanged(ds)


@pytest.mark.parametrize("keyword,value", [
    ("HighBit", 15), ("BitsStored", 17), ("BitsStored", 0),
    ("PixelRepresentation", 2), ("HighBit", None), ("BitsStored", None),
])
def test_anonymous_copy_requires_an_unambiguous_integer_layout(tmp_path, keyword, value):
    ds = pydicom.dcmread(write_ct(tmp_path / "layout", 0))
    ds.BitsStored, ds.HighBit = 12, 11
    if value is None:
        del ds[keyword]
    else:
        setattr(ds, keyword, value)
    _reject(ds, "export.pixelLength")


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
    ds.HighBit, ds.PixelRepresentation = bits - 1, 0
    ds.PixelData = b"\x01" * nbytes + bytes(nbytes % 2)
    _unchanged(ds)
    ds.PixelData += _MARKER
    _reject(ds, "export.pixelLength")


def test_native_big_endian_odd_word_swaps_the_pad_and_last_sample(tmp_path):
    ds = pydicom.dcmread(write_ct(tmp_path / "native", 0))
    ds.file_meta.TransferSyntaxUID = uid.ExplicitVRBigEndian
    ds.Rows, ds.Columns, ds.BitsAllocated = 1, 3, 8
    ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 7, 0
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
