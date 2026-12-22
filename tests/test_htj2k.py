"""Verify actual Part 15 codestreams independently of the application's decoder."""
from base64 import b64decode
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pydicom
import pytest
from pydicom.encaps import encapsulate
from pydicom.uid import HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL

from isotome_core import _htj2k_vectors as vectors
from isotome_core import pixel_codecs as codecs
from isotome_core.codec_check import htj2k_sample
from isotome_core.dicom_loader import DicomLoader
from isotome_pacs.dicomweb import render_dicom_thumbnail_array
from tests.test_source_integrity import scan, write_ct

DATA = Path(__file__).parent / "htj2k"
RAMP = np.arange(4096, dtype=np.uint16).reshape(64, 64)


@pytest.mark.parametrize("syntax", [HTJ2KLossless, HTJ2KLosslessRPCL, HTJ2K])
def test_reject_out_of_range_decoded_ht_samples(syntax):
    ds = htj2k_sample(syntax)
    # HT codestream still encodes 12-bit samples. A declaration suggesting
    # 11 bits must not allow the high-magnitude values into measurements.
    ds.BitsStored, ds.HighBit = 11, 10
    with pytest.raises(codecs.PixelDecodeError, match="codec.sampleRange"):
        codecs.decode_pixels(ds)
    with pytest.raises(codecs.PixelDecodeError, match="codec.sampleRange"):
        next(codecs.iter_decoded_pixels(ds))


@pytest.mark.parametrize("syntax,flag,expected", [
    (HTJ2K, "01", True), (HTJ2K, "00", False), (HTJ2K, None, False),
    (HTJ2KLossless, "01", True), (HTJ2KLosslessRPCL, "01", True),
])
def test_lossy_history_is_explicit_and_independent_of_transfer_syntax(syntax, flag, expected):
    ds = htj2k_sample(syntax)
    if flag is None:
        del ds.LossyImageCompression
    else:
        ds.LossyImageCompression = flag
    assert DicomLoader.extract_instance_meta(ds).lossy_history is expected
    ds.decompress(generate_instance_uid=False)
    assert DicomLoader.extract_instance_meta(ds).lossy_history is expected


@pytest.mark.parametrize("marked", [None, 0, 1, 2])
def test_volume_history_covers_all_contributors_not_only_the_window_source(tmp_path, marked):
    from isotome_core.volume_manager import VolumeManager
    files = [write_ct(tmp_path / f"{z}.dcm", z) for z in range(3)]
    for z, path in enumerate(files):
        ds = pydicom.dcmread(path)
        ds.LossyImageCompression = "01" if z == marked else "00"
        ds.WindowCenter, ds.WindowWidth = 40, 400
        ds.save_as(path, enforce_file_format=True)
    volume = VolumeManager().get_or_build(scan(files).series[0])
    assert volume.representative_instance_meta.lossy_history is (marked is not None)
    np.testing.assert_array_equal(volume.modality_pixels, 123)


@pytest.mark.parametrize("syntax", (HTJ2KLossless, HTJ2KLosslessRPCL, HTJ2K))
def test_full_frame_and_loader(tmp_path, syntax):
    ds = htj2k_sample(syntax)
    path = tmp_path / "test.dcm"
    ds.RescaleSlope, ds.RescaleIntercept = 0.5, -1024
    ds.save_as(path, enforce_file_format=True)
    original = path.read_bytes()
    assert codecs.decoder_options(ds) == ({"decoding_plugin": "pylibjpeg"}, syntax)
    decoded = codecs.decode_pixels(path)
    expected = RAMP.astype(np.int16) - 2048 if syntax == HTJ2KLossless else RAMP
    assert decoded.dtype == expected.dtype
    if syntax == HTJ2K:
        assert ds.LossyImageCompression == "01"
        # Known irreversible vector. The tolerance is specific to this sample.
        assert 0 < np.abs(decoded.astype(np.int32) - expected).max() <= 4
    else:
        np.testing.assert_array_equal(decoded, expected)
    np.testing.assert_array_equal(decoded, codecs.decode_pixels(ds))
    header, pixels = DicomLoader().read_frame(path)
    assert header.file_meta.TransferSyntaxUID == syntax
    assert header.SOPInstanceUID == ds.SOPInstanceUID
    np.testing.assert_array_equal(pixels, decoded.astype(np.float32) * 0.5 - 1024)
    thumbnail = render_dicom_thumbnail_array(original)
    assert thumbnail.shape == (64, 64) and thumbnail[0, 0] < thumbnail[-1, -1]
    assert path.read_bytes() == original


def test_rpcl_markers_multiframe_and_fragmented_indexed_reads(tmp_path):
    first = b64decode(vectors.RPCL)
    assert first[:4] == b"\xffO\xffQ" and b"\xff\x50" in first and b"\xff\x55" in first
    assert first[first.index(b"\xff\x52") + 5] == 2  # RPCL
    second = (DATA / "reverse.jhc").read_bytes()
    ds = htj2k_sample(HTJ2KLosslessRPCL)
    ds.SOPClassUID = pydicom.uid.EnhancedMRImageStorage
    ds.Modality = "MR"
    ds.NumberOfFrames = 2
    ds.PixelData = encapsulate([first, second], fragments_per_frame=3)
    path = tmp_path / "multi.dcm"
    ds.save_as(path, enforce_file_format=True)
    expected = np.stack([RAMP, 4095 - RAMP])
    for source in (path, ds):
        np.testing.assert_array_equal(codecs.decode_pixels(source), expected)
        np.testing.assert_array_equal(codecs.decode_pixels(source, index=1), expected[1])
        np.testing.assert_array_equal(list(codecs.iter_decoded_pixels(source, indices=[1, 0])), expected[::-1])


@pytest.mark.parametrize("name", ["signed16", "gray8", "rgb"])
def test_precision_and_color(name):
    ds = htj2k_sample(HTJ2KLossless)
    ds.PixelData = encapsulate([(DATA / (name + ".jhc")).read_bytes()])
    if name == "signed16":
        ds.BitsStored, ds.HighBit = 16, 15
        expected = (RAMP.astype(np.int32) * 16 - 32768).astype(np.int16)
    else:
        ds.BitsStored = ds.BitsAllocated = 8
        ds.HighBit, ds.PixelRepresentation = 7, 0
        expected = RAMP.astype(np.uint8)
        if name == "rgb":
            ds.SamplesPerPixel, ds.PlanarConfiguration, ds.PhotometricInterpretation = 3, 0, "YBR_RCT"
            expected = np.stack([RAMP % 256, RAMP // 16, 255 - RAMP % 256], axis=-1).astype(np.uint8)
    actual = codecs.decode_pixels(ds)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def test_partial_rpcl_never_used_as_full_pixels(tmp_path):
    ds = htj2k_sample(HTJ2KLosslessRPCL)
    full = b64decode(vectors.RPCL)
    ds.NumberOfFrames = 2
    ds.PixelData = encapsulate([full, full[:full.index(b"\xff\x90", full.index(b"\xff\x90") + 2)]])
    path = tmp_path / "private-fixture.dcm"
    ds.save_as(path, enforce_file_format=True)
    iterator = codecs.iter_decoded_pixels(path)
    np.testing.assert_array_equal(next(iterator), RAMP)
    with pytest.raises(codecs.PixelDecodeError) as error:
        next(iterator)
    assert error.value.code == "codec.failed" and "private-fixture" not in str(error.value)
    with pytest.raises(codecs.PixelDecodeError, match="codec.failed"):
        codecs.decode_pixels(path, index=1)
    np.testing.assert_array_equal(codecs.decode_pixels(path, index=0), RAMP)


def test_plugin_missing_has_its_own_error(monkeypatch):
    ds = htj2k_sample(HTJ2KLosslessRPCL)
    monkeypatch.setattr(codecs, "get_decoder", lambda uid: SimpleNamespace(available_plugins=()))
    with pytest.raises(codecs.PixelDecodeError, match="codec.missing"):
        codecs.decode_pixels(ds)


def test_packaged_decoder_checks_values_and_sign_not_only_registered_plugins():
    from isotome_core.codec_check import verify_htj2k

    results = verify_htj2k(codecs.decode_pixels)
    assert results[HTJ2KLossless] == results[HTJ2KLosslessRPCL] == 0
    assert 0 < results[HTJ2K] <= 4
    with pytest.raises(ValueError, match="HTJ2K"):
        verify_htj2k(lambda ds: RAMP)
    with pytest.raises(ValueError, match="HTJ2K"):
        verify_htj2k(lambda ds: codecs.decode_pixels(ds)[:-1])
