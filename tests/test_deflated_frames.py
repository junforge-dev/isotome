"""One dataset inflation per revision, with bounded reuse and detached metadata."""
from io import BytesIO
import zlib

import numpy as np
import pydicom
from pydicom import uid
import pytest

from isotome_core import dicom_loader, pixel_codecs
from isotome_core.dicom_loader import DicomLoader
from tests.test_ordinary_multiframe import clip


def _save(path, *, rgb=False, single=False, offset=0):
    ds, pixels = clip(rgb=rgb)
    ds.file_meta.TransferSyntaxUID = uid.DeflatedExplicitVRLittleEndian
    if single:
        del ds.NumberOfFrames, ds.FrameIncrementPointer, ds.FrameTime
        ds.SOPClassUID = uid.UltrasoundImageStorage
        pixels = pixels[:1]
    pixels = pixels + offset
    ds.PixelData = pixels.tobytes()
    ds.add_new(0xFFFCFFFC, "OB", b"\0\0")
    ds.save_as(path, enforce_file_format=True)
    return pixels


@pytest.fixture
def inflations(monkeypatch):
    decompress = zlib.decompress
    sizes = []

    def count(*args, **kwargs):
        body = decompress(*args, **kwargs)
        sizes.append(len(body))
        return body

    monkeypatch.setattr(zlib, "decompress", count)
    return sizes


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("rgb", [False, True])
@pytest.mark.parametrize("single", [False, True])
def test_frame_metadata_releases_inflated_buffer(tmp_path, monkeypatch, inflations, stream, rgb, single):
    path = tmp_path / "clip"
    expected = _save(path, rgb=rgb, single=single)
    if stream:
        monkeypatch.setattr(dicom_loader, "_HEADER_ONLY_BYTES", 1)
    loader = DicomLoader(maximum_cache_frames=1)
    for index in ([None] if single else [2, 0, 1, 2]):
        header, actual = loader.read_frame(path, index)
        np.testing.assert_array_equal(actual, expected[index or 0])
        assert header.file_meta.TransferSyntaxUID == uid.DeflatedExplicitVRLittleEndian
        assert header.DataSetTrailingPadding == b"\0\0"
        assert "PixelData" not in header
        assert getattr(header, "buffer", None) is None
    assert len(inflations) == 1
    assert loader.cache_bytes == actual.nbytes
    assert len(loader._headers) == int(not single)


@pytest.mark.parametrize("iterate", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_decoder_uses_only_its_own_inflated_source(tmp_path, inflations, iterate, stream):
    path = tmp_path / "clip"
    _save(path)
    foreign = pydicom.dcmread(path)
    expected = _save(path, offset=10)
    source = BytesIO(path.read_bytes()) if stream else path
    inflations.clear()
    for header in (None, foreign):
        out = pydicom.Dataset()
        if iterate:
            frames = pixel_codecs.iter_decoded_pixels(source, header=header, indices=[2, 1], ds_out=out)
            np.testing.assert_array_equal(list(frames), expected[[2, 1]])
        else:
            actual = pixel_codecs.decode_pixels(source, header=header, index=2, ds_out=out)
            np.testing.assert_array_equal(actual, expected[2])
        assert out.Rows == 64 and "PixelData" not in out
        if stream:
            assert not source.closed
    assert len(inflations) == 2


def test_deflated_cache_counts_expanded_bytes_and_evicts_by_revision(tmp_path, monkeypatch, inflations):
    first, second = tmp_path / "one", tmp_path / "two"
    a, b = _save(first), _save(second, offset=1)
    assert first.stat().st_size < a.nbytes
    monkeypatch.setattr(dicom_loader, "_HEADER_CACHE_BYTES", a.nbytes, raising=False)
    loader = DicomLoader(maximum_cache_frames=1)
    for path, index, pixels in ((first, 1, a), (second, 1, b), (first, 0, a), (first, 1, a)):
        np.testing.assert_array_equal(loader.read_frame(path, index)[1], pixels[index])
    assert len(inflations) == 3
    monkeypatch.setattr(dicom_loader, "_HEADER_CACHE_BYTES", a.nbytes - 1)
    cold = DicomLoader(maximum_cache_frames=1)
    for index in (0, 1):
        header, actual = cold.read_frame(first, index)
        np.testing.assert_array_equal(actual, a[index])
        assert getattr(header, "buffer", None) is None
    assert not cold._headers
    assert len(inflations) == 5


def test_revision_checked_after_decoding_an_inflated_cache_hit(tmp_path, monkeypatch):
    path, replacement = tmp_path / "clip", tmp_path / "replacement"
    _save(path)
    expected = _save(replacement, offset=8)
    loader = DicomLoader()
    loader.read_frame(path, 0)
    decode = pixel_codecs.decode_pixels

    def replace_after_read(*args, **kwargs):
        result = decode(*args, **kwargs)
        replacement.replace(path)
        return result

    with monkeypatch.context() as change:
        change.setattr(pixel_codecs, "decode_pixels", replace_after_read)
        with pytest.raises(ValueError):
            loader.read_frame(path, 1)
    assert len(loader._decoded) == 1
    for index in (0, 1):
        np.testing.assert_array_equal(loader.read_frame(path, index)[1], expected[index])


@pytest.mark.parametrize("stream", [False, True])
def test_deflated_enhanced_ct_uses_each_frames_calibration(tmp_path, monkeypatch, inflations, stream):
    from tests.test_ct_domains import image, item

    ds = image()
    ds.SOPClassUID = uid.EnhancedCTImageStorage
    ds.file_meta.TransferSyntaxUID = uid.DeflatedExplicitVRLittleEndian
    ds.NumberOfFrames = 2
    stored = np.arange(-6, 6, dtype="<i2").reshape(2, 2, 3)
    ds.PixelData = stored.tobytes()
    ds.SharedFunctionalGroupsSequence = [item(
        PixelMeasuresSequence=[item(PixelSpacing=[1, 1])],
        CTImageFrameTypeSequence=[item(FrameType=["ORIGINAL", "PRIMARY", "VOLUME", "NONE"],
                                       PixelPresentation="MONOCHROME")],
        PlaneOrientationSequence=[item(ImageOrientationPatient=[1, 0, 0, 0, 1, 0])])]
    ds.PerFrameFunctionalGroupsSequence = [
        item(PlanePositionSequence=[item(ImagePositionPatient=[0, 0, i])],
             PixelValueTransformationSequence=[item(RescaleType="HU", RescaleSlope=i + 1,
                                                    RescaleIntercept=i - 100)]) for i in (0, 1)]
    path = tmp_path / "enhanced"
    ds.save_as(path, enforce_file_format=True)
    if stream:
        monkeypatch.setattr(dicom_loader, "_HEADER_ONLY_BYTES", 1)
    loader = DicomLoader(maximum_cache_frames=1)
    for index in (1, 0, 1):
        header, actual = loader.read_frame(path, index)
        np.testing.assert_array_equal(actual, stored[index] * (index + 1) + index - 100)
        assert float(header.ImagePositionPatient[2]) == index
        assert "PixelData" not in header and getattr(header, "buffer", None) is None
    source, = loader._headers.values()
    assert source.header.buffer is None
    assert source.payload_bytes == stored.nbytes and len(inflations) == 1


def test_released_cache_does_not_leave_inflated_pixels_in_frames(tmp_path):
    from weakref import ref

    path = tmp_path / "clip"
    _save(path)
    loader = DicomLoader()
    frame = loader.read_frame(path, 1)
    source_ref = ref(next(iter(loader._headers.values())).inflated)
    for i in range(4):
        other = tmp_path / str(i)
        _save(other, offset=i)
        loader.read_frame(other, 0)
    assert len(loader._headers) == 4
    assert source_ref() is None
    assert frame is loader.read_frame(path, 1)


def test_cancellation_drops_uncommitted_deflated_source(tmp_path, monkeypatch):
    from threading import Event
    from isotome_core.render_cancellation import render_cancellation

    path = tmp_path / "clip"
    expected = _save(path)
    stop = Event()
    loader = DicomLoader()
    decompress = zlib.decompress

    def cancel(*args, **kwargs):
        result = decompress(*args, **kwargs)
        stop.set()
        return result

    with monkeypatch.context() as change, render_cancellation(stop):
        change.setattr(zlib, "decompress", cancel)
        with pytest.raises(InterruptedError):
            loader.read_frame(path, 1)
    assert not loader._headers and not loader._decoded
    np.testing.assert_array_equal(loader.read_frame(path, 1)[1], expected[1])
