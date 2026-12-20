"""Frame-addressable, non-volume image objects. Pixel truth precedes the scanner."""
import numpy as np
import pydicom
import pytest
from pydicom import uid
from pydicom.dataset import FileDataset, FileMetaDataset

from isotome_core import pixel_codecs
from isotome_core.dicom_loader import DicomLoader
from isotome_core.dicom_scanner import DicomFolderScanner, _build_series_record, _read_frames


def test_explicit_order_preserves_equal_number_clips_and_their_first_header(tmp_path):
    first, _ = clip()
    second, _ = clip()
    second.StudyInstanceUID, second.SeriesInstanceUID = first.StudyInstanceUID, first.SeriesInstanceUID
    order = []
    for ds, name in ((first, "Z"), (second, "A")):
        ds.SeriesDescription = name
        ds.save_as(tmp_path / name, enforce_file_format=True)
        order.extend(_read_frames(tmp_path / name))
    assert _build_series_record(order).series_description == "A"
    restored = _build_series_record(order, preserve_order=True)
    assert restored.series_description == "Z"
    assert restored.instances == tuple(order)


def clip(sop=uid.UltrasoundMultiFrameImageStorage, modality="US", bits=8, *, rgb=False):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = uid.ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID, ds.SOPInstanceUID = sop, uid.generate_uid()
    ds.StudyInstanceUID, ds.SeriesInstanceUID = uid.generate_uid(), uid.generate_uid()
    ds.Modality, ds.InstanceNumber = modality, 1
    ds.Rows, ds.Columns, ds.NumberOfFrames = 64, 128, 3
    ds.FrameIncrementPointer, ds.FrameTime = 0x00181063, 40
    ds.SamplesPerPixel, ds.PhotometricInterpretation = (3, "RGB") if rgb else (1, "MONOCHROME2")
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = bits, bits, bits - 1, 0
    expected = (np.arange(3)[:, None, None] * 55 + np.arange(8192).reshape(64, 128) % 128)
    if rgb:
        ds.PlanarConfiguration = 0
        expected = np.stack((expected, expected + 1, expected + 2), axis=-1)
    expected = expected.astype("u1" if bits == 8 else "<u2")
    ds.PixelData = expected.tobytes()
    return ds, expected


def test_display_observer_sees_the_final_plane_before_windowing_only_in_scope(tmp_path, monkeypatch):
    path = tmp_path / "frames.dcm"
    ds, _ = clip(uid.XRayAngiographicImageStorage, "XA", 16)
    ds.RescaleSlope, ds.RescaleIntercept = 0.5, -100
    ds.save_as(path, enforce_file_format=True)
    loader = DicomLoader()
    header, pixels = loader.read_frame(path, 2)
    events = []
    window = loader.apply_window

    def apply(**kwargs):
        events.append("window")
        return window(**kwargs)

    def cancel(_):
        raise InterruptedError()

    monkeypatch.setattr(loader, "apply_window", apply)
    with loader.observe_display_pixels(events.append):
        with pytest.raises(InterruptedError), loader.observe_display_pixels(cancel):
            loader.load_dataset(header, None, False, modality_pixels=pixels)
        result = loader.load_dataset(header, None, False, modality_pixels=pixels)
    assert events[0] is result.modality_pixel
    assert events[1:] == ["window"]
    normal = loader.load_dataset(header, None, False, modality_pixels=pixels)
    assert events[1:] == ["window", "window"]
    np.testing.assert_array_equal(normal.image, result.image)


def test_color_frame_does_not_publish_a_scalar_plane():
    ds, rgb = clip(rgb=True)
    loader = DicomLoader()
    events = []
    with loader.observe_display_pixels(events.append):
        result = loader.load_dataset(ds, None, False, modality_pixels=rgb[1])
    assert not events and result.modality_pixel is None
    np.testing.assert_array_equal(result.image, rgb[1])


@pytest.mark.parametrize("sop,modality,bits", [
    (uid.UltrasoundMultiFrameImageStorage, "US", 8),
    (uid.XRayAngiographicImageStorage, "XA", 16),
    (uid.XRayRadiofluoroscopicImageStorage, "RF", 8),
    (uid.MultiFrameGrayscaleByteSecondaryCaptureImageStorage, "OT", 8),
    (uid.MultiFrameGrayscaleWordSecondaryCaptureImageStorage, "OT", 16),
])
@pytest.mark.parametrize("compressed", [False, True])
def test_ordinary_gray_frame_order_and_identity(tmp_path, sop, modality, bits, compressed):
    path = tmp_path / "object.dcm"
    ds, expected = clip(sop, modality, bits)
    if compressed:
        ds.compress(uid.RLELossless, generate_instance_uid=False)
    ds.save_as(path, enforce_file_format=True)
    np.testing.assert_array_equal(pydicom.pixels.pixel_array(path), expected)
    result = list(DicomFolderScanner().scan(tmp_path))[-1]
    assert result.dicom_file_count == 1
    series, = result.series
    assert [i.frame_index for i in series.instances] == [0, 1, 2]
    assert len({i.frame_identity for i in series.instances}) == 3
    loader = DicomLoader(maximum_cache_frames=2)
    for n in (0, 2, 1, 0):
        item = series.instances[n]
        frame, pixels = loader.read_frame(path, n, expected_instance=item)
        assert pixels.shape == (64, 128) and pixels[0, 0] == 55 * n
        np.testing.assert_array_equal(pixels, expected[n])
        assert frame._voxplane_frame_index == n and "PixelData" not in frame
        assert loader.cache_bytes <= 2 * pixels.nbytes
        rendered = loader.load_dataset(frame, None, False, modality_pixels=pixels)
        assert rendered.image.shape[:2] == (64, 128)


def test_rescales_just_requested_frame_and_reuses_cache(tmp_path, monkeypatch):
    path = tmp_path / "clip"
    ds, data = clip(uid.MultiFrameGrayscaleWordSecondaryCaptureImageStorage, "OT", 16)
    ds.RescaleSlope, ds.RescaleIntercept = 0.5, -100
    ds.save_as(path, enforce_file_format=True)
    decode = pixel_codecs.decode_pixels
    calls = []

    def record(source, **kw):
        calls.append((source == path if not isinstance(source, FileDataset) else False, kw.get("index")))
        return decode(source, **kw)

    monkeypatch.setattr(pixel_codecs, "decode_pixels", record)
    loader = DicomLoader()
    for n in (1, 0, 1):
        ds, array = loader.read_frame(path, n)
        np.testing.assert_array_equal(array, data[n] * 0.5 - 100)
    assert calls == [(True, 1), (True, 0)]


@pytest.mark.parametrize("rgb", [False, True])
def test_unindexed_modality_conversion_never_decodes_a_whole_clip(monkeypatch, rgb):
    ds, _ = clip(rgb=rgb)
    monkeypatch.setattr(pixel_codecs, "decode_pixels", lambda *a, **kw: pytest.fail("decoded before index check"))
    with pytest.raises(ValueError):
        DicomLoader.to_modality_pixels(ds)


@pytest.mark.parametrize("bad", [None, -1, 3, 9, False, 1.0, "1"])
def test_invalid_index_never_falls_back_to_cached_frame(tmp_path, bad):
    path = tmp_path / "us"
    clip()[0].save_as(path, enforce_file_format=True)
    loader = DicomLoader()
    loader.read_frame(path, 0)
    loader.read_frame(path, 1)
    with pytest.raises(ValueError):
        loader.read_frame(path, bad)


@pytest.mark.parametrize("bad", [0, -1, None, 999999999])
def test_bad_frame_count_is_one_tag_only_object(tmp_path, bad):
    path = tmp_path / "bad"
    ds, _ = clip()
    ds.NumberOfFrames = bad
    ds.save_as(path, enforce_file_format=True)
    obj, = _read_frames(path)
    assert obj.frame_index is None
    with pytest.raises(ValueError):
        DicomLoader().read_frame(path, 0)


def test_duplicate_frames_are_retained_and_source_replacement_rejected(tmp_path):
    path = tmp_path / "clip"
    ds, data = clip(rgb=True)
    data[-1] = data[0]
    ds.PixelData = data.tobytes()
    ds.save_as(path, enforce_file_format=True)
    a, b, c = _read_frames(path)
    assert a.frame_identity != c.frame_identity
    loader = DicomLoader()
    for item in (a, c, b):
        np.testing.assert_array_equal(
            loader.read_frame(path, item.frame_index, expected_instance=item)[1], data[item.frame_index])
    clip()[0].save_as(path, enforce_file_format=True)
    with pytest.raises(ValueError):
        loader.read_frame(path, 1, expected_instance=b)


def test_truncation_and_unsupported_layouts(tmp_path):
    path = tmp_path / "broken"
    ds, data = clip()
    ds.PixelData = data[:2].tobytes()
    ds.save_as(path, enforce_file_format=True)
    with pytest.raises(ValueError):
        DicomLoader().read_frame(path, 2)
    for cls in (uid.NuclearMedicineImageStorage, uid.VideoEndoscopicImageStorage):
        ds.SOPClassUID = cls
        ds.save_as(path, enforce_file_format=True)
        obj, = _read_frames(path)
        assert obj.frame_index is None
        with pytest.raises(ValueError):
            DicomLoader().read_frame(path, 1)
