"""Large native RGB reads keep a bounded cache and use one verified open file per request."""
from io import BufferedReader
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pydicom
import pytest
from pydicom import uid

from isotome_core import pixel_codecs, source_identity
from isotome_core.dicom_loader import DicomLoader
from isotome_core.dicom_scanner import _read_frames
from isotome_core.render_cancellation import render_cancellation
from tests.test_spatial_capture import color_capture


def capture(path, *, syntax=uid.ExplicitVRLittleEndian, planar=0):
    ds, _ = color_capture()
    # A frame is an odd number of bytes. Only the whole Pixel Data element
    # receives a pad byte, so even-index-only tests can miss off-by-one seeks.
    ds.Rows, ds.Columns = 703, 675
    ds.file_meta.TransferSyntaxUID = syntax
    ds.PlanarConfiguration = planar
    data = np.random.default_rng(783).integers(256, size=(3, 703, 675, 3), dtype='u1')
    ds.PixelData = (data.transpose(0, 3, 1, 2) if planar else data).tobytes()
    ds.save_as(path, enforce_file_format=True)
    assert path.stat().st_size > 4 * 1024 * 1024
    return data


@pytest.mark.parametrize("syntax", [uid.ExplicitVRLittleEndian, uid.ImplicitVRLittleEndian])
@pytest.mark.parametrize("planar", [0, 1])
def test_native_color_seek_reads_just_one_frame_on_one_verified_handle(tmp_path, monkeypatch, syntax, planar):
    path = tmp_path / "capture"
    pixels = capture(path, syntax=syntax, planar=planar)
    opened, checked, reads = [], [], []

    def revision(stream):
        checked.append(stream)
        return 123, 456

    monkeypatch.setattr(source_identity, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(source_identity, "_windows_change", revision)
    frames = _read_frames(path)
    checked.clear()
    original = Path.open

    class Reader(BufferedReader):
        def read(self, size=-1):
            reads.append((self.tell(), size))
            return super().read(size)

    def trace(self, *args, **kwargs):
        stream = original(self, *args, **kwargs)
        if self == path:
            stream = Reader(stream.detach())
            opened.append(stream)
        return stream

    monkeypatch.setattr(Path, "open", trace)
    monkeypatch.setattr(pydicom.filereader, "open", lambda name, mode: trace(Path(name), mode), raising=False)
    loader = DicomLoader(maximum_cache_frames=1)
    for step, index in enumerate((2, 1, 0, 2, 2)):
        opened.clear()
        checked.clear()
        reads.clear()
        header, frame = loader.read_frame(path, index, expected_instance=frames[index])
        assert header._voxplane_frame_index == index and "PixelData" not in header
        np.testing.assert_array_equal(frame, pixels[index])
        assert loader.cache_bytes == frame.nbytes
        handle, = opened
        assert handle.closed
        if step == 4:
            assert checked == [handle] and not reads
        else:
            assert checked == [handle, handle]
            if step:
                offset = path.stat().st_size - pixels.nbytes - 1
                assert reads == [(offset + index * frame.nbytes, frame.nbytes)]


@pytest.mark.parametrize("phase", ["before", "revision", "header", "decode", "recheck"])
def test_cancelled_frame_never_enters_cache(tmp_path, monkeypatch, phase):
    path = tmp_path / "capture"
    capture(path)
    event = Event()
    if phase == "before":
        event.set()
    checks, decodes = [], []

    def revision(stream):
        checks.append(stream)
        if phase == ("revision" if len(checks) == 1 else "recheck"):
            event.set()
        return 123, 456

    decode = pixel_codecs.decode_pixels
    read = pydicom.dcmread

    def read_header(*args, **kwargs):
        header = read(*args, **kwargs)
        if phase == "header":
            event.set()
        return header

    def record(*args, **kwargs):
        decodes.append(1)
        pixels = decode(*args, **kwargs)
        if phase == "decode":
            event.set()
        return pixels

    monkeypatch.setattr(source_identity, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(source_identity, "_windows_change", revision)
    monkeypatch.setattr(pydicom, "dcmread", read_header)
    monkeypatch.setattr(pixel_codecs, "decode_pixels", record)
    loader = DicomLoader()
    with render_cancellation(event), pytest.raises(InterruptedError):
        loader.read_frame(path, 1)
    assert loader.cache_bytes == 0 and not loader._headers
    assert len(checks) == {"before": 0, "revision": 1, "header": 1, "decode": 1, "recheck": 2}[phase]
    assert len(decodes) == int(phase in ("decode", "recheck"))
    assert all(stream.closed for stream in checks)


def test_second_revision_rejects_a_rewrite_even_when_reusing_the_handle(tmp_path, monkeypatch):
    path = tmp_path / "capture"
    capture(path)
    changes = iter([(123, 456), (123, 457)])
    monkeypatch.setattr(source_identity, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(source_identity, "_windows_change", lambda stream: next(changes))
    loader = DicomLoader()
    with pytest.raises(ValueError):
        loader.read_frame(path, 0)
    assert loader.cache_bytes == 0 and not loader._headers


def test_large_es_reuses_header_and_preserves_ob_components(tmp_path, monkeypatch):
    ds, _ = color_capture()
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = uid.VLEndoscopicImageStorage
    ds.Modality = "ES"
    for key in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence",
                "FrameIncrementPointer", "SliceLocationVector", "NumberOfFrames"):
        del ds[key]
    ds.Rows, ds.Columns = 1080, 1920
    data = np.random.default_rng(34).integers(256, size=(1080, 1920, 3), dtype='u1')
    ds.PixelData = data.tobytes()
    ds["PixelData"].VR = "OB"
    path = tmp_path / "es"
    ds.save_as(path, enforce_file_format=True)
    instance, = _read_frames(path)
    monkeypatch.setattr(pixel_codecs, "pixel_array", lambda *a, **kw: pytest.fail("reparsed header"))
    loader = DicomLoader()
    header, frame = loader.read_frame(path, expected_instance=instance)
    assert "PixelData" not in header and not loader._headers
    np.testing.assert_array_equal(frame, data)


@pytest.mark.parametrize("damage", ["short-element", "short-file", "undefined"])
def test_native_rgb_refuses_invalid_payload_lengths(tmp_path, damage):
    import struct

    path = tmp_path / "capture"
    expected = capture(path)
    size = path.stat().st_size
    with path.open("r+b") as stream:
        if damage == "short-file":
            stream.truncate(size - 100)
        else:
            stream.seek(size - expected.nbytes - 1 - 4)
            declared = expected.nbytes - 99 if damage == "short-element" else 0xFFFFFFFF
            stream.write(struct.pack("<I", declared))
    loader = DicomLoader()
    with pytest.raises(pixel_codecs.PixelDecodeError):
        loader.read_frame(path, 2)
    assert loader.cache_bytes == 0


def test_encapsulated_frames_stay_on_the_indexed_plugin_reader(tmp_path, monkeypatch):
    from isotome_core import dicom_loader

    path = tmp_path / "compressed"
    ds, expected = color_capture()
    ds.compress(uid.RLELossless, generate_instance_uid=False)
    ds.save_as(path, enforce_file_format=True)
    monkeypatch.setattr(dicom_loader, "_HEADER_ONLY_BYTES", 1)
    calls = []
    decode = pixel_codecs.pixel_array

    def record(source, **kw):
        calls.append((kw["index"], kw["decoding_plugin"]))
        return decode(source, **kw)

    monkeypatch.setattr(pixel_codecs, "pixel_array", record)
    loader = DicomLoader()
    for index in (2, 0):
        _, frame = loader.read_frame(path, index)
        np.testing.assert_array_equal(frame, expected[index])
    assert calls == [(2, "pydicom"), (0, "pydicom")]


def test_replaced_capture_cannot_reuse_a_cached_header_or_pixel_offset(tmp_path, monkeypatch):
    from isotome_core import dicom_loader

    monkeypatch.setattr(dicom_loader, "_HEADER_ONLY_BYTES", 1)
    path = tmp_path / "capture"
    ds, data = color_capture()
    ds.save_as(path, enforce_file_format=True)
    original = _read_frames(path)
    loader = DicomLoader()
    loader.read_frame(path, 1, expected_instance=original[1])
    ds.SeriesDescription = "Shift the Pixel Data position"
    ds.PlanarConfiguration = 1
    replacement = data[::-1].copy()
    replacement[1, 0, 0] = [19, 24, 255]
    ds.PixelData = replacement.transpose(0, 3, 1, 2).tobytes()
    ds.save_as(path, enforce_file_format=True)
    for index in (1, 2):
        with pytest.raises(ValueError):
            loader.read_frame(path, index, expected_instance=original[index])
        current = _read_frames(path)[index]
        header, pixels = loader.read_frame(path, index, expected_instance=current)
        assert header.PlanarConfiguration == 1
        np.testing.assert_array_equal(pixels, replacement[index])
