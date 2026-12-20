"""Verify transport completeness without requiring displayable pixels or a decoder."""
from io import BytesIO
from pathlib import Path
from struct import pack
from threading import Event
from types import SimpleNamespace

import pydicom
import pytest
from pydicom import uid
from pydicom.encaps import encapsulate

from isotome_core.dicom_scanner import DicomFolderScanner
from isotome_pacs import _pixel_transport, importer
from isotome_pacs.client import Cancelled, PacsError
from tests.test_ordinary_multiframe import clip


def encoded(ds):
    stream = BytesIO()
    pydicom.dcmwrite(stream, ds, enforce_file_format=True)
    return stream.getvalue()


class Transfer:
    """Exercise both staging paths without a live network or external dataset."""
    def __init__(self, ds, protocol="dicomweb"):
        self.profile = SimpleNamespace(protocol=protocol)
        self.cancel = Event()
        self.data = [encoded(ds), None]
        self.selection = [dict(uid=ds.SeriesInstanceUID, studyUid=ds.StudyInstanceUID, instances=2)]

    def instance_uids(self, study, series):
        return range(2)

    def download_instance(self, study, series, sop, path):
        path.write_bytes(self.data[sop])

    def retrieve_series(self, selections, folder, progress):
        for i, data in enumerate(self.data):
            (folder / f"{i}.dcm").write_bytes(data)
        return len(self.data)

    def receive(self, folder, data):
        self.data[1] = data
        return importer.import_series(self, self.selection, folder, lambda *_: None)


def pair(protocol="dicomweb"):
    ds, _ = clip()
    transfer = Transfer(ds, protocol)
    ds.SOPInstanceUID = uid.generate_uid()
    ds.InstanceNumber = 2
    return transfer, ds


@pytest.mark.parametrize("protocol", ["dicomweb", "dimse"])
@pytest.mark.parametrize("damage", ["missing", "empty", "short-header", "short-value"])
def test_incomplete_native_rejects_batch_and_can_retry(tmp_path, protocol, damage):
    client, ds = pair(protocol)
    valid = encoded(ds)
    if damage == "missing":
        del ds.PixelData
        broken = encoded(ds)
    elif damage == "empty":
        ds.PixelData = b""
        broken = encoded(ds)
    elif damage == "short-header":
        broken = valid[:-len(ds.PixelData)-2]
    else:
        broken = valid[:-1]
    with pytest.raises(PacsError):
        client.receive(tmp_path, broken)
    assert not list(tmp_path.iterdir())
    result = client.receive(tmp_path, valid)
    assert result.snapshot.dicom_file_count == 2
    result.discard()


@pytest.mark.parametrize("syntax", [uid.ImplicitVRLittleEndian, uid.ExplicitVRBigEndian,
                                    uid.DeflatedExplicitVRLittleEndian])
def test_native_byte_orders_and_whole_dataset_deflate(tmp_path, syntax):
    client, ds = pair()
    ds.file_meta.TransferSyntaxUID = syntax
    valid = encoded(ds)
    result = client.receive(tmp_path, valid)
    result.discard()
    del ds.PixelData
    with pytest.raises(PacsError):
        client.receive(tmp_path, encoded(ds))
    assert not list(tmp_path.iterdir())


def encapsulated(ds, *, offsets=True):
    ds.file_meta.TransferSyntaxUID = uid.JPEGBaseline8Bit
    ds.PixelData = encapsulate([bytes(16)] * 3, fragments_per_frame=2, has_bot=offsets)
    ds["PixelData"].is_undefined_length = True
    return encoded(ds)


@pytest.mark.parametrize("damage", ["missing-delimiter", "short-delimiter", "bad-delimiter",
                                    "short-fragment", "empty", "bad-table", "bad-tag",
                                    "indefinite-fragment", "odd-fragment", "empty-fragment"])
def test_broken_encapsulation_never_commits(tmp_path, damage):
    client, ds = pair()
    valid = encapsulated(ds, offsets=False)
    start = valid.index(ds.PixelData)
    fragment = start + 8  # empty Basic Offset Table
    if damage == "missing-delimiter":
        broken = valid[:-8]
    elif damage == "short-delimiter":
        broken = valid[:-1]
    elif damage == "bad-delimiter":
        broken = valid[:-4] + pack("<I", 2)
    elif damage == "short-fragment":
        broken = valid[:-12]
    elif damage == "empty":
        broken = valid[:fragment] + valid[-8:]
    elif damage == "bad-table":
        broken = valid[:start+4] + pack("<I", 2) + b"xx" + valid[fragment:]
    elif damage == "bad-tag":
        broken = valid[:fragment] + b"xxxx" + valid[fragment+4:]
    else:
        length = {"indefinite-fragment": 0xFFFFFFFF, "odd-fragment": 3, "empty-fragment": 0}[damage]
        broken = valid[:fragment+4] + pack("<I", length) + valid[fragment+8:]
    with pytest.raises(PacsError):
        client.receive(tmp_path, broken)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["short-content", "empty-table", "offset-table", "non-image"])
def test_complete_objects_remain_inspectable_even_when_pixels_cannot_render(tmp_path, mode):
    client, ds = pair()
    if mode == "non-image":
        ds.SOPClassUID = uid.BasicTextSRStorage
        ds.Modality, ds.SeriesInstanceUID = "SR", uid.generate_uid()
        for key in ("PixelData", "NumberOfFrames", "Rows", "Columns", "BitsAllocated", "SamplesPerPixel"):
            del ds[key]
        data = encoded(ds)
    elif mode == "short-content":
        # A complete element with a metadata mismatch is a display error.
        ds.PixelData = bytes(2)
        data = encoded(ds)
    else:
        # Delimiters need not be at EOF. A valid trailing element can follow.
        ds.add_new(0xFFFCFFFC, "OB", bytes(64))
        data = encapsulated(ds, offsets=mode == "offset-table")
    result = client.receive(tmp_path, data)
    assert result.snapshot.dicom_file_count == 2
    assert data in {path.read_bytes() for path in result.folder.glob("*.dcm")}
    result.discard()


def test_image_identified_only_in_file_meta_still_needs_a_complete_transfer(tmp_path):
    client, ds = pair()
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    del ds.SOPClassUID
    with pytest.raises(PacsError):
        client.receive(tmp_path, encoded(ds)[:-1])
    assert not list(tmp_path.iterdir())


def test_legacy_transfer_syntax_encoded_as_text_is_still_checked(tmp_path):
    client, ds = pair()
    # The file meta is non-conformant, but dcmread recognizes the syntax.
    data = encoded(ds).replace(b"\x02\x00\x10\x00UI", b"\x02\x00\x10\x00LO", 1)
    with pytest.raises(PacsError):
        client.receive(tmp_path, data[:-1])
    result = client.receive(tmp_path, data)
    result.discard()
    assert not list(tmp_path.iterdir())


def test_cancel_in_fragment_traversal_rolls_back_and_preserves_cancel_reason(tmp_path, monkeypatch):
    client, ds = pair()
    original = _pixel_transport.check_cancel
    checks = 0

    def cancel_during_second_file(event):
        nonlocal checks
        checks += 1
        if checks == 5:
            client.cancel.set()
        original(event)

    monkeypatch.setattr(_pixel_transport, "check_cancel", cancel_during_second_file)
    with pytest.raises(Cancelled):
        client.receive(tmp_path, encapsulated(ds))
    assert checks == 5
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("compressed", [False, True])
def test_transport_seeks_over_payload_instead_of_reading_pixels(compressed):
    class Reads(BytesIO):
        count = 0

        def read(self, length=-1):
            data = super().read(length)
            self.count += len(data)
            return data

    _, ds = pair()
    ds.PixelData = bytes(1024 * 1024)
    if compressed:
        ds.file_meta.TransferSyntaxUID = uid.RLELossless
        ds.PixelData = encapsulate([ds.PixelData] * 3)
        ds["PixelData"].is_undefined_length = True
    stream = Reads(encoded(ds))
    header = pydicom.dcmread(stream, stop_before_pixels=True)
    stream.count = 0
    _pixel_transport.validate_payload(stream, header, cancel=Event())
    # The pixel tag (12 bytes) plus only the 8-byte item headers.
    assert stream.count == 12 + (5 * 8 if compressed else 0)


def test_legacy_mixed_vr_is_supported_and_truncation_is_detected():
    path = Path(pydicom.__file__).parent / "data/test_files/SC_rgb_jpeg.dcm"
    for complete in (True, False):
        data = path.read_bytes()
        stream = BytesIO(data if complete else data[:len(data) // 2])
        header = pydicom.dcmread(stream, stop_before_pixels=True)
        if complete:
            _pixel_transport.validate_payload(stream, header, cancel=Event())
        else:
            with pytest.raises(PacsError):
                _pixel_transport.validate_payload(stream, header, cancel=Event())


def test_local_import_keeps_incomplete_image_for_inspection(tmp_path):
    _, ds = pair()
    path = tmp_path / "local.dcm"
    path.write_bytes(encoded(ds)[:-1])
    result = next(DicomFolderScanner().scan(tmp_path, can_publish=lambda: False))
    assert result.dicom_file_count == 1
    assert result.series[0].instances[0].path == path
