"""Read ordinary single-frame images only once without caching their raw payload."""
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from isotome_core.dicom_loader import DicomLoader


def test_classic_ct_does_not_read_header_twice_or_cache_raw_pixel_data(tmp_path, monkeypatch):
    path = tmp_path / 'ct.dcm'
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    image = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    image.SOPInstanceUID, image.SOPClassUID = generate_uid(), CTImageStorage
    image.Modality = 'CT'
    image.PhotometricInterpretation, image.SamplesPerPixel = 'MONOCHROME2', 1
    image.BitsAllocated, image.BitsStored, image.HighBit = 16, 16, 15
    image.Rows, image.Columns, image.PixelRepresentation = 2, 2, 1
    image.RescaleSlope, image.RescaleIntercept = .75, -32
    image.PixelData = np.arange(4, dtype='<i2').tobytes()
    image.save_as(path, enforce_file_format=True)
    reads = []
    original = pydicom.dcmread

    def count(*args, **kwargs):
        reads.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(pydicom, 'dcmread', count)
    loader = DicomLoader()
    header, values = loader.read_frame(path)
    np.testing.assert_array_equal(values, [[-32, -31.25], [-30.5, -29.75]])
    assert 'PixelData' not in header
    assert loader.read_frame(path)[1] is values
    assert reads == [path]
