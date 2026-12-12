import numpy as np
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRBigEndian, ExplicitVRLittleEndian

from isotome_core.dicom_loader import DicomLoader
from isotome_core.model import WindowLevel


def image(values, bits=8, count=4):
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.Modality = "DX"
    ds.PhotometricInterpretation = "MONOCHROME2"
    lut = Dataset()
    lut.add_new(0x00283002, "SS", [count, -2, bits])
    lut.add_new(0x00283006, "OW" if isinstance(values, bytes) else "US", values)
    ds.VOILUTSequence = [lut]
    return ds


@pytest.mark.parametrize("data,bits,big_endian", [
    (bytes([10, 12, 200, 250]), 8, False),
    (np.array([10, 12, 200, 250], "<u2").tobytes(), 8, False),
    ([10, 12, 200, 250], 8, False),
    (np.array([2570, 3084, 51400, 64250], ">u2").tobytes(), 16, True),
])
def test_lut_only_load_preserves_measurement_values_and_window_override(data, bits, big_endian):
    ds = image(data, bits)
    if big_endian:
        ds.file_meta.TransferSyntaxUID = ExplicitVRBigEndian
    pixels = np.array([[-999, -2, -1.3, -1, 0, 1, 999, np.nan]], dtype=np.float32)
    loader = DicomLoader()
    original = pixels.copy()
    result = loader.load_dataset(ds, None, False, modality_pixels=pixels)
    np.testing.assert_array_equal(result.image, [[10, 10, 10, 12, 200, 250, 250, 0]])
    np.testing.assert_array_equal(result.modality_pixel, original)
    ds.PhotometricInterpretation = "MONOCHROME1"
    inverted = loader.load_dataset(ds, None, False, modality_pixels=pixels)
    np.testing.assert_array_equal(inverted.image, [[245, 245, 245, 243, 55, 5, 5, 0]])
    manual = loader.load_dataset(ds, WindowLevel(0, 4), True, modality_pixels=pixels)
    assert manual.image[0, 4] == 127


def test_valid_source_window_wins_and_incomplete_lut_falls_back():
    ds = image([10, 12, 200, 250])
    ds.WindowCenter, ds.WindowWidth, ds.VOILUTFunction = 0, 4, "LINEAR_EXACT"
    assert DicomLoader.extract_instance_meta(ds).voi_lut is None
    del ds.WindowCenter, ds.WindowWidth
    ds.VOILUTSequence[0].LUTData = [1, 2]
    assert DicomLoader.extract_instance_meta(ds).voi_lut is None


def test_zero_count_means_full_unsigned_word_range():
    ds = image(np.arange(65536, dtype="<u2").tobytes(), 16, count=0)
    lut = DicomLoader.extract_instance_meta(ds).voi_lut
    assert len(lut.values) == 65536
    assert lut.values[0] == 0 and lut.values[-1] == 255


def test_softcopy_preserves_signed_voi_and_source_polarity():
    from io import BytesIO

    from pydicom import dcmread
    from pydicom.pixels import apply_voi
    from pydicom.uid import CTImageStorage, generate_uid
    from isotome_core.gsps import GspsOverlayInput, build_gsps_dicom_bytes

    ds = image([10, 12, 200, 250])
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.SOPClassUID = CTImageStorage
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.SOPInstanceUID = (generate_uid() for _ in range(3))
    ds.RescaleSlope, ds.RescaleIntercept, ds.RescaleType = 2, -2, "HU"
    ds.Rows = ds.Columns = 32
    lut = DicomLoader.extract_instance_meta(ds).voi_lut
    data = build_gsps_dicom_bytes(
        reference_dataset=ds, measurements=[], voi_lut=lut,
        annotations=[GspsOverlayInput("a", "line", points=((0., 0.), (1., 1.)))],
    )
    state = dcmread(BytesIO(data))
    assert state.PresentationLUTShape == "INVERSE"
    assert state.RescaleIntercept == -2 and state.RescaleSlope == 2
    voi = state.SoftcopyVOILUTSequence[0]
    assert voi.ReferencedImageSequence[0].ReferencedSOPInstanceUID == ds.SOPInstanceUID
    assert list(voi.VOILUTSequence[0].LUTDescriptor) == [4, -2, 16]
    np.testing.assert_array_equal(apply_voi(np.arange(-2, 2), voi), np.array([10, 12, 200, 250]) * 257)
