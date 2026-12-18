"""Projection polarity and geometry tests use independently known endpoints."""
import numpy as np
import pytest
from pydicom import uid
from pydicom.dataset import Dataset

from isotome_core.image_facts import image_facts
from isotome_core.dicom_loader import DicomLoader
from tests.test_image_facts import still


def projection():
    ds = still(uid.DigitalXRayImageStorageForPresentation, "DX")
    ds.Rows, ds.Columns = 2, 4
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 12, 11
    ds.PixelData = np.tile([0, 1365, 2730, 4095], (2, 1)).astype("<u2").tobytes()
    ds.WindowCenter, ds.WindowWidth = 2048, 4096
    ds.PresentationIntentType = "FOR PRESENTATION"
    ds.RescaleSlope, ds.RescaleIntercept, ds.RescaleType = 1, 0, "US"
    return ds


@pytest.mark.parametrize("pi,shape", [("MONOCHROME1", "INVERSE"), ("MONOCHROME2", "IDENTITY"),
                                      ("MONOCHROME1", ""), ("MONOCHROME2", "")])
@pytest.mark.parametrize("manual", [True, False])
@pytest.mark.parametrize("sign", [-1, 1])
def test_grayscale_direction_applied_once(pi, shape, manual, sign):
    ds = projection()
    ds.PhotometricInterpretation, ds.PresentationLUTShape, ds.PixelIntensityRelationshipSign = pi, shape, sign
    gray = [0, 85, 170, 255]
    if (pi == "MONOCHROME1") ^ manual:
        gray.reverse()
    result = DicomLoader().load_dataset(ds, None, manual)
    assert result.pixel_value_meta.unit == "a.u."
    np.testing.assert_array_equal(result.image, [gray, gray])


@pytest.mark.parametrize("pi,shape", [("MONOCHROME1", "IDENTITY"), ("MONOCHROME2", "INVERSE"),
                                      ("MONOCHROME2", "UNKNOWN")])
def test_contradictory_polarity_does_not_guess(pi, shape):
    ds = projection()
    ds.PhotometricInterpretation, ds.PresentationLUTShape = pi, shape
    assert image_facts(ds).reason == "basic.polarity"
    with pytest.raises(ValueError):
        DicomLoader().load_dataset(ds, None, False)


def test_voi_lut_and_padding_maintain_black_invalid_region():
    ds = projection()
    del ds.WindowCenter, ds.WindowWidth
    ds.PixelData = np.tile([0, 1, 2, 3], (2, 1)).astype("<u2").tobytes()
    ds.PixelPaddingValue = 0
    ds.PhotometricInterpretation, ds.PresentationLUTShape = "MONOCHROME1", "INVERSE"
    table = Dataset()
    table.LUTDescriptor, table.LUTData = [4, 0, 8], bytes([0, 40, 120, 255])
    ds.VOILUTSequence = [table]
    result = DicomLoader().load_dataset(ds, None, False)
    assert np.isnan(result.modality_pixel[0, 0])
    np.testing.assert_array_equal(result.image[1], [0, 215, 135, 0])


@pytest.mark.parametrize("key,pair,basis,aspect", [
    ("PixelSpacing", [0.4, 0.2], "uncalibrated", 2),
    ("ImagerPixelSpacing", [0.4, 0.2], "imager", 2),
    ("PixelAspectRatio", [2, 1], "aspect", 2),
    ("NominalScannedPixelSpacing", [0.2, 0.4], "scanner", .5),
    ("PixelSpacing", [0, 0.2], "", 1),
    ("PixelAspectRatio", [1, 0], "", 1),
])
def test_aspect_does_not_authorize_patient_lengths(key, pair, basis, aspect):
    ds = projection()
    setattr(ds, key, pair)
    info = image_facts(ds)
    assert info.pixel_aspect == aspect and info.spacing_basis == basis
    assert not info.calibrated and not info.laterality


@pytest.mark.parametrize("kind", ["FIDUCIAL", "GEOMETRY"])
def test_projections_need_explicit_calibration_basis(kind):
    ds = projection()
    ds.ImagerPixelSpacing, ds.PixelSpacing = [0.5, 0.25], [0.4, 0.2]
    ds.ImageLaterality, ds.ViewPosition = "L", "PA"
    ds.PixelSpacingCalibrationType = kind
    assert not image_facts(ds).calibrated
    ds.PixelSpacingCalibrationDescription = "Example plane"
    info = image_facts(ds)
    assert info.calibrated and info.spacing_basis == kind.lower() and info.pixel_aspect == 2
    assert info.calibration_description == "Example plane"
    assert info.laterality == "L" and info.view_position == "PA"
