"""Projection polarity and geometry tests use independently known endpoints."""
import numpy as np
import pytest
from pydicom import uid
from pydicom.dataset import Dataset

from isotome_core.image_facts import image_facts
from isotome_core.dicom_loader import DicomLoader
from tests.test_image_facts import still


@pytest.mark.parametrize("explicit", [False, True])
def test_manual_window_keeps_a_separate_source_reset_value(explicit):
    from isotome_core.model import WindowLevel
    ds = projection()
    if not explicit:
        del ds.WindowCenter, ds.WindowWidth
    manual = WindowLevel(64, 128)
    result = DicomLoader().load_dataset(ds, manual, False)
    assert result.window == manual
    assert result.source_window == (WindowLevel(2048, 4096) if explicit else WindowLevel(2047.5, 4095))


def test_projection_does_not_use_quantitative_range_controls():
    from isotome_core.model.display_mapping import capabilities
    meta = DicomLoader().load_dataset(projection(), None, False).pixel_value_meta
    result = capabilities(modality="DX", value_meta=meta, supplemental=False, hu_analysis=False, volume=False)
    assert (result.kind, result.domain, result.custom_range, result.presets) == ("window", "presentation", False, False)
    from isotome_core.display_mapping import map_display
    from isotome_core.model.display_mapping import DisplayMappingIntent
    values = np.array([[0., 99., 110.]])
    gray = np.array([[17, 19, 31]], dtype=np.uint8)
    old_range = DisplayMappingIntent(mode="custom", lower=0., upper=100., unit="a.u.")
    np.testing.assert_array_equal(map_display(gray, values, meta, intent=old_range), gray)


def projection():
    ds = still(uid.DigitalXRayImageStorageForPresentation, "DX")
    ds.Rows, ds.Columns = 2, 4
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 12, 11
    ds.PixelData = np.tile([0, 1365, 2730, 4095], (2, 1)).astype("<u2").tobytes()
    ds.WindowCenter, ds.WindowWidth = 2048, 4096
    ds.PresentationIntentType = "FOR PRESENTATION"
    ds.RescaleSlope, ds.RescaleIntercept, ds.RescaleType = 1, 0, "US"
    return ds


@pytest.mark.parametrize("sop,modality", [
    (uid.ComputedRadiographyImageStorage, "CR"),
    (uid.DigitalXRayImageStorageForPresentation, "DX"),
    (uid.UltrasoundImageStorage, "US"),
    (uid.SecondaryCaptureImageStorage, "CT"),
    (uid.XRayAngiographicImageStorage, "XA"),
    (uid.XRayRadiofluoroscopicImageStorage, "RF"),
])
def test_no_voi_preserves_native_gray_range_instead_of_ct_window(sop, modality):
    ds = still(sop, modality)
    pixels = np.arange(ds.Columns * ds.Rows, dtype="u1").reshape(ds.Rows, ds.Columns)
    ds.PixelData = pixels.tobytes()
    result = DicomLoader().load_dataset(ds, None, False)
    np.testing.assert_array_equal(result.image, pixels)
    assert (result.window.center, result.window.width) == (127.5, 255)


def test_no_voi_signed_rescale_and_padding():
    ds = projection()
    del ds.WindowCenter, ds.WindowWidth
    ds.PixelRepresentation = 1
    ds.PixelPaddingValue = -2048
    ds.RescaleSlope, ds.RescaleIntercept = 2, 50
    ds.PixelData = np.tile([-2048, -250, 0, 250], (2, 1)).astype("<i2").tobytes()
    result = DicomLoader().load_dataset(ds, None, False)
    assert (result.window.center, result.window.width) == (50, 1000)
    np.testing.assert_array_equal(result.image[0], [0, 0, 127, 255])


def test_no_voi_preserves_brightness_across_12_bit_cine_frames():
    ds = projection()
    del ds.WindowCenter, ds.WindowWidth
    ds.SOPClassUID, ds.Modality = uid.XRayAngiographicImageStorage, "XA"
    ds.NumberOfFrames = 2
    ds.RescaleSlope, ds.RescaleIntercept = 2, 50
    for raw, gray in [(0, 0), (1365, 85), (4095, 255)]:
        frame = np.full((2, 4), 2 * raw + 50, dtype="f4")
        result = DicomLoader().load_dataset(ds, None, False, modality_pixels=frame)
        assert (result.window.center, result.window.width) == (4145, 8190)
        assert int(result.image[0, 0]) == gray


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


@pytest.mark.parametrize("description", [None, "", "  ", "Sensitive free text"])
def test_deidentified_projection_retains_aspect_without_granting_calibration(tmp_path, description):
    from pydicom import dcmread
    from isotome_core.dicom_anonymizer import Anonymizer

    ds = projection()
    ds.PixelSpacing = [0.4, 0.2]
    ds.PixelSpacingCalibrationType = "FIDUCIAL"
    if description is not None:
        ds.PixelSpacingCalibrationDescription = description
    path = tmp_path / "export.dcm"
    Anonymizer().apply(ds).save_as(path, enforce_file_format=True)
    exported = dcmread(path)
    assert b"Sensitive" not in path.read_bytes()
    assert not image_facts(exported).calibrated
    assert image_facts(exported).pixel_aspect == 2
    assert "PixelSpacingCalibrationDescription" not in exported
    assert "PixelSpacingCalibrationType" not in exported


@pytest.mark.parametrize("placeholder", ["ANONYMIZED", " Anonymized "])
def test_legacy_redaction_placeholder_is_not_a_reference_plane(placeholder):
    ds = projection()
    ds.PixelSpacing = [0.4, 0.2]
    ds.PixelSpacingCalibrationType = "GEOMETRY"
    ds.PixelSpacingCalibrationDescription = placeholder
    assert not image_facts(ds).calibrated
    assert not image_facts(ds).calibration_description
