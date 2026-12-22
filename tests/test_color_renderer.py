"""Expose decoded color at useful precision without depending on a UI toolkit."""
import numpy as np
import pydicom
from pydicom import uid

from isotome_core.color_image import color_pixels
from isotome_core.dicom_loader import DicomLoader


def rgb():
    ds = pydicom.Dataset()
    ds.SOPClassUID = uid.SecondaryCaptureImageStorage
    ds.SOPInstanceUID = uid.generate_uid()
    ds.Modality = "OT"
    ds.Rows, ds.Columns = 1, 2
    ds.PhotometricInterpretation = "RGB"
    ds.SamplesPerPixel = 3
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 12, 11
    ds.PlanarConfiguration = ds.PixelRepresentation = 0
    return ds, np.array([[[0, 1, 8], [1024, 2048, 4095]]], dtype=np.uint16)


def test_renderer_receives_decoded_components_before_reduction():
    ds, values = rgb()
    ds.ICCProfile = b"synthetic"
    frames = []

    def render(pixels, header):
        frames.append((header.ICCProfile, color_pixels(pixels, header, output_bits=16)))
        return np.full((1, 2, 3), 42, np.uint8)

    loader = DicomLoader(color_renderer=render)
    displayed = loader.load_dataset(ds, None, False, modality_pixels=values)
    assert displayed.modality_pixel is None and displayed.pixel_value_meta.quantification == "color"
    np.testing.assert_array_equal(displayed.image, 42)
    (profile, actual), = frames
    assert profile == b"synthetic" and actual.dtype == np.uint16
    np.testing.assert_array_equal(actual, np.rint(values.astype(float) * 65535 / 4095))
    raw = DicomLoader().load_dataset(ds, None, False, modality_pixels=values)
    np.testing.assert_array_equal(raw.image, np.rint(values.astype(float) * 255 / 4095))


def test_uint8_promotes_to_full_16_bit_range():
    ds, _ = rgb()
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit = 7
    values = np.array([[[0, 1, 2], [192, 254, 255]]], dtype=np.uint8)
    np.testing.assert_array_equal(color_pixels(values, ds, output_bits=16), values.astype(int) * 257)
