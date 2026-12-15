"""Compare with full-population percentiles, including adversarial raster periods."""
import numpy as np
import pytest

from isotome_core.mr import automatic_mr_window


def assert_matches_full_input(values):
    original = values.copy()
    actual = automatic_mr_window(values)
    finite = values[np.isfinite(values)].astype(np.float64)
    low, high = np.percentile(finite, [1, 99])
    if high <= low:
        low, high = finite.min(), finite.max()
    assert actual.width == pytest.approx(max(.001, high - low))
    assert actual.center == pytest.approx((low + high) / 2, abs=1e-9)
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize('size', [512, 640, 1024])
@pytest.mark.parametrize('gradient', [False, True])
def test_periodic_mr_is_independent_of_row_and_column_order(size, gradient):
    y, x = np.ogrid[:size, :size]
    pixels = (100 + 900 * (x % 2) + (y % 101) * gradient).astype(np.float32)
    assert automatic_mr_window(pixels).width == (997 if gradient else 900)
    assert_matches_full_input(pixels)
    assert_matches_full_input(pixels.T)
    assert_matches_full_input(np.repeat(pixels[None], 3, axis=0)[:, :, ::-1])


def test_mr_percentiles_ignore_nonfinite_samples_across_chunks():
    data = np.random.default_rng(1).normal(size=(5, 513, 512)).astype(np.float32)
    data[1] = np.nan
    data[[0, 2, 4], :, 0] = np.inf
    assert_matches_full_input(data)
    assert_matches_full_input(data.transpose(2, 1, 0))
    data[:] = np.nan
    data[1, 4, 1] = 0
    data[-1, 2, 7] = 2
    assert_matches_full_input(data)


def test_mr_degenerate_percentiles_retain_the_finite_extrema():
    data = np.zeros(1200000, dtype=np.float32)
    data[[3, -1]] = [-2, 11]
    assert_matches_full_input(data)
    assert_matches_full_input(np.array([-np.finfo(np.float32).max, np.finfo(np.float32).max]))
    assert_matches_full_input(np.array([np.finfo(np.float32).max] * 8))
    for values in ([], [np.nan, np.inf, -np.inf]):
        window = automatic_mr_window(np.array(values))
        assert (window.width, window.center) == (1, .5)


@pytest.mark.parametrize("widths,expected", [
    ([40, 280, 446, 352, 38], 2),
    ([40, 280, 446, 38], 2),
    ([40, 280, 0, 38], 1),
    ([40, 0, 0, 460, 38], 3),
    ([0, 0, 0, 38], 3),
    ([40, 0, 0, 0], 0),
    ([0, 0, 0], None),
])
def test_mr_volume_uses_the_valid_source_window_closest_to_the_centre(tmp_path, widths, expected):
    from isotome_core.dicom_scanner import _read_instance
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

    from isotome_core.model import WindowLevel
    from isotome_core.volume_manager import _read_volume_frames

    study, series = generate_uid(), generate_uid()
    instances = []
    values = np.arange(len(widths) * 64, dtype="<i2").reshape(-1, 8, 8)
    for i, width in enumerate(widths):
        path = tmp_path / f"slice{i}.dcm"
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        image = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
        image.SOPInstanceUID, image.SOPClassUID = generate_uid(), MRImageStorage
        image.StudyInstanceUID, image.SeriesInstanceUID = study, series
        image.Modality = "MR"
        image.PhotometricInterpretation, image.SamplesPerPixel = "MONOCHROME2", 1
        image.BitsAllocated, image.BitsStored, image.HighBit = 16, 16, 15
        image.Rows, image.Columns, image.PixelRepresentation = 8, 8, 1
        image.WindowWidth, image.WindowCenter = width, 60 + i
        image.VOILUTFunction = "SIGMOID" if i == expected else "LINEAR"
        image.PixelData = values[i].tobytes()
        image.save_as(path, enforce_file_format=True)
        instances.append(_read_instance(path))
    frames = _read_volume_frames(tuple(instances), "MR", "")
    np.testing.assert_array_equal(frames.pixels, values)
    if expected is None:
        assert frames.window == automatic_mr_window(values)
        assert frames.representative_meta.voi_lut_function == "LINEAR_EXACT"
    else:
        assert frames.window == WindowLevel(60 + expected, widths[expected])
        assert frames.representative_meta.voi_lut_function == "SIGMOID"
        assert frames.representative_meta.continuous_width_limit == widths[expected]
