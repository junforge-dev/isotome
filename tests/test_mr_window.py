"""Compare with full-population percentiles, including adversarial raster periods."""
import numpy as np
import pytest

from isotome_core.mr import automatic_mr_window


def test_large_mr_stops_between_blocks_if_its_view_no_longer_exists():
    from unittest.mock import Mock
    from isotome_core.mr import mr_volume_windows
    from isotome_core.render_cancellation import render_cancellation

    event = Mock()
    event.is_set.side_effect = [False, True]
    with render_cancellation(event), pytest.raises(InterruptedError):
        mr_volume_windows(np.broadcast_to(np.float32(42), (12, 512, 512)))
    assert event.is_set.call_count == 2


@pytest.mark.parametrize("distribution", ["bits", "signed", "all-missing", "constant", "boundaries"])
def test_large_float_window_uses_bounded_ranks_and_exact_finite_values(distribution, monkeypatch):
    from isotome_core import mr
    from isotome_core.model import WindowLevel

    # Independent sorted population, including both signs, subnormals, NaNs,
    # adjacent values spanning different high words and the exact zero boundary.
    rng = np.random.default_rng(1009)
    bits = rng.integers(0, 2**32, (17, 255, 257), dtype=np.uint32)
    if distribution == "boundaries":
        bits[:] = 0x7fc00000
        base = np.arange(100, dtype=np.uint32) * 65536
        bits.flat[:100] = base | np.uint32(0x3f000000)
        bits.flat[0], bits.flat[99] = 0xff7fffff, 0x7f7fffff
    elif distribution == "constant":
        bits[:] = 0x80000001
    elif distribution == "all-missing":
        bits[:] |= np.uint32(0x7f800000)
    elif distribution == "signed":
        bits[:] |= np.uint32(0x80000000)
        bits[0, 0, :4] = [0, 0x80000000, 0x80000001, 1]
    pixels = bits.view(np.float32).transpose(1, 0, 2)[::-1, :, ::-1]
    pixels.flags.writeable = False
    valid = np.sort(pixels[np.isfinite(pixels)].astype(np.float64))
    monkeypatch.setattr(mr, "_finite_tails", lambda *_: pytest.fail("volume-sized partition tails"))
    auto, maximum = mr.mr_volume_windows(pixels)
    assert mr.automatic_mr_window(pixels) == auto
    if not valid.size:
        assert auto == maximum == WindowLevel(.5, 1)
        return
    def expected(low, high):
        return WindowLevel((low+high)/2, max(.001, high-low))
    i, rest = divmod(valid.size-1, 100)
    lo = valid[i] + (rest/100)*(valid[i+1]-valid[i])
    hi = valid[-i-1] + (rest/100)*(valid[-i-2]-valid[-i-1])
    assert maximum == expected(valid[0], valid[-1])
    assert auto == (expected(lo, hi) if hi > lo else maximum)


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


@pytest.mark.parametrize("mode", ["real", "integral", "sparse", "missing", "negative", "constant"])
def test_volume_presets_share_exact_signal_statistics(mode):
    from isotome_core.mr import mr_volume_windows

    rng = np.random.default_rng(7180)
    data = rng.integers(-32768, 65536, size=(17, 251, 263)).astype('f4')
    data[2, 6, :3] = [np.inf, -np.inf, np.nan]
    if mode == "real":
        data *= .0023
    elif mode == "sparse":
        data.fill(0)
        data.flat[0], data.flat[-1] = -1.5, 2000
    elif mode == "missing":
        data.fill(np.nan)
    elif mode == "negative":
        data -= 65537
    elif mode == "constant":
        data.fill(-3)
    pixels = data[::-1, :, ::-1].transpose(1, 2, 0)
    pixels.flags.writeable = False
    automatic, maximum = mr_volume_windows(pixels)
    assert automatic == automatic_mr_window(pixels)
    finite = data[np.isfinite(data)].astype('f8')
    if not len(finite):
        assert automatic == maximum
        assert (automatic.center, automatic.width) == (.5, 1)
        return
    lo, hi = np.percentile(finite, [1, 99])
    if hi <= lo:
        lo, hi = finite.min(), finite.max()
    for actual, a, b in ((automatic, lo, hi), (maximum, finite.min(), finite.max())):
        assert actual.center == pytest.approx((a+b)/2, abs=1e-7)
        assert actual.width == pytest.approx(max(.001, b-a), abs=1e-7)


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
        assert frames.mr_windows == (frames.window, WindowLevel(95.5, 191))
        assert frames.representative_meta.voi_lut_function == "LINEAR_EXACT"
    else:
        assert frames.window == WindowLevel(60 + expected, widths[expected])
        assert frames.mr_windows is None
        assert frames.representative_meta.voi_lut_function == "SIGMOID"
        assert frames.representative_meta.continuous_width_limit == widths[expected]
