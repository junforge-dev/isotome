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
