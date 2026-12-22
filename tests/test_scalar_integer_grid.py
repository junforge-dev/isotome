"""Display packing must not change an integer plateau with the rest of the field."""
import numpy as np
import pytest

from isotome_core.scalar_display import pack_scalar, unpack_scalar


@pytest.mark.parametrize("highest", [3521, 3522, 3523, 4095, 8191, 32767, 64511, 65535])
def test_integral_window_survives_unrelated_extreme_value(highest):
    samples = np.array([-1024, *range(-128, 256), highest, np.nan], dtype="f4")[None, :]
    samples.flags.writeable = False
    rgba, lower, span = pack_scalar(samples, integer_grid=True)
    restored = unpack_scalar(rgba, lower, span)
    np.testing.assert_array_equal(restored, samples)
    assert rgba.flags.c_contiguous and not rgba[0, -1].any()


@pytest.mark.parametrize("dtype", ["int16", "uint16", "float32", "float64"])
def test_all_sixteen_bit_codes_round_trip(dtype):
    start = -32768 if dtype == "int16" else 0
    samples = np.arange(start, start + 65536, dtype=dtype).reshape(256, 256)
    rgba, lower, span = pack_scalar(samples, integer_grid=True)
    np.testing.assert_array_equal(unpack_scalar(rgba, lower, span), samples)


def test_fractional_samples_are_not_snapped_to_integer_boundaries():
    centers = np.arange(-128., 256.)
    samples = np.concatenate(([-1024., 3522., np.nan], centers - .0002, centers, centers + .0002))
    values = samples.astype("f4")[None, :]
    rgba, lower, span = pack_scalar(values, integer_grid=True)
    decoded = unpack_scalar(rgba, lower, span)
    assert np.isnan(decoded[0, 2])
    # Check both presentation directions. At an exact integer the rounding
    # decision for one direction cannot be inferred from the opposite one.
    np.testing.assert_array_equal(np.floor(decoded), np.floor(values))
    np.testing.assert_array_equal(np.floor(-decoded), np.floor(-values))
    np.testing.assert_allclose(decoded, values, rtol=0, atol=1 / 2048)


@pytest.mark.parametrize("values", [[np.nan, np.inf], [-17.25], [-.0001, .0002], [-1e12, 1e12]])
def test_constant_small_and_unbounded_signals_retain_relative_precision(values):
    pixels = np.asarray([values], dtype="f4")
    previous, minimum, span = pack_scalar(pixels)
    candidate, lower, code_span = pack_scalar(pixels, integer_grid=True)
    assert lower == minimum and code_span == span
    np.testing.assert_array_equal(previous, candidate)


@pytest.mark.parametrize("low, high", [(0, 255), (-1024, 3522), (-65536, 65535), (-1.25, 255.5)])
def test_strided_mixed_values_across_row_blocks(low, high):
    # The non-integer values first appear in the last strip. Check that all
    # strips used the same grid and that padding was excluded from its range.
    pixels = np.full((513, 689), 112, dtype="f4").T[::-1, ::-1]
    pixels[0, :4] = [low, high, np.inf, -np.inf]
    pixels[1, 1] = np.nan
    pixels[-1, -4:] = [111.99997, 112, 112.00003, 112.25]
    pixels.flags.writeable = False
    rgba, lower, span = pack_scalar(pixels, integer_grid=True)
    assert rgba.flags.c_contiguous
    valid = np.isfinite(pixels)
    np.testing.assert_array_equal(rgba[..., 3], valid.astype("u1") * 255)
    restored = unpack_scalar(rgba, lower, span)
    assert np.isnan(restored[~valid]).all()
    np.testing.assert_array_equal(np.floor(restored[valid]), np.floor(pixels[valid]))
    np.testing.assert_array_equal(np.ceil(restored[valid]), np.ceil(pixels[valid]))
    assert np.max(np.abs(restored[valid] - pixels[valid])) <= span / 16777215


@pytest.mark.parametrize("dtype", ["f4", ">f8"])
def test_sparse_fractions_do_not_gather_integral_pixels(dtype, monkeypatch):
    # A resampled border in the last strip must not turn every interior
    # pixel into a candidate for boundary correction.
    samples = np.full((519, 1024), 112, dtype=dtype)[::-1, ::-1]
    samples[0, :3] = [-1024, 3522, np.nan]
    samples[-1, :3] = [111.9998, 112.0002, 112.25]
    samples.flags.writeable = False
    counts = []
    find = np.flatnonzero

    def record(mask):
        indices = find(mask)
        counts.append(indices.size)
        return indices

    with monkeypatch.context() as patch:
        patch.setattr(np, "flatnonzero", record)
        rgba, lower, span = pack_scalar(samples, integer_grid=True)

    assert sum(counts) <= 3
    decoded = unpack_scalar(rgba, lower, span)
    np.testing.assert_array_equal(np.floor(decoded), np.floor(samples))
    np.testing.assert_array_equal(np.ceil(decoded), np.ceil(samples))
    np.testing.assert_allclose(decoded, samples, rtol=0, atol=span / 16777215)
