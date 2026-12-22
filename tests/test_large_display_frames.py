"""Fast paths for large frames must preserve arbitrary precision VOI and alpha."""
import tracemalloc

import numpy as np
import pytest

from isotome_core.dicom_loader import DicomLoader
from isotome_core.model import WindowLevel
from isotome_core.scalar_display import pack_scalar


@pytest.mark.parametrize("slope,intercept", [
    (1., -1024.), (1., .123456789), (.75, 0.), (-1., 4000.),
    (.10000001, -10.1), (-.2, 6553.3), (.0000079, -.17264007),
])
@pytest.mark.parametrize("dtype", ["<i2", ">u2"])
def test_rescale_preserves_double_rounding_and_stored_padding(dtype, slope, intercept):
    from pydicom.dataset import Dataset

    ds = Dataset()
    ds.Modality = "CT"
    ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
    ds.PixelPaddingValue, ds.PixelPaddingRangeLimit = 11, 9
    # Every 16-bit code, noncontiguous and read-only. Exercise strip boundaries.
    source = np.arange(4 * 65536).astype(dtype).reshape(512, 512)[::-1, ::-1]
    source.flags.writeable = False
    reference = source.astype("f8") * slope
    reference += intercept
    reference[(9 <= source) & (source <= 11)] = np.nan
    result = DicomLoader.rescale_pixels(source, ds)
    assert result.flags.c_contiguous and result.dtype == np.float32
    np.testing.assert_array_equal(result, reference.astype("f4"))
    np.testing.assert_array_equal(source[::-1, ::-1].ravel(), np.arange(source.size).astype(dtype))


@pytest.mark.parametrize("modality", ["CT", "MR", "PT"])
def test_bounded_rescale_avoids_rescanning_16_bit_values(modality, monkeypatch):
    from pydicom.dataset import Dataset

    ds = Dataset()
    ds.Modality = modality
    ds.RescaleSlope, ds.RescaleIntercept = -.25, 1000.
    ds.PixelPaddingValue = 65535
    if modality == "PT":
        ds.RealWorldValueMappingSequence = [Dataset()]
    source = np.arange(65536, dtype=">u2").reshape(256, 256)[::-1]
    expected = (source.astype("f8") * -.25 + 1000.).astype("f4")
    expected[source == 65535] = np.nan
    original = np.isfinite

    def check(values, *args, **kwargs):
        assert not isinstance(values, np.ndarray) or values.ndim < 2
        return original(values, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "isfinite", check)
        actual = DicomLoader.rescale_pixels(source, ds)
    np.testing.assert_array_equal(actual, expected)
    if modality == "PT":
        assert ds._isotome_pet_stored_range == (0., 65534.)


@pytest.mark.parametrize("modality", ["CT", "MR", "PT"])
def test_rescale_still_checks_unbounded_values_outside_padding(modality):
    from pydicom.dataset import Dataset

    ds = Dataset()
    ds.Modality = modality
    ds.RescaleSlope, ds.RescaleIntercept = 1e35, 0.
    raw = np.array([[1, 2], [3, 65535]], "u2")
    with pytest.raises(ValueError):
        DicomLoader.rescale_pixels(raw, ds)
    ds.PixelPaddingValue = 65535
    np.testing.assert_array_equal(DicomLoader.rescale_pixels(raw, ds),
                                  np.array([[1e35, 2e35], [3e35, np.nan]], "f4"))
    ds.RescaleSlope = 1.
    with pytest.raises(ValueError):
        DicomLoader.rescale_pixels(np.array([[0., np.inf]]), ds)


def test_scalar_display_accepts_a_single_sample():
    value = np.asarray(17.)
    rgba, origin, _ = pack_scalar(value)
    assert origin == 17.
    np.testing.assert_array_equal(rgba, [0, 0, 0, 255])
    gray = DicomLoader.apply_window(value, WindowLevel(128., 256.), False, voi_lut_function="LINEAR")
    np.testing.assert_array_equal(gray, [17])


def reference(array, center, width, function, inverted):
    values = array.astype(np.float64)
    data = values - center
    if function == "SIGMOID":
        exponent = np.clip((4 if inverted else -4) * data / width, -80, 80)
        codes = 255.0 / (1.0 + np.exp(exponent))
    elif function == "LINEAR" and width == 1:
        codes = np.where((data > -.5) ^ inverted, 255, 0)
    else:
        if function == "LINEAR":
            data += .5
            width -= 1
        offset = width / 2 - data if inverted else width / 2 + data
        codes = np.clip(offset, 0, width) * 255 / width
    return np.where(np.isfinite(values), codes, 0).astype(np.uint8)


@pytest.mark.parametrize("inverted", [True, False])
@pytest.mark.parametrize("function,center,width", [
    ("LINEAR", 32768., 65536.), ("LINEAR", -15., 1.),
    ("LINEAR_EXACT", .105, .0375), ("SIGMOID", 30., 214.),
])
def test_window_is_exact_on_readonly_strided_samples(function, center, width, inverted):
    rng = np.random.default_rng(215)
    a = rng.uniform(center - width, center + width, (625, 1057))
    a[::11, ::7], a[1::23, ::15] = np.nan, np.inf
    a[2::23, ::8] = -np.inf
    a[3, :6] = [center, center - .5, center - width / 2, center + width / 2, 0, .106]
    pixels = a[::-1, ::2]
    pixels.flags.writeable = False
    expected = reference(pixels, center, width, function, inverted)
    measured = DicomLoader.apply_window(pixels, WindowLevel(center, width), inverted,
                                       minimum_width=.001, voi_lut_function=function)
    assert measured.flags.c_contiguous and measured.dtype == np.uint8
    np.testing.assert_array_equal(measured, expected)


@pytest.mark.parametrize("mode", ["finite", "padding", "empty", "constant"])
def test_texture_packing_matches_integer_codes_and_validity(mode):
    a = np.random.default_rng(217).normal(size=(1081, 635)).astype("f4").T
    if mode == "padding":
        a[::5, ::4], a[::9, ::7] = np.inf, np.nan
    elif mode == "empty":
        a.fill(np.nan)
    elif mode == "constant":
        a.fill(-23.5)
    a.flags.writeable = False
    finite = np.isfinite(a)
    minimum = float(a[finite].min()) if finite.any() else 0.
    maximum = float(a[finite].max()) if finite.any() else 0.
    span = max(maximum - minimum, 1e-20)
    quantized = np.rint((np.where(finite, a, minimum).astype("f8") - minimum) / span * 16777215)
    rgba, origin, scale = pack_scalar(a)
    assert origin == minimum and scale == span and rgba.flags.c_contiguous
    assert rgba.dtype == np.uint8 and rgba.shape == (*a.shape, 4)
    codes = (rgba[..., 0].astype("u4") << 16) | (rgba[..., 1].astype("u4") << 8) | rgba[..., 2]
    np.testing.assert_array_equal(codes, quantized)
    np.testing.assert_array_equal(rgba[..., 3], finite.astype("u1") * 255)


@pytest.mark.parametrize("mode", ["window", "texture", "texture-grid", "rescale", "rescale-padded"])
def test_large_frame_temporary_memory_does_not_scale_like_float64_copies(mode):
    samples = np.arange(1536 * 2048, dtype="f4").reshape(1536, 2048)
    if mode == "texture-grid":
        samples %= 65536
        # Include one fractional sample, forcing the mixed path over mostly
        # integer coordinates. Its temporary indices must still be bounded.
        samples[-1, -1] = 111.9998
    samples[20, 0] = np.nan
    if mode.startswith("rescale"):
        from pydicom.dataset import Dataset
        ds = Dataset()
        ds.Modality = "CT"
        ds.RescaleSlope, ds.RescaleIntercept = (1., -1024.) if mode == "rescale" else (.10000001, -10.1)
        if mode == "rescale-padded":
            ds.PixelPaddingValue = 0
        stored = np.arange(samples.size, dtype=np.uint16).reshape(samples.shape)
        DicomLoader.rescale_pixels(stored[:1], ds)
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        if mode.startswith("texture"):
            result = pack_scalar(samples, integer_grid=mode == "texture-grid")[0]
        elif mode.startswith("rescale"):
            result = DicomLoader.rescale_pixels(stored, ds)
        else:
            result = DicomLoader.apply_window(samples, WindowLevel(1200., 2400.), False)
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        if not tracing:
            tracemalloc.stop()
    max_overhead_mib = 2.75 if mode.startswith("rescale") else 12
    assert peak < result.nbytes + max_overhead_mib * 1024**2, (mode, peak, result.nbytes)
    if mode.startswith("rescale"):
        assert stored[0, 1] == 1 and stored[0, 0] == 0
        assert np.isnan(result[0, 0]) == (mode == "rescale-padded")
    else:
        assert samples[0, 1] == 1. and np.isnan(samples[20, 0])
