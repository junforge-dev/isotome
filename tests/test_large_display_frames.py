"""Fast paths for large frames must preserve arbitrary precision VOI and alpha."""
import tracemalloc

import numpy as np
import pytest

from isotome_core.dicom_loader import DicomLoader
from isotome_core.model import WindowLevel
from isotome_core.scalar_display import pack_scalar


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


@pytest.mark.parametrize("mode", ["window", "texture"])
def test_large_frame_temporary_memory_does_not_scale_like_float64_copies(mode):
    samples = np.arange(1536 * 2048, dtype="f4").reshape(1536, 2048)
    samples[20, 0] = np.nan
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        if mode == "texture":
            result = pack_scalar(samples)[0]
        else:
            result = DicomLoader.apply_window(samples, WindowLevel(1200., 2400.), False)
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        if not tracing:
            tracemalloc.stop()
    assert peak < result.nbytes + 12 * 1024**2, (mode, peak, result.nbytes)
    assert samples[0, 1] == 1. and np.isnan(samples[20, 0])
