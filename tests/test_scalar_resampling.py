"""Preserve the quantitative interpolation and rounding used by software views."""
import tracemalloc

import numpy as np
import pytest

from isotome_core.color_maps import apply_color_map
from isotome_core.dicom_loader import DicomLoader
from isotome_core.model import WindowLevel
from isotome_core.scalar_display import ScalarDisplayFrame, resample_display


@pytest.mark.parametrize("function,center,width,palette", [
    ("LINEAR", 2048, 4096, "grayscale"),
    ("LINEAR_EXACT", -.5, .0001, "hotIron"),
    ("SIGMOID", 100, 80, "grayscale"),
])
def test_native_float_grid_windows_the_original_plane_without_gathering(monkeypatch, function, center, width, palette):
    samples = np.random.default_rng(921).normal(size=(257, 323)).astype("f4")
    samples[63, :3] = [np.nan, np.inf, -np.inf]
    samples.flags.writeable = False
    frame = ScalarDisplayFrame(samples, WindowLevel(center, width), True, palette, voi_lut_function=function)
    expected = reference(frame, 323, 257)
    original = DicomLoader.apply_window
    calls = []

    def observe(pixels, *args, **kwargs):
        calls.append(pixels is samples)
        return original(pixels, *args, **kwargs)

    monkeypatch.setattr(DicomLoader, "apply_window", staticmethod(observe))
    np.testing.assert_array_equal(resample_display(frame, 323, 257), expected)
    assert calls == [True]


@pytest.mark.parametrize("invalid", [None, 31, 64, 255, -1])
def test_interpolated_float_planes_cover_late_padding_and_exact_thresholds(invalid):
    samples = np.random.default_rng(930).integers(0, 4096, size=(385, 420)).astype("f4")
    if invalid is not None:
        samples[invalid, :100] = np.nan
    samples[85:190, 74:145] = 3.5
    samples.flags.writeable = False
    for function, width in (("LINEAR", 4096), ("LINEAR", 1), ("LINEAR_EXACT", .000001)):
        frame = ScalarDisplayFrame(samples, WindowLevel(4., width), voi_lut_function=function)
        for w, h in [(357, 365), (440, 601)]:
            np.testing.assert_array_equal(resample_display(frame, w, h), reference(frame, w, h))


def reference(frame, width, height):
    """Two-dimensional indexing with all four weights evaluated on the full grid."""
    pixels = frame.pixels
    rows, cols = pixels.shape
    x = np.clip((np.arange(width) + .5) * cols / width - .5, 0, cols - 1)
    y = np.clip((np.arange(height) + .5) * rows / height - .5, 0, rows - 1)[:, None]
    left, top = x.astype(int), y.astype(int)
    right, bottom = np.minimum(left + 1, cols - 1), np.minimum(top + 1, rows - 1)
    dx, dy = (x - left).astype('f4'), (y - top).astype('f4')
    binary = frame.voi_lut_function == 'LINEAR' and frame.window.width <= 1
    values = np.zeros((height, width), dtype='f8' if binary else 'f4')
    coverage = np.zeros_like(values)
    for samples, weight in (
        (pixels[top, left], (1 - dy) * (1 - dx)),
        (pixels[top, right], (1 - dy) * dx),
        (pixels[bottom, left], dy * (1 - dx)),
        (pixels[bottom, right], dy * dx),
    ):
        valid = np.isfinite(samples)
        if binary:
            samples = samples.astype('f8') - (frame.window.center - .5)
        values += np.where(valid, samples, 0) * weight
        coverage += valid * weight
    values[coverage < .99999] = np.nan
    window = WindowLevel(.5, 1.) if binary else frame.window
    gray = DicomLoader.apply_window(values, window, frame.inverted, minimum_width=1e-9,
                                    voi_lut_function=frame.voi_lut_function)
    return apply_color_map(gray, frame.color_map)


@pytest.mark.parametrize("mode", ["xa", "padding", "empty", "strided", "rotated", "double", "word", "row", "column", "point"])
@pytest.mark.parametrize("function, center, width, inverted, palette", [
    ("LINEAR", 2048., 4096., False, "grayscale"),
    ("LINEAR", 20.25, 1., True, "grayscale"),
    ("LINEAR_EXACT", 19.75, .00001, False, "hotIron"),
    ("SIGMOID", 28.5, 216., True, "grayscale"),
])
def test_resample_byte_exact_across_strip_boundaries(mode, function, center, width, inverted, palette):
    pixels = np.random.default_rng(3183).integers(0, 4096, (85, 73)).astype("f4")
    pixels[0, :5] = [0., 4095., -2.5e36, 2.5e36, -0.]
    pixels[12:31, 8:25] = 19.75
    if mode == "padding":
        pixels[::3, ::6], pixels[1::4, ::7], pixels[2::7, 3::5] = np.nan, np.inf, -np.inf
    elif mode == "empty":
        pixels.fill(np.nan)
    elif mode == "strided":
        pixels = pixels[::-1, ::2]
    elif mode == "rotated":
        pixels = np.rot90(pixels)
    elif mode == "double":
        pixels = pixels.astype("f8") + 1e-7
    elif mode == "word":
        pixels = np.clip(pixels, 0, 4095).astype(">u2")
    elif mode == "row":
        pixels = pixels[:1, :]
    elif mode == "column":
        pixels = pixels[:, :1].copy()
    elif mode == "point":
        pixels = pixels[12:13, 8:9]
    pixels.flags.writeable = False
    frame = ScalarDisplayFrame(pixels, WindowLevel(center, width), inverted, palette, voi_lut_function=function)
    for w, h in ((1, 1), (1, 65), (73, 85), (100, 129), (38, 17), (95, 1)):
        actual = resample_display(frame, w, h)
        assert actual.dtype == np.uint8 and actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, reference(frame, w, h))


@pytest.mark.parametrize("transpose", [False, True])
def test_resample_strip_memory_excludes_whole_plane_copies(transpose):
    samples = np.arange(1024**2, dtype="f4").reshape(1024, 1024)
    frame = ScalarDisplayFrame(samples.T if transpose else samples, WindowLevel(2048, 4096))
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        result = resample_display(frame, 1024, 157)
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        if not tracing:
            tracemalloc.stop()
    # A single 64-row strip is 256 KiB. Retaining four pairs of samples
    # and weights on top of the working buffers exceeds this allocation.
    assert peak < result.nbytes + 3 * 1024**2, peak
