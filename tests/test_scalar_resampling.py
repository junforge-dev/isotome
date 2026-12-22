"""Check software display interpolation against rational and full-plane references."""
import tracemalloc

import numpy as np
import pytest

from isotome_core.color_maps import apply_color_map
from isotome_core.dicom_loader import DicomLoader
from isotome_core.model import WindowLevel
from isotome_core.scalar_display import ScalarDisplayFrame, resample_display


@pytest.mark.parametrize("function,level,center,width,expected", [
    ("LINEAR", 112., 128., 256., 112),
    ("LINEAR", 30000., 30000.5, 1.001, 127),
    ("LINEAR_EXACT", 19.75, 19.75, .00001, 127),
    ("SIGMOID", 1000., 1000., .00001, 127),
])
@pytest.mark.parametrize("inverted", [False, True])
def test_uniform_neighbourhood_keeps_its_level_when_scaled(function, level, center, width, expected, inverted):
    # A constant field must have the same value at every point, including
    # image edges. For the midpoint of a continuous VOI both polarities are 127.
    if inverted and expected == 112:
        expected = 143
    plane = np.full((20, 20), level, np.float32)
    frame = ScalarDisplayFrame(plane, WindowLevel(center, width), inverted, voi_lut_function=function)
    np.testing.assert_array_equal(resample_display(frame, 129, 91), expected)
    # A check for globally constant images cannot handle a flat region in a
    # real image, a rotated view or padding outside the visible neighbourhood.
    plane[:3, :3] = np.nan
    plane[-3:, -3:] = level - 1
    for pixels in (plane, plane.T, plane.astype("f8")):
        pixels.flags.writeable = False
        frame = ScalarDisplayFrame(pixels, WindowLevel(center, width), inverted, voi_lut_function=function)
        np.testing.assert_array_equal(resample_display(frame, 129, 91)[21:70, 25:104], expected)


@pytest.mark.parametrize("inverted", [False, True])
def test_scaled_ramp_matches_exact_rational_intensities(inverted):
    from fractions import Fraction

    # A linear ramp has a closed-form value at any destination pixel center.
    # LINEAR C=128 W=256 maps each value in this range to itself before truncation.
    h, w = 9, 11
    pixels = np.fromfunction(lambda y, x: 11 + 9 * x + 15 * y, (h, w), dtype=np.float32)
    frame = ScalarDisplayFrame(pixels, WindowLevel(128, 256), inverted, voi_lut_function="LINEAR")
    for width, height in ((33, 45), (21, 65), (5, 3)):
        def coordinate(i, native, target):
            q = Fraction((2 * i + 1) * native - target, 2 * target)
            return max(0, min(native - 1, q))

        def expected(x, y):
            q = 11 + 9 * coordinate(x, w, width) + 15 * coordinate(y, h, height)
            return int(255 - q if inverted else q)

        truth = [[expected(x, y) for x in range(width)] for y in range(height)]
        np.testing.assert_array_equal(resample_display(frame, width, height), truth)


@pytest.mark.parametrize("function,level", [("SIGMOID", 10000000.01), ("LINEAR_EXACT", 1300000 + 1 / 3)])
def test_double_precision_flat_patch_retains_the_window_midpoint(function, level):
    pixels = np.full((6, 8), level, np.float64)
    pixels[0, 0] = 0.
    frame = ScalarDisplayFrame(pixels, WindowLevel(level, 1e-7), voi_lut_function=function)
    image = resample_display(frame, 371, 269)
    np.testing.assert_array_equal(image[100:, 100:], 127)


def test_padding_below_the_coverage_cutoff_does_not_darken_valid_samples():
    pixels = np.array([[112., 112.], [112., np.nan]], dtype=np.float32)
    pixels.flags.writeable = False
    frame = ScalarDisplayFrame(pixels, WindowLevel(128, 256), voi_lut_function="LINEAR")
    image = resample_display(frame, 401, 401)
    # The missing corner contributes (1/802)^2 here, below 1e-5. At the
    # adjacent diagonal sample it contributes (5/802)^2, above 1e-5.
    assert image[100, 100] == 112
    assert image[101, 101] == 0
    np.testing.assert_array_equal(frame.pixels, [[112., 112.], [112., np.nan]])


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
    # Pixel centers are rational. Round the four areas to exact integral
    # numerators before combining the samples, independently of the renderer.
    dx, dy = x - left, y - top
    denominator = 4 * width * height
    binary = frame.voi_lut_function == 'LINEAR' and frame.window.width <= 1
    values = np.zeros((height, width), dtype=np.longdouble)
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
        area = np.rint(weight * denominator).astype(np.longdouble)
        values += np.where(valid, samples, 0) * area
        coverage += valid * area
    coverage[coverage < denominator * .99999] = np.nan
    values = (values / coverage).astype(np.float64)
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
