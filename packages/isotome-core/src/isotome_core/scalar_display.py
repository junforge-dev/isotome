"""Display-only scalar interpolation. Quantitative arrays are never modified."""
from dataclasses import dataclass
import numpy as np
from isotome_core.model import WindowLevel
from isotome_core.dicom_loader import DicomLoader, display_rows
from isotome_core.color_maps import apply_color_map


@dataclass(frozen=True, slots=True)
class ScalarDisplayFrame:
    pixels: np.ndarray
    window: WindowLevel
    inverted: bool = False
    color_map: str = 'grayscale'
    encoded: np.ndarray | None = None
    minimum: float = 0.
    span: float = 1.
    voi_lut_function: str = 'LINEAR_EXACT'


def pack_scalar(pixels):
    """24-bit normalized RGB plus validity alpha; decode before interpolating.

    At a 65536 HU range quantization is under .004 HU. This is a display texture,
    never a replacement for measurement samples. Nearest texture filtering is
    required because carrying between packed bytes is not linear.
    """
    # Get the global range once. Masked selection over a whole 4K frame
    # would otherwise allocate two extra copies on the GUI thread.
    lower, upper = float("inf"), -float("inf")
    for rows in display_rows(pixels):
        block = pixels[rows]
        finite = np.isfinite(block)
        if not finite.all():
            block = block[finite]
        if block.size:
            lower = min(lower, float(block.min()))
            upper = max(upper, float(block.max()))
    if lower > upper:
        lower = upper = 0.
    span = max(upper-lower, 1e-20)
    rgba = np.empty((*pixels.shape, 4), dtype=np.uint8)
    for rows in display_rows(pixels):
        block, out = pixels[rows], rgba[rows]
        finite = np.isfinite(block)
        scaled = np.asarray(np.subtract(block, lower, dtype=np.float64))
        scaled[~finite] = 0.
        scaled /= span
        np.clip(scaled, 0., 1., out=scaled)
        scaled *= 16777215
        np.rint(scaled, out=scaled)
        codes = scaled.astype(np.uint32)
        out[..., 0] = codes >> 16
        out[..., 1] = codes >> 8
        out[..., 2] = codes
        out[..., 3] = finite * np.uint8(255)
    return rgba, lower, span


def unpack_scalar(rgba, lower, span):
    codes = rgba[...,0].astype(np.uint32)*65536+rgba[...,1].astype(np.uint32)*256+rgba[...,2]
    return np.where(rgba[...,3] > 0, lower+codes.astype(np.float64)*(span/16777215),np.nan)


def _sample_axis(source, count):
    """Pixel-center grid with integer weights summing to 2 * count."""
    scale = 2 * count
    grid = (2 * np.arange(count, dtype=np.intp) + 1) * source - count
    np.clip(grid, 0, (source - 1) * scale, out=grid)
    left, remainder = np.divmod(grid, scale)
    right = np.minimum(left + 1, source - 1)
    weight = remainder.astype(np.float64)
    return left, right, scale - weight, weight


def resample_display(frame, width, height):
    """Pixel-center aligned bilinear sampling before VOI/LUT, in bounded strips."""
    pixels = frame.pixels
    rows, columns = pixels.shape
    binary = frame.voi_lut_function == "LINEAR" and frame.window.width <= 1
    if (columns, rows) == (width, height):
        gray = DicomLoader.apply_window(
            pixels, frame.window, frame.inverted, minimum_width=1e-9,
            voi_lut_function=frame.voi_lut_function)
        return apply_color_map(gray, frame.color_map)

    # Four rounded float32 products can turn a uniform patch into visible
    # noise at a narrow window. Accumulate unnormalised weights in float64,
    # then divide once. At up to 4096 x 4096 the common divisor uses at most
    # 27 bits, leaving room for a 24-bit source significand.
    x0, x1, left, right = _sample_axis(columns, width)
    y0, y1, top, bottom = _sample_axis(rows, height)
    scale = 4 * width * height
    # For binary windows and sources with more than 24 significant bits,
    # accumulate distances to the window center to retain tiny differences.
    recenter = (binary or pixels.dtype.itemsize > 4
                or (pixels.dtype.itemsize == 4 and pixels.dtype.kind in "iu"))
    window = WindowLevel(0., frame.window.width) if recenter else frame.window
    out = np.empty((height, width), dtype=np.uint8)

    def blend(a, b, ia, ib, up, down):
        horizontal = a * left
        horizontal += b * right
        result = horizontal[ia]
        result *= up
        result += horizontal[ib] * down
        return result

    # Reuse the horizontal pass across rows when enlarging. For thumbnails
    # gather just the two source rows per output line, even on strided planes.
    # Keep up to 24K output samples and twice as many input samples per strip.
    strip = min(64, max(1, (24 * 1024) // width))
    flat = pixels.reshape(-1) if pixels.flags.c_contiguous else None
    for start in range(0, height, strip):
        end = min(start + strip, height)
        up, down = top[start:end, None], bottom[start:end, None]
        first, stop = y0[start], y1[end - 1] + 1
        if stop - first <= 2 * (end - start):
            ia, ib = y0[start:end] - first, y1[start:end] - first
            rows_in = pixels[first:stop]
            a, b = rows_in[:, x0], rows_in[:, x1]
        else:
            lines = np.concatenate([y0[start:end], y1[start:end]])[:, None]
            ia = slice(None, end - start)
            ib = slice(end - start, None)
            if flat is not None:
                offsets = lines * columns
                a, b = flat[offsets + x0], flat[offsets + x1]
            else:
                a, b = pixels[lines, x0], pixels[lines, x1]
        if recenter:
            a = np.subtract(a, frame.window.center, dtype=np.float64)
            b = np.subtract(b, frame.window.center, dtype=np.float64)
        coverage = None
        valid_a, valid_b = np.isfinite(a), np.isfinite(b)
        if not (valid_a.all() and valid_b.all()):
            coverage = blend(valid_a, valid_b, ia, ib, up, down)
            coverage[coverage < scale * .99999] = np.nan
            a[~valid_a] = 0
            b[~valid_b] = 0
        values = blend(a, b, ia, ib, up, down)
        values /= scale if coverage is None else coverage
        out[start:end] = DicomLoader.apply_window(
            values, window, frame.inverted, minimum_width=1e-9,
            voi_lut_function=frame.voi_lut_function)
    return apply_color_map(out, frame.color_map)
