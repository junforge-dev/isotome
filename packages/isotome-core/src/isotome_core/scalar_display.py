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


def resample_display(frame, width, height):
    """Pixel-center aligned bilinear sampling before VOI/LUT, in bounded strips."""
    pixels = frame.pixels
    rows, columns = pixels.shape
    binary = frame.voi_lut_function == "LINEAR" and frame.window.width <= 1
    native = type(pixels) is np.ndarray and pixels.dtype == np.float32
    if native and not binary and (columns, rows) == (width, height):
        gray = DicomLoader.apply_window(
            pixels, frame.window, frame.inverted, minimum_width=1e-9,
            voi_lut_function=frame.voi_lut_function)
        return apply_color_map(gray, frame.color_map)
    x = np.clip((np.arange(width)+.5)*columns/width-.5,0,columns-1)
    y = np.clip((np.arange(height)+.5)*rows/height-.5,0,rows-1)
    x0, y0 = x.astype(np.intp), y.astype(np.intp)
    x1, y1 = np.minimum(x0+1,columns-1), np.minimum(y0+1,rows-1)
    wx, wy = (x-x0).astype(np.float32), (y-y0).astype(np.float32)
    wx_left = 1 - wx
    # One linear gather is substantially cheaper than a pair of broadcast
    # indices on a native plane. Never flatten a strided view by copying it.
    flat = None
    if native and pixels.flags.c_contiguous:
        flat = pixels.reshape(-1)
    # All four finite weights sum to one within float32 error, well above
    # the coverage threshold. Don't scan a large source for a small thumbnail.
    full_coverage = (flat is not None and not binary and pixels.size <= 4 * width * height
                     and all(np.isfinite(pixels[block]).all() for block in display_rows(pixels)))
    out = np.empty((height,width),dtype=np.uint8)
    # Interpolate signed distance to the threshold so a flat patch exactly
    # on it cannot flip between black and white due to weight rounding.
    window = WindowLevel(0.5, 1.0) if binary else frame.window
    for start in range(0,height,64):
        end = min(start+64,height)
        a, b = y0[start:end,None], y1[start:end,None]
        wy_chunk = wy[start:end,None]
        values = np.zeros((end-start,width),dtype=np.float64 if binary else np.float32)
        coverage = None if full_coverage else np.zeros_like(values)
        # Materialize one neighbour at a time. Keep the original products
        # and addition order, including for narrow windows near a threshold.
        wy_top = 1 - wy_chunk
        for iy, ix, dy, dx in ((a, x0, wy_top, wx_left), (a, x1, wy_top, wx),
                               (b, x0, wy_chunk, wx_left), (b, x1, wy_chunk, wx)):
            sample = flat[iy * columns + ix] if flat is not None else pixels[iy, ix]
            weight = dy * dx
            if coverage is None:
                # Advanced indexing produced a private float32 buffer.
                sample *= weight
                values += sample
                continue
            valid = np.isfinite(sample)
            if binary:
                sample = sample.astype(np.float64) - (frame.window.center - 0.5)
            if flat is not None and valid.all():
                values += sample * weight
                coverage += weight
            else:
                values += np.where(valid, sample, 0) * weight
                coverage += valid * weight
        if coverage is not None:
            values[coverage < .99999] = np.nan
        out[start:end] = DicomLoader.apply_window(
            values, window, frame.inverted, minimum_width=1e-9,
            voi_lut_function=frame.voi_lut_function)
    return apply_color_map(out,frame.color_map)
