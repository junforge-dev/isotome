"""Source color is presentation data, never a scalar measurement domain."""
import numpy as np
from pydicom.pixels import apply_color_lut

from isotome_core.ordinary_frames import supported_color_layout


def is_color(dataset):
    return (int(getattr(dataset, "SamplesPerPixel", 1)) > 1
            or str(getattr(dataset, "PhotometricInterpretation", "")).strip().upper() == "PALETTE COLOR")


def color_pixels(pixels, dataset, *, output_bits=8):
    """Normalize decoded RGB or a palette once, without applying an ICC profile.

    Clients doing a subsequent color transform can keep 16 bits per component
    until after that transform. The default remains an 8-bit array.
    """
    if output_bits not in (8, 16):
        raise ValueError("Color output must be 8 or 16 bits per component")
    if not supported_color_layout(dataset):
        from isotome_core.messages import message
        raise ValueError(message("viewer.colorEncodingUnsupported"))
    palette = str(dataset.PhotometricInterpretation).strip().upper() == "PALETTE COLOR"
    rgb = apply_color_lut(pixels, dataset) if palette else np.asarray(pixels)
    if rgb.ndim != 3 or rgb.shape[-1] not in (3, 4):
        raise ValueError("Invalid color frame layout")
    maximum = np.iinfo(rgb.dtype).max if palette else 2 ** int(dataset.BitsStored) - 1
    dtype, limit = (np.uint8, 255) if output_bits == 8 else (np.uint16, 65535)
    if rgb.dtype != dtype or maximum != limit:
        rgb = np.rint(np.clip(rgb.astype(np.float64) * (limit / maximum), 0, limit)).astype(dtype)
    return np.ascontiguousarray(rgb)
