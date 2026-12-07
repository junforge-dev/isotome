"""Display-only rasterization of a sampled segmentation plane."""
import numpy as np


def _interior(mask):
    padded = np.pad(mask, 1, constant_values=False)
    return (mask & padded[:-2, 1:-1] & padded[2:, 1:-1]
            & padded[1:-1, :-2] & padded[1:-1, 2:])


def segmentation_rgba(mask, color, mode="fill-outline", opacity=30):
    """Keep all painted edges inside the mask, including holes and image borders."""
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[mask, :3] = color
    if mode != "outline":
        rgba[mask, 3] = round(255 * opacity / 100)
    if mode != "fill":
        interior = _interior(mask)
        rgba[mask & ~interior, 3] = 255
        if mode == "fill-outline":
            # Back the segment-colored boundary with one contrasting inner pixel.
            # Single-pixel islands and thin structures keep their original color.
            band = interior & ~_interior(interior)
            r, g, b = color
            contrast = 24 if .299 * r + .587 * g + .114 * b >= 128 else 245
            rgba[band, :3] = contrast
            rgba[band, 3] = max(185, round(255 * opacity / 100))
    return rgba
