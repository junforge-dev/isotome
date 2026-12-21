"""CPU-only preparation of native 3D buffers; source voxel values stay intact."""
from dataclasses import dataclass, field
from weakref import ref

import numpy as np

from isotome_core.messages import message as _msg
from isotome_core.render_cancellation import check_render_cancelled
from isotome_core.volume_storage import empty_voxel_grid


@dataclass(frozen=True, slots=True)
class PreparedVolumeData:
    pixels: np.ndarray
    validity: np.ndarray | None = None
    mask_pixels: np.ndarray | None = None
    # Float32 extrema before padding replacement, when already measured.
    valid_range: tuple[float, float] | None = field(default=None, kw_only=True)


class _PixelIdentity:
    """Identity of a live immutable grid, without retaining the source voxels."""

    __slots__ = ("_ref", "_address")

    def __init__(self, pixels):
        self._ref = ref(pixels)
        self._address = id(pixels)

    def __hash__(self):
        return self._address

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, _PixelIdentity):
            return NotImplemented
        # Padding replacement and downsampling can outlive the input. Its
        # address may be recycled, and ndarray equality compares voxel values.
        pixels = self._ref()
        return pixels is not None and pixels is other._ref()


def volume_data_key(volume):
    """Return a process-local cache key for the prepared texture."""
    return (_PixelIdentity(volume.modality_pixels), volume.geometry,
            volume.representative_instance_meta.photometric_interpretation,
            volume.representative_instance_meta.mr_parameters is not None)


_CHECK_BLOCK = 4 * 1024 * 1024  # One byte of scratch per voxel.


def _finite_mask(pixels: np.ndarray) -> np.ndarray | None:
    """Build a full validity mask only if padding or a non-finite value is present."""
    if pixels.size <= _CHECK_BLOCK:
        valid = np.isfinite(pixels)
        return None if valid.all() else valid

    flat = pixels.reshape(-1)  # Already C-contiguous.
    for start in range(0, flat.size, _CHECK_BLOCK):
        check_render_cancelled()
        if np.isfinite(flat[start:start + _CHECK_BLOCK]).all():
            continue
        # An invalid voxel near either end must not turn the rest of the
        # scan (or filling the prefix) into one uncancellable operation.
        valid = empty_voxel_grid(pixels.shape, dtype=np.bool_)
        out = valid.reshape(-1)
        for offset in range(0, flat.size, _CHECK_BLOCK):
            check_render_cancelled()
            block = slice(offset, offset + _CHECK_BLOCK)
            if offset < start:
                out[block] = True
            else:
                np.isfinite(flat[block], out=out[block])
        return valid
    return None


def validate_render_grid(geometry, shape):
    """Check texture dimensions and physical spacing even when pixels are borrowed."""
    if shape != (geometry.slice_count, geometry.rows, geometry.columns) or min(shape) <= 0:
        raise ValueError(_msg('text.0015'))
    spacing = (geometry.column_spacing, geometry.row_spacing, geometry.slice_spacing)
    if not all(np.isfinite(v) and v > 0 for v in spacing):
        raise ValueError(_msg('text.0016'))


def masked_padding_parameters(volume, pixels, padding):
    """Return the source range and fill before any masked display resampling.

    The caller has already identified padding in a C-order float32 grid. A
    preview needs the extrema of the entire grid, including skipped planes.
    """
    flat = pixels.reshape(-1)
    low, high = np.inf, -np.inf
    for start in range(0, flat.size, _CHECK_BLOCK):
        check_render_cancelled()
        block = flat[start:start + _CHECK_BLOCK]
        # Ignore NaNs but retain infinities so invalid inputs fail even if a
        # preview would have skipped the offending slice.
        low = float(np.fmin.reduce(block, initial=low))
        high = float(np.fmax.reduce(block, initial=high))
    if not (np.isfinite(low) and np.isfinite(high)):
        raise ValueError(_msg('text.0017'))
    check_render_cancelled()
    if padding == "ct":
        fill = min(-4096., low - 1)
    elif padding == "pet":
        fill = 0.
    elif volume.representative_instance_meta.mr_parameters is not None:
        fill = high if volume.representative_instance_meta.photometric_interpretation == "MONOCHROME1" else low
    else:
        raise ValueError(_msg('text.0017'))
    return low, high, fill


def _replace_padding(pixels, finite, fill, mask=None):
    """Fill the display copy and optional VTK mask with bounded scratch space."""
    check_render_cancelled()
    if pixels.size <= _CHECK_BLOCK:
        if mask is not None:
            np.multiply(finite, np.uint8(255), out=mask)
        return np.where(finite, pixels, np.float32(fill))
    output = empty_voxel_grid(pixels.shape, dtype=np.float32)
    data, valid, out = (a.reshape(-1) for a in (pixels, finite, output))
    encoded = mask.reshape(-1) if mask is not None else None
    for start in range(0, data.size, _CHECK_BLOCK):
        check_render_cancelled()
        block = slice(start, start + _CHECK_BLOCK)
        out[block] = data[block]
        np.copyto(out[block], fill, where=~valid[block])
        if encoded is not None:
            np.multiply(valid[block], np.uint8(255), out=encoded[block])
    return output


def fusion_padding_parameters(pixels, padding, *, finite=None):
    """Return the source CT range and fusion fill (None for an unpadded grid).

    Input is a contiguous float32 grid. A native texture can reuse its finite
    mask. A reduced preview needs only one block of scratch space. Both paths
    ignore nonfinite voxels, including infinities, for the CT range.
    """
    flat = pixels.reshape(-1)
    known = finite.reshape(-1) if finite is not None else None
    low, high = np.float32(np.inf), np.float32(-np.inf)
    found = padded = False
    for start in range(0, flat.size, _CHECK_BLOCK):
        check_render_cancelled()
        sl = slice(start, start + _CHECK_BLOCK)
        block = flat[sl]
        if padding == "pet":
            valid = known[sl] if known is not None else np.isfinite(block)
            found = found or valid.any()
            padded = padded or not valid.all()
            if padded and found:
                return None, 0.
            continue

        a, b = block.min(), block.max()
        if np.isfinite(a) and np.isfinite(b):
            low, high = min(low, a), max(high, b)
            continue
        padded = True
        # DICOM padding is NaN. Unmasked reductions avoid two slow masked
        # passes on every such block. Infinities must still be excluded.
        a = np.fmin.reduce(block, initial=low)
        b = np.fmax.reduce(block, initial=high)
        if np.isfinite(a) and np.isfinite(b):
            low, high = a, b
        else:
            valid = known[sl] if known is not None else np.isfinite(block)
            low = np.min(block, where=valid, initial=low)
            high = np.max(block, where=valid, initial=high)
    if padding == "pet" and found:
        return None, None
    if not np.isfinite(low):
        raise ValueError(_msg('text.0017'))
    bounds = float(low), float(high)
    if not padded:
        return bounds, None
    # Fusion has no independent mask input for each layer. Reserve a distinct
    # scalar below every real CT value, even after float32 rounding.
    if low == np.finfo(np.float32).min:
        raise ValueError(_msg('text.0017'))
    fill = np.float32(min(-4096., float(low)-1))
    if fill >= low:
        fill = np.nextafter(low, np.float32(-np.inf))
    return bounds, fill


def prepare_volume_data(volume, padding="mr", *, masked=False):
    """Validate/copy arrays before handing them to GUI-owned VTK objects.

    All-finite float32 volumes share their original buffer. MR and standalone
    masked layers preserve the validity grid. Fusion uses fill values only.
    """
    pixels = np.ascontiguousarray(volume.modality_pixels, dtype=np.float32)
    validate_render_grid(volume.geometry, pixels.shape)
    finite = _finite_mask(pixels)
    if finite is None:
        return PreparedVolumeData(pixels)
    if padding in ("ct", "pet") and not masked:
        bounds, fill = fusion_padding_parameters(pixels, padding, finite=finite)
        return PreparedVolumeData(_replace_padding(pixels, finite, fill), valid_range=bounds)
    low, high, fill = masked_padding_parameters(volume, pixels, padding)
    mask = empty_voxel_grid(finite.shape, dtype=np.uint8)
    pixels = _replace_padding(pixels, finite, fill, mask)
    return PreparedVolumeData(pixels, finite, mask, valid_range=(low, high))


def prepare_fusion_data(ct, pet):
    return (prepare_volume_data(ct, "ct"), prepare_volume_data(pet, "pet"))
