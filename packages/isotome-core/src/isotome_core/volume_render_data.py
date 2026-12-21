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
        # Previous blocks passed. Fill the rest directly into the output mask.
        valid = empty_voxel_grid(pixels.shape, dtype=np.bool_)
        out = valid.reshape(-1)
        out[:start] = True
        np.isfinite(flat[start:], out=out[start:])
        return valid
    return None


def validate_render_grid(geometry, shape):
    """Check texture dimensions and physical spacing even when pixels are borrowed."""
    if shape != (geometry.slice_count, geometry.rows, geometry.columns) or min(shape) <= 0:
        raise ValueError(_msg('text.0015'))
    spacing = (geometry.column_spacing, geometry.row_spacing, geometry.slice_spacing)
    if not all(np.isfinite(v) and v > 0 for v in spacing):
        raise ValueError(_msg('text.0016'))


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
        if padding == "pet":
            if not finite.any():
                raise ValueError(_msg('text.0017'))
            return PreparedVolumeData(np.where(finite, pixels, np.float32(0)))
        # Fusion has no independent mask input for each layer. Reserve one
        # distinct scalar below all real CT values, even after float32 rounding.
        low = np.min(pixels, where=finite, initial=np.inf)
        if not np.isfinite(low) or low == np.finfo(np.float32).min:
            raise ValueError(_msg('text.0017'))
        fill = np.float32(min(-4096., float(low)-1))
        if fill >= low:
            fill = np.nextafter(low, np.float32(-np.inf))
        check_render_cancelled()
        pixels = np.where(finite, pixels, fill)
        return PreparedVolumeData(pixels, valid_range=(float(low), float(pixels.max())))
    # Ignore NaN padding but reject either infinity and all-padding volumes.
    # Reductions avoid allocating a volume-sized isinf temporary.
    low = float(np.fmin.reduce(pixels, axis=None, initial=np.inf))
    high = float(np.fmax.reduce(pixels, axis=None, initial=-np.inf))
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
    pixels = np.where(finite, pixels, fill).astype(np.float32, copy=False)
    mask = empty_voxel_grid(finite.shape, dtype=np.uint8)
    np.multiply(finite, np.uint8(255), out=mask)
    return PreparedVolumeData(pixels, finite, mask, valid_range=(low, high))


def prepare_fusion_data(ct, pet):
    return (prepare_volume_data(ct, "ct"), prepare_volume_data(pet, "pet"))
