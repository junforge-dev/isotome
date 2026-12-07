"""Prepare calibrated CT samples for local inference on the native volume grid."""
import numpy as np

from radforge_core.messages import message

from radforge_core.utils import MAX_MASK_VOXELS


def prepare_ct_inference_pixels(volume, modality):
    """Prepare an exchange image from a calibrated CT volume on its native grid.

    The DICOM loader rejects non-finite calibrated samples outside the stored
    padding range. Its NaNs can therefore be filled without changing source HU.
    """
    pixels = np.asarray(volume.modality_pixels)
    affine = np.asarray(volume.geometry.voxel_to_patient)
    if (modality != "CT" or volume.pixel_value_meta.unit.upper() != "HU"
            or pixels.ndim != 3 or min(pixels.shape) < 2 or pixels.size > MAX_MASK_VOXELS
            or pixels.dtype.kind not in "iuf" or affine.shape != (4, 4)
            or affine.dtype.kind not in "iuf" or not np.isfinite(affine).all()
            or not np.array_equal(affine[3], [0, 0, 0, 1])):
        raise ValueError(message("autoSeg.unsupported"))
    basis = affine[:3, :3].astype(float)
    spacing = np.linalg.norm(basis, axis=0)
    if (np.any(spacing <= 0) or not np.isfinite(spacing).all()
            or not np.allclose((basis / spacing).T @ (basis / spacing), np.eye(3), atol=1e-5, rtol=0)):
        raise ValueError(message("autoSeg.unsupported"))
    if np.isinf(pixels).any():
        raise ValueError(message("analysis.infiniteHU"))
    padding = np.isnan(pixels)
    if padding.all():
        raise ValueError(message("analysis.onlyPadding"))
    if padding.any():
        pixels = pixels.copy()
        pixels[padding] = -1024
    return pixels
