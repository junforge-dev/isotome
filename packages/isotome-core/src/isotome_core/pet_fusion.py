"""Rigid PET→CT geometry, registration interchange and scalar compositing."""
from isotome_core.messages import error_message
from isotome_core.messages import message as _msg
from dataclasses import replace, asdict
from hashlib import sha256
import json
from math import radians

import numpy as np

from isotome_core.mpr_rotation import axis_angle_rotation_matrix


def fusion_series_error(series):
    from isotome_core.volume_manager import VolumeManager
    try:
        if series.modality.upper() not in ("CT", "PT"):
            raise ValueError(_msg('text.0260'))
        if series.modality.upper() == "CT":
            from isotome_core.ct import ct_view_error
            if error := ct_view_error(series, "fusion"):
                raise ValueError(error)
        VolumeManager.validate_reconstruction_grid(series, allow_resampled_pet=True)
        return ""
    except (ValueError, RuntimeError, TypeError) as error:
        return _msg('fusion.invalidSource', detail=error_message(error))


def rigid_matrix(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.size != 16:
        raise ValueError(_msg('text.0262'))
    matrix = matrix.reshape(4, 4)
    rotation = matrix[:3, :3]
    if (not np.isfinite(matrix).all() or
            not np.allclose(matrix[3], (0, 0, 0, 1), atol=1e-7, rtol=0) or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0) or
            not np.isclose(np.linalg.det(rotation), 1, atol=1e-6, rtol=0)):
        raise ValueError(_msg('text.0263'))
    return matrix.copy()


def registration_from_parameters(translation, angles_degrees, pivot):
    values = np.asarray([*translation, *angles_degrees, *pivot], dtype=float)
    if values.shape != (9,) or not np.isfinite(values).all():
        raise ValueError(_msg('text.0264'))
    rotations = [axis_angle_rotation_matrix(tuple(np.eye(3)[i]), radians(a))
                 for i, a in enumerate(angles_degrees)]
    rotation = rotations[2] @ rotations[1] @ rotations[0]
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(translation) + pivot - rotation @ pivot
    return matrix


def parameters_from_registration(matrix, pivot):
    matrix = rigid_matrix(matrix)
    r = matrix[:3, :3]
    y = np.arcsin(np.clip(-r[2, 0], -1, 1))
    if abs(np.cos(y)) > 1e-7:
        x, z = np.arctan2(r[2, 1], r[2, 2]), np.arctan2(r[1, 0], r[0, 0])
    else:
        x, z = np.arctan2(-r[1, 2], r[1, 1]), 0.
    translation = matrix[:3, 3] - pivot + r @ pivot
    return translation, np.degrees((x, y, z))


def transformed_volume(volume, matrix):
    matrix = rigid_matrix(matrix)
    g = volume.geometry
    r = matrix[:3, :3]
    geometry = replace(g, origin_patient=tuple(r @ g.origin_patient + matrix[:3, 3]),
                       slice_index_direction_patient=tuple(r @ g.slice_index_direction_patient),
                       row_index_direction_patient=tuple(r @ g.row_index_direction_patient),
                       column_index_direction_patient=tuple(r @ g.column_index_direction_patient))
    return replace(volume, geometry=geometry)


def geometry_fingerprint(volume):
    return sha256(json.dumps(asdict(volume.geometry), sort_keys=True).encode()).hexdigest()


def _registration_source(volume, series):
    """Identify source frames and their scalar grid independently of paths and display units."""
    if volume.series_uid != series.series_instance_uid or not series.instances:
        raise ValueError(_msg("results.changedSource"))
    # Include both SOP UIDs. Do not serialize file revisions or a collision key
    # assigned by one particular import. Files may have moved or been reordered.
    frames = sorted(json.dumps((
        i.study_instance_uid, i.patient_id, i.patient_id_issuer, i.patient_id_scope, i.patient_name,
        i.sop_instance_uid, i.media_storage_sop_instance_uid or i.sop_instance_uid,
        i.frame_index, i.image_position_patient,
    ), separators=(",", ":"), allow_nan=False) for i in series.instances)
    pixels = volume.source_pixels if volume.source_pixels is not None else volume.modality_pixels
    # A change of window or SUV display must not change the identity. Use
    # decoded values rather than container bytes or a path-dependent cache key.
    if pixels.ndim != 3 or not pixels.size or pixels.dtype.kind not in "iuf":
        raise ValueError(_msg("results.changedSource"))
    dtype = pixels.dtype.newbyteorder("<")
    digest = sha256(json.dumps((volume.series_uid, frames, pixels.shape, dtype.str),
                               separators=(",", ":")).encode())
    if pixels.flags.c_contiguous and pixels.dtype == dtype:
        digest.update(memoryview(pixels).cast("B"))
    else:
        for plane in pixels:
            digest.update(memoryview(np.ascontiguousarray(plane, dtype=dtype)).cast("B"))
    return digest.hexdigest()


def registration_document(ct, pet, ct_for, pet_for, matrix, pivot, *, ct_series=None, pet_series=None):
    """Pass both scanned series for source-checked v2. The six-argument API is legacy v1."""
    if (ct_series is None) != (pet_series is None):
        raise ValueError(_msg("results.changedSource"))
    result = dict(version=1, direction="PET_LPS_TO_CT_LPS", ctSeriesUID=ct.series_uid,
                  petSeriesUID=pet.series_uid, ctFrameOfReferenceUID=ct_for,
                  petFrameOfReferenceUID=pet_for, ctGeometry=geometry_fingerprint(ct),
                  petGeometry=geometry_fingerprint(pet), matrix=rigid_matrix(matrix).tolist(),
                  pivot=np.asarray(pivot, dtype=float).tolist())
    if ct_series is not None:
        result.update(version=2, ctSource=_registration_source(ct, ct_series),
                      petSource=_registration_source(pet, pet_series))
    return result


def load_registration_document(document, expected, *, allow_legacy=False):
    if not isinstance(document, dict) or type(document.get("version")) is not int:
        raise ValueError(_msg('text.0265'))
    version = document["version"]
    if version not in (1, 2) or (version == 1 and ("ctSource" in document or "petSource" in document)):
        raise ValueError(_msg('text.0265'))
    if version != expected["version"] and not (allow_legacy and version == 1 and expected["version"] == 2):
        raise ValueError(_msg('text.0266', value1="version"))
    for key in ("direction", "ctSeriesUID", "petSeriesUID",
                "ctFrameOfReferenceUID", "petFrameOfReferenceUID", "ctGeometry", "petGeometry"):
        if document.get(key) != expected.get(key):
            raise ValueError(_msg('text.0266', value1=key))
    if version == 2:
        for key in ("ctSource", "petSource"):
            digest = document.get(key)
            if not isinstance(digest, str) or len(digest) != 64 or digest != expected.get(key):
                raise ValueError(_msg('text.0266', value1=key))
    pivot = np.asarray(document.get("pivot"), dtype=float)
    if pivot.shape != (3,) or not np.isfinite(pivot).all():
        raise ValueError(_msg('text.0267'))
    return rigid_matrix(document.get("matrix")), pivot


def pet_rgb(gray, color_map):
    from isotome_core.color_maps import color_lut
    return color_lut(color_map)[np.asarray(gray, dtype=np.uint8)]


def blend_pet_ct(ct_gray, pet_gray, pet_values, opacity, color_map="hotIron"):
    if not np.isfinite(opacity) or not 0 <= opacity <= 1:
        raise ValueError(_msg('text.0268'))
    ct = np.repeat(ct_gray[..., None], 3, axis=-1).astype(np.float32)
    rgb = pet_rgb(pet_gray, color_map).astype(np.float32)
    alpha = (opacity * (np.isfinite(pet_values) & (pet_values > 0)))[..., None]
    return np.ascontiguousarray(np.round(ct * (1-alpha) + rgb * alpha), dtype=np.uint8)
