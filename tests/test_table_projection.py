"""An outer support is not the complement of the largest connected component."""
from types import SimpleNamespace

import numpy as np
import pytest

from isotome_core.model.dicom_core import VolumeGeometry
from isotome_core.volume_edit import bed_keep_mask


def mask(data, axis=0):
    axes = np.eye(3)[[2, 1, 0]].tolist()
    axes.insert(axis, axes.pop(0))
    pixels = np.moveaxis(data, 0, axis)
    geometry = VolumeGeometry(*pixels.shape, 1, 1, 1, (0., 0., 0.), *map(tuple, axes))
    keep = bed_keep_mask(SimpleNamespace(geometry=geometry, modality_pixels=pixels))
    return np.moveaxis(keep, axis, 0)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("support", [False, True])
def test_table_preserves_ends_detached_objects_padding_and_air(axis, support):
    z, y, x = np.ogrid[:81, :72, :80]
    v = np.full((81, 72, 80), -1024., dtype=np.float32)
    v[((z-39)/37)**2 + ((y-32)/17)**2 + ((x-40)/22)**2 <= 1] = 42.
    v[(z-40)**2 + (y-10)**2 + (x-63)**2 < 16] = 750.
    v[6:8, 45:48, 60:63] = 42.
    v[:, 0, :3] = np.nan
    if support:
        v[3:-3, 60:65, 2:-2] = 58.
        v[37, 61, 48] = 810.
    before = v.copy()
    v.flags.writeable = False
    expected = v != 58
    np.testing.assert_array_equal(mask(v, axis), expected)
    np.testing.assert_array_equal(mask(v[::-1, ::-1], axis), expected[::-1, ::-1])
    np.testing.assert_array_equal(v, before)


def test_short_external_object_does_not_inherit_a_table_at_other_depths():
    v = np.full((92, 72, 80), -1000., dtype=np.float32)
    v[:, 20:50, 18:66] = 50.
    v[12:, 60:65, 4:-4] = 78.
    v[1:3, 61:63, 30:35] = 70.
    np.testing.assert_array_equal(mask(v), v != 78)


@pytest.mark.parametrize("axis", [0, 1])
def test_hollow_boundary_and_all_low_density_body_are_not_supports(axis):
    # The isolated thin top of this closed wall is broad and persistent.
    v = np.full((32, 80, 80), -1024., dtype=np.float32)
    v[:, 10:70, 8:72] = 42.
    v[:, 13:64, 14:66] = -950.
    v[8:-8, 23:45, 31:53] = 45.
    assert mask(v, axis).all()
    assert mask(np.full_like(v, 30.), axis).all()


def test_isolated_thin_object_in_one_section_does_not_become_a_whole_table():
    v = np.full((180, 96, 96), -1000., dtype=np.float32)
    v[:, 22:64, 15:61] = 43.
    v[72:108, 78:83, 12:84] = 60.
    # Strong if considered only within this section but no repeated support.
    assert mask(v).all()


def test_support_tracks_a_shallow_shift_between_sections():
    v = np.full((180, 160, 128), -1000., dtype=np.float32)
    v[:, 40:90, 24:90] = 43.
    for i, row in enumerate((132, 128, 128, 128, 129)):
        v[36*i:36*(i+1), row:row+5, 12:-12] = 69.
    np.testing.assert_array_equal(mask(v), v != 69.)
    np.testing.assert_array_equal(mask(v[::-1]), v[::-1] != 69.)


def test_table_detection_does_not_erase_a_single_slab_only_input():
    v = np.full((80, 72, 80), -1000., dtype=np.float32)
    v[:, 58:63, 2:-2] = 68.
    with pytest.raises(ValueError):
        mask(v)
