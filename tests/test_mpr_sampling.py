"""MPR sampling must preserve resolvable details and physical endpoints."""
from itertools import permutations, product
from types import SimpleNamespace

import numpy as np
import pytest

from isotome_core.model import MprPlane
from isotome_core.model.dicom_core import MprGridSpec, VolumeGeometry
from isotome_core.mpr_reslicer import MprReslicer
from isotome_core.volume_sampling import sample_volume


def volume(shape):
    geometry = VolumeGeometry(
        *shape, row_spacing=.625, column_spacing=.875, slice_spacing=.75,
        origin_patient=(35., -25., -100.),
        slice_index_direction_patient=(0., 0., 1.),
        row_index_direction_patient=(0., 1., 0.),
        column_index_direction_patient=(1., 0., 0.),
    )
    return SimpleNamespace(geometry=geometry)


@pytest.mark.parametrize("rows,columns,expected", [
    (3600, 512, (3600, 512)), (512, 4096, (512, 4096)),
    (5000, 512, (4096, 512)), (3600, 1024, (2048, 1024)),
    (3000, 3000, (1448, 1448)), (1, 5000, (1, 4096)),
    (1024, 1024, (1024, 1024)),
])
def test_bounded_grid_keeps_extent_with_a_pixel_budget(rows, columns, expected):
    source = volume((rows, 15, columns))
    reslicer = MprReslicer(4096, max_output_pixels=2**21)
    grids = reslicer.create_view_grids(source)
    grid = grids.coronal
    assert (grid.rows, grid.columns) == expected
    assert grid.row_extent == pytest.approx((rows - 1) * .75)
    assert grid.column_extent == pytest.approx((columns - 1) * .875)
    for plane in (MprPlane.CORONAL, MprPlane.SAGITTAL, MprPlane.AXIAL):
        chosen = grids.for_plane(plane)
        assert chosen.rows * chosen.columns <= 2**21
        assert reslicer.prepare_plane(source, plane) == reslicer.prepare_plane(
            source, plane, grid_spec=chosen)


def test_long_thin_detail_and_existing_grids_are_preserved():
    source = volume((3600, 9, 11))
    source.modality_pixels = np.zeros((3600, 9, 11), np.float32)
    source.modality_pixels[1800] = 1000
    original = MprReslicer()
    detailed = MprReslicer(4096, max_output_pixels=2**21)
    for plane, width in [(MprPlane.CORONAL, 11), (MprPlane.SAGITTAL, 9)]:
        legacy_grid = original.create_view_grids(source).for_plane(plane)
        assert legacy_grid.rows == 1024
        saved = original.reslice(source, plane)
        reopened = detailed.reslice(source, plane, grid_spec=legacy_grid)
        assert reopened.geometry == saved.geometry
        np.testing.assert_array_equal(reopened.modality_pixels, saved.modality_pixels)
        image = detailed.reslice(source, plane)
        assert image.modality_pixels.shape == (3600, width)
        assert image.geometry.row_spacing == .75
        np.testing.assert_array_equal(image.modality_pixels[:, 0], source.modality_pixels[::-1, 0, 0])
        # Explicit grids carry measurement coordinates and are never resized.
        fixed = MprGridSpec(3600, width, .75, .5)
        assert original.prepare_plane(source, plane, grid_spec=fixed)[0].rows == 3600


@pytest.mark.parametrize('invalid', [0, 3, 4.5, True])
def test_budget_must_allow_both_ends_of_both_axes(invalid):
    with pytest.raises(ValueError):
        MprReslicer(max_output_pixels=invalid)


def sample_matrix(array, matrix, shape):
    geometry = SimpleNamespace(
        image_index_to_voxel=lambda _: matrix, rows=shape[0], columns=shape[1],
        navigation_spacing=1.,
    )
    source = SimpleNamespace(geometry=None, modality_pixels=array)
    return MprReslicer()._sample_plane(source, geometry)


def reference(array, matrix, shape):
    row, col = np.indices(shape)
    coordinates = [a + b*row + c*col for _, b, c, a in matrix[:3]]
    return sample_volume(array, *coordinates)


@pytest.mark.parametrize("dtype", ["i2", "u2", "f4", "f8"])
def test_aligned_planes_match_trilinear_without_coordinate_grids(monkeypatch, dtype):
    def unexpected(*args):
        pytest.fail("full aligned planes should not need eight-corner interpolation")

    monkeypatch.setattr(MprReslicer, "_trilinear_sample", staticmethod(unexpected))
    data = np.random.default_rng(486).uniform(1, 4096, (4, 5, 6)).astype(dtype)
    if data.dtype.kind == "f":
        data[1, 2, :4] = [np.nan, np.inf, -np.inf, -126.25]
        data[2, 2, 0] = np.nan
    data.flags.writeable = False
    for nav, row, col in permutations(range(3)):
        shape = data.shape[row], data.shape[col]
        for dr, dc in product([-1, 1], repeat=2):
            matrix = np.eye(4)
            matrix[:3, :3] = np.eye(3)[:, [nav, row, col]] * [1, dr, dc]
            matrix[row, 3] = 0 if dr == 1 else shape[0] - 1
            matrix[col, 3] = 0 if dc == 1 else shape[1] - 1
            for k in (0., 1., 1.5, 1.1042, data.shape[nav] - 1.):
                matrix[nav, 3] = k
                for pixels in (data, data[::-1, ::-1, :]):
                    actual = sample_matrix(pixels, matrix, shape)
                    assert actual.flags.c_contiguous and actual.flags.writeable
                    assert actual.dtype == np.float32 and not np.shares_memory(actual, data)
                    np.testing.assert_array_equal(actual, reference(pixels, matrix, shape))


@pytest.mark.parametrize("axis,component,value", [
    (1, 3, .25), (1, 1, 1.000001), (2, 1, .00000001), (1, 1, .75),
    (0, 3, -1.e-7), (0, 3, -1.e-3), (0, 3, 4.1), (1, 3, np.nan),
])
def test_no_snapping_of_shifted_scaled_or_outside_planes(axis, component, value):
    array = np.arange(60, dtype='f4').reshape(3, 4, 5)
    array[0, 1, 1] = np.nan
    matrix = np.eye(4)
    matrix[axis, component] = value
    for shape in ((4, 5), (3, 5), (4, 6)):
        np.testing.assert_array_equal(
            sample_matrix(array, matrix, shape), reference(array, matrix, shape))


def test_exact_padded_slice_is_not_filled_by_machine_roundoff_in_its_offset():
    array = np.ones((3, 4, 5), np.float32)
    array[1] = np.nan
    matrix = np.eye(4)
    for offset in (1., np.nextafter(1., 2.), np.nextafter(1., 0.)):
        matrix[0, 3] = offset
        assert np.isnan(sample_matrix(array, matrix, (4, 5))).all()
    matrix[0, 3] = 1. + 1e-7
    assert (sample_matrix(array, matrix, (4, 5)) == 1).all()


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_roundoff_cannot_outweigh_real_subvoxel_support_at_a_padding_boundary(axis):
    # Both genuine offsets contribute 1e-8, giving the value 10 a weight
    # of only 1e-16. A one-ULP error along the third axis must not let
    # the opposite corner dominate the finite-weight normalization.
    data = np.full((2, 2, 2), np.nan, np.float32)
    data[0, 0, 0], data[1, 1, 1] = 1000., 10.
    for array in (data, data.transpose(2, 0, 1)):
        coords = np.full((3, 4), 1e-8)
        coords[axis] = [1., np.nextafter(1., 0.), 1. - 1e-13, 1. - 1e-7]
        sampled = sample_volume(array, *coords)
        np.testing.assert_array_equal(sampled[:3], [10.] * 3)
        assert sampled[3] > 999  # A resolvable third-axis offset must still contribute.
        assert np.isnan(sample_volume(array, *coords, renormalize_missing=False)).all()
        transform = np.eye(4)
        transform[:3, 3] = coords[:, 1]
        assert sample_matrix(array, transform, (1, 1)).item() == 10.


def test_finite_coordinate_does_not_change_when_another_ray_contains_padding():
    from isotome_core.volume_sampling import sample_volume

    array = np.zeros((2, 2, 4), np.float32)
    array[1, :, :] = 1e6
    array[:, :, -1] = np.nan
    tiny = 1e-13
    expected = np.float32(1e6 * tiny)
    for strict in (False, True):
        scalar = sample_volume(array, tiny, 0., 0., renormalize_missing=not strict)
        batch = sample_volume(array, tiny, 0., [0., 2., 3.], renormalize_missing=not strict)
        assert scalar == expected and batch[0] == batch[1] == expected
        assert np.isnan(batch[-1])
    matrix = np.eye(4)
    matrix[0, 3] = tiny
    assert np.all(sample_matrix(array, matrix, (2, 4))[:, :3] == expected)
