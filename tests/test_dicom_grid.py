import numpy as np

from isotome_core.dicom_grid import get_standardized_axis_mapping, standardized_stack_affine


def test_flipped_tilted_stack_maps_both_end_slices_to_acquired_landmarks():
    axes = get_standardized_axis_mapping(np.array([-1, 0, 0, 0, -1, 0]))
    positions = np.array([[10, 20, 30], [12, 20, 33], [14, 20, 36]])
    affine = standardized_stack_affine(axes, positions, (2, .5), (3, 4, 5), 9)
    # Native (row 0, column 0) is standard (row 3, column 4) after both flips.
    np.testing.assert_allclose(affine @ [0, 3, 4, 1], [10, 20, 30, 1])
    np.testing.assert_allclose(affine @ [2, 3, 4, 1], [14, 20, 36, 1])


def test_nonuniform_in_plane_drift_cannot_be_described_by_one_affine():
    axes = get_standardized_axis_mapping(np.array([1, 0, 0, 0, 1, 0]))
    positions = np.array([[10, 20, 30], [14, 20, 33], [10, 20, 36]])
    assert standardized_stack_affine(axes, positions, (1, 1), (3, 4, 5), 3) is None


def test_collinear_direction_cosines_have_no_grid():
    assert get_standardized_axis_mapping(np.array([1, 0, 0, 1, 0, 0])) is None
