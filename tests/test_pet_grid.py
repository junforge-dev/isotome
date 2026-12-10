import numpy as np
import pytest

from isotome_core.pet_grid import plan_pet_grid, resample_pet_planes


IOP = (1, 0, 0, 0, 0.8, 0.6)
NORMAL = np.array((0, -0.6, 0.8))
ORIGIN = np.array((100, 20, 300))


def positions(z):
    return ORIGIN + np.outer(z, NORMAL)


def test_patient_distance_interpolation_on_shuffled_oblique_planes():
    distances = np.array([4., 0., 3.04, 2., 1.02])
    plan = plan_pet_grid(IOP, positions(distances))
    np.testing.assert_allclose(plan.origin_patient, ORIGIN)
    np.testing.assert_allclose(plan.target_distances_mm, np.arange(5), atol=1e-12)
    np.testing.assert_allclose(plan.source_distances_mm, np.sort(distances), atol=1e-12)
    assert plan.requires_resampling
    values = np.tile(distances[plan.order, None, None], (1, 2, 2)).astype(np.float32)
    values[:, 1, 1] = (np.nan, 1, 2, np.nan, 4)
    actual = resample_pet_planes(values, plan)
    np.testing.assert_allclose(actual[:, 0, 0], np.arange(5), atol=1e-6)
    np.testing.assert_equal(actual[:, 1, 1], [np.nan, np.nan, 2, np.nan, 4])
    assert actual.dtype == np.float32


def test_uniform_grid_reuses_the_original_float_buffer():
    plan = plan_pet_grid(IOP, positions([3, 2, 1, 0]))
    values = np.zeros((4, 2, 2), np.float32)
    assert not plan.requires_resampling
    assert resample_pet_planes(values, plan) is values


@pytest.mark.parametrize('z,drift', [([0, 1, 1, 2], 0), ([0, 1, 2, 4], 0),
    ([0, 1.04, 2.08, 3.04, 4], 0), ([0, 1, 2], .02), ([0, np.nan, 2], 0)])
def test_unsafe_geometry_remains_rejected(z, drift):
    p = positions(z)
    p[1, 0] += drift
    with pytest.raises(ValueError):
        plan_pet_grid(IOP, p)
