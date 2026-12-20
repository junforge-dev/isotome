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


def test_reformatted_pet_metadata_uses_output_grid_without_source_instance_identity():
    from types import SimpleNamespace
    from isotome_core.model import InstanceDisplayMeta, MprFrame, PixelValueMeta, WindowLevel
    from isotome_core.model.dicom_core import MprImageGeometry, MprSlice
    from isotome_core.pet_reconstruction import PetReconstructor

    source = InstanceDisplayMeta(
        instance_number=37, sop_instance_uid="1.2.3", manufacturer=None, kvp=None,
        tube_current_ma=None, slice_thickness=3.5, rows=32, columns=48,
        pixel_spacing=(2., 3.), image_position=(20., 30., 50.), slice_location=-300.,
        frame_index=17, radiopharmaceutical="FDG")
    volume = SimpleNamespace(representative_instance_meta=source, pixel_value_meta=PixelValueMeta())
    grid = MprImageGeometry(4, 6, .625, .875, 1., MprFrame.standard_lps((10., 50., 20.)),
                            (0., 0., 0.), (0., 0., -1.), (1., 0., 0.), (0., 1., 0.))
    plane = MprSlice(np.ones((4, 6), dtype=np.float32), grid, 3, 9)
    frame = PetReconstructor._meta(volume, plane, WindowLevel(3., 6.))
    meta = frame.instance_meta
    assert meta.sop_instance_uid is meta.instance_number is meta.frame_index is meta.slice_location is None
    assert meta.image_position == grid.image_origin_patient
    assert (meta.rows, meta.columns, meta.pixel_spacing) == (4, 6, (.625, .875))
    assert (frame.slice_index, frame.slice_count) == (3, 9)
    assert (meta.slice_thickness, meta.radiopharmaceutical) == (3.5, "FDG")
    assert (source.instance_number, source.frame_index, source.slice_location) == (37, 17, -300.)


@pytest.mark.parametrize('z,drift', [([0, 1, 1, 2], 0), ([0, 1, 2, 4], 0),
    ([0, 1.04, 2.08, 3.04, 4], 0), ([0, 1, 2], .02), ([0, np.nan, 2], 0)])
def test_unsafe_geometry_remains_rejected(z, drift):
    p = positions(z)
    p[1, 0] += drift
    with pytest.raises(ValueError):
        plan_pet_grid(IOP, p)
