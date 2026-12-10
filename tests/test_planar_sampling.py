"""Independent contracts for quantitative planes and finite-weight CPR."""
from dataclasses import replace

import numpy as np

from isotome_core.model.dicom_types import PixelSpacing
from isotome_core.sampling import MipConfig, PlanePose, reslice_plane


def test_missing_source_is_distinct_from_constant_exterior():
    volume = np.broadcast_to(np.array([10, np.nan, 14], dtype=np.float32)[:, None, None], (3, 2, 2))
    pose = PlanePose((.5, .5, .5), (0, 1, 0), (0, 0, 1), (1, 0, 0), 1, 1, PixelSpacing(1, 1))

    def sample(center, **kwargs):
        return reslice_plane(volume, np.eye(4), replace(pose, center_patient=(center, .5, .5)),
                             boundary_cval=-100, **kwargs).pixels.item()

    assert sample(.5) == 10              # CPR renormalizes the remaining finite corner weights.
    assert np.isnan(sample(.5, renormalize_missing=False))
    assert np.isnan(sample(1))           # Entire contributing source neighborhood is missing.
    assert sample(-1) == -100            # Only exterior receives the finite fill.
    assert sample(0, mip=MipConfig("average", 3), interpolation_order=0, ignore_invalid=True) == -45
    assert np.isnan(sample(0, mip=MipConfig("average", 3), interpolation_order=0))


def test_nearest_half_voxels_match_label_sampling():
    volume = np.arange(5, dtype=np.float32)[None, None, :]
    pose = PlanePose((0, 0, 2), (0, 1, 0), (0, 0, 1), (1, 0, 0), 4, 1, PixelSpacing(1, 1))
    np.testing.assert_array_equal(reslice_plane(volume, np.eye(4), pose, interpolation_order=0).pixels,
                                  [[1, 2, 3, 4]])
