"""Bound 3D preparation scratch space without changing the handling of invalid voxels."""
from types import SimpleNamespace

import numpy as np
import pytest

from isotome_core.volume_render_data import prepare_volume_data


def volume(data, *, mr=False, negative=False):
    geometry = SimpleNamespace(slice_count=data.shape[0], rows=data.shape[1], columns=data.shape[2],
                               column_spacing=1, row_spacing=1, slice_spacing=2)
    meta = SimpleNamespace(mr_parameters={} if mr else None,
                           photometric_interpretation="MONOCHROME1" if negative else "MONOCHROME2")
    return SimpleNamespace(modality_pixels=data, geometry=geometry, representative_instance_meta=meta)


def test_finite_float32_reuses_source_with_bounded_boolean_scratch(monkeypatch):
    original = np.isfinite
    scratch = []

    def observe(a, *args, **kwargs):
        mask = original(a, *args, **kwargs)
        if "out" not in kwargs and isinstance(mask, np.ndarray):
            scratch.append(mask.nbytes)
        return mask

    pixels = np.zeros((33, 512, 512), dtype=np.float32)
    pixels[-1, -1, -1] = -1000
    with monkeypatch.context() as patch:
        patch.setattr(np, "isfinite", observe)
        data = prepare_volume_data(volume(pixels), "ct")
    assert data.pixels is pixels and data.validity is None and data.mask_pixels is None
    assert sum(scratch) >= pixels.size
    assert max(scratch) <= 4 * 1024 * 1024


@pytest.mark.parametrize("bad", [0, 16 * 512 * 512 - 1, 16 * 512 * 512, -1])
@pytest.mark.parametrize("negative", [False, True])
def test_mr_padding_preserves_mask_and_chooses_the_global_fill(bad, negative):
    pixels = np.full((17, 512, 512), 30, dtype=np.float32)
    pixels.flat[1] = -100
    pixels.flat[-2] = 420
    pixels.flat[bad] = np.nan
    if bad == 0:
        pixels.flat[-1] = np.nan
    valid = np.isfinite(pixels)
    data = prepare_volume_data(volume(pixels, mr=True, negative=negative))
    assert np.array_equal(data.validity, valid)
    assert np.array_equal(data.mask_pixels, valid.astype(np.uint8) * 255)
    assert np.array_equal(data.pixels, np.where(valid, pixels, 420 if negative else -100))
    assert np.isnan(pixels.flat[bad])


def test_padding_and_noncontiguous_sources_keep_existing_semantics():
    array = np.array([[[-5000.0, np.nan, 1.0], [2.0, np.inf, 3.0]]], dtype=np.float64)
    source = array[:, :, ::-1]
    for kind, fill in [("ct", -5001.0), ("pet", 0.0)]:
        result = prepare_volume_data(volume(source), kind)
        assert result.pixels.flags.c_contiguous and result.pixels.dtype == np.float32
        assert np.array_equal(result.pixels, np.where(np.isfinite(source), source, fill))
    with pytest.raises(ValueError):
        prepare_volume_data(volume(source, mr=True))
    with pytest.raises(ValueError):
        prepare_volume_data(volume(np.full((1, 2, 3), np.nan, np.float32)), "ct")


def test_grid_allocation_falls_back_when_anonymous_mapping_fails(monkeypatch):
    from isotome_core import volume_storage

    monkeypatch.setattr(volume_storage, "_MAPPING_MIN_BYTES", 64)
    attempts = []

    def unavailable(fd, size, **kwargs):
        attempts.append((fd, size))
        raise OSError("no anonymous mapping")

    with monkeypatch.context() as patch:
        patch.setattr(volume_storage.mmap, "mmap", unavailable)
        grid = volume_storage.empty_voxel_grid((4, 4, 4), dtype=np.bool_)
    assert grid.dtype == np.bool_ and grid.flags.owndata
    assert attempts == ([(-1, 64)] if volume_storage.sys.platform == "darwin" else [])


def test_grid_bypasses_mappings_for_small_or_object_arrays(monkeypatch):
    from isotome_core import volume_storage

    monkeypatch.setattr(volume_storage, "_MAPPING_MIN_BYTES", 64)
    assert volume_storage.empty_voxel_grid((2, 2, 2)).flags.owndata
    assert volume_storage.empty_voxel_grid((4, 4, 4), dtype=object).flags.owndata
