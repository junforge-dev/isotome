"""Bound 3D preparation scratch space without changing the handling of invalid voxels."""
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from isotome_core.volume_render_data import prepare_volume_data, volume_data_key


def volume(data, *, mr=False, negative=False):
    geometry = SimpleNamespace(slice_count=data.shape[0], rows=data.shape[1], columns=data.shape[2],
                               column_spacing=1, row_spacing=1, slice_spacing=2)
    meta = SimpleNamespace(mr_parameters={} if mr else None,
                           photometric_interpretation="MONOCHROME1" if negative else "MONOCHROME2")
    return SimpleNamespace(modality_pixels=data, geometry=geometry, representative_instance_meta=meta)


def test_render_key_only_reuses_live_voxel_storage(monkeypatch):
    import isotome_core.volume_render_data as render_data

    # Simulate a recycled array address independently of the Python allocator.
    monkeypatch.setattr(render_data, "id", lambda _: 17, raising=False)
    pixels = np.full((2, 3, 4), 10., dtype=np.float32)
    original = ref(pixels)
    first = volume_data_key(volume(pixels))
    cached = {first[0]: 10}
    assert cached[volume_data_key(volume(pixels))[0]] == 10
    assert first == volume_data_key(volume(pixels))
    assert first != volume_data_key(volume(pixels, mr=True))
    assert first != volume_data_key(volume(pixels, negative=True))
    assert first != volume_data_key(volume(pixels.copy()))
    del pixels
    assert original() is None
    current = np.full((2, 3, 4), 20., dtype=np.float32)
    replacement = volume_data_key(volume(current))
    assert first != replacement
    assert cached[first[0]] == 10 and replacement[0] not in cached
    assert replacement == volume_data_key(volume(current))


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


@pytest.mark.parametrize("mode,fill", [("ct", -5011.), ("pet", 0.)])
def test_masked_scalar_texture_preserves_fill_visibility_and_source(mode, fill):
    original = np.array([[[-5010., np.nan, 0.], [50., -4096., -3000.]]], dtype=np.float64)
    source = original[:, :, ::-1]
    before = source.copy()
    result = prepare_volume_data(volume(source), mode, masked=True)
    valid = np.isfinite(before)
    assert result.valid_range == (-5010., 50.)
    assert result.pixels.flags.c_contiguous and result.pixels.dtype == np.float32
    np.testing.assert_array_equal(result.pixels, np.where(valid, before, fill))
    np.testing.assert_array_equal(result.validity, valid)
    np.testing.assert_array_equal(result.mask_pixels, valid.astype(np.uint8) * 255)
    assert result.mask_pixels.dtype == np.uint8
    np.testing.assert_array_equal(source, before)
    # Fusion relies on its established fill-only convention.
    fusion = prepare_volume_data(volume(source), mode)
    np.testing.assert_array_equal(fusion.pixels, result.pixels)
    assert fusion.mask_pixels is None and fusion.validity is None


@pytest.mark.parametrize("minimum", [-950., -4096., -50_000_000.])
def test_fused_ct_payload_identifies_padding_separately_from_the_source_minimum(minimum):
    pixels = np.array([[[minimum, 20., np.nan, np.inf, -np.inf]]], dtype=np.float32)
    before = pixels.copy()
    result = prepare_volume_data(volume(pixels), "ct")
    assert result.valid_range == (minimum, 20.)
    assert result.pixels.dtype == np.float32
    assert result.mask_pixels is None and result.validity is None
    assert result.pixels.min() < minimum and np.isfinite(result.pixels).all()
    np.testing.assert_array_equal(result.pixels[0, 0, :2], [minimum, 20.])
    np.testing.assert_array_equal(result.pixels[0, 0, 2:], np.full(3, result.pixels.min()))
    np.testing.assert_array_equal(pixels, before)


def test_fused_ct_rejects_padding_that_cannot_be_distinguished_from_valid_pixels():
    pixels = np.array([[[np.finfo(np.float32).min, np.nan]]], dtype=np.float32)
    with pytest.raises(ValueError):
        prepare_volume_data(volume(pixels), "ct")


@pytest.mark.parametrize("mode", ["ct", "pet", "mr"])
@pytest.mark.parametrize("invalid", [np.inf, -np.inf])
def test_masked_texture_never_turns_infinity_into_visible_data(mode, invalid):
    source = np.array([[[2., np.nan, invalid]]], dtype=np.float32)
    with pytest.raises(ValueError):
        prepare_volume_data(volume(source, mr=mode == "mr"), mode, masked=True)


def test_masked_texture_reuses_single_validity_grid_across_block_boundary(monkeypatch):
    import isotome_core.volume_render_data as module

    pixels = np.full((5, 7, 3), 100., dtype=np.float32)
    monkeypatch.setattr(module, "_CHECK_BLOCK", 21)
    plain = prepare_volume_data(volume(pixels), "ct", masked=True)
    assert plain.pixels is pixels and plain.mask_pixels is None and plain.validity is None
    pixels[3, 0, 0] = np.nan
    original = module._finite_mask
    grids = []

    def observe(source):
        grids.append(original(source))
        return grids[-1]

    monkeypatch.setattr(module, "_finite_mask", observe)
    result = prepare_volume_data(volume(pixels), "ct", masked=True)
    assert len(grids) == 1 and result.validity is grids[0]
    np.testing.assert_array_equal(result.validity, np.isfinite(pixels))
    np.testing.assert_array_equal(result.mask_pixels, np.isfinite(pixels) * 255)
    assert result.pixels[3, 0, 0] == -4096.


@pytest.mark.parametrize("mode", ["ct", "mr", "pet"])
def test_empty_and_fully_padded_grids_cannot_be_rendered(mode):
    for shape in ((3, 0, 4), (3, 7, 4)):
        source = volume(np.full(shape, np.nan, dtype=np.float32), mr=mode == "mr")
        with pytest.raises(ValueError):
            prepare_volume_data(source, mode, masked=True)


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
