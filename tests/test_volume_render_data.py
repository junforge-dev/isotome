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


@pytest.mark.parametrize("invalid", [0, 12, 28, -1])
def test_finite_mask_keeps_cancellation_granularity_after_padding(monkeypatch, invalid):
    import isotome_core.volume_render_data as module

    values = np.full((8, 5, 2), 100., dtype=np.float32)
    values.flat[invalid] = np.nan
    original = np.isfinite
    sizes = []

    def measure(data, *args, **kwargs):
        if isinstance(data, np.ndarray):
            sizes.append(data.size)
        return original(data, *args, **kwargs)

    monkeypatch.setattr(module, "_CHECK_BLOCK", 12)
    with monkeypatch.context() as patch:
        patch.setattr(np, "isfinite", measure)
        mask = module._finite_mask(values)
    assert sizes and max(sizes) <= 12
    np.testing.assert_array_equal(mask, original(values))


def test_masked_padding_uses_global_bounds_and_checks_cancellation(monkeypatch):
    import isotome_core.volume_render_data as module

    pixels = np.full((8, 5, 2), np.nan, dtype=np.float32)
    pixels[2, 1, 0] = -5000
    pixels[5, 1, 0] = 3555
    monkeypatch.setattr(module, "_CHECK_BLOCK", 12)
    mr = volume(pixels, mr=True, negative=True)
    assert module.masked_padding_parameters(mr, pixels, "ct") == (-5000., 3555., -5001.)
    assert module.masked_padding_parameters(mr, pixels, "pet") == (-5000., 3555., 0.)
    assert module.masked_padding_parameters(mr, pixels, "mr") == (-5000., 3555., 3555.)
    calls = []

    def cancel():
        calls.append(True)
        if len(calls) == 3:
            raise InterruptedError

    monkeypatch.setattr(module, "check_render_cancelled", cancel)
    with pytest.raises(InterruptedError):
        module.masked_padding_parameters(mr, pixels, "ct")
    assert len(calls) == 3


@pytest.mark.parametrize(("mode","masked"), [("ct", True), ("pet", True), ("mr", True), ("ct", False), ("pet", False)])
def test_replacement_and_mask_conversion_do_not_copy_the_whole_grid_at_once(monkeypatch, mode, masked):
    import isotome_core.volume_render_data as module

    pixels = np.arange(135, dtype=np.float32).reshape(5, 3, 9)
    pixels.flat[::11] = np.nan
    before = pixels.copy()
    monkeypatch.setattr(module, "_CHECK_BLOCK", 17)
    original = np.where
    blocks = []

    def observe(condition, *args, **kwargs):
        blocks.append(condition.size)
        return original(condition, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "where", observe)
        result = prepare_volume_data(volume(pixels, mr=mode == "mr"), mode, masked=masked)
    assert all(n <= 17 for n in blocks)
    valid = np.isfinite(before)
    fill = {"ct": -4096., "pet": 0., "mr": 1.}[mode]
    np.testing.assert_array_equal(result.pixels, np.where(valid, before, fill))
    np.testing.assert_array_equal(pixels, before)
    if masked:
        np.testing.assert_array_equal(result.mask_pixels, valid.astype(np.uint8) * 255)
    else:
        assert result.mask_pixels is result.validity is None


@pytest.mark.parametrize("mode", ["ct", "pet"])
def test_fusion_can_stop_during_range_scan_before_allocating_pixels(monkeypatch, mode):
    import isotome_core.volume_render_data as module

    data = np.full((20, 4, 3), np.nan, np.float32)
    data[-1] = 1.5
    monkeypatch.setattr(module, "_CHECK_BLOCK", 16)
    # Start with the validity mask already computed. No second full-size
    # allocation should follow a cancellation during the range scan.
    monkeypatch.setattr(module, "_finite_mask", np.isfinite)
    monkeypatch.setattr(module, "_replace_padding",
                        lambda *args: pytest.fail("cancelled task allocated a new texture"))
    checked = []

    def check():
        checked.append(True)
        if len(checked) == 2:
            raise InterruptedError

    monkeypatch.setattr(module, "check_render_cancelled", check)
    with pytest.raises(InterruptedError):
        prepare_volume_data(volume(data), mode)


@pytest.mark.parametrize("size", [3, 7, 80, 8192])
def test_fusion_extrema_cover_sparse_and_empty_blocks_without_infinities(monkeypatch, size):
    import isotome_core.volume_render_data as module

    monkeypatch.setattr(module, "_CHECK_BLOCK", size)
    data = np.full((10, 5, 4), np.nan, np.float32)
    data.flat[1:5] = -np.inf
    data.flat[23] = -50000000
    data.flat[80:95] = -5
    data.flat[112] = np.inf
    data.flat[-2] = -2
    before = data.copy()
    result = prepare_volume_data(volume(data), "ct")
    assert result.valid_range == (-50000000., -2.)
    fill = np.nextafter(np.float32(-50000000), np.float32(-np.inf))
    np.testing.assert_array_equal(result.pixels, np.where(np.isfinite(data), data, fill))
    pet = prepare_volume_data(volume(data), "pet")
    np.testing.assert_array_equal(pet.pixels, np.where(np.isfinite(data), data, 0.))
    np.testing.assert_array_equal(data, before)


@pytest.mark.parametrize("padding", ["ct", "pet"])
def test_fusion_preview_checks_range_without_a_full_validity_grid(monkeypatch, padding):
    import isotome_core.volume_render_data as module

    pixels = np.full((19, 3, 5), -4096., np.float32)
    pixels[1, 2, 2] = -50000000.
    pixels[-2, 2, 3] = 6932.
    monkeypatch.setattr(module, "_CHECK_BLOCK", 17)
    sizes = []
    original = np.isfinite

    def measure(data, *args, **kwargs):
        if isinstance(data, np.ndarray):
            sizes.append(data.size)
        return original(data, *args, **kwargs)

    bounds = (-50000000., 6932.) if padding == "ct" else None
    fill = np.nextafter(np.float32(-50000000), np.float32(-np.inf)) if padding == "ct" else 0.
    with monkeypatch.context() as patch:
        patch.setattr(np, "isfinite", measure)
        assert module.fusion_padding_parameters(pixels, padding) == (bounds, None)
        pixels.flat[13] = np.inf
        pixels.flat[47] = -np.inf
        pixels[-2, 2, 2] = np.nan
        pixels.flags.writeable = False
        assert module.fusion_padding_parameters(pixels, padding) == (bounds, fill)
        assert sizes and max(sizes) <= 17
    with pytest.raises(ValueError):
        module.fusion_padding_parameters(np.full_like(pixels, np.nan), padding)
    if padding == "ct":
        valid = np.full_like(pixels, np.finfo(np.float32).min)
        assert module.fusion_padding_parameters(valid, padding)[1] is None
        valid[-1] = np.nan
        with pytest.raises(ValueError):
            module.fusion_padding_parameters(valid, padding)


def test_fusion_preview_checks_cancellation_before_each_block(monkeypatch):
    import isotome_core.volume_render_data as module

    data = np.zeros((3, 5, 4), dtype=np.float32)
    monkeypatch.setattr(module, "_CHECK_BLOCK", 10)
    checks = []

    def cancel():
        checks.append(True)
        if len(checks) == 4:
            raise InterruptedError

    monkeypatch.setattr(module, "check_render_cancelled", cancel)
    with pytest.raises(InterruptedError):
        module.fusion_padding_parameters(data, "ct")
