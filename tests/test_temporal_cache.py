"""A 4D cache must not change values, geometry, identity checks or the volume budget."""
from dataclasses import replace
import gc
import weakref

import numpy as np
import pytest

from tests.test_source_integrity import scan, write_ct
from isotome_core.model.ui_models import DicomPhaseRecord
from isotome_core.volume_manager import VolumeManager, VolumeBuildError


@pytest.fixture
def temporal(tmp_path):
    groups = []
    for identifier in range(1, 11):
        paths = [write_ct(tmp_path / f"phase-{identifier}-{z}", z, value=identifier * 17 + z - 100)
                 for z in range(3)]
        series = scan(paths).series[0]
        groups.append(DicomPhaseRecord(identifier, series.instances))
    return replace(series, phases=tuple(groups))


def tracked(manager, monkeypatch):
    original = manager._build_volume
    builds = []

    def build(*args, **kwargs):
        full = original(*args, **kwargs)
        builds.append(full.fingerprint)
        return full

    monkeypatch.setattr(manager, "_build_volume", build)
    return builds


@pytest.mark.parametrize("compact", [True, False])
def test_repeated_cycle_and_reverse_seek_keep_exact_values(temporal, monkeypatch, compact):
    phase_bytes = 3 * 16 * 4
    limit = 6 * phase_bytes
    manager = VolumeManager(maximum_cache_bytes=limit, compact_ct_phases=compact)
    calls = tracked(manager, monkeypatch)
    identity = {}
    for _ in range(2):
        for index in range(1, 11):
            v = manager.get_or_build(temporal, index)
            assert v is manager.get_volume(temporal.series_instance_uid, index)
            assert v is manager.get_or_build(temporal, index)
            assert v.modality_pixels.dtype == np.float32
            assert v.fingerprint == identity.setdefault(index, v.fingerprint) and v.fingerprint
            np.testing.assert_array_equal(v.modality_pixels[:, 0, 0], np.arange(3) + index * 17 - 100)
            assert 0 < manager.cache_bytes <= limit
    assert len(calls) == (10 if compact else 20)
    for index in range(10, 0, -1):
        v = manager.get_or_build(temporal, index)
        assert v.fingerprint == identity[index]
        assert v.geometry.slice_count == 3 and v.modality_pixels[2, 1, 3] == index * 17 - 98
        assert manager.cache_bytes <= limit
    if compact:
        assert len(calls) == 10
    current = weakref.ref(v.modality_pixels)
    manager.clear_cache()
    assert manager.cache_bytes == 0 and manager.get_volume(temporal.series_instance_uid, 1) is None
    assert current() is not None  # A live pane can still own the grid.
    del v
    gc.collect()
    assert current() is None


def test_cached_phase_still_checks_each_source(temporal):
    manager = VolumeManager(maximum_cache_bytes=6*3*16*4, compact_ct_phases=True)
    for index in range(1, 11):
        manager.get_or_build(temporal, index)
    source = temporal.phases[0].instances[-1].path
    with source.open("ab") as stream:
        stream.write(b"\x00\x00")
    with pytest.raises(VolumeBuildError):
        manager.get_or_build(temporal, 1)
    source.unlink()
    with pytest.raises(OSError):
        manager.get_or_build(temporal, 1)


@pytest.mark.parametrize("special", [
    -0., np.nan, np.inf, -np.inf, 32768., -32769., .5, 1e-7, 1e32
])
def test_never_narrow_a_phase_with_one_inexact_value(temporal, special):
    from isotome_core.volume_manager import _CompactCTPhase

    v = VolumeManager().get_or_build(temporal, 1)
    a = np.zeros((5, 512, 512), np.float32)
    a[-1, -1, -1] = special
    original = a.view(np.uint32).copy()
    a.flags.writeable = False
    assert _CompactCTPhase.try_pack(replace(v, modality_pixels=a), 10, 6*a.nbytes) is None
    np.testing.assert_array_equal(a.view(np.uint32), original)


def test_phase_eligibility_and_exact_signed_bounds(temporal):
    from isotome_core.volume_manager import _CompactCTPhase

    v = VolumeManager().get_or_build(temporal, 1)
    a = np.arange(-32768, 32768, dtype=np.float32).reshape(16, 64, 64)
    a.flags.writeable = False
    v = replace(v, modality_pixels=a)
    budget = 6 * a.nbytes
    packed = _CompactCTPhase.try_pack(v, 10, budget)
    expanded = packed.expand()
    assert expanded.geometry is v.geometry and expanded.fingerprint == v.fingerprint
    assert expanded.modality_pixels.dtype == np.float32 and expanded.modality_pixels.flags.c_contiguous
    np.testing.assert_array_equal(a.view(np.uint32), expanded.modality_pixels.view(np.uint32))
    for other in (replace(v, source_pixels=a), replace(v, suv_pixels=a),
                  replace(v, modality_pixels=a[:, ::-1]), replace(v, modality_pixels=a.astype("f8"))):
        assert _CompactCTPhase.try_pack(other, 10, budget) is None
    assert _CompactCTPhase.try_pack(v, 10, budget-1) is None
    assert _CompactCTPhase.try_pack(v, 10, 10*a.nbytes) is None


def test_cancelled_restore_can_retry_without_partially_published_data(temporal, monkeypatch):
    from threading import Event
    from isotome_core.render_cancellation import render_cancellation
    from isotome_core.volume_manager import _CompactCTPhase

    v = VolumeManager().get_or_build(temporal, 1)
    pixels = np.ones((9, 512, 512), np.float32)
    large = replace(v, modality_pixels=pixels)
    packed = _CompactCTPhase.try_pack(large, 10, 6*pixels.nbytes)
    cancel = Event()
    cancel.set()
    with render_cancellation(cancel):
        with pytest.raises(InterruptedError):
            _CompactCTPhase.try_pack(large, 10, 6*pixels.nbytes)
        with pytest.raises(InterruptedError):
            packed.expand()
    np.testing.assert_array_equal(packed.expand().modality_pixels, pixels)

    def no_space(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr("isotome_core.volume_manager._allocate_volume", no_space)
    assert _CompactCTPhase.try_pack(large, 10, 6*pixels.nbytes) is None


def test_compact_grid_storage_survives_only_while_referenced(temporal):
    import mmap
    import sys
    from isotome_core.volume_manager import _CompactCTPhase

    manager = VolumeManager(maximum_cache_bytes=6 * 3 * 16 * 4, compact_ct_phases=True)
    full = manager.get_or_build(temporal, 1)
    entry = manager._volumes_by_series_uid[temporal.series_instance_uid, 1]
    assert isinstance(entry, _CompactCTPhase)
    for grid in (entry.stored.modality_pixels, entry.expand().modality_pixels):
        # Many small phase buffers together can consume a whole study budget.
        # Ordinary single volumes keep their current allocation threshold.
        if sys.platform == "darwin":
            assert isinstance(grid.base, mmap.mmap)
        else:
            assert grid.flags.owndata
    assert full.modality_pixels.flags.owndata
    plane = entry.stored.modality_pixels[:, 1]
    stored = weakref.ref(entry.stored.modality_pixels)
    manager.clear_cache()
    del entry
    gc.collect()
    assert stored() is not None and plane[-1, 1] == -81
    del plane
    gc.collect()
    assert stored() is None
