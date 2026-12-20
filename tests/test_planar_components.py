"""4-connected masks used by planar water QA and region edits."""
from collections import deque

import numpy as np
import pytest

from isotome_core import connected_components as cc
from isotome_core import water_qa


def flood_labels(mask):
    result = np.zeros(mask.shape, dtype=np.int32)
    label = 0
    for row, col in zip(*np.nonzero(mask)):
        if result[row, col]:
            continue
        label += 1
        result[row, col] = label
        queue = deque([(row, col)])
        while queue:
            y, x = queue.popleft()
            for i, j in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= i < mask.shape[0] and 0 <= j < mask.shape[1] and mask[i, j] and not result[i, j]:
                    result[i, j] = label
                    queue.append((i, j))
    return result


def test_water_qa_can_locate_a_disk_without_initializing_a_volume_backend(monkeypatch):
    def unexpected(mask):
        pytest.fail("simple 2D water masks should not load VTK")

    monkeypatch.setattr(cc, "_vtk_components_2d", unexpected)
    y, x = np.ogrid[:512, :512]
    pixels = np.where((x - 210)**2 + (y - 285)**2 <= 137**2, 0., -1000.)
    disk = water_qa.detect_water_phantom(pixels, (1., 1.))
    assert (disk.column, disk.row, disk.radius_mm) == pytest.approx((210., 285., 137.), abs=1.)


def test_small_phantom_with_inserts_stays_on_the_planar_path(monkeypatch):
    def unexpected(mask):
        pytest.fail("small low-complexity masks should not load VTK")

    monkeypatch.setattr(cc, "_vtk_components_2d", unexpected)
    y, x = np.ogrid[:96, :96]
    mask = (x - 48)**2 + (y - 48)**2 <= 44**2
    for center in (30, 48, 66):
        mask[((x - center) / 6)**2 + ((y - 48) / 18)**2 < 1] = False
    np.testing.assert_array_equal(cc.label_components_2d(mask), flood_labels(mask))


@pytest.mark.parametrize("shape", [(1, 1), (1, 13), (17, 1), (4, 4), (23, 31), (91, 14)])
def test_scanline_labels_match_flood_fill_including_reversed_strides(shape):
    rng = np.random.default_rng(57)
    for density in (0, .12, .35, .5, .68, .85, 1):
        mask = rng.random(shape) < density
        for a in (mask, mask[::-1, ::-1], mask.T):
            result = cc.label_components_2d(a)
            assert result.dtype == np.int32
            np.testing.assert_array_equal(result, flood_labels(a))


@pytest.mark.parametrize("mask", [
    np.indices((64, 64)).sum(axis=0) % 2 == 0,
    np.indices((256, 256)).sum(axis=0) % 2 == 0,
    np.zeros((2048, 2048), dtype=bool),
    np.ones((8, 8), dtype=np.uint8),
])
def test_large_fragmented_or_numeric_masks_keep_the_accelerated_path(monkeypatch, mask):
    expected = np.full(mask.shape, 23, dtype=np.int32)
    monkeypatch.setattr(cc, "_vtk_components_2d", lambda _: expected)
    assert cc.label_components_2d(mask) is expected


def test_fragmented_mask_without_optional_modules(monkeypatch):
    import sys

    def missing(mask):
        raise ImportError

    monkeypatch.setattr(cc, "_vtk_components_2d", missing)
    monkeypatch.setitem(sys.modules, "scipy.ndimage", None)
    mask = np.indices((128, 128)).sum(axis=0) % 2 == 0
    mask[50::7, :] = True
    np.testing.assert_array_equal(cc.label_components_2d(mask), flood_labels(mask))
