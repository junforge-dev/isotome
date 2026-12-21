"""Physical crop membership, immutable display masks and cancellation."""
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from isotome_core.model.dicom_core import VolumeGeometry
from isotome_core.render_cancellation import render_cancellation
from isotome_core import volume_edit as edits
from isotome_core.volume_view import VolumeViewState, camera_parameters, rotate_drag, view_basis


def geometry(axis):
    directions = [(0, 0, 1), (1, 0, 0)]
    directions.insert(axis, (0, 1, 0))
    if np.linalg.det(directions) > 0:
        directions[axis] = (0, -1, 0)
    return VolumeGeometry(23, 31, 29, .85, .68, 1.24, (-33., 12., 48.), *directions)


SIZE = (640, 480)
POLYGON = ((51, 220), (327, 91), (474, 200), (315, 201), (467, 384), (197, 381))


def projected_centers(g, state):
    camera = camera_parameters(g, state, SIZE)
    ijk = np.indices((g.slice_count, g.rows, g.columns)).reshape(3, -1)
    world = g.voxel_to_patient[:3, :3] @ ijk + g.voxel_to_patient[:3, 3, None]
    xyz = view_basis(state).T @ (world - camera['focal'][:, None])
    x = SIZE[0] / 2 + xyz[0] * SIZE[1] / (2 * camera['scale'])
    y = SIZE[1] / 2 - xyz[1] * SIZE[1] / (2 * camera['scale'])
    return edits.polygon_contains(x, y, np.asarray(POLYGON)).reshape(g.slice_count, g.rows, g.columns)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("mode", ["inside", "outside"])
def test_compact_crop_reuses_only_coincident_projections(axis, mode, monkeypatch):
    g = geometry(axis)
    state = VolumeViewState(pan=(.0625, -.035), zoom=1.24)
    expected = projected_centers(g, state)
    if mode == "inside":
        expected = ~expected
    visited = []
    original = edits.polygon_contains

    def trace(x, y, p):
        visited.append(x.size)
        return original(x, y, p)

    monkeypatch.setattr(edits, "polygon_contains", trace)
    compact = edits.crop_keep_mask(g, state, SIZE, POLYGON, mode, compact=True)
    np.testing.assert_array_equal(compact, expected)
    assert compact.strides[axis] == 0 and not compact.flags.writeable
    assert 0 < sum(visited) <= expected.size // expected.shape[axis]
    normal = edits.crop_keep_mask(g, state, SIZE, POLYGON, mode)
    assert normal.flags.c_contiguous and normal.flags.writeable
    np.testing.assert_array_equal(normal, expected)
    previous = compact.copy()
    previous[::3, ::2, 1::2] = False
    previous.flags.writeable = False
    kept = edits.crop_keep_mask(g, state, SIZE, POLYGON, mode, previous, compact=True)
    np.testing.assert_array_equal(kept, previous & expected)
    again = edits.crop_keep_mask(g, state, SIZE, POLYGON, mode, compact, compact=True)
    assert again.strides[axis] == 0
    np.testing.assert_array_equal(again, expected)
    # A subsequent rotation cannot reuse a mask from the old projection.
    turned = rotate_drag(state, (85, 163), (255, 218), SIZE)
    turned_mask = edits.crop_keep_mask(g, turned, SIZE, POLYGON, "outside", compact, compact=True)
    np.testing.assert_array_equal(turned_mask, expected & projected_centers(g, turned))


@pytest.mark.parametrize("operation", ["crop", "bed"])
def test_cancelled_edit_stops_between_batches(monkeypatch, operation):
    event = Event()
    if operation == "crop":
        g = replace(geometry(1), slice_count=64, rows=128, columns=128)
        state = rotate_drag(VolumeViewState(), (93, 161), (241, 134), SIZE)
        def run():
            edits.crop_keep_mask(g, state, SIZE, POLYGON, "outside")
        name = "polygon_contains"
    else:
        g = geometry(1)
        volume = SimpleNamespace(geometry=g, modality_pixels=np.zeros((23, 31, 29), dtype=np.float32))
        def run():
            edits.bed_keep_mask(volume)
        name = "_labels"
    calls = []
    original = getattr(edits, name)
    def cancel(*args):
        calls.append(1)
        event.set()
        return original(*args)

    monkeypatch.setattr(edits, name, cancel)
    with render_cancellation(event), pytest.raises(InterruptedError):
        run()
    assert 0 < len(calls) <= 3


def test_thin_spacing_does_not_require_an_enormous_erosion_buffer(monkeypatch):
    g = replace(geometry(1), row_spacing=.001)
    volume = SimpleNamespace(geometry=g, modality_pixels=np.zeros((23, 31, 29), dtype=np.float32))
    monkeypatch.setattr(edits, "_box_filter", lambda *_: pytest.fail("opening cannot fit"))
    with pytest.raises(ValueError):
        edits.bed_keep_mask(volume)
