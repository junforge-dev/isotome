"""Check PET projection intensities and the patient coordinates used by the locator."""
from dataclasses import replace
from itertools import permutations, product
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from isotome_core.model.dicom_core import VolumeGeometry
from isotome_core.mpr_reslicer import MprReslicer
from isotome_core.pet_reconstruction import PetReconstructor


def volume(pixels, spacing, *, origin=(0., 0., 0.)):
    geometry = VolumeGeometry(
        *pixels.shape, row_spacing=spacing, column_spacing=.875, slice_spacing=.75,
        origin_patient=origin, slice_index_direction_patient=(0., 0., 1.),
        row_index_direction_patient=(0., 1., 0.), column_index_direction_patient=(1., 0., 0.))
    return SimpleNamespace(geometry=geometry, modality_pixels=pixels)


@pytest.mark.parametrize("rows,spacing", [
    (16, 3.23), (32, 3.1), (64, 1.1), (128, 4.06), (128, 2.4), (256, 4.1), (9, .625),
])
def test_axial_pet_mip_preserves_single_voxel_peaks_and_their_depth(rows, spacing):
    # The physical extent divided by the computed navigation spacing can be
    # one ULP above the integer number of intervals. Never insert an extra ray sample.
    pixels = np.zeros((3, rows, 7), np.float32)
    indices = [0, 1, rows // 2 - 1, rows // 2, rows - 2, rows - 1]
    pixels[1, indices, np.arange(len(indices))] = np.arange(1, 7) * 10
    pixels[2, :, 6] = np.nan
    source = volume(pixels, spacing)
    image, peaks = PetReconstructor(None, None)._full_mip(source)
    assert image.slice_count == rows
    np.testing.assert_array_equal(image.modality_pixels, np.fmax.reduce(pixels[::-1], axis=1))
    expected = np.column_stack([np.arange(len(indices)) * .875, np.array(indices) * spacing,
                                np.full(len(indices), .75)])
    np.testing.assert_allclose(peaks[1, :6], expected, rtol=0, atol=.0001)
    assert np.isnan(peaks[0, 6]).all()


def test_orthogonal_pet_maximum_never_interpolates_across_a_missing_voxel():
    rng = np.random.default_rng(981)
    pixels = rng.random((267, 128, 128), dtype=np.float32) * 16
    pixels[0, :, 0] = np.nan
    pixels[1::3, ::2, 10] = np.nan
    source = volume(pixels, 5.46875)
    source.geometry = replace(source.geometry, slice_spacing=3.27)
    image, peaks = PetReconstructor(None, None)._full_mip(source)
    np.testing.assert_array_equal(image.modality_pixels, np.fmax.reduce(pixels[::-1], axis=1))
    assert np.isnan(peaks[-1, 0]).all()
    valid = np.isfinite(image.modality_pixels)
    expected_y = np.where(np.isfinite(pixels), pixels, -np.inf).argmax(axis=1)[::-1] * 5.46875
    np.testing.assert_allclose(peaks[:, :, 1][valid], expected_y[valid], rtol=0, atol=.0001)


def test_signed_patient_axes_preserve_negative_values_padding_ties_and_source():
    # Each orientation represents the same field in patient coordinates.
    data = np.arange(7*6*5, dtype=np.float32).reshape(7, 6, 5) - 400
    data[1, 1, 2] = data[1, 3, 2] = 30
    data[4, :, 3] = np.nan
    data[5, 2, 1] = np.inf
    expected = np.where(np.isfinite(data), data, np.nan)
    indices = np.where(np.isfinite(data), data, -np.inf).argmax(axis=1)[::-1]
    valid = np.isfinite(data).any(axis=1)[::-1]
    renderer = PetReconstructor(None, None)
    for axes in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            directions = np.eye(3)[::-1][list(axes)] * np.array(signs)[:, None]
            if np.linalg.det(directions) > 0:
                continue
            pixels = data.transpose(axes)[tuple(slice(None, None, step) for step in signs)]
            spacing = np.asarray([3.27, 4.06, 2.1])[list(axes)]
            start = np.array([5., -9., 17.])
            offset = np.where(np.asarray(signs)<0, (np.asarray(pixels.shape)-1)*spacing, 0)
            g = VolumeGeometry(*pixels.shape, *spacing[[1, 2, 0]], tuple(start-offset @ directions),
                               *map(tuple, directions))
            image, peaks = renderer._full_mip(SimpleNamespace(geometry=g, modality_pixels=pixels))
            np.testing.assert_array_equal(image.modality_pixels, np.fmax.reduce(expected[::-1], axis=1))
            row, col = np.indices(valid.shape)
            coords = start + np.stack([col*2.1, indices*4.06, (6-row)*3.27], axis=-1)
            np.testing.assert_allclose(peaks[valid], coords[valid], rtol=0, atol=1e-5)
            assert np.isnan(peaks[~valid]).all()
            assert not np.shares_memory(image.modality_pixels, pixels)


def test_mip_honors_cancellation():
    cancel = Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        PetReconstructor(None, None)._full_mip(volume(np.zeros((7, 3, 8), np.float32), 1.), cancel_event=cancel)


def test_desktop_can_request_a_budget_for_new_mip_grids_without_changing_other_clients(monkeypatch):
    data = np.zeros((3600, 5, 11), np.float32)
    data[1800, 2, 6] = 17.
    source = volume(data, 3.27)
    assert PetReconstructor(None, None)._full_mip(source)[0].geometry.rows == 1024
    sampling = MprReslicer(4096, max_output_pixels=2**21)
    renderer = PetReconstructor(None, None, reslicer=sampling)
    def unexpected(*args, **kwargs):
        pytest.fail("An exact full-resolution PET projection needs no interpolated plane")
    monkeypatch.setattr(sampling, "_sample_plane", unexpected)
    frame, peaks = renderer._full_mip(source)
    assert frame.geometry.rows == 3600
    assert frame.modality_pixels[1799, 6] == 17
    np.testing.assert_allclose(peaks[1799, 6], [5.25, 6.54, 1350.], rtol=0, atol=1e-5)


@pytest.mark.parametrize("case", ["oblique", "preview", "limited"])
def test_non_native_mip_preserves_physical_sampling(case, monkeypatch):
    pixels = np.arange(149*73*11, dtype=np.float32).reshape(149, 73, 11)
    source = volume(pixels, 2., origin=(23., -31., -18.))
    if case == "oblique":
        source.geometry = replace(source.geometry, row_index_direction_patient=(-.6, .8, 0.),
                                  column_index_direction_patient=(.8, .6, 0.))
    renderer = PetReconstructor(None, None)
    if case == "limited":
        renderer.reslicer = MprReslicer(80)
    original = renderer.reslicer._sample_plane
    offsets = []

    def record(volume, geometry, navigation_offset_mm=0.):
        offsets.append(navigation_offset_mm)
        return original(volume, geometry, navigation_offset_mm)

    monkeypatch.setattr(renderer.reslicer, "_sample_plane", record)
    image, peaks = renderer._full_mip(source, preview=case == "preview")
    g = image.geometry
    count = min(64, image.slice_count) if case == "preview" else image.slice_count
    expected = np.linspace(g.navigation_origin_offset, -g.navigation_origin_offset, count)
    np.testing.assert_allclose(offsets, expected, atol=1e-10, rtol=0)
    reference = np.fmax.reduce([original(source, g, d) for d in expected])
    np.testing.assert_array_equal(image.modality_pixels, reference)
    np.testing.assert_array_equal(np.isfinite(peaks).all(-1), np.isfinite(reference))
