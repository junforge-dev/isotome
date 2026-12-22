"""Bound the lung model's grid independently of the detector's inference patches."""
from math import prod
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from isotome_ai import nodule_detection_bridge as bridge


@pytest.mark.parametrize(("shape", "limit"), [
    ((3, 5, 7), 1), ((3, 5, 7), 6), ((3, 5, 7), 10), ((3, 5, 7), 35),
    ((3, 5, 7), 40), ((3, 5, 7), 104), ((3, 5, 7), 105), ((1, 1, 1), 4),
])
def test_grid_blocks_cover_every_voxel_once_in_source_order(shape, limit):
    volume = np.arange(prod(shape)).reshape(shape)
    chunks = [volume[block] for block in bridge._grid_blocks(shape, limit)]
    assert all(0 < chunk.size <= limit for chunk in chunks)
    np.testing.assert_array_equal(np.concatenate([chunk.ravel() for chunk in chunks]), volume.ravel())


def test_wide_field_grid_stays_bounded_without_allocating_a_volume():
    shape = (995, 995, 697)
    sizes = [prod(s.stop - s.start for s in block) for block in bridge._grid_blocks(shape, bridge.GRID_LIMIT)]
    assert max(sizes) <= bridge.GRID_LIMIT <= 2 * 1024**2
    assert sum(sizes) == 690_047_425


@pytest.mark.parametrize("trace", ["0", "1"])
def test_preprocessed_model_inputs_match_original_bundle(tmp_path, trace):
    python = os.environ.get("ISOTOME_TEST_NODULE_PYTHON")
    if not python:
        pytest.skip("Set ISOTOME_TEST_NODULE_PYTHON and ISOTOME_TEST_NODULE_BUNDLE for the managed runtime")
    subprocess.run(
        [python, "-IB", str(Path(__file__).with_name("compare_nodule_inputs.py")),
         str(Path(bridge.__file__).resolve()), os.environ["ISOTOME_TEST_NODULE_BUNDLE"]],
        cwd=tmp_path, check=True, timeout=180, env={**os.environ, "MONAI_TRACE_TRANSFORM": trace},
    )
