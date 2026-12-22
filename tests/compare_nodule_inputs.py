"""Run with the optional managed Python. The core test environment does not require Torch."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from monai.bundle import ConfigParser
from monai.data import MetaTensor
from monai.apps.detection.utils.detector_utils import preprocess_images


def pipeline(bridge, root):
    config = (root / "configs/inference.json").read_bytes()
    if sha256(config).hexdigest() != bridge.CONFIG_SHA256:
        raise ValueError("Unrecognized bundle configuration")
    parser = ConfigParser(json.loads(config))
    parser["whether_raw_luna16"] = True
    parser["preprocessing#transforms"] = parser["preprocessing#transforms"][3:]
    return parser.get_parsed_content("preprocessing")


def compare(bridge, transform):
    rng = np.random.default_rng(4482)
    rotate, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    tilt = np.array([[1, 0, 0], [0, .75, -np.sqrt(7)/4], [0, np.sqrt(7)/4, .75]])
    oriented = np.array([[0, -1, 0], [0, 0, 1], [1, 0, 0]])
    for shape, spacing, axes in (
        ((13, 16, 9), (1.367188, 1.367188, 3.75), np.diag([-1, -1, 1])),
        ((17, 11, 19), (.7, .91, 1.99), rotate),
        ((11, 10, 13), (1.9, 2., 1.), oriented),
        ((11, 15, 9), (.703125, .703125, 1.25), np.eye(3)),
        ((13, 16, 129), (.703125, .703125, 1.2512), np.eye(3)),
        ((13, 16, 129), (.703125, .703125, 1.2513), tilt),
        ((13, 16, 129), (.703125, .703125, 1.2514), np.eye(3)),
        ((16, 32, 8), (.703125, .703125, 1.25), np.eye(3)),
        ((1, 17, 13), (1.2, .64, 2.25), np.eye(3)),
        ((7, 8, 9), (.24, .32, .66), np.eye(3)),
    ):
        affine = np.eye(4)
        affine[:3, :3] = axes * np.asarray(spacing)
        affine[:3, 3] = [-287.123, 102.25, -315.2]
        values = rng.uniform(-1275, 430, size=(1, *shape)).astype(np.float32)
        values.ravel()[:6] = [-1024, -1023.9998, 0, 299.999, 300, 3000]
        image = MetaTensor(values, affine=affine)
        expected = transform({"image": image.clone()})["image"]
        for limit in (37, 1421, 4 * 1024**2):
            with patch.object(bridge, "GRID_LIMIT", limit):
                actual = bridge._preprocess(image.clone(), transform)
            assert actual.dtype == expected.dtype == torch.float32
            assert not actual.pending_operations
            torch.testing.assert_close(actual.affine, expected.affine, atol=0, rtol=0)
            torch.testing.assert_close(actual.as_tensor(), expected.as_tensor(), atol=0, rtol=0)
        old, sizes = preprocess_images([expected.as_tensor()], 3, (16, 16, 8))
        batch, original = preprocess_images(actual.as_tensor().unsqueeze(0), 3, (16, 16, 8))
        assert [tuple(s) for s in sizes] == [tuple(s) for s in original]
        torch.testing.assert_close(batch, old, atol=0, rtol=0)
        print("Identical input", shape, tuple(expected.shape), flush=True)


if __name__ == "__main__":
    spec = spec_from_file_location("bridge", sys.argv[1])
    worker = module_from_spec(spec)
    spec.loader.exec_module(worker)
    compare(worker, pipeline(worker, Path(sys.argv[2])))
