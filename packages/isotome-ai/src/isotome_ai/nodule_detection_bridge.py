"""Standalone MONAI RetinaNet inference on a VoxPlane HU volume."""
from hashlib import file_digest, sha256
from itertools import product
import json
from math import prod
from pathlib import Path
import sys

import numpy as np


MODEL = "lung_nodule_ct_detection"
# The official MONAI bundle config contains executable Python expressions.
CONFIG_SHA256 = "d8e69c1ac4fa419181d0af3a03d5a6aef7f8f4cb1e46cfecbc4dc6879090cda3"
BUNDLE_REVISION = "9d6622fda0e52be0a4155fed2e0afb9c17bcd80b"
WEIGHTS_SHA256 = "b5e79231466adae93a6fe8e8594029e9add142914e223b879aa0343bb2402d01"
RAS_TO_LPS = np.diag([-1., -1., 1., 1.])


def event(kind, **values):
    print("VOXPLANE_EVENT " + json.dumps(dict(event=kind, **values)), flush=True)


def corners(low, high):
    return np.array(list(product(*zip(low, high))))


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def patient_candidate(box, score, model_lps, source_lps, source_size):
    """Clip to the source FOV in voxel space before forming an LPS bounding box.

    The bundle's RAS reorientation permutes/flips axes, and its spacing
    transform preserves the rotation of the original orthogonal CT grid.
    """
    if (np.shape(box) != (6,) or not np.isfinite(box).all() or np.any(box[3:] < box[:3])
            or not np.isfinite(score) or not 0 <= score <= 1):
        raise ValueError("Invalid RetinaNet prediction")
    voxels = transform(corners(box[:3], box[3:]), np.linalg.solve(source_lps, model_lps))
    lo = np.maximum(voxels.min(axis=0), -0.5)
    hi = np.minimum(voxels.max(axis=0), np.asarray(source_size) - 0.5)
    if np.any(hi <= lo):
        return None
    points = transform(corners(lo, hi), source_lps)
    return dict(box_lps_mm=np.r_[points.min(axis=0), points.max(axis=0)].tolist(),
                center_lps_mm=points.mean(axis=0).tolist(),
                corners_lps_mm=points.tolist(), score=float(score))


def load_source(path):
    import SimpleITK as sitk
    from monai.data import MetaTensor

    source = sitk.ReadImage(str(path), sitk.sitkFloat32)
    pixels = sitk.GetArrayFromImage(source)
    if pixels.ndim != 3 or not np.isfinite(pixels).all():
        raise ValueError("Expected a finite scalar 3D HU volume")
    affine = np.eye(4)
    affine[:3, :3] = np.array(source.GetDirection()).reshape(3, 3) * source.GetSpacing()
    affine[:3, 3] = source.GetOrigin()
    # SimpleITK stores z,y,x in NumPy and returns LPS geometry in x,y,z order.
    image = MetaTensor(pixels.T[None], affine=RAS_TO_LPS @ affine)
    return image, affine, source.GetSize()


# The inference ROI limits activations, but MONAI first resamples the entire
# volume. A 995 x 995 x 697 double-precision affine grid can use 36 GiB.
GRID_LIMIT = 2 * 1024**2


def _grid_blocks(shape, limit):
    """Yield disjoint contiguous tiles, keeping the fastest axes intact when possible."""
    steps = []
    for length in reversed(shape):
        step = min(length, max(1, limit))
        steps.insert(0, step)
        limit //= step
    for start in product(*(range(0, n, step) for n, step in zip(shape, steps))):
        yield tuple(slice(i, min(i + step, n)) for i, step, n in zip(start, steps, shape))


def _resampled_blocks(image, xform, shape):
    import torch
    from monai.networks import to_norm_affine
    from torch.nn import functional as F

    source = image.as_tensor()
    if xform is None:
        for block in _grid_blocks(shape, GRID_LIMIT):
            yield block, source[(0, *block)]
        return

    # The pinned Spacingd uses MONAI's double-precision AffineTransform with
    # reverse indexing. Normalize against the *whole* output once. Generating
    # per-tile affines instead would change interpolation near tile boundaries.
    theta = to_norm_affine(xform[None], source.shape[1:], shape, align_corners=False)
    matrix = theta[:, [2, 1, 0]][:, :, [2, 1, 0, 3]].transpose(1, 2)
    source = source[None].double().contiguous()
    # Use PyTorch's own sample centers, including its singleton-axis behavior.
    identity = torch.eye(4, dtype=torch.float64)
    axes = [F.affine_grid(identity[None, :3], (1, 1, 1, 1, n), align_corners=False)[0, 0, 0, :, 0]
            for n in shape]
    for block in _grid_blocks(shape, GRID_LIMIT):
        z, y, x = (axis[part] for axis, part in zip(axes, block))
        base = torch.empty((len(z), len(y), len(x), 4), dtype=torch.float64)
        base[..., 0] = x
        base[..., 1] = y[:, None]
        base[..., 2] = z[:, None, None]
        base[..., 3] = 1
        grid = torch.bmm(base.view(1, -1, 4), matrix).view(1, len(z), len(y), len(x), 3)
        values = F.grid_sample(source, grid, mode="bilinear", padding_mode="border", align_corners=False)
        yield block, values[0, 0].float()


def _preprocess(image, transform):
    """Keep the verified bundle's orientation, output grid and intensity mapping."""
    import torch
    from monai.data import MetaTensor
    from monai.data.utils import AFFINE_TOL
    from monai.transforms.utils_pytorch_numpy_unification import allclose
    from monai.utils import LazyAttr

    orientation, spacing, scale, ensure = transform.transforms
    oriented = orientation({"image": image})["image"]
    # Lazy spacing needs a recorded operation even in a worker launched with
    # MONAI_TRACE_TRANSFORM=0. Limit this override to the planner.
    with spacing.spacing_transform.sp_resample.trace_transform(True):
        plan = spacing({"image": oriented}, lazy=True)["image"]
    if not isinstance(plan, MetaTensor) or len(plan.pending_operations) != 1:
        raise ValueError("Missing lung model spacing transform")
    shape = tuple(int(n) for n in plan.peek_pending_shape())
    if prod(shape) <= GRID_LIMIT:
        return transform({"image": oriented}, start=1)["image"]

    affine = plan.peek_pending_affine()
    xform = plan.pending_operations[-1][LazyAttr.AFFINE]
    # Spacingd records a lazy transform even when the eager resampler would
    # keep the input unchanged. Honor both comparisons used by SpatialResample.
    if shape == tuple(oriented.shape[1:]) and (
        allclose(oriented.affine, affine, atol=AFFINE_TOL)
        or allclose(xform, np.eye(4), atol=AFFINE_TOL)
    ):
        affine = oriented.affine
        xform = None
    output = torch.empty((1, *shape), dtype=torch.float32)
    for block, value in _resampled_blocks(oriented, xform, shape):
        # Apply the configured scale and clip after the same float32 conversion
        # as the full-volume resampler, without full-size intermediate copies.
        output[(0, *block)] = scale({"image": value[None]})["image"][0]
    result = MetaTensor(output, affine=affine)
    return ensure({"image": result})["image"]


def run(root, request):
    import torch
    import monai
    from monai.bundle import ConfigParser

    bundle = Path(request["bundle"])
    config = (bundle / "configs/inference.json").read_bytes()
    if sha256(config).hexdigest() != CONFIG_SHA256:
        raise ValueError("Unrecognized lung nodule model configuration")
    device = request.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Requested lung nodule compute device is unavailable")

    parser = ConfigParser(json.loads(config))
    parser["device"] = "$torch.device('" + device + "')"
    parser["whether_raw_luna16"] = True
    # SimpleITK supplies a channel-first HU image directly. Keep the bundle's
    # Orientationd, Spacingd, ScaleIntensityRanged and EnsureTyped transforms.
    parser["preprocessing#transforms"] = parser["preprocessing#transforms"][3:]
    image, affine, size = load_source(root / "source.nrrd")
    image = _preprocess(image, parser.get_parsed_content("preprocessing"))
    # Cap the activation memory per window. Avoid padding short axes all the
    # way to the cap when a long, narrow volume needs sliding inference.
    patch = [min(cap, ((n + step - 1) // step) * step)
             for n, step, cap in zip(image.shape[1:], parser["size_divisible"], (192, 192, 96))]
    parser["infer_patch_size"] = patch
    detector = parser.get_parsed_content("detector")
    parser.get_parsed_content("detector_ops")
    with (bundle / "models/model.pt").open("rb") as checkpoint:
        if file_digest(checkpoint, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Unexpected lung nodule model weights")
        checkpoint.seek(0)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    detector.network.load_state_dict(weights, strict=True)
    del weights
    detector.eval()
    event("stage", stage="running")
    sliding = any(n > limit for n, limit in zip(image.shape[1:], patch))
    with torch.inference_mode():
        # The detector accepts a single batch tensor. Its list path builds
        # a second full-size padded volume even for this batch of one.
        batch = image.as_tensor().unsqueeze(0).to(device)
        predictions = detector(batch, use_inferer=sliding)[0]
    event("stage", stage="validating")
    model_lps = RAS_TO_LPS @ image.affine.cpu().numpy()
    candidates = []
    for box, score in zip(predictions["box"].cpu().numpy(), predictions["label_scores"].cpu().numpy(), strict=True):
        candidate = patient_candidate(box, score, model_lps, affine, size)
        if candidate is not None:
            candidates.append(candidate)
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return dict(protocol=1, model=MODEL, coordinate_system="LPS", units="mm",
                device=device, version=monai.__version__, torch_version=str(torch.__version__),
                bundle_version="0.6.10", bundle_revision=BUNDLE_REVISION, checkpoint_sha256=WEIGHTS_SHA256,
                config_sha256=CONFIG_SHA256, infer_patch_size_voxels=patch,
                sliding_window=sliding, sliding_window_overlap=0.25, score_threshold=0.02,
                nms_threshold=0.22, detections_per_image=300, candidates=candidates)


def main():
    mode, directory = sys.argv[1:]
    if mode != "run":
        raise ValueError(f"Unknown worker mode: {mode}")
    root = Path(directory)
    request = json.loads((root / "request.json").read_text(encoding="utf-8"))
    result = run(root, request)
    (root / "result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        traceback.print_exc()
        event("error", reason=str(error))
        sys.exit(1)
