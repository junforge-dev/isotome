"""2D connected-component labeling without hard-wiring UI or rendering backends."""
from __future__ import annotations

import numpy as np


def _vtk_components_2d(mask: np.ndarray) -> np.ndarray:
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkImagingMorphological import vtkImageConnectivityFilter

    data = np.ascontiguousarray(mask, dtype=np.uint8)
    image = vtkImageData()
    image.SetDimensions(data.shape[1], data.shape[0], 1)
    image.GetPointData().SetScalars(numpy_to_vtk(data.ravel(), deep=False))
    regions = vtkImageConnectivityFilter()
    regions.SetInputData(image)
    regions.SetScalarRange(1, 1)
    regions.SetLabelScalarTypeToInt()
    regions.SetExtractionModeToAllRegions()
    regions.Update()
    return vtk_to_numpy(regions.GetOutput().GetPointData().GetScalars()).reshape(data.shape).copy()


def _pure_python_components_2d(mask: np.ndarray) -> np.ndarray:
    """Scanline 4-connected component labeling using only NumPy + Python stdlib."""
    binary = np.asarray(mask, dtype=bool)
    height, width = binary.shape
    labels = np.zeros((height, width), dtype=np.int32)
    if not np.any(binary):
        return labels

    parent: list[int] = [0]
    row_runs: list[list[tuple[int, int, int]]] = []
    next_label = 1

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> int:
        ra, rb = find(a), find(b)
        if ra == rb:
            return ra
        if ra < rb:
            parent[rb] = ra
            return ra
        parent[ra] = rb
        return rb

    for y in range(height):
        row = binary[y]
        if not np.any(row):
            row_runs.append([])
            continue
        padded = np.empty(width + 2, dtype=np.uint8)
        padded[0] = 0
        padded[-1] = 0
        padded[1:-1] = row
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        prev_runs = row_runs[-1] if row_runs else []
        prev_idx = 0
        prev_count = len(prev_runs)
        current_runs: list[tuple[int, int, int]] = []

        for s, e in zip(starts.tolist(), ends.tolist()):
            while prev_idx < prev_count and prev_runs[prev_idx][1] <= s:
                prev_idx += 1
            lbl = 0
            k = prev_idx
            while k < prev_count and prev_runs[k][0] < e:
                plbl = prev_runs[k][2]
                lbl = plbl if lbl == 0 else union(lbl, plbl)
                k += 1
            if lbl == 0:
                lbl = next_label
                parent.append(lbl)
                next_label += 1
            current_runs.append((s, e, lbl))
            if k > prev_idx:
                prev_idx = k - 1
        row_runs.append(current_runs)

    # Remap equivalence classes sequentially 1..K
    remap = [0] * next_label
    seq = 0
    for idx in range(1, next_label):
        root = find(idx)
        if remap[root] == 0:
            seq += 1
            remap[root] = seq
        remap[idx] = remap[root]

    for y, runs in enumerate(row_runs):
        for s, e, lbl in runs:
            labels[y, s:e] = remap[lbl]
    return labels


def label_components_2d(mask: np.ndarray) -> np.ndarray:
    """Return an int32 array of 4-connected foreground components (0=background, 1..N)."""
    binary = np.ascontiguousarray(mask, dtype=np.uint8)
    try:
        return _vtk_components_2d(binary)
    except ImportError:
        pass
    try:
        from scipy.ndimage import label as scipy_label
        labeled, _ = scipy_label(binary)
        return np.asarray(labeled, dtype=np.int32)
    except ImportError:
        pass
    return _pure_python_components_2d(binary)
