"""2D and 3D connected-component labeling without hard-wiring UI or rendering backends."""
from __future__ import annotations

from array import array

import numpy as np

from isotome_core.errors import IsotomeValueError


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


def _bounded_runs_2d(mask: np.ndarray) -> list[list[tuple[int, int]]] | None:
    """Extract short lists of horizontal runs without loading a volume backend."""
    if mask.ndim != 2 or mask.dtype != np.bool_ or max(mask.shape) > 1024:
        return None
    height, width = mask.shape
    # Padding both sides pairs each inclusive start with an exclusive end,
    # even for objects touching the image edges. Cap temporary arrays at
    # about 2 MiB and bound the Python work on noisy masks before nonzero.
    padded = np.zeros((height, width + 2), dtype=bool)
    padded[:, 1:-1] = mask
    edges = padded[:, 1:] != padded[:, :-1]
    # Keep the accelerated path for fragmented objects even on small images.
    # Each run costs two edges and a Python union or label assignment.
    max_runs = min(4096, max(256, mask.size // 64))
    if np.count_nonzero(edges) > 2 * max_runs:
        return None
    y, x = np.nonzero(edges)
    rows: list[list[tuple[int, int]]] = [[] for _ in range(height)]
    for row, start, end in zip(y[::2].tolist(), x[::2].tolist(), x[1::2].tolist()):
        rows[row].append((start, end))
    return rows


def _pure_python_components_2d(
    mask: np.ndarray, runs: list[list[tuple[int, int]]] | None = None
) -> np.ndarray:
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
        prev_runs = row_runs[-1] if row_runs else []
        prev_idx = 0
        prev_count = len(prev_runs)
        current_runs: list[tuple[int, int, int]] = []

        spans = runs[y] if runs is not None else _row_runs(binary[y])
        for s, e in spans:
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

    for y, labeled in enumerate(row_runs):
        for s, e, lbl in labeled:
            labels[y, s:e] = remap[lbl]
    return labels


def label_components_2d(mask: np.ndarray) -> np.ndarray:
    """Return an int32 array of 4-connected foreground components (0=background, 1..N)."""
    mask = np.asarray(mask)
    runs = _bounded_runs_2d(mask)
    if runs is not None:
        return _pure_python_components_2d(mask, runs)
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


def _row_runs(row: np.ndarray) -> list[tuple[int, int]]:
    if not np.any(row):
        return []
    width = row.shape[0]
    padded = np.empty(width + 2, dtype=np.uint8)
    padded[0] = 0
    padded[-1] = 0
    padded[1:-1] = row
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def label_components_3d(
    mask: np.ndarray, *, fully_connected: bool = True, max_components: int | None = None
) -> tuple[np.ndarray, int, list[tuple[slice, slice, slice]]]:
    """Label 3D foreground components in native (z, y, x) order, bounding the number of output boxes.

    Returns ``(labels, count, boxes)`` where ``labels`` is an ``int32`` array,
    ``count`` is the number of components ``1..count``, and ``boxes[i - 1]`` is the
    tight ``(slice(z0, z1), slice(y0, y1), slice(x0, x1))`` bounding box for label ``i``.
    """
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 3:
        raise ValueError(f"Expected a 3D mask, got shape {binary.shape}")
    if max_components is not None:
        try:
            from scipy import ndimage
        except ImportError:
            pass
        else:
            structure = ndimage.generate_binary_structure(3, 3 if fully_connected else 1)
            labels, count = ndimage.label(binary, structure=structure, output=np.int32)
            if count > max_components:
                raise IsotomeValueError("components.count_limit")
            return labels, count, ndimage.find_objects(labels, max_label=count) if count else []

    depth, height, width = binary.shape
    labels = np.zeros((depth, height, width), dtype=np.int32)
    if not np.any(binary):
        return labels, 0, []

    parent = array("i", [0])
    next_label = 1
    pad = 1 if fully_connected else 0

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

    def overlap_label(
        prev_runs: list[tuple[int, int, int]],
        start: int,
        end: int,
        lbl: int,
        hint: int,
    ) -> tuple[int, int]:
        lo = start - pad
        hi = end + pad
        count = len(prev_runs)
        while hint < count and prev_runs[hint][1] <= lo:
            hint += 1
        k = hint
        while k < count and prev_runs[k][0] < hi:
            plbl = prev_runs[k][2]
            lbl = plbl if lbl == 0 else union(lbl, plbl)
            k += 1
        return lbl, (k - 1 if k > hint else hint)

    prev_plane: list[list[tuple[int, int, int]]] | None = None
    for z in range(depth):
        plane = binary[z]
        plane_runs: list[list[tuple[int, int, int]]] = []
        if not np.any(plane):
            prev_plane = None
            continue
        for y in range(height):
            runs = _row_runs(plane[y])
            if not runs:
                plane_runs.append([])
                continue
            row_out: list[tuple[int, int, int]] = []
            h_up = 0
            h_z0 = h_z1 = h_z2 = 0
            up_runs = plane_runs[y - 1] if y > 0 else None
            z_up = prev_plane[y - 1] if (prev_plane is not None and fully_connected and y > 0) else None
            z_mid = prev_plane[y] if prev_plane is not None else None
            z_down = (
                prev_plane[y + 1]
                if (prev_plane is not None and fully_connected and y + 1 < height)
                else None
            )
            for s, e in runs:
                lbl = 0
                if up_runs is not None:
                    lbl, h_up = overlap_label(up_runs, s, e, lbl, h_up)
                if z_up is not None:
                    lbl, h_z0 = overlap_label(z_up, s, e, lbl, h_z0)
                if z_mid is not None:
                    lbl, h_z1 = overlap_label(z_mid, s, e, lbl, h_z1)
                if z_down is not None:
                    lbl, h_z2 = overlap_label(z_down, s, e, lbl, h_z2)
                if lbl == 0:
                    lbl = next_label
                    parent.append(lbl)
                    next_label += 1
                labels[z, y, s:e] = lbl
                row_out.append((s, e, lbl))
            plane_runs.append(row_out)
        prev_plane = plane_runs

    remap = array("i", [0]) * next_label
    seq = 0
    for idx in range(1, next_label):
        root = find(idx)
        if remap[root] == 0:
            seq += 1
            if max_components is not None and seq > max_components:
                raise IsotomeValueError("components.count_limit")
            remap[root] = seq
        remap[idx] = remap[root]

    if seq == 0:
        return labels, 0, []

    zmin = [depth] * seq
    zmax = [0] * seq
    ymin = [height] * seq
    ymax = [0] * seq
    xmin = [width] * seq
    xmax = [0] * seq

    for z, plane in enumerate(binary):
        for y, row in enumerate(plane):
            for s, e in _row_runs(row):
                final = remap[labels[z, y, s]]
                labels[z, y, s:e] = final
                slot = final - 1
                if z < zmin[slot]:
                    zmin[slot] = z
                if z + 1 > zmax[slot]:
                    zmax[slot] = z + 1
                if y < ymin[slot]:
                    ymin[slot] = y
                if y + 1 > ymax[slot]:
                    ymax[slot] = y + 1
                if s < xmin[slot]:
                    xmin[slot] = s
                if e > xmax[slot]:
                    xmax[slot] = e

    boxes = [
        (slice(zmin[i], zmax[i]), slice(ymin[i], ymax[i]), slice(xmin[i], xmax[i]))
        for i in range(seq)
    ]
    return labels, seq, boxes
