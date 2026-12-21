"""Non-destructive 3D selection and table suppression masks."""
from bisect import bisect_left

import numpy as np

from isotome_core.messages import message as _msg
from isotome_core.render_cancellation import check_render_cancelled
from isotome_core.volume_storage import empty_voxel_grid
from isotome_core.volume_view import camera_parameters, view_basis


# All edge comparisons must use the same distance in logical screen pixels.
_BOUNDARY_PIXELS = 1e-7


def simplify_polygon(points, tolerance=1.0):
    """Reduce freehand samples without changing the outline by more than a pixel."""
    points = np.asarray(points, dtype=float)
    if len(points) <= 2:
        return points
    keep, pending = {0, len(points)-1}, [(0, len(points)-1)]
    while pending:
        start, end = pending.pop()
        if end-start < 2:
            continue
        delta = points[end] - points[start]
        length2 = delta @ delta
        section = points[start:end+1]
        t = np.clip((section-points[start]) @ delta / max(length2, 1e-12), 0, 1)
        distances = np.linalg.norm(section-(points[start]+t[:, None]*delta), axis=1)
        offset = int(np.argmax(distances))
        if distances[offset] > tolerance:
            middle = start+offset
            keep.add(middle)
            pending.extend(((start, middle), (middle, end)))
    return points[sorted(keep)]


def polygon_area(points):
    p = np.asarray(points, dtype=float)
    if len(p) < 3 or not np.all(np.isfinite(p)):
        return 0.0
    return abs(float(np.sum(p[:, 0]*np.roll(p[:, 1], -1)
                            - p[:, 1]*np.roll(p[:, 0], -1)))) / 2


def polygon_contains(x, y, polygon):
    """Even/odd fill, including the boundary, for concave screen-space polygons."""
    inside = np.zeros(x.shape, dtype=bool)
    boundary = inside.copy()
    tol = _BOUNDARY_PIXELS
    for index, (a, b) in enumerate(zip(polygon, np.roll(polygon, -1, axis=0))):
        if index % 16 == 0:
            check_render_cancelled()
        dx, dy = b-a
        cross = (x-a[0])*dy - (y-a[1])*dx
        # The cross product scales with the length of the stroke segment.
        boundary |= ((np.abs(cross) <= tol * np.hypot(dx, dy)) & (x >= min(a[0], b[0])-tol)
                     & (x <= max(a[0], b[0])+tol) & (y >= min(a[1], b[1])-tol)
                     & (y <= max(a[1], b[1])+tol))
        if abs(dy) > 1e-12:
            inside ^= ((a[1] > y) != (b[1] > y)) & (x < a[0]+(y-a[1])*dx/dy)
    return inside | boundary


def crop_keep_mask(geometry, state, size, points, mode, previous=None, *, compact=False):
    """Extrude a screen selection through the volume along the frozen camera ray.

    Coordinates are logical Qt pixels, matching camera_parameters (including
    pan/zoom and portrait aspect ratios). True means visible. A caller that
    treats the result as immutable can opt into a broadcast view when all
    points along an axis project to the same coordinates.
    """
    polygon = np.asarray(points, dtype=float)
    if mode not in ("inside", "outside") or polygon_area(polygon) < 9:
        raise ValueError(_msg('text.0129'))
    if min(size) <= 0:
        raise ValueError(_msg('text.0130'))
    p = camera_parameters(geometry, state, size)
    basis = view_basis(state)
    projection = np.stack((basis[:, 0], -basis[:, 1])) * size[1]/(2*p["scale"])
    affine = projection @ geometry.voxel_to_patient[:3]
    affine[:, 3] += np.asarray(size)/2 - projection @ p["focal"]
    full = (geometry.slice_count, geometry.rows, geometry.columns)
    if previous is not None and previous.shape != full:
        raise ValueError(_msg('text.0018'))
    # Right-angle quaternions can leave a residual near machine epsilon.
    # Bound the drift over the WHOLE volume, not a single voxel, so that
    # a real shallow tilt remains visible. This is far below the edge tolerance.
    drift = np.max(np.abs(affine[:, :3]), axis=0) * (np.asarray(full) - 1)
    roundoff = min(8 * np.spacing(float(max(size))), _BOUNDARY_PIXELS / 1000)
    shape = tuple(n if delta > roundoff else 1 for n, delta in zip(full, drift))
    check_render_cancelled()
    rows, cols = np.ogrid[:shape[1], :shape[2]]
    base_x = affine[0, 1]*rows + affine[0, 2]*cols + affine[0, 3]
    base_y = affine[1, 1]*rows + affine[1, 2]*cols + affine[1, 3]
    selected = empty_voxel_grid(shape, dtype=bool)
    # Do not discard a boundary point a few ULPs outside the bounding box
    # before polygon_contains can apply its inclusive edge rule.
    low, high = polygon.min(axis=0) - _BOUNDARY_PIXELS, polygon.max(axis=0) + _BOUNDARY_PIXELS
    # Batch short rows, keeping coordinate scratch near a single 512² plane.
    batch = max(1, 262144 // (shape[1] * shape[2]))
    remove = mode == "inside"
    for start in range(0, shape[0], batch):
        check_render_cancelled()
        block = selected[start:start + batch]
        k = np.arange(start, start + len(block))[:, None, None]
        x, y = base_x + affine[0, 0]*k, base_y + affine[1, 0]*k
        candidate = (x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1])
        block.fill(remove)
        if candidate.any():
            block[candidate] = polygon_contains(x[candidate], y[candidate], polygon) ^ remove

    check_render_cancelled()
    if compact and shape != full and (previous is None or all(
            n == full[i] or previous.strides[i] == 0 for i, n in enumerate(shape))):
        if previous is not None:
            selected &= previous[tuple(slice(n) for n in shape)]
        return np.broadcast_to(selected, full)
    if shape == full and previous is None:
        return selected
    # A prior crop may vary along the current viewing direction.
    result = selected if shape == full else empty_voxel_grid(full, dtype=bool)
    source = np.broadcast_to(selected, full)
    batch = max(1, (4 << 20) // (full[1] * full[2]))
    for start in range(0, full[0], batch):
        check_render_cancelled()
        sl = slice(start, start + batch)
        if previous is None:
            result[sl] = source[sl]
        else:
            np.logical_and(source[sl], previous[sl], out=result[sl])
    return result


def _labels(mask):
    from isotome_core.connected_components import label_components_2d
    return label_components_2d(mask)


def _box_filter(mask, radii, dilate):
    result = mask
    for axis, radius in enumerate(radii):
        if not radius:
            continue
        pad = [(0, 0)] * 2
        pad[axis] = (radius+1, radius)
        sums = np.cumsum(np.pad(result, pad), axis=axis, dtype=np.int32)
        lo, hi = [slice(None)]*2, [slice(None)]*2
        lo[axis], hi[axis] = slice(None, -2*radius-1), slice(2*radius+1, None)
        count = sums[tuple(hi)] - sums[tuple(lo)]
        result = count > 0 if dilate else count == 2*radius+1
    return result


def _fill_holes(mask):
    labels = _labels(~mask)
    exterior = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    return mask | ~np.isin(labels, exterior)


def bed_keep_mask(volume):
    """CT body envelope: remove thin supports, retain substantial body components.

    Work in the acquisition plane nearest patient transverse (including axis
    permutations and reversed axes). A 5 mm opening separates thin table/body
    contacts; component shape rejects broad flat supports. Fill enclosed air
    spaces so lung/airway voxels remain available to every transfer function.
    This is a display heuristic, not anatomical segmentation.
    """
    g = volume.geometry
    directions = (g.slice_index_direction_patient, g.row_index_direction_patient,
                  g.column_index_direction_patient)
    axis = int(np.argmax(np.abs(np.asarray(directions)[:, 2])))
    spacings = np.array((g.slice_spacing, g.row_spacing, g.column_spacing))
    in_plane = np.delete(spacings, axis)
    radii = tuple(max(1, int(np.ceil(5/s))) for s in in_plane)
    planes = np.moveaxis(volume.modality_pixels, axis, 0)
    # Constant-false erosion cannot keep a component if even the opening
    # kernel cannot fit. Avoid padding a tiny, finely spaced scan to that size.
    if any(2*r + 1 > n for r, n in zip(radii, planes.shape[1:])):
        raise ValueError(_msg('text.0131'))
    check_render_cancelled()
    result = empty_voxel_grid(volume.modality_pixels.shape, dtype=bool)
    masks = np.moveaxis(result, axis, 0)
    found = []
    for index, plane in enumerate(planes):
        check_render_cancelled()
        tissue = plane > -500
        # Fill lungs before erosion, otherwise a thin thoracic wall may vanish.
        envelope = _fill_holes(tissue)
        check_render_cancelled()
        labels = _labels(_box_filter(envelope, radii, False))
        components = []
        for label in np.unique(labels):
            check_render_cancelled()
            if label == 0:
                continue
            coords = np.nonzero(labels == label)
            extent = np.array([np.ptp(c)+1 for c in coords]) * in_plane
            area = len(coords[0])*np.prod(in_plane)
            if area >= 40 and min(extent) >= 6 and max(extent)/min(extent) <= 8:
                components.append((int(label), area))
        if not components:
            continue
        largest = max(area for _, area in components)
        keep = np.isin(labels, [label for label, area in components if area >= largest*0.01])
        masks[index] = _fill_holes(_box_filter(keep, radii, True))
        found.append(index)
    if not found:
        raise ValueError(_msg('text.0131'))
    # At the ends of a scan the body can be too small to survive opening.
    # Use the nearest valid envelope to avoid restoring the table on those slices.
    for index in set(range(len(planes))) - set(found):
        check_render_cancelled()
        pos = bisect_left(found, index)
        nearest = min(found[max(0, pos-1):pos+1], key=lambda other: abs(other-index))
        masks[index] = masks[nearest]
    return result
