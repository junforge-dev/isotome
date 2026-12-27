"""Non-destructive 3D selection and table suppression masks."""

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


def _scan_crop_rows(selected, affine, polygon, remove):
    """Return False if the original per-centre projection should be used."""
    depth, rows, cols = selected.shape
    if cols < 64 or selected.size < 262144 or min(depth, rows) == 1:
        return False
    # Bound coordinate roundoff well below the boundary tolerance, even
    # before cancellation of large origins. polygon_contains also treats very
    # shallow, nonzero slopes as horizontal in the original screen axes.
    extent = np.abs(affine) @ (*selected.shape, 1)
    screen_dy = np.abs(polygon[:, 1] - np.roll(polygon[:, 1], 1))
    if (not np.all(extent < 1e6) or np.abs(polygon).max() > 1e6
            or np.any((screen_dy > 0) & (screen_dy <= 1e-12))):
        return False
    # In a parallel projection all column runs have the same direction.
    # Rotate both the screen and the polygon so each run is a horizontal line.
    step = np.hypot(*affine[:, 2])
    if step <= _BOUNDARY_PIXELS:
        return False
    ux, uy = affine[:, 2] / step
    axes = np.array([[ux, uy], [-uy, ux]])
    matrix = axes @ affine
    vertices = polygon @ axes.T
    ends = np.roll(vertices, -1, axis=0)
    guard = 4 * _BOUNDARY_PIXELS
    flat = selected.reshape(-1, cols)
    batch = max(1, (4 << 20) // cols)
    for start in range(0, len(flat), batch):
        block = flat[start:start+batch]
        z, r = np.divmod(np.arange(start, start+len(block)), rows)
        x0, y = (a[0]*z + a[1]*r + a[3] for a in matrix)
        # Toggle parity on entry and exit. Several edges can toggle the same
        # cell. An unsigned byte scan preserves the canonical 0 / 1 encoding.
        changes = block.view(np.uint8)
        changes.fill(0)
        changes[:, 0] = remove
        uncertain = np.zeros(len(block), dtype=bool)
        for index, (a, b) in enumerate(zip(vertices, ends)):
            if index % 16 == 0:
                check_render_cancelled()
            uncertain |= np.abs(y-a[1]) <= guard
            # Skip near-horizontal intersections that will be projected
            # directly. Their slope in the rotated frame can be unbounded.
            if abs(b[1]-a[1]) <= guard:
                continue
            line = np.flatnonzero((a[1] > y) != (b[1] > y))
            if not line.size:
                continue
            dx, dy = b-a
            cross = ((a[0]-x0[line]) + (y[line]-a[1])*(dx/dy)) / step
            # Perpendicular distance from the closest centre to the edge.
            distance = np.abs(cross-np.rint(cross)) * (abs(dy)*step)
            uncertain[line] |= distance <= guard*np.hypot(dx, dy)
            column = np.ceil(cross).clip(0, cols-1).astype(np.intp)
            changes[line, column] ^= cross < cols-1
        np.bitwise_xor.accumulate(changes, axis=1, dtype=np.uint8, out=changes)
        # Close to vertices or edges, use exactly the original projection,
        # operation order and inclusive screen-pixel rule. Bound scratch even
        # when a whole family of rows coincides with the stroke.
        ambiguous = np.flatnonzero(uncertain)
        count = max(1, 262144 // cols)
        for first in range(0, len(ambiguous), count):
            lines = ambiguous[first:first+count]
            j = np.arange(cols)
            x, y = (a[1]*r[lines, None] + a[2]*j + a[3] + a[0]*z[lines, None] for a in affine)
            block[lines] = polygon_contains(x, y, polygon) ^ remove
    return True


def _project_crop_points(selected, affine, polygon, remove):
    shape = selected.shape
    rows, cols = np.ogrid[:shape[1], :shape[2]]
    base_x = affine[0, 1]*rows + affine[0, 2]*cols + affine[0, 3]
    base_y = affine[1, 1]*rows + affine[1, 2]*cols + affine[1, 3]
    # Do not discard a boundary point a few ULPs outside the bounding box
    # before polygon_contains can apply its inclusive edge rule.
    low, high = polygon.min(axis=0) - _BOUNDARY_PIXELS, polygon.max(axis=0) + _BOUNDARY_PIXELS
    # Batch short rows, keeping coordinate scratch near a single 512² plane.
    batch = max(1, 262144 // (shape[1] * shape[2]))
    for start in range(0, shape[0], batch):
        check_render_cancelled()
        block = selected[start:start + batch]
        k = np.arange(start, start + len(block))[:, None, None]
        x, y = base_x + affine[0, 0]*k, base_y + affine[1, 0]*k
        candidate = (x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1])
        block.fill(remove)
        if candidate.any():
            block[candidate] = polygon_contains(x[candidate], y[candidate], polygon) ^ remove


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
    selected = empty_voxel_grid(shape, dtype=bool)
    remove = mode == "inside"
    if not _scan_crop_rows(selected, affine, polygon, remove):
        _project_crop_points(selected, affine, polygon, remove)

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


def _short_runs(occupied: np.ndarray, limit: int) -> np.ndarray:
    """Keep only complete runs at most limit pixels long along the first axis."""
    # Find each (limit + 1) window, then spread the marks back over the
    # full window. Neither end of a long run can become a thin candidate.
    counts = np.cumsum(occupied, axis=0, dtype=np.int32)
    counts[limit + 1:] -= counts[:-limit - 1]
    long = counts > limit
    back = counts[::-1]
    np.cumsum(long[::-1], axis=0, dtype=np.int32, out=back)
    back[limit + 1:] -= back[:-limit - 1]
    return occupied & (counts == 0)


def _bridge_contacts(hits: np.ndarray) -> np.ndarray:
    """Join narrow gaps between observations on the same support row."""
    width = hits.shape[1]
    gap = max(1, round(width * .08))
    x = np.arange(width, dtype=np.int32)
    left = np.maximum.accumulate(np.where(hits, x, -width), axis=1)
    right = np.minimum.accumulate(np.where(hits, x, 2 * width)[:, ::-1], axis=1)[:, ::-1]
    return right - left <= gap + 1


def _mark_plate(envelope, eligible, result):
    height, width = envelope.shape
    # A broad thin sheet must be visible in the uncut silhouette. This
    # rejects the tangents and intensity transitions inside a thick object.
    hits = eligible & _short_runs(envelope, max(2, round(height * .10)))
    if np.count_nonzero(hits.any(axis=0)) < .45 * width:
        return
    band = _bridge_contacts(hits)
    # Adjacent steps in a curved sheet belong together. This dilation only
    # groups evidence. It must not widen the actual suppression region.
    connected = band.copy()
    connected[1:] |= band[:-1]
    connected[:-1] |= band[1:]
    connected[:, 1:] |= band[:, :-1]
    connected[:, :-1] |= band[:, 1:]
    labels = _labels(connected)
    rows, cols = np.nonzero(hits)
    ids = labels[rows, cols]
    counts = np.bincount(ids)
    accepted = np.zeros(int(labels.max()) + 1, dtype=bool)
    for label in np.flatnonzero((counts >= .45 * width) & (counts <= .09 * width * height)):
        check_render_cancelled()
        part = ids == label
        if np.unique(cols[part]).size < .45 * width:
            continue
        y = rows[part]
        if np.ptp(y) + 1 > .19 * height or .38 * height < np.median(y) + .5 < .62 * height:
            continue
        accepted[label] = True
    result |= accepted[labels] & band


def _table_projection(counts, samples):
    # Material and soft-density material must persist at the same physical
    # locations. A bright core is never a proxy for the outline of a body.
    occupied = counts[0] >= .60 * samples
    eligible = occupied & (counts[1] >= .55 * samples)
    envelope = _fill_holes(occupied)
    check_render_cancelled()
    mask = np.zeros_like(occupied)
    _mark_plate(envelope, eligible, mask)
    _mark_plate(envelope.T, eligible.T, mask.T)
    return mask


def ct_table_regions(planes, *, require_subject=False):
    """Yield (depth slice, local suppression mask) on a transverse CT HU stack.

    Only suppress persistent thin external supports. Keep high-density voxels,
    air spaces, padding and ambiguous disconnected material. Results describe
    the display only. The input grid is never used as scratch storage.
    """
    n, h, w = planes.shape
    if n < 1 or min(h, w) < 8:
        if require_subject:
            raise ValueError(_msg('text.0131'))
        return
    check_render_cancelled()
    # Symmetric cuts give identical decisions when the stack is reversed.
    # Count each voxel once. Scratch scales with plane size, not stack depth.
    sections = min(6, max(1, n // 36))
    if n % 2 and sections % 2 == 0:
        sections -= 1
    cuts = [round(i * n / sections) for i in range(sections + 1)]
    chunk = max(1, (2 << 20) // (h * w))
    total = np.zeros((2, h, w), dtype=np.int32)
    parts = []
    for start, end in zip(cuts, cuts[1:]):
        counts = np.zeros_like(total)
        for i in range(start, end, chunk):
            check_render_cancelled()
            block = planes[i:min(i + chunk, end)]
            material = (block >= -745) & np.isfinite(block)
            counts[0] += material.sum(axis=0, dtype=np.int32)
            material &= block < 350
            counts[1] += material.sum(axis=0, dtype=np.int32)
        total += counts
        parts.append(_table_projection(counts, end - start))
    main = parts[0] if sections == 1 else _table_projection(total, n)
    # Require a distinct, substantial subject outside all proposed sheets.
    # Never blank an isolated thin input, even if it spans the field.
    if not main.any() and not require_subject:
        return
    other = (total[0] > 0) & ~main
    if not _box_filter(other, (2, 2), False).any():
        if require_subject:
            raise ValueError(_msg('text.0131'))
        return
    if not main.any():
        return
    margin = max(3, round(.035 * min(h, w)))
    nearby = _box_filter(main, (margin, margin), True) if sections > 1 else None
    for start, end, part in zip(cuts, cuts[1:], parts):
        check_render_cancelled()
        # A local section can recover a gently changing edge of a global
        # support, not invent another plate elsewhere in the same field.
        band = main
        if nearby is not None:
            tracked = part & nearby
            if np.count_nonzero(tracked) >= .5 * np.count_nonzero(main):
                band = tracked
        area = int(np.count_nonzero(band))
        if area == 0:
            continue
        for i in range(start, end, chunk):
            check_render_cancelled()
            sl = slice(i, min(i + chunk, end))
            block = planes[sl]
            remove = (block >= -745) & (block < 350)
            remove &= band
            # A table may stop before the volume ends. Never transfer the
            # label to a small separate object at the same in-plane position.
            remove[remove.sum(axis=(1, 2)) < .55 * area] = False
            if remove.any():
                yield sl, remove


def bed_keep_mask(volume):
    """Non-destructive display mask on the plane nearest patient transverse."""
    g = volume.geometry
    directions = (g.slice_index_direction_patient, g.row_index_direction_patient,
                  g.column_index_direction_patient)
    axis = int(np.argmax(np.abs(np.asarray(directions)[:, 2])))
    in_plane = np.delete((g.slice_spacing, g.row_spacing, g.column_spacing), axis)
    planes = np.moveaxis(volume.modality_pixels, axis, 0)
    # Require enough physical coverage to distinguish subject and support.
    if any((n - 1) * s < 10 for n, s in zip(planes.shape[1:], in_plane)):
        raise ValueError(_msg('text.0131'))
    check_render_cancelled()
    result = empty_voxel_grid(volume.modality_pixels.shape, dtype=bool)
    masks = np.moveaxis(result, axis, 0)
    for i in range(0, len(planes), 16):
        check_render_cancelled()
        masks[i:i + 16] = True
    for sl, remove in ct_table_regions(planes, require_subject=True):
        np.logical_not(remove, out=masks[sl])
    return result
