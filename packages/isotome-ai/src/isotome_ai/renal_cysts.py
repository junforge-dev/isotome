"""Split TotalSegmentator renal cyst predictions on the original CT grid."""
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from typing import Any, Callable

import numpy as np

from isotome_core import connected_components as _connected_components
from isotome_core.errors import IsotomeValueError
from isotome_core.messages import localize, message
from isotome_ai.local_inference_process import run_process

from isotome_ai.ct_inference import prepare_ct_inference_pixels
from isotome_ai.local_segmentation import read_results
from isotome_core.nrrd_exchange import write_nrrd
from isotome_core.segmentation_masks import mask_record
from isotome_core.segmentation_refine import connected_component

ORGANS = ('kidney_cyst_left', 'kidney_cyst_right')
_CHUNK_VOXELS = 65536


def _source(volume, phase):
    return dict(series=volume.series_uid, phase=phase, fingerprint=volume.fingerprint)


def _overlap(a, b):
    """Compare the shared bounds of the two cropped, native-grid organs."""
    lower = np.maximum(a['mask_offset'], b['mask_offset'])
    upper = np.minimum(np.add(a['mask_offset'], a['mask'].shape),
                       np.add(b['mask_offset'], b['mask'].shape))
    if np.any(upper <= lower):
        return False

    def crop(record):
        origin = record['mask_offset']
        return record['mask'][tuple(slice(lo, hi) for lo, hi in zip(lower - origin, upper - origin))]
    return np.any(crop(a) & crop(b))


def read_renal_cysts(root, volume, phase, cancelled=lambda: False):
    manifest = json.loads((root / 'result.json').read_text(encoding='utf-8'))
    if (not isinstance(manifest, dict) or type(manifest.get('protocol')) is not int or manifest['protocol'] != 1
            or manifest.get('source') != _source(volume, phase)
            or manifest.get('outputs') != {o: o + '.nrrd' for o in ORGANS}
            or manifest.get('model') != 'total-fast-297'
            or manifest.get('device') not in ('cpu', 'mps', 'gpu')
            or not all(isinstance(manifest.get(k), str) and manifest[k].strip()
                       for k in ('version', 'completed_at'))):
        raise ValueError(message('autoSeg.invalidResult'))
    organs, _, _ = read_results(root, volume, ORGANS, phase=phase, cancelled=cancelled, allow_empty=True)
    if len(organs) == 2 and _overlap(*organs):
        raise ValueError(message('autoSeg.invalidResult'))

    report = {key: manifest[key] for key in ('model', 'version', 'device')}
    report['lesions'] = []
    records, evaluations = [], {}
    for organ in organs:
        provenance = organ['automatic_segmentation']
        side = provenance['organ'].split('_')[-1]
        remaining = organ['mask'].copy()
        base_name = localize(message('autoSeg.organ.' + provenance['organ']))
        number = 0
        # Native k,j,i scan order gives repeatable numbering within each side.
        while remaining.any():
            if cancelled():
                raise InterruptedError()
            if len(records) >= 4096:
                raise ValueError(message('seg.tooLarge'))
            seed = np.unravel_index(remaining.argmax(), remaining.shape)
            component = connected_component(remaining, seed, fully_connected=True)
            remaining[component] = False
            number += 1
            record, evaluation = mask_record(volume, component, organ['mask_offset'],
                name=f"{base_name} {number}", phase=phase,
                automatic_segmentation=dict(provenance, component=number))
            center = np.asarray(record['mask_offset']) + [axis.mean() for axis in np.nonzero(record['mask'])]
            lps = (volume.geometry.voxel_to_patient @ [*center, 1])[:3]
            report['lesions'].append(dict(id=record['id'], side=side, number=number,
                center_lps_mm=lps.tolist(), volume_ml=evaluation.metrics['volume'], review='pending'))
            records.append(record)
            evaluations[record['id']] = evaluation
    if cancelled():
        raise InterruptedError()
    return report, records, evaluations


def run_renal_cysts(paths, volume, phase, cancel):
    pixels = prepare_ct_inference_pixels(volume, 'CT')
    from isotome_ai import bridge_path
    bridge = bridge_path('totalsegmentator_bridge.py')
    with TemporaryDirectory(prefix='voxplane-renal-cysts-') as temporary:
        root = Path(temporary)
        write_nrrd(root / 'source.nrrd', pixels, volume.geometry.voxel_to_patient,
                   cancelled=cancel.is_set, compression_level=1)
        del pixels  # Release a padding-filled volume copy before starting inference.
        request = dict(weights=str(paths.models), organs=ORGANS, device='auto', source=_source(volume, phase))
        (root / 'request.json').write_text(json.dumps(request), encoding='utf-8')
        errors = []

        def on_event(event):
            if event.get('event') == 'error':
                errors.append(str(event.get('reason', '')))

        try:
            run_process([str(paths.python), str(bridge), 'renal-cysts', str(root)], root / 'worker.log',
                        cancel, on_event, env=paths.env)
        except RuntimeError as exc:
            if errors and errors[-1]:
                raise RuntimeError(errors[-1]) from exc
            raise
        return read_renal_cysts(root, volume, phase, cancel.is_set)


def _check_cancel(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise InterruptedError('Renal cyst split cancelled')


def _reject_bilateral_overlap(
    left_offset: tuple[int, int, int],
    left_voxels: np.ndarray,
    right_offset: tuple[int, int, int],
    right_voxels: np.ndarray,
    cancelled: Callable[[], bool],
) -> None:
    lo = tuple(max(a, b) for a, b in zip(left_offset, right_offset))
    hi = tuple(
        min(ao + an, bo + bn)
        for ao, an, bo, bn in zip(left_offset, left_voxels.shape, right_offset, right_voxels.shape)
    )
    if any(a >= b for a, b in zip(lo, hi)):
        return

    left_crop = left_voxels[tuple(slice(a - o, b - o) for a, b, o in zip(lo, hi, left_offset))]
    right_crop = right_voxels[tuple(slice(a - o, b - o) for a, b, o in zip(lo, hi, right_offset))]
    for a, b in np.nditer([left_crop, right_crop], flags=['external_loop', 'buffered'], buffersize=_CHUNK_VOXELS):
        _check_cancel(cancelled)
        if np.any(a & b):
            raise IsotomeValueError('invalid-result', message='Left and right cyst masks overlap.')


def _component_moments(component: np.ndarray, cancelled: Callable[[], bool]) -> tuple[int, np.ndarray]:
    flat = component.ravel()
    count = 0
    sums = np.zeros(3, dtype=np.int64)
    for start in range(0, flat.size, _CHUNK_VOXELS):
        _check_cancel(cancelled)
        occupied = np.flatnonzero(flat[start:start + _CHUNK_VOXELS]) + start
        count += occupied.size
        for axis, coords in enumerate(np.unravel_index(occupied, component.shape)):
            sums[axis] += coords.sum()
    return count, sums / count


def split_bilateral_renal_cysts(
    by_organ: dict[str, tuple[tuple[int, int, int], np.ndarray]],
    *,
    volume_shape: tuple[int, int, int],
    ijk_to_lps: np.ndarray,
    max_mask_bytes: int,
    max_components: int,
    cancelled: Callable[[], bool] = lambda: False,
) -> list[dict[str, Any]]:
    """Split cropped bilateral renal-cyst masks into deterministic native-KJI-numbered components."""
    _check_cancel(cancelled)
    affine = np.asarray(ijk_to_lps, dtype=np.float64)
    if len(volume_shape) != 3 or affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise IsotomeValueError('invalid-result', message='Invalid physical voxel volume.')
    voxel_ml = float(abs(np.linalg.det(affine[:3, :3])) / 1000.0)
    if not 0 < voxel_ml or not np.isfinite(voxel_ml * prod(volume_shape)):
        raise IsotomeValueError('invalid-result', message='Invalid physical voxel volume.')

    if sum(np.asarray(voxels).nbytes for _, voxels in by_organ.values()) > max_mask_bytes:
        raise IsotomeValueError('mask-byte-limit', message='Aggregate organ crops exceed the byte limit.')

    if len(by_organ) == 2 and all(organ in by_organ for organ in ORGANS):
        left_offset, left_voxels = by_organ[ORGANS[0]]
        right_offset, right_voxels = by_organ[ORGANS[1]]
        _reject_bilateral_overlap(left_offset, left_voxels, right_offset, right_voxels, cancelled)

    side_plans: list[tuple[str, tuple[int, int, int], np.ndarray, list[tuple[tuple[int, int, int], int, tuple[slice, slice, slice]]]]] = []
    total_count = 0
    retained = 0

    for organ in ORGANS:
        if organ not in by_organ:
            continue
        _check_cancel(cancelled)
        offset_zyx, voxels = by_organ[organ]
        data = np.asarray(voxels)
        if data.size * np.dtype(np.int32).itemsize > max_mask_bytes:
            raise IsotomeValueError('mask-byte-limit', message='Cropped component label grid exceeds the byte limit.')
        try:
            labels, count, bounds = _connected_components.label_components_3d(
                data, fully_connected=True, max_components=max_components - total_count,
            )
        except IsotomeValueError as exc:
            if exc.code == 'components.count_limit':
                raise IsotomeValueError('mask-count-limit', message='Too many renal cyst components.') from exc
            raise
        _check_cancel(cancelled)
        total_count += count
        retained += sum(prod(s.stop - s.start for s in box) for box in bounds)
        if retained > max_mask_bytes:
            raise IsotomeValueError('mask-byte-limit', message='Aggregate lesion crops exceed the byte limit.')

        boxes: list[tuple[tuple[int, int, int], int, tuple[slice, slice, slice]]] = []
        for index, box in enumerate(bounds, 1):
            _check_cancel(cancelled)
            k, j, i = box
            plane = labels[k.start, j, i]
            y, x = np.unravel_index((plane == index).argmax(), plane.shape)
            boxes.append(((int(k.start), int(j.start + y), int(i.start + x)), index, box))
        side_plans.append((organ, offset_zyx, labels, sorted(boxes)))

    lesions: list[dict[str, Any]] = []
    for organ, offset_zyx, labels, ordered in side_plans:
        side = organ.rsplit('_', 1)[1]
        for number, (_, index, box) in enumerate(ordered, 1):
            _check_cancel(cancelled)
            component = labels[box] == index
            n, mean_kji = _component_moments(component, cancelled)
            offset = tuple(o + s.start for o, s in zip(offset_zyx, box))
            center = (affine @ [*(mean_kji + offset)[::-1], 1.0])[:3]
            lesions.append(
                {
                    'organ': organ,
                    'side': side,
                    'number': number,
                    'offset_zyx': offset,
                    'voxels_zyx': component,
                    'center_lps_mm': center.tolist(),
                    'volume_ml': n * voxel_ml,
                    'voxel_count': n,
                }
            )
    _check_cancel(cancelled)
    return lesions
