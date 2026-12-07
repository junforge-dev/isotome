"""Validate local organ segmentation results without importing an inference runtime."""
from itertools import product
import json
from pathlib import Path
import numpy as np
from radforge_core.nrrd_exchange import read_nrrd
from radforge_core.segmentation_masks import mask_record
from radforge_core.utils import MAX_MASK_VOXELS
from radforge_core.messages import message as _msg

DEFAULT_ORGANS = ('liver', 'spleen', 'kidney_left', 'kidney_right')


def same_grid(shape, affine, expected_shape, expected_affine):
    if tuple(shape) != tuple(expected_shape) or np.shape(affine) != (4, 4) or not np.isfinite(affine).all():
        return False
    points = np.array([(*p, 1) for p in product(*[(0, n-1) for n in shape])]).T
    distances = np.linalg.norm(((affine - expected_affine) @ points)[:3], axis=0)
    return bool(np.max(distances) <= .001)


def read_results(root, volume, organs, *, phase=None, cancelled=lambda: False, allow_empty=False):
    root = Path(root).resolve()
    document = json.loads((root / 'result.json').read_text(encoding='utf-8'))
    if document.get('protocol') != 1 or set(document.get('outputs', {})) != set(organs):
        raise ValueError(_msg('autoSeg.invalidResult'))
    records, evaluations, empty = [], {}, []
    for organ in organs:
        if cancelled():
            raise InterruptedError()
        path = (root / document['outputs'][organ]).resolve()
        if path.parent != root or path.suffix != '.nrrd':
            raise ValueError(_msg('autoSeg.invalidResult'))
        data, affine, _ = read_nrrd(path)
        if (not same_grid(data.shape, affine, volume.modality_pixels.shape, volume.geometry.voxel_to_patient)
                or not np.isin(data, (0, 1)).all()):
            raise ValueError(_msg('results.geometryMismatch'))
        if not data.any():
            empty.append(organ)
            continue
        record, evaluation = mask_record(volume, data.astype(bool), (0, 0, 0), name=organ,
            phase=phase, automatic_segmentation={
                'engine': 'TotalSegmentator', 'version': str(document.get('version', '')),
                'model': str(document.get('model', 'total-fast-297')), 'organ': organ,
                'fast': True, 'device': str(document.get('device', '')),
                'completed_at': str(document.get('completed_at', '')), 'source_phase': phase,
                'source_fingerprint': volume.fingerprint})
        records.append(record)
        evaluations[record['id']] = evaluation
    if not records and not allow_empty:
        raise ValueError(_msg('autoSeg.empty'))
    if sum(r['mask'].size for r in records) > MAX_MASK_VOXELS:
        raise ValueError(_msg('seg.tooLarge'))
    return records, evaluations, empty
