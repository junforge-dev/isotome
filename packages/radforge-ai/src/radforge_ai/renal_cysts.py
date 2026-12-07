"""Split TotalSegmentator renal cyst predictions on the original CT grid."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np

from radforge_core.messages import localize, message
from radforge_ai.local_inference_process import run_process

from radforge_ai.ct_inference import prepare_ct_inference_pixels
from radforge_ai.local_segmentation import read_results
from radforge_core.nrrd_exchange import write_nrrd
from radforge_core.segmentation_masks import mask_record
from radforge_core.segmentation_refine import connected_component

ORGANS = ('kidney_cyst_left', 'kidney_cyst_right')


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
    from radforge_ai import bridge_path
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
