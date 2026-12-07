"""Verify existing TotalSegmentator runtimes without installing into their environments."""
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from radforge_ai.local_inference_process import run_process
from radforge_ai.local_segmentation_environment import installed_pythons, normalize_weights, weight_locations
from radforge_ai.totalsegmentator_bridge import MODEL, TRAINER, model_io_path

# Files from the same pinned Dataset297 archive as the managed installer.
_FILES = {
    'plans.json': 'd1cb3c15f53dc36fdb618e0f9082573d1f50b74a9b5fa73094ac8680845839f1',
    'dataset.json': 'e804e08ad8912e3a6f541741c8c78799d75acbd3f4f3f18ff5f211bbd3da961a',
    'fold_0/checkpoint_final.pth': '1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac',
}


@dataclass(frozen=True)
class ExistingRuntime:
    python: Path
    models: Path
    package_file: Path | None = None

    @property
    def env(self):
        return {'PYTHONDONTWRITEBYTECODE': '1', 'TOTALSEG_WEIGHTS_PATH': str(model_io_path(self.models)),
                'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}

    def signature(self):
        files = [self.python, *(self.models / MODEL / TRAINER / n for n in _FILES)]
        if self.package_file:
            files.append(self.package_file)
        stats = [model_io_path(f).stat() for f in files]
        return [[s.st_size, s.st_mtime_ns] for s in stats]


def registered_runtime(folder):
    try:
        record = json.loads((folder / 'existing.json').read_text(encoding='utf-8'))
        runtime = ExistingRuntime(Path(record['python']), Path(record['models']), Path(record['package_file']))
        if (record['version'] == 1 and runtime.python.is_absolute() and runtime.models.is_absolute()
                and runtime.signature() == record['files']):
            return runtime
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def verified_weights(models, cancel):
    for name, expected in _FILES.items():
        try:
            with (model_io_path(models) / MODEL / TRAINER / name).open('rb') as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    if cancel.is_set():
                        raise InterruptedError()
                    digest.update(block)
        except InterruptedError:
            raise
        except OSError:
            return False
        if digest.hexdigest() != expected:
            return False
    return True


def probe_runtime(runtime, cancel):
    bridge = Path(__file__).with_name('totalsegmentator_bridge.py')
    with TemporaryDirectory(prefix='voxplane-check-totalseg-') as directory:
        tmp = Path(directory)
        (tmp / 'request.json').write_text(json.dumps({'weights': str(runtime.models)}))
        try:
            run_process([str(runtime.python), str(bridge), 'probe', str(tmp)], tmp / 'probe.log',
                        cancel, timeout=120, env=runtime.env)
            info = json.loads((tmp / 'result.json').read_text())
            if (isinstance(info, dict) and info.get('protocol') == 1 and info.get('version') == '2.18.0'
                    and {'kidney_cyst_left', 'kidney_cyst_right'} <= set(info.get('organs', []))
                    and info.get('devices') and Path(info.get('package_file', '')).is_file()):
                return replace(runtime, package_file=Path(info['package_file']))
            return None
        except InterruptedError:
            raise
        except (OSError, RuntimeError, ValueError, TypeError):
            return None


def find_runtime(config, cancel):
    python, weights = config
    first_compatible = None
    candidates = dict.fromkeys([python, *installed_pythons()])
    for candidate in candidates:
        if cancel.is_set():
            raise InterruptedError()
        if not candidate or not Path(candidate).is_absolute() or not Path(candidate).is_file():
            continue
        locations = list(dict.fromkeys(normalize_weights(w).absolute()
                         for w in [weights, *weight_locations(candidate)] if w))
        runtime = probe_runtime(ExistingRuntime(Path(candidate), locations[0]), cancel)
        if runtime is None:
            continue
        for location in locations:
            if verified_weights(location, cancel):
                return replace(runtime, models=location), True
        first_compatible = first_compatible or runtime
    return first_compatible, False
