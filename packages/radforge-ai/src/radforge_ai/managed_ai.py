"""Install optional AI tools into private, independently replaceable environments."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import platform
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
from time import monotonic
from urllib import error, request
from urllib.parse import urlsplit
import uuid
import zipfile

from radforge_core.messages import message

from radforge_ai.existing_totalseg import ExistingRuntime, find_runtime, registered_runtime, verified_weights
from radforge_ai.local_segmentation_environment import normalize_weights, weight_locations
from radforge_ai.local_inference_process import external_dll_directory, external_environment, terminate_tree
from radforge_ai.totalsegmentator_bridge import MODEL, TRAINER, model_io_path

ASSETS = Path(__file__).with_name('managed_ai_assets')
TOOLS = ('totalseg', 'nodules', 'radiomics')
PYPI = 'https://files.pythonhosted.org/packages/'
TUNA_PYPI = 'https://mirrors.tuna.tsinghua.edu.cn/pypi/web/'
UV = {
    'darwin-arm64': ('7b/5e/cf7b94ed3b1932c2a62573dcd388ad6c1da5c52111cd71ab7f20faa4a0aa/uv-0.11.26-py3-none-macosx_11_0_arm64.whl',
                     '7b6d078d2ce83897884c2330c0676f27be4bf3d223fb2a409460f579fb5f0a98'),
    'darwin-x86_64': ('ec/80/525b73c8188e7052343e7109466a08fcd5195055aff4b0346ce3622e48cb/uv-0.11.26-py3-none-macosx_10_12_x86_64.whl',
                      'a58a06e5a4b0035538d3ab4160ad74c716076ea7148eb3317171c6276ac020b4'),
    'windows-amd64': ('d0/13/9c588226d5b478328d739e654944430719f3ffe8999d6a24d425ec9664ab/uv-0.11.26-py3-none-win_amd64.whl',
                      'd95567e9470dc48ff03265f420c3c6973f6437f18a79d5e00b6eb4b2d9379907'),
}
RADIO = {
    'darwin-arm64': ('pyradiomics-3.1.0-cp39-cp39-macosx_11_0_arm64.whl',
                     '79d48e9484ba14760a2932d4ebcfd45b693be06364ec35ffcdc03125d422e0ff'),
    'darwin-x86_64': (PYPI + 'd0/09/80f28d9dd26e6952d779f2fff6fc37a61a6f5bbfcfc7bd96864a7b84fa9f/pyradiomics-3.1.0-cp39-cp39-macosx_11_0_x86_64.whl',
                      '8552b9cfa77502ff071d7cb8a1aa3388d23abbce5ea0819864128469c9139a1e'),
    'windows-amd64': (PYPI + '0c/42/9bcefd036d0170295df6a545433548917c71687e029bae9d87e8a720432d/pyradiomics-3.1.0-cp39-cp39-win_amd64.whl',
                      '1411f19206a844404110e31c9a211b0e10ae6e32b04153747c7c139fa466fcec'),
}
BUNDLE = ('https://huggingface.co/MONAI/lung_nodule_ct_detection/resolve/'
          '9d6622fda0e52be0a4155fed2e0afb9c17bcd80b/')
BUNDLE_FILES = {
    'configs/inference.json': 'd8e69c1ac4fa419181d0af3a03d5a6aef7f8f4cb1e46cfecbc4dc6879090cda3',
    'models/model.pt': 'b5e79231466adae93a6fe8e8594029e9add142914e223b879aa0343bb2402d01',
}
TOTAL_ARCHIVE = ('https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/'
                 + MODEL + '.zip')
TOTAL_DIGEST = '0baa2c8de2975600eb31801dd5c1825cd2b356f794498659cf3348714c073394'
PINNED_MODEL_SIZES = {
    (TOTAL_ARCHIVE, TOTAL_DIGEST): 135386075,
    (BUNDLE + 'models/model.pt?download=true', BUNDLE_FILES['models/model.pt']): 83709381,
}
TOTAL_FILES = tuple(f'{MODEL}/{TRAINER}/{name}' for name in
                    ('plans.json', 'dataset.json', 'fold_0/checkpoint_final.pth'))
MODEL_FILES = {'totalseg': TOTAL_FILES, 'nodules': tuple(BUNDLE_FILES), 'radiomics': ()}
CHECK = {
    'radiomics': 'from radiomics import featureextractor, cMatrices, cShape; import SimpleITK, pywt',
    'totalseg': 'from totalsegmentator.python_api import get_task_config; import SimpleITK; '
                'assert get_task_config("total", fast=True, quiet=True)["task_id"] == 297',
    'nodules': 'from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector; '
               'import torch, torchvision, nibabel, SimpleITK, scipy',
}


@dataclass(frozen=True)
class ToolPaths:
    root: Path

    @property
    def scripts(self):
        return self.root / 'venv' / ('Scripts' if os.name == 'nt' else 'bin')

    @property
    def python(self):
        return self.scripts / ('python.exe' if os.name == 'nt' else 'python')

    @property
    def models(self):
        return self.root / 'models'

    @property
    def env(self):
        return {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONNOUSERSITE': '1',
                'TOTALSEG_WEIGHTS_PATH': str(model_io_path(self.models))}


def default_root():
    if os.name == 'nt':
        parent = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local'))
    else:
        parent = Path.home() / 'Library' / 'Application Support'
    return parent / 'VoxPlane' / 'AI-tools'


def requirements(tool):
    if tool not in TOOLS:
        raise ValueError('Unknown AI tool')
    platforms = ('Windows x64, macOS 11+ Intel or Apple Silicon' if tool == 'radiomics'
                 else 'Windows x64, macOS 14+ Apple Silicon')
    names = {'totalseg': 'TotalSegmentator', 'nodules': 'MONAI', 'radiomics': 'PyRadiomics'}
    return {'name': names[tool], 'purposeId': 'ai.purpose.' + tool,
            'min_free_gib': {'totalseg': 10, 'nodules': 4, 'radiomics': 2}[tool],
            'platforms': platforms, 'device': 'CPU / Apple MPS' if tool == 'totalseg' else 'CPU'}


def _target(tool):
    if tool not in TOOLS:
        raise ValueError('Unknown AI tool')
    key = f'{platform.system().lower()}-{platform.machine().lower()}'
    if key not in UV:
        return None
    if key.startswith('darwin'):
        minimum = 11 if tool == 'radiomics' else 14
        if int(platform.mac_ver()[0].split('.')[0]) < minimum:
            return None
        if tool != 'radiomics' and key == 'darwin-x86_64':
            return None
    return key


def paths(tool, *, root=None):
    """Read the atomic completion record and verify expected local files exist."""
    folder = Path(root or default_root()) / tool
    if tool == 'totalseg':
        external = registered_runtime(folder)
        if external:
            return external
    return _managed_paths(tool, folder)


def _managed_paths(tool, folder):
    target = _target(tool)
    try:
        record = json.loads((folder / 'current.json').read_text(encoding='utf-8'))
        if target is None or record['version'] != 1 or record['target'] != target or not re.fullmatch('[a-f0-9]{32}', record['id']):
            return None
        if 'base_python' in record:
            path, size, modified = record['base_python']
            stat = Path(path).stat()
            if (stat.st_size, stat.st_mtime_ns) != (size, modified):
                return None
        result = ToolPaths(folder / record['id'])
        if not result.python.is_file():
            return None
        if set(record['files']) != set(MODEL_FILES[tool]):
            return None
        for filename, size in record['files'].items():
            if not isinstance(size, int) or size < 1 or (model_io_path(result.models) / filename).stat().st_size != size:
                return None
        return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def status(tool, *, root=None):
    if paths(tool, root=root):
        return 'ready'
    return 'available' if _target(tool) else 'unsupported'


def _check(cancel):
    if cancel.is_set():
        raise InterruptedError('Installation cancelled')


@dataclass(frozen=True)
class DownloadProgress:
    received: int
    total: int


def _copy(src, dst, cancel, digest=None, report=None, total=0):
    received = 0
    next_update = 0
    # On a slow HTTP transfer, read(size) can wait for a whole MiB. Process
    # available bytes so progress and cancellation follow incoming data.
    read = getattr(src, 'read1', src.read) if report else src.read
    while True:
        _check(cancel)
        block = read(1024 * 1024)
        if not block:
            if report:
                report(DownloadProgress(received, total))
            return
        if digest is not None:
            digest.update(block)
        if dst is not None:
            dst.write(block)
        if report:
            received += len(block)
            now = monotonic()
            if now >= next_update:
                report(DownloadProgress(received, total))
                next_update = now + 0.4


def _download(url, digest, cache, cancel, report=None):
    """Publish only completely downloaded and verified content to the shared cache."""
    # Multiple tools share the bootstrap wheel and may install at the same time.
    # Serialize only this digest. Reuse the partial filename after a forced exit.
    lock = cache / '.locks' / digest
    lock.mkdir(parents=True, exist_ok=True)
    with _lock(lock, cancel):
        return _download_locked(url, digest, cache, lock / 'partial', cancel, report)


def _download_locked(url, digest, cache, pending, cancel, report):
    cached = cache / digest
    if cached.is_file():
        actual = hashlib.sha256()
        with cached.open('rb') as src:
            _copy(src, None, cancel, actual)
        if actual.hexdigest() == digest:
            return cached
    try:
        source = url
        model_size = PINNED_MODEL_SIZES.get((url, digest))
        last_report = -1
        next_update = 0

        def model_progress(count):
            nonlocal last_report, next_update
            now = monotonic()
            if report and count > last_report and (now >= next_update or count == model_size):
                report(DownloadProgress(count, model_size))
                last_report = count
                next_update = now + .4

        for attempt in range(3):
            _check(cancel)
            try:
                actual = hashlib.sha256()
                context = ssl.create_default_context()
                # A frozen interpreter may reference the build machine's CA directory.
                # Windows loads ROOT from the system store in create_default_context.
                if sys.platform == 'darwin' and Path('/etc/ssl/cert.pem').is_file():
                    context.load_verify_locations('/etc/ssl/cert.pem')
                if model_size:
                    from radforge_ai.model_download import fetch
                    fetch(source, pending, model_size, context, cancel, model_progress)
                    with pending.open('rb') as src:
                        _copy(src, None, cancel, actual)
                else:
                    with request.urlopen(source, timeout=20, context=context) as src, pending.open('wb') as dst:
                        length = getattr(src, "headers", {}).get("Content-Length", "")
                        _copy(src, dst, cancel, actual, report, int(length) if str(length).isdigit() else 0)
                if actual.hexdigest() != digest:
                    raise ValueError(message('ai.checksumFailed', name=url.split('/')[-1]))
                os.replace(pending, cached)
                return cached
            except InterruptedError:
                raise
            except (error.URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
                permanent_http_error = (isinstance(exc, error.HTTPError) and exc.code < 500
                                        and exc.code not in (403, 408, 429))
                certificate_error = isinstance(getattr(exc, 'reason', None), ssl.SSLCertVerificationError)
                if attempt == 2 or permanent_http_error or certificate_error:
                    detail = str(exc) if isinstance(exc, error.HTTPError) else str(getattr(exc, 'reason', exc))
                    raise RuntimeError(message('ai.downloadFailed', host=urlsplit(source).hostname,
                                               reason=detail)) from exc
                if source == url and url.startswith(PYPI):
                    source = TUNA_PYPI + 'packages/' + url.removeprefix(PYPI)
                    if report:
                        report('Retrying via TUNA')
                cancel.wait(1 + attempt)
    finally:
        pending.unlink(missing_ok=True)


def _run(command, env, work, cancel):
    _check(cancel)
    job = None
    options = {'start_new_session': True}
    if os.name == 'nt':
        from radforge_ai.windows_inference_job import WindowsInferenceJob
        job = WindowsInferenceJob()
        options = {'creationflags': subprocess.CREATE_NO_WINDOW | 4}
    try:
        with contextlib.ExitStack() as stack:
            log = stack.enter_context(tempfile.TemporaryFile())
            if os.name != 'nt' and (work / '.incomplete').exists():
                import fcntl
                lease = stack.enter_context((work / '.incomplete').open('rb'))
                fcntl.flock(lease, fcntl.LOCK_SH)
                options['pass_fds'] = (lease.fileno(),)
            with external_dll_directory():
                proc = subprocess.Popen(command, cwd=work, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **options)
            try:
                if job:
                    job.attach_and_resume(proc.pid)
                while proc.poll() is None:
                    if cancel.wait(.15):
                        raise InterruptedError('Installation cancelled')
                log.seek(max(0, log.tell() - 8192))
                output = log.read().decode('utf-8', errors='replace').strip()
                if proc.returncode:
                    raise RuntimeError(output or message('ai.installerExit', code=proc.returncode))
                return output
            finally:
                if proc.poll() is None:
                    terminate_tree(proc)
    finally:
        if job:
            job.close()


@contextlib.contextmanager
def _lock(folder, cancel):
    """An OS lock also releases after a crash; environments never move after creation."""
    with (folder / '.install.lock').open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            if not handle.tell():
                handle.write(b'0')
                handle.flush()
            def acquire():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            def acquire():
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            _check(cancel)
            try:
                acquire()
                break
            except (BlockingIOError, PermissionError):
                cancel.wait(.2)
        yield


def _install_models(tool, result, cache, cancel, report, *, local_weights=()):
    models = model_io_path(result.models)
    models.mkdir()
    if tool == 'nodules':
        for name, digest in BUNDLE_FILES.items():
            report('Downloading ' + name)
            data = _download(BUNDLE + name + '?download=true', digest, cache, cancel, report)
            dest = models / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(data, dest)
    elif tool == 'totalseg':
        for source in local_weights:
            if not verified_weights(source, cancel):
                continue
            report('Using existing CT fast model')
            for name in TOTAL_FILES:
                dest = models / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with (model_io_path(source) / name).open('rb') as src, dest.open('wb') as dst:
                    _copy(src, dst, cancel)
            if not verified_weights(result.models, cancel):
                raise ValueError(message('ai.modelChanged'))
            return
        report('Downloading CT fast model 297')
        data = _download(TOTAL_ARCHIVE, TOTAL_DIGEST, cache, cancel, report)
        report('Unpacking model')
        with zipfile.ZipFile(data) as archive:
            for member in TOTAL_FILES:
                dest = models / member
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, dest.open('wb') as dst:
                    _copy(src, dst, cancel)


def _base_python(uv, version, target, env, work, cancel):
    # uv checks the interpreter's implementation, architecture and exact patch release.
    platforms = {'windows-amd64': 'windows-x86_64', 'darwin-arm64': 'macos-aarch64',
                 'darwin-x86_64': 'macos-x86_64'}
    request = f'cpython-{version}-{platforms[target]}-none'
    discovery = dict(env)
    discovery.pop('UV_PYTHON_INSTALL_DIR', None)
    try:
        path = _run([uv, 'python', 'find', '--no-project', '--system', '--offline', '--resolve-links',
                     request], discovery, work, cancel)
    except RuntimeError:
        return None  # No matching interpreter. Use the app's private Python installation.
    if path and Path(path).is_absolute() and Path(path).is_file():
        return Path(path)
    return None


def _prepare_existing_totalseg(folder, config, cancel, report):
    report('Checking existing TotalSegmentator')
    runtime, has_weights = find_runtime(config, cancel)
    if runtime is None:
        return None
    if not has_weights:
        models = folder / 'shared-models'
        if not verified_weights(models, cancel):
            # Extraction never touches the user's model directory. Publish only complete output.
            with tempfile.TemporaryDirectory(dir=model_io_path(folder)) as stage:
                staged = ExistingRuntime(runtime.python, Path(stage) / 'models')
                _install_models('totalseg', staged, folder.parent / 'downloads', cancel, report)
                _check(cancel)
                if models.exists():
                    models = folder / ('shared-models-' + uuid.uuid4().hex)
                staged.models.rename(models)
        runtime = replace(runtime, models=models)
    _check(cancel)
    marker = folder / 'existing.tmp'
    marker.write_text(json.dumps(dict(version=1, python=str(runtime.python),
                                     models=str(runtime.models), package_file=str(runtime.package_file),
                                     files=runtime.signature())), encoding='utf-8')
    os.replace(marker, folder / 'existing.json')
    return runtime


def install(tool, cancel, on_event, *, root=None, segmentation_config=('', '')):
    """Report installation stages and per-file download progress from the worker thread."""
    target = _target(tool)
    base = Path(root or default_root()).expanduser().resolve()
    cache = base / 'downloads'
    folder = base / tool
    folder.mkdir(parents=True, exist_ok=True)
    with _lock(folder, cancel):
        installed = _managed_paths(tool, folder)
        if tool == 'totalseg':
            linked = registered_runtime(folder)
            python, weights = segmentation_config
            if linked and not python and not weights:
                python, weights = str(linked.python), str(linked.models)
            if not installed or (python and Path(python) != installed.python
                                 or weights and normalize_weights(weights) != installed.models):
                existing = _prepare_existing_totalseg(folder, (python, weights), cancel, on_event)
                if existing:
                    return existing
        if installed:
            if tool == 'totalseg':
                (folder / 'existing.json').unlink(missing_ok=True)
            return installed
        if not target:
            raise RuntimeError(message('ai.noRuntime'))
        # Only a transaction which never published its completion record carries
        # this marker. Keep old completed environments for already-running jobs.
        for marker in folder.glob('*/.incomplete'):
            if re.fullmatch('[0-9a-f]{32}', marker.parent.name) and not marker.parent.is_symlink():
                if os.name != 'nt':
                    import fcntl
                    with marker.open('rb') as lease:
                        try:
                            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                shutil.rmtree(model_io_path(marker.parent))
        minimum = requirements(tool)['min_free_gib']
        if shutil.disk_usage(folder).free < minimum * 1024**3:
            raise OSError(message('ai.freeSpace', amount=minimum))
        generation = uuid.uuid4().hex
        result = ToolPaths(folder / generation)
        result.root.mkdir()
        try:
            pending = result.root / '.incomplete'
            pending.touch()
            on_event('Preparing verified installer')
            uv_file, digest = UV[target]
            uv_wheel = _download(PYPI + uv_file, digest, cache, cancel, on_event)
            on_event('Preparing verified installer')
            name = 'uv.exe' if os.name == 'nt' else 'uv'
            uv = result.root / name
            with zipfile.ZipFile(uv_wheel) as whl, whl.open('uv-0.11.26.data/scripts/' + name) as src, uv.open('wb') as dst:
                _copy(src, dst, cancel)
            uv.chmod(0o700)
            env = {k: v for k, v in external_environment().items()
                   if not k.startswith(('UV_', 'PIP_', 'PYTHON', 'QT_', 'DYLD_', '_PYI_'))
                   and k not in ('VIRTUAL_ENV', 'CONDA_PREFIX', '__PYVENV_LAUNCHER__')}
            for scheme, proxy in request.getproxies().items():
                if scheme in ('http', 'https'):
                    env.setdefault(scheme.upper() + '_PROXY', proxy)
            env.update(UV_PYTHON_INSTALL_DIR=str(base / 'python'), UV_PYTHON_NO_REGISTRY='1',
                       UV_CACHE_DIR=str(base / 'package-cache'), UV_NO_CONFIG='1', UV_SYSTEM_CERTS='1', UV_INDEX_URL='https://pypi.org/simple',
                       PYTHONNOUSERSITE='1', PYTHONUTF8='1')
            version = '3.9.25' if tool == 'radiomics' else '3.12.13'
            base_python = _base_python(uv, version, target, env, result.root, cancel)
            if base_python:
                on_event('Using compatible Python')
                _run([uv, 'venv', '--no-python-downloads', '--python', base_python, result.root / 'venv'],
                     env, result.root, cancel)
            else:
                on_event('Installing Python ' + version)
                _run([uv, 'python', 'install', version, '--no-bin', '--no-registry'], env, result.root, cancel)
                _run([uv, 'venv', '--managed-python', '--python', version, result.root / 'venv'],
                     env, result.root, cancel)
            on_event('Installing locked dependencies')
            pip = [uv, 'pip', 'install', '--python', result.python]
            command = [*pip, '--require-hashes', '-r', ASSETS / f'{tool}-{target}.txt']
            try:
                _run(command, env, result.root, cancel)
            except RuntimeError as exc:
                # uv includes the underlying transport error in its diagnostic.
                reason = str(exc).lower()
                if not any(term in reason for term in ('connection refused', 'connection reset', 'dns error',
                                                        'timed out', 'network timeout', 'error sending request',
                                                        'temporary failure in name resolution')):
                    raise
                _check(cancel)
                on_event('Retrying via TUNA')
                _run(command, env | {'UV_INDEX_URL': TUNA_PYPI + 'simple'}, result.root, cancel)
            if tool == 'radiomics':
                url, digest = RADIO[target]
                if url.startswith('https:'):
                    wheel = result.root / url.rsplit('/', 1)[-1]
                    shutil.copyfile(_download(url, digest, cache, cancel, on_event), wheel)
                else:
                    wheel = ASSETS / url
                    if hashlib.sha256(wheel.read_bytes()).hexdigest() != digest:
                        raise ValueError(message('ai.checksumFailed', name='PyRadiomics'))
                _run([*pip, '--no-deps', wheel], env, result.root, cancel)
            local_weights = []
            if tool == 'totalseg':
                python, weights = segmentation_config
                local_weights = [normalize_weights(p) for p in [weights, *weight_locations(python)] if p]
            _install_models(tool, result, cache, cancel, on_event, local_weights=local_weights)
            on_event('Checking installed runtime')
            _run([result.python, '-I', '-c', CHECK[tool]], env | result.env, result.root, cancel)
            _check(cancel)
            models = model_io_path(result.models)
            files = {p.relative_to(models).as_posix(): p.stat().st_size
                     for p in models.rglob('*') if p.is_file()}
            marker = result.root / 'complete.json'
            record = dict(version=1, target=target, id=generation, files=files)
            if base_python:
                stat = base_python.stat()
                record['base_python'] = [str(base_python), stat.st_size, stat.st_mtime_ns]
            marker.write_text(json.dumps(record), encoding='utf-8')
            uv.unlink()
            pending.unlink()
            os.replace(marker, folder / 'current.json')
            if tool == 'totalseg':
                (folder / 'existing.json').unlink(missing_ok=True)
            return result
        except BaseException:
            shutil.rmtree(model_io_path(result.root), ignore_errors=True)
            raise
