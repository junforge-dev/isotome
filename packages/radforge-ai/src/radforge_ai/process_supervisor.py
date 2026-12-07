"""Bounded process-tree supervision with a host-wide, fail-closed inference slot."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from typing import Callable

ERROR_CODES = frozenset(
    {
        "invalid_manifest",
        "model_unavailable",
        "incompatible_api",
        "device_unavailable",
        "invalid_organs",
        "network_disabled",
        "runtime_unavailable",
        "inference_failed",
        "invalid_result",
        "out_of_memory",
    }
)
STAGES = frozenset({"preparing", "running", "validating"})
_QUARANTINED_SLOTS: list[tuple[object, object, object]] = []
_LOCAL_SLOT_LOCK = threading.Lock()


@dataclass(frozen=True)
class WorkerResult:
    returncode: int
    diagnostic_tail: str


class WorkerCancelled(Exception):
    pass


class WorkerTimeout(TimeoutError):
    pass


class WorkerBusy(RuntimeError):
    pass


class WorkerCleanupError(RuntimeError):
    """The slot remains quarantined; a new worker must not be started."""


class InferenceSlot:
    def __init__(
        self,
        *,
        posix_lock_path: str = "/tmp/radforge-local-ai.lock",
        windows_mutex_name: str = "Global\\RadForgeLocalAi",
        quarantined_slots: list[tuple[object, object, object]] | None = None,
        local_lock: threading.Lock | None = None,
        windows_slot_factory: Callable[[], object] | None = None,
        is_nt: Callable[[], bool] | None = None,
    ) -> None:
        self.fd = None
        self.mutex = None
        self.ipc_root: Path | None = None
        self._local_owned = False
        self._posix_lock_path = posix_lock_path
        self._windows_mutex_name = windows_mutex_name
        self._quarantined = _QUARANTINED_SLOTS if quarantined_slots is None else quarantined_slots
        self._local_lock = _LOCAL_SLOT_LOCK if local_lock is None else local_lock
        self._windows_slot_factory = windows_slot_factory
        self._is_nt = is_nt or (lambda: os.name == "nt")

    def acquire(self) -> None:
        if self._quarantined or not self._local_lock.acquire(blocking=False):
            raise WorkerBusy("busy")
        self._local_owned = True
        try:
            self._acquire_os()
        except BaseException:
            if not any(slot is self for slot, _, _ in self._quarantined):
                self._local_owned = False
                self._local_lock.release()
            raise

    def _acquire_os(self) -> None:
        if self._is_nt():
            if self._windows_slot_factory is not None:
                self.mutex = self._windows_slot_factory()
            else:
                from radforge_ai.windows_slot import WindowsSlot

                self.mutex = WindowsSlot(mutex_name=self._windows_mutex_name)
            try:
                acquired = self.mutex.acquire()  # type: ignore[attr-defined]
            except BaseException:
                self._quarantined.append((self, None, None))
                raise WorkerCleanupError("slot_ownership_failed") from None
            if not acquired:
                self.mutex.close()  # type: ignore[attr-defined]
                self.mutex = None
                raise WorkerBusy("busy")
            return
        import fcntl

        fd = os.open(
            self._posix_lock_path,
            os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
        )
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise OSError("invalid_slot")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise WorkerBusy("busy") from None
        except BaseException:
            os.close(fd)
            raise
        self.fd = fd

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.mutex is not None:
            self.mutex.close()  # type: ignore[attr-defined]
            self.mutex = None
        if self._local_owned:
            self._local_owned = False
            self._local_lock.release()


class WorkerReservation:
    """One supervision, owned from preparation through cleanup by one thread."""

    def __init__(self, slot: InferenceSlot, *, quarantined_slots: list[tuple[object, object, object]] | None = None) -> None:
        self._slot = slot
        self._owner = threading.get_ident()
        self._consumed = False
        self._closed = False
        self._quarantined = slot._quarantined if quarantined_slots is None else quarantined_slots

    @property
    def quarantined(self) -> bool:
        return any(slot is self._slot for slot, _, _ in self._quarantined)

    def consume(self) -> InferenceSlot:
        if threading.get_ident() != self._owner:
            raise RuntimeError("reservation_thread_mismatch")
        if self._consumed or self._closed:
            raise RuntimeError("reservation_consumed")
        self._consumed = True
        return self._slot

    def close(self) -> None:
        if threading.get_ident() != self._owner:
            raise RuntimeError("reservation_thread_mismatch")
        if not self._closed:
            self._closed = True
            if not self.quarantined:
                self._slot.close()


class OutputCollector:
    """Discard arbitrary output (which may contain PHI); retain allowlisted events."""

    def __init__(self, *, classify_uv_network: bool = False, event_prefix: bytes = b"DICOMVISION_AI ") -> None:
        self.stages: queue.Queue[str] = queue.Queue(maxsize=16)
        self.reason: str | None = None
        self.suppressed = False
        self.classify_uv_network = classify_uv_network
        self.uv_transport_failure = False
        self._event_prefix = event_prefix

    def drain(self, pipe, protocol: bool) -> None:
        pending = b""
        dropping = False
        tail = b""
        try:
            while chunk := pipe.read(8192):
                if not protocol:
                    self.suppressed = True
                    if self.classify_uv_network:
                        tail = (tail + chunk)[-1024:]
                    continue
                for part in chunk.splitlines(keepends=True):
                    ended = part.endswith(b"\n")
                    if not dropping:
                        pending += part
                        if len(pending) > 4096:
                            pending = b""
                            dropping = True
                            self.suppressed = True
                    if ended:
                        if not dropping:
                            self.line(pending)
                        pending = b""
                        dropping = False
            if pending and not dropping:
                self.line(pending)
            if tail.strip():
                self.uv_transport_failure = bool(
                    re.fullmatch(
                        rb"caused by: (?:connection refused|connection reset by peer|operation timed out|"
                        rb"connection closed before message completed|temporary failure in name resolution|"
                        rb"nodename nor servname provided, or not known)(?: \(os error [0-9]+\))?",
                        tail.strip().splitlines()[-1].strip().lower(),
                    )
                )
        except (OSError, ValueError):
            self.suppressed = True
        finally:
            pipe.close()

    def line(self, line: bytes) -> None:
        try:
            if not line.startswith(self._event_prefix):
                raise ValueError()
            value = json.loads(line[len(self._event_prefix):])
            if value.get("event") == "stage" and value.get("stage") in STAGES:
                try:
                    self.stages.put_nowait(value["stage"])
                except queue.Full:
                    pass
            elif value.get("event") == "error" and value.get("reason") in ERROR_CODES:
                self.reason = value["reason"]
            else:
                self.suppressed = True
        except (ValueError, TypeError, AttributeError, RecursionError):
            self.suppressed = True

    def deliver(self, on_stage: Callable[[str], None]) -> None:
        for _ in range(16):
            try:
                stage = self.stages.get_nowait()
            except queue.Empty:
                return
            on_stage(stage)

    def diagnostic(self) -> str:
        if self.uv_transport_failure:
            return "uv_transport_failure"
        return self.reason or ("worker_output_redacted" if self.suppressed else "")


def group_exists(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def signal_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def stop_unix_process_tree(process) -> None:
    if group_exists(process.pid):
        signal_group(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + 0.2
        while group_exists(process.pid):
            if time.monotonic() >= deadline:
                signal_group(process.pid, signal.SIGKILL)
                break
            process.poll()
            time.sleep(0.01)
    process.wait(timeout=5)
    deadline = time.monotonic() + 5
    while group_exists(process.pid):
        if time.monotonic() >= deadline:
            raise WorkerCleanupError("process_tree_cleanup_failed")
        time.sleep(0.01)


def build_worker_environment(root: Path) -> dict[str, str]:
    env = {
        key: os.environ[key]
        for key in ("SystemRoot", "WINDIR", "COMSPEC", "LANG", "LC_ALL")
        if key in os.environ
    }
    env.update(
        HOME=str(root),
        USERPROFILE=str(root),
        APPDATA=str(root),
        LOCALAPPDATA=str(root),
        TMPDIR=str(root),
        TEMP=str(root),
        TMP=str(root),
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONIOENCODING="utf-8",
        PATH=os.defpath,
        XDG_CONFIG_HOME=str(root),
        XDG_CACHE_HOME=str(root),
        NUMBA_CACHE_DIR=str(root / "numba"),
        MPLCONFIGDIR=str(root / "matplotlib"),
        PYTORCH_ENABLE_MPS_FALLBACK="0",
    )
    return env


@contextmanager
def worker_directory(*, prefix: str, dir: Path | None = None):
    root = Path(tempfile.mkdtemp(prefix=prefix, dir=dir))
    preserve = False
    try:
        yield root
    except WorkerCleanupError:
        preserve = True
        raise
    finally:
        if not preserve:
            shutil.rmtree(root)


def run_supervised_command(
    command,
    *,
    cancel: threading.Event,
    on_stage: Callable[[str], None],
    timeout: float,
    cwd: Path | str,
    env: dict[str, str],
    slot_factory: Callable[[], InferenceSlot],
    admission=None,
    reservation: WorkerReservation | None = None,
    monitor=None,
    classify_uv_network: bool = False,
    stop_unix: Callable[[object], None] = stop_unix_process_tree,
    windows_job_factory: Callable[[], object] | None = None,
    event_prefix: bytes = b"DICOMVISION_AI ",
    ipc_prefix: str = "dvai-",
    ipc_env_var: str = "DICOMVISION_AI_IPC_DIR",
    is_nt: Callable[[], bool] | None = None,
    popen=None,
    mkdtemp=None,
    rmtree=None,
    output_factory=None,
    quarantined_slots: list[tuple[object, object, object]] | None = None,
) -> WorkerResult:
    if cancel.is_set():
        raise WorkerCancelled("cancelled")
    guard = admission or nullcontext
    if reservation is None:
        slot = slot_factory()
        with guard():
            slot.acquire()
    else:
        slot = reservation.consume()
    process = None
    job = None
    readers = []
    output_cls = OutputCollector if output_factory is None else output_factory
    output = output_cls(classify_uv_network=classify_uv_network, event_prefix=event_prefix)
    nt_mode = os.name == "nt" if is_nt is None else is_nt()
    spawn_fn = subprocess.Popen if popen is None else popen
    mkdtemp_fn = tempfile.mkdtemp if mkdtemp is None else mkdtemp
    rmtree_fn = shutil.rmtree if rmtree is None else rmtree
    quarantine_list = _QUARANTINED_SLOTS if quarantined_slots is None else quarantined_slots
    cleaned = False
    ipc_identity = None
    try:
        if cancel.is_set():
            raise WorkerCancelled("cancelled")
        if monitor is not None:
            monitor()
        options = {"start_new_session": True}
        if nt_mode:
            if windows_job_factory is not None:
                job = windows_job_factory()
            else:
                from radforge_ai.windows_slot import WindowsJob

                job = WindowsJob()
            options = {"creationflags": 0x00000004 | 0x08000000 | 0x00000200}
        started = time.monotonic()
        with guard():
            if cancel.is_set():
                raise WorkerCancelled("cancelled")
            try:
                if not nt_mode:
                    slot.ipc_root = Path(mkdtemp_fn(prefix=ipc_prefix, dir="/tmp")).resolve()
                    info = slot.ipc_root.lstat()
                    ipc_identity = (info.st_dev, info.st_ino)
                    env = dict(env, **{ipc_env_var: str(slot.ipc_root)})
                process = spawn_fn(
                    command,
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    **options,
                )
            except OSError:
                return WorkerResult(-1, "worker_start_failed")
            if job is not None:
                job.attach_and_resume(int(process._handle))  # type: ignore[attr-defined]
        for pipe, protocol in ((process.stdout, True), (process.stderr, False)):
            thread = threading.Thread(target=output.drain, args=(pipe, protocol), daemon=True)
            thread.start()
            readers.append(thread)
        while True:
            output.deliver(on_stage)
            if monitor is not None:
                monitor()
            if cancel.is_set():
                raise WorkerCancelled("cancelled")
            if time.monotonic() - started >= timeout:
                raise WorkerTimeout("worker_timeout")
            code = process.poll()
            if code is not None:
                break
            cancel.wait(0.01)
    finally:
        try:
            if process is not None:
                if job is not None:
                    job.close()  # type: ignore[attr-defined]
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=5)
                else:
                    stop_unix(process)
            elif job is not None:
                job.close()  # type: ignore[attr-defined]
            for reader in readers:
                reader.join(timeout=5)
                if reader.is_alive():
                    raise WorkerCleanupError("process_pipe_cleanup_failed")
            if process is not None:
                process.stdout.close()
                process.stderr.close()
            if slot.ipc_root is not None:
                try:
                    info = slot.ipc_root.lstat()
                    if (
                        (info.st_dev, info.st_ino) != ipc_identity
                        or not stat.S_ISDIR(info.st_mode)
                        or info.st_uid != os.getuid()
                        or stat.S_IMODE(info.st_mode) != 0o700
                    ):
                        raise OSError("invalid_ipc_directory")
                    rmtree_fn(slot.ipc_root)
                    slot.ipc_root = None
                except OSError:
                    raise WorkerCleanupError("ipc_cleanup_failed") from None
            cleaned = True
        except WorkerCleanupError:
            raise
        except BaseException:
            raise WorkerCleanupError("process_tree_cleanup_failed") from None
        finally:
            if cleaned and reservation is None:
                slot.close()
            elif not cleaned:
                target_quarantine = getattr(slot, "_quarantined", quarantine_list)
                target_quarantine.append((slot, job, process))
    output.deliver(on_stage)
    if cancel.is_set():
        raise WorkerCancelled("cancelled")
    return WorkerResult(code, output.diagnostic())
