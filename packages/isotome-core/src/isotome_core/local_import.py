"""Prepare local inputs in a private session directory; never extract into sources."""
from isotome_core.messages import message as _msg

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import bz2
import gzip
import io
import lzma
import re
import shutil
import stat
import tarfile
import tempfile
import zipfile
import time

from isotome_core.dicom_scanner import _iter_visible_files


class ImportCancelled(Exception):
    pass


class ImportErrorDetail(ValueError):
    """User-readable import error without patient paths or archive member names."""


@dataclass(frozen=True, slots=True)
class LocalImportSource:
    """A path picked as a file or as a directory, including on retry."""

    path: str
    directory: bool

    def __fspath__(self):
        return self.path

    def accepts(self, mode):
        return stat.S_ISDIR(mode) if self.directory else stat.S_ISREG(mode)


class _SevenZipInput(io.BufferedReader):
    """Only limit compressed payload reads. Headers require exact-length reads."""

    payload_limit = None

    def read(self, size=-1):
        if self.payload_limit is not None and size is not None and size > self.payload_limit:
            size = self.payload_limit
        return super().read(size)


@contextmanager
def _seven_zip_members(path):
    import py7zr

    with _SevenZipInput(io.FileIO(path, "rb")) as stream, py7zr.SevenZipFile(stream, "r") as archive:
        if archive.needs_password():
            raise ImportErrorDetail(_msg('text.0207'))
        members = archive.list()
        # No stream information exists in an empty or directory-only archive.
        if len(members) < 2 or not any(item.uncompressed for item in members):
            yield archive, members
            return
        info = archive.archiveinfo()
        if info.blocks <= 1:
            # A solid stream decodes many slices with one LZMA decoder. Feeding
            # 1 MiB per small output file can queue most of a study inside it.
            if info.solid and info.method_names in (["LZMA"], ["LZMA2"]):
                stream.payload_limit = 64 * 1024
            yield archive, members
            return
    # Independent blocks need a path for py7zr's parallel readers. Validate
    # the member list of the actual open archive used for extraction.
    with py7zr.SevenZipFile(path, "r") as archive:
        if archive.needs_password():
            raise ImportErrorDetail(_msg('text.0207'))
        yield archive, archive.list()


@dataclass(frozen=True)
class ImportLimits:
    max_files: int = 100_000
    max_file_bytes: int = 8 * 1024**3
    max_total_bytes: int = 32 * 1024**3
    max_depth: int = 3
    max_rar_dictionary_bytes: int = 512 * 1024**2


def archive_kind(path, *, header=None):
    name = path.name.lower()
    if name.endswith(
        (".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".tar")
    ):
        return "tar"
    if name.endswith(".zip"):
        return "zip"
    if name.endswith(".7z"):
        return "7z"
    if name.endswith((".rar", ".r00")):
        return "rar"
    if name.endswith(".gz"):
        return "gz"
    if name.endswith(".bz2"):
        return "bz2"
    if name.endswith(".xz"):
        return "xz"
    # Archives are sometimes sent without an extension.
    if header is None:
        with path.open("rb") as stream:
            header = stream.read(8)
    if header.startswith(b"PK\x03\x04"):
        return "zip"
    if header.startswith(b"7z\xbc\xaf\x27\x1c"):
        return "7z"
    if header.startswith(b"Rar!"):
        return "rar"
    if header.startswith(b"\x1f\x8b"):
        return "gz"
    return ""


def safe_member(name):
    name = str(name).replace("\\", "/")
    parts = PurePosixPath(name).parts
    if (
        not parts
        or name.startswith("/")
        or any(part in ("..", "") for part in parts)
        or any(":" in p or "\0" in p or p.endswith((" ", ".")) for p in parts)
        or any(
            re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", p)
            for p in parts
        )
    ):
        raise ImportErrorDetail(_msg('text.0193'))
    return Path(*parts)


class LocalImportStore:
    """Keep extracted inputs alive until render/export workers have shut down."""

    def __init__(self, root=None, limits=ImportLimits()):
        self._temporary = None
        self._root = Path(root) if root is not None else None
        self.limits = limits
        self._archive_sources = {}
        self._pending_archives = None

    def source_for(self, path):
        """Resolve extracted instances back to the persistent outer archive."""
        path = Path(path).resolve()
        for folder, source in reversed(tuple(self._archive_sources.items())):
            if path.is_relative_to(folder):
                return source
        return path

    @property
    def root(self):
        if self._root is None:
            self._temporary = tempfile.TemporaryDirectory(prefix="voxplane-import-")
            self._root = Path(self._temporary.name)
        self._root = self._root.resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        return self._root

    def cleanup(self):
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None
            self._root = None
        self._archive_sources.clear()
        self._pending_archives = None

    @property
    def accepted_archives(self):
        pending = self._pending_archives
        return tuple(source for folder, source in self._archive_sources.copy().items()
                     if pending is None or folder not in pending)

    def _register_archive(self, folder, path):
        source = self.source_for(path)
        if self._pending_archives is not None:
            self._pending_archives.add(folder)
        self._archive_sources[folder] = source

    def _discard(self, folders):
        for folder in folders:
            self._archive_sources.pop(folder, None)
            shutil.rmtree(folder, ignore_errors=True)

    @contextmanager
    def staged_inputs(self, paths, **options):
        """Keep extracted files as soon as a scan publishes a viewable snapshot.

        A store has one active scan. Previously published previews can outlive
        cancellation or a later scan error. Keep whole containing directories,
        including any companion files, until the session is closed.
        """
        if self._pending_archives is not None:
            raise RuntimeError("Concurrent scans require separate import stores")
        pending = set()
        self._pending_archives = pending

        def retain(referenced_paths):
            if not pending:
                return
            for path in referenced_paths:
                pending.difference_update(path.parents)
                if not pending:
                    break

        try:
            files = self.prepare(paths, **options)
            try:
                yield files, retain
            finally:
                self._discard(pending)
        finally:
            self._pending_archives = None

    def prepare(self, paths, *, cancelled=lambda: False, progress=lambda message: None, before_archive=None):
        """Call before_archive(path) once per outer archive before extracting it.

        The observer runs on the importing thread. An exception aborts the batch
        and removes its new extractions. Nested archives share the outer source.
        """
        preparation = _Preparation(self, cancelled, progress, before_archive)
        try:
            preparation.report(_msg('text.0194'), force=True)
            result, seen = [], set()
            for value in paths:
                preparation.check()
                try:
                    path = Path(value).expanduser().resolve()
                    if path in seen and not isinstance(value, LocalImportSource):
                        continue
                    mode = path.stat().st_mode
                except (FileNotFoundError, NotADirectoryError):
                    raise ImportErrorDetail(_msg('text.0195')) from None
                except (OSError, ValueError):
                    raise ImportErrorDetail(_msg('text.0545')) from None
                # Dispatch on this same observation. A second is_dir() can
                # turn a selected file into a recursive walk after a rename.
                if isinstance(value, LocalImportSource) and not value.accepts(mode):
                    raise ImportErrorDetail(_msg('text.0545'))
                if path in seen:
                    continue
                seen.add(path)
                if stat.S_ISDIR(mode):
                    def unreadable(error):
                        raise ImportErrorDetail(_msg('text.0196')) from error
                    def checkpoint():
                        preparation.check()
                        preparation.report(_msg('text.0194'))
                    for file in _iter_visible_files(path, checkpoint=checkpoint, onerror=unreadable):
                        if (
                            self._root is not None
                            and not path.is_relative_to(self._root)
                            and file.resolve().is_relative_to(self._root)
                        ):
                            continue
                        if not file.is_symlink():
                            result.extend(preparation.input(file, 0))
                elif stat.S_ISREG(mode):
                    result.extend(preparation.input(path, 0))
                else:
                    raise ImportErrorDetail(_msg('text.0197'))
            preparation.check()
            # input() has already resolved each path and deduplicated it in
            # discovery order, including files from nested archives.
            return tuple(result)
        except BaseException:
            self._discard(preparation.created)
            raise


class _Preparation:
    def __init__(self, store, cancelled, progress, before_archive=None):
        self.store, self.cancelled, self.progress = store, cancelled, progress
        self.before_archive = before_archive
        self.created, self.seen = [], set()
        self._copied_headers = {}
        self._last_parent = None
        self.count, self.bytes = 0, 0
        self._last_report = 0.0
        self._phase = _msg('text.0194')

    def report(self, phase=None, *, force=False):
        if phase:
            self._phase = phase
        now = time.monotonic()
        if force or now - self._last_report >= 0.15:
            self._last_report = now
            detail = _msg('text.0198', value1=f'{self.count:,}')
            if self.bytes:
                detail += _msg('text.0199', value1=f'{self.bytes / 1024 ** 2:.1f}')
            self.progress(self._phase + detail)

    def check(self):
        if self.cancelled():
            raise ImportCancelled()

    def count_file(self, size=0):
        self.check()
        self.count += 1
        if self.count > self.store.limits.max_files:
            raise ImportErrorDetail(_msg('text.0200', value1=f'{self.store.limits.max_files:,}'))
        if size < 0 or size > self.store.limits.max_file_bytes:
            raise ImportErrorDetail(_msg('text.0201'))

    def account(self, size, file_size):
        self.check()
        self.bytes += size
        self.report()
        limits = self.store.limits
        if file_size > limits.max_file_bytes or self.bytes > limits.max_total_bytes:
            raise ImportErrorDetail(_msg('text.0202'))

    def copy(self, source, target):
        parent = target.parent
        if parent != self._last_parent:
            parent.mkdir(parents=True, exist_ok=True)
            self._last_parent = parent
        total = 0
        header = b""
        with target.open("xb") as output:
            while True:
                self.check()
                data = source.read(1024 * 1024)
                if not data:
                    break
                if len(header) < 8:
                    header += data[:8 - len(header)]
                total += len(data)
                self.account(len(data), total)
                output.write(data)
        # A large study can contain thousands of files. Retain just the
        # signature for the nested-archive check, including short reads.
        self._copied_headers[target] = header
        return target

    def member(self, root, name, used):
        relative = safe_member(name)
        key = relative.as_posix().casefold()
        if key in used:
            raise ImportErrorDetail(_msg('text.0203'))
        used.add(key)
        return root / relative

    def input(self, path, depth):
        self.check()
        path = path.resolve()
        if path in self.seen:
            return []
        self.seen.add(path)
        try:
            kind = archive_kind(path, header=self._copied_headers.pop(path, None))
        except OSError as error:
            raise ImportErrorDetail(_msg('text.0204')) from error
        if not kind:
            if depth == 0:
                self.count_file()
            return [path]
        if depth >= self.store.limits.max_depth:
            raise ImportErrorDetail(_msg('text.0205'))
        if depth == 0 and self.before_archive is not None:
            self.before_archive(path)
            self.check()
        root = Path(tempfile.mkdtemp(prefix="archive-", dir=self.store.root))
        self.created.append(root)
        self.store._register_archive(root, path)
        self.report(_msg('text.0206'))
        used, extracted = set(), []
        try:
            if kind == "zip":
                with zipfile.ZipFile(path) as archive:
                    extracted = self._zip_files(archive, root, used)
            elif kind == "tar":
                with tarfile.open(path, "r:*") as archive:
                    for info in archive:
                        self.check()
                        if info.isdir() and info.name in (".", "./", ""):
                            continue
                        target = self.member(root, info.name, used)
                        if info.isdir():
                            continue
                        if not info.isfile():
                            raise ImportErrorDetail(
                                _msg('text.0110')
                            )
                        self.count_file(info.size)
                        with archive.extractfile(info) as stream:
                            extracted.append(self.copy(stream, target))
            elif kind == "7z":
                extracted = self.seven_zip(path, root, used)
            elif kind == "rar":
                from isotome_core.rar_archive import extract_rar

                extracted = extract_rar(path, self, root, used)
            else:
                self.count_file()
                target = root / "decompressed.dcm"
                opener = {"gz": gzip.open, "bz2": bz2.open, "xz": lzma.open}[kind]
                with opener(path, "rb") as stream:
                    extracted.append(self.copy(stream, target))
            result = []
            for file in extracted:
                # Ignore resource forks and packaging metadata, as folder imports do.
                if any(
                    p.startswith(".") or p == "__MACOSX"
                    for p in file.relative_to(root).parts
                ):
                    continue
                result.extend(self.input(file, depth + 1))
            return result
        except (ImportCancelled, ImportErrorDetail):
            raise
        except Exception as error:
            raise ImportErrorDetail(
                _msg('text.0208')
            ) from error

    def _zip_files(self, archive, root, used):
        # Only decompression runs off the import thread. Keep path checks, limits,
        # writes and progress callbacks in archive order. Bound queued output to
        # eight MiB, even on a very large study.
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        from io import BytesIO

        def inflate(info):
            with archive.open(info) as stream:
                data = stream.read(info.file_size + 1)
            if len(data) != info.file_size:
                raise zipfile.BadZipFile("Unexpected member length")
            return data

        pending, extracted = deque(), []
        reserved = 0

        def write_next():
            nonlocal reserved
            self.check()
            target, future = pending.popleft()
            data = future.result()
            reserved -= len(data)
            with BytesIO(data) as stream:
                extracted.append(self.copy(stream, target))

        members = archive.infolist()
        pool = None
        try:
            for info in members:
                self.check()
                target = self.member(root, info.filename, used)
                mode = stat.S_IFMT(info.external_attr >> 16)
                if mode not in (0, stat.S_IFREG, stat.S_IFDIR):
                    raise ImportErrorDetail(_msg('text.0110'))
                if info.flag_bits & 1:
                    raise ImportErrorDetail(_msg('text.0207'))
                if info.is_dir():
                    continue
                self.count_file(info.file_size)
                if self.bytes + reserved + info.file_size > self.store.limits.max_total_bytes:
                    raise ImportErrorDetail(_msg('text.0202'))
                if (len(members) >= 16 and info.compress_type == zipfile.ZIP_DEFLATED
                        and 64 * 1024 <= info.file_size <= 1024 * 1024):
                    if pool is None:
                        pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="zip-read")
                    pending.append((target, pool.submit(inflate, info)))
                    reserved += info.file_size
                    if len(pending) == 8:
                        write_next()
                else:
                    while pending:
                        write_next()
                    with archive.open(info) as stream:
                        extracted.append(self.copy(stream, target))
            while pending:
                write_next()
            return extracted
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)

    def seven_zip(self, path, root, used):
        import py7zr

        preparation = self
        targets, streams = {}, []

        class Output(py7zr.Py7zIO):
            def __init__(self, target):
                target.parent.mkdir(parents=True, exist_ok=True)
                self.file = target.open("xb+")
                self.length = 0
                streams.append(self)

            def write(self, data):
                length = max(self.length, self.file.tell() + len(data))
                preparation.account(len(data), length)
                self.length = length
                return self.file.write(data)

            def read(self, size=None):
                return self.file.read(-1 if size is None else size)

            def seek(self, offset, whence=0):
                preparation.check()
                return self.file.seek(offset, whence)

            def size(self):
                return self.length

            def flush(self):
                if not self.file.closed:
                    self.file.flush()

            def close(self):
                self.file.close()

        class Factory(py7zr.WriterFactory):
            def create(self, filename):
                preparation.check()
                if filename not in targets:
                    raise ImportErrorDetail(_msg('text.0209'))
                return Output(targets[filename])

        try:
            with _seven_zip_members(path) as (archive, members):
                for info in members:
                    self.check()
                    target = self.member(root, info.filename, used)
                    if info.is_directory:
                        continue
                    if not info.is_file or info.is_symlink:
                        raise ImportErrorDetail(
                            _msg('text.0110')
                        )
                    self.count_file(info.uncompressed)
                    targets[info.filename] = target
                archive.extract(targets=list(targets), factory=Factory())
            return list(targets.values())
        finally:
            for stream in streams:
                stream.close()
