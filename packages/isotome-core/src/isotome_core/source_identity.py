"""File revisions for render caches and content comparison for colliding DICOM UIDs."""
from collections import defaultdict
from dataclasses import replace
from hashlib import file_digest
import os
from pathlib import Path
from typing import NamedTuple

from isotome_core.errors import IsotomeValueError
from isotome_core.model.ui_models import DicomInstanceMeta


class FileRevision(NamedTuple):
    path: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    change: int | str


def file_revision(path: Path) -> FileRevision:
    """Changes to contents must invalidate caches even if size and mtime are restored."""
    info = path.stat()
    change = info.st_ctime_ns
    if os.name == "nt":
        # Python's Windows st_ctime can be the creation time. Query the actual
        # change time when available; use content on filesystems without it.
        import ctypes
        from ctypes import wintypes
        import msvcrt

        with path.open("rb") as stream:
            basic_info = (ctypes.c_longlong * 5)()
            handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
            ok = ctypes.windll.kernel32.GetFileInformationByHandleEx(
                handle, 0, ctypes.byref(basic_info), ctypes.sizeof(basic_info))
            change = basic_info[3] if ok and basic_info[3] else file_digest(stream, "sha256").hexdigest()
    return FileRevision(str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, change)


class SourceFrameIndex:
    """Preserve distinct objects sharing UIDs, hashing only colliding file paths."""

    def __init__(self):
        # Each distinct file owns all its enhanced frames, even when the
        # files that reuse a UID contain different numbers of frames.
        self._files = {}
        self._digest_paths = {}
        self._digests = {}

    def _digest(self, instance):
        path = instance.path
        if path not in self._digests:
            try:
                before = file_revision(path)
            except FileNotFoundError:
                if not instance.content_digest:
                    raise
                # Previously distinguished source can still be compared after a move.
                self._digests[path] = instance.content_digest
                return instance.content_digest
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            if before != file_revision(path):
                raise IsotomeValueError("results.changedSource")
            self._digests[path] = digest
        return self._digests[path]

    def add(self, instance: DicomInstanceMeta, *, refresh=False) -> bool:
        """Return whether the incoming frame is new. Reimport may refresh its location."""
        key = (instance.study_instance_uid, instance.series_instance_uid,
               instance.sop_instance_uid, instance.media_storage_sop_instance_uid or instance.sop_instance_uid)
        files = self._files.setdefault(key, {})
        path = instance.path
        if path not in files and files:
            if key not in self._digest_paths:
                previous = next(iter(files))
                previous_frame = next(iter(files[previous].values()))
                try:
                    previous_digest = self._digest(previous_frame)
                except FileNotFoundError:
                    if not refresh:
                        raise
                    # The only registered path disappeared before any collision
                    # required hashing it. Register the incoming file as new;
                    # carry over neither old frames nor a claim of byte equality.
                    self._files[key] = {path: {instance.frame_index: instance}}
                    return True
                self._digest_paths[key] = {previous_digest: previous}
            digest_paths = self._digest_paths[key]
            digest = self._digest(instance)
            previous = digest_paths.get(digest)
            if previous is not None:
                if refresh:
                    # The matching digest proves the other enhanced frames
                    # can also be reopened at the new preferred location.
                    files[path] = {index: replace(frame, path=path)
                                   for index, frame in files.pop(previous).items()}
                else:
                    path = previous
                    instance = replace(instance, path=path)
            digest_paths[digest] = path
        frames = files.setdefault(path, {})
        is_new = instance.frame_index not in frames
        if refresh or is_new:
            frames[instance.frame_index] = instance
        return is_new

    def series_map(self):
        grouped = defaultdict(list)
        for (study, series, *_), files in self._files.items():
            for path, frames in files.items():
                digest = self._digests[path] if len(files) > 1 else ""
                for frame in frames.values():
                    if frame.content_digest != digest:
                        frame = replace(frame, content_digest=digest)
                    grouped[study, series].append(frame)
        return grouped
