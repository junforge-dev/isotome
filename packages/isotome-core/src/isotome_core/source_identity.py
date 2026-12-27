"""File revisions for render caches and content comparison for colliding DICOM UIDs."""
from collections import defaultdict
from dataclasses import replace
from hashlib import file_digest, sha256
import os
from os import fstat
from os.path import samestat
from pathlib import Path
from struct import unpack_from
from typing import NamedTuple

from isotome_core.errors import IsotomeValueError
from isotome_core.patient_identity import PatientEvidence
from isotome_core.model.ui_models import DicomInstanceMeta


class FileRevision(NamedTuple):
    path: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    # POSIX change time, Windows (change time, USN), or a content digest.
    change: int | tuple[int, int] | str


def _usn_from_record(record: bytes) -> int | None:
    """Read only the fixed prefix of a Windows USN_RECORD_V2 or USN_RECORD_V3."""
    if len(record) < 8:
        return None
    length, version = unpack_from("<IH", record)
    # V2 has two 64-bit file IDs before Usn. V3 uses two 128-bit IDs.
    offset = {2: 24, 3: 40}.get(version)
    if offset is None or not offset + 8 <= length <= len(record):
        return None
    value, = unpack_from("<q", record, offset)
    return value if value > 0 else None


def _windows_change(stream) -> tuple[int, int] | str:
    import ctypes
    from ctypes import wintypes
    import msvcrt

    # FILE_BASIC_INFO.ChangeTime can be identical across a quick rewrite,
    # even on NTFS. Pair it with the last journal sequence for this file.
    api = ctypes.windll.kernel32
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
    basic = (ctypes.c_longlong * 5)()
    if api.GetFileInformationByHandleEx(handle, 0, ctypes.byref(basic), ctypes.sizeof(basic)) and basic[3]:
        # FSCTL_READ_FILE_USN_DATA queries the file handle, never the volume.
        versions = (ctypes.c_ushort * 2)(2, 3)
        record = ctypes.create_string_buffer(1024)
        size = wintypes.DWORD()
        if api.DeviceIoControl(handle, 0x000900EB, ctypes.byref(versions), ctypes.sizeof(versions),
                               record, ctypes.sizeof(record), ctypes.byref(size), None):
            usn = _usn_from_record(record.raw[:size.value])
            if usn is not None:
                return basic[3], usn
    # Shares, removable media and volumes without a usable journal need a
    # content check. Do not silently fall back to the same coarse clock.
    from isotome_core.render_cancellation import check_render_cancelled
    # A frame read may leave this handle anywhere in the file. Discard any
    # buffered header bytes and hash the entire current file on both checks.
    position = stream.tell()
    try:
        stream.seek(0, 2)
        stream.seek(0)
        digest = sha256()
        block = memoryview(bytearray(256 * 1024))
        while True:
            check_render_cancelled()
            length = stream.readinto(block)
            if length is None:
                raise BlockingIOError
            if length == 0:
                return digest.hexdigest()
            digest.update(block[:length])
    finally:
        stream.seek(position)


def _windows_file_id(stream) -> tuple[int, int] | None:
    import ctypes
    from ctypes import wintypes
    try:
        import msvcrt
    except ImportError:
        return None

    # FILE_ID_INFO contains a 64-bit volume serial followed by the full
    # 128-bit file ID. Keep both halves for filesystems such as ReFS.
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
    identity = (ctypes.c_uint64 * 3)()
    if ctypes.windll.kernel32.GetFileInformationByHandleEx(
            handle, 18, ctypes.byref(identity), ctypes.sizeof(identity)):  # FileIdInfo
        return identity[0], identity[1] | (identity[2] << 64)
    return None


def _same_open_file(info, stream) -> bool:
    if os.name == "nt" and info.st_dev and info.st_ino:
        # Windows fstat also queries type, timestamps and attributes. Only
        # the file ID is needed here; change time and USN are checked below.
        if _windows_file_id(stream) == (info.st_dev, info.st_ino):
            return True
    # Keep Python's comparison for unsupported volumes and older runtimes
    # whose stat fields do not expose the full native identifiers.
    return samestat(info, fstat(stream.fileno()))


def _windows_path_stat(path: Path):
    """Query the live path independently of the handle used to read pixels."""
    from _winapi import CloseHandle, CreateFile, NULL, OPEN_EXISTING
    from msvcrt import open_osfhandle

    # The Windows path-stat call can stall on large captures. Ask only for
    # attributes, sharing read, write and delete. Use Python's own conversion
    # for file IDs and nanosecond timestamps, as in the original scan.
    stat_fd, close_fd, flags = os.fstat, os.close, os.O_RDONLY
    handle = CreateFile(str(path), 0, 0x7, NULL, OPEN_EXISTING, 0, NULL)
    try:
        fd = open_osfhandle(handle, flags)
    except BaseException:
        CloseHandle(handle)
        raise
    try:
        return stat_fd(fd)
    finally:
        close_fd(fd)  # The descriptor owns the native handle after adoption.


def file_revision(path: Path, *, stream=None) -> FileRevision:
    """Changes to contents must invalidate caches even if size and mtime are restored."""
    if stream is not None and os.name == "nt":
        try:
            info = _windows_path_stat(path)
        except (AttributeError, ImportError, OSError):
            # Alternative runtimes and volumes may lack an attribute-only query.
            info = path.stat()
    else:
        info = path.stat()
    if stream is not None and not _same_open_file(info, stream):
        raise IsotomeValueError("results.changedSource")
    change = info.st_ctime_ns
    if os.name == "nt":
        if stream is not None:
            change = _windows_change(stream)
        else:
            with path.open("rb") as opened:
                change = _windows_change(opened)
    return FileRevision(str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, change)


def check_source_revision(instance: DicomInstanceMeta, revision: FileRevision | None = None) -> FileRevision:
    """Check the actual read/cache key against the revision that supplied the scan."""
    if revision is None:
        revision = file_revision(instance.path)
    if instance.source_revision is not None and revision != instance.source_revision:
        raise IsotomeValueError("results.changedSource")
    return revision


def check_frame_identity(instance: DicomInstanceMeta, dataset):
    """Verify a flattened DICOM frame when no scanner revision is available."""
    from isotome_core.dicom_scanner import _read_instance
    actual = _read_instance(instance.path, dataset)
    keys = ("study_instance_uid", "series_instance_uid", "sop_class_uid", "sop_instance_uid",
            "frame_index", "patient_id", "patient_id_issuer", "patient_id_scope", "patient_name", "modality",
            "rows", "columns", "image_position_patient", "image_orientation_patient",
            "pixel_spacing", "frame_of_reference_uid")
    if actual is None or any(getattr(instance, k) != getattr(actual, k) for k in keys):
        raise IsotomeValueError("results.changedSource")


def require_consistent_series(instances):
    """Reject contradictory evidence, including conflicts hidden by a blank first value."""
    evidence = PatientEvidence()
    first = None
    for instance in instances:
        # Standalone callers can pass a preassembled stack without the
        # scanner's (study, series) partition. Compare original identifiers,
        # since the display UID can legitimately refer to an MR subgroup.
        if first is None:
            first = instance
        else:
            if (instance.study_instance_uid != first.study_instance_uid
                    or instance.series_instance_uid != first.series_instance_uid
                    or (instance.modality != first.modality
                        and instance.modality.strip().upper() != first.modality.strip().upper())):
                raise IsotomeValueError("import.conflictingSeries")
            # Identical evidence has no further effect. Check every slice but
            # parse repeated issuer qualifiers only once on uniform stacks.
            if (instance.patient_id == first.patient_id and instance.patient_id_issuer == first.patient_id_issuer
                    and instance.patient_id_scope == first.patient_id_scope and instance.patient_name == first.patient_name):
                continue
        evidence.add(instance.patient_id, instance.patient_id_issuer,
                     instance.patient_id_scope, instance.patient_name)


def require_unique_series_studies(keys):
    """A series UID must never overwrite another study in a UID-keyed catalogue."""
    studies = {}
    for study_uid, series_uid in keys:
        if studies.setdefault(series_uid, study_uid) != study_uid:
            raise IsotomeValueError("import.conflictingSeries")


def _same_file_after_rename(old, new):
    # Renaming a file can update its change time, even on the same volume.
    # Require a stable file ID, byte length, modification time and frame
    # metadata. Cross-device copies require a digest instead.
    a, b = old.source_revision, new.source_revision
    if not isinstance(a, FileRevision) or not isinstance(b, FileRevision):
        return False
    # A content digest, unlike metadata, should survive a rename.
    if (isinstance(a.change, str) or isinstance(b.change, str)) and a.change != b.change:
        return False
    return (bool(a.inode) and (a.device, a.inode, a.size, a.mtime_ns)
            == (b.device, b.inode, b.size, b.mtime_ns)
            and replace(old, path=new.path, source_revision=b) == new)


class SourceFrameIndex:
    """Preserve distinct objects sharing UIDs, hashing only colliding file paths."""

    def __init__(self):
        # Each distinct file owns all its enhanced frames, even when the
        # files that reuse a UID contain different numbers of frames.
        self._files = {}
        self._digest_paths = {}
        self._digests = {}
        self._revisions = {}

    def _digest(self, instance):
        path = instance.path
        if path not in self._digests:
            try:
                before = check_source_revision(instance)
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
        if files and refresh:
            # A replacement at the same path (or a move from a missing
            # path) must not erase the old owner before series validation.
            previous_frames = files.get(path) or next(iter(files.values()))
            require_consistent_series((next(iter(previous_frames.values())), instance))
        # An application can still have measurements on the earlier version.
        # Check by physical path as well as UID. A replacement can change both
        # the SOP UID and the number of frames belonging to that file.
        if instance.source_revision is not None:
            revision = self._revisions.setdefault(path, instance.source_revision)
            if instance.source_revision != revision:
                raise IsotomeValueError("import.changedVersion")
        if path not in files and files:
            if key not in self._digest_paths:
                previous = next(iter(files))
                previous_frame = next(iter(files[previous].values()))
                try:
                    previous_digest = self._digest(previous_frame)
                except FileNotFoundError:
                    if not refresh:
                        raise
                    if previous_frame.source_revision is not None:
                        frame = files[previous].get(instance.frame_index)
                        if frame is None or not _same_file_after_rename(frame, instance):
                            raise IsotomeValueError("import.changedVersion") from None
                        self._move_frames(files, previous, instance)
                        return False
                    # Older unversioned snapshots have no revision to compare.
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
                    self._move_frames(files, previous, instance)
                else:
                    path = previous
                    instance = replace(instance, path=path, source_revision=next(iter(files[path].values())).source_revision)
            digest_paths[digest] = path
        frames = files.setdefault(path, {})
        is_new = instance.frame_index not in frames
        if refresh and not is_new:
            old = frames[instance.frame_index]
            # A rescan of one file may not see the other object which made
            # these UIDs ambiguous. Keep that distinction for the same
            # revision (including a copy just verified by _move_frames).
            if (old.content_digest != instance.content_digest and old.source_revision is not None
                    and old.source_revision == instance.source_revision):
                if old.content_digest and instance.content_digest:
                    raise IsotomeValueError("import.changedVersion")
                if old.content_digest:
                    instance = replace(instance, content_digest=old.content_digest)
                else:
                    old = replace(old, content_digest=instance.content_digest)
            if old.repaired_observation and old == instance:
                instance = replace(instance, repaired_observation=old.repaired_observation)
        if refresh or is_new:
            frames[instance.frame_index] = instance
        return is_new

    @staticmethod
    def _move_frames(files, previous, instance):
        files[instance.path] = {
            index: replace(frame, path=instance.path, source_revision=instance.source_revision)
            for index, frame in files.pop(previous).items()
        }

    def series_map(self):
        grouped = defaultdict(list)
        for (study, series, *_), files in self._files.items():
            for path, frames in files.items():
                # A workspace can retain just one digest-verified source
                # from a collision. A later append must not rename its frames.
                digest = self._digests[path] if len(files) > 1 else None
                for frame in frames.values():
                    if digest is not None and frame.content_digest != digest:
                        frame = replace(frame, content_digest=digest)
                    grouped[study, series].append(frame)
        return grouped
