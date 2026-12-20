"""A Windows rewrite can keep file ID, size, last-write time and change time."""
import ctypes
from hashlib import sha256
import os
import struct
import sys
from types import SimpleNamespace

import pytest

from isotome_core import source_identity


class FileApi:
    """Return Win32 FILE_BASIC_INFO and synthetic USN responses with a fixed clock."""
    sequence = 32768

    def __init__(self, version, identity=None):
        self.version = version
        self.identity = identity
        self.identity_checks = 0

    def GetFileInformationByHandleEx(self, handle, kind, buffer, size):
        if kind == 18:  # FileIdInfo
            self.identity_checks += 1
            assert size == 24
            if self.identity is None:
                return 0
            device, inode = self.identity
            ctypes.memmove(buffer, struct.pack("<Q", device) + inode.to_bytes(16, "little"), size)
            return 1
        assert kind == 0
        buffer._obj[3] = 123456789
        return 1

    def DeviceIoControl(self, handle, control, query, query_size, output, capacity, written, overlapped):
        assert control == 0x000900EB  # FSCTL_READ_FILE_USN_DATA
        assert struct.unpack("<HH", ctypes.string_at(query, query_size)) == (2, 3)
        if self.version is None:
            return 0
        record = bytearray(96)
        struct.pack_into("<IHH", record, 0, len(record), self.version, 0)
        struct.pack_into("<q", record, 24 if self.version == 2 else 40, self.sequence)
        assert capacity >= len(record)
        ctypes.memmove(output, bytes(record), len(record))
        written._obj.value = len(record)
        return 1


@pytest.mark.parametrize("version", [2, 3, None, 99])
def test_equal_windows_timestamps_do_not_hide_a_rewrite(tmp_path, monkeypatch, version):
    original = b"01234567"
    path = tmp_path / "same-size"
    path.write_bytes(original)
    info = path.stat()
    api = FileApi(version)
    with monkeypatch.context() as m:
        m.setattr(source_identity, "os", SimpleNamespace(name="nt"))
        m.setattr(ctypes, "windll", SimpleNamespace(kernel32=api), raising=False)
        m.setitem(sys.modules, "msvcrt", SimpleNamespace(get_osfhandle=lambda fd: fd))
        before = source_identity.file_revision(path)
        assert source_identity.file_revision(path) == before
        path.write_bytes(original[:4] + b"x" + original[5:])
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        api.sequence += 128
        after = source_identity.file_revision(path)
        assert before[:-1] == after[:-1]
        assert before.change != after.change
        if version in (2, 3):
            assert before.change == (123456789, 32768)
        else:
            assert before.change == sha256(original).hexdigest()


@pytest.mark.parametrize("version, size, sequence", [(2, 14, 7), (3, 32, 99), (2, 64, 0), (3, 96, -1)])
def test_invalid_journal_records_cannot_mask_changed_bytes(version, size, sequence):
    raw = bytearray(96)
    struct.pack_into("<IHH", raw, 0, len(raw), version, 0)
    struct.pack_into("<q", raw, 24 if version == 2 else 40, sequence)
    assert source_identity._usn_from_record(raw[:size]) is None


def test_open_source_must_still_match_the_path(tmp_path):
    first, other = tmp_path / "first", tmp_path / "other"
    first.write_bytes(b"123")
    other.write_bytes(b"123")
    with first.open("rb") as stream:
        assert source_identity.file_revision(first, stream=stream) == source_identity.file_revision(first)
        with pytest.raises(ValueError):
            source_identity.file_revision(other, stream=stream)


@pytest.mark.parametrize("case", ["exact", "unsupported", "zero", "volume", "high-bits", "replaced"])
def test_windows_handle_identity_uses_the_full_file_id_or_falls_back(monkeypatch, case):
    device, inode = (1 << 63) + 19, (1 << 127) + 43
    info = SimpleNamespace(st_dev=device, st_ino=inode, st_size=8, st_ctime_ns=9, st_mtime_ns=10)
    identity = {
        "exact": (device, inode), "unsupported": None, "zero": (device, 0),
        "volume": (19, inode), "high-bits": (device, 43), "replaced": (device, inode + 1),
    }[case]
    api = FileApi(3, identity)
    fallback = []

    def stat_fd(fd):
        fallback.append(fd)
        if case == "replaced":
            return SimpleNamespace(st_dev=device, st_ino=inode + 1)
        return info

    monkeypatch.setattr(source_identity, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(source_identity, "fstat", stat_fd)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=api), raising=False)
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(get_osfhandle=lambda fd: fd))
    path = SimpleNamespace(stat=lambda: info)
    stream = SimpleNamespace(fileno=lambda: 12)
    if case == "replaced":
        with pytest.raises(ValueError, match="results.changedSource"):
            source_identity.file_revision(path, stream=stream)
    else:
        revision = source_identity.file_revision(path, stream=stream)
        assert (revision.device, revision.inode, revision.change) == (device, inode, (123456789, 32768))
    assert api.identity_checks == 1
    assert fallback == ([] if case == "exact" else [12])


def test_no_journal_rehashes_from_start_and_can_cancel_mid_read(tmp_path, monkeypatch):
    from isotome_core.render_cancellation import render_cancellation

    path = tmp_path / "no-journal"
    content = b"header" + bytes(3 * 1024 * 1024)
    path.write_bytes(content)
    monkeypatch.setattr(source_identity, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=FileApi(None)), raising=False)
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(get_osfhandle=lambda fd: fd))
    with path.open("rb") as stream:
        stream.seek(3)
        assert source_identity.file_revision(path, stream=stream).change == sha256(content).hexdigest()
        assert stream.tell() == 3
        assert stream.read(3) == b"der"
        with path.open("r+b") as writer:
            writer.write(b"X")
        now = source_identity.file_revision(path, stream=stream)
        assert now.change == sha256(b"X" + content[1:]).hexdigest()
        assert stream.tell() == 6

        class StopAfterOneBlock:
            def is_set(self):
                assert stream.tell() < len(content)
                return stream.tell() > 0

        with render_cancellation(StopAfterOneBlock()), pytest.raises(InterruptedError):
            source_identity.file_revision(path, stream=stream)
        assert stream.tell() == 6


@pytest.mark.parametrize("case", ["same", "different", "open-failed", "descriptor-failed", "stat-failed"])
def test_same_frame_can_check_path_metadata_without_another_data_reader(monkeypatch, case):
    """The current path is queried afresh, independently of the frame reader."""
    from pathlib import Path

    path = Path("position.dcm")
    device, inode = (1 << 63) + 2, (1 << 111) + 123
    info = SimpleNamespace(st_dev=device, st_ino=inode, st_size=72, st_ctime_ns=9, st_mtime_ns=10)
    opened, closed, ordinary = [], [], []
    reader = SimpleNamespace(fileno=lambda: 19)

    def open_file(name, access, share, security, disposition, flags, template):
        assert (name, access, share, security, disposition, flags, template) == (str(path), 0, 7, 0, 3, 0, 0)
        if case == "open-failed":
            raise OSError()
        opened.append(71)
        return 71

    def adopt(handle, flags):
        assert (handle, flags) == (71, 0)
        if case == "descriptor-failed":
            raise OSError()
        return 13

    def attribute_stat(fd):
        assert fd == 13
        if case == "stat-failed":
            raise OSError()
        return info

    def path_stat(current):
        ordinary.append(current)
        return info

    def reader_stat(fd):
        assert fd == 19 and case == "different"
        return SimpleNamespace(st_dev=device, st_ino=123)

    fake = SimpleNamespace(CreateFile=open_file, CloseHandle=closed.append, NULL=0, OPEN_EXISTING=3)
    monkeypatch.setitem(sys.modules, "_winapi", fake)
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(open_osfhandle=adopt))
    monkeypatch.setattr(source_identity, "os", SimpleNamespace(
        name="nt", O_RDONLY=0, fstat=attribute_stat, close=closed.append))
    monkeypatch.setattr(source_identity, "fstat", reader_stat)
    monkeypatch.setattr(source_identity, "_windows_file_id", lambda _: (device, 123 if case == "different" else inode))
    monkeypatch.setattr(source_identity, "_windows_change", lambda _: (999, 123))
    with monkeypatch.context() as m:
        m.setattr(Path, "stat", path_stat)
        for _ in range(2):
            if case == "different":
                with pytest.raises(ValueError, match="results.changedSource"):
                    source_identity.file_revision(path, stream=reader)
            else:
                assert source_identity.file_revision(path, stream=reader) == (
                    str(path), device, inode, 72, 10, (999, 123))
    assert ordinary == ([path, path] if case.endswith("failed") else [])
    assert opened == ([] if case == "open-failed" else [71, 71])
    assert closed == ([] if case == "open-failed" else [71, 71] if case == "descriptor-failed" else [13, 13])


@pytest.mark.skipif(os.name != "nt", reason="Requires a real Win32 filesystem")
def test_windows_metadata_handle_matches_the_scan_and_releases_renamed_files(tmp_path):
    path = tmp_path / "color 照片.dcm"
    path.write_bytes(b"native frame")
    for index in range(3):
        expected = path.stat()
        actual = source_identity._windows_path_stat(path)
        for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns"):
            assert getattr(actual, field) == getattr(expected, field)
        moved = path.with_name(f"changed-{index}.dcm")
        path.rename(moved)
        path.write_bytes(moved.read_bytes())
        with moved.open("rb") as reader, pytest.raises(ValueError):
            source_identity.file_revision(path, stream=reader)
        moved.unlink()
    path.unlink()
