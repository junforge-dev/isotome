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

    def __init__(self, version):
        self.version = version

    def GetFileInformationByHandleEx(self, handle, kind, buffer, size):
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
