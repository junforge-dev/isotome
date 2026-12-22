"""The optional filesystem hint must never supply a frame or weaken its revision check."""
from dataclasses import replace
import os
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from isotome_core import volume_read_ahead as ahead
from isotome_core.errors import IsotomeValueError
from isotome_core.render_cancellation import render_cancellation
from isotome_core.volume_manager import VolumeBuildError, VolumeManager
from tests.test_source_integrity import scan, write_ct


@pytest.fixture
def stack(tmp_path, monkeypatch):
    if not hasattr(os, "O_NOFOLLOW"):
        pytest.skip("Requires POSIX open and stat semantics")
    # Use real, tiny CT files and a deterministic stalled or warm reader.
    series, = scan([write_ct(tmp_path / str(i), i, value=i) for i in range(55)]).series
    monkeypatch.setattr(ahead, "_DARWIN", True)
    monkeypatch.setattr(ahead, "_MIN_FRAMES", 50)
    monkeypatch.setattr(ahead, "_MIN_BYTES", 1)
    monkeypatch.setattr(ahead, "_wait_clock", iter(range(0, 50_000_000, 400_000)).__next__)
    monkeypatch.setattr(ahead, "_local_device", lambda: series.instances[0].source_revision.device)
    return series


def test_restrict_scope(monkeypatch, tmp_path):
    source, = scan([write_ct(tmp_path / "one", 0)]).series
    first = source.instances[0]
    large = replace(first, source_revision=first.source_revision._replace(size=525000))

    def selected(sample=large, count=3600, modality="CT"):
        return ahead.volume_read_ahead((sample,) * count, modality)

    monkeypatch.setattr(ahead, "_DARWIN", False)
    assert selected() is None
    monkeypatch.setattr(ahead, "_DARWIN", True)
    monkeypatch.setattr(ahead, "_local_device", lambda: large.source_revision.device)
    assert selected() is not None
    assert selected(count=16) is None
    assert selected(modality="PT") is None
    assert selected(first) is None
    assert selected(replace(large, frame_index=0)) is None
    assert selected(replace(large, source_revision=None)) is None
    assert selected(replace(large, source_revision=large.source_revision._replace(size=2**26))) is None
    assert selected(replace(large, source_revision=large.source_revision._replace(device=-1))) is None


@pytest.mark.parametrize("kind", ["symlink", "offline", "missing", "different-device"])
def test_do_not_open_unsupported_sources(stack, tmp_path, monkeypatch, kind):
    frames = list(stack.instances)
    item = frames[50]
    if kind == "symlink":
        link = tmp_path / "linked"
        link.symlink_to(item.path)
        frames[50] = replace(item, path=link, source_revision=item.source_revision._replace(path=str(link)))
    elif kind == "offline":
        st = item.path.stat()
        info = SimpleNamespace(**{attr: getattr(st, attr) for attr in
                                 ("st_mode", "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")})
        info.st_flags = 0x40000000
        assert not ahead._matches(info, item.source_revision)
        return
    elif kind == "missing":
        item.path.unlink()
    else:
        frames[50] = replace(item, source_revision=item.source_revision._replace(device=-1))
    monkeypatch.setattr(ahead, "_open", lambda *args: pytest.fail("unexpected advisory open"))
    before = ahead.volume_read_ahead(tuple(frames), "CT")
    assert all(before(i) for i in range(48))
    assert not before(48)


@pytest.mark.parametrize("slow,expected", [(0, 0), (23, 0), (24, 5), (32, 5)])
def test_hints_only_for_sustained_stalls(stack, monkeypatch, slow, expected):
    def times():
        now = 0
        yield now
        for i in range(32):
            now += 200_000 if i < slow else 20_000
            yield now
    monkeypatch.setattr(ahead, "_wait_clock", times().__next__)
    hints = []
    monkeypatch.setattr(ahead, "_advise", lambda fd, size: hints.append((os.fstat(fd).st_ino, size)))
    volume = VolumeManager().get_or_build(stack)
    np.testing.assert_array_equal(volume.modality_pixels[:, 1, 1], np.arange(55))
    assert hints == [(s.source_revision.inode, s.source_revision.size) for s in stack.instances[50:50 + expected]]


def test_unsupported_hint_closes_descriptor_then_stops(stack, monkeypatch):
    opened = []

    def unsupported(fd, _size):
        opened.append(fd)
        raise OSError("unavailable")

    monkeypatch.setattr(ahead, "_advise", unsupported)
    volume = VolumeManager().get_or_build(stack)
    np.testing.assert_array_equal(volume.modality_pixels[:, 2, 2], np.arange(55))
    fd, = opened
    with pytest.raises(OSError):
        os.fstat(fd)


@pytest.mark.parametrize("timing", ["prior", "opened", "after"])
def test_replacement_is_never_accepted(stack, tmp_path, monkeypatch, timing):
    target = stack.instances[50].path
    replacement = write_ct(tmp_path / "replacement", 50, patient="other", value=600)
    calls = []

    def advise(fd, _size):
        calls.append(os.fstat(fd).st_ino)
        if timing == "after" and len(calls) == 1:
            replacement.replace(target)

    monkeypatch.setattr(ahead, "_advise", advise)
    if timing == "prior":
        replacement.replace(target)
    if timing == "opened":
        original = os.open

        def switch(path, flags):
            if path == target:
                replacement.replace(target)
            return original(path, flags)

        monkeypatch.setattr(ahead, "_open", switch)
    manager = VolumeManager()
    # Before opening, the series fingerprint rejects it. During the build
    # the per-frame loader rejects a changed revision at the read itself.
    failure = VolumeBuildError if timing == "prior" else IsotomeValueError
    with pytest.raises(failure, match="changedSource"):
        manager.get_or_build(stack)
    assert manager.get_volume(stack.series_instance_uid) is None
    assert target.stat().st_ino not in calls
    if timing == "after":
        assert calls[0] == stack.instances[50].source_revision.inode
    else:
        assert not calls


def test_cancelled_reader_stops_before_the_next_hint(stack, monkeypatch):
    cancel = Event()
    calls = []

    def stop(fd, _size):
        calls.append(os.fstat(fd).st_ino)
        cancel.set()

    monkeypatch.setattr(ahead, "_advise", stop)
    with render_cancellation(cancel), pytest.raises(InterruptedError):
        VolumeManager().get_or_build(stack)
    assert calls == [stack.instances[50].source_revision.inode]
