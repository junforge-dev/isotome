"""ZIP preparation must preserve file order, limits and cancellation semantics."""
from threading import Event, current_thread, get_ident
import zipfile

import pytest

from isotome_core.local_import import (
    ImportCancelled,
    ImportErrorDetail,
    ImportLimits,
    LocalImportStore,
    _Preparation,
)


def make_zip(path, *, mixed=False):
    files = []
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for i in reversed(range(24)):
            size = 80 * 1024
            method = zipfile.ZIP_DEFLATED
            if mixed and i == 13:
                size = 31
            if mixed and i == 9:
                size = 1024 * 1024 + 1
            if mixed and i == 3:
                method = zipfile.ZIP_STORED
            data = bytes([i + 32]) * size
            archive.writestr(f"study/{i}.dcm", data, compress_type=method)
            files.append((f"{i}.dcm", data))
    return files


def test_copied_members_reuse_header_without_missing_an_unnamed_archive(tmp_path, monkeypatch):
    from pathlib import Path

    inner = tmp_path / "inner.zip"
    expected = make_zip(inner, mixed=True)
    source = tmp_path / "outer.zip"
    with zipfile.ZipFile(source, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("empty", b"")
        archive.writestr("plain.dcm", b"ordinary")
        archive.write(inner, "extensionless")
    store = LocalImportStore(tmp_path / "cache")
    root = store.root
    probes = []
    original = Path.open

    def track(path, mode="r", *args, **kwargs):
        if mode == "rb" and path.is_relative_to(root):
            probes.append(path.name)
        return original(path, mode, *args, **kwargs)

    with monkeypatch.context() as changes:
        changes.setattr(Path, "open", track)
        result = store.prepare([source])
    assert [(p.name, p.read_bytes()) for p in result] == [
        ("empty", b""), ("plain.dcm", b"ordinary"), *expected
    ]
    assert all(store.source_for(p) == source.resolve() for p in result)
    assert probes == []


def test_fragmented_first_read_still_recognizes_nested_archive(tmp_path):
    from io import BytesIO

    class Fragments(BytesIO):
        def read(self, n=-1):
            return super().read(min(n, 2) if self.tell() < 10 else n)

    inner = tmp_path / "inner.zip"
    expected = make_zip(inner)
    preparation = _Preparation(LocalImportStore(tmp_path / "cache"), lambda: False, lambda _: None)
    copied = preparation.copy(Fragments(inner.read_bytes()), tmp_path / "no-extension")
    files = preparation.input(copied, 1)
    assert [(p.name, p.read_bytes()) for p in files] == expected


def test_study_members_resolve_once_and_reuse_the_current_directory(tmp_path, monkeypatch):
    from collections import Counter
    from pathlib import Path

    source = tmp_path / 'study.zip'
    with zipfile.ZipFile(source, 'w') as archive:
        for series in ('A', 'B', 'C'):
            for i in range(10):
                archive.writestr(f'{series}/{i}.dcm', b'image')
    store = LocalImportStore(tmp_path / 'cache')
    root = store.root
    resolutions, directories = Counter(), Counter()
    original_resolve, original_mkdir = Path.resolve, Path.mkdir

    def resolve(path, *args, **kwargs):
        if path.is_relative_to(root) and path.suffix == '.dcm':
            resolutions[path] += 1
        return original_resolve(path, *args, **kwargs)

    def mkdir(path, *args, **kwargs):
        if path.is_relative_to(root) and path.name in ('A', 'B', 'C'):
            directories[path.name] += 1
        return original_mkdir(path, *args, **kwargs)

    with monkeypatch.context() as changes:
        changes.setattr(Path, 'resolve', resolve)
        changes.setattr(Path, 'mkdir', mkdir)
        files = store.prepare([source, source])
    assert len(files) == 30
    assert all(p.is_absolute() and p.read_bytes() == b'image' for p in files)
    assert resolutions == Counter(files)
    assert directories == {'A': 1, 'B': 1, 'C': 1}


def test_zip_order_mixed_sizes_and_progress_thread(tmp_path, monkeypatch):
    source = tmp_path / "series.zip"
    expected = make_zip(source, mixed=True)
    original = source.read_bytes()
    caller = get_ident()
    readers, writers, callbacks = {}, set(), set()
    read, copy = zipfile.ZipExtFile.read, _Preparation.copy

    def record(stream, size=-1):
        readers[stream.name] = current_thread()
        return read(stream, size)

    def write(self, stream, path):
        writers.add(get_ident())
        return copy(self, stream, path)

    monkeypatch.setattr(zipfile.ZipExtFile, "read", record)
    monkeypatch.setattr(_Preparation, "copy", write)

    def check_cancelled():
        callbacks.add(get_ident())
        return False

    store = LocalImportStore(tmp_path / "cache")
    result = store.prepare([source], progress=lambda _: callbacks.add(get_ident()),
                           cancelled=check_cancelled)
    assert [(path.name, path.read_bytes()) for path in result] == expected
    assert all(store.source_for(path) == source.resolve() for path in result)
    assert source.read_bytes() == original
    assert writers == callbacks == {caller}
    for name in ("13", "9", "3"):
        assert readers[f"study/{name}.dcm"].ident == caller
    assert readers["study/2.dcm"].ident != caller
    assert 1 <= len({thread for thread in readers.values() if thread.ident != caller}) <= 4
    assert all(not thread.is_alive() for thread in readers.values() if thread.ident != caller)


@pytest.mark.parametrize("reason", ["cancel", "crc", "files", "total", "member"])
def test_interruption_rolls_back_only_current_input(tmp_path, monkeypatch, reason):
    previous = tmp_path / "previous.zip"
    with zipfile.ZipFile(previous, "w") as archive:
        archive.writestr("old.dcm", b"original")
    source = tmp_path / "study.zip"
    make_zip(source)
    limits = ImportLimits(max_files=18 if reason == "files" else 100,
                          max_total_bytes=12 * 80 * 1024 - 1 if reason == "total" else 8 * 1024**2,
                          max_file_bytes=100 if reason == "member" else 1024**2)
    store = LocalImportStore(tmp_path / "cache", limits)
    old, = store.prepare([previous])
    cancelled = Event()
    visitors = set()
    read, copy = zipfile.ZipExtFile.read, _Preparation.copy

    def fail(stream, size=-1):
        visitors.add(current_thread())
        if reason == "crc" and stream.name == "study/11.dcm":
            raise zipfile.BadZipFile("bad CRC")
        return read(stream, size)

    def write(self, stream, path):
        result = copy(self, stream, path)
        if reason == "cancel" and path.name == "19.dcm":
            cancelled.set()
        return result

    monkeypatch.setattr(zipfile.ZipExtFile, "read", fail)
    monkeypatch.setattr(_Preparation, "copy", write)
    with pytest.raises(ImportCancelled if reason == "cancel" else ImportErrorDetail):
        store.prepare([source], cancelled=cancelled.is_set)
    assert all(not t.is_alive() for t in visitors if t is not current_thread())
    assert list(store.root.rglob("*.dcm")) == [old]
    assert list(store.root.iterdir()) == [old.parent]
    assert store.source_for(old) == previous.resolve() and old.read_bytes() == b"original"
    assert store._archive_sources == {old.parent: previous.resolve()}


def test_nested_zip_charges_total_once_per_extraction_and_tracks_outer_origin(tmp_path):
    inner = tmp_path / "inner.zip"
    files = make_zip(inner)
    outer = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer, "w") as archive:
        archive.write(inner, "nested.zip")
    size = inner.stat().st_size + sum(len(data) for _, data in files)
    store = LocalImportStore(tmp_path / "cache", ImportLimits(max_total_bytes=size))
    paths = store.prepare([outer])
    assert [(p.name, p.read_bytes()) for p in paths] == files
    assert all(store.source_for(p) == outer.resolve() for p in paths)
    smaller = LocalImportStore(tmp_path / "small", ImportLimits(max_total_bytes=size - 1))
    with pytest.raises(ImportErrorDetail):
        smaller.prepare([outer])
    assert not list(smaller.root.iterdir())
    assert not smaller._archive_sources


def test_pending_archives_only_become_active_when_referenced(tmp_path, monkeypatch):
    store = LocalImportStore(tmp_path / "work")
    files = []
    for name in ("prior", "kept", "rejected"):
        path = tmp_path / f"{name}.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("a/b/frame.dcm", name.encode())
        files.append(path.resolve())
    prior, = store.prepare(files[:1])
    observed = []
    copy = _Preparation.copy

    def write(self, stream, path):
        observed.append(store.accepted_archives)
        return copy(self, stream, path)

    monkeypatch.setattr(_Preparation, "copy", write)
    with pytest.raises(ImportCancelled):
        with store.staged_inputs(files[1:]) as (images, retain):
            assert store.accepted_archives == (files[0],)
            assert [store.source_for(image) for image in images] == files[1:]
            retain([images[0]])
            assert store.accepted_archives == tuple(files[:2])
            raise ImportCancelled()
    assert observed == [(files[0],), (files[0],)]
    assert prior.read_bytes() == b"prior" and images[0].read_bytes() == b"kept"
    assert not images[1].exists() and store.accepted_archives == tuple(files[:2])


def test_retained_nested_frame_reopens_from_outer_archive(tmp_path):
    child = tmp_path / "child.zip"
    with zipfile.ZipFile(child, "w") as archive:
        archive.writestr("sub/file.dcm", b"kept")
    outer = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer, "w") as archive:
        archive.write(child, "child.zip")
    store = LocalImportStore(tmp_path / "cache")
    with store.staged_inputs([outer]) as (files, retain):
        retain(files)
    assert len(files) == 1 and files[0].read_bytes() == b"kept"
    assert store.source_for(files[0]) == outer.resolve()
    assert store.accepted_archives == (outer.resolve(),)
