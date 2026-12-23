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


@pytest.mark.parametrize("directory", [False, True])
def test_typed_import_source_may_not_change_kind_before_preparation(tmp_path, monkeypatch, directory):
    from isotome_core import local_import

    target = tmp_path / "choice"
    if directory:
        target.write_bytes(b"new file")
    else:
        target.mkdir()
        (target / "unselected.dcm").touch()

    def unexpected(*args, **kwargs):
        pytest.fail("must not enumerate or decode a substituted source")

    monkeypatch.setattr(local_import, "_iter_visible_files", unexpected)
    monkeypatch.setattr(_Preparation, "input", unexpected)
    choice = local_import.LocalImportSource(str(target), directory)
    store = LocalImportStore(tmp_path / "cache")
    with pytest.raises(ImportErrorDetail) as caught:
        store.prepare([choice])
    assert str(target) not in str(caught.value)
    assert not store.accepted_archives


def test_typed_and_ordinary_import_sources_keep_order_and_deduplicate(tmp_path):
    from isotome_core import local_import

    first = tmp_path / "first.dcm"
    folder = tmp_path / "series"
    other = folder / "other.dcm"
    folder.mkdir()
    first.touch()
    other.touch()
    store = LocalImportStore(tmp_path / "cache")
    assert store.prepare([
        local_import.LocalImportSource(str(first), False),
        local_import.LocalImportSource(str(folder), True),
        first, str(folder),
    ]) == (first.resolve(), other.resolve())
    with pytest.raises(ImportErrorDetail):
        store.prepare([first, local_import.LocalImportSource(str(first), True)])


def test_unavailable_picked_source_hides_file_details(tmp_path, monkeypatch):
    from isotome_core import local_import
    from pathlib import Path

    selected = (tmp_path / "not-for-display.dcm").resolve()
    selected.touch()
    stat = Path.stat

    def unavailable(path, *args, **kwargs):
        if path == selected:
            raise PermissionError(str(selected))
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", unavailable)
    with pytest.raises(ImportErrorDetail) as caught:
        LocalImportStore().prepare([local_import.LocalImportSource(str(selected), False)])
    assert selected.name not in str(caught.value)
    assert caught.value.__suppress_context__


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


def test_observe_outer_archive_before_any_extraction(tmp_path):
    inner = tmp_path / "inner.zip"
    make_zip(inner)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    outer = inputs / "without-extension"
    with zipfile.ZipFile(outer, "w") as archive:
        archive.write(inner, "nested.zip")
    plain = inputs / "image.dcm"
    plain.write_bytes(b"plain")
    cache = tmp_path / "work"
    store = LocalImportStore(cache)
    seen = []

    def observe(path):
        assert not cache.exists()
        seen.append(path)

    files = store.prepare([inputs, outer], before_archive=observe)
    assert seen == [outer.resolve()]
    assert plain.resolve() in files and len(files) == 25
    assert {store.source_for(p) for p in files} == {plain.resolve(), outer.resolve()}


def test_archive_check_failure_discards_only_the_current_batch(tmp_path):
    prior, first, last = [tmp_path / name for name in ("prior.zip", "first.zip", "last.zip")]
    for path in (prior, first, last):
        make_zip(path)
    store = LocalImportStore(tmp_path / "work")
    saved = store.prepare([prior])

    def reject(path):
        if path == last.resolve():
            raise OSError("source changed")

    with pytest.raises(OSError, match="source changed"):
        store.prepare([first, last], before_archive=reject)
    assert store.accepted_archives == (prior.resolve(),)
    assert all(file.is_file() for file in saved)
    assert len(list(store.root.iterdir())) == 1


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


def _sample_7z(path, *, blocks=1, method="lzma2"):
    import py7zr
    import random

    rng = random.Random(722)
    files = {f"images/series-{index:03}.dcm": rng.randbytes(128 * 1024 + index)
             for index in range(24)}
    filters = [{"id": py7zr.FILTER_LZMA2, "preset": 0}] if method == "lzma2" else [{"id": py7zr.FILTER_COPY}]
    for block in range(blocks):
        with py7zr.SevenZipFile(path, "a" if block else "w", filters=filters) as out:
            for name, data in list(files.items())[block * 24 // blocks:(block + 1) * 24 // blocks]:
                out.writestr(data, name)
    return files


@pytest.mark.parametrize(("blocks", "method"), [(1, "lzma2"), (2, "lzma2"), (1, "copy")])
def test_seven_zip_delivers_early_members_without_reading_the_whole_solid_stream(
        tmp_path, monkeypatch, blocks, method):
    import py7zr

    path = tmp_path / "volume.7z"
    expected = _sample_7z(path, blocks=blocks, method=method)
    extract = py7zr.SevenZipFile.extract
    positions = []
    def trace(reader, *args, **kwargs):
        assert reader.archiveinfo().blocks == blocks
        factory = kwargs["factory"]
        create = factory.create
        def open_member(name):
            positions.append(reader.fp.tell())
            return create(name)
        factory.create = open_member
        return extract(reader, *args, **kwargs)

    monkeypatch.setattr(py7zr.SevenZipFile, "extract", trace)
    store = LocalImportStore(tmp_path / "work")
    try:
        files = store.prepare([path])
        assert len(files) == len(expected)
        assert [p.name for p in files] == [name.split("/")[-1] for name in expected]
        for file, data in zip(files, expected.values()):
            assert store.source_for(file) == path.resolve()
            assert file.read_bytes() == data
        if blocks == 1 and method == "lzma2":
            # Four complete slices should require only about 512 KiB of input.
            assert 0 < positions[4] < path.stat().st_size // 2
    finally:
        store.cleanup()


@pytest.mark.parametrize("reason", ["damaged", "cancelled", "limit"])
def test_solid_seven_zip_rolls_back_every_member_on_failure(tmp_path, monkeypatch, reason):
    path = tmp_path / "volume.7z"
    _sample_7z(path)
    limits = ImportLimits(max_total_bytes=1024**2) if reason == "limit" else ImportLimits()
    if reason == "damaged":
        with path.open("r+b") as stream:
            stream.seek(2*1024**2+311)
            value = stream.read(1)[0]
            stream.seek(-1, 1)
            stream.write(bytes([value ^ 1]))
    cancel = Event()
    account = _Preparation.account
    def track(self, *args):
        account(self, *args)
        if reason == "cancelled":
            cancel.set()

    monkeypatch.setattr(_Preparation, "account", track)
    store = LocalImportStore(tmp_path / "work", limits)
    with pytest.raises(ImportCancelled if reason == "cancelled" else ImportErrorDetail):
        store.prepare([path], cancelled=cancel.is_set)
    assert not list(store.root.iterdir()) and not store.accepted_archives


@pytest.mark.parametrize("codec", ["lzma", "lzma2"])
def test_bounded_seven_zip_payload_preserves_unnamed_nested_zip_and_large_header(tmp_path, codec):
    import io
    import random
    import py7zr

    rng = random.Random(14)
    inner = io.BytesIO()
    payload = rng.randbytes(81 * 1024)
    with zipfile.ZipFile(inner, "w") as zipped:
        zipped.writestr("frame.dcm", payload)
    path = tmp_path / "outer.7z"
    method = py7zr.FILTER_LZMA if codec == "lzma" else py7zr.FILTER_LZMA2
    with py7zr.SevenZipFile(path, "w", filters=[{"id": method, "preset": 0}]) as writer:
        writer.set_encoded_header_mode(False)
        for i in range(540):
            writer.writestr(b"fixture", f"{i:03d}-" + "x" * 60)
        writer.writestr(inner.getvalue(), "nested")
    # A large uncompressed member table must still be read in full.
    with path.open("rb") as stream:
        stream.seek(20)
        assert int.from_bytes(stream.read(8), "little") > 64 * 1024
    store = LocalImportStore(tmp_path / "work")
    files = store.prepare([path])
    assert len(files) == 541
    assert all(f.read_bytes() == b"fixture" for f in files[:-1])
    assert files[-1].name == "frame.dcm" and files[-1].read_bytes() == payload
    assert store.source_for(files[-1]) == path.resolve()
    with pytest.raises(ImportErrorDetail):
        LocalImportStore(tmp_path / "shallow", ImportLimits(max_depth=1)).prepare([path])
