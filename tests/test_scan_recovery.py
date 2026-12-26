"""An unreadable header is not an ordinary duplicate or a series merge conflict."""
import errno
import shutil

import pydicom
import pytest

from isotome_core import dicom_scanner
from isotome_core.errors import IsotomeValueError
from isotome_core.series_import import merge_import_snapshot
from isotome_core.volume_manager import VolumeBuildError, VolumeManager
from isotome_pacs.client import PacsError
from tests.test_pacs_completed_scan import LocalClient, receive
from tests.test_source_integrity import scan, write_ct


def damage(path, field):
    if field == 'deflate':
        ds = pydicom.dcmread(path)
        ds.file_meta.TransferSyntaxUID = pydicom.uid.DeflatedExplicitVRLittleEndian
        ds.save_as(path, enforce_file_format=True)
        data = path.read_bytes()
        # Preserve the Part 10 header and its explicit file meta group.
        offset = 144 + int.from_bytes(data[140:144], 'little')
        path.write_bytes(data[:offset] + b'\xff' * 12)
        return path
    data = path.read_bytes()
    # DICOM tags are converted lazily, after dcmread(stop_before_pixels=True).
    row = b'\x28\x00\x10\x00US\x02\x00\x04\x00'
    assert data.count(row) == 1
    replacements = {
        'vr': row.replace(b'US', b'XX'),
        'length': row[:6] + b'\x01\x00\x04',
        'numeric': b'\x28\x00\x08\x00IS\x04\x00inf ' + row,
        'sequence': row[:4] + b'SQ\x00\x00\x02\x00\x00\x00aa',
    }
    path.write_bytes(data.replace(row, replacements[field]))
    return path


@pytest.mark.parametrize('field', ['vr', 'length', 'numeric', 'sequence', 'deflate'])
def test_mixed_scan_preserves_good_files_and_counts_unreadable_headers(tmp_path, field):
    first = write_ct(tmp_path / 'first', 0)
    broken = damage(write_ct(tmp_path / 'broken', 1), field)
    second = write_ct(tmp_path / 'second', 0, series='2.25.17')
    copy = tmp_path / 'copy'
    shutil.copyfile(first, copy)
    other = tmp_path / 'other'
    other.write_bytes(b'ordinary non-DICOM file')
    progress, found = [], []
    snapshots = list(dicom_scanner.DicomFolderScanner().scan_files(
        [first, broken, other, copy, second], folder=tmp_path,
        progress=lambda *counts: progress.append(counts), image_found=found.append))
    assert found == [first, copy, second]
    assert progress[-1] == (5, 2, 3)
    assert [s.unreadable_file_count for s in snapshots] == [0, 1, 1, 1, 1, 1]
    result = merge_import_snapshot(snapshots[-1], {})
    assert (result.dicom_file_count, result.skipped_file_count) == (2, 3)
    assert (result.unreadable_file_count, result.duplicate_file_count) == (1, 1)
    assert {i.path for s in result.series for i in s.instances} == {first, second}
    assert scan([broken]).unreadable_file_count == 1


def test_conflicts_after_bad_header_still_reject_batch(tmp_path):
    paths = [write_ct(tmp_path / 'first', 0),
             damage(write_ct(tmp_path / 'broken', 1), 'length'),
             write_ct(tmp_path / 'other', 2, patient='different')]
    with pytest.raises(IsotomeValueError, match='import.conflictingSeries'):
        scan(paths)


@pytest.mark.parametrize("bad_index", [0, 1, 2])
@pytest.mark.parametrize("damage_kind", [
    "no-class", "unknown-class", "multiple-uids", "no-class-or-matrix", "ordinary",
])
def test_damaged_pixel_matrix_must_leave_a_gap_even_without_a_named_image_class(
        tmp_path, bad_index, damage_kind):
    paths = [write_ct(tmp_path / str(i), i, value=(i + 1) * 111) for i in range(3)]
    broken = paths[bad_index]
    original = broken.read_bytes()
    ds = pydicom.dcmread(broken)
    if damage_kind == "multiple-uids":
        ds.SOPInstanceUID = ["2.25.10", "2.25.11"]
    else:
        del ds.SOPInstanceUID
        if damage_kind in ("no-class", "no-class-or-matrix"):
            del ds.SOPClassUID
            del ds.file_meta.MediaStorageSOPClassUID
        if damage_kind == "no-class-or-matrix":
            del ds.Rows
            del ds.Columns
        if damage_kind == "unknown-class":
            ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = "2.25.123"
    ds.save_as(broken, enforce_file_format=False)
    for order in (paths, paths[::-1]):
        source = scan(order)
        assert source.unreadable_file_count == 1
        series, = merge_import_snapshot(source, {}).series
        assert [i.path for i in series.instances] == [p for p in paths if p != broken]
        assert len(series.unreadable_instances) == 1
        with pytest.raises(VolumeBuildError, match="import.incompleteSeries"):
            VolumeManager().get_or_build(series)

    broken.write_bytes(original)
    restored, = merge_import_snapshot(scan(paths), {}).series
    assert not restored.unreadable_instances
    volume = VolumeManager().get_or_build(restored)
    assert volume.modality_pixels[:, 0, 0].tolist() == [111, 222, 333]


def test_nonimage_without_matrix_does_not_poison_adjacent_ct(tmp_path):
    paths = [write_ct(tmp_path / str(i), i) for i in range(3)]
    ds = pydicom.dcmread(paths[0])
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = pydicom.uid.BasicTextSRStorage
    ds.Modality = 'SR'
    icon = pydicom.Dataset()
    icon.Rows = icon.Columns = 4
    ds.IconImageSequence = [icon]
    for field in ('SOPInstanceUID', 'Rows', 'Columns', 'PixelData', 'BitsAllocated',
                  'BitsStored', 'HighBit', 'PhotometricInterpretation', 'PixelRepresentation',
                  'SamplesPerPixel'):
        del ds[field]
    report = tmp_path / 'nonimage'
    ds.save_as(report, enforce_file_format=False)
    source = scan([report, *paths])
    series, = source.series
    assert source.skipped_file_count == 1
    assert not series.unreadable_instances
    assert VolumeManager().get_or_build(series).modality_pixels.shape[0] == 3


@pytest.mark.parametrize('field', ['vr', 'deflate'])
def test_changed_source_is_not_a_header_error(tmp_path, monkeypatch, field):
    path = damage(write_ct(tmp_path / 'file', 0), field)
    revisions = iter(('before', 'after'))
    monkeypatch.setattr(dicom_scanner, 'file_revision', lambda _: next(revisions))
    with pytest.raises(IsotomeValueError, match='results.changedSource'):
        scan([path])


@pytest.mark.parametrize('problem', [MemoryError(), RuntimeError('internal'), IsotomeValueError('bad.source')])
@pytest.mark.parametrize('reader', [pydicom, dicom_scanner])
def test_non_parse_errors_are_not_silenced(tmp_path, monkeypatch, problem, reader):
    path = write_ct(tmp_path / 'file', 0)

    def fail(*args, **kwargs):
        raise problem

    monkeypatch.setattr(reader, 'dcmread' if reader is pydicom else '_read_instance', fail)
    with pytest.raises(type(problem)) as caught:
        scan([path])
    assert caught.value is problem


def test_incomplete_pacs_transfer_is_still_atomic(tmp_path):
    class BrokenClient(LocalClient):
        def download_instance(self, study, series, sop, path):
            super().download_instance(study, series, sop, path)
            if sop == 5:
                damage(path, 'vr')

    with pytest.raises(PacsError):
        receive(BrokenClient(), tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("layout", ["mr", "enhanced", "old-echo", "old-combined"])
def test_display_group_changes_cannot_drop_or_reassign_a_source_gap(tmp_path, layout):
    from isotome_core.series_import import SeriesImportIndex

    mr = layout != "enhanced"
    slices = [write_ct(tmp_path / str(z), z) for z in range(3)]
    capture = write_ct(tmp_path / "capture", 3)
    for path in [*slices, capture]:
        ds = pydicom.dcmread(path)
        ds.Modality = "MR" if mr else "CT"
        ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = (
            pydicom.uid.SecondaryCaptureImageStorage if path == capture
            else pydicom.uid.MRImageStorage if mr else pydicom.uid.EnhancedCTImageStorage)
        if mr:
            ds.EchoTime = 50
        ds.save_as(path, enforce_file_format=True)
    broken = damage(shutil.copyfile(slices[1], tmp_path / "broken"), "vr")
    original = [slices[0], slices[2]]
    if layout == "old-combined":
        original.append(capture)
    before = scan(original)
    index = SeriesImportIndex()
    if layout.startswith("old-"):
        old = dicom_scanner._build_series_record([i for r in before.series for i in r.instances])
        index[old.series_instance_uid] = old
    else:
        index.accept(before)

    update = scan([capture, broken])
    index.accept(merge_import_snapshot(update, index))
    assert len(index) == (1 if layout == "old-combined" else 2)
    for record in index.values():
        assert len(record.unreadable_instances) == len(record.unreadable_evidence) == 1
        assert not record.phases
    index.accept(merge_import_snapshot(scan([capture]), index))
    assert all(r.unreadable_instances and r.unreadable_evidence for r in index.values())
    index.accept(merge_import_snapshot(scan([slices[1]]), index))
    index.accept(merge_import_snapshot(scan([broken]), index))
    assert not any(r.unreadable_instances or r.unreadable_evidence for r in index.values())
    assert sorted(i.path for r in index.values() for i in r.instances) == [*slices, capture]


def test_evenly_spaced_survivors_never_become_a_complete_volume(tmp_path):
    from dataclasses import replace
    from isotome_core.volume_manager import VolumeBuildError, VolumeManager

    paths = [write_ct(tmp_path / f'slice-{z}', z) for z in range(5)]
    values = [path.read_bytes() for path in paths]
    other = [write_ct(tmp_path / f'other-{z}', z, series='2.25.19') for z in range(3)]
    damage(paths[1], "vr")
    damage(paths[3], "length")
    # The three survivors are perfectly regular at twice the actual spacing.
    result = merge_import_snapshot(scan([*paths, *other]), {})
    assert result.unreadable_file_count == 2
    base = {s.series_instance_uid: s for s in result.series}
    series = base['2.25.15']
    assert [i.instance_number for i in series.instances] == [1, 3, 5]
    assert len(series.unreadable_instances) == 2
    assert not base['2.25.19'].unreadable_instances
    manager = VolumeManager()
    manager.get_or_build(base['2.25.19'])
    # Warming a previous partial grid must not bypass the new guard.
    manager.get_or_build(replace(series, unreadable_instances=()))
    for validate in (manager.plan_reconstruction, manager.validate_reconstruction_grid, manager.get_or_build):
        with pytest.raises(VolumeBuildError) as caught:
            validate(series)
        assert caught.value.args[0].key == 'import.incompleteSeries'

    for z, remaining in ((1, 1), (3, 0)):
        paths[z].write_bytes(values[z])
        merged = merge_import_snapshot(scan([paths[z]]), base)
        updated, = merged.series
        assert len(updated.unreadable_instances) == remaining
        base[updated.series_instance_uid] = updated
    assert len(updated.instances) == 5
    manager.get_or_build(updated)


@pytest.mark.parametrize('case', ['only_meta', 'before_rows', 'invalid_sequence_vr', 'invalid_image_type'])
def test_partial_part10_or_malformed_field_is_not_an_imported_image(tmp_path, case):
    good = write_ct(tmp_path / 'good', 0)
    partial = write_ct(tmp_path / 'incomplete', 1)
    raw = partial.read_bytes()
    if case == 'only_meta':
        partial.write_bytes(raw[:144 + int.from_bytes(raw[140:144], 'little')])
    elif case == 'before_rows':
        partial.write_bytes(raw[:raw.index(b'\x28\x00\x10\x00US')])
    else:
        ds = pydicom.dcmread(partial)
        ds.add_new(0x00189364 if case == 'invalid_sequence_vr' else 0x00080008, 'US', 1)
        ds.save_as(partial, enforce_file_format=True)
    result = scan([good, partial])
    assert result.dicom_file_count == result.skipped_file_count == result.unreadable_file_count == 1
    assert bool(result.series[0].unreadable_instances) == (case != 'only_meta')


@pytest.mark.parametrize('problem', [InterruptedError(), OSError(errno.ENOMEM, 'out of memory'),
                                     OSError(errno.EMFILE, 'file limit')])
def test_system_failure_or_cancellation_stops_the_scan(tmp_path, problem, monkeypatch):
    path = write_ct(tmp_path / 'source', 0)

    def fail(*args, **kwargs):
        raise problem

    monkeypatch.setattr(pydicom, 'dcmread', fail)
    with pytest.raises(type(problem)) as caught:
        scan([path])
    assert caught.value is problem


@pytest.mark.parametrize('with_other', [False, True])
def test_bad_only_append_invalidates_matching_series_and_keeps_other_studies(tmp_path, with_other):
    paths = [write_ct(tmp_path / f'slice-{z}', z) for z in range(5)]
    current, = scan(paths[::2]).series
    damaged = [damage(path, 'vr') for path in paths[1::2]]
    other = write_ct(tmp_path / 'other', 0, series='2.25.101', study='2.25.102')
    inputs = [*damaged, other] if with_other else damaged
    result = merge_import_snapshot(scan(inputs), {current.series_instance_uid: current})
    by_uid = {s.series_instance_uid: s for s in result.series}
    assert result.unreadable_file_count == 2
    assert len(by_uid[current.series_instance_uid].unreadable_instances) == 2
    assert by_uid[current.series_instance_uid].instances == current.instances
    assert current.series_instance_uid not in result.incoming_series_uids
    if with_other:
        assert not by_uid['2.25.101'].unreadable_instances
        assert result.incoming_series_uids == frozenset({'2.25.101'})
    else:
        assert result.dicom_file_count == 0
        assert not result.incoming_series_uids


def test_incremental_repair_does_not_relink_only_two_of_three_phases(tmp_path):
    from tests.test_ct_domains import make_cycle
    records = make_cycle(tmp_path, count=3, unit="HU")
    assert all(len(s.phases) == 3 for s in records)
    damaged = tmp_path / '2-1'
    raw = damaged.read_bytes()
    damaged.write_bytes(raw.replace(b'\x28\x00\x10\x00US', b'\x28\x00\x10\x00XX'))
    snapshot = scan(sorted(tmp_path.iterdir()))
    assert snapshot.unreadable_file_count == 1
    assert len(snapshot.series) == 3 and not any(s.phases for s in snapshot.series)
    damaged.write_bytes(raw)
    fixed = merge_import_snapshot(scan([damaged]), {s.series_instance_uid: s for s in snapshot.series})
    assert len(fixed.series) == 3
    assert all(len(s.phases) == 3 and not s.unreadable_instances for s in fixed.series)


def test_replaced_non_dicom_during_read_is_not_an_ordinary_skip(tmp_path, monkeypatch):
    path = tmp_path / "file"
    path.write_bytes(b'not dicom')
    revisions = iter(('before', 'after'))
    monkeypatch.setattr(dicom_scanner, 'file_revision', lambda _: next(revisions))
    with pytest.raises(IsotomeValueError, match='results.changedSource'):
        scan([path])


@pytest.mark.parametrize('same_batch', [True, False])
def test_matching_sop_is_not_proof_of_repair_when_different_files_reuse_it(tmp_path, same_batch):
    paths = []
    for z in range(5):
        path = write_ct(tmp_path / f'slice-{z}', z)
        ds = pydicom.dcmread(path)
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = "2.25.501"
        ds.save_as(path, enforce_file_format=True)
        paths.append(path)
    for path in paths[1::2]:
        damage(path, 'vr')
    if same_batch:
        record, = scan(paths).series
    else:
        base, = scan(paths[::2]).series
        record, = merge_import_snapshot(scan(paths[1::2]), {base.series_instance_uid: base}).series
    assert record.unreadable_instances
    # Reimporting a readable copy cannot account for the missing positions.
    updated = merge_import_snapshot(scan([paths[0]]), {record.series_instance_uid: record})
    assert all(s.unreadable_instances for s in updated.series)


def test_two_damaged_sources_with_identical_uids_are_not_repaired_by_one_file(tmp_path):
    paths = [write_ct(tmp_path / f'slice-{z}', z) for z in range(5)]
    for path in paths[1::2]:
        ds = pydicom.dcmread(path)
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = "2.25.506"
        ds.save_as(path, enforce_file_format=True)
    good = paths[1].read_bytes()
    for path in paths[1::2]:
        damage(path, 'vr')
    base, = scan(paths).series
    paths[1].write_bytes(good)
    fixed, = merge_import_snapshot(scan([paths[1]]), {base.series_instance_uid: base}).series
    assert fixed.unreadable_instances


@pytest.mark.parametrize("changed", [
    {"ImagePositionPatient": [0, 0, 4]}, {"InstanceNumber": 3},
    {"ImageOrientationPatient": [0, 1, 0, -1, 0, 0]}, {"FrameOfReferenceUID": "2.25.999"},
    {"TemporalPositionIdentifier": 2}, {"InstanceNumber": None},
])
def test_reused_uids_cannot_override_a_readable_field_of_a_broken_header(tmp_path, changed):
    from isotome_core.volume_manager import VolumeBuildError, VolumeManager

    # A wrong slice at z=4 would produce a regular volume at double spacing.
    outer = [write_ct(tmp_path / str(z), z) for z in (0, 4)]
    missing = write_ct(tmp_path / "damaged", 1)
    ds = pydicom.dcmread(missing)
    ds.TemporalPositionIdentifier = 1
    ds.save_as(missing, enforce_file_format=True)
    damage(missing, "vr")
    base, = scan([*outer, missing]).series
    other = tmp_path / "reused"
    ds.update(changed)
    ds.save_as(other, enforce_file_format=True)
    updated, = merge_import_snapshot(scan([other]), {base.series_instance_uid: base}).series
    assert updated.unreadable_instances == base.unreadable_instances
    with pytest.raises(VolumeBuildError) as error:
        VolumeManager().get_or_build(updated)
    assert error.value.args[0].key == "import.incompleteSeries"


def test_two_identical_broken_copies_repair_once_but_still_count_two_failures(tmp_path):
    good = write_ct(tmp_path / "good", 0)
    original = write_ct(tmp_path / "original", 1)
    damaged = damage(shutil.copyfile(original, tmp_path / "first"), "vr")
    duplicate = shutil.copyfile(damaged, tmp_path / "second")
    batch = scan([good, damaged, duplicate])
    assert batch.unreadable_file_count == 2
    base, = batch.series
    repaired, = merge_import_snapshot(scan([original]), {base.series_instance_uid: base}).series
    assert not repaired.unreadable_instances
    # Another scan of the exact original damage must not invalidate its verified replacement.
    retry = merge_import_snapshot(scan([good, damaged]), {base.series_instance_uid: repaired})
    assert not retry.series[0].unreadable_instances
    # A different damaged file with the same UIDs and geometry remains a gap.
    duplicate.write_bytes(damaged.read_bytes() + b"\x00\x00")
    changed = merge_import_snapshot(scan([duplicate]), {base.series_instance_uid: repaired})
    assert changed.series[0].unreadable_instances


def test_good_and_damaged_in_one_scan_do_not_prove_a_repair(tmp_path):
    good = write_ct(tmp_path / "good", 1)
    damaged = damage(shutil.copyfile(good, tmp_path / "failed"), "vr")
    base, = scan([good, damaged]).series
    assert base.unreadable_instances
    repeated, = merge_import_snapshot(scan([good]), {base.series_instance_uid: base}).series
    assert repeated.unreadable_instances


def test_two_new_readable_candidates_with_same_uid_cannot_repair_by_position_alone(tmp_path):
    original = write_ct(tmp_path / "original", 1)
    damaged = damage(shutil.copyfile(original, tmp_path / "failed"), "vr")
    base, = scan([write_ct(tmp_path / "first", 0), damaged]).series
    duplicate = tmp_path / "other"
    ds = pydicom.dcmread(original)
    ds.ImagePositionPatient = [0, 0, 4]
    ds.save_as(duplicate, enforce_file_format=True)
    merged, = merge_import_snapshot(scan([original, duplicate]), {base.series_instance_uid: base}).series
    assert len(merged.instances) == 3 and merged.unreadable_instances


@pytest.mark.parametrize("copy_repair", [False, True])
def test_reimporting_a_verified_repair_alone_after_a_uid_collision_keeps_proof(tmp_path, copy_repair):
    from isotome_core.series_import import SeriesImportIndex

    first = write_ct(tmp_path / "first", 0)
    good = write_ct(tmp_path / "good", 1)
    broken = damage(shutil.copyfile(good, tmp_path / "broken"), "vr")
    index = SeriesImportIndex()
    index.accept(scan([first, broken]))
    index.accept(merge_import_snapshot(scan([good]), index))
    fixed, = [i for i in index["2.25.15"].instances if i.path == good]
    assert fixed.repaired_observation
    other = tmp_path / "same-identifiers"
    ds = pydicom.dcmread(good)
    ds.ImagePositionPatient = [0, 0, 4]
    ds.save_as(other, enforce_file_format=True)
    index.accept(merge_import_snapshot(scan([other]), index))
    source = shutil.copyfile(good, tmp_path / "verified-copy") if copy_repair else good
    index.accept(merge_import_snapshot(scan([source]), index))
    indexed = {i.path: i for i in index["2.25.15"].instances}
    assert set(indexed) == {first, source, other}
    assert indexed[source].content_digest and indexed[source].content_digest != indexed[other].content_digest
    assert not indexed[other].repaired_observation
    assert indexed[source].repaired_observation == fixed.repaired_observation
    index.accept(merge_import_snapshot(scan([broken]), index))
    assert not index["2.25.15"].unreadable_instances


@pytest.mark.parametrize("missing", [False, True])
def test_retried_damage_requires_the_replacement_to_still_exist_unchanged(tmp_path, missing):
    first = write_ct(tmp_path / "first", 0)
    repaired = write_ct(tmp_path / "repaired", 1)
    damaged = damage(shutil.copyfile(repaired, tmp_path / "broken"), "vr")
    base, = scan([first, damaged]).series
    fixed, = merge_import_snapshot(scan([repaired]), {base.series_instance_uid: base}).series
    assert not fixed.unreadable_instances
    if missing:
        repaired.unlink()
    else:
        repaired.write_bytes(damaged.read_bytes())
    retried = merge_import_snapshot(scan([damaged]), {base.series_instance_uid: fixed})
    assert retried.series and retried.series[0].unreadable_instances


@pytest.mark.parametrize("mode", ["same-position", "no-locator", "other-patient"])
def test_independent_recovery_requires_consistent_position_and_owner(tmp_path, mode):
    from isotome_core.series_import import SeriesImportIndex

    path = write_ct(tmp_path / "original", 1)
    ds = pydicom.dcmread(path)
    del ds.InstanceNumber
    if mode == "no-locator":
        del ds.ImagePositionPatient
    ds.save_as(path, enforce_file_format=True)
    damaged = damage(shutil.copyfile(path, tmp_path / "damaged"), "vr")
    index = SeriesImportIndex()
    index.accept(scan([damaged]))
    if mode == "other-patient":
        ds.PatientID = "B"
    elif mode == "same-position":
        ds.ImagePositionPatient = ["-0", "0.00", "2.00"]
    ds.save_as(path, enforce_file_format=True)
    index.accept(merge_import_snapshot(scan([path]), index))
    assert bool(index["2.25.15"].unreadable_instances) == (mode != "same-position")


@pytest.mark.parametrize('append', [False, True])
def test_damaged_study_uid_still_limits_only_the_matching_source_series(tmp_path, append):
    paths = [write_ct(tmp_path / f'slice-{z}', z) for z in range(5)]
    unrelated = write_ct(tmp_path / 'other', 0, series='2.25.88')
    for path in paths[1::2]:
        path.write_bytes(path.read_bytes().replace(b'\x20\x00\x0d\x00UI', b'\x20\x00\x0d\x00XX'))
    if append:
        base = {s.series_instance_uid: s for s in scan([*paths[::2], unrelated]).series}
        result = merge_import_snapshot(scan(paths[1::2]), base)
        assert all(s.series_instance_uid != '2.25.88' for s in result.series)
    else:
        result = scan([*paths, unrelated])
        assert not next(s for s in result.series if s.series_instance_uid == '2.25.88').unreadable_instances
    damaged, = [s for s in result.series if s.series_instance_uid == '2.25.15']
    assert len(damaged.unreadable_instances) == 2


@pytest.mark.parametrize('case', ['orientation', 'sequence', 'nested'])
def test_malformed_mr_diffusion_metadata_is_local_to_the_failing_file(tmp_path, case):
    good = write_ct(tmp_path / 'first', 0)
    broken = write_ct(tmp_path / 'broken', 0, series='2.25.81')
    ds = pydicom.dcmread(broken)
    ds.Modality = 'MR'
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = pydicom.uid.MRImageStorage
    if case == 'orientation':
        ds.DiffusionGradientOrientation = 1.0
    elif case == 'sequence':
        ds.add_new(0x00189117, 'US', 1)
    else:
        diffusion = pydicom.Dataset()
        diffusion.add_new(0x00189076, 'LO', 'bad')
        ds.MRDiffusionSequence = [diffusion]
    ds.save_as(broken, enforce_file_format=True)
    result = scan([good, broken])
    assert result.unreadable_file_count == 1
    assert [s.first_file for s in result.series] == [good]


@pytest.mark.parametrize("sop", [pydicom.uid.DigitalXRayImageStorageForPresentation,
                                  pydicom.uid.DigitalMammographyXRayImageStorageForProcessing,
                                  pydicom.uid.BasicTextSRStorage])
def test_matrix_required_for_image_classes_but_not_reports(tmp_path, sop):
    path = write_ct(tmp_path / 'object', 0)
    ds = pydicom.dcmread(path)
    ds.Modality = "SR" if sop == pydicom.uid.BasicTextSRStorage else "DX"
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = sop
    del ds.Rows
    del ds.PixelData
    ds.save_as(path, enforce_file_format=True)
    result = scan([path])
    if ds.Modality == "SR":
        assert result.dicom_file_count == 1 and not result.unreadable_file_count
    else:
        assert result.unreadable_file_count == 1 and not result.series


@pytest.mark.parametrize("mode", ["append", "split-study", "split-study-append", "repeat", "full-retry"])
def test_reused_uid_at_the_end_of_a_stack_cannot_hide_a_second_gap(tmp_path, mode):
    from isotome_core.volume_manager import VolumeBuildError, VolumeManager

    paths = [write_ct(tmp_path / f"slice-{z}", z) for z in range(5)]
    for path in paths[3:]:
        ds = pydicom.dcmread(path)
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = "2.25.506"
        ds.save_as(path, enforce_file_format=True)
    good = paths[3].read_bytes()
    for path in paths[3:]:
        damage(path, "vr")
    if "split-study" in mode:
        paths[4].write_bytes(paths[4].read_bytes().replace(b"\x20\x00\x0d\x00UI", b"\x20\x00\x0d\x00XX"))
    current, = scan(paths if mode == "split-study" else paths[:-1]).series
    for _ in range(2):
        if mode == "split-study":
            break
        extra = paths[:4] if mode == "full-retry" else [paths[3 if mode == "repeat" else 4]]
        merged = merge_import_snapshot(scan(extra), {current.series_instance_uid: current})
        if merged.series:
            current, = merged.series
    paths[3].write_bytes(good)
    repaired, = merge_import_snapshot(scan([paths[3]]), {current.series_instance_uid: current}).series
    if mode in ("repeat", "full-retry"):
        # Only the first four files have ever been selected, with one broken file.
        assert not repaired.unreadable_instances
        assert VolumeManager().get_or_build(repaired).modality_pixels.shape == (4, 4, 4)
    else:
        assert repaired.unreadable_instances
        with pytest.raises(VolumeBuildError):
            VolumeManager().get_or_build(repaired)


def test_reimporting_an_unchanged_failed_archive_member_does_not_duplicate_a_gap(tmp_path):
    # Simulate extracting the very same damaged source into a second temporary directory.
    paths = [write_ct(tmp_path / str(z), z) for z in range(4)]
    good = paths[3].read_bytes()
    damage(paths[3], "vr")
    first, = scan(paths).series
    other = tmp_path / "other"
    other.mkdir()
    duplicate = other / paths[3].name
    shutil.copyfile(paths[3], duplicate)
    retry = merge_import_snapshot(scan([duplicate]), {first.series_instance_uid: first})
    assert not retry.series or retry.series == [first]
    duplicate.write_bytes(good)
    repaired, = merge_import_snapshot(scan([duplicate]), {first.series_instance_uid: first}).series
    assert not repaired.unreadable_instances and not repaired.unreadable_evidence


def test_large_malformed_header_does_not_read_the_entire_payload(tmp_path, monkeypatch):
    paths = [write_ct(tmp_path / str(z), z) for z in range(4)]
    broken = paths[-1]
    original = broken.read_bytes()
    damage(broken, "vr")
    with broken.open("ab") as handle:
        handle.truncate(16 * 1024 * 1024)

    # On a large file reuse the revision. No additional open for hashing.
    from isotome_core.source_identity import file_revision
    rev = file_revision(broken)
    with monkeypatch.context() as patch:
        patch.setattr(type(broken), "open", lambda *_args, **_kw: pytest.fail("opened pixels"))
        assert dicom_scanner._failed_source_key(broken, rev)
    incomplete, = scan(paths).series
    assert incomplete.unreadable_instances
    again = merge_import_snapshot(scan([broken]), {incomplete.series_instance_uid: incomplete})
    assert not again.series or again.series == [incomplete]
    broken.write_bytes(original)
    fixed, = merge_import_snapshot(scan([broken]), {incomplete.series_instance_uid: incomplete}).series
    assert not fixed.unreadable_instances


@pytest.mark.parametrize("repair", [False, True])
def test_pacs_first_readable_frames_respect_previously_unmatched_gaps(tmp_path, repair):
    from isotome_core.series_import import SeriesImportIndex
    from isotome_pacs.importer import import_series

    files = [write_ct(tmp_path / str(z), z) for z in range(5)]
    originals = [path.read_bytes() for path in files]
    for path in files[1::2]:
        damage(path, "vr")
    catalog = SeriesImportIndex()
    catalog.accept(scan(files[1::2]))
    assert not catalog and len(catalog.pending_sources) == 2
    baseline = catalog.copy()
    chosen = list(range(5)) if repair else [0, 2, 4]

    class Download(LocalClient):
        def instance_uids(self, study, series):
            return chosen

        def download_instance(self, study, series, sop, path):
            path.write_bytes(originals[sop])

    selection = [dict(uid="2.25.15", studyUid="2.25.12", instances=len(chosen))]
    result = import_series(Download(), selection, tmp_path / "pacs", lambda *_: None, base_series=baseline)
    try:
        catalog.accept(result.snapshot)
        assert not catalog.pending_sources and not catalog.pending_evidence
        assert len(baseline.pending_sources) == 2 and not baseline
        current = catalog["2.25.15"]
        assert len(current.unreadable_instances) == (0 if repair else 2)
        assert len(current.instances) == len(chosen)
    finally:
        result.discard()
