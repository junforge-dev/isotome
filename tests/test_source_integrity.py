"""A displayed series must have one owner, even after incremental imports."""
from pathlib import Path
import sys

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from isotome_core.dicom_scanner import DicomFolderScanner
from isotome_core.errors import IsotomeValueError
from isotome_core.series_import import merge_import_snapshot


def write_ct(path: Path, z, *, patient='A', issuer='SITE', study='2.25.12', series='2.25.15',
             description='CT', value=123):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
    ds.StudyInstanceUID, ds.SeriesInstanceUID = study, series
    ds.SOPInstanceUID, ds.SOPClassUID = generate_uid(), CTImageStorage
    ds.PatientID, ds.IssuerOfPatientID = patient, issuer
    ds.Modality, ds.SeriesDescription = 'CT', description
    ds.FrameOfReferenceUID = '2.25.10'
    ds.InstanceNumber = z + 1
    ds.Rows = ds.Columns = 4
    ds.ImagePositionPatient = [0, 0, z * 2]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing, ds.SliceThickness = [.7, .8], 2
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PhotometricInterpretation, ds.SamplesPerPixel = 'MONOCHROME2', 1
    ds.PixelRepresentation = 1
    ds.RescaleIntercept, ds.RescaleSlope = 0, 1
    ds.PixelData = np.full((4, 4), value, '<i2').tobytes()
    ds.save_as(path, enforce_file_format=True)
    return path


def scan(paths):
    return next(DicomFolderScanner().scan_files(paths, folder=paths[0].parent, can_publish=lambda: False))


@pytest.mark.parametrize('other', [{'patient': 'B'}, {'issuer': 'OTHER'}, {'study': '2.25.13'}])
@pytest.mark.parametrize('incremental', [False, True])
def test_conflicting_series_never_published_or_silently_overwritten(tmp_path, other, incremental):
    files = [write_ct(tmp_path / 'a', 0), write_ct(tmp_path / 'b', 1, **other)]
    first = scan(files[:1]).series[0]
    previous = {first.series_instance_uid: first}
    with pytest.raises(IsotomeValueError, match='import.conflictingSeries'):
        if incremental:
            merge_import_snapshot(scan(files[1:]), previous)
        else:
            scan(files)
    assert previous[first.series_instance_uid].instances[0].path == files[0]
    assert all(p.exists() for p in files)


def test_missing_id_does_not_bridge_two_different_ids(tmp_path):
    files = [write_ct(tmp_path / str(z), z, patient=pid) for z, pid in enumerate(('', 'A', 'B'))]
    with pytest.raises(IsotomeValueError, match='import.conflictingSeries'):
        scan(files)


@pytest.mark.parametrize("modality, sop", [
    ("MR", pydicom.uid.MRImageStorage), ("PT", pydicom.uid.PositronEmissionTomographyImageStorage),
    ("OT", pydicom.uid.SecondaryCaptureImageStorage), ("", CTImageStorage),
])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("incremental", [False, True])
def test_series_cannot_change_modality_with_read_order(tmp_path, modality, sop, reverse, incremental):
    paths = [write_ct(tmp_path / "classic", 0), write_ct(tmp_path / "other", 1)]
    ds = pydicom.dcmread(paths[1])
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = sop
    ds.Modality = modality
    ds.save_as(paths[1], enforce_file_format=True)
    if reverse:
        paths.reverse()
    first, = scan(paths[:1]).series
    base = {first.series_instance_uid: first}
    with pytest.raises(IsotomeValueError, match="import.conflictingSeries"):
        if incremental:
            merge_import_snapshot(scan(paths[1:]), base)
        else:
            scan(paths)
    assert base[first.series_instance_uid] is first and len(first.instances) == 1


def test_different_modalities_remain_available_as_separate_series_in_one_study(tmp_path):
    a = write_ct(tmp_path / "ct", 0)
    b = write_ct(tmp_path / "mr", 1, series="2.25.17")
    ds = pydicom.dcmread(b)
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = pydicom.uid.MRImageStorage
    ds.Modality = "MR"
    ds.save_as(b, enforce_file_format=True)
    assert {r.modality for r in scan([a, b]).series} == {"CT", "MR"}


@pytest.mark.parametrize("other", ["", "2.25.72"])
def test_conflicting_spatial_references_do_not_inherit_the_first_slice_for_linking(tmp_path, other):
    files = [write_ct(tmp_path / str(i), i) for i in range(3)]
    ds = pydicom.dcmread(files[1])
    ds.FrameOfReferenceUID = other
    ds.save_as(files[1], enforce_file_format=True)
    series, = scan(files[::-1]).series
    assert [i.frame_of_reference_uid for i in series.instances] == ["2.25.10", other, "2.25.10"]
    assert not series.frame_of_reference_uid
    assert scan(files[::2]).series[0].frame_of_reference_uid == "2.25.10"


@pytest.mark.parametrize("enhanced_first", [False, True])
def test_enhanced_ct_peer_never_renames_or_hides_classic_stack(tmp_path, enhanced_first):
    from pydicom.uid import EnhancedCTImageStorage
    classic = [write_ct(tmp_path / str(i), i) for i in range(2)]
    extra = write_ct(tmp_path / "extra", 2)
    ds = pydicom.dcmread(extra)
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = EnhancedCTImageStorage
    ds.NumberOfFrames = 1  # even an incomplete enhanced object must preserve the classic group
    ds.save_as(extra, enforce_file_format=True)
    paths = [[extra], classic] if enhanced_first else [classic[:1], [extra, classic[1]]]
    first = {s.series_instance_uid: s for s in scan(paths[0]).series}
    update = merge_import_snapshot(scan(paths[1]), first)
    shown = set(first) | set(update.incoming_series_uids)
    first.update({s.series_instance_uid: s for s in update.series})
    together = {s.series_instance_uid: s for s in scan(classic + [extra]).series}
    assert len(first) == len(shown) == 2
    assert first == together and shown == set(first)
    assert [i.path for i in first["2.25.15"].instances] == classic


@pytest.mark.parametrize("modality, sop", [
    ("MR", pydicom.uid.MRImageStorage), ("CT", pydicom.uid.EnhancedCTImageStorage),
])
@pytest.mark.parametrize("capture_first", [False, True])
def test_capture_with_same_modality_never_hides_or_duplicates_source_group(
        tmp_path, modality, sop, capture_first):
    paths = []
    for number, storage in enumerate((sop, pydicom.uid.SecondaryCaptureImageStorage)):
        path = write_ct(tmp_path / str(number), number)
        ds = pydicom.dcmread(path)
        ds.Modality = modality
        ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = storage
        ds.save_as(path, enforce_file_format=True)
        paths.append(path)
    if capture_first:
        paths.reverse()
    separate = {s.series_instance_uid: s for path in paths for s in scan([path]).series}
    before = {s.series_instance_uid: s for s in scan(paths[:1]).series}
    updates = merge_import_snapshot(scan(paths[1:]), before)
    visible = set(before) | updates.incoming_series_uids
    before.update({s.series_instance_uid: s for s in updates.series})
    together = {s.series_instance_uid: s for s in scan(paths).series}
    assert len(separate) == 2 and visible == set(separate)
    assert before == together == separate
    assert together["2.25.15"].instances[0].image_facts.kind == "SC"

    # Reimport either source into a pre-split workspace. Never reuse its
    # existing display ID for just the capture or drop its other frames.
    from isotome_core.dicom_scanner import _build_series_record
    old = _build_series_record([i for s in separate.values() for i in s.instances])
    merged = merge_import_snapshot(scan(paths[:1]), {old.series_instance_uid: old})
    assert list(merged.series) == [old]
    assert merged.incoming_series_uids == {old.series_instance_uid}


@pytest.mark.parametrize("kind", ["match", "echo", "capture"])
def test_pre_grouping_mr_keeps_its_uid_when_other_groups_arrive(tmp_path, kind):
    from isotome_core.dicom_scanner import _build_series_record
    paths = [write_ct(tmp_path / str(i), i) for i in range(3)]
    for n, path in enumerate(paths):
        ds = pydicom.dcmread(path)
        ds.Modality = "MR"
        ds.EchoTime = 50 if n < 2 or kind != "echo" else 10
        ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = (
            pydicom.uid.SecondaryCaptureImageStorage if n == 2 and kind == "capture"
            else pydicom.uid.MRImageStorage)
        ds.save_as(path, enforce_file_format=True)
    prior = _build_series_record(scan(paths[:2]).series[0].instances)
    uid = prior.series_instance_uid
    current = {uid: prior}
    for _ in range(2):
        result = merge_import_snapshot(scan(paths[2:]), current)
        current.update({s.series_instance_uid: s for s in result.series})
        assert [i.path for i in current[uid].instances] == (paths if kind == "match" else paths[:2])
        assert sorted(i.path for s in current.values() for i in s.instances) == paths
        assert result.incoming_series_uids == ({uid} if kind == "match" else set(current) - {uid})


@pytest.mark.parametrize("capture_first", [None, True, False])
def test_previously_hashed_classic_group_keeps_its_saved_id_on_supplement(tmp_path, capture_first):
    from dataclasses import replace
    from hashlib import sha256
    paths = [write_ct(tmp_path / str(i), i) for i in range(1, 4)]
    classic, = scan(paths[:2]).series
    # This is the exact ID produced by earlier mixed classic/enhanced scans.
    key = (str(CTImageStorage), (), (), False)
    digest = sha256((classic.series_instance_uid + repr(key)).encode()).digest()[:16]
    saved = "2.25." + str(int.from_bytes(digest, "big"))
    catalog = {saved: replace(classic, series_instance_uid=saved)}
    if capture_first is not None:
        path = write_ct(tmp_path / "capture", 0 if capture_first else 4)
        ds = pydicom.dcmread(path)
        ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
        ds.save_as(path, enforce_file_format=True)
        change = merge_import_snapshot(scan([path]), catalog)
        assert change.incoming_series_uids == {saved}
        catalog.update((s.series_instance_uid, s) for s in change.series)
    snapshot = merge_import_snapshot(scan(paths[2:]), catalog)
    assert snapshot.incoming_series_uids == {saved}
    result, = snapshot.series
    assert result.series_instance_uid == saved
    if capture_first is not None:
        paths.insert(0 if capture_first else len(paths), path)
    assert [i.path for i in result.instances] == paths
    assert {i.series_instance_uid for i in result.instances} == {classic.series_instance_uid}


@pytest.mark.parametrize('anonymous', [False, True])
def test_unambiguous_and_anonymous_series_remain_readable(tmp_path, anonymous):
    files = [write_ct(tmp_path / str(z), z, patient='' if anonymous else 'A') for z in range(3)]
    result = scan(files)
    assert len(result.series) == 1
    assert [i.path for i in result.series[0].instances] == files


@pytest.mark.parametrize('other', [{'patient': 'B'}, {'issuer': 'OTHER'}, {}])
def test_phase_detection_checks_patient_id_and_issuer(tmp_path, other):
    files = [write_ct(tmp_path / f'{phase}-{z}', z, series=f'2.25.{15 + phase}',
                      description=f'CT Phase {phase}', **(other if phase == 2 else {}))
             for phase in (1, 2, 3) for z in range(2)]
    records = scan(files).series
    assert len(records) == 3
    assert [s.phase_count for s in records] == ([0, 0, 0] if other else [3, 3, 3])


@pytest.mark.parametrize('cached', [False, True])
@pytest.mark.parametrize('action', ['replace', 'pixels', 'calibration'])
def test_volume_never_uses_changed_file_with_stale_scan(tmp_path, cached, action):
    import os
    from isotome_core.volume_manager import VolumeManager, VolumeBuildError

    files = [write_ct(tmp_path / str(z), z) for z in range(3)]
    original = scan(files).series[0]
    manager = VolumeManager()
    if cached:
        assert manager.get_or_build(original).modality_pixels[1, 2, 2] == 123
    target = files[1]
    if action == 'replace':
        write_ct(tmp_path / 'new', 1, patient='B', value=789).replace(target)
    else:
        ds, stats = pydicom.dcmread(target), target.stat()
        if action == 'pixels':
            ds.PixelData = np.full((4, 4), 987, '<i2').tobytes()
        else:
            ds.PixelSpacing = [2., 3.]
        ds.save_as(target, enforce_file_format=True)
        os.utime(target, ns=(stats.st_atime_ns, stats.st_mtime_ns))
    with pytest.raises(VolumeBuildError, match='changedSource'):
        manager.get_or_build(original)
    if action == 'pixels':
        fresh = scan(files).series[0]
        assert manager.get_or_build(fresh).modality_pixels[1, 2, 2] == 987
        # A fresh cache entry for the same UID cannot legitimize a stale request.
        with pytest.raises(VolumeBuildError, match='changedSource'):
            manager.get_or_build(original)


def test_changing_a_file_during_header_read_aborts_scan(tmp_path, monkeypatch):
    path = write_ct(tmp_path / 'first', 0)
    new = write_ct(tmp_path / 'second', 0, patient='B')
    read = pydicom.dcmread

    def read_then_swap(*args, **kwargs):
        ds = read(*args, **kwargs)
        new.replace(path)
        return ds

    monkeypatch.setattr(pydicom, 'dcmread', read_then_swap)
    with pytest.raises(IsotomeValueError, match='changedSource'):
        scan([path])


def test_unversioned_volume_cannot_use_replaced_patient_or_geometry(tmp_path):
    from isotome_core.dicom_scanner import _read_instance, _build_series_record
    from isotome_core.volume_manager import VolumeManager, VolumeBuildError
    paths = [write_ct(tmp_path / str(z), z) for z in range(3)]
    record = _build_series_record([_read_instance(p) for p in paths])
    write_ct(tmp_path / 'other', 1, patient='B').replace(paths[1])
    with pytest.raises((VolumeBuildError, IsotomeValueError), match='changedSource'):
        VolumeManager().get_or_build(record)


@pytest.mark.parametrize("with_revision", [False, True])
@pytest.mark.parametrize("field", ["PatientID", "PatientName", "StudyInstanceUID",
                                   "IssuerOfPatientID", "IssuerOfPatientIDQualifiersSequence"])
def test_volume_cache_does_not_lend_a_newer_decode_to_a_stale_request(tmp_path, field, with_revision):
    from dataclasses import replace
    from isotome_core.dicom_scanner import _read_instance, _build_series_record
    from isotome_core.volume_manager import VolumeManager, VolumeBuildError

    paths = [write_ct(tmp_path / str(z), z) for z in range(3)]
    stale = _build_series_record([_read_instance(p) for p in paths])
    assert all(i.source_revision is None for i in stale.instances)
    for path in paths:
        ds = pydicom.dcmread(path)
        if field == "IssuerOfPatientIDQualifiersSequence":
            item = pydicom.Dataset()
            item.UniversalEntityID, item.UniversalEntityIDType = "2.25.89", "ISO"
            ds.IssuerOfPatientIDQualifiersSequence = [item]
        else:
            setattr(ds, field, "2.25.89" if field == "StudyInstanceUID" else "B")
        ds.PixelData = np.full((4, 4), 923, "<i2").tobytes()
        ds.save_as(path, enforce_file_format=True)

    current = (scan(paths).series[0] if with_revision else
               _build_series_record([_read_instance(p) for p in paths]))
    manager = VolumeManager()
    fresh = manager.get_or_build(current)
    assert fresh.modality_pixels[0, 0, 0] == 923
    equivalent = replace(current, instances=tuple(replace(i) for i in current.instances))
    assert manager.get_or_build(equivalent) is fresh
    with pytest.raises((VolumeBuildError, IsotomeValueError), match="changedSource"):
        manager.get_or_build(stale)
    assert manager.get_or_build(current) is fresh


@pytest.mark.parametrize('patient,issuer,same', [('A', 'SITE', True), ('B', 'SITE', False),
                                                 ('A', 'OTHER', False), ('', 'SITE', False)])
def test_anonymous_batch_separates_owners_and_preserves_references(tmp_path, patient, issuer, same):
    from isotome_core.dicom_anonymizer import Anonymizer
    first = pydicom.dcmread(write_ct(tmp_path / 'a', 0))
    second = pydicom.dcmread(write_ct(tmp_path / 'b', 0, patient=patient, issuer=issuer,
                                      study='2.25.16', series='2.25.17'))
    ref = pydicom.Dataset()
    ref.ReferencedSOPClassUID = first.SOPClassUID
    ref.ReferencedSOPInstanceUID = first.SOPInstanceUID
    second.ReferencedImageSequence = [ref]
    old = first.SOPInstanceUID
    mapping = Anonymizer()
    first, second = mapping.apply(first), mapping.apply(second)
    assert first.PatientID.startswith('ANON-') and second.PatientID.startswith('ANON-')
    assert (first.PatientID == second.PatientID) == same
    assert first.SOPInstanceUID != old
    assert second.ReferencedImageSequence[0].ReferencedSOPInstanceUID == first.SOPInstanceUID


def test_anonymous_batch_without_patient_id_stays_within_study(tmp_path):
    from isotome_core.dicom_anonymizer import Anonymizer
    mapping = Anonymizer()
    result = [mapping.apply(pydicom.dcmread(write_ct(tmp_path / str(z), z, patient='', study=study)))
              for z, study in enumerate(('2.25.1', '2.25.1', '2.25.2'))]
    assert result[0].PatientID == result[1].PatientID != result[2].PatientID


def test_anonymous_transform_names_do_not_carry_source_text_or_merge_unit_groups(tmp_path):
    from isotome_core.ct import ct_frame_domains
    from isotome_core.dicom_anonymizer import Anonymizer

    mapping = Anonymizer()
    aliases = []
    for z, suffix in enumerate(('A', 'B', 'A')):
        ds = pydicom.dcmread(write_ct(tmp_path / str(z), z))
        ds.ImageType = ['DERIVED', 'PRIMARY', 'AXIAL']
        ds.RescaleType = 'PRIVATE-' + suffix
        ds.RescaleSlope, ds.RescaleIntercept = 0.25, -8
        group, linear, real = pydicom.Dataset(), pydicom.Dataset(), pydicom.Dataset()
        linear.RescaleType = ds.RescaleType
        group.PixelValueTransformationSequence = [linear]
        real.LUTLabel = 'PRIVATE-' + suffix
        real.LUTExplanation = 'PRIVATE case'
        real.RealWorldValueSlope, real.RealWorldValueIntercept = .01, -1
        group.RealWorldValueMappingSequence = [real]
        ds.SharedFunctionalGroupsSequence = [group]
        pixels = ds.PixelData
        assert ct_frame_domains(ds) == ('', False)
        out = tmp_path / f'clean-{z}.dcm'
        mapping.apply(ds).save_as(out, enforce_file_format=True)
        assert b'PRIVATE' not in out.read_bytes()
        clean = pydicom.dcmread(out)
        assert clean.PatientIdentityRemoved == 'YES'
        assert clean.PixelData == pixels
        assert (clean.RescaleSlope, clean.RescaleIntercept) == (.25, -8)
        assert ct_frame_domains(clean) == ('', False)
        group = clean.SharedFunctionalGroupsSequence[0]
        real = group.RealWorldValueMappingSequence[0]
        assert group.PixelValueTransformationSequence[0].RescaleType == clean.RescaleType
        assert (real.RealWorldValueSlope, real.RealWorldValueIntercept) == (.01, -1)
        assert 0 < len(real.LUTLabel) <= 16
        assert clean.RescaleType and clean.RescaleType != real.LUTLabel
        aliases.append((clean.RescaleType, real.LUTLabel))
    assert aliases[0] == aliases[2]
    assert all(a != b for a, b in zip(aliases[0], aliases[1]))


@pytest.mark.parametrize("unit", [
    "HU", "US", "OD", "MGML", "Z_EFF", "ED", "EDW", "HU_MOD", "PCT",
    "10^-2 Z_EFF", "10^-2MGML", "10^-2ED", "10^-3EDW", "ms", "BQML", "SUVbw", "mm2/s",
])
def test_anonymous_standard_units_and_mapping_names_remain_usable(tmp_path, unit):
    from isotome_core.dicom_anonymizer import Anonymizer
    ds = pydicom.dcmread(write_ct(tmp_path / 'source', 0))
    ds.RescaleType = unit
    real = pydicom.Dataset()
    real.LUTLabel = 'ELECTRON_DENSITY'
    ds.RealWorldValueMappingSequence = [real]
    lut = pydicom.Dataset()
    lut.ModalityLUTType = unit
    ds.ModalityLUTSequence = [lut]
    clean = Anonymizer().apply(ds)
    assert clean.RescaleType == clean.ModalityLUTSequence[0].ModalityLUTType == unit
    assert clean.RealWorldValueMappingSequence[0].LUTLabel == 'ELECTRON_DENSITY'


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("with_header", [False, True])
@pytest.mark.parametrize("iterate", [False, True])
def test_deflated_pixels_are_read_from_the_decompressed_dataset(tmp_path, stream, with_header, iterate):
    from contextlib import nullcontext
    from isotome_core.pixel_codecs import decode_pixels, iter_decoded_pixels
    from tests.test_ordinary_multiframe import clip

    ds, pixels = clip(bits=16)
    ds.PatientName = "SYNTHETIC"
    ds.file_meta.TransferSyntaxUID = pydicom.uid.DeflatedExplicitVRLittleEndian
    path = tmp_path / "study.dcm"
    ds.save_as(path, enforce_file_format=True)
    original = path.read_bytes()
    header = pydicom.dcmread(path, stop_before_pixels=True) if with_header else None
    out = pydicom.Dataset()
    with path.open("rb") if stream else nullcontext(path) as source:
        if iterate:
            frames = iter_decoded_pixels(source, header=header, indices=[2, 0], ds_out=out,
                                         specific_tags=[0x00080060])
            np.testing.assert_array_equal(list(frames), pixels[[2, 0]])
            assert out.Modality == ds.Modality
        else:
            np.testing.assert_array_equal(decode_pixels(source, header=header, index=1, ds_out=out), pixels[1])
        if stream:
            assert not source.closed
    assert out.Rows == ds.Rows and out.Columns == ds.Columns and "PixelData" not in out
    assert "PatientName" not in out
    assert out.file_meta.TransferSyntaxUID == pydicom.uid.DeflatedExplicitVRLittleEndian
    assert original == path.read_bytes()


@pytest.mark.parametrize("with_header", [False, True])
def test_mixed_vr_is_readable_through_an_open_source(with_header):
    from io import BytesIO
    from isotome_core.pixel_codecs import decode_pixels, iter_decoded_pixels
    path = Path(pydicom.__file__).parent / "data/test_files/SC_rgb_jpeg.dcm"
    expected = decode_pixels(pydicom.dcmread(path))
    header = pydicom.dcmread(path, stop_before_pixels=True) if with_header else None
    with BytesIO(path.read_bytes()) as stream:
        np.testing.assert_array_equal(decode_pixels(stream, header=header), expected)
        stream.seek(0)
        np.testing.assert_array_equal(list(iter_decoded_pixels(stream, header=header))[0], expected)


@pytest.mark.parametrize("field", ["PatientID", "IssuerOfPatientID"])
def test_reused_uid_at_same_path_does_not_erase_a_conflicting_owner(tmp_path, field):
    path = write_ct(tmp_path / "image", 0)
    first = scan([path]).series[0]
    replacement = pydicom.dcmread(path)
    setattr(replacement, field, "other")
    replacement.save_as(path, enforce_file_format=True)
    with pytest.raises(IsotomeValueError, match="import.conflictingSeries"):
        merge_import_snapshot(scan([path]), {first.series_instance_uid: first})


@pytest.mark.parametrize("missing_index", [0, 1])
def test_partially_missing_id_does_not_hide_name_conflict(tmp_path, missing_index):
    paths = [write_ct(tmp_path / str(z), z, patient="" if z == missing_index else "A") for z in range(2)]
    for index, path in enumerate(paths):
        ds = pydicom.dcmread(path)
        ds.PatientName = f"Example^{index}"
        ds.save_as(path, enforce_file_format=True)
    with pytest.raises(IsotomeValueError, match="import.conflictingSeries"):
        scan(paths)


def test_volume_cache_can_be_retired_without_disclosing_series_uid(tmp_path, caplog):
    import logging
    from isotome_core.volume_manager import VolumeManager
    series = scan([write_ct(tmp_path / str(z), z) for z in range(3)]).series[0]
    manager = VolumeManager()
    with caplog.at_level(logging.DEBUG, logger="isotome_core.volume_manager"):
        volume = manager.get_or_build(series)
        assert manager.get_or_build(series) is volume and manager.cache_bytes > 0
        assert series.series_instance_uid not in caplog.text
        manager.clear_cache()
        assert manager.cache_bytes == 0
        assert manager.get_volume(series.series_instance_uid) is None
        assert manager.get_or_build(series) is not volume


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS large allocation caching")
def test_large_volume_storage_survives_eviction_only_while_slices_are_in_use():
    import gc
    import mmap
    import weakref
    from isotome_core import volume_manager
    # Anonymous virtual space. Only the two touched pages need to be resident.
    shape = (128, 512, 512)
    data = volume_manager._allocate_volume(shape)
    assert isinstance(data.base, mmap.mmap)
    assert data.flags.c_contiguous and data.dtype == np.float32
    data[0, 1, 1], data[-1, 1, 1] = 36.5, -12
    owner = weakref.ref(data.base)
    plane = data[:, 1, :]
    del data
    gc.collect()
    assert owner() is not None and (plane[0, 1], plane[-1, 1]) == (36.5, -12)
    del plane
    gc.collect()
    assert owner() is None
    assert volume_manager._allocate_volume((2, 4, 4)).flags.owndata


@pytest.mark.parametrize("mode", ["pixels", "rescale", "new_uid", "missing_predecessor"])
def test_import_cannot_substitute_an_unverified_version_for_a_logged_source(tmp_path, mode):
    old_path = write_ct(tmp_path / "image", 0)
    previous = scan([old_path]).series[0]
    path = old_path
    ds = pydicom.dcmread(old_path)
    if mode == "rescale":
        ds.RescaleIntercept = 8
    elif mode == "new_uid":
        ds.SOPInstanceUID = generate_uid()
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    else:
        if mode == "missing_predecessor":
            old_path.unlink()
            path = tmp_path / "other"
        ds.PixelData = np.full((4, 4), 769, "<i2").tobytes()
    ds.save_as(path, enforce_file_format=True)
    with pytest.raises(IsotomeValueError, match="import.changedVersion"):
        merge_import_snapshot(scan([path]), {previous.series_instance_uid: previous})


def test_merge_can_refresh_a_verified_byte_copy_without_duplicating_a_slice(tmp_path):
    paths = [write_ct(tmp_path / str(z), z) for z in range(3)]
    previous = scan(paths).series[0]
    new_path = tmp_path / "copy"
    new_path.write_bytes(paths[1].read_bytes())
    result = merge_import_snapshot(scan([new_path]), {previous.series_instance_uid: previous})
    assert result.existing_file_count == 1
    refreshed, = result.series
    assert [i.path for i in refreshed.instances] == [paths[0], new_path, paths[2]]


def test_selected_source_keeps_its_collision_identity_when_scanned_alone(tmp_path):
    from dataclasses import replace
    from isotome_core.source_identity import SourceFrameIndex

    source = write_ct(tmp_path / "original", 1)
    other = tmp_path / "unselected"
    ds = pydicom.dcmread(source)
    ds.PixelData = np.full((4, 4), 42, "<i2").tobytes()
    ds.save_as(other, enforce_file_format=True)
    frames = scan([source, other]).series[0].instances
    kept, = [i for i in frames if i.path == source]
    alone, = scan([source]).series[0].instances
    assert kept.content_digest and not alone.content_digest
    index = SourceFrameIndex()
    index.add(kept)
    assert not index.add(alone, refresh=True)
    assert index.series_map()[("2.25.12", "2.25.15")] == [kept]
    # Even an identical revision cannot override contradictory byte evidence.
    with pytest.raises(IsotomeValueError, match="import.changedVersion"):
        index.add(replace(kept, content_digest="0" * 64), refresh=True)
    assert index.series_map()[("2.25.12", "2.25.15")] == [kept]


@pytest.mark.parametrize("changed", [False, True])
def test_reimport_after_local_rename_requires_continuity(tmp_path, changed):
    old = write_ct(tmp_path / "image", 0)
    previous = scan([old]).series[0]
    current = old.rename(tmp_path / "renamed")
    if changed:
        ds = pydicom.dcmread(current)
        ds.RescaleIntercept = 100
        ds.save_as(current, enforce_file_format=True)
        with pytest.raises(IsotomeValueError, match="import.changedVersion"):
            merge_import_snapshot(scan([current]), {previous.series_instance_uid: previous})
        return
    merged = merge_import_snapshot(scan([current]), {previous.series_instance_uid: previous})
    assert merged.existing_file_count == 1
    assert [i.path for i in merged.series[0].instances] == [current]


def test_moved_file_cannot_discard_evidence_of_different_content(tmp_path):
    from dataclasses import replace
    from hashlib import sha256
    import os
    from isotome_core.source_identity import _same_file_after_rename

    old = write_ct(tmp_path / "image", 0)
    initial = scan([old]).series[0].instances[0]

    def with_digest(item):
        revision = item.source_revision._replace(change=sha256(item.path.read_bytes()).hexdigest())
        return replace(item, source_revision=revision)

    previous = with_digest(initial)
    info = old.stat()
    path = old.rename(tmp_path / "renamed")
    ds = pydicom.dcmread(path)
    ds.PixelData = np.full((4, 4), 987, "<i2").tobytes()
    ds.save_as(path, enforce_file_format=True)
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    current = with_digest(scan([path]).series[0].instances[0])
    assert previous.source_revision.change != current.source_revision.change
    assert not _same_file_after_rename(previous, current)


def test_atomic_write_can_abort_after_flush_without_replacing_destination(tmp_path):
    from isotome_core.utils import atomic_write

    dest = tmp_path / "snapshot"
    dest.write_bytes(b"original")
    checks = []

    def validate():
        checks.append(dest.read_bytes())
        pending, = tmp_path.glob(".isotome-*")
        assert pending.read_bytes() == b"new"
        raise ValueError("save cancelled")

    with pytest.raises(ValueError, match="save cancelled"):
        atomic_write(dest, b"new", before_replace=validate)
    assert checks == [b"original"]
    assert dest.read_bytes() == b"original"
    assert not list(tmp_path.glob(".isotome-*"))


def test_cache_hit_rechecks_every_source_without_rebuilding_an_immutable_key(tmp_path, monkeypatch):
    from dataclasses import replace
    from isotome_core import volume_manager

    series = scan([write_ct(tmp_path / str(i), i) for i in range(4)]).series[0]
    manager = volume_manager.VolumeManager()
    volume = manager.get_or_build(series)
    checked, rebuilt = [], []
    revision = volume_manager.file_revision
    fingerprint = volume_manager.series_fingerprint

    def trace_file(path):
        checked.append(path)
        return revision(path)

    def trace_key(record, **options):
        rebuilt.append(record)
        return fingerprint(record, **options)

    monkeypatch.setattr(volume_manager, "file_revision", trace_file)
    monkeypatch.setattr(volume_manager, "series_fingerprint", trace_key)
    assert manager.get_or_build(series) is volume
    assert checked == [i.path for i in series.instances]
    assert len(rebuilt) == 0
    # Different geometry in a replacement snapshot must still invalidate the key.
    from isotome_core.model import PixelSpacing
    changed = replace(series, instances=tuple(replace(i, pixel_spacing=PixelSpacing(2., 2.)) for i in series.instances))
    assert manager.get_or_build(changed) is not volume
    assert rebuilt
    manager.clear_cache()
    assert manager.get_or_build(series) is not volume


def test_plan_reuses_render_geometry_before_decoding_pixels(tmp_path, monkeypatch):
    from dataclasses import replace
    from isotome_core import volume_manager
    from isotome_core.model import MprPlane
    from isotome_core.mpr_reslicer import MprReslicer

    series = scan([write_ct(tmp_path / f"{i}", i) for i in range(4)]).series[0]
    backwards = replace(series, instances=tuple(reversed(series.instances)))
    manager = volume_manager.VolumeManager()
    volume = manager.get_or_build(backwards)

    def no_decode(*args):
        pytest.fail("Planning the reconstruction must not read pixels")

    monkeypatch.setattr(volume_manager, "_read_volume_frames", no_decode)
    planned = manager.plan_reconstruction(backwards)
    assert planned.geometry == volume.geometry
    assert planned.instances == series.instances
    assert planned.geometry.slice_count == 4
    assert planned.geometry.origin_patient == (0., 0., 0.)
    assert planned.geometry.slice_spacing == 2.
    sampler = MprReslicer()
    for plane in MprPlane:
        assert sampler.prepare_plane(planned, plane) == sampler.prepare_plane(volume, plane)
    with pytest.raises((ValueError, volume_manager.VolumeBuildError)):
        manager.plan_reconstruction(replace(series, instances=series.instances[:1]))


def test_tag_requests_and_rendered_stacks_can_share_a_private_revision(tmp_path):
    from dataclasses import replace
    from isotome_core.model.dicom_tags import TagReadRequest
    from isotome_core.model.render_models import StackRenderResult
    from isotome_core.model import TwoDViewType
    from isotome_core.source_identity import file_revision

    revision = file_revision(write_ct(tmp_path / "private", 0))
    for record in (TagReadRequest("req", "tab", "uid", Path("relative")),
                   StackRenderResult(response_id="ok", viewport_id="v", series_uid="uid",
                                     view_type=TwoDViewType.STACK, frame_meta=None, image=None,
                                     modality_pixel=None)):
        assert record.source_revision is None
        versioned = replace(record, source_revision=revision)
        assert versioned.source_revision == revision
        assert str(tmp_path) not in repr(versioned)
