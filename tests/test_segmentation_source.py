from dataclasses import replace
import os

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from isotome_core import dicom_results
from isotome_core.segmentation_import import load_segmentation_source, read_segmentation
from isotome_core.segmentation_masks import mask_record


@pytest.fixture
def source_files(tmp_path):
    study, series, frame = (generate_uid() for _ in range(3))
    paths = []
    for k in range(3):
        path = tmp_path / f'{2-k}.dcm'
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = CTImageStorage, generate_uid()
        d = FileDataset(path, {}, file_meta=meta, preamble=bytes(128))
        d.SOPClassUID, d.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        d.StudyInstanceUID, d.SeriesInstanceUID, d.FrameOfReferenceUID = study, series, frame
        d.Modality, d.PatientID, d.PatientName, d.SliceThickness = 'CT', 'TEST', 'Test^Phantom', 2
        d.Rows, d.Columns, d.PixelSpacing = 5, 7, [1, 1]
        d.ImageOrientationPatient, d.ImagePositionPatient = [1, 0, 0, 0, 1, 0], [3, 4, 2*k]
        d.BitsAllocated = d.BitsStored = 16
        d.HighBit, d.PixelRepresentation, d.SamplesPerPixel = 15, 1, 1
        d.PhotometricInterpretation = 'MONOCHROME2'
        d.RescaleIntercept, d.RescaleSlope = -100, 1
        d.PixelData = np.full((5,7), k+100, dtype='<i2').tobytes()
        d.save_as(path, enforce_file_format=True)
        paths.append(path)
    return paths[::-1], series


def test_opposite_errors_cannot_cancel_at_diagonal_corners():
    from isotome_core.segmentation_masks import native_mask_mapping

    axes = np.array([[0., 0.], [0., -1.], [1., 0.]])
    start = np.array([0., 512., 0.])
    shape = (513, 513)
    mapped = native_mask_mapping(start, axes, shape, step_tolerance=1e-5)
    assert np.array_equal(mapped[0], start) and np.array_equal(mapped[1], axes)
    axes[0] = [4e-6, -4e-6]
    assert native_mask_mapping(start, axes, shape, step_tolerance=1e-5) is None


@pytest.fixture
def wide_source(source_files):
    paths, uid = source_files
    for path in paths:
        ds = pydicom.dcmread(path)
        ds.Columns = 8192
        ds.PixelData = np.zeros((ds.Rows, ds.Columns), dtype="<i2").tobytes()
        ds.save_as(path, enforce_file_format=True)
    return load_segmentation_source(paths, series_uid=uid)


@pytest.mark.parametrize("kind,drift_per_column", [("nrrd", .00009), ("dicom", .000009)])
def test_native_mask_alignment_checks_far_edge_not_just_origin_and_step(
    tmp_path, wide_source, kind, drift_per_column
):
    from isotome_core.nrrd_exchange import read_segmentation as read_nrrd_mask, write_nrrd

    src = wide_source
    mask = np.zeros(src.volume.modality_pixels.shape, dtype=np.uint8)
    mask[1, 2, -1] = 1
    if kind == "dicom":
        record, evaluation = mask_record(src.volume, mask.astype(bool), [0, 0, 0], name="Edge")
        item = dicom_results.SegmentResult(record, evaluation, src.instances)
        seg, _ = dicom_results.build_segmentation(item, {})

    def load(delta):
        if kind == "nrrd":
            affine = src.volume.geometry.voxel_to_patient.copy()
            affine[:3, 2] *= 1 + delta
            write_nrrd(tmp_path / "edge.nrrd", mask, affine)
            return read_nrrd_mask(tmp_path / "edge.nrrd", src.volume)
        measures = seg.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0]
        measures.PixelSpacing = [1, 1 + delta]
        seg.save_as(tmp_path / "edge.dcm", enforce_file_format=True)
        return read_segmentation(tmp_path / "edge.dcm", src.volume, src.instances)

    # Allow harmless decimal roundoff, but don't snap a shifted far edge to a voxel.
    records, _ = load(.00000005)
    assert np.array_equal(records[0]["mask_offset"], [1, 2, 8191])
    with pytest.raises(ValueError):
        load(drift_per_column)


@pytest.mark.parametrize("route", ["evaluate", "dicom", "nrrd"])
def test_mismatched_mask_grid_cannot_be_reused_or_exported(tmp_path, wide_source, route):
    from isotome_core.nrrd_exchange import write_segmentation
    from isotome_core.segmentation_masks import evaluate_mask

    volume = wide_source.volume
    record, evaluation = mask_record(volume, np.ones((1, 1, 1), bool), [1, 2, 8191], name="Edge")
    shifted = replace(volume.geometry, column_spacing=1.000009)
    record["mask_affine"] = shifted.voxel_to_patient
    evaluation = replace(evaluation, geometry=shifted)
    with pytest.raises(ValueError):
        if route == "evaluate":
            evaluate_mask(volume, record)
        elif route == "nrrd":
            write_segmentation(tmp_path / "bad.nrrd", volume, [record], {record["id"]: evaluation})
        else:
            item = dicom_results.SegmentResult(record, evaluation, wide_source.instances)
            dicom_results.write_results(tmp_path, segments=[item], report=False)
    assert not list(tmp_path.glob("*voxplane-results-*"))
    assert not (tmp_path / "bad.nrrd").exists()


@pytest.mark.parametrize("field", [
    "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID",
])
@pytest.mark.parametrize("placeholder", ["0", "0.0"])
def test_segmentation_sources_cannot_turn_placeholders_into_references(source_files, field, placeholder):
    paths, uid = source_files
    for path in paths:
        ds = pydicom.dcmread(path)
        setattr(ds, field, placeholder)
        ds.save_as(path, enforce_file_format=True)
        if field == "SOPInstanceUID":
            break
    with pytest.raises(ValueError):
        load_segmentation_source(paths, series_uid=placeholder if field == "SeriesInstanceUID" else uid)


@pytest.mark.parametrize("field", ["SOPInstanceUID", "SeriesInstanceUID"])
def test_reimport_rejects_segmentation_with_unassigned_uid(source_files, tmp_path, field):
    paths, uid = source_files
    src = load_segmentation_source(paths, series_uid=uid)
    r, e = mask_record(src.volume, np.ones((1, 2, 3), dtype=bool), [1, 2, 2], name="Region")
    seg, _ = dicom_results.build_segmentation(dicom_results.SegmentResult(r, e, src.instances), {})
    path = tmp_path / "mask.dcm"
    seg.save_as(path, enforce_file_format=True)
    assert len(read_segmentation(path, src.volume, src.instances)[0]) == 1
    setattr(seg, field, "0.0")
    seg.save_as(path, enforce_file_format=True)
    with pytest.raises(ValueError):
        read_segmentation(path, src.volume, src.instances)


def test_registered_source_and_sparse_refs_select_complete_native_grid(source_files):
    paths, uid = source_files
    ref = pydicom.dcmread(paths[1], stop_before_pixels=True).SOPInstanceUID
    loaded = load_segmentation_source(paths, series_uid=uid, frame_references=[(ref, None)])
    assert len(loaded.instances) == 3
    np.testing.assert_equal(loaded.volume.modality_pixels[:, 0, 0], [0, 1, 2])
    for uid_, refs in ((generate_uid(), []), (uid, [(ref, 1)]), (uid, [(generate_uid(), None)])):
        with pytest.raises(ValueError):
            load_segmentation_source(paths, series_uid=uid_, frame_references=refs)


def test_voxel_limit_before_source_decode(source_files, monkeypatch):
    from isotome_core.volume_manager import VolumeManager
    paths, uid = source_files
    monkeypatch.setattr(VolumeManager, 'get_or_build', lambda *_: pytest.fail('Decoded before budget check'))
    with pytest.raises(ValueError):
        load_segmentation_source(paths, series_uid=uid, max_voxels=104)


@pytest.mark.parametrize("revision", [True, False])
def test_source_headers_detect_replaced_study_without_relying_on_series_consistency(source_files, revision):
    paths, uid = source_files
    src = load_segmentation_source(paths, series_uid=uid)
    instances = src.instances if revision else tuple(replace(i, source_revision=None) for i in src.instances)
    assert len(dicom_results.source_headers(instances, {})) == len(paths)
    study = generate_uid()
    for path in paths:
        ds = pydicom.dcmread(path)
        ds.StudyInstanceUID = study
        ds.save_as(path, enforce_file_format=True)
    with pytest.raises(ValueError) as error:
        dicom_results.source_headers(instances, {})
    assert error.value.args[0].key == "results.changedSource"


def test_source_headers_verify_pixel_file_even_when_size_and_mtime_are_restored(source_files):
    paths, uid = source_files
    src = load_segmentation_source(paths, series_uid=uid)
    path = paths[0]
    stat = path.stat()
    ds = pydicom.dcmread(path)
    ds.PixelData = (ds.pixel_array + 1).tobytes()
    ds.save_as(path, enforce_file_format=True)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size
    with pytest.raises(ValueError) as error:
        dicom_results.source_headers(src.instances, {})
    assert error.value.args[0].key == "results.changedSource"


def test_segment_batch_never_attaches_stale_second_mask_to_fresh_sources(source_files, tmp_path):
    paths, uid = source_files
    old = load_segmentation_source(paths, series_uid=uid)
    ds = pydicom.dcmread(paths[0])
    ds.PixelData = (ds.pixel_array + 1).tobytes()
    ds.save_as(paths[0], enforce_file_format=True)
    new = load_segmentation_source(paths, series_uid=uid)
    def result(source, label):
        record, evaluation = mask_record(source.volume, np.ones((1, 2, 3), dtype=bool),
                                         [1, 2, 2], name=label)
        return dicom_results.SegmentResult(record, evaluation, source.instances)
    with pytest.raises(ValueError) as error:
        dicom_results.write_results(tmp_path, segments=[result(new, 'A'), result(old, 'B')], report=False)
    assert error.value.args[0].key == "results.changedSource"
    assert not list(tmp_path.glob('*voxplane-results-*'))


@pytest.mark.parametrize("cancel_final_check", [False, True])
def test_shared_frames_checked_twice_per_file_and_cancellable_during_publish(
        source_files, tmp_path, monkeypatch, cancel_final_check):
    from collections import Counter
    paths, uid = source_files
    src = load_segmentation_source(paths, series_uid=uid)
    masks = []
    for name in ['first', 'second']:
        record, evaluation = mask_record(src.volume, np.ones((1, 2, 3), dtype=bool),
                                         [1, 2, 2], name=name)
        masks.append(dicom_results.SegmentResult(record, evaluation, src.instances))
    calls = Counter()
    read_revision = dicom_results.file_revision

    def count_revision(path):
        calls[path] += 1
        return read_revision(path)

    monkeypatch.setattr(dicom_results, "file_revision", count_revision)
    if cancel_final_check:
        with pytest.raises(InterruptedError):
            dicom_results.write_results(tmp_path, segments=masks, report=False,
                                        cancelled=lambda: sum(calls.values()) > len(paths))
        assert not list(tmp_path.glob('*voxplane-results-*'))
    else:
        output, count = dicom_results.write_results(tmp_path, segments=masks, report=False)
        assert count == 1 and (output / 'SEG-001.dcm').is_file()
        assert calls == Counter({path: 2 for path in paths})


def test_dicom_writer_identity_original_cielab_and_manual_edit(source_files, tmp_path):
    paths, uid = source_files
    src = load_segmentation_source(paths, series_uid=uid)
    mask = np.ones((1, 2, 3), dtype=bool)
    r, e = mask_record(src.volume, mask, [1, 2, 2], name='Region',
                       automatic_segmentation={'engine':'Vendor algo','version':'3'})
    result = dicom_results.SegmentResult(r, e, src.instances)
    external, _ = dicom_results.build_segmentation(result, {})
    assert external.Manufacturer == 'VoxPlane' and external.SoftwareVersions == '1.2'
    original = external.SegmentSequence[0]
    original.RecommendedDisplayCIELabValue = [31111, 32222, 33333]
    path = tmp_path/'seg.dcm'
    external.save_as(path,enforce_file_format=True)
    records, evaluations = read_segmentation(path, src.volume, src.instances)
    r = records[0]
    reimport = dicom_results.SegmentResult(r, evaluations[r['id']], src.instances)
    for edited in (False, True):
        if edited:
            r.update(mask_origin='manual', color='#ee5533')
        seg, _ = dicom_results.build_segmentation(reimport, {}, product_name='DicomVision', software_version='3.5.0')
        assert seg.Manufacturer == seg.ManufacturerModelName == seg.DeviceSerialNumber == 'DicomVision'
        assert seg.SeriesDescription == 'DicomVision segmentation' and seg.SoftwareVersions == '3.5.0'
        out = seg.SegmentSequence[0]
        assert (out.RecommendedDisplayCIELabValue == original.RecommendedDisplayCIELabValue) is (not edited)
        assert out.SegmentedPropertyTypeCodeSequence == original.SegmentedPropertyTypeCodeSequence
        assert out.TrackingUID == original.TrackingUID
        assert out.SegmentAlgorithmType == ('MANUAL' if edited else 'AUTOMATIC')
        assert ('SegmentationAlgorithmIdentificationSequence' in out) is (not edited)


@pytest.mark.parametrize("budget_owner", ["core", "host"])
def test_writer_budget_checks_the_expanded_multisegment_buffer(source_files, monkeypatch, budget_owner):
    paths, uid = source_files
    src = load_segmentation_source(paths, series_uid=uid)
    r, e = mask_record(src.volume, np.ones((3,1,1),bool), [0,0,0], name='Sparse')
    item = dicom_results.SegmentResult(r,e,src.instances)
    options = {}
    if budget_owner == "core":
        monkeypatch.setattr(dicom_results, 'MAX_MASK_VOXELS', 150)
        options["max_voxels"] = 1000  # A caller cannot raise the core limit.
    else:
        options["max_voxels"] = 150
    with pytest.raises(ValueError):
        dicom_results.build_segmentation(item, {}, additional=[item], **options)  # 3x5x7x2=210


def test_mask_runs_are_ordered_bounded_and_copy_on_write(source_files):
    from isotome_core.segmentation_masks import apply_mask_runs, segmentation_edit_voxels
    paths, uid = source_files
    src = load_segmentation_source(paths, series_uid=uid)
    r, e = mask_record(src.volume, np.ones((1,1,2), bool), [1,2,2], name='Area',
                       tracking_uid=generate_uid(), mask_origin='imported')
    e.mask.flags.writeable = False
    for runs in ([], [(2,2,2,3,False)], [(0,0,0,1,True),(0,0,0,1,False)]):
        r2,e2 = apply_mask_runs(src.volume,r,e,iter(runs))
        assert r2 is r and e2 is e
    changes = [(1,2,2,3,False),(2,3,5,7,True)]
    assert segmentation_edit_voxels(e, changes) == 20
    with pytest.raises(ValueError):
        apply_mask_runs(src.volume,r,e,changes,max_voxels=19)
    for invalid in ([(1,2,2,4,False)], [(3,2,2,3,True)], [(1,2,2,3.5,True)], [(1,2,2,3,'OFF')]):
        with pytest.raises(ValueError):
            apply_mask_runs(src.volume,r,e,invalid)
    new, evaluation = apply_mask_runs(src.volume,r,e,changes)
    assert new['id'] == r['id'] and new['tracking_uid'] == r['tracking_uid']
    assert new['mask_origin'] == 'manual' and r['mask_origin'] == 'imported'
    assert evaluation.metrics['count'] == 3 and evaluation.metrics['mean'] == pytest.approx(5/3)
    assert tuple(evaluation.offset) == (1,2,3) and evaluation.mask.shape == (2,2,4)
    assert e.mask.all() and e.metrics['count'] == 2
