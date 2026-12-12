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
