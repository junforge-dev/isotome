"""Classify the source object, even if originating modality tags claim CT/MR/PET."""
import numpy as np
import pytest
from pydicom import uid
from pydicom.dataset import Dataset

from isotome_core.dicom_loader import DicomLoader
from isotome_core.dicom_scanner import DicomFolderScanner, _read_frames
from isotome_core.image_facts import image_facts
from isotome_core.volume_manager import VolumeBuildError, VolumeManager
from tests.test_ordinary_multiframe import clip


def still(sop, modality):
    ds, pixels = clip(sop, modality)
    del ds.NumberOfFrames, ds.FrameIncrementPointer, ds.FrameTime
    ds.PixelData = pixels[0].tobytes()
    return ds


def test_us_regions_never_authorize_lengths_over_the_whole_image():
    ds = still(uid.UltrasoundImageStorage, "US")
    ds.PixelSpacing = [1, 2]
    assert not image_facts(ds).ultrasound_regions
    ds.SequenceOfUltrasoundRegions = [Dataset()]
    facts = image_facts(ds)
    assert facts.ultrasound_regions and not facts.calibrated
    assert facts.pixel_aspect == .5


@pytest.mark.parametrize("sop,modality,kind", [
    (uid.ComputedRadiographyImageStorage, "CR", "CR"),
    (uid.DigitalXRayImageStorageForPresentation, "DX", "DX"),
    (uid.SecondaryCaptureImageStorage, "CT", "SC"),
    (uid.VLEndoscopicImageStorage, "ES", "ES"),
    (uid.VLPhotographicImageStorage, "XC", "XC"),
    (uid.UltrasoundImageStorage, "US", "US"),
])
def test_header_only_classification_preserves_tags(sop, modality, kind):
    ds = still(sop, modality)
    del ds.PixelData
    facts = image_facts(ds)
    assert facts.kind == kind and facts.modality == modality
    assert not facts.reason and facts.sop_class_uid == sop and facts.frame_count == 1
    assert ds.Modality == modality and facts.burned_in == ""
    assert not facts.recognizable
    ds.RecognizableVisualFeatures = "YES"
    assert image_facts(ds).recognizable
    assert image_facts(still(uid.CTImageStorage, "CT")) is None


@pytest.mark.parametrize("sop,modality,intent,reason", [
    (uid.DigitalXRayImageStorageForProcessing, "DX", "FOR PROCESSING", "basic.processing"),
    (uid.DigitalXRayImageStorageForProcessing, "DX", "FOR PRESENTATION", "basic.intentConflict"),
    (uid.DigitalXRayImageStorageForPresentation, "DX", "FOR PROCESSING", "basic.intentConflict"),
    (uid.ComputedRadiographyImageStorage, "CT", "", "basic.modalityConflict"),
    (uid.VideoEndoscopicImageStorage, "ES", "", "basic.video"),
    (uid.VideoPhotographicImageStorage, "XC", "", "basic.video"),
])
def test_tag_only_reasons_and_no_render(tmp_path, sop, modality, intent, reason):
    ds = still(sop, modality)
    ds.PresentationIntentType = intent
    ds.save_as(tmp_path / "tag-only", enforce_file_format=True)
    assert image_facts(ds).reason == reason
    assert _read_frames(tmp_path / "tag-only")[0].image_facts.reason == reason
    with pytest.raises(ValueError):
        DicomLoader().read_frame(tmp_path / "tag-only")
    with pytest.raises(ValueError):
        DicomLoader().load_dataset(ds, None, False)


@pytest.mark.parametrize("modality", ["CT", "MR", "PT"])
def test_secondary_capture_cannot_be_promoted_by_modality_or_rescale(tmp_path, modality):
    ds = still(uid.SecondaryCaptureImageStorage, modality)
    ds.RescaleSlope, ds.RescaleIntercept, ds.RescaleType = 2, -64, "HU"
    ds.BurnedInAnnotation = "YES"
    ds.PixelSpacing = [1, 1]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    for n in range(3):
        ds.ImagePositionPatient = [0, 0, n]
        ds.SOPInstanceUID = uid.generate_uid()
        ds.save_as(tmp_path / str(n), enforce_file_format=True)
    series, = list(DicomFolderScanner().scan(tmp_path))[-1].series
    first = series.instances[0]
    assert first.modality == modality and first.image_facts.burned_in == "YES"
    assert not first.ct_hu_pixels and not first.ct_hu_supported and not series.supports_four_d
    with pytest.raises(VolumeBuildError):
        VolumeManager().get_or_build(series)
    loader = DicomLoader()
    header, pixels = loader.read_frame(first.path)
    result = loader.load_dataset(header, None, False, modality_pixels=pixels)
    assert header.Modality == modality and result.pixel_value_meta.unit == "a.u."
    assert result.pixel_value_meta.quantification == "display"
    assert not result.pixel_value_meta.unit_options
    np.testing.assert_array_equal(pixels, ds.pixel_array.astype(float) * 2 - 64)


def test_nonstandard_layout_is_not_an_ordinary_clip(tmp_path):
    ds, _ = clip()
    ds.NumberOfFrames = 0
    assert image_facts(ds).reason == "viewer.frameLayoutUnsupported"
    ds.NumberOfFrames = 3
    ds.PerFrameFunctionalGroupsSequence = [Dataset()] * 3
    assert image_facts(ds).reason == "viewer.frameLayoutUnsupported"
    del ds.PerFrameFunctionalGroupsSequence
    ds.file_meta.TransferSyntaxUID = uid.MPEG2MPML
    assert image_facts(ds).reason == "basic.video"
    ds.file_meta.TransferSyntaxUID = uid.ExplicitVRLittleEndian
    ds.save_as(tmp_path / "us", enforce_file_format=True)
    instances = _read_frames(tmp_path / "us")
    assert len(instances) == 3 and instances[0].image_facts is instances[2].image_facts
