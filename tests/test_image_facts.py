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


def test_photo_scan_skips_absent_optional_tags_without_losing_risk_or_aspect(monkeypatch):
    ds = still(uid.VLEndoscopicImageStorage, "ES")
    ds.SamplesPerPixel, ds.PhotometricInterpretation, ds.PlanarConfiguration = 3, "RGB", 0
    ds.PixelData *= 3
    ds.BurnedInAnnotation, ds.PixelAspectRatio = " YES", [2, 1]
    absent = {"PresentationIntentType", "ImageLaterality", "Laterality", "ImageType", "ViewPosition",
              "PixelSpacing", "ImagerPixelSpacing", "NominalScannedPixelSpacing", "SequenceOfUltrasoundRegions"}
    misses = []
    original = Dataset.__getattr__

    def probe(obj, key):
        if obj is ds and key in absent:
            misses.append(key)
        return original(obj, key)

    monkeypatch.setattr(Dataset, "__getattr__", probe)
    facts = image_facts(ds)
    assert facts.burned_in == "YES" and facts.pixel_aspect == 2
    assert not facts.reason and not facts.calibrated and not facts.recognizable
    assert not misses


@pytest.mark.parametrize("keyword", ["BurnedInAnnotation", "RecognizableVisualFeatures"])
@pytest.mark.parametrize("value", [" YES", ["NO", " YES"], "\x00YES", ["YES\x00", "NO"]])
def test_pixel_risk_blocks_reidentifiable_export_after_dicom_round_trip(tmp_path, keyword, value):
    from pydicom import dcmread
    from isotome_core.dicom_anonymizer import Anonymizer, check_pixel_identity

    ds = still(uid.SecondaryCaptureImageStorage, "OT")
    setattr(ds, keyword, value)
    path = tmp_path / "source"
    ds.save_as(path, enforce_file_format=True)
    header = dcmread(path, stop_before_pixels=True)
    facts = image_facts(header)
    assert (facts.burned_in == "YES" if keyword == "BurnedInAnnotation" else facts.recognizable)
    with pytest.raises(ValueError):
        check_pixel_identity(header)
    full = dcmread(path)
    with pytest.raises(ValueError):
        Anonymizer().apply(full)
    assert "PatientIdentityRemoved" not in full


def test_malformed_negative_declaration_is_not_explicit_clearance():
    from isotome_core.image_facts import pixel_identity_flag

    ds = Dataset()
    ds.BurnedInAnnotation = "\x00NO"
    assert pixel_identity_flag(ds, "BurnedInAnnotation") == ""


@pytest.mark.parametrize("group,bits,position,overlay", [
    (0x6000, 16, 15, None), (0x6002, None, 14, None), (0x601E, 1, 15, b"ab"),
    (0x6000, 1, None, b"ab"), (0x6000, 1, [0, 15], b"ab"),
    (0x6002, 1, 0, None), (0x601E, 1, 0, b""),
])
def test_pixel_overlay_markers_block_incomplete_or_conflicting_headers(tmp_path, group, bits, position, overlay):
    from pydicom import dcmread
    from isotome_core.dicom_anonymizer import Anonymizer, check_pixel_identity
    from isotome_core.errors import error_code

    ds = still(uid.SecondaryCaptureImageStorage, "OT")
    ds.Rows, ds.Columns = 8, 8
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 12, 11
    flags = np.unpackbits(np.frombuffer(b"TESTONLY", dtype=np.uint8))
    ds.PixelData = (flags.astype("<u2") << (position if type(position) is int else 15)).tobytes()
    if bits is not None:
        ds.add_new((group, 0x0100), "US", bits)
    ds.add_new((group, 0x0102), "US", position)
    if overlay is not None:
        ds.add_new((group, 0x3000), "OW", overlay)
    path = tmp_path / "source"
    ds.save_as(path, enforce_file_format=True)
    for header_only in (True, False):
        actual = dcmread(path, stop_before_pixels=header_only)
        with pytest.raises(ValueError) as error:
            if header_only:
                check_pixel_identity(actual)
            else:
                Anonymizer().apply(actual)
        assert error_code(error.value) == "text.0157"
        assert "PatientIdentityRemoved" not in actual


@pytest.mark.parametrize("element,vr,value", [
    (0x0010, "US", 64), (0x0011, "US", 128), (0x0040, "CS", "G"),
    (0x0050, "SS", [1, 1]), (0x0051, "US", 1), (0x0015, "IS", 1),
    (0x0012, "US", 1), (0x0052, "US", 1), (0x0200, "US", 0x7FE0),
])
def test_overlay_plane_needs_data_in_its_own_group_even_without_bit_tags(element, vr, value):
    from isotome_core.dicom_anonymizer import check_pixel_identity
    from isotome_core.errors import error_code

    ds = still(uid.SecondaryCaptureImageStorage, "OT")
    ds.add_new((0x6000, 0x3000), "OW", b"ab")
    ds.add_new((0x6002, element), vr, value)
    with pytest.raises(ValueError) as error:
        check_pixel_identity(ds)
    assert error_code(error.value) == "text.0157"


def test_separate_overlay_is_removed_without_altering_the_image():
    from isotome_core.dicom_anonymizer import Anonymizer

    ds = still(uid.SecondaryCaptureImageStorage, "OT")
    raw = ds.PixelData
    ds.add_new((0x601E, 0x0010), "US", 8)
    ds.add_new((0x601E, 0x0011), "US", 8)
    ds.add_new((0x601E, 0x0040), "CS", "G")
    ds.add_new((0x601E, 0x0050), "SS", [1, 1])
    ds.add_new((0x601E, 0x0100), "US", 1)
    ds.add_new((0x601E, 0x0102), "US", 0)
    ds.add_new((0x601E, 0x3000), "OW", b"TESTONLY")
    clean = Anonymizer().apply(ds)
    assert all(tag.group != 0x601E for tag in clean.keys())
    assert clean.PatientIdentityRemoved == "YES" and clean.PixelData == raw


@pytest.mark.parametrize("device", ["XA", "RF"])
def test_ct_storage_from_projection_device_is_view_only(tmp_path, device):
    ds = still(uid.CTImageStorage, device)
    ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    ds.RescaleType, ds.RescaleSlope, ds.RescaleIntercept = "HU", 1, -1024
    ds.WindowCenter, ds.WindowWidth = -900, 120
    ds.PixelSpacing = [.4, .2]
    path = tmp_path / "source.dcm"
    ds.save_as(path, enforce_file_format=True)
    frame, = _read_frames(path)
    assert frame.image_facts and frame.image_facts.kind == "CT"
    assert not frame.image_facts.reason and not frame.image_facts.calibrated
    assert frame.modality == device and not frame.ct_hu_pixels and not frame.ct_hu_supported
    header, pixels = DicomLoader().read_frame(path, expected_instance=frame)
    assert header.Modality == device and header.RescaleType == "HU" and pixels[0, 0] == -1024
    values, meta, _ = DicomLoader.to_display_values(header, pixels)
    assert meta.unit == "a.u." and meta.quantification == "display"
    np.testing.assert_array_equal(values, pixels)


def test_rf_equipment_can_produce_xa_image_with_xa_frame_identity(tmp_path):
    ds, expected = clip(uid.XRayAngiographicImageStorage, "RF")
    ds.MaskSubtractionSequence = [Dataset()]
    ds.MaskSubtractionSequence[0].MaskOperation = "AVG_SUB"
    path = tmp_path / "source.dcm"
    ds.save_as(path, enforce_file_format=True)
    frames = _read_frames(path)
    assert [i.frame_index for i in frames] == [0, 1, 2]
    facts = frames[0].image_facts
    assert not facts.reason and facts.kind == "XA" and facts.modality == "RF"
    assert facts.has_mask_operation
    _, pixels = DicomLoader().read_frame(path, 2, expected_instance=frames[2])
    np.testing.assert_array_equal(pixels, expected[2])


def test_us_regions_never_authorize_lengths_over_the_whole_image():
    ds = still(uid.UltrasoundImageStorage, "US")
    ds.PixelSpacing = [1, 2]
    assert not image_facts(ds).ultrasound_regions
    ds.SequenceOfUltrasoundRegions = [Dataset()]
    facts = image_facts(ds)
    assert facts.ultrasound_regions and not facts.calibrated
    assert facts.pixel_aspect == .5


@pytest.mark.parametrize("pi,samples,planar", [
    ("RGB", 1, None), ("YBR_FULL", 1, None), ("HSV", 1, None),
    ("PALETTE COLOR", 3, 0), ("RGB", 3, None), ("RGB", 3, 2),
    ("", 1, None), ("MONOCHROME2", 3, 0),
])
def test_still_rejects_inconsistent_color_before_treating_data_as_gray(tmp_path, pi, samples, planar):
    ds = still(uid.UltrasoundImageStorage, "US")
    ds.PhotometricInterpretation, ds.SamplesPerPixel = pi, samples
    if planar is not None:
        ds.PlanarConfiguration = planar
    ds.PixelData *= samples
    path = tmp_path / "inconsistent"
    ds.save_as(path, enforce_file_format=True)
    frame, = _read_frames(path)
    assert frame.image_facts.reason in ("viewer.frameLayoutUnsupported", "viewer.colorEncodingUnsupported")
    with pytest.raises(ValueError):
        DicomLoader().read_frame(path)
    with pytest.raises(ValueError):
        DicomLoader.to_modality_pixels(ds)
    with pytest.raises(ValueError):
        DicomLoader().load_dataset(ds, None, False, modality_pixels=np.zeros((64, 128)))


@pytest.mark.parametrize("sop,modality,multi", [
    (uid.VLPhotographicImageStorage, "XC", False),
    (uid.VLEndoscopicImageStorage, "ES", False),
    (uid.SecondaryCaptureImageStorage, "OT", False),
    (uid.UltrasoundImageStorage, "US", False),
    (uid.UltrasoundMultiFrameImageStorage, "US", True),
    (uid.MultiFrameTrueColorSecondaryCaptureImageStorage, "OT", True),
])
@pytest.mark.parametrize("pi", ["RGB", "YBR_FULL"])
def test_signed_color_components_must_not_clip_to_black(tmp_path, sop, modality, multi, pi):
    from isotome_core.color_image import color_pixels

    ds, values = clip(sop, modality, rgb=True)
    values[0, 0, 0] = (255, 130, 0)
    if not multi:
        del ds.NumberOfFrames, ds.FrameIncrementPointer, ds.FrameTime
    ds.PixelData = (values if multi else values[0]).tobytes()
    ds.PhotometricInterpretation, ds.PixelRepresentation = pi, 1
    path = tmp_path / "signed"
    ds.save_as(path, enforce_file_format=True)
    frames = _read_frames(path)
    assert len(frames) == 1 and frames[0].frame_index is None
    assert frames[0].image_facts.reason in ("viewer.frameLayoutUnsupported", "viewer.colorEncodingUnsupported")
    with pytest.raises(ValueError):
        DicomLoader().read_frame(path, 0 if multi else None)
    with pytest.raises(ValueError):
        color_pixels(values[0].view(np.int8), ds)


def test_signed_palette_indices_still_address_unsigned_colors():
    ds = still(uid.SecondaryCaptureImageStorage, "OT")
    ds.PhotometricInterpretation, ds.PixelRepresentation = "PALETTE COLOR", 1
    ds.PixelData = bytes([255, 0]) * (ds.Rows * ds.Columns // 2)
    for channel, values in [("Red", [255, 0]), ("Green", [130, 255]), ("Blue", [0, 255])]:
        setattr(ds, channel + "PaletteColorLookupTableDescriptor", [2, -1, 8])
        setattr(ds, channel + "PaletteColorLookupTableData", bytes(values))
    result = DicomLoader().load_dataset(ds, None, False)
    np.testing.assert_array_equal(result.image[0, :2], [[255, 130, 0], [0, 255, 255]])


def acquisition(sop=uid.XRayAngiographicImageStorage, modality="XA"):
    ds, _ = clip(sop, modality)
    ds.ImageType = ["ORIGINAL", "PRIMARY", "SINGLE PLANE"]
    ds.PositionerMotion = "STATIC"
    ds.PositionerPrimaryAngle, ds.PositionerSecondaryAngle = -20, 5
    return ds


@pytest.mark.parametrize("operations,expected", [
    ([], False), (["NONE"], False), (["AVG_SUB"], True), (["TID", "NONE"], True),
    (["REV_TID"], True), (["VENDOR"], True), ([""], True),
])
def test_projection_mask_and_derived_are_independent(operations, expected):
    ds = acquisition()
    for op in operations:
        if "MaskSubtractionSequence" not in ds:
            ds.MaskSubtractionSequence = []
        item = Dataset()
        item.MaskOperation = op
        ds.MaskSubtractionSequence.append(item)
    facts = image_facts(ds)
    assert facts.has_mask_operation is expected and not facts.derived
    ds.ImageType = ["DERIVED", "SECONDARY", "SINGLE PLANE"]
    facts = image_facts(ds)
    assert facts.has_mask_operation is expected and facts.derived
    assert not facts.reason and not facts.calibrated
    ds.RecommendedViewingMode = "SUB"
    assert image_facts(ds).subtraction_requested


def test_xa_declared_static_and_dynamic_angles():
    ds = acquisition()
    assert image_facts(ds).positioner.at(2) == (-20., 5., None)
    ds.PositionerMotion = "DYNAMIC"
    ds.PositionerPrimaryAngleIncrement = [0, 3, 10]
    ds.PositionerSecondaryAngleIncrement = -3
    positioner = image_facts(ds).positioner
    assert positioner.at(1) == (-17., 2., None)
    assert positioner.at(2) == (-10., -1., None)
    assert positioner.estimated(2)
    assert positioner.at(-1) == positioner.at(3) == (None, None, None)
    ds.PositionerPrimaryAngle = ds.PositionerSecondaryAngle = 0
    ds.PositionerPrimaryAngleIncrement = [45, 50, 52]
    ds.PositionerSecondaryAngleIncrement = [2, 3, -2]
    pos = image_facts(ds).positioner
    assert pos.at(0) == (45., 2., None) and pos.at(2) == (52., -2., None)
    assert not pos.estimated(2)


@pytest.mark.parametrize("motion,increment", [("DYNAMIC", None), ("DYNAMIC", [0, 2]),
                                               ("", None), ("DYNAMIC", [0, float("nan"), 3])])
def test_incomplete_motion_does_not_project_first_angle_across_frames(motion, increment):
    ds = acquisition()
    ds.PositionerMotion = motion
    ds.PositionerPrimaryAngleIncrement = increment
    pos = image_facts(ds).positioner
    assert pos.at(0) == (-20., 5., None)
    assert pos.at(1) == (None, None, None)
    ds.PositionerPrimaryAngle, ds.PositionerSecondaryAngle = 190, -100
    assert image_facts(ds).positioner.at(0) == (None, None, None)


def test_rf_preserves_equipment_angle_without_patient_projection():
    ds = acquisition(uid.XRayRadiofluoroscopicImageStorage, "RF")
    ds.ColumnAngulation = -12.5
    assert image_facts(ds).positioner.at(1) == (None, None, -12.5)


@pytest.mark.parametrize("sop,modality", [(uid.EnhancedXAImageStorage, "XA"), (uid.EnhancedXRFImageStorage, "RF")])
def test_enhanced_and_motion_video_do_not_fall_through_to_classic(sop, modality):
    ds = acquisition(sop, modality)
    assert image_facts(ds).reason == "basic.enhancedProjection"
    ds = acquisition()
    ds.file_meta.TransferSyntaxUID = uid.MPEGTransferSyntaxes[0]
    assert image_facts(ds).reason == "basic.video"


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
    from isotome_core.ct import ct_has_hu_pixels
    assert not ct_has_hu_pixels(ds)  # SR validation also re-reads the original header.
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
