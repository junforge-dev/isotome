"""Position-indexed SC planes are presentation images, never time points."""
import numpy as np
import pytest
from pydicom import uid
from pydicom.dataset import Dataset

from isotome_core.dicom_loader import DicomLoader
from isotome_core.dicom_scanner import _read_frames
from isotome_core.image_facts import image_facts
from tests.test_ordinary_multiframe import clip


def item(**attrs):
    ds = Dataset()
    for key, value in attrs.items():
        setattr(ds, key, value)
    return ds


def color_capture():
    ds, pixels = clip(uid.MultiFrameTrueColorSecondaryCaptureImageStorage, "XC", rgb=True)
    # Position vectors can run opposite to z. Neither is a sort or time key.
    ds.FrameIncrementPointer = 0x00182005
    ds.SliceLocationVector = [-1, 0, 1]
    ds.SharedFunctionalGroupsSequence = [item(
        PlaneOrientationSequence=[item(ImageOrientationPatient=[1, 0, 0, 0, 1, 0])],
        PixelMeasuresSequence=[item(PixelSpacing=[.4, .2], SliceThickness=1)])]
    ds.PerFrameFunctionalGroupsSequence = [item(
        PlanePositionSequence=[item(ImagePositionPatient=[0, 0, 2 - i])]) for i in range(3)]
    return ds, pixels


def test_true_color_sc_retains_file_order_and_shared_aspect_without_a_clock(tmp_path):
    ds, expected = color_capture()
    path = tmp_path / "colors"
    ds.save_as(path, enforce_file_format=True)
    frames = _read_frames(path)
    assert [f.frame_index for f in frames] == [0, 1, 2]
    facts = frames[0].image_facts
    assert (facts.kind, facts.modality, facts.pixel_aspect, facts.calibrated) == ("SC", "XC", 2, False)
    assert not facts.planar_rgb_capture
    assert frames[0].cine_timing.reason == "spatial_frames"
    assert not frames[0].cine_timing.times_ms
    loader = DicomLoader(maximum_cache_frames=2)
    for index in (2, 0, 1, 2):
        header, data = loader.read_frame(path, index, expected_instance=frames[index])
        assert header._voxplane_frame_index == index and "PixelData" not in header
        np.testing.assert_array_equal(data, expected[index])
        rendered = loader.load_dataset(header, None, False, modality_pixels=data)
        np.testing.assert_array_equal(rendered.image, expected[index])
        assert rendered.modality_pixel is None and loader.cache_bytes <= 2 * data.nbytes


@pytest.mark.parametrize("syntax", [uid.ExplicitVRLittleEndian, uid.ImplicitVRLittleEndian])
def test_native_planar_rgb_returned_by_archive_keeps_channels_and_position(tmp_path, syntax):
    ds, expected = color_capture()
    # Some archives return a separate R, G and B plane per frame after RLE
    # decompression. Keep the RGB oracle independent of the DICOM reader.
    expected = expected.copy()
    expected[:, 4:29, 12:55] = (255, 31, 103)
    expected[1, 12:51, 26:92] = (0, 201, 254)
    ds.file_meta.TransferSyntaxUID = syntax
    ds.PlanarConfiguration = 1
    ds.PixelData = expected.transpose(0, 3, 1, 2).tobytes()
    path = tmp_path / "archive.dcm"
    ds.save_as(path, enforce_file_format=True)
    frames = _read_frames(path)
    assert [f.frame_index for f in frames] == [0, 1, 2]
    loader = DicomLoader(maximum_cache_frames=1)
    for n in (2, 0, 1, 2):
        frame = frames[n]
        facts = frame.image_facts
        assert facts.planar_rgb_capture and not facts.reason
        assert facts.pixel_aspect == 2 and not facts.calibrated
        assert frame.cine_timing.reason == "spatial_frames"
        header, pixels = loader.read_frame(path, n, expected_instance=frame)
        np.testing.assert_array_equal(pixels, expected[n])
        assert header.PlanarConfiguration == 1 and header.file_meta.TransferSyntaxUID == syntax
        result = loader.load_dataset(header, None, False, modality_pixels=pixels)
        np.testing.assert_array_equal(result.image, expected[n])
        assert result.modality_pixel is None and loader.cache_bytes <= pixels.nbytes


@pytest.mark.parametrize("syntax", [None, uid.RLELossless, uid.JPEGBaseline8Bit,
                                    uid.ExplicitVRBigEndian, uid.DeflatedExplicitVRLittleEndian])
def test_planar_capture_exception_requires_verified_native_syntax(syntax):
    ds, _ = color_capture()
    ds.PlanarConfiguration = 1
    if syntax is None:
        del ds.file_meta.TransferSyntaxUID
    else:
        ds.file_meta.TransferSyntaxUID = syntax
    facts = image_facts(ds)
    assert facts.reason and not facts.planar_rgb_capture


@pytest.mark.parametrize("problem", [
    "pointer", "locations", "missing", "nonfinite", "positions", "position", "orientation", "spacing",
    "signed", "planes", "missing-planes", "bit-depth", "gray", "frame-lut", "shared-scale", "voi", "window",
])
def test_ambiguous_true_color_sc_groups_stay_tag_only(tmp_path, problem):
    ds, _ = color_capture()
    shared = ds.SharedFunctionalGroupsSequence[0]
    last = ds.PerFrameFunctionalGroupsSequence[-1]
    if problem == "pointer":
        ds.FrameIncrementPointer = 0x00181063
    elif problem == "locations":
        ds.SliceLocationVector = [0, 1]
    elif problem == "missing":
        del ds.SliceLocationVector
    elif problem == "nonfinite":
        ds.SliceLocationVector = [0, 1, float("nan")]
    elif problem == "positions":
        del ds.PerFrameFunctionalGroupsSequence[-1]
    elif problem == "position":
        del last.PlanePositionSequence[0].ImagePositionPatient
    elif problem == "orientation":
        del shared.PlaneOrientationSequence
    elif problem == "spacing":
        ds.PixelSpacing = [1, 1]
    elif problem == "signed":
        ds.PixelRepresentation = 1
    elif problem == "planes":
        ds.PlanarConfiguration = 2
    elif problem == "missing-planes":
        del ds.PlanarConfiguration
    elif problem == "bit-depth":
        ds.BitsStored, ds.HighBit = 6, 5
    elif problem == "gray":
        ds.PhotometricInterpretation = "MONOCHROME2"
    elif problem == "frame-lut":
        last.FrameVOILUTSequence = [item(WindowCenter=20, WindowWidth=100)]
    elif problem == "shared-scale":
        shared.PixelValueTransformationSequence = [item(RescaleSlope=1, RescaleIntercept=0, RescaleType="US")]
    elif problem == "voi":
        ds.VOILUTSequence = [item()]
    elif problem == "window":
        ds.WindowCenter, ds.WindowWidth = 50, 150
    path = tmp_path / "conflict"
    ds.save_as(path, enforce_file_format=True)
    frame, = _read_frames(path)
    assert frame.image_facts.reason and frame.frame_index is None
    with pytest.raises(ValueError):
        DicomLoader().read_frame(path, 2)


def capture(bits=8):
    sop = (uid.MultiFrameGrayscaleByteSecondaryCaptureImageStorage if bits == 8 else
           uid.MultiFrameGrayscaleWordSecondaryCaptureImageStorage)
    ds, pixels = clip(sop, "US", bits)
    ds.FrameIncrementPointer = 0x52009230
    ds.VolumetricProperties = "VOLUME"
    ds.RescaleSlope, ds.RescaleIntercept, ds.RescaleType = 1, 0, "US"
    ds.PresentationLUTShape = "IDENTITY"
    ds.SharedFunctionalGroupsSequence = [item(
        PlaneOrientationSequence=[item(ImageOrientationPatient=[1, 0, 0, 0, 1, 0])],
        PixelMeasuresSequence=[item(PixelSpacing=[.4, .2], SliceThickness=2)],
        PixelValueTransformationSequence=[item(RescaleSlope=1, RescaleIntercept=0, RescaleType="US")],
        UnassignedSharedConvertedAttributesSequence=[item()])]
    ds.PerFrameFunctionalGroupsSequence = [item(
        FrameContentSequence=[item(StackID="1", InStackPositionNumber=i + 1, DimensionIndexValues=[1, i + 1])],
        PlanePositionSequence=[item(ImagePositionPatient=[0, 0, 2 * (2-i)])],
        UnassignedPerFrameConvertedAttributesSequence=[item()]) for i in range(3)]
    return ds, pixels


@pytest.mark.parametrize("bits", [8, 16])
def test_capture_accepts_shared_geometry_without_assigning_a_time_or_patient_scale(tmp_path, bits):
    ds, expected = capture(bits)
    path = tmp_path / "planes.dcm"
    ds.save_as(path, enforce_file_format=True)
    frames = _read_frames(path)
    assert [frame.frame_index for frame in frames] == [0, 1, 2]
    facts = frames[0].image_facts
    assert facts.kind == "SC" and facts.pixel_aspect == 2 and not facts.calibrated
    assert not frames[0].cine_timing.times_ms and not frames[0].cine_timing.source
    assert frames[0].cine_timing.reason == "spatial_frames"
    reader = DicomLoader()
    for n in (2, 0, 1):
        header, data = reader.read_frame(path, n, expected_instance=frames[n])
        assert header._voxplane_frame_index == n and "PixelData" not in header
        np.testing.assert_array_equal(data, expected[n])
        assert DicomLoader.to_display_values(header, data)[1].unit == "a.u."


@pytest.mark.parametrize("defect", ["short", "missing", "unknown", "spacing", "shared-voi",
                                    "slope", "frame-voi", "frame-scale", "duplicate", "non-sc", "sign",
                                    "misplaced-voi", "missing-reference"])
def test_unreviewed_groups_or_conflicting_pixel_transforms_stay_tag_only(tmp_path, defect):
    ds, _ = capture()
    shared = ds.SharedFunctionalGroupsSequence[0]
    last = ds.PerFrameFunctionalGroupsSequence[-1]
    if defect == "short":
        ds.PerFrameFunctionalGroupsSequence.pop()
    if defect == "missing":
        del ds.PerFrameFunctionalGroupsSequence
    if defect == "unknown":
        last.UnassignedPerFrameConvertedAttributesSequence[0].WindowWidth = 200
    if defect == "spacing":
        shared.PixelMeasuresSequence[0].PixelSpacing = [1, 0]
    if defect == "shared-voi":
        shared.FrameVOILUTSequence = [item(WindowCenter=20, WindowWidth=120)]
    if defect == "slope":
        shared.PixelValueTransformationSequence[0].RescaleSlope = 2
    if defect == "misplaced-voi":
        shared.PixelValueTransformationSequence[0].WindowWidth = 50
    if defect == "missing-reference":
        del shared.PixelValueTransformationSequence[0].RescaleIntercept
    if defect == "frame-voi":
        last.FrameVOILUTSequence = [item(WindowCenter=20, WindowWidth=120)]
    if defect == "frame-scale":
        last.PixelValueTransformationSequence = [item(RescaleSlope=3, RescaleIntercept=-5)]
    if defect == "duplicate":
        ds.SharedFunctionalGroupsSequence.append(shared)
    if defect == "non-sc":
        ds.SOPClassUID = uid.UltrasoundMultiFrameImageStorage
    if defect == "sign":
        ds.PixelRepresentation = 1
    assert image_facts(ds).reason
    path = tmp_path / "bad"
    ds.save_as(path, enforce_file_format=True)
    frame, = _read_frames(path)
    assert frame.image_facts.reason and frame.frame_index is None
    with pytest.raises(ValueError):
        DicomLoader().read_frame(path, 2)


@pytest.mark.parametrize("count,indices,spatial", [
    (None, None, False), (2, None, False), (3, None, True),
    (None, [1, 2], False), (None, [3, 2, 1], True),
])
def test_slice_pointer_requires_matching_spatial_evidence(count, indices, spatial):
    from isotome_core.cine_timing import cine_timing
    ds, _ = clip()
    ds.FrameIncrementPointer = 0x00540080
    if count:
        ds.NumberOfSlices = count
    if indices:
        ds.SliceVector = indices
    timing = cine_timing(ds, 3)
    assert not timing.times_ms
    assert (timing.reason == "spatial_frames") == spatial
