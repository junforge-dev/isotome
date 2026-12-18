"""Position-indexed grayscale SC planes are presentation images, never time points."""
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
