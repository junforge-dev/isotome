"""Independent synthetic source calibration, temporal ordering and exclusion cases."""
import numpy as np
import pytest
from pydicom import dcmread
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, EnhancedCTImageStorage, ExplicitVRLittleEndian, generate_uid

from isotome_core.ct import classic_ct_value_meta, ct_view_error
from isotome_core.dicom_loader import DicomLoader
from isotome_core.dicom_scanner import DicomFolderScanner
from isotome_core.volume_manager import VolumeManager, VolumeBuildError


def item(**attrs):
    d = Dataset()
    for key, value in attrs.items():
        setattr(d, key, value)
    return d


def image():
    d = item(Modality="CT", SOPClassUID=CTImageStorage, SOPInstanceUID=generate_uid(),
             Rows=2, Columns=3, SamplesPerPixel=1, PhotometricInterpretation="MONOCHROME2",
             BitsAllocated=16, BitsStored=16, HighBit=15, PixelRepresentation=1)
    d.file_meta = FileMetaDataset()
    d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    return d


def test_stored_bounds_padding_and_conflicting_functional_groups(tmp_path):
    d = image()
    d.SOPClassUID = EnhancedCTImageStorage
    d.NumberOfFrames = 1
    d.PixelPaddingValue = 2
    d.PixelData = np.array([0, 1, 2, 3, 4, 5], dtype="<i2").tobytes()
    transform = item(RescaleType="US", RescaleSlope=.1, RescaleIntercept=-1024)
    mapping = item(RealWorldValueFirstValueMapped=1, RealWorldValueLastValueMapped=4,
                   RealWorldValueSlope=2., RealWorldValueIntercept=0.,
                   MeasurementUnitsCodeSequence=[item(CodingSchemeDesignator="UCUM",
                                                      CodeValue="mg/mL", CodeMeaning="concentration")])
    d.SharedFunctionalGroupsSequence = [item(
        PixelMeasuresSequence=[item(PixelSpacing=[1, 1])],
        CTImageFrameTypeSequence=[item(FrameType=["DERIVED", "PRIMARY", "VOLUME", "NONE"],
                                       PixelPresentation="MONOCHROME")],
        PlaneOrientationSequence=[item(ImageOrientationPatient=[1, 0, 0, 0, 1, 0])],
        PixelValueTransformationSequence=[transform], RealWorldValueMappingSequence=[mapping])]
    frame = item(PlanePositionSequence=[item(ImagePositionPatient=[0, 0, 0])])
    d.PerFrameFunctionalGroupsSequence = [frame]
    path = tmp_path / "enhanced"
    d.save_as(path, enforce_file_format=True)
    loader = DicomLoader()
    header, pixels = loader.read_frame(path, 0)
    result = loader.load_dataset(header, None, False, modality_pixels=pixels)
    np.testing.assert_equal(result.modality_pixel, [[np.nan, 2, np.nan], [6, 8, np.nan]])
    assert result.pixel_value_meta.ct_unit_basis == "rwvm"
    assert loader.cache_bytes == pixels.nbytes + len(d.PixelData)
    frame.PixelValueTransformationSequence = [item(RescaleSlope=2)]
    d.save_as(path, enforce_file_format=True)
    with pytest.raises(ValueError):
        DicomLoader().read_frame(path, 0)


def make_cycle(root, *, same=False, count=3, unit="US", change=None):
    study, reference, series = generate_uid(), generate_uid(), generate_uid()
    for t in range(count):
        if not same:
            series = generate_uid()
        for z in (2, 0, 1):
            d = image()
            d.PatientID = "SYNTHETIC"
            d.SeriesInstanceUID, d.StudyInstanceUID, d.FrameOfReferenceUID = series, study, reference
            d.ImageType = ["DERIVED", "SECONDARY"]
            d.SeriesDescription = "Dynamic" if same else f"Dynamic phase {t}"
            if same:
                d.TemporalPositionIdentifier = t + 1
                d.NumberOfTemporalPositions = count
            d.ImagePositionPatient = [0, 0, z * 2]
            d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            d.InstanceNumber, d.PixelSpacing = z + 1, [.7, .8]
            d.SliceThickness, d.SpacingBetweenSlices = 2, 2
            d.RescaleSlope, d.RescaleIntercept, d.RescaleType = 2, -33, unit
            d.WindowCenter, d.WindowWidth = 31, 55
            d.PixelData = np.full((2, 3), t * 10 + z, dtype="<i2").tobytes()
            if change and change(d, t, z):
                continue
            d.save_as(root / f"{t}-{z}", enforce_file_format=True)
    return list(DicomFolderScanner().scan_files(sorted(root.iterdir()), folder=root,
                                                can_publish=lambda: False))[-1].series


@pytest.mark.parametrize("same,count,unit", [(True, 4, "US"), (False, 10, "US"), (False, 2, "HU")])
def test_temporal_domains_and_phase_pixels(tmp_path, same, count, unit):
    series = make_cycle(tmp_path, same=same, count=count, unit=unit)[0]
    assert series.supports_four_d and len(series.phases) == count
    assert not ct_view_error(series, "4d")
    assert bool(ct_view_error(series, "fusion")) == (unit != "HU")
    from isotome_core.pet_fusion import fusion_series_error
    if unit != "HU":
        assert fusion_series_error(series)
    manager = VolumeManager()
    for t, phase in enumerate(series.phases):
        v = manager.get_or_build(series, phase.phase_identifier)
        assert v.pixel_value_meta.unit == ("HU" if unit == "HU" else "a.u.")
        assert (v.default_window.center, v.default_window.width) == (31, 55)
        np.testing.assert_equal(v.modality_pixels[:, 0, 0], (10*t + np.arange(3))*2 - 33)


@pytest.mark.parametrize("problem", ["kernel", "unit", "count", "reference", "conflict",
                                      "gap", "slice", "acquisition", "irregular", "energy"])
def test_do_not_link_ambiguous_or_incomplete_cycles(tmp_path, problem):
    def change(d, t, z):
        if problem == "kernel" and t == 1:
            d.ConvolutionKernel = "BONE"
        if problem == "unit" and t == 1:
            d.RescaleType = "HU"
        if problem == "count":
            d.NumberOfTemporalPositions = 4
        if problem == "reference":
            del d.FrameOfReferenceUID
        if problem == "conflict":
            d.TemporalPositionIdentifier = 1
        if problem == "gap" and t == 2:
            d.SeriesDescription = "Dynamic phase 4"
        if problem == "acquisition":
            d.SeriesDescription, d.AcquisitionNumber = "Routine", t + 1
        if problem == "irregular" and z == 2:
            d.ImagePositionPatient = [0, 0, 7]
        if problem == "energy" and t == 0:
            d.KVP = 80
        return problem == "slice" and t == z == 1
    assert not any(s.phases for s in make_cycle(tmp_path, change=change))


def test_mixed_slices_and_missing_units(tmp_path):
    def change(d, t, z):
        if z == 0:
            d.RescaleType = "HU"
    s = make_cycle(tmp_path, count=1, change=change)[0]
    with pytest.raises(VolumeBuildError):
        VolumeManager().get_or_build(s)
    d = dcmread(s.first_file)
    del d.ImageType, d.RescaleType
    assert classic_ct_value_meta(d).ct_unit_basis == "missing"
    d.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    assert classic_ct_value_meta(d).ct_unit_basis == "standard"
    d.RescaleType = "US"
    assert classic_ct_value_meta(d).ct_unit_basis == "conflict"
