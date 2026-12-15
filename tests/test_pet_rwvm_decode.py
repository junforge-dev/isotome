from copy import deepcopy

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, PositronEmissionTomographyImageStorage, generate_uid

from isotome_core.dicom_loader import DicomLoader
from isotome_core.dicom_scanner import DicomFolderScanner
from isotome_core.volume_manager import VolumeManager


def pet_counts(study, series, reference, index, mapping_intercept):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, reference
    ds.SOPClassUID, ds.SOPInstanceUID = PositronEmissionTomographyImageStorage, generate_uid()
    ds.Modality, ds.SeriesType, ds.Units = "PT", ["STATIC", "IMAGE"], "CNTS"
    ds.ImagePositionPatient = [0, 0, index]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = [1, 1]
    ds.Rows = ds.Columns = 2
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit, ds.PixelRepresentation = 15, 0
    ds.RescaleSlope, ds.RescaleIntercept = 2, 4
    ds.WindowCenter, ds.WindowWidth = 4, 8
    ds.PixelData = np.array([[65535, 0], [1, 2]], dtype="<u2").tobytes()
    ds.add_new((0x0028, 0x0120), "US", 65535)

    code = Dataset()
    code.CodingSchemeDesignator, code.CodeValue, code.CodeMeaning = "UCUM", "Bq/ml", "Bq/ml"
    mapping = Dataset()
    mapping.MeasurementUnitsCodeSequence = [code]
    mapping.add_new((0x0040, 0x9216), "US", 0)
    mapping.add_new((0x0040, 0x9211), "US", 2)
    mapping.RealWorldValueSlope, mapping.RealWorldValueIntercept = 6., mapping_intercept
    ds.RealWorldValueMappingSequence = [mapping]
    return ds


def test_pet_real_world_values_use_stored_domain_and_preserve_padding(tmp_path):
    ds = pet_counts(generate_uid(), generate_uid(), generate_uid(), 0, 10.)
    path = tmp_path / "pet.dcm"
    ds.save_as(path, enforce_file_format=True)
    loader = DicomLoader()
    header, modality_pixels = loader.read_frame(path)
    eager = loader.load_dataset(ds, None, False)
    lazy = loader.load_dataset(header, None, False, modality_pixels=modality_pixels)
    assert eager.pixel_value_meta == lazy.pixel_value_meta
    assert lazy.pixel_value_meta.unit == "kBq/ml"
    assert lazy.window.width == pytest.approx(.022)
    np.testing.assert_allclose(lazy.modality_pixel, [[np.nan, .010], [.016, .022]], rtol=1e-6)
    np.testing.assert_array_equal(lazy.modality_pixel, eager.modality_pixel)
    source = loader.load_dataset(header, None, False, preferred_unit="source", modality_pixels=modality_pixels)
    assert source.pixel_value_meta.unit == "counts"
    np.testing.assert_array_equal(source.modality_pixel, [[np.nan, 4], [6, 8]])
    assert lazy.source_pixels is modality_pixels and source.source_pixels is modality_pixels
    np.testing.assert_array_equal(eager.source_pixels, source.modality_pixel)


def test_pet_real_world_values_use_the_actual_modality_rescale():
    ds = pet_counts(generate_uid(), generate_uid(), generate_uid(), 0, 10.)
    del ds.RescaleIntercept
    # Without both rescale attributes, pydicom leaves stored values unchanged.
    result = DicomLoader().load_dataset(ds, None, False)
    np.testing.assert_allclose(result.modality_pixel, [[np.nan, .010], [.016, .022]], rtol=1e-6)


@pytest.mark.parametrize("suv_first", [False, True])
def test_pet_real_world_units_independently_cover_the_stored_domain(suv_first):
    ds = pet_counts(generate_uid(), generate_uid(), generate_uid(), 0, 10.)
    ds.DecayCorrection, ds.CorrectedImage, ds.PatientWeight = "ADMIN", ["ATTN", "DECY"], 70
    drug = Dataset()
    drug.RadionuclideTotalDose = 70_000_000
    ds.RadiopharmaceuticalInformationSequence = [drug]
    activity = ds.RealWorldValueMappingSequence[0]
    suv = deepcopy(activity)
    code = suv.MeasurementUnitsCodeSequence[0]
    code.CodeValue, code.CodeMeaning = "g/ml{SUVbw}", "SUVbw"
    suv.RealWorldValueSlope, suv.RealWorldValueIntercept = 3., 1.
    ds.RealWorldValueMappingSequence = [suv, activity] if suv_first else [activity, suv]

    loader = DicomLoader()
    default_unit = loader.load_dataset(ds, None, False)
    activity_unit = loader.load_dataset(ds, None, False, preferred_unit="kbqml")
    assert default_unit.pixel_value_meta.unit == "SUVbw"
    assert default_unit.modality_pixel[1, 0] == pytest.approx(4.)
    assert activity_unit.pixel_value_meta.unit == "kBq/ml"
    assert activity_unit.modality_pixel[1, 0] == pytest.approx(.016)


@pytest.mark.parametrize("units,selected_unit,expected", [("BQML", "suvbw", 4.), ("GML", "kbqml", .016)])
@pytest.mark.parametrize("missing_frame", [None, 0, 1])
def test_native_pet_and_explicit_real_world_units_can_coexist(tmp_path, units, selected_unit, expected, missing_frame):
    study, series, reference = generate_uid(), generate_uid(), generate_uid()
    for index in range(2):
        ds = pet_counts(study, series, reference, index, 10.)
        ds.Units = units
        if units == "BQML":
            item = ds.RealWorldValueMappingSequence[0]
            code = item.MeasurementUnitsCodeSequence[0]
            code.CodeValue, code.CodeMeaning = "g/ml{SUVbw}", "SUVbw"
            item.RealWorldValueSlope, item.RealWorldValueIntercept = 3., 1.
        else:
            ds.SUVType = "BW"
        if index == missing_frame:
            del ds.RealWorldValueMappingSequence
        ds.save_as(tmp_path / f"pet-{index}.dcm", enforce_file_format=True)

    loader = DicomLoader()
    mapped_index = 1 if missing_frame == 0 else 0
    header, pixels = loader.read_frame(tmp_path / f"pet-{mapped_index}.dcm")
    selected = loader.load_dataset(header, None, False, selected_unit, pixels)
    assert selected.pixel_value_meta.unit_id == selected_unit
    assert selected.modality_pixel[1, 0] == pytest.approx(expected)
    stack = list(DicomFolderScanner().scan(tmp_path))[-1].series[0]
    volume = VolumeManager().get_or_build(stack)
    source_id = "source" if units == "BQML" else "suv-bw"
    source = volume.in_unit(source_id)
    assert source.pixel_value_meta.unit_id == source_id
    assert source.pixel_value_meta.quantification == "native" or source.pixel_value_meta.warning
    if units == "GML":
        assert source.pixel_value_meta.quantification == "native"
        assert source.pixel_value_meta.suv_type == "BW"
    np.testing.assert_array_equal(source.modality_pixels[:, 1, 0], [6., 6.])
    if missing_frame is None:
        converted = source.in_unit(selected_unit)
        np.testing.assert_allclose(converted.modality_pixels[:, 1, 0], [expected, expected], rtol=1e-6)
        assert np.isnan(converted.modality_pixels[:, 0, 0]).all()
    else:
        assert volume.pixel_value_meta.unit_id == source_id
        with pytest.raises(ValueError):
            volume.in_unit(selected_unit)


def test_native_bqml_derived_suv_uses_explicit_activity_mapping():
    ds = pet_counts(generate_uid(), generate_uid(), generate_uid(), 0, 10.)
    ds.Units, ds.DecayCorrection, ds.CorrectedImage, ds.PatientWeight = "BQML", "ADMIN", ["ATTN", "DECY"], 70
    drug = Dataset()
    drug.RadionuclideTotalDose = 70_000_000
    ds.RadiopharmaceuticalInformationSequence = [drug]
    result = DicomLoader().load_dataset(ds, None, False, "suvbw")
    assert result.pixel_value_meta.unit == "SUVbw"
    assert result.modality_pixel[1, 0] == pytest.approx(.016)


def _set_direct_suv_mapping(ds, slope, intercept):
    item = ds.RealWorldValueMappingSequence[0]
    code = item.MeasurementUnitsCodeSequence[0]
    code.CodeValue, code.CodeMeaning = "g/ml{SUVbw}", "SUVbw"
    item.RealWorldValueSlope, item.RealWorldValueIntercept = slope, intercept


def test_missing_first_bqml_mapping_does_not_match_identity_placeholder(tmp_path):
    study, series, reference = generate_uid(), generate_uid(), generate_uid()
    for index in range(2):
        ds = pet_counts(study, series, reference, index, 10.)
        ds.Units = "BQML"
        if index == 0:
            del ds.RealWorldValueMappingSequence
        else:
            _set_direct_suv_mapping(ds, 2., 4.)
        ds.save_as(tmp_path / f"pet-{index}.dcm", enforce_file_format=True)
    stack = list(DicomFolderScanner().scan(tmp_path))[-1].series[0]
    volume = VolumeManager().get_or_build(stack)
    assert volume.pixel_value_meta.unit == "Bq/ml"
    with pytest.raises(ValueError):
        volume.in_unit("suvbw")


def test_explicit_suvbw_coexists_with_native_body_surface_area_suv(tmp_path):
    study, series, reference = generate_uid(), generate_uid(), generate_uid()
    for index in range(2):
        ds = pet_counts(study, series, reference, index, 10.)
        ds.Units, ds.SUVType = "GML", "BSA"
        _set_direct_suv_mapping(ds, 3., 1.)
        ds.save_as(tmp_path / f"pet-{index}.dcm", enforce_file_format=True)
    source = DicomLoader().load_dataset(ds, None, False)
    mapped = DicomLoader().load_dataset(ds, None, False, "suvbw")
    assert source.pixel_value_meta.unit_id == "suv-bsa"
    assert source.pixel_value_meta.suv_type == "BSA"
    assert mapped.pixel_value_meta.unit_id == "suvbw"
    assert mapped.modality_pixel[1, 0] == pytest.approx(4.)
    stack = list(DicomFolderScanner().scan(tmp_path))[-1].series[0]
    volume = VolumeManager().get_or_build(stack)
    assert volume.pixel_value_meta.unit_id == "suv-bsa"
    np.testing.assert_allclose(volume.in_unit("suvbw").modality_pixels[:, 1, 0], [4., 4.], rtol=1e-6)


@pytest.mark.parametrize("last_intercept", [10., 11.])
def test_pet_real_world_volume_offers_only_globally_calibrated_units(tmp_path, last_intercept):
    study, series, reference = generate_uid(), generate_uid(), generate_uid()
    for index, intercept in enumerate((10., last_intercept)):
        ds = pet_counts(study, series, reference, index, intercept)
        ds.save_as(tmp_path / f"pet-{index}.dcm", enforce_file_format=True)
    stack = list(DicomFolderScanner().scan(tmp_path))[-1].series[0]
    volume = VolumeManager().get_or_build(stack)
    if last_intercept == 10.:
        assert volume.pixel_value_meta.unit == "kBq/ml"
        assert volume.default_window.width == pytest.approx(.022)
        np.testing.assert_allclose(volume.modality_pixels[:, 1, 0], [.016, .016], rtol=1e-6)
        source = volume.in_unit("source")
        assert source.default_window.width == pytest.approx(8.)
        assert source.pixel_value_meta.unit == "counts"
        np.testing.assert_array_equal(source.modality_pixels[:, 1, 0], [6., 6.])
        np.testing.assert_allclose(source.in_unit("kbqml").modality_pixels, volume.modality_pixels)
    else:
        assert volume.pixel_value_meta.unit == "counts"
        assert volume.pixel_value_meta.warning
        with pytest.raises(ValueError):
            volume.in_unit("kbqml")
    assert np.isnan(volume.modality_pixels[:, 0, 0]).all()
