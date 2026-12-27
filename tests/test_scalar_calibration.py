"""Fallback grayscale paths must not inherit calibration from another plane."""
import numpy as np
import pytest
from pydicom.uid import NuclearMedicineImageStorage

from isotome_core.dicom_loader import DicomLoader, source_voi
from isotome_core.volume_manager import VolumeBuildError, VolumeManager
from tests.test_ct_domains import image, item, make_cycle


def scalar_stack(root, modality, change):
    def prepare(d, _, z):
        if modality:
            d.Modality = modality
        else:
            del d.Modality
        if modality == "NM":
            d.SOPClassUID = NuclearMedicineImageStorage
        change(d, z)

    series, = make_cycle(root, count=1, unit="HU", change=prepare)
    return series


@pytest.mark.parametrize("modality", ["", "OT", "CBCT"])
@pytest.mark.parametrize("plane, unit", [(0, "Bq/ml"), (1, ""), (1, "Bq/ml"), (2, "mGy")])
def test_generic_units_do_not_follow_the_first_slice(tmp_path, modality, plane, unit):
    def change(d, z):
        if z == plane:
            if unit:
                d.RescaleType = unit
            else:
                del d.RescaleType

    series = scalar_stack(tmp_path, modality, change)
    loader = DicomLoader()
    d, pixels = loader.read_frame(tmp_path / f"0-{plane}", 0)
    assert loader.to_display_values(d, pixels)[1].unit == unit
    with pytest.raises(VolumeBuildError, match="pixel.mixedUnits"):
        VolumeManager.plan_reconstruction(series)
    with pytest.raises(VolumeBuildError, match="pixel.mixedUnits"):
        VolumeManager().get_or_build(series)


def test_distinct_native_units_without_rescale_type(tmp_path):
    def change(d, z):
        del d.RescaleType
        d.Units = "CNTS" if z == 1 else "BQML"

    series = scalar_stack(tmp_path, "NM", change)
    with pytest.raises(VolumeBuildError, match="pixel.mixedUnits"):
        VolumeManager.plan_reconstruction(series)
    with pytest.raises(VolumeBuildError, match="pixel.mixedUnits"):
        VolumeManager().get_or_build(series)


@pytest.mark.parametrize("defect", ["slope", "intercept", "missing", "zero", "nan"])
def test_unknown_calibration_keeps_stored_pixels_out_of_quantitative_volumes(tmp_path, defect):
    def change(d, z):
        if z != 1:
            return
        if defect in {"slope", "missing"}:
            del d.RescaleSlope
        if defect in {"intercept", "missing"}:
            del d.RescaleIntercept
        if defect in {"zero", "nan"}:
            d.RescaleSlope = 0 if defect == "zero" else float("nan")

    series = scalar_stack(tmp_path, "CBCT", change)
    loader = DicomLoader()
    d, raw = loader.read_frame(tmp_path / "0-1", 0)
    pixels, meta, _ = loader.to_display_values(d, raw)
    np.testing.assert_array_equal(pixels, np.ones((2, 3)))
    assert meta.unit == "a.u." and meta.quantification == "unavailable"
    assert str(meta.warning) == "pixel.invalidRescale"
    assert source_voi(d)[0] is None
    with pytest.raises(VolumeBuildError, match="pixel.invalidRescale"):
        VolumeManager.plan_reconstruction(series)
    with pytest.raises(VolumeBuildError, match="pixel.invalidRescale"):
        VolumeManager().get_or_build(series)


def test_valid_slope_may_vary_slice_by_slice(tmp_path):
    def change(d, z):
        d.RescaleSlope = z + 1
        d.RescaleIntercept = 20 + z

    volume = VolumeManager().get_or_build(scalar_stack(tmp_path, "CBCT", change))
    assert volume.pixel_value_meta.unit == "HU"
    np.testing.assert_array_equal(volume.modality_pixels[:, 0, 0], [20., 23., 28.])


@pytest.mark.parametrize("unit", ["", "US", "UNSPECIFIED"])
def test_unscaled_stored_series_remains_displayable(tmp_path, unit):
    def change(d, z):
        del d.RescaleSlope, d.RescaleIntercept
        d.RescaleType = unit

    volume = VolumeManager().get_or_build(scalar_stack(tmp_path, "OT", change))
    assert volume.pixel_value_meta.unit in ("", "a.u.")
    np.testing.assert_array_equal(volume.modality_pixels[:, 0, 0], [0., 1., 2.])


def test_generic_lut_units_follow_the_applied_transform():
    d = image()
    d.Modality = "OT"
    d.RescaleType = "HU"
    d.ModalityLUTSequence = [item(ModalityLUTType="OD", LUTDescriptor=[3, 0, 16], LUTData=[41, 43, 45])]
    raw = np.array([[0, 1, 2]], dtype=np.int16)
    converted = DicomLoader.rescale_pixels(raw, d)
    pixels, meta, _ = DicomLoader.to_display_values(d, converted)
    np.testing.assert_array_equal(pixels, [[41., 43., 45.]])
    assert meta.unit == "OD"


def test_generic_overflow_cannot_become_an_undeclared_padding_sample():
    d = image()
    d.Modality = "OT"
    d.RescaleSlope, d.RescaleIntercept = "1e38", "0"
    with pytest.raises(ValueError, match="pixel.invalidSamples"):
        DicomLoader.rescale_pixels(np.array([0, 10], dtype=np.int16), d)


@pytest.mark.parametrize("modality", ["CBCT", "MR"])
def test_signed_modality_lut_clamps_without_wrapping_before_the_index(tmp_path, modality):
    from pydicom.uid import MRImageStorage

    def change(d, z):
        if modality == "MR":
            d.SOPClassUID = MRImageStorage
        del d.RescaleSlope, d.RescaleIntercept, d.RescaleType
        d.Rows, d.Columns = 1, 7
        d.PixelData = np.array([-32768, -32767, -32766, -32765, 0, 32766, 32767], "<i2").tobytes()
        d.ModalityLUTSequence = [item(
            ModalityLUTType="OD", LUTDescriptor=[3, -32768, 16],
            LUTData=np.array([10, 20, 30], "<u2").tobytes(),
        )]

    series = scalar_stack(tmp_path, modality, change)
    loader = DicomLoader()
    dataset, plane = loader.read_frame(tmp_path / "0-1", 0)
    pixels, meta, _ = loader.to_display_values(dataset, plane)
    expected = [[10., 20., 30., 30., 30., 30., 30.]]
    np.testing.assert_array_equal(pixels, expected)
    assert meta.unit == "OD"
    volume = VolumeManager().get_or_build(series)
    assert volume.pixel_value_meta.unit == "OD"
    np.testing.assert_array_equal(volume.modality_pixels, np.repeat([expected], 3, axis=0))


@pytest.mark.parametrize("native", [True, False])
def test_mr_does_not_combine_mixed_output_units_even_when_no_rescale_type(tmp_path, native):
    from pydicom.uid import MRImageStorage

    def change(d, z):
        d.SOPClassUID = MRImageStorage
        if native:
            del d.RescaleType
            d.Units = "CNTS" if z == 1 else "BQML"
        else:
            d.RescaleType = "ms" if z == 1 else "ADC"

    series = scalar_stack(tmp_path, "MR", change)
    with pytest.raises(VolumeBuildError, match="mr.mixedUnits"):
        VolumeManager.plan_reconstruction(series)


@pytest.mark.parametrize("slope", [0, float("nan")])
def test_broken_transform_does_not_hide_native_grayscale_pixels(slope):
    from pydicom import uid
    from tests.test_projection_display import projection

    for sop, modality in ((uid.SecondaryCaptureImageStorage, "CT"), (uid.XRayAngiographicImageStorage, "XA"),
                          (uid.XRayRadiofluoroscopicImageStorage, "RF"), (uid.CTImageStorage, "CBCT")):
        d = projection()
        d.SOPClassUID, d.Modality = sop, modality
        d.RescaleSlope, d.RescaleIntercept = slope, 12
        d.WindowCenter, d.WindowWidth = 8192, 3
        result = DicomLoader().load_dataset(d, None, False)
        np.testing.assert_array_equal(result.modality_pixel[0], [0., 1365., 2730., 4095.])
        assert result.pixel_value_meta.unit == "a.u."
        np.testing.assert_array_equal(result.image[0], [0, 85, 170, 255])


@pytest.mark.parametrize("different", [False, True])
def test_generic_phases_are_jointly_eligible_only_with_consistent_units(tmp_path, different):
    def change(d, t, z):
        d.Modality = "CBCT"
        d.RescaleSlope = t + 1
        d.RescaleType = "mGy" if different and t == 1 else "HU"

    records = make_cycle(tmp_path, change=change)
    assert len(records) == 3 and all(len(s.phases) == 3 for s in records)
    for series in records:
        assert series.supports_four_d is not different
        # Giving up 4D must not discard valid volumes for each independent phase.
        assert VolumeManager().get_or_build(series).modality_pixels.shape == (3, 2, 3)


def test_unreconstructable_ct_planes_keep_distinct_display_domains(tmp_path):
    def change(d, _, z):
        # Two declared calibration domains plus a broken version of the
        # first must be distinguishable even when all fail the CT volume test.
        d.RescaleType = "mg/mL" if z == 1 else "Bq/ml"
        if z == 2:
            del d.RescaleSlope

    series, = make_cycle(tmp_path, change=change, count=1)
    domains = {i.instance_number: i.fallback_calibration for i in series.instances}
    assert len(set(domains.values())) == 3
    assert domains[1].unit == "Bq/ml" and domains[1].valid
    assert domains[2].unit == "mg/mL" and domains[2].valid
    assert not domains[3].valid
    assert not any(i.ct_hu_pixels for i in series.instances)
