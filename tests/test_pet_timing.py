from math import exp, log

import pytest
from pydicom.dataset import Dataset

from isotome_core.dicom_loader import DicomLoader
from isotome_core.pet_quantification import build_pet_quantification_context, whole_body_reference_key
from isotome_core.pet_timing import pet_scan_start_candidate


def pet():
    ds = Dataset()
    ds.Modality, ds.SeriesType, ds.Units = 'PT', ['STATIC', 'IMAGE'], 'BQML'
    ds.DecayCorrection, ds.CorrectedImage = 'START', ['ATTN', 'DECY']
    ds.PatientWeight, ds.RescaleSlope, ds.RescaleIntercept = 70, 1, 0
    ds.SeriesDate, ds.SeriesTime = '20260102', '021000'
    ds.AcquisitionDateTime, ds.TimezoneOffsetFromUTC = '20260102003000+0800', '+0800'
    item = Dataset()
    item.RadionuclideTotalDose, item.RadionuclideHalfLife = 350_000_000, 6586.2
    item.RadiopharmaceuticalStartTime = '235000'
    ds.RadiopharmaceuticalInformationSequence = [item]
    return ds


@pytest.mark.parametrize('creator,group,element', [('GEMS_PETD_01', 0x0009, 0x0D),
    ('SIEMENS MED PT', 0x0071, 0x22)])
def test_static_late_beds_use_consistent_private_start_and_local_midnight(creator, group, element):
    ds = pet()
    ds.private_block(group, 'OTHER', create=True).add_new(element, 'DT', '20260102000500')
    ds.private_block(group, creator, create=True).add_new(element, 'UN', b'20260102001000')
    expected = 70_000 / (350_000_000 * exp(-log(2) * 1200 / 6586.2))
    for acquisition in ('20260102003000+0800', '20260102004500+0800'):
        ds.AcquisitionDateTime = acquisition
        ref = whole_body_reference_key(ds)
        assert ref == pet_scan_start_candidate(ds) == '2026-01-01T16:10:00+00:00'
        for reference in (None, ref):
            mapping = build_pet_quantification_context(ds, series_reference=reference).mapping_for('SUVbw')
            assert mapping.scale == pytest.approx(expected)
            assert DicomLoader._suvbw_scale(ds, reference)[0] == pytest.approx(expected)
        assert build_pet_quantification_context(ds, series_reference='').mapping_for('SUVbw') is None


def test_conflicting_private_and_public_start_keep_only_activity():
    ds = pet()
    ds.DecayCorrectionDateTime = '20260102001000'
    ds.private_block(0x0009, 'GEMS_PETD_01', create=True).add_new(0x0D, 'DT', '20260102002000')
    assert whole_body_reference_key(ds) == ''
    ctx = build_pet_quantification_context(ds)
    assert ctx.mapping_for('SUVbw') is None
    assert ctx.mapping_for('kBqml').scale == .001


@pytest.mark.parametrize("case", [
    "two_injections", "partial_injection_date", "partial_injection_time", "partial_acquisition",
    "partial_series", "expired", "multi_dose", "multi_weight", "zero_after_decay",
])
def test_ambiguous_pet_information_cannot_produce_a_derived_suv(case):
    from copy import deepcopy

    from isotome_core.pet_quantification import resolve_decay_corrected_dose_bq

    ds = pet()
    item = ds.RadiopharmaceuticalInformationSequence[0]
    if case == "two_injections":
        other = deepcopy(item)
        other.RadionuclideTotalDose *= 2
        ds.RadiopharmaceuticalInformationSequence.append(other)
    elif case == "partial_injection_date":
        item.RadiopharmaceuticalStartDateTime = "20260102"
        del item.RadiopharmaceuticalStartTime
    elif case == "partial_injection_time":
        item.RadiopharmaceuticalStartTime = "23"
    elif case == "partial_acquisition":
        ds.AcquisitionDateTime = "20260102"
    elif case == "partial_series":
        # This is not evidence that the scan started at exactly midnight.
        ds.SeriesTime = "00"
    elif case == "expired":
        item.RadiopharmaceuticalStartDateTime = "20251217235000"
        del item.RadiopharmaceuticalStartTime
    elif case == "multi_dose":
        item.RadionuclideTotalDose = [350000000, 100000000]
    elif case == "multi_weight":
        ds.PatientWeight = [70, 80]
    elif case == "zero_after_decay":
        item.RadionuclideHalfLife = 0.001

    ctx = build_pet_quantification_context(ds)
    assert ctx.mapping_for("kBqml").scale == .001
    assert ctx.mapping_for("SUVbw") is None
    assert ctx.mapping_for("SUL") is None
    assert ctx.mapping_for("SUVbsa") is None
    if case == "two_injections":
        assert ctx.tracer_name is None
    scale, warning = DicomLoader._suvbw_scale(ds, None)
    assert scale is None and warning
    if case != "multi_weight":
        dose, reason = resolve_decay_corrected_dose_bq(ds)
        assert dose is None and reason


def test_explicit_pet_date_crosses_midnight_and_preserves_fractional_seconds():
    ds = pet()
    ds.AcquisitionDateTime = "20260102001000.975+0800"
    item = ds.RadiopharmaceuticalInformationSequence[0]
    item.RadiopharmaceuticalStartDateTime = "20260101155000.125+0000"
    expected = 70_000 / (350_000_000 * exp(-log(2) * 1200.85 / 6586.2))
    ctx = build_pet_quantification_context(ds)
    assert ctx.mapping_for("SUVbw").scale == pytest.approx(expected, rel=1e-12)
    assert DicomLoader._suvbw_scale(ds, None)[0] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("half_life", [10., 18.])
def test_finite_decayed_dose_must_not_overflow_the_display_domain(half_life):
    ds = pet()
    ds.BitsStored, ds.PixelRepresentation = 16, 0
    ds.PatientSize, ds.PatientSex = 1.8, "M"
    ds.RadiopharmaceuticalInformationSequence[0].RadionuclideHalfLife = half_life
    ctx = build_pet_quantification_context(ds)
    assert ctx.mapping_for("kBqml").scale == .001
    assert ctx.mapping_for("SUVbw") is None
    assert ctx.mapping_for("SUL") is None
    assert ctx.mapping_for("SUVbsa") is None
    scale, warning = DicomLoader._suvbw_scale(ds, None)
    assert scale is None and warning
