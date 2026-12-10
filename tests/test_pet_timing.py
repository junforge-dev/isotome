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
