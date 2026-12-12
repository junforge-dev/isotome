import numpy as np
import pytest
from pydicom.dataset import Dataset

from isotome_core.dicom_loader import DicomLoader
from isotome_core.pet_quantification import build_pet_quantification_context
from tests.test_pet_timing import pet


def mapping(**attributes):
    unit = Dataset()
    unit.CodingSchemeDesignator, unit.CodeValue, unit.CodeMeaning = "UCUM", "g/ml{SUVbw}", "SUVbw"
    item = Dataset()
    item.MeasurementUnitsCodeSequence = [unit]
    item.RealWorldValueFirstValueMapped, item.RealWorldValueLastValueMapped = 0, 2
    for name, value in attributes.items():
        setattr(item, name, value)
    return item


@pytest.mark.parametrize("attributes", [
    {"RealWorldValueLUTData": [0., 4., 15.]},
    {"RealWorldValueSlope": 2.},
    {"RealWorldValueIntercept": 0.},
])
def test_pet_rwvm_requires_an_explicit_linear_mapping(attributes):
    ds = Dataset()
    ds.Modality, ds.Units, ds.RescaleSlope, ds.RescaleIntercept = "PT", "CNTS", 1, 0
    ds.RealWorldValueMappingSequence = [mapping(**attributes)]
    ctx = build_pet_quantification_context(ds)
    assert ctx.mapping_for("SUVbw") is None
    assert ctx.mapping_for("source").scale == 1
    ds.RealWorldValueMappingSequence[0].RealWorldValueFirstValueMapped = 100
    ds.RealWorldValueMappingSequence[0].RealWorldValueLastValueMapped = 102
    ds.RealWorldValueMappingSequence.append(mapping(RealWorldValueSlope=.5, RealWorldValueIntercept=.25))
    ctx = build_pet_quantification_context(ds, stored_range=(0, 2))
    assert (ctx.mapping_for("SUVbw").scale, ctx.mapping_for("SUVbw").offset) == (.5, .25)


@pytest.mark.parametrize("flags", [["DECY"], ["ATTN"], ["NODECY", "NOATTN"]])
def test_computed_suv_requires_both_declared_image_corrections(flags):
    ds = pet()
    ds.Modality = "PT"
    ds.DecayCorrection = "ADMIN"
    ds.CorrectedImage = flags
    ctx = build_pet_quantification_context(ds)
    assert ctx.mapping_for("SUVbw") is None
    assert ctx.mapping_for("kBqml").scale == .001
    values, meta, _ = DicomLoader.to_display_values(ds, np.array([[1250.]], dtype=np.float32))
    assert meta.unit != "SUVbw"
    assert not any(o.unit == "SUVbw" and o.available for o in meta.unit_options)


def test_series_units_require_an_affine_common_to_every_source_frame():
    from isotome_core.pet_quantification import shared_pet_quantification_context

    ds = pet()
    ds.DecayCorrection = "ADMIN"
    primary = build_pet_quantification_context(ds)
    ds.PatientWeight *= 2
    secondary = build_pet_quantification_context(ds)
    consensus = shared_pet_quantification_context(primary, [primary, secondary])
    assert not consensus.option_for("SUVbw").available and consensus.mapping_for("SUVbw") is None
    assert consensus.mapping_for("kBqml").scale == .001
    assert shared_pet_quantification_context(primary, [primary, primary]) == primary
    ds.Units = "CNTS"
    mixed = shared_pet_quantification_context(primary, [build_pet_quantification_context(ds)])
    assert mixed.source_units == "MIXED" and not mixed.quantitative
    assert set(mixed.mappings) == {"source"}


@pytest.mark.parametrize(("code", "factor"), [
    ("Bq/ml", .001), ("kBq/ml", 1.), ("MBq/ml", 1000.), ("mBq/ml", .000001),
    ("mg/ml", None), ("Bq/ml2", None),
])
def test_rwvm_matches_complete_units_and_preserves_ucum_prefix_case(code, factor):
    ds = Dataset()
    ds.Units, ds.RescaleSlope, ds.RescaleIntercept = "CNTS", 2, 4
    item = mapping(RealWorldValueSlope=6., RealWorldValueIntercept=10.)
    units = item.MeasurementUnitsCodeSequence[0]
    units.CodeValue, units.CodeMeaning = code, code
    ds.RealWorldValueMappingSequence = [item]
    ctx = build_pet_quantification_context(ds, stored_range=(0, 2))
    assert ctx.mapping_for("SUVbw") is None
    converted = ctx.mapping_for("kBqml")
    if factor is None:
        assert converted is None
    else:
        # Stored 1 -> cached 6 -> physical 16 in the named units.
        assert 6 * converted.scale + converted.offset == pytest.approx(16 * factor)


@pytest.mark.parametrize(("intervals", "expected"), [
    ([(0, 3, 2.), (4, 7, 3.)], None),       # Both slopes affect stored pixels.
    ([(1, 7, 2.)], None),                     # Stored zero is outside the only item.
    ([(0, 2, 2.), (4, 7, 2.)], None),         # Missing stored value 3.
    ([(0, 4, 2.), (3, 7, 3.)], None),         # Contradictory overlapping items.
    ([(0, 3, 2.), (4, 7, 2.)], 2.),          # Complete, algebraically identical pieces.
])
def test_pet_rwvm_must_cover_stored_domain_with_one_affine(intervals, expected):
    ds = Dataset()
    ds.Units, ds.BitsStored, ds.PixelRepresentation = "CNTS", 3, 0
    ds.RescaleSlope, ds.RescaleIntercept = 1, 0
    items = []
    for first, last, slope in intervals:
        item = mapping(RealWorldValueSlope=slope, RealWorldValueIntercept=1.)
        item.RealWorldValueFirstValueMapped, item.RealWorldValueLastValueMapped = first, last
        items.append(item)
    ds.RealWorldValueMappingSequence = items
    result = build_pet_quantification_context(ds).mapping_for("SUVbw")
    if expected is None:
        assert result is None
    else:
        assert (result.scale, result.offset) == (expected, 1.)


def test_invalid_pet_dimensions_are_reported_without_interrupting_series_registration():
    ds = pet()
    ds.NumberOfTimeSlots = 0
    assert build_pet_quantification_context(ds).support_status == "unsupported"
