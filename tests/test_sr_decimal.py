"""Validate the on-wire Decimal String and the unrounded SR number separately."""
import io
import math
import struct
import sys

import pytest
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from isotome_core.errors import IsotomeValueError
from isotome_core.sr import SrMeasurement, SrQuantity, build_measurement_sr_bytes


def _report(number, *, from_label=False):
    ref = Dataset()
    ref.SOPClassUID = CTImageStorage
    ref.SOPInstanceUID, ref.StudyInstanceUID, ref.SeriesInstanceUID = (generate_uid() for _ in range(3))
    ref.Rows = ref.Columns = 32
    measurement = SrMeasurement(
        measurement_id="measurement",
        tool_type="line",
        points=((0., 0.), (1., 1.)),
        label_lines=(f"Length {number!r} mm",) if from_label else ("Length 0.0 mm",),
        quantities=None if from_label else (SrQuantity(name="Length", value=number, unit="mm"),),
    )
    return build_measurement_sr_bytes([measurement], ref)


@pytest.mark.parametrize("from_label", [True, False], ids=["label", "quantity"])
@pytest.mark.parametrize("number", [
    0.0, -0.0, 1.25, -0.00012345678901234, 0.00001234567890123,
    123456789123.75, -1.2345678912345e-110, sys.float_info.max, -sys.float_info.max,
    math.nextafter(0., 1.),
])
def test_numeric_value_fits_the_dicom_field_and_preserves_the_double(number, from_label):
    raw = _report(number, from_label=from_label)
    document = dcmread(io.BytesIO(raw))
    assert document.file_meta.TransferSyntaxUID == ExplicitVRLittleEndian
    # Inspect the encoded (0040,A30A), including the even-byte pad.
    tag = struct.pack("<HH", 0x0040, 0xA30A) + b"DS"
    assert raw.count(tag) == 1
    at = raw.index(tag) + len(tag)
    length, = struct.unpack_from("<H", raw, at)
    assert 0 < length <= 16 and length % 2 == 0
    text = raw[at+2:at+2+length].decode("ascii")
    assert math.isfinite(float(text)) and math.isclose(float(text), number, rel_tol=5e-8)
    num, = [i for i in document.ContentSequence[0].ContentSequence if i.ValueType == "NUM"]
    saved, = num.MeasuredValueSequence
    assert float(saved.NumericValue) == float(text)
    assert struct.pack("<d", saved.FloatingPointValue) == struct.pack("<d", number)
    assert saved.MeasurementUnitsCodeSequence[0].CodeValue == "mm"


@pytest.mark.parametrize("number", [math.nan, math.inf, -math.inf])
def test_explicit_nonfinite_quantity_fails_instead_of_creating_invalid_ds(number):
    with pytest.raises(IsotomeValueError) as exc:
        _report(number)
    assert exc.value.code == "sr.invalidQuantity"


def test_overflow_in_legacy_display_text_does_not_create_a_number():
    doc = dcmread(io.BytesIO(_report("1e999", from_label=True)))
    assert not any(e.keyword == "NumericValue" for e in doc.iterall())
    assert any(e.keyword == "TextValue" and "1e999" in e.value for e in doc.iterall())
