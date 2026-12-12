"""Versioned grayscale wire examples consumed independently of a GUI."""
from copy import deepcopy
import json
from pathlib import Path

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from isotome_core.model.dicom_types import VoiLut
from isotome_core.mr import automatic_mr_window


CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"
GOLDEN = json.loads((CONTRACTS / "geometry_and_quant_v1.json").read_text(encoding="utf-8"))
SCHEMA = json.loads((CONTRACTS / "slice_v1.schema.json").read_text(encoding="utf-8"))
FRAME = GOLDEN["slice_voi_lut_case"]["header"]


def test_mr_auto_window_golden():
    case = GOLDEN["mr_auto_window_case"]
    for size in case["square_sizes"]:
        row = np.resize(case["alternating_columns"], size)
        raster = row + np.arange(size)[:, None] % case["row_offset_period"]
        for pixels in (raster, raster.T):
            window = automatic_mr_window(pixels)
            assert {"ww": window.width, "wl": window.center} == case["expected_window"]


def test_stack_voi_lut_contract():
    Draft202012Validator.check_schema(SCHEMA)
    validator = Draft202012Validator(SCHEMA)
    validator.validate(FRAME)
    case = GOLDEN["slice_voi_lut_case"]
    table = FRAME["metadata"]["voiLut"]
    lut = VoiLut(table["first"], bytes(table["values"]))
    values = np.array(case["modality_values"], dtype="<f4")
    np.testing.assert_array_equal(lut.apply(values), case["expected_gray"])
    np.testing.assert_array_equal(lut.apply(values, inverted=True), case["expected_monochrome1"])
    for function in ("LINEAR", "LINEAR_EXACT", "SIGMOID"):
        validator.validate(dict(FRAME, metadata={"windowFunction": function}))


@pytest.mark.parametrize("field,invalid", [
    (("metadata", "voiLut"), None), (("metadata", "windowFunction"), "LINEAR"),
    (("metadata", "windowFunction"), None), (("metadata", "viewType"), "MPR"),
    (("metadata", "voiLut", "first"), -32769), (("metadata", "voiLut", "first"), 65536),
    (("metadata", "voiLut", "values"), []), (("metadata", "voiLut", "values"), [-1]),
    (("metadata", "voiLut", "values"), [256]), (("metadata", "voiLut", "values"), [1.5]),
    (("layers", 0, "channels"), 3), (("layers", 0, "unit"), "source"),
    (("layers", 0, "key"), "pet"), (("layers", 0, "dtype"), "uint8"),
])
def test_lut_contract_rejects_bad_frame(field, invalid):
    frame = deepcopy(FRAME)
    item = frame
    for part in field[:-1]:
        item = item[part]
    if invalid is None:
        del item[field[-1]]
    else:
        item[field[-1]] = invalid
    assert not Draft202012Validator(SCHEMA).is_valid(frame)


def test_full_word_lut_limit():
    frame = deepcopy(FRAME)
    values = frame["metadata"]["voiLut"]["values"] = [0] * 65536
    validator = Draft202012Validator(SCHEMA)
    validator.validate(frame)
    values.append(0)
    assert not validator.is_valid(frame)
