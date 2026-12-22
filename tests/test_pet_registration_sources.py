"""Registration exchange must not silently attach a transform to a different acquisition."""
from dataclasses import dataclass
from types import SimpleNamespace as Record

import numpy as np
import pytest

from isotome_core.pet_fusion import load_registration_document, registration_document


@dataclass
class Geometry:
    shape: tuple = (2, 3, 4)


def pair(uid):
    volume = Record(series_uid=uid, geometry=Geometry(), fingerprint="local-cache-key",
                    modality_pixels=np.arange(24, dtype=np.float32).reshape(2, 3, 4),
                    source_pixels=None)
    series = Record(series_instance_uid=uid, instances=[
        Record(study_instance_uid="study", patient_name="PRIVATE-NAME", patient_id="PRIVATE-ID",
               patient_id_issuer="issuer", patient_id_scope=(("UniversalEntityID", ("ISO", "1.2.3")),),
               sop_instance_uid=uid + str(i), media_storage_sop_instance_uid="meta" + str(i),
               image_position_patient=(0., 0., float(i)), frame_index=None, path=f"/old/{i}")
        for i in range(2)])
    return volume, series


def document(ct, pet, *, legacy=False):
    matrix = np.eye(4)
    matrix[0, 3] = 4
    return registration_document(ct[0], pet[0], "ct-for", "pet-for", matrix, [2., 3., 4.],
                                 **({} if legacy else {"ct_series": ct[1], "pet_series": pet[1]}))


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("field", ["study_instance_uid", "patient_id", "patient_id_issuer", "patient_name",
                                   "patient_id_scope", "sop_instance_uid", "media_storage_sop_instance_uid",
                                   "frame_index", "image_position_patient", "pixels"])
def test_other_acquisition_with_matching_geometry_is_rejected(side, field):
    pairs = (pair("ct"), pair("pt"))
    expected = document(*pairs)
    volume, series = pairs[side]
    if field == "pixels":
        volume.modality_pixels[-1, -1, -1] += 1
    else:
        replacement = {"frame_index": 0, "patient_id_scope": (), "image_position_patient": (1., 0., 0.)}
        setattr(series.instances[-1], field, replacement.get(field, "other"))
    actual = document(*pairs)
    assert expected["version"] == 2 and "PRIVATE" not in str(actual)
    assert {k for k in expected if expected[k] != actual[k]} == {("ctSource", "petSource")[side]}
    with pytest.raises(ValueError):
        load_registration_document(actual, expected)


def test_sources_survive_move_byte_order_and_pet_display_unit():
    ct, pet = pair("ct"), pair("pt")
    pet[0].source_pixels = pet[0].modality_pixels.copy()
    first = document(ct, pet)
    for vol, series in (ct, pet):
        vol.fingerprint = "another-local-revision"
        for i, item in enumerate(series.instances):
            item.path = f"/relocated/{99-i}"
    # Reader traversal and encoded bytes are not permanent patient-space identities.
    ct[1].instances.reverse()
    ct[0].modality_pixels = np.asfortranarray(ct[0].modality_pixels, dtype=">f4")
    pet[0].modality_pixels *= 0.001
    assert first == document(ct, pet)
    matrix, pivot = load_registration_document(first, document(ct, pet))
    assert matrix[0, 3] == 4 and list(pivot) == [2, 3, 4]
    pet[0].source_pixels[1, 2, 3] = -1
    with pytest.raises(ValueError):
        load_registration_document(first, document(ct, pet))


def test_matching_legacy_transform_requires_explicit_selection_on_verified_pair():
    ct, pet = pair("ct"), pair("pt")
    expected, old = document(ct, pet), document(ct, pet, legacy=True)
    assert old["version"] == 1 and expected["version"] == 2
    with pytest.raises(ValueError):
        load_registration_document(old, expected)
    assert load_registration_document(old, expected, allow_legacy=True)[0][0, 3] == 4
    for invalid in (dict(old, version=True), dict(old, ctSeriesUID="other"),
                    dict(old, version=2), dict(old, ctSource="unknown"),
                    dict(expected, version=1), dict(expected, petSource=None)):
        with pytest.raises(ValueError):
            load_registration_document(invalid, expected, allow_legacy=True)
    with pytest.raises(ValueError):
        load_registration_document(expected, old)


def test_mixed_pair_arguments_are_rejected():
    ct, pet = pair("ct"), pair("pt")
    with pytest.raises(ValueError):
        registration_document(ct[0], pet[0], "ct", "pt", np.eye(4), [0., 0., 0.], pet_series=pet[1])
    with pytest.raises(ValueError):
        registration_document(ct[0], pet[0], "ct", "pt", np.eye(4), [0., 0., 0.],
                              ct_series=pet[1], pet_series=ct[1])
