"""Synthetic identifiers, malformed headers and study-wide pseudonyms."""
import pydicom
import pytest

from isotome_core.deidentify import deidentify_dataset
from isotome_core.dicom_anonymizer import Anonymizer
from isotome_core.dicom_results import PlanarResult, source_headers, write_results
from isotome_core.errors import IsotomeValueError
from isotome_core.model import ImagePoint
from isotome_core.model.measure import LengthMeasurement
from isotome_core.patient_identity import patient_id_scope
from isotome_core.series_import import SeriesImportIndex, merge_import_snapshot
from tests.test_scan_recovery import damage
from tests.test_source_integrity import scan, write_ct


def stamp(path, z, site="2.25.81", **kwargs):
    ds = pydicom.dcmread(write_ct(path, z, **kwargs))
    if site:
        q = pydicom.Dataset()
        q.UniversalEntityID, q.UniversalEntityIDType = site, "ISO"
        q.IdentifierTypeCode = "TEST_CODE_001"
        ds.IssuerOfPatientIDQualifiersSequence = [q]
    ds.save_as(path, enforce_file_format=True)
    return ds


@pytest.mark.parametrize("incremental", [False, True])
def test_missing_authority_cannot_bridge_two_sites(tmp_path, incremental):
    paths = [tmp_path / str(z) for z in range(3)]
    for z, site in enumerate((None, "2.25.81", "2.25.82")):
        stamp(paths[z], z, site)
    partial, = scan(paths[:2]).series
    assert partial.patient_id_scope is None
    assert "2.25.81" not in repr(partial)
    with pytest.raises(IsotomeValueError, match="import.conflictingSeries"):
        if incremental:
            merge_import_snapshot(scan(paths[2:]), {partial.series_instance_uid: partial})
        else:
            scan(paths[::-1])


@pytest.mark.parametrize("invalid", ["issuer", "code", "universal", "identifier"])
def test_invalid_qualifier_vr_or_multiplicity_cannot_be_an_automatic_match(tmp_path, invalid):
    ds = stamp(tmp_path / "src", 0)
    row = ds.IssuerOfPatientIDQualifiersSequence[0]
    if invalid == "issuer":
        ds.add_new(0x00100024, "LO", "x")
    elif invalid == "code":
        row.add_new(0x00400039, "LO", "x")
    elif invalid == "universal":
        row.UniversalEntityID = ["2.25.1", "2.25.2"]
    else:
        row.IdentifierTypeCode = ["MR", "PI"]
    assert patient_id_scope(ds) is None
    with pytest.raises(IsotomeValueError, match="import.conflictingSeries"):
        Anonymizer().apply(ds)


@pytest.mark.parametrize("kind", ["TEXT", "RFID", "BARCODE"])
def test_unspecified_id_type_is_neither_a_match_nor_a_conflict(tmp_path, kind):
    files = [tmp_path / str(z) for z in range(3)]
    first = stamp(files[0], 0)
    for z in (1, 2):
        image = stamp(files[z], z)
        image.TypeOfPatientID = kind
        image.save_as(files[z], enforce_file_format=True)
    series, = scan(files).series
    assert series.patient_id_scope is None
    assert patient_id_scope(first) != patient_id_scope(image)
    assert patient_id_scope(image) == scan(files[1:]).series[0].patient_id_scope
    image.TypeOfPatientID = "RFID" if kind != "RFID" else "TEXT"
    image.save_as(files[2], enforce_file_format=True)
    with pytest.raises(IsotomeValueError, match="import.conflictingSeries"):
        scan(files)


@pytest.mark.parametrize("variation", ["other", "later", "same"])
@pytest.mark.parametrize("issuer", ["", "SITE"])
def test_names_can_veto_automatic_grouping_even_if_local_numbers_match(tmp_path, variation, issuer):
    files = []
    mapper = Anonymizer()
    aliases = []
    for phase in range(1, 4):
        for z in range(2):
            files.append(tmp_path / f"{phase}-{z}")
            ds = stamp(files[-1], z, None, issuer=issuer, study="2.25.41",
                       series=f"2.25.{15 + phase}", description=f"CT Phase {phase}")
            other = phase == 2 and (variation == "other" or (variation == "later" and z == 1))
            ds.PatientName = "Example^B" if other else "Example^A"
            ds.save_as(files[-1], enforce_file_format=True)
            if phase == 2:
                # Same local ID in independent studies. A different name must
                # not be hidden behind a single anonymous identifier.
                ds.StudyInstanceUID = f"2.25.{60+z}"
                aliases.append(mapper.apply(ds).PatientID)
    assert (aliases[0] == aliases[1]) == (bool(issuer) and variation != "later")
    rows = scan(files).series
    assert [s.phase_count for s in rows] == [3 if variation == "same" else 0] * 3
    assert sum(s.patient_id_scope is None for s in rows) == int(variation == "later")


@pytest.mark.parametrize("missing", [None, 0, 1])
@pytest.mark.parametrize("other", [False, True])
def test_incomplete_or_mixed_authority_never_forms_a_4d_cycle(tmp_path, missing, other):
    paths = []
    for phase in (1, 2, 3):
        for z in range(2):
            site = "2.25.82" if other and phase == 2 else "2.25.81"
            paths.append(tmp_path / f"{phase}-{z}")
            stamp(paths[-1], z, None if missing == z else site,
                  series=f"2.25.{15+phase}", description=f"CT Phase {phase}")
    assert [s.phase_count for s in scan(paths).series] == [0 if other or missing is not None else 3] * 3


@pytest.mark.parametrize("study, frame, expected", [
    ("0", "2.25.68", 0), ("0.0", "2.25.68", 0), ("", "2.25.68", 0),
    ("2.25.4", "0.0", 0), ("2.25.4", "2.25.68", 3),
])
@pytest.mark.parametrize("modality", ["CT", "PT"])
def test_distinct_phase_series_need_common_study_and_spatial_reference(tmp_path, study, frame, expected, modality):
    paths = []
    for phase in (1, 2, 3):
        for z in range(2):
            paths.append(tmp_path / f"{phase}-{z}")
            ds = stamp(paths[-1], z, None, patient="UNKNOWN", issuer="", study=study,
                       series=f"2.25.{15+phase}", description=f"{modality} Phase {phase}")
            ds.Modality = modality
            ds.FrameOfReferenceUID = frame
            ds.TemporalPositionIdentifier = phase
            ds.NumberOfTemporalPositions = 3
            if modality == "PT":
                ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID = pydicom.uid.PositronEmissionTomographyImageStorage
            ds.save_as(paths[-1], enforce_file_format=True)
    records = scan(paths).series
    assert [len(s.instances) for s in records] == [2] * 3
    assert [s.phase_count for s in records] == [expected] * 3


@pytest.mark.parametrize("pet", [False, True], ids=["ct", "pet"])
@pytest.mark.parametrize("field", [
    "PatientID", "IssuerOfPatientID", "authority", "placeholder", "later-name",
    "StudyInstanceUID", "SeriesInstanceUID", "FrameOfReferenceUID", "same", "alias",
])
def test_assembled_volume_checks_all_sources_before_combining(tmp_path, pet, field):
    from isotome_core.dicom_scanner import _build_series_record, _read_instance
    from isotome_core.errors import error_code
    from isotome_core.volume_manager import VolumeBuildError, VolumeManager
    from isotome_core.volume_view import validate_volume_series

    paths = []
    for z in range(4):
        path = tmp_path / str(z)
        paths.append(path)
        patient = "UNKNOWN" if field in ("placeholder", "later-name") else "0001"
        ds = stamp(path, z, "2.25.82" if field == "authority" and z == 3 else "2.25.81", patient=patient)
        ds.PatientName = "" if field == "later-name" and not z else "Example^A"
        if pet:
            ds.Modality = "PT"
            ds.SeriesType = ["STATIC", "IMAGE"]
            ds.Units = "BQML"
            ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID = pydicom.uid.PositronEmissionTomographyImageStorage
        if z == 3:
            if field in ("placeholder", "later-name", "alias"):
                ds.PatientName = "Example^B"
            elif field not in ("same", "authority"):
                setattr(ds, field, "2.25.66")
        ds.save_as(path, enforce_file_format=True)

    # A client can create a record directly without calling the folder scanner.
    record = _build_series_record([_read_instance(path) for path in paths])
    manager = VolumeManager()
    for action in (lambda: validate_volume_series(record),
                   lambda: manager.validate_reconstruction_grid(record, allow_resampled_pet=True),
                   lambda: manager.get_or_build(record)):
        if field in ("same", "alias"):
            action()
        else:
            with pytest.raises((ValueError, VolumeBuildError)) as error:
                action()
            assert error_code(error.value) == (
                "text.0151" if field == "FrameOfReferenceUID" else "import.conflictingSeries")
            assert manager.get_volume(record.series_instance_uid) is None
    if field in ("same", "alias"):
        assert manager.get_volume(record.series_instance_uid).modality_pixels.shape == (4, 4, 4)


@pytest.mark.parametrize("last", ["malformed", "absent", "same"])
def test_reconstruction_distinguishes_malformed_and_missing_issuer_types(tmp_path, last):
    from isotome_core.errors import error_code
    from isotome_core.volume_manager import VolumeBuildError, VolumeManager
    from isotome_core.volume_view import validate_volume_series

    files = [tmp_path / str(z) for z in range(3)]
    for z, path in enumerate(files):
        ds = stamp(path, z)
    if last == "malformed":
        del ds.IssuerOfPatientIDQualifiersSequence[0].UniversalEntityIDType
    elif last == "absent":
        del ds.IssuerOfPatientIDQualifiersSequence
    ds.save_as(files[-1], enforce_file_format=True)
    series, = scan(files).series
    assert len(series.instances) == 3
    for call in (validate_volume_series, VolumeManager.validate_reconstruction_grid, VolumeManager().get_or_build):
        if last != "malformed":
            call(series)
        else:
            with pytest.raises((ValueError, VolumeBuildError)) as caught:
                call(series)
            assert error_code(caught.value) == "import.invalidPatientAuthority"


@pytest.mark.parametrize("field", ["AssigningJurisdictionCodeSequence", "AssigningAgencyOrDepartmentCodeSequence"])
def test_scope_uses_coded_identity_not_labels_or_facility(tmp_path, field):
    ds = stamp(tmp_path / "a", 0)
    q = ds.IssuerOfPatientIDQualifiersSequence[0]
    code = pydicom.Dataset()
    code.CodeValue, code.CodingSchemeDesignator, code.CodeMeaning = "A", "99TEST", "First"
    setattr(q, field, [code])
    ds.TypeOfPatientID = "TEXT"
    initial = patient_id_scope(ds)
    q.AssigningFacilitySequence = [pydicom.Dataset()]
    code.CodeMeaning = "Translated"
    assert patient_id_scope(ds) == initial
    code.CodeValue = "B"
    assert patient_id_scope(ds) != initial
    code.CodeValue = "A"
    ds.TypeOfPatientID = "RFID"
    assert patient_id_scope(ds) != initial
    setattr(q, field, [code, code])
    assert patient_id_scope(ds) is None


@pytest.mark.parametrize("missing", [0, 1, 2])
@pytest.mark.parametrize("field", ["PatientID", "IssuerOfPatientID", "IssuerOfPatientIDQualifiersSequence"])
def test_one_anonymous_id_per_partial_study(tmp_path, missing, field):
    mapper = Anonymizer()
    aliases = []
    for z in range(3):
        ds = stamp(tmp_path / str(z), z)
        if z == missing:
            delattr(ds, field)
        aliases.append(mapper.apply(ds).PatientID)
    assert len(set(aliases)) == 1


@pytest.mark.parametrize("reverse", [True, False])
def test_batch_scope_is_order_independent_and_partial_study_cannot_link_two_others(tmp_path, reverse):
    mapper = Anonymizer()
    inputs = [stamp(tmp_path / str(z), z, site, study=f"2.25.{study}", series=f"2.25.{study + 10}")
              for z, (study, site) in enumerate(((1, None), (2, None), (2, "2.25.81"),
                                                (3, "2.25.81"), (4, "2.25.81"), (5, "2.25.82")))]
    for ds in reversed(inputs) if reverse else inputs:
        mapper.register_patient(ds)
    ids = [mapper.apply(ds).PatientID for ds in inputs]
    assert ids[1] == ids[2] and ids[3] == ids[4]
    assert len(set(ids)) == 4


@pytest.mark.parametrize("patient, distinct", [
    ("", True), (" 0000 ", True), ("UnKnoWn", True), ("n/a", True), ("Anonymous", True),
    ("未知", True), ("Anônimo", True), ("Ano\u0302nimo", True), ("DE-IDENTIFIED", True), ("ANON", True), ("?", True),
    ("0001", False), ("ANON-19482710", False), ("UNKNOWN-01", False),
])
@pytest.mark.parametrize("preflight", [False, True])
def test_anonymous_aliases_use_patient_evidence_not_placeholders(tmp_path, patient, distinct, preflight):
    sources = []
    for i, (study, series) in enumerate(((1, 1), (2, 2), (1, 3))):
        ds = stamp(tmp_path / str(i), i, study=f"2.25.{study}", series=f"2.25.{series + 10}")
        ds.PatientID = patient
        ds.PatientName = "Example^Name"
        sources.append(ds)
    mapper = Anonymizer()
    if preflight:
        for ds in reversed(sources):
            mapper.register_patient(ds)
    a, b, c = [mapper.apply(ds).PatientID for ds in sources]
    assert a == c
    assert (a != b) == distinct


@pytest.mark.parametrize("issuer, authority, linked", [
    ("", None, False), ("UNKNOWN", None, False), ("0000", None, False),
    ("", "2.25.81", True), ("", "0.0", False), ("", "TEST", False),
    ("LOCAL", "0.0", False), ("Hospital A", None, True),
])
def test_local_number_alone_does_not_link_anonymous_studies(tmp_path, issuer, authority, linked):
    mapper = Anonymizer()
    ids = []
    for i in range(2):
        ds = stamp(tmp_path / str(i), i, authority, patient="00001", issuer=issuer,
                   study=f"2.25.{i + 1}", series=f"2.25.{i + 11}")
        ds.TypeOfPatientID = "TEXT"
        ds.PatientName = "Example^Name"
        ids.append(mapper.apply(ds).PatientID)
    assert (ids[0] == ids[1]) == linked


@pytest.mark.parametrize("patient", ["Unknown", "000", "Anonymous"])
def test_placeholder_does_not_override_conflicting_names_in_anonymous_study(tmp_path, patient):
    mapper = Anonymizer()
    for index in range(2):
        ds = stamp(tmp_path / str(index), index, patient=patient, series=f"2.25.{10 + index}")
        ds.PatientName = "A^Test" if index == 0 else ""
        mapper.register_patient(ds)
    conflict = stamp(tmp_path / "conflict", 3, patient=patient, series="2.25.13")
    conflict.PatientName = "B^Test"
    with pytest.raises(IsotomeValueError, match="import.conflictingSeries"):
        mapper.register_patient(conflict)


@pytest.mark.parametrize("study", ["", "0", "0.0"])
def test_placeholder_study_cannot_link_anonymous_series_without_a_patient_number(tmp_path, study):
    mapper = Anonymizer()

    def source(i, series):
        return stamp(tmp_path / str(i), i, patient="UNKNOWN", study=study, series=f"2.25.{series}")

    first = mapper.apply(source(0, 10))
    second = mapper.apply(source(1, 10))
    assert first.PatientID == second.PatientID
    if study:
        # Remapping a repeated all-zero UID to one new study would retain the false link.
        with pytest.raises(IsotomeValueError, match="import.conflictingSeries"):
            mapper.apply(source(2, 11))
    else:
        assert mapper.apply(source(2, 11)).PatientID != first.PatientID


def test_streaming_anonymizer_rejects_late_collision_after_two_studies_shared_an_id(tmp_path):
    mapper = Anonymizer()
    for z in (1, 2):
        mapper.apply(stamp(tmp_path / str(z), z, study=f"2.25.{z}"))
    with pytest.raises(IsotomeValueError, match="import.conflictingSeries"):
        mapper.apply(stamp(tmp_path / "later", 3, None, study="2.25.2"))


@pytest.mark.parametrize("mode", ["batch", "attributes"])
def test_patient_identity_cleanup_includes_nested_qualifiers(tmp_path, mode):
    ds = stamp(tmp_path / "file", 0)
    ds.TypeOfPatientID = "RFID"
    nested = pydicom.Dataset()
    nested.IssuerOfPatientIDQualifiersSequence = ds.IssuerOfPatientIDQualifiersSequence
    ds.ReferencedImageSequence = [nested]
    if mode == "batch":
        Anonymizer().apply(ds)
    else:
        deidentify_dataset(ds, field_keys=["patientIdentity"], patient_token="ANON")
    target = tmp_path / "anonymous"
    ds.save_as(target, enforce_file_format=True)
    assert b"TEST_CODE_001" not in target.read_bytes()
    assert not ds.get("TypeOfPatientID")
    assert not ds.get("IssuerOfPatientIDQualifiersSequence")


@pytest.mark.parametrize("scenario", ["same", "wrong", "removed", "malformed", "multiple"])
def test_qualified_repair_requires_the_right_authority_even_without_a_good_sibling(tmp_path, scenario):
    path = tmp_path / "source"
    ds = stamp(path, 1)
    q = ds.IssuerOfPatientIDQualifiersSequence[0]
    if scenario == "malformed":
        del q.UniversalEntityIDType
    elif scenario == "multiple":
        ds.IssuerOfPatientIDQualifiersSequence = [q, q]
    broken = tmp_path / "broken"
    ds.save_as(broken, enforce_file_format=True)
    index = SeriesImportIndex()
    index.accept(scan([damage(broken, "vr")]))
    assert "2.25.81" not in str(index.pending_evidence)
    if scenario in ("wrong", "removed"):
        q.UniversalEntityID = "2.25.82"
        if scenario == "removed":
            del ds.IssuerOfPatientIDQualifiersSequence
        ds.save_as(path, enforce_file_format=True)
    index.accept(merge_import_snapshot(scan([path]), index))
    assert bool(index["2.25.15"].unreadable_instances) == (scenario != "same")


def test_result_evidence_does_not_mix_distinct_authorities(tmp_path):
    paths = [tmp_path / str(z) for z in (0, 1)]
    for z, path in enumerate(paths):
        stamp(path, z, f"2.25.{81+z}", series=f"2.25.{15+z}")
    a, b = scan(paths).series
    with pytest.raises(ValueError):
        source_headers(a.instances + b.instances, {})


def _length(instance, identifier):
    spacing = instance.pixel_spacing
    pose = (spacing.row, spacing.column, *instance.image_position_patient, *instance.image_orientation_patient)
    frame = (instance.series_instance_uid, instance.sop_instance_uid, 0, instance.rows, instance.columns, pose)
    item = LengthMeasurement(identifier, *frame[:3], (ImagePoint(0, 0), ImagePoint(2, 0)), 2 * spacing.column)
    return PlanarResult(item, frame, (instance,))


@pytest.mark.parametrize("case", ["same-image", "two-images", "mixed", "collision", "collision-other-site",
                                   "collision-other-study", "two-studies"])
def test_report_never_loses_an_image_when_sop_uids_collide(tmp_path, case):
    a, b = tmp_path / "a", tmp_path / "b"
    first = stamp(a, 0)
    other = stamp(b, 0, "2.25.82" if case in ("mixed", "collision-other-site") else "2.25.81",
                  series="2.25.72", study="2.25.73" if case in ("collision-other-study", "two-studies") else "2.25.12")
    if case.startswith("collision"):
        other.SOPInstanceUID = first.SOPInstanceUID
        other.save_as(b, enforce_file_format=True)
    sources = [s.instances[0] for s in scan([a, b]).series]
    if case == "same-image":
        sources[1] = sources[0]
    rows = [_length(image, f"m{index}") for index, image in enumerate(sources)]
    target = tmp_path / "reports"
    target.mkdir()
    if case.startswith("collision") or case == "mixed":
        with pytest.raises(ValueError):
            write_results(target, planar=rows)
        assert list(target.iterdir()) == []
        return
    folder, count = write_results(target, planar=rows)
    assert count == (2 if case == "two-studies" else 1)
    docs = [pydicom.dcmread(path) for path in folder.glob("SR-*.dcm")]
    refs = [str(item.ReferencedSOPInstanceUID) for doc in docs
            for study in doc.CurrentRequestedProcedureEvidenceSequence
            for series in study.ReferencedSeriesSequence for item in series.ReferencedSOPSequence]
    assert sorted(refs) == sorted({i.sop_instance_uid for i in sources})
    assert sum(el.keyword == "NumericValue" for doc in docs for el in doc.iterall()) == 2
