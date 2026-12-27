"""Consistent patient scope from the selected study to the last staged instance."""
import json
from threading import Event
from types import SimpleNamespace

import pydicom
import pytest

from isotome_pacs.client import DicomWebClient, PacsError
from isotome_pacs.importer import import_series
from tests.test_source_integrity import write_ct


class Transfer:
    """Protocol-neutral staged data; no service or user data."""
    def __init__(self, records):
        self.profile = SimpleNamespace(protocol='dicomweb')
        self.cancel, self.records = Event(), records

    def instance_uids(self, study, series):
        return [f"{series}.{index}" for index in range(len(self.records[series]))]

    def download_instance(self, study, series, sop, target):
        index = int(sop.rsplit(".", 1)[-1])
        patient, issuer = self.records[series][index]
        write_ct(target, index, patient=patient, issuer=issuer, study=study, series=series)


STUDY = '2.25.12'
SERIES = '2.25.15'


def receive(root, records, **identity):
    return import_series(Transfer({SERIES: records}), [dict(uid=SERIES, studyUid=STUDY)], root,
                         lambda *_: None, selected_study=dict(uid=STUDY, **identity))


@pytest.mark.parametrize('column', ['patientId', 'patientIdIssuer'])
@pytest.mark.parametrize('reverse', [True, False])
def test_any_received_identifier_can_contradict_the_selection(tmp_path, column, reverse):
    rows = [('', ''), ('A', 'SITE')]
    if reverse:
        rows.reverse()
    with pytest.raises(PacsError, match='pacs.patientConflict'):
        receive(tmp_path, rows, **{column: 'PRIVATE-CONFLICT'})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('records', [[('', '')], [('A', ''), ('', 'SITE')], [('A', 'SITE')]])
def test_absent_optional_keys_are_not_contradictions(tmp_path, records):
    result = receive(tmp_path, records, patientId='A ', patientIdIssuer='SITE')
    assert result.snapshot.dicom_file_count == len(records)
    result.discard()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('same_study', [False, True])
def test_scope_is_per_study_even_without_a_gui_selection(tmp_path, same_study):
    other = '2.25.16'
    rows = [dict(uid=SERIES, studyUid=STUDY), dict(uid=other, studyUid=STUDY if same_study else '2.25.13')]
    client = Transfer({SERIES: [('A', 'ONE')], other: [('A', 'TWO')]})
    if same_study:
        with pytest.raises(PacsError, match='pacs.patientConflict'):
            import_series(client, rows, tmp_path, lambda *_: None)
    else:
        result = import_series(client, rows, tmp_path, lambda *_: None)
        assert result.snapshot.dicom_file_count == 2
        result.discard()
    assert not list(tmp_path.iterdir())


def test_study_uid_mismatch_is_rejected_before_retrieval(tmp_path):
    with pytest.raises(PacsError):
        import_series(Transfer({}), [dict(uid=SERIES, studyUid=STUDY)], tmp_path, lambda *_: None,
                      selected_study=dict(uid='2.25.91'))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('patient, name, mismatch', [
    ('', 'OTHER^PERSON', True), ('A', 'OTHER^PERSON', False),
    ('', 'Demo^Patient^^', False), ('', '別名=Demo^Patient', False), ('', '', False),
])
def test_name_disagreement_can_veto_a_transfer_but_never_override_an_id(tmp_path, patient, name, mismatch):
    class Named(Transfer):
        def download_instance(self, study, series, sop, target):
            super().download_instance(study, series, sop, target)
            ds = pydicom.dcmread(target)
            ds.SpecificCharacterSet = 'ISO_IR 192'
            ds.PatientName = name
            ds.save_as(target, enforce_file_format=True)

    client = Named({SERIES: [(patient, 'SITE')]})
    selection = [dict(uid=SERIES, studyUid=STUDY)]
    chosen = dict(uid=STUDY, patientId='A', patientName='DEMO PATIENT')
    if mismatch:
        with pytest.raises(PacsError, match='pacs.unconfirmedPatient'):
            import_series(client, selection, tmp_path, lambda *_: None, selected_study=chosen)
    else:
        result = import_series(client, selection, tmp_path, lambda *_: None, selected_study=chosen)
        result.discard()
    with pytest.raises(PacsError, match='pacs.patientConflict'):
        import_series(Named({SERIES: [('B', 'SITE')]}), selection,
                      tmp_path, lambda *_: None, selected_study=chosen)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('patient', ['Unknown', '000', 'Anonymous', 'n/a', '0001'])
@pytest.mark.parametrize('stage', ['series', 'instance', 'file', 'alternative'])
def test_placeholder_does_not_excuse_conflicting_query_names(tmp_path, patient, stage):
    download = []
    alias = 'Other^Reader'

    class NamedWeb(DicomWebClient):
        def __init__(self):
            self.profile = SimpleNamespace(protocol='dicomweb')
            self.cancel = Event()

        def instance_uids(self, study, series, *, check_patient):
            row = pydicom.Dataset()
            row.PatientID = patient
            row.PatientName = alias if stage == 'instance' else 'Example^Name'
            check_patient(study, row.to_json_dict())
            return [f'{series}.1']

        def download_instance(self, study, series, sop, target):
            download.append(sop)
            ds = pydicom.dcmread(write_ct(target, 0, patient=patient, study=study, series=series))
            ds.PatientName = alias if stage == 'file' else 'Alternate=Example^Name'
            ds.save_as(target, enforce_file_format=True)

    selected = dict(uid=STUDY, patientId=patient, patientName='EXAMPLE NAME')
    series = dict(uid=SERIES, studyUid=STUDY, patientId=patient,
                  patientName=alias if stage == 'series' else '')
    if patient != '0001' and stage != 'alternative':
        with pytest.raises(PacsError, match='pacs.unconfirmedPatient'):
            import_series(NamedWeb(), [series], tmp_path, lambda *_: None, selected_study=selected)
        assert bool(download) == (stage == 'file')
    else:
        result = import_series(NamedWeb(), [series], tmp_path, lambda *_: None, selected_study=selected)
        assert result.snapshot.series[0].patient_id == patient
        result.discard()
    assert not list(tmp_path.iterdir())


def test_query_issuer_evidence_is_checked_across_distinct_series(tmp_path):
    other = '2.25.16'
    rows = [dict(uid=SERIES, studyUid=STUDY, patientIdIssuer='ONE'), dict(uid=other, studyUid=STUDY)]
    client = Transfer({SERIES: [('A', '')], other: [('A', 'TWO')]})
    with pytest.raises(PacsError, match='pacs.patientConflict'):
        import_series(client, rows, tmp_path, lambda *_: None)
    assert not list(tmp_path.iterdir())


def test_query_qualifiers_match_the_same_fields_as_the_dicom_reader(tmp_path):
    study = pydicom.Dataset()
    study.StudyInstanceUID, study.PatientID = STUDY, 'A'
    study.TypeOfPatientID = 'TEXT'
    item = pydicom.Dataset()
    item.UniversalEntityIDType, item.UniversalEntityID = 'ISO', '2.25.53'
    study.IssuerOfPatientIDQualifiersSequence = [item]
    web = DicomWebClient(SimpleNamespace())
    web._page = lambda *args: [study.to_json_dict()]
    patient, = web.studies({}, 0, 20)
    assert patient['patientIdScope'] == (('TypeOfPatientID', 'TEXT'), ('UniversalEntityID', ('ISO', '2.25.53')))
    assert patient['patientId'] == 'A'
    rows = [dict(uid=SERIES, studyUid=STUDY, **{k: v for k, v in patient.items() if k.startswith("patient")})]
    result = import_series(Transfer({SERIES: [('A', 'SITE')]}), rows, tmp_path, lambda *_: None,
                           selected_study=json.loads(json.dumps(patient)))
    assert result.snapshot.dicom_file_count == 1
    result.discard()


def test_same_sop_in_two_different_requested_series_is_not_imported(tmp_path):
    web = DicomWebClient(SimpleNamespace(protocol='dicomweb'))
    web.instance_uids = lambda *args, **kwargs: ['2.25.88']
    downloads = []

    def download(study, series, sop, path):
        downloads.append(sop)
        write_ct(path, 1, patient='A', study=study, series=series)
        ds = pydicom.dcmread(path)
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = sop
        ds.save_as(path, enforce_file_format=True)

    web.download_instance = download
    rows = [dict(uid=series, studyUid=STUDY) for series in (SERIES, '2.25.16')]
    with pytest.raises(PacsError):
        import_series(web, rows, tmp_path, lambda *_: None)
    assert not downloads and not list(tmp_path.iterdir())


@pytest.mark.parametrize('bad', [
    {'00100020': {'vr': 'LO', 'Value': ['A', 'B']}},
    {'00100021': {'vr': 'LO', 'Value': [23]}},
    {'00100024': {'vr': 'SQ', 'Value': [{'00400032': {'vr': 'UT', 'Value': ['2.25.53']}}]}},
    {'00100024': {'vr': 'SQ', 'Value': ['unreadable']}},
    {'00100024': {'vr': 'SQ', 'Value': [{}, {}]}},
])
def test_ambiguous_query_fields_do_not_reach_patient_list(bad):
    client = DicomWebClient(SimpleNamespace())
    row = {'0020000D': {'vr': 'UI', 'Value': [STUDY]}, **bad}
    client._page = lambda *args: [row]
    with pytest.raises(PacsError):
        client.studies({}, 0, 20)
