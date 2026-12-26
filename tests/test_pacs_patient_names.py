"""Exercise PACS identity from the selected query to the on-disk instances."""
import json
from itertools import permutations
from types import SimpleNamespace

import pydicom
import pytest

from isotome_pacs.client import DicomWebClient, PacsError, series_row, study_row
from isotome_pacs.importer import import_series
from tests.test_pacs_query_identity import STUDY, Transfer
from tests.test_source_integrity import write_ct


class NamedStudies(Transfer):
    def __init__(self, names, patient_ids):
        self.names = {f'2.25.88.{i}': name for i, name in enumerate(names)}
        super().__init__({key: [(pid, '')] for key, pid in zip(self.names, patient_ids, strict=True)})

    def download_instance(self, study, series, sop, target):
        super().download_instance(study, series, sop, target)
        ds = pydicom.dcmread(target)
        ds.SpecificCharacterSet = 'ISO_IR 192'
        ds.PatientName = self.names[series]
        ds.save_as(target, enforce_file_format=True)


def download(root, names, ids=None, selected=None):
    client = NamedStudies(names, ids if ids else [''] * len(names))
    rows = [dict(uid=series, studyUid=STUDY) for series in client.names]
    return import_series(client, rows, root, lambda *_: None, selected_study=selected)


@pytest.mark.parametrize('names', permutations(['Alpha=Beta', 'Alpha=Gamma', 'Beta=Gamma']))
def test_requested_series_without_ids_need_one_common_name_if_present(tmp_path, names):
    with pytest.raises(PacsError, match='pacs.unconfirmedPatient'):
        download(tmp_path, names, selected={'uid': STUDY, 'patientName': ''})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('names', [('Alpha', '', 'Beta'), ('Beta', 'Alpha'), ('Alpha', 'Beta')])
def test_a_missing_id_and_conflicting_headers_cannot_be_bridged_by_selection(tmp_path, names):
    with pytest.raises(PacsError, match='pacs.unconfirmedPatient'):
        download(tmp_path, names, selected={'uid': STUDY, 'patientName': 'Alpha=Beta'})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('names, ids', [
    (('Alpha=Beta', 'Alpha=Gamma', 'Beta=Gamma'), ('X', 'X', 'X')),
    (('ALPHA^ONE=姓名', 'Alpha One', 'alpha^one', ''), ('X', 'X', '', '')),
    (('Alpha=Beta', 'Beta=Gamma', 'Beta'), ('', 'X', '')),
    (('Alpha', 'Beta'), ('X', 'X')),
])
def test_unrelated_query_key_omissions_and_valid_representations_are_supported(tmp_path, names, ids):
    result = download(tmp_path, names, ids)
    assert result.snapshot.dicom_file_count == len(names)
    result.discard()
    assert not list(tmp_path.iterdir())


def pn(alpha=None, ideographic=None, phonetic=None):
    forms = dict(Alphabetic=alpha, Ideographic=ideographic, Phonetic=phonetic)
    return {'00100010': {'vr': 'PN', 'Value': [{k: v for k, v in forms.items() if v is not None}]}}


def uid(value):
    return {'vr': 'UI', 'Value': [value]}


@pytest.mark.parametrize('bad_level', ['series', 'instance', 'file'])
def test_query_and_file_names_all_participate_in_missing_id_check(tmp_path, bad_level):
    client = DicomWebClient(SimpleNamespace(protocol='dicomweb'))
    chosen = study_row({'0020000D': uid(STUDY), **pn('Alpha^One', '别名')})
    assert chosen['patientName'] == 'Alpha One'
    selected = series_row({'0020000E': uid('2.25.19'),
                           **(pn('Beta') if bad_level == 'series' else pn('Alpha^One'))}, STUDY)
    row = {'00080018': uid('2.25.22'), **(pn('Beta') if bad_level == 'instance' else pn('Alpha^One'))}
    client.query = lambda _, params: [] if params['offset'] else [row]
    downloads = []

    def write(study, series, sop, path):
        downloads.append(sop)
        ds = pydicom.dcmread(write_ct(path, 0, patient='', study=study, series=series))
        ds.PatientName = 'Beta' if bad_level == 'file' else 'Alpha^One'
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = sop
        ds.save_as(path, enforce_file_format=True)

    client.download_instance = write
    with pytest.raises(PacsError, match='pacs.unconfirmedPatient'):
        import_series(client, [selected], tmp_path, lambda *_: None, selected_study=chosen)
    assert len(downloads) == int(bad_level == 'file')
    assert not list(tmp_path.iterdir())


def test_ideographic_name_survives_a_query_roundtrip_without_changing_display(tmp_path):
    chosen = study_row({'0020000D': uid(STUDY), **pn('Demo^Patient', '测试^姓名')})
    assert chosen['patientName'] == 'Demo Patient'
    result = download(tmp_path, ['测试^姓名'], selected=json.loads(json.dumps(chosen)))
    result.discard()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('bad', [
    {'vr': 'PN', 'Value': [{'Alphabetic': 'A'}, {'Alphabetic': 'B'}]},
    {'vr': 'PN', 'Value': [{'Alphabetic': 'A', 'Ideographic': 42}]},
    {'vr': 'PN', 'Value': [7]}, {'vr': 'PN', 'Value': 'A'},
    {'vr': 'PN', 'Value': ['A\\B']}, {'vr': 'PN', 'Value': [{}, None]},
])
def test_ambiguous_names_cannot_silently_become_absent(bad):
    with pytest.raises(PacsError, match='pacs.invalidPatient'):
        study_row({'0020000D': uid(STUDY), '00100010': bad})


@pytest.mark.parametrize('value', [None, {}, '=='])
def test_an_explicit_empty_pn_is_not_a_name(tmp_path, value):
    selected = study_row({'0020000D': uid(STUDY), '00100010': {'vr': 'PN', 'Value': [value]}})
    assert selected['patientName'] == ''
    result = download(tmp_path, ['Alpha'], selected=selected)
    result.discard()


@pytest.mark.parametrize('name', ['A=B=C=D', 'A\\B'])
def test_malformed_file_name_evidence_cannot_be_used(tmp_path, name):
    with pytest.raises(PacsError, match='pacs.invalidPatient'):
        download(tmp_path, [name])
    assert not list(tmp_path.iterdir())


def test_names_from_distinct_studies_do_not_limit_each_other(tmp_path):
    client = NamedStudies(['Alpha', 'Beta'], ['', ''])
    rows = [dict(uid=series, studyUid=f'2.25.72.{i}') for i, series in enumerate(client.names)]
    result = import_series(client, rows, tmp_path, lambda *_: None)
    assert result.snapshot.dicom_file_count == 2
    result.discard()


@pytest.mark.parametrize('order', permutations([('Alpha', 'X'), ('Beta', 'X'), ('Alpha=Beta', '')]))
def test_a_late_missing_id_also_checks_earlier_names(order, tmp_path):
    with pytest.raises(PacsError, match='pacs.unconfirmedPatient'):
        download(tmp_path, [n for n, _ in order], [pid for _, pid in order])
    assert not list(tmp_path.iterdir())
