"""Repeated identifiers in retained technical codes must not survive export."""
from copy import deepcopy

import pydicom
import pytest
from pydicom.dataset import Dataset

from isotome_core.deidentify import deidentify_dataset
from isotome_core.dicom_anonymizer import Anonymizer
from isotome_core.errors import IsotomeValueError
from tests.test_source_integrity import write_ct


MARKER = 'SYNTHETIC226'


def image(tmp_path):
    ds = pydicom.dcmread(write_ct(tmp_path / 'ct', 0, patient=MARKER))
    ds.ImageType = ['ORIGINAL', 'PRIMARY', 'AXIAL', 'HELICAL']
    ds.PatientName = 'Family^Given'
    ds.AccessionNumber = 'IMG0123456'
    ds.PatientBirthDate = '19900125'
    return ds


@pytest.mark.parametrize('tag', ['ImageType', 'PatientPosition', 'BodyPartExamined',
                                 'ViewPosition', 'Modality', 'ReconstructionAlgorithm', 'AcquisitionType'])
@pytest.mark.parametrize('nested', [True, False])
def test_patient_id_in_retained_codes_blocks_claim(tmp_path, tag, nested):
    ds = image(tmp_path)
    target = ds
    if nested:
        target = Dataset()
        ds.SourceImageSequence = [target]
    if tag == 'ImageType':
        target.ImageType = ['ORIGINAL', 'PRIMARY', 'AXIAL', MARKER]
    else:
        setattr(target, tag, MARKER)
    with pytest.raises(IsotomeValueError, match='^export.identifyingCode$') as exc:
        Anonymizer().apply(ds)
    assert not exc.value.params and MARKER not in repr(exc.value)
    assert ds.get('PatientIdentityRemoved') != 'YES'


@pytest.mark.parametrize('value', [
    'MRN_SYNTHETIC226', 'IDSYNTHETIC226', 'SYNTHETIC 226', 'SYNTHETIC_226',
    'FC_FAMILY', 'GIVEN_FAMILY', 'FAMILY_GIVEN', 'IMG0123456', '19900125',
])
def test_value_variants_and_nested_frame_types(tmp_path, value):
    ds = image(tmp_path)
    frame = Dataset()
    frame.FrameType = ['DERIVED', 'PRIMARY', 'AXIAL', value]
    ds.PerFrameFunctionalGroupsSequence = [Dataset(), frame]
    with pytest.raises(IsotomeValueError, match='^export.identifyingCode$'):
        Anonymizer().apply(ds)


@pytest.mark.parametrize('code_first', [False, True])
def test_check_is_batch_local_and_independent_of_order(tmp_path, code_first):
    a = image(tmp_path)
    b = deepcopy(a)
    del b.PatientID
    b.ImageType.append(MARKER)
    cleaner = Anonymizer()
    if code_first:
        a, b = b, a
    cleaner.apply(a)
    clean = deepcopy(b)
    with pytest.raises(IsotomeValueError, match='^export.identifyingCode$'):
        cleaner.apply(b)
    Anonymizer().apply(clean)
    assert clean.PatientIdentityRemoved == 'YES'


@pytest.mark.parametrize('keyword,secret', [('PatientID','00042'), ('PatientID','MR-02384'),
                                             ('PatientName','Example^Test=Local^SS'),
                                             ('OtherPatientIDs', ['P1111','P7654'])])
def test_alternate_spellings_do_not_escape(tmp_path, keyword, secret):
    ds = image(tmp_path)
    setattr(ds, keyword, secret)
    ds.ImageType.append({'00042':'MRN_00042', 'MR-02384':'MR02384',
                          'Example^Test=Local^SS':'LOCAL_SS'}.get(str(secret), 'P7654'))
    with pytest.raises(IsotomeValueError, match='^export.identifyingCode$'):
        Anonymizer().apply(ds)


def test_removed_fields_do_not_quarantine_the_study(tmp_path):
    ds = image(tmp_path)
    ds.StudyDescription = MARKER
    ds.add_new(0x00111011, 'CS', MARKER)
    hidden = Dataset()
    hidden.ViewPosition = MARKER
    ds.IconImageSequence = [hidden]
    before = ds.PixelData
    result = Anonymizer().apply(ds)
    assert result.PatientIdentityRemoved == 'YES'
    assert 'IconImageSequence' not in result and 0x00111011 not in result
    assert result.ImageType == ['ORIGINAL','PRIMARY','AXIAL','HELICAL']
    assert result.Modality == 'CT' and result.PixelData == before


def test_bad_vr_does_not_hide_a_technical_code(tmp_path):
    ds = image(tmp_path)
    ds.add_new('ViewPosition', 'OB', MARKER.encode())
    with pytest.raises(IsotomeValueError, match='^export.identifyingCode$'):
        Anonymizer().apply(ds)


@pytest.mark.parametrize('fields,value,blocked', [
    (['patientIdentity'], MARKER, True), (['patientIdentity'], 'GIVEN', True),
    (['accessionInstitution'], 'IMG0123456', True), (['patientDemographics'], '19900125', True),
    (['patientIdentity'], 'IMG0123456', False), (['datesAndTimes'], MARKER, False),
    (['uids'], MARKER, False),
])
def test_selected_metadata_copy_respects_scope(tmp_path, fields, value, blocked):
    ds = image(tmp_path)
    ds.ImageType.append(value)
    if blocked:
        with pytest.raises(IsotomeValueError, match='^export.identifyingCode$'):
            deidentify_dataset(ds, field_keys=fields, patient_token='ANON')
    else:
        deidentify_dataset(ds, field_keys=fields, patient_token='ANON')
        assert ds.ImageType[-1] == value and 'PatientIdentityRemoved' not in ds


@pytest.mark.parametrize('selected', [True, False])
@pytest.mark.parametrize('code_first', [True, False])
def test_standard_terms_that_match_fixture_names_are_kept_only_in_context(tmp_path, selected, code_first):
    from isotome_core.retained_codes import RetainedCodeGuard
    guard, cleaner = RetainedCodeGuard(), Anonymizer()

    def apply(ds):
        if selected:
            deidentify_dataset(ds, field_keys=['patientIdentity'], patient_token='ANON', code_guard=guard)
        else:
            cleaner.apply(ds)

    a = image(tmp_path)
    b = deepcopy(a)
    # Public MR and enhanced CT fixtures can be named for the acquisition.
    a.PatientName = b.PatientName = 'HFS'
    a.OtherPatientNames = b.OtherPatientNames = ['Perfusion']
    a.PatientPosition = 'HFS'
    a.ImageType = ['DERIVED', 'PRIMARY', 'PERFUSION', 'NONE']
    frame = Dataset()
    frame.FrameType = list(a.ImageType)
    a.PerFrameFunctionalGroupsSequence = [frame]
    b.ViewPosition = 'HFS'
    if code_first:
        del b.PatientName
        del b.OtherPatientNames
        apply(b)
        with pytest.raises(IsotomeValueError, match=r'^export\.identifyingCode$'):
            apply(a)
    else:
        apply(a)
        assert a.PatientPosition == 'HFS' and a.ImageType[2] == frame.FrameType[2] == 'PERFUSION'
        b.ImageType = ['DERIVED', 'PRIMARY', 'VOLUME', 'PERFUSION']
        del b.ViewPosition
        with pytest.raises(IsotomeValueError, match=r'^export\.identifyingCode$'):
            apply(b)


@pytest.mark.parametrize('first', [True, False])
def test_shared_selected_guard_checks_both_orders_and_has_no_global_state(tmp_path, first):
    from isotome_core.retained_codes import RetainedCodeGuard

    a = image(tmp_path)
    b = deepcopy(a)
    b.ImageType.append('INTERNAL_781')
    a.OtherPatientIDs = ['INTERNAL_781']
    guard = RetainedCodeGuard()
    source, later = (a, b) if first else (b, a)
    kwargs = dict(field_keys=['patientIdentity'], patient_token='ANON')
    deidentify_dataset(source, code_guard=guard, **kwargs)
    with pytest.raises(IsotomeValueError, match=r'^export\.identifyingCode$'):
        deidentify_dataset(deepcopy(later), code_guard=guard, **kwargs)
    deidentify_dataset(later, **kwargs)


@pytest.mark.parametrize('value', ['MRN_781', 'ID781', '781_VIEW'])
def test_short_identifiers_in_delimited_or_labeled_code_values(tmp_path, value):
    ds = image(tmp_path)
    ds.PatientID = '781'
    ds.ImageType.append(value)
    with pytest.raises(IsotomeValueError, match=r'^export\.identifyingCode$'):
        Anonymizer().apply(ds)


def test_other_medical_record_reference_is_handled_as_patient_identity(tmp_path):
    ds = image(tmp_path)
    ds.MedicalRecordLocator = 'FOLDER781'
    deidentify_dataset(ds, field_keys=['patientIdentity'], patient_token='ANON')
    assert not ds.get('MedicalRecordLocator')


def test_requesting_physician_from_selected_institution_is_observed(tmp_path):
    ds = image(tmp_path)
    ds.RequestingPhysician = 'FAMILY781^GIVEN'
    ds.ImageType.append('FAMILY781')
    with pytest.raises(IsotomeValueError, match=r'^export\.identifyingCode$'):
        deidentify_dataset(ds, field_keys=['accessionInstitution'], patient_token='ANON')


@pytest.mark.parametrize('vr,value', [('LO', MARKER), ('OB', MARKER.encode())])
def test_malformed_retained_technical_vr_cannot_hide_a_selected_id(tmp_path, vr, value):
    ds = image(tmp_path)
    ds.add_new('ViewPosition', vr, value)
    with pytest.raises(IsotomeValueError, match=r'^export\.identifyingCode$'):
        deidentify_dataset(ds, field_keys=['patientIdentity'], patient_token='ANON')


@pytest.mark.parametrize('previous', [True, False])
@pytest.mark.parametrize('order', ['same', 'identity-first', 'code-first'])
def test_identifiers_from_removed_sequences_still_protect_retained_codes(tmp_path, previous, order):
    evidence = image(tmp_path)
    del evidence.PatientID, evidence.PatientName
    coded = evidence if order == 'same' else deepcopy(evidence)
    identity = Dataset()
    identity.PatientID = MARKER
    if previous:
        original = Dataset()
        original.ModifiedAttributesSequence = [identity]
        evidence.OriginalAttributesSequence = [original]
    else:
        evidence.OtherPatientIDsSequence = [identity]
    coded.ImageType.append(MARKER)
    first, last = (coded, evidence) if order == 'code-first' else (evidence, coded)
    cleaner = Anonymizer()
    if order != 'same':
        cleaner.apply(first)
    with pytest.raises(IsotomeValueError, match=r'^export\.identifyingCode$') as exc:
        cleaner.apply(last)
    assert MARKER not in repr(exc.value)
    assert last.get('PatientIdentityRemoved') != 'YES'


@pytest.mark.parametrize('code_first', [True, False])
def test_selected_guard_observes_evidence_before_removing_an_item(tmp_path, code_first):
    from isotome_core.retained_codes import RetainedCodeGuard

    evidence = image(tmp_path)
    del evidence.PatientID
    coded = deepcopy(evidence)
    identity = Dataset()
    identity.PatientID = MARKER
    evidence.add_new(0x00111011, 'SQ', [identity])
    coded.ImageType.append(MARKER)
    first, last = (coded, evidence) if code_first else (evidence, coded)
    kwargs = dict(field_keys=['patientIdentity', 'privateTags'], patient_token='ANON',
                  code_guard=RetainedCodeGuard())
    unselected = deepcopy(last)
    deidentify_dataset(first, **kwargs)
    with pytest.raises(IsotomeValueError, match=r'^export\.identifyingCode$'):
        deidentify_dataset(last, **kwargs)
    deidentify_dataset(unselected, field_keys=['privateTags'], patient_token='ANON')
    assert 0x00111011 not in unselected


def test_discarded_code_without_identity_has_no_effect(tmp_path):
    ds = image(tmp_path)
    history = Dataset()
    history.PatientID = 'PRIOR_002'
    history.ImageType = ['ORIGINAL', 'PRIMARY', 'AXIAL', MARKER]
    ds.OtherPatientIDsSequence = [history]
    pixels = ds.PixelData
    Anonymizer().apply(ds)
    assert ds.PatientIdentityRemoved == 'YES' and ds.PixelData == pixels
    assert 'OtherPatientIDsSequence' not in ds
