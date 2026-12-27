from __future__ import annotations
from isotome_core.messages import message as _msg

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from unicodedata import normalize

from isotome_core.dicom_scanner import DicomFolderScanner
from isotome_core.patient_identity import PatientEvidence, is_linkable_patient_id, patient_id_scope
from isotome_core.series_import import merge_import_snapshot
from isotome_core.model import DicomFolderScanSnapshot
from isotome_pacs.client import DicomWebClient, PacsError, check_cancel, query_patient
if TYPE_CHECKING:
    from isotome_pacs.dimse_client import DimseClient


@dataclass
class PacsImportResult:
    folder: Path
    snapshot: DicomFolderScanSnapshot

    def discard(self):
        shutil.rmtree(self.folder, ignore_errors=True)


def _name_forms(name):
    # PACS lists may show only one representation and replace PN component
    # separators with spaces. Never use a matching name to override an ID.
    pn = str(name or "")
    if pn.count("=") > 2 or "\\" in pn:
        raise PacsError(_msg("pacs.invalidPatient"))
    return {label for form in pn.split("=")
            if (label := " ".join(normalize("NFC", form).replace("^", " ").split()).casefold())}


class _ImportPatients:
    """Compare each available patient identifier within its requested study."""

    def __init__(self, selections, selected_study):
        self._owners = {}
        self._common_names: dict[str, set[str]] = {}
        self._name_without_reliable_id: set[str] = set()
        for row in selections:
            study = row["studyUid"]
            if selected_study is not None and study != selected_study["uid"]:
                raise PacsError(_msg("dimse.invalidResponse"))
            if study not in self._owners:
                self._owners[study] = PatientEvidence()
                if selected_study is not None:
                    self._add_row(study, selected_study)
            self._add_row(study, row)

    def _add(self, study, patient_id, issuer, scope, name):
        if study not in self._owners:
            raise PacsError(_msg("dimse.invalidResponse"))
        if scope is None or not isinstance(patient_id, str) or not isinstance(issuer, str):
            raise PacsError(_msg("pacs.invalidPatient"))
        try:
            # Query rows can have only one writing system. Compare PN forms
            # below without weakening the patient ID or issuer requirements.
            self._owners[study].add(patient_id, issuer, scope, "")
        except ValueError:
            raise PacsError(_msg("pacs.patientConflict")) from None
        forms = _name_forms(name)
        if forms:
            # Keep the intersection even while all IDs agree. A later record
            # without a reliable ID must not bridge conflicting names.
            common = self._common_names.get(study)
            if common is None:
                self._common_names[study] = common = forms
            else:
                common.intersection_update(forms)
            if not is_linkable_patient_id(patient_id):
                self._name_without_reliable_id.add(study)
            if study in self._name_without_reliable_id and not common:
                raise PacsError(_msg("pacs.unconfirmedPatient"))

    def _add_row(self, study, row):
        scope = row.get("patientIdScope", ())
        if isinstance(scope, list):
            # Query rows can be passed through JSON between selection and retrieval.
            try:
                scope = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in scope)
            except (TypeError, ValueError):
                raise PacsError(_msg("pacs.invalidPatient")) from None
        name = row.get("patientNameForms") or row.get("patientName")
        if name is not None and not isinstance(name, str):
            raise PacsError(_msg("pacs.invalidPatient"))
        self._add(study, row.get("patientId", ""), row.get("patientIdIssuer", ""), scope, name)

    def check_instance(self, study, row):
        if row.keys() & {"00100010", "00100020", "00100021", "00100022", "00100024"}:
            self._add_row(study, query_patient(row))

    def check_header(self, dataset):
        if "PatientName" in dataset and dataset["PatientName"].VM > 1:
            raise PacsError(_msg("pacs.invalidPatient"))
        patient_id = dataset.get("PatientID") or ""
        self._add(dataset.get("StudyInstanceUID"), patient_id,
                  dataset.get("IssuerOfPatientID") or "", patient_id_scope(dataset), dataset.get("PatientName"))


def import_series(client: DicomWebClient | DimseClient, selections: list[dict], root: Path, progress,
                  *, base_series=None, selected_study: dict | None = None) -> PacsImportResult:
    """Pass the selected studies() row to retain its identity through a new connection."""
    check_cancel(client.cancel)
    patients = _ImportPatients(selections, selected_study)
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="import-", dir=root))
    try:
        if client.profile.protocol == 'dimse':
            from isotome_pacs.dimse_client import DimseClient
            options = dict(check_patient=patients.check_instance) if isinstance(client, DimseClient) else {}
            count = client.retrieve_series(selections, folder, progress, **options)
        else:
            requests = []
            options = dict(check_patient=patients.check_instance) if isinstance(client, DicomWebClient) else {}
            for series in selections:
                check_cancel(client.cancel)
                progress(0, _msg('text.0334'))
                instances = client.instance_uids(series["studyUid"], series["uid"], **options)
                expected = str(series.get("instances", ""))
                if expected.isdigit() and int(expected) != len(instances):
                    raise PacsError(_msg('text.0335'))
                requests.extend((series["studyUid"], series["uid"], sop) for sop in instances)
            # A SOP cannot belong to two selected series. DIMSE checks this
            # when building its expected C-STORE table.
            if len(selections) > 1 and len({sop for _, _, sop in requests}) != len(requests):
                raise PacsError(_msg("dimse.invalidResponse"))
            for index, (study, series, sop) in enumerate(requests):
                client.download_instance(study, series, sop, folder / f"{index:06d}.dcm")
                progress((index + 1) / len(requests), _msg('text.0336', value1=index + 1, value2=len(requests)))
            count = len(requests)
        # There is no consumer for partial lists after retrieval. Keep
        # cancellation between files without regrouping the entire prefix.
        from isotome_pacs._pixel_transport import validate_payload

        def validate(stream, dataset):
            patients.check_header(dataset)
            validate_payload(stream, dataset, cancel=client.cancel)

        snapshot = next(DicomFolderScanner().scan(
            folder, can_publish=lambda: False, cancelled=client.cancel.is_set,
            validate_payload=validate))
        check_cancel(client.cancel)
        if snapshot.dicom_file_count != count or snapshot.skipped_file_count:
            raise PacsError(_msg('text.0337'))
        snapshot = merge_import_snapshot(snapshot, base_series if base_series is not None else {})
        check_cancel(client.cancel)
        return PacsImportResult(folder, snapshot)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
