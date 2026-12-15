"""Study/Patient Root DIMSE C-FIND, C-MOVE, and C-GET; every operation owns its association."""
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Event, Thread
from typing import Any

from pydicom.dataset import Dataset
from pydicom.uid import (
    CTImageStorage, HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL, MRImageStorage,
    PositronEmissionTomographyImageStorage,
)
from pynetdicom import AE, evt
from pynetdicom.pdu_primitives import A_ABORT
from pynetdicom.sop_class import (
    Verification, StudyRootQueryRetrieveInformationModelFind as FIND,
    StudyRootQueryRetrieveInformationModelMove as MOVE,
)

from isotome_core.messages import message as _msg
from isotome_pacs.client import PacsError, check_cancel, study_filters, uid, value

DIMSE_PENDING_STATUSES = frozenset({0xFF00, 0xFF01})
DIMSE_SUCCESS_STATUS = 0x0000
DIMSE_WARNING_STATUSES = frozenset({0xB000, 0xB006, 0xB007})

# One C-GET and 120 ordinary storage contexts leave seven of the 128 IDs.
# A peer selects just one syntax per context. Keep the native contexts and
# propose each compressed CT/MR representation separately for mixed series.
_HTJ2K_SYNTAXES = (HTJ2KLossless, HTJ2KLosslessRPCL, HTJ2K)
_GET_HTJ2K_CONTEXTS = (
    *((sop, [syntax]) for sop in (CTImageStorage, MRImageStorage) for syntax in _HTJ2K_SYNTAXES),
    (PositronEmissionTomographyImageStorage, list(_HTJ2K_SYNTAXES)),
)


@dataclass(frozen=True, slots=True)
class DimseEndpoint:
    """Connection & SOP-model target for stateless DIMSE C-ECHO / C-FIND / C-GET operations."""

    host: str
    port: int
    called_ae: str
    calling_ae: str
    timeout_seconds: int = 15
    query_model: str = "study-root"


@lru_cache(maxsize=1)
def _load_extended_dimse_symbols() -> dict[str, Any]:
    from pynetdicom import StoragePresentationContexts, build_role
    from pynetdicom.sop_class import (
        PatientRootQueryRetrieveInformationModelFind,
        PatientRootQueryRetrieveInformationModelGet,
        StudyRootQueryRetrieveInformationModelGet,
    )

    return {
        "StoragePresentationContexts": StoragePresentationContexts,
        "build_role": build_role,
        "PatientRootQueryRetrieveInformationModelFind": PatientRootQueryRetrieveInformationModelFind,
        "PatientRootQueryRetrieveInformationModelGet": PatientRootQueryRetrieveInformationModelGet,
        "StudyRootQueryRetrieveInformationModelFind": FIND,
        "StudyRootQueryRetrieveInformationModelGet": StudyRootQueryRetrieveInformationModelGet,
        "Verification": Verification,
    }


class DimseClient:
    def __init__(self, profile, cancel=None):
        self.profile = profile
        self.cancel = cancel if cancel is not None else Event()

    @contextmanager
    def association(self, model):
        check_cancel(self.cancel)
        ae = AE(ae_title=self.profile.calling_ae)
        ae.add_requested_context(model)
        ae.acse_timeout = ae.dimse_timeout = ae.network_timeout = self.profile.timeout
        ae.connection_timeout = min(self.profile.timeout, 5)
        stopped = Event()
        releasing = Event()
        association = None

        def remember_connection(event):
            nonlocal association
            # EVT_REQUESTED fires before synchronous association negotiation.
            # AE.active_associations only lists already-started threads.
            association = event.assoc

        def watch_cancel():
            while not stopped.wait(.05):
                if self.cancel.is_set():
                    connection = association
                    if connection is None:
                        continue
                    if connection is not None:
                        if connection.is_established and not releasing.is_set() and model in (FIND, MOVE):
                            try:
                                connection.send_c_cancel(1, query_model=model)
                            except (ValueError, RuntimeError):
                                pass
                        connection.abort(block=True)
                        # pynetdicom 3.0.4's blocking get_msg() waits on this
                        # queue even after abort. Wake it so our cancellation
                        # check runs without waiting the full DIMSE timeout.
                        connection.dimse.msg_queue.put((None, None))
                        # ACSE establishment/release waits on a separate queue.
                        # Use its normal abort primitive to wake either phase.
                        connection.dul.to_user_queue.put(A_ABORT())
                    return

        watcher = Thread(target=watch_cancel, daemon=True)
        watcher.start()
        try:
            association = ae.associate(self.profile.host, self.profile.port,
                ae_title=self.profile.called_ae, evt_handlers=[(evt.EVT_REQUESTED, remember_connection)])
            check_cancel(self.cancel)
            if not association.is_established:
                raise PacsError(_msg('dimse.associationFailed'))
            yield association
            check_cancel(self.cancel)
        finally:
            try:
                if association is not None and association.is_established:
                    if self.cancel.is_set():
                        association.abort()
                    else:
                        releasing.set()
                        association.release()
            finally:
                stopped.set()
                watcher.join()
                ae.shutdown()
        check_cancel(self.cancel)

    def _status(self, status, operation):
        check_cancel(self.cancel)
        if status is None or not hasattr(status, 'Status'):
            raise PacsError(_msg('dimse.noResponse', operation=operation))
        code = int(status.Status)
        if code == 0xA801:
            raise PacsError(_msg('dimse.unknownDestination'))
        if code not in (0x0000, 0xFF00, 0xFF01):
            raise PacsError(_msg('dimse.statusFailed', operation=operation, status=f'{code:04X}'))
        return code

    def test_connection(self):
        with self.association(Verification) as association:
            self._status(association.send_c_echo(), 'C-ECHO')
        return _msg('dimse.echoSuccess')

    def _find(self, level, keys, identity, max_results=10000):
        query = Dataset()
        query.SpecificCharacterSet = 'ISO_IR 192'
        query.QueryRetrieveLevel = level
        for key, text in keys.items(): setattr(query, key, text)
        rows, seen, complete = [], set(), False
        with self.association(FIND) as association:
            for status, response in association.send_c_find(query, FIND, msg_id=1):
                code = self._status(status, 'C-FIND')
                if code == 0:
                    complete = True
                    break
                if response is None:
                    raise PacsError(_msg('dimse.invalidResponse'))
                identifier = uid(str(getattr(response, identity, '')))
                if identifier in seen:
                    raise PacsError(_msg('dimse.invalidResponse'))
                for key in ('StudyInstanceUID', 'SeriesInstanceUID'):
                    if keys.get(key) and getattr(response, key, keys[key]) != keys[key]:
                        raise PacsError(_msg('dimse.invalidResponse'))
                seen.add(identifier)
                rows.append(response.to_json_dict())
                if len(rows) > max_results:
                    association.send_c_cancel(1, query_model=FIND)
                    raise PacsError(_msg('dimse.queryLimit', count=max_results))
        if not complete:
            raise PacsError(_msg('dimse.noResponse', operation='C-FIND'))
        return rows

    def studies(self, filters, offset, limit):
        keys = dict(StudyInstanceUID='', PatientName='', PatientID='', StudyDate='',
                    StudyDescription='', AccessionNumber='', ModalitiesInStudy='', NumberOfStudyRelatedSeries='')
        keys.update(study_filters(filters))
        rows = self._find('STUDY', keys, 'StudyInstanceUID')
        rows.sort(key=lambda row: (value(row, '00080020'), value(row, '0020000D')), reverse=True)
        return [dict(uid=value(r,'0020000D'), patientName=value(r,'00100010'), patientId=value(r,'00100020'),
                     date=value(r,'00080020'), description=value(r,'00081030'), modality=value(r,'00080061'),
                     accession=value(r,'00080050'), seriesCount=value(r,'00201206')) for r in rows[offset:offset+limit]]

    def series(self, study, offset, limit):
        rows = self._find('SERIES', dict(StudyInstanceUID=uid(study), SeriesInstanceUID='',
            SeriesDescription='', Modality='', SeriesNumber='', NumberOfSeriesRelatedInstances=''), 'SeriesInstanceUID')
        def order(row):
            try: number = int(value(row, '00200011'))
            except ValueError: number = 0
            return number, value(row, '0020000E')
        rows.sort(key=order)
        return [dict(uid=value(r,'0020000E'), studyUid=study, description=value(r,'0008103E'),
                     modality=value(r,'00080060'), number=value(r,'00200011'), instances=value(r,'00201209'))
                for r in rows[offset:offset+limit]]

    def retrieve_series(self, selections, folder, progress):
        from isotome_pacs.dimse_receiver import MoveReceiver
        expected = {}
        for selection in selections:
            study, series = uid(selection['studyUid']), uid(selection['uid'])
            progress(0, _msg('text.0334'))
            rows = self._find('IMAGE', dict(StudyInstanceUID=study, SeriesInstanceUID=series,
                SOPInstanceUID='', SOPClassUID=''), 'SOPInstanceUID', max_results=100000)
            count = str(selection.get('instances', ''))
            if not rows or (count.isdigit() and int(count) != len(rows)):
                raise PacsError(_msg('text.0335'))
            for row in rows:
                sop = uid(value(row, '00080018'))
                if sop in expected: raise PacsError(_msg('dimse.invalidResponse'))
                expected[sop] = (study, series, value(row, '00080016'))
        with MoveReceiver(self.profile, self.cancel, folder, expected, progress) as receiver:
            for selection in selections:
                check_cancel(self.cancel)
                query = Dataset()
                query.QueryRetrieveLevel = 'SERIES'
                query.StudyInstanceUID, query.SeriesInstanceUID = selection['studyUid'], selection['uid']
                complete = False
                with self.association(MOVE) as association:
                    for status, _ in association.send_c_move(query, self.profile.calling_ae, MOVE, msg_id=1):
                        code = self._status(status, 'C-MOVE')
                        if code == 0:
                            if (int(getattr(status, 'NumberOfFailedSuboperations', 0)) or
                                    int(getattr(status, 'NumberOfWarningSuboperations', 0))):
                                raise PacsError(_msg('dimse.incomplete'))
                            complete = True
                            break
                if not complete: raise PacsError(_msg('dimse.noResponse', operation='C-MOVE'))
            receiver.verify()
        return len(expected)


def status_code(status: Any) -> int | None:
    if status is None:
        return None
    raw = getattr(status, "Status", status)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def format_status(code: int | None) -> str:
    return "no status" if code is None else f"0x{code:04X}"


def suboperation_total(status: Any) -> int:
    if status is None:
        return 0
    total = 0
    for keyword in (
        "NumberOfRemainingSuboperations",
        "NumberOfCompletedSuboperations",
        "NumberOfFailedSuboperations",
        "NumberOfWarningSuboperations",
    ):
        try:
            total += int(getattr(status, keyword, 0) or 0)
        except (TypeError, ValueError):
            continue
    return total


def safe_sop_instance_uid(raw: Any) -> str:
    safe_uid = re.sub(r"[^\d.]", "_", str(raw or "unknown"))
    return safe_uid[:128] or "unknown"


def store_c_get_dataset(event: Any, output_dir: Path, index: int) -> Path:
    dataset = event.dataset
    dataset.file_meta = event.file_meta
    sop_instance_uid = safe_sop_instance_uid(getattr(dataset, "SOPInstanceUID", "unknown"))
    output_path = output_dir / f"IM_{index:04d}_{sop_instance_uid}.dcm"
    dataset.save_as(output_path, enforce_file_format=True)
    return output_path


def _default_ae_factory(calling_ae: str) -> Any:
    return AE(ae_title=calling_ae)


def _associate_endpoint(
    endpoint: DimseEndpoint,
    contexts: Iterable[Any],
    *,
    ae_factory: Callable[[str], Any] | None = None,
    ext_neg: list[Any] | None = None,
    evt_handlers: list[Any] | None = None,
    storage_contexts: Iterable[tuple[str, list[str]]] = (),
) -> Any:
    factory = ae_factory or _default_ae_factory
    try:
        ae = factory(endpoint.calling_ae.strip())
        ae.acse_timeout = endpoint.timeout_seconds
        ae.dimse_timeout = endpoint.timeout_seconds
        ae.network_timeout = endpoint.timeout_seconds
        for context in contexts:
            ae.add_requested_context(context)
        for sop_class, syntaxes in storage_contexts:
            ae.add_requested_context(sop_class, syntaxes)
        return ae.associate(
            endpoint.host.strip(),
            endpoint.port,
            ae_title=endpoint.called_ae.strip(),
            ext_neg=ext_neg,
            evt_handlers=evt_handlers,
        )
    except Exception as exc:
        raise PacsError(f"DIMSE association failed: {exc}") from exc


def dimse_c_echo(
    endpoint: DimseEndpoint,
    *,
    ae_factory: Callable[[str], Any] | None = None,
) -> tuple[bool, int | None, str]:
    symbols = _load_extended_dimse_symbols()
    try:
        association = _associate_endpoint(endpoint, [symbols["Verification"]], ae_factory=ae_factory)
        if not association.is_established:
            return False, None, "DIMSE association was rejected or timed out."
        try:
            status = association.send_c_echo()
            code = status_code(status)
            if code == DIMSE_SUCCESS_STATUS:
                return True, code, "DIMSE C-ECHO succeeded."
            return False, code, f"DIMSE C-ECHO returned {format_status(code)}."
        finally:
            association.release()
    except PacsError as exc:
        return False, None, str(exc)
    except Exception as exc:
        return False, None, f"DIMSE request failed: {exc}"


def dimse_c_find(
    endpoint: DimseEndpoint,
    query_dataset: Dataset,
    *,
    limit: int = 100,
    offset: int = 0,
    ae_factory: Callable[[str], Any] | None = None,
) -> list[Dataset]:
    symbols = _load_extended_dimse_symbols()
    context = (
        symbols["PatientRootQueryRetrieveInformationModelFind"]
        if endpoint.query_model == "patient-root"
        else symbols["StudyRootQueryRetrieveInformationModelFind"]
    )
    association = _associate_endpoint(endpoint, [context], ae_factory=ae_factory)
    if not association.is_established:
        raise PacsError("DIMSE association was rejected or timed out.")
    records: list[Dataset] = []
    matched_count = 0
    try:
        for status, identifier in association.send_c_find(query_dataset, context):
            code = status_code(status)
            if code in DIMSE_PENDING_STATUSES:
                if identifier is None:
                    continue
                if matched_count >= offset and len(records) < limit:
                    records.append(identifier)
                matched_count += 1
                if len(records) >= limit:
                    break
                continue
            if code == DIMSE_SUCCESS_STATUS:
                break
            raise PacsError(f"DIMSE C-FIND returned {format_status(code)}.")
    finally:
        association.release()
    return records


def dimse_c_get_series(
    endpoint: DimseEndpoint,
    *,
    study_instance_uid: str,
    series_instance_uid: str,
    output_dir: Path,
    progress_callback: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    ae_factory: Callable[[str], Any] | None = None,
) -> int:
    # Do not expose a partial series when a later compressed store fails.
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".c-get-", dir=output_dir) as temp:
        staging = Path(temp)
        count = _receive_c_get_series(
            endpoint, study_instance_uid.strip(), series_instance_uid.strip(), staging,
            progress_callback, should_cancel, ae_factory,
        )
        for path in staging.glob("*.dcm"):
            path.replace(output_dir / path.name)
    return count


def _receive_c_get_series(
    endpoint: DimseEndpoint,
    study_instance_uid: str,
    series_instance_uid: str,
    output_dir: Path,
    progress_callback: Callable[[int, int], None] | None,
    should_cancel: Callable[[], bool] | None,
    ae_factory: Callable[[str], Any] | None,
) -> int:
    dataset = Dataset()
    dataset.QueryRetrieveLevel = "SERIES"
    dataset.StudyInstanceUID = study_instance_uid
    dataset.SeriesInstanceUID = series_instance_uid

    symbols = _load_extended_dimse_symbols()
    context = (
        symbols["PatientRootQueryRetrieveInformationModelGet"]
        if endpoint.query_model == "patient-root"
        else symbols["StudyRootQueryRetrieveInformationModelGet"]
    )
    received_count = 0
    expected_total = 0
    seen = set()
    store_failed = False
    completed = False

    def handle_store(event: Any) -> int:
        nonlocal received_count, expected_total, store_failed
        if should_cancel is not None and should_cancel():
            store_failed = True
            return 0xC000
        try:
            item, meta = event.dataset, event.file_meta
            sop = uid(str(item.SOPInstanceUID))
            if (item.StudyInstanceUID != study_instance_uid or item.SeriesInstanceUID != series_instance_uid
                    or item.SOPClassUID != meta.MediaStorageSOPClassUID
                    or sop != meta.MediaStorageSOPInstanceUID or sop in seen):
                store_failed = True
                return 0xA900
            store_c_get_dataset(event, output_dir, received_count + 1)
            seen.add(sop)
            received_count += 1
        except Exception:
            store_failed = True
            return 0xA701
        expected_total = max(expected_total, received_count)
        if progress_callback is not None:
            progress_callback(received_count, expected_total)
        return DIMSE_SUCCESS_STATUS

    storage_contexts = symbols["StoragePresentationContexts"]
    ext_neg = [symbols["build_role"](cx.abstract_syntax, scp_role=True) for cx in storage_contexts]
    association = _associate_endpoint(
        endpoint,
        [context, *(cx.abstract_syntax for cx in storage_contexts)],
        ae_factory=ae_factory,
        ext_neg=ext_neg,
        evt_handlers=[(evt.EVT_C_STORE, handle_store)],
        storage_contexts=_GET_HTJ2K_CONTEXTS,
    )
    if not association.is_established:
        raise PacsError("DIMSE association was rejected or timed out.")
    try:
        for status, _identifier in association.send_c_get(dataset, context):
            code = status_code(status)
            total = suboperation_total(status)
            if total:
                expected_total = max(expected_total, total)
                if progress_callback is not None:
                    progress_callback(received_count, expected_total)
            if code in DIMSE_PENDING_STATUSES:
                continue
            if code == DIMSE_SUCCESS_STATUS:
                completed = not any(getattr(status, name, 0) for name in (
                    "NumberOfRemainingSuboperations", "NumberOfFailedSuboperations", "NumberOfWarningSuboperations",
                ))
                break
            raise PacsError(f"DIMSE C-GET returned {format_status(code)}.")
    finally:
        association.release()

    if should_cancel is not None and should_cancel():
        raise PacsError("PACS download was cancelled.")
    if received_count <= 0:
        raise PacsError("DIMSE C-GET returned no instances for this series.")
    if store_failed or not completed or received_count != expected_total:
        raise PacsError("DIMSE C-GET returned an incomplete series.")
    if progress_callback is not None:
        progress_callback(received_count, max(expected_total, received_count))
    return received_count
