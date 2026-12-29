"""Pure DICOM attribute-level de-identification primitives (PS3.15 helpers, no web dependencies)."""
from __future__ import annotations

from collections.abc import Iterable
import hashlib

from pydicom.dataset import Dataset
from pydicom.multival import MultiValue
from pydicom.sequence import Sequence
from pydicom.tag import Tag

from isotome_core.retained_codes import RetainedCodeGuard

DEIDENTIFY_CLEAR_TAGS_BY_FIELD: dict[str, set[int]] = {
    "patientIdentity": {
        0x00100021,  # Issuer of Patient ID
        0x00100022,  # Type of Patient ID
        0x00100024,  # Issuer of Patient ID Qualifiers Sequence
        0x00101000,  # Other Patient IDs
        0x00101001,  # Other Patient Names
        0x00101005,  # Patient's Birth Name
        0x00101060,  # Patient's Mother's Birth Name
        0x00101080,  # Military Rank
        0x00101081,  # Branch of Service
        0x00101090,  # Medical Record Locator
        0x00102150,  # Country of Residence
        0x00102152,  # Region of Residence
        0x00102154,  # Patient's Telephone Numbers
        0x00102155,  # Patient's Telecom Information
        0x00104000,  # Patient Comments
        0x00101040,  # Patient Address
    },
    "patientDemographics": {
        0x00100030,  # Patient's Birth Date
        0x00100032,  # Patient's Birth Time
        0x00100040,  # Patient's Sex
        0x00101010,  # Patient's Age
        0x00101020,  # Patient's Size
        0x00101030,  # Patient's Weight
        0x00102160,  # Ethnic Group
        0x00102180,  # Occupation
    },
    "accessionInstitution": {
        0x00080050,  # Accession Number
        0x00080080,  # Institution Name
        0x00080081,  # Institution Address
        0x00081040,  # Institutional Department Name
        0x00200010,  # Study ID
        0x00321032,  # Requesting Physician
        0x00321033,  # Requesting Service
    },
    "physiciansOperators": {
        0x00080090,  # Referring Physician's Name
        0x00081048,  # Physician(s) of Record
        0x00081050,  # Performing Physician's Name
        0x00081060,  # Name of Physician(s) Reading Study
        0x00081070,  # Operators' Name
        0x00321070,  # Requested Contrast Agent
    },
    "descriptions": {
        0x00081030,  # Study Description
        0x0008103E,  # Series Description
        0x00181030,  # Protocol Name
        0x00321060,  # Requested Procedure Description
        0x00400254,  # Performed Procedure Step Description
    },
    "deviceInfo": {
        0x00081010,  # Station Name
        0x00081090,  # Manufacturer's Model Name
        0x00181000,  # Device Serial Number
        0x00181020,  # Software Versions
        0x00181050,  # Spatial Resolution
    },
    "datesAndTimes": set(),
    "privateTags": set(),
    "uids": set(),
}

DEIDENTIFY_UID_TAGS: tuple[Tag, ...] = (
    Tag(0x0020000D),  # Study Instance UID
    Tag(0x0020000E),  # Series Instance UID
    Tag(0x00080018),  # SOP Instance UID
)

_PATIENT_NAME_TAG = Tag(0x00100010)
_PATIENT_ID_TAG = Tag(0x00100020)


def build_patient_token(prefix: str, series_id: str) -> str:
    """Derive a deterministic replacement token for an anonymized series."""
    digest = hashlib.sha1(series_id.encode("utf-8")).hexdigest()[:8].upper()
    return f"{prefix}-{digest}"


def walk_datasets(dataset: Dataset) -> Iterable[Dataset]:
    """Yield a dataset and recursively all nested sequence item datasets."""
    yield dataset
    for element in dataset:
        if element.VR != "SQ" or not isinstance(element.value, Sequence):
            continue
        for item in element.value:
            if isinstance(item, Dataset):
                yield from walk_datasets(item)


def remove_private_tags(dataset: Dataset) -> None:
    """Delete all private tags throughout a dataset and its nested sequences."""
    for nested_dataset in walk_datasets(dataset):
        for tag in list(nested_dataset.keys()):
            if Tag(tag).is_private:
                del nested_dataset[tag]


def _clear_if_present(dataset: Dataset, tag: Tag) -> None:
    if tag in dataset:
        dataset[tag].value = [] if dataset[tag].VR == "SQ" else ""


def _replace_if_present(dataset: Dataset, tag: Tag, value: str) -> None:
    if tag in dataset:
        dataset[tag].value = value


def _clear_date_time_elements(dataset: Dataset) -> None:
    for element in dataset:
        if element.VR in {"DA", "DT", "TM"}:
            element.value = ""


def _map_uid_value(value: object, uid_map: dict[str, str]) -> object:
    if isinstance(value, MultiValue):
        return [uid_map.get(str(item), str(item)) for item in value]
    if isinstance(value, (list, tuple)):
        return [uid_map.get(str(item), str(item)) for item in value]
    return uid_map.get(str(value), value)


def _replace_uid_values(dataset: Dataset, uid_map: dict[str, str]) -> None:
    if not uid_map:
        return
    for element in dataset:
        if element.VR != "UI":
            continue
        element.value = _map_uid_value(element.value, uid_map)


def _sync_file_meta(dataset: Dataset, uid_map: dict[str, str]) -> None:
    file_meta = getattr(dataset, "file_meta", None)
    if file_meta is None or not uid_map:
        return
    media_storage_uid = getattr(file_meta, "MediaStorageSOPInstanceUID", None)
    if media_storage_uid:
        file_meta.MediaStorageSOPInstanceUID = uid_map.get(str(media_storage_uid), str(media_storage_uid))


def deidentify_dataset(
    dataset: Dataset,
    *,
    field_keys: Iterable[str],
    patient_token: str,
    uid_map: dict[str, str] | None = None,
    patient_name_replacement: str = "ANONYMIZED",
    code_guard: RetainedCodeGuard | None = None,
) -> None:
    """Apply selected attribute-level de-identification rules to a pydicom Dataset in place."""
    selected = {key for key in field_keys if key in DEIDENTIFY_CLEAR_TAGS_BY_FIELD}
    active_uid_map = uid_map or {}

    if "privateTags" in selected:
        remove_private_tags(dataset)

    guard = code_guard if code_guard is not None else RetainedCodeGuard()
    protected = guard.selected_tags(selected)
    for nested_dataset in walk_datasets(dataset):
        if protected:
            guard.observe(nested_dataset, protected)
        if "patientIdentity" in selected:
            _replace_if_present(nested_dataset, _PATIENT_NAME_TAG, patient_name_replacement)
            _replace_if_present(nested_dataset, _PATIENT_ID_TAG, patient_token)

        if "datesAndTimes" in selected:
            _clear_date_time_elements(nested_dataset)

        for field_key in selected:
            for tag in DEIDENTIFY_CLEAR_TAGS_BY_FIELD[field_key]:
                _clear_if_present(nested_dataset, Tag(tag))

        if "uids" in selected:
            _replace_uid_values(nested_dataset, active_uid_map)

    # PS3.3 C.7.1.1: attribute selection alone does not establish pixel de-identification.
    for keyword in ("PatientIdentityRemoved", "DeidentificationMethod", "DeidentificationMethodCodeSequence"):
        dataset.pop(keyword, None)
    if protected:
        for element in dataset.iterall():
            guard.check(element)
    if "uids" in selected:
        _sync_file_meta(dataset, active_uid_map)
