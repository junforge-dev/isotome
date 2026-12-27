"""DICOM patient ID namespaces. Keep assigning authorities out of display text."""
from unicodedata import normalize

from isotome_core.errors import IsotomeValueError


# No additional qualifiers is the usual, valid case. None means ambiguous.
PatientScope = tuple[tuple[str, str | tuple[str, ...]], ...] | None


# Exact markers only. A generated pseudonym with a unique suffix or a
# nonzero identifier with leading zeros is still useful evidence.
_PLACEHOLDER_IDS = frozenset({
    "unknown", "anonymous", "anon", "deidentified", "de-identified", "n/a", "none", "null", "-", "?",
    "未知", "匿名", "不详", "未提供", "desconhecido", "anônimo", "anónimo",
})


def is_linkable_patient_id(value: str | None) -> bool:
    """Whether the ID can contribute to a match across studies, subject to its issuer."""
    number = (value or "").strip()
    return bool(number.strip("0")) and normalize("NFC", number).casefold() not in _PLACEHOLDER_IDS


def is_linkable_uid(value: str | None) -> bool:
    """Exclude missing, malformed and all-zero identifiers from automatic matches."""
    if not isinstance(value, str):
        return False
    uid = value.strip()
    if "." not in uid or not uid.strip("0.") or not uid.isascii():
        return False
    from pydicom.config import IGNORE
    from pydicom.uid import UID
    return UID(uid, validation_mode=IGNORE).is_valid


def can_link_patient_across_studies(patient_id: str, issuer: str, scope: PatientScope) -> bool:
    """Require a usable ID and an assigning domain before comparing study owners.

    Matching values still need to be checked by the caller. An identifier type
    alone (for instance TEXT) does not specify who assigned the identifier.
    """
    if scope is None or not is_linkable_patient_id(patient_id):
        return False
    for key, authority in scope:
        if key == "UniversalEntityID":
            if not isinstance(authority, tuple) or len(authority) != 2:
                return False
            scheme, identifier = authority
            if not is_linkable_patient_id(scheme) or not is_linkable_patient_id(identifier):
                return False
            return scheme != "ISO" or is_linkable_uid(identifier)
    return is_linkable_patient_id(issuer)


def _text(dataset, keyword):
    value = dataset.get(keyword)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Invalid identifier field")
    return value.strip()


def patient_id_scope(dataset) -> PatientScope:
    """PS3.3 10.15. Assigning facility and translated code labels are not identifiers."""
    keys = dataset.keys()
    if 0x00100024 not in keys and 0x00100022 not in keys:
        return ()
    try:
        return _qualifiers(dataset)
    except ValueError:
        return None


def _qualifiers(dataset):
    from pydicom.sequence import Sequence

    parts = []
    kind = _text(dataset, "TypeOfPatientID").upper()
    if kind:
        parts.append(("TypeOfPatientID", kind))
    qualifiers = dataset.get("IssuerOfPatientIDQualifiersSequence")
    if not qualifiers:
        return tuple(parts)
    if not isinstance(qualifiers, Sequence) or len(qualifiers) != 1:
        return None
    item = qualifiers[0]
    universal = _text(item, "UniversalEntityID")
    scheme = _text(item, "UniversalEntityIDType").upper()
    if bool(universal) != bool(scheme):
        return None
    if universal:
        parts.append(("UniversalEntityID", (scheme, universal)))
    if identifier := _text(item, "IdentifierTypeCode"):
        parts.append(("IdentifierTypeCode", identifier))
    for keyword in ("AssigningJurisdictionCodeSequence", "AssigningAgencyOrDepartmentCodeSequence"):
        codes = item.get(keyword)
        if not codes:
            continue
        if not isinstance(codes, Sequence) or len(codes) != 1:
            return None
        code = codes[0]
        values = [_text(code, k) for k in ("CodeValue", "LongCodeValue", "URNCodeValue")]
        coding_scheme = _text(code, "CodingSchemeDesignator")
        if sum(map(bool, values)) != 1 or not (values[2] or coding_scheme):
            return None
        parts.append((keyword, (coding_scheme, _text(code, "CodingSchemeVersion"), next(filter(None, values)))))
    return tuple(parts)


class PatientEvidence:
    """Check all populated values, including ones after a missing first value."""

    def __init__(self):
        self._values = {}
        self._names = set()
        self._missing_id = False
        self.identity = None
        self.complete = True

    def add(self, patient_id, issuer, scope, name):
        pid, issuer = patient_id.strip(), issuer.strip()
        # PS3.3 C.7.1.1 makes the type optional. An absent type cannot
        # contradict an explicit one, or confirm the type of another study.
        identity = (pid, issuer, scope, name.strip())
        if self.identity is None:
            self.identity = identity
        if scope is None or self.identity != identity:
            self.complete = False
        for key, value in (("PatientID", pid), ("IssuerOfPatientID", issuer), *(scope or ())):
            if value and self._values.setdefault(key, value) != value:
                raise IsotomeValueError("import.conflictingSeries")
        self._missing_id |= not is_linkable_patient_id(pid)
        if name.strip():
            self._names.add(name.strip())
        # Permit spelling changes within a known ID, but do not automatically
        # join such a study with another patient's images.
        if self._missing_id and len(self._names) > 1:
            raise IsotomeValueError("import.conflictingSeries")
