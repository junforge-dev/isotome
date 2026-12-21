"""DICOM patient ID namespaces. Keep assigning authorities out of display text."""
from isotome_core.errors import IsotomeValueError


# No additional qualifiers is the usual, valid case. None means ambiguous.
PatientScope = tuple[tuple[str, str | tuple[str, ...]], ...] | None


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
    if kind and kind != "TEXT":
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
        if self.identity is None:
            self.identity = (pid, issuer, scope)
        if scope is None or self.identity != (pid, issuer, scope):
            self.complete = False
        if pid and scope is not None and (not scope or scope[0][0] != "TypeOfPatientID"):
            # PS3.3 C.7.1.1 defines TEXT as the default when a Patient ID is present.
            scope = (("TypeOfPatientID", "TEXT"), *scope)
        for key, value in (("PatientID", pid), ("IssuerOfPatientID", issuer), *(scope or ())):
            if value and self._values.setdefault(key, value) != value:
                raise IsotomeValueError("import.conflictingSeries")
        self._missing_id |= not pid
        if name.strip():
            self._names.add(name.strip())
        # Transliteration is allowed only for a single known ID.
        if self._missing_id and len(self._names) > 1:
            raise IsotomeValueError("import.conflictingSeries")
