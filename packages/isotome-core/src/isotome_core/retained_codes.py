"""Reject identifying values repeated in retained DICOM Code Strings.

A technical code can affect interpretation. Never replace it with a made-up
value, and never include its contents in a diagnostic. This is a collision
check against known input identifiers, not a classifier of arbitrary text.
"""
from __future__ import annotations

import re
from unicodedata import normalize

from pydicom.datadict import dictionary_VR, tag_for_keyword
from pydicom.multival import MultiValue

from isotome_core.errors import IsotomeValueError

_FIELDS = {
    "patientIdentity": ("PatientID", "OtherPatientIDs", "PatientName", "OtherPatientNames",
                        "PatientBirthName", "PatientMotherBirthName", "MedicalRecordLocator"),
    "accessionInstitution": ("AccessionNumber", "StudyID", "RequestingPhysician"),
    "physiciansOperators": ("ReferringPhysicianName", "PerformingPhysicianName",
                            "NameOfPhysiciansReadingStudy", "OperatorsName", "PhysiciansOfRecord"),
    "patientDemographics": ("PatientBirthDate",),
    "datesAndTimes": ("PatientBirthDate",),
}
_TAGS = {key: frozenset(tag_for_keyword(field) for field in fields) for key, fields in _FIELDS.items()}
_ALL = frozenset().union(*_TAGS.values())
_SEPARATORS = re.compile(r"[\W_]+")

# Exact technical meanings, only in the slots defined by PS3.3 C.7.3.1.1.2
# and C.8.16 (Table C.8-129). Public teaching data can use these as names.
# Neither a suffix nor a different field inherits the exception.
_POSITIONS = frozenset(
    orientation + posture
    for orientation in ("HF", "FF", "LF", "RF", "AF", "PF")
    for posture in ("S", "P", "DR", "DL")
) | {"HFV", "HFI", "FFV", "FFI"}
_TYPE_THREE = frozenset({
    "ANGIO", "CARDIAC", "CARDIAC_GATED", "CARDRESP_GATED", "DYNAMIC", "FLUOROSCOPY",
    "LOCALIZER", "MOTION", "PERFUSION", "PRE_CONTRAST", "POST_CONTRAST", "RESP_GATED",
    "REST", "STATIC", "STRESS", "VOLUME", "NON_PARALLEL", "PARALLEL", "WHOLE_BODY",
})
_LABELLED = re.compile(r"(?:mrn|pid|id|acc)(\d{1,4})$")


def _standard_term(tag, values, index, value):
    if tag == 0x00185100:  # Patient Position
        return len(values) == 1 and value in _POSITIONS
    if tag in (0x00080008, 0x00089007):  # Image Type, Frame Type
        return (index == 2 and len(values) == 4 and value in _TYPE_THREE
                and values[0] in ("ORIGINAL", "DERIVED", "MIXED") and values[1] == "PRIMARY")
    return False


def _compact(value: str) -> str:
    return _SEPARATORS.sub("", normalize("NFKC", value).casefold())


def _values(value):
    return value if isinstance(value, (MultiValue, tuple, list)) else (value,)


class RetainedCodeGuard:
    """One per export. A later instance may supply evidence for an earlier one."""

    def __init__(self):
        self._identifiers: set[str] = set()
        self._retained: set[str] = set()
        self._seen: set[str] = set()

    @staticmethod
    def selected_tags(fields):
        return frozenset().union(*(_TAGS[key] for key in fields if key in _TAGS))

    def _remember(self, key: str):
        if not key:
            return
        if key in self._retained:
            raise IsotomeValueError("export.identifyingCode")
        self._identifiers.add(key)

    def remember(self, value, *, name=False):
        for item in _values(value):
            if not item:
                continue
            text = str(item)
            for group in text.split("=") if name else (text,):
                self._remember(_compact(group))
                if name:
                    for part in group.split("^"):
                        key = _compact(part)
                        # Do not turn initials into matches for laterality or orientation.
                        if len(key) >= 4:
                            self._remember(key)

    def observe(self, dataset, tags=_ALL):
        # Read the unmodified tree first. An identifier inside a removed
        # sequence can also occur in a code retained in a different file.
        # Only the identifiers are evidence here, never the discarded codes.
        for element in dataset.iterall():
            if element.tag in tags:
                self.remember(element.value, name=element.VR == "PN")

    def check(self, element):
        if element.VR != "CS":
            # A wrong explicit VR must not hide a retained standard code field.
            if element.tag.is_private or element.is_empty:
                return
            try:
                prescribed = dictionary_VR(element.tag)
            except KeyError:
                return
            if prescribed == "CS":
                raise IsotomeValueError("export.identifyingCode")
            return
        values = _values(element.value)
        for index, value in enumerate(values):
            if not value:
                continue
            if not isinstance(value, str) or len(value) > 16:
                raise IsotomeValueError("export.identifyingCode")
            if value in self._seen or _standard_term(element.tag, values, index, value):
                continue
            code = _compact(value)
            candidates = {code}
            # A CS value is at most 16 characters. Match delimited tokens and
            # longer IDs with a vendor prefix, without a scan over all patients.
            candidates.update(part for part in _SEPARATORS.split(value.casefold()) if len(part) >= 3)
            if labelled := _LABELLED.fullmatch(code):
                candidates.add(labelled.group(1))
            candidates.update(code[i:j] for i in range(len(code) - 4) for j in range(i + 5, len(code) + 1))
            if not self._identifiers.isdisjoint(candidates):
                raise IsotomeValueError("export.identifyingCode")
            self._retained.update(candidates)
            self._seen.add(value)
