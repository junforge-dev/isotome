"""Image metadata de-identification; never claims to clean burned-in pixels.

The Basic Profile table is applied recursively, with conservative removal of
private/unknown attributes, free text, overlays, original attributes and icons.
Ambiguous actions use a dummy (D), empty value (Z), or UID mapping (U) to retain
required attributes where possible. This is not an IOD conformance validator.
"""
from functools import lru_cache

from isotome_core.messages import message as _msg

from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import UID, PYDICOM_IMPLEMENTATION_UID, generate_uid

from isotome_core.confidentiality_profile import BASIC_PROFILE_ACTIONS
from isotome_core.encoded_metadata import check_encoded_metadata
from isotome_core.image_facts import pixel_identity_flag
from isotome_core.errors import IsotomeValueError
from isotome_core.retained_codes import RetainedCodeGuard
from isotome_core.patient_identity import (
    PatientEvidence, can_link_patient_across_studies, is_linkable_uid, patient_id_scope,
)


# Plane layout attributes in repeating groups, including retired plane
# counts, origins and storage locations. Labels alone are metadata.
_OVERLAY_LAYOUT = frozenset({
    0x0010, 0x0011, 0x0012, 0x0015, 0x0040, 0x0050, 0x0051, 0x0052,
    0x0069, 0x0100, 0x0102, 0x0110, 0x0200,
})


def _check_pixel_declarations(dataset):
    # PS3.3 C.7.6.1: both are optional, single-valued YES/NO codes.
    # Retaining arbitrary CS text (also in nested references) can itself
    # identify a person. Never infer NO from a missing or empty declaration.
    for tag in (0x00280301, 0x00280302):
        if tag not in dataset:
            continue
        element = dataset[tag]
        value = element.value
        if element.VR != "CS" or not (element.is_empty or (
                isinstance(value, str) and value.strip(" ").upper() in {"YES", "NO", ""})):
            raise IsotomeValueError("export.pixelDeclaration")


def check_pixel_identity(dataset):
    if pixel_identity_flag(dataset, "BurnedInAnnotation") == "YES":
        raise ValueError(_msg('text.0155'))
    if pixel_identity_flag(dataset, "RecognizableVisualFeatures") == "YES":
        raise ValueError(_msg('text.0156'))
    _check_pixel_declarations(dataset)
    # PS3.3 C.9.2 stores an overlay separately with one allocated bit at
    # position zero. Damaged legacy images may lack either or both markers.
    # Stripping the overlay tags would leave its text in untouched Pixel Data.
    groups = {tag.group for tag in dataset.keys()
              if 0x6000 <= tag.group <= 0x60FE and not tag.is_private and tag.element in _OVERLAY_LAYOUT}
    for group in groups:
        data = dataset.get((group, 0x3000))
        bits = dataset.get((group, 0x0100))
        position = dataset.get((group, 0x0102))
        if (data is None or data.is_empty
                or (bits is not None and bits.value != 1)
                or (position is not None and position.value != 0)):
            raise ValueError(_msg('text.0157'))
    sop_class = UID(str(getattr(dataset, "SOPClassUID", "")))
    if "Image Storage" not in sop_class.name:
        raise ValueError(_msg('text.0158'))


_REMOVE = {
    "IssuerOfPatientID", "IssuerOfPatientIDQualifiersSequence", "TypeOfPatientID",
    "OriginalAttributesSequence", "EncryptedAttributesSequence", "DigitalSignaturesSequence",
    "MACParametersSequence", "IconImageSequence", "DataSetTrailingPadding",
    "ReferencedPatientPhotoSequence", "DeidentificationMethodCodeSequence",
    # PS3.3 10.7 requires a description if the optional calibration type is
    # retained. Do not substitute a privacy placeholder for the reference.
    "PixelSpacingCalibrationType", "PixelSpacingCalibrationDescription",
}
_FREE_TEXT_VRS = {"LO", "LT", "SH", "ST", "UC", "UR", "UT"}
# DICOM PS3.3 C.11.1.1.2 permits other values. Restrict passthrough to
# technical terms and common quantitative units, never arbitrary LO/SH text.
_KNOWN_UNITS = frozenset({
    "OD", "HU", "US", "MGML", "Z_EFF", "ED", "EDW", "HU_MOD", "PCT",
    "10^-2 Z_EFF", "10^-2Z_EFF", "10^-2ED", "10^-3EDW", "10^-2MGML", "10^-1 PCT", "10^-1PCT",
    "UNSPECIFIED", "a.u.", "1", "%", "mg/mL", "mg/ml", "g/mL", "g/ml", "mg/cm3",
    "[hnsf'U]", "[arb'U]", "10*23/ml", "10*23/mL", "{ratio}",
    "s", "ms", "Hz", "1/s", "s-1", "mm", "mm/s", "cm/s", "mm2/s", "mm^2/s", "ADC",
    "BQML", "GML", "CNTS", "CPS", "Bq/ml", "Bq/mL", "kBq/ml", "kBq/mL",
    "SUV", "SUVBW", "SUVbw", "SUVlbm", "SUVbsa", "SUL",
})
_KNOWN_LUT_LABELS = _KNOWN_UNITS | {
    "VMI", "EFF_ATOMIC_NUM", "ELECTRON_DENSITY", "MAT_SPECIFIC",
    "MAT_REMOVED", "MAT_FRACTIONAL", "MAT_VALUE_BASED", "MAT_MODIFIED",
}
_CODE_VALUES = ("CodeValue", "LongCodeValue", "URNCodeValue")
_CODE_FIELDS = {*_CODE_VALUES, "CodingSchemeDesignator", "CodeMeaning"}
# Exact technical identifiers only. Other vendor kernels retain their grouping
# via a session-local alias, including within a multi-valued reconstruction.
_KNOWN_KERNELS = {"STANDARD", "BONE", "BONEPLUS", "SOFT", "LUNG", "DETAIL", "EDGE"} | {
    f"B{level}{suffix}" for level in range(10, 100, 10) for suffix in ("", "f", "s")
}
# Assigned CID rows of DICOM PS3.6 2026d, Table A-3. Gaps, placeholders,
# private roots and appended UID components must take the ordinary UID map.
# https://dicom.nema.org/medical/dicom/2026d/output/chtml/part06/chapter_A.html#table_A-3
_STANDARD_CONTEXT_UIDS = frozenset(
    f"1.2.840.10008.6.1.{n}"
    for first, last in ((1, 638), (735, 761), (763, 836), (838, 874), (876, 887),
                        (889, 927), (930, 944), (947, 954), (956, 973), (975, 1572))
    for n in range(first, last + 1)
)


@lru_cache(maxsize=1)
def _standard_meanings():
    # pydicom's pinned DICOM vocabulary is local and independent of the file.
    from pydicom.sr.codedict import CONCEPTS
    meanings = {}
    for scheme, concepts in CONCEPTS.items():
        for alternatives in concepts.values():
            for value, (meaning, _) in alternatives.items():
                if len(meaning) <= 64:
                    meanings.setdefault((scheme, value), meaning)
    # Preserve the case-sensitive activity scales and alternate spelling of
    # milliliters used by the quantitative reader. A vendor's CodeMeaning is
    # never a source for this table, even when the unit is recognized.
    for prefix in ("", "k", "m", "M"):
        for suffix in ("/ml", "/mL", ".ml-1", ".mL-1"):
            code = prefix + "Bq" + suffix
            meanings.setdefault(("UCUM", code), code)
    for code in ("g/ml{SUVbw}", "cm2/ml{SUVbsa}", "g/ml{SUVlbm(Janma)}",
                 "g/ml{SUVlbm}", "g/ml{SUVlbm(James128)}", "g/ml{SUVibw}",
                 "mg/ml", "10*23/ml"):
        meanings.setdefault(("UCUM", code.replace("/ml", "/mL")), meanings.get(("UCUM", code), code))
    for code in ("%{ID}/g", "%ID/g"):
        meanings.setdefault(("UCUM", code), "Percent injected dose per gram")
    return meanings


def _short_id(mapping, value, prefix):
    if not value:
        return ""
    if value not in mapping:
        mapping[value] = f"{prefix}{len(mapping) + 1}"
    return mapping[value]


def _study_key(study, series, sop):
    if study:
        return ("study", str(study)) if is_linkable_uid(study) else ("unverified", str(study))
    if series:
        return "series", str(series)
    return "instance", str(sop or generate_uid())


class Anonymizer:
    """One mapping per export preserves all in-series instance references."""

    def __init__(self):
        self._code_guard = RetainedCodeGuard()
        self._uids = {}
        self._stacks = {}
        self._kernels = {}
        self._units = {}
        self._lut_labels = {}
        self._codes = {}
        self._patients = {}
        self._study_owners = {}
        self._unverified_studies = {}
        self._study_ids = {}
        self._shared_ids = set()
        self.patient_id = self._new_patient_id()

    @staticmethod
    def _new_patient_id():
        return "ANON-" + generate_uid().split(".")[-1][-16:]

    def _observe(self, study, series, pid, issuer, scope, name):
        # A reused malformed UID would be remapped to one valid-looking UID
        # by _clean. A second series cannot safely inherit that association.
        if study[0] == "unverified":
            series = str(series or "")
            if self._unverified_studies.setdefault(study, series) != series:
                raise IsotomeValueError("import.conflictingSeries")
        if scope is None:
            raise IsotomeValueError("import.conflictingSeries")
        if study not in self._study_owners:
            self._study_owners[study] = PatientEvidence()
        owner = self._study_owners[study]
        owner.add(pid, issuer, scope, name)
        return owner

    def register_instance(self, instance):
        """Preflight a scanned batch before assigning any pseudonyms."""
        self._code_guard.remember(instance.patient_id)
        self._code_guard.remember(instance.patient_name, name=True)
        study = _study_key(instance.study_instance_uid, instance.series_instance_uid, instance.sop_instance_uid)
        self._observe(study, instance.series_instance_uid, instance.patient_id, instance.patient_id_issuer,
                      instance.patient_id_scope, instance.patient_name)

    def register_patient(self, dataset):
        """Preflight a header. No source dataset is retained or modified."""
        self._code_guard.observe(dataset)
        study = _study_key(dataset.get("StudyInstanceUID"), dataset.get("SeriesInstanceUID"),
                           dataset.get("SOPInstanceUID"))
        owner = self._observe(study, dataset.get("SeriesInstanceUID"), str(dataset.get("PatientID") or ""),
                              str(dataset.get("IssuerOfPatientID") or ""), patient_id_scope(dataset),
                              str(dataset.get("PatientName") or ""))
        return study, owner

    def _anonymous_patient(self, dataset):
        # A study has one patient. Only complete, matching evidence can link
        # two studies. Missing values must never bridge different authorities.
        study, owner = self.register_patient(dataset)
        key = owner.identity
        if study in self._study_ids:
            alias = self._study_ids[study]
            if not owner.complete and self._patients.get(key) == alias:
                # Streaming users may not have preflighted the batch. Do not
                # silently change an identity already assigned across studies.
                if alias in self._shared_ids:
                    raise IsotomeValueError("import.conflictingSeries")
                del self._patients[key]
            return alias
        link = owner.complete and study[0] == "study" and can_link_patient_across_studies(*key[:3])
        if link and key in self._patients:
            alias = self._patients[key]
            self._shared_ids.add(alias)
        else:
            alias = self._new_patient_id() if self._study_ids else self.patient_id
            if link:
                self._patients[key] = alias
        self._study_ids[study] = alias
        return alias

    def uid(self, value):
        value = str(value)
        if not value:
            return ""
        if value not in self._uids:
            self._uids[value] = generate_uid()
        return self._uids[value]

    def _dummy(self, element):
        vr = element.VR
        if vr == "SQ":
            # Keep item structure and apply the same rules to every nested tag.
            for item in element.value:
                self._clean(item)
            return element.value or [Dataset()]
        if vr == "UI":
            return self.uid(element.value) or generate_uid()
        if vr == "DA":
            return "19000101"
        if vr == "DT":
            return "19000101000000"
        if vr == "TM":
            return "000000"
        if vr == "AS":
            return "000Y"
        if vr in {"DS", "IS"}:
            return "0"
        if vr in {"US", "SS", "UL", "SL", "UV", "SV", "FL", "FD", "AT"}:
            return 0
        if vr in {"OB", "OW", "OF", "OD", "OL", "OV", "UN"}:
            return b"\0\0"
        return "ANONYMIZED"

    def _clean_code(self, dataset):
        fields = [key for key in _CODE_VALUES if key in dataset]
        if not fields and "CodeMeaning" not in dataset:
            return
        scheme = str(dataset.get("CodingSchemeDesignator", ""))
        values = tuple(str(dataset[key].value) for key in fields)
        meaning = _standard_meanings().get((scheme, values[0])) if len(values) == 1 else None
        # The source's descriptive text and version are unconstrained strings.
        dataset.pop("CodingSchemeVersion", None)
        if meaning is not None:
            dataset.CodeMeaning = meaning
        else:
            for key in fields:
                del dataset[key]
            dataset.CodeValue = _short_id(self._codes, (scheme, tuple(fields), values), "C")
            dataset.CodingSchemeDesignator = "99VOXPLANE"
            dataset.CodeMeaning = "Anonymized code"

    def _clean(self, dataset, *, root=False):
        # Only the root pixels passed the source checks. A retained reference
        # must not carry an unchecked image. Discarded icons never reach here.
        if not root:
            if any(tag in dataset for tag in (0x7FE00010, 0x7FE00008, 0x7FE00009)):
                raise IsotomeValueError("export.pixelLength")
            _check_pixel_declarations(dataset)
            self._code_guard.observe(dataset)
        # (0028,2000) is opaque to ordinary DICOM text cleaning. An ICC
        # description may identify its source, while dropping the profile can
        # change the colors. Check every retained item, not discarded icons.
        if "ICCProfile" in dataset and not dataset["ICCProfile"].is_empty:
            raise IsotomeValueError("export.colorProfile")
        self._clean_code(dataset)
        for element in list(dataset):
            tag, keyword = element.tag, element.keyword
            if (tag.is_private or not keyword or tag.element == 0x0000
                    or 0x5000 <= tag.group <= 0x50FF or 0x6000 <= tag.group <= 0x60FF
                    or keyword in _REMOVE):
                del dataset[tag]
                continue
            action = BASIC_PROFILE_ACTIONS.get(int(tag), "")
            if action == "X":
                del dataset[tag]
            elif "U" in action:
                if element.VR == "SQ":
                    for item in element.value:
                        self._clean(item)
                elif element.VR == "UI":
                    element.value = ([self.uid(value) for value in element.value]
                                     if element.VM > 1 else self.uid(element.value))
            elif "D" in action:
                element.value = self._dummy(element)
            elif "Z" in action:
                element.value = [] if element.VR == "SQ" else ""
            elif element.VR == "SQ":
                for item in element.value:
                    self._clean(item)
            elif keyword == "StackID":
                element.value = _short_id(self._stacks, str(element.value or ""), "S")
            elif keyword in {"RescaleType", "ModalityLUTType"}:
                unit = str(element.value or "").strip()
                # Collapsing unknown scales to US (unspecified) can make a
                # previously ineligible mixed CT stack appear reconstructible.
                if unit not in _KNOWN_UNITS and unit.upper() not in {"HU", "US", "UNSPECIFIED"}:
                    element.value = _short_id(self._units, unit, "ANON_UNIT_")
            elif keyword == "LUTLabel":
                label = str(element.value or "").strip()
                if label not in _KNOWN_LUT_LABELS:
                    element.value = _short_id(self._lut_labels, label, "LUT_")
            elif keyword == "ConvolutionKernel":
                kernels = element.value if element.VM > 1 else [element.value]
                element.value = [v if v in _KNOWN_KERNELS else _short_id(self._kernels, v, "K")
                                 for v in kernels]
            elif keyword == "ContextUID" and str(element.value) in _STANDARD_CONTEXT_UIDS:
                continue
            elif keyword in _CODE_FIELDS and "CodeMeaning" in dataset:
                # Only the controlled values produced in _clean_code reach here.
                continue
            elif element.VR == "UI":
                # Preserve semantic UIDs; remap every identity/reference UID,
                # including tags newer than the bundled profile table.
                if not (keyword.endswith("SOPClassUID") or keyword in {"TransferSyntaxUID", "CodingSchemeUID"}):
                    element.value = ([self.uid(value) for value in element.value]
                                     if element.VM > 1 else self.uid(element.value))
            elif element.VR in {"PN", "DA", "DT", "TM", "AS", "AE"}:
                element.value = ""
            elif element.VR in _FREE_TEXT_VRS:
                element.value = "ANONYMIZED"
            else:
                self._code_guard.check(element)

    def apply(self, dataset):
        check_pixel_identity(dataset)
        check_encoded_metadata(dataset)
        patient_id = self._anonymous_patient(dataset)
        transfer_syntax = dataset.file_meta.TransferSyntaxUID
        self._clean(dataset, root=True)
        dataset.PatientName = "ANONYMOUS"
        dataset.PatientID = patient_id
        dataset.PatientIdentityRemoved = "YES"
        dataset.DeidentificationMethod = "VoxPlane metadata de-identification; pixels unchanged"
        dataset.preamble = b"\0" * 128
        dataset.file_meta = FileMetaDataset()
        dataset.file_meta.TransferSyntaxUID = transfer_syntax
        dataset.file_meta.MediaStorageSOPClassUID = dataset.SOPClassUID
        dataset.file_meta.MediaStorageSOPInstanceUID = dataset.SOPInstanceUID
        dataset.file_meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID
        dataset.file_meta.ImplementationVersionName = "QTDICOM_EXPORT"
        return dataset
