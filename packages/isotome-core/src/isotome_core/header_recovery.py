"""Path-free evidence from individually readable fields of a failed DICOM header."""
from functools import partial
from hashlib import sha256
import json
import re

from isotome_core.utils import _as_float, _as_float_tuple, _as_int


def _text(value):
    return (value.strip() or None) if isinstance(value, str) else None


def _vector(value, *, size):
    vector = _as_float_tuple(value, expected_length=size)
    # DICOM DS can encode the same coordinate as 0, -0, or 0.00.
    return tuple(number or 0.0 for number in vector) if vector else None


# Stable v1 bit order. Explicit temporal IDs distinguish phases at identical
# positions. No patient fields, geometry or private strings are persisted.
_FIELDS = (
    ("ImagePositionPatient", "image_position_patient", partial(_vector, size=3)),
    ("InstanceNumber", "instance_number", _as_int),
    ("ImageOrientationPatient", "image_orientation_patient", partial(_vector, size=6)),
    ("FrameOfReferenceUID", "frame_of_reference_uid", _text),
    ("SOPClassUID", "sop_class_uid", _text),
    ("NumberOfFrames", "number_of_frames", _as_int),
    ("TemporalPositionIdentifier", None, _as_int),
    ("TemporalPositionIndex", None, _as_int),
    ("AcquisitionNumber", None, _as_int),
    ("TriggerTime", None, _as_float),
    ("PatientID", "patient_id", _text),
    ("IssuerOfPatientID", "patient_id_issuer", _text),
)
# Append the optional qualifier without renumbering any v1 field bits.
_SCOPE = 1 << len(_FIELDS)
_DIGEST = re.compile("[0-9a-f]{64}")
_OBSERVATION = re.compile(r"[0-9a-f]{64}:1:([0-9a-f]{4}):[0-9a-f]{64}")


def valid_observation(value, *, require_header=False):
    """Accept legacy observations for collision detection, never as repair proof."""
    if not isinstance(value, str):
        return False
    if not require_header and _DIGEST.fullmatch(value):
        return True
    match = _OBSERVATION.fullmatch(value)
    if not match:
        return False
    mask = int(match[1], 16)
    return mask < 2 * _SCOPE and bool(mask & 3)


def _stamp(key, mask, fields):
    # Bind the field hash to this observation, not to an independent patient key.
    payload = json.dumps([key, mask, fields], separators=(",", ":"), allow_nan=False)
    return f"{key}:1:{mask:04x}:{sha256(payload.encode()).hexdigest()}"


def observe_header(key, read, *, scope=()):
    if scope is None:
        return key  # Malformed authority cannot authorize a replacement.
    fields = []
    mask = 0
    for index, (keyword, _, parse) in enumerate(_FIELDS):
        raw = read(keyword)
        try:
            value = parse(raw)
        except (OverflowError, TypeError, ValueError):
            continue
        if value is not None:
            fields.append(value)
            mask |= 1 << index
    if scope:
        fields.append(scope)
        mask |= _SCOPE
    # Orientation or a frame of reference alone identifies no particular slice.
    return _stamp(key, mask, fields) if mask & 3 else key


def matches_header(instance, observation):
    if not valid_observation(observation, require_header=True):
        return False
    key, _, bits, _ = observation.split(":")
    mask = int(bits, 16)
    fields = []
    for index, (keyword, attr, parse) in enumerate(_FIELDS):
        if mask & (1 << index):
            raw = getattr(instance, attr) if attr else instance.phase_value(keyword)
            fields.append(parse(raw))
    scope = instance.patient_id_scope
    if scope is None or bool(mask & _SCOPE) != bool(scope):
        return False
    if scope:
        fields.append(scope)
    return _stamp(key, mask, fields) == observation


def coalesce_observations(entries):
    """A reread can extend an old workspace digest with fields of that exact file."""
    legacy = {(*item[:-1], item[-1][:64]) for item in entries if len(item[-1]) > 64}
    return entries - legacy if legacy else entries
