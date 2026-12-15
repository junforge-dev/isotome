"""Shared low-level coercion, file safety, and CSV formatting helpers."""
from __future__ import annotations

import math
from math import isfinite
import os
from pathlib import Path
import tempfile
from typing import Any

MAX_MASK_VOXELS = 512 * 1024**2


def _as_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def _as_float_tuple(
    value: Any,
    *,
    expected_length: int,
) -> tuple[float, ...] | None:
    if value is None or isinstance(value, (str, bytes)):
        return None
    try:
        values = tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return None
    if len(values) != expected_length:
        return None
    if not all(isfinite(item) for item in values):
        return None
    return values


def _transfer_syntax_name(dataset: Any) -> str:
    file_meta = getattr(dataset, "file_meta", None)
    transfer_syntax_uid = getattr(file_meta, "TransferSyntaxUID", None)
    if transfer_syntax_uid is None:
        return ""
    return getattr(transfer_syntax_uid, "name", str(transfer_syntax_uid))


def _display_text(value: str | None) -> str:
    if value is None:
        return "--"
    text = str(value).strip()
    return text or "--"


def _display_number(value: float | int | None, precision: int | None = 2) -> str:
    if value is None:
        return "--"
    number = float(value)
    if not isfinite(number):
        return "--"
    if number.is_integer():
        return str(int(number))
    if precision is None:
        return str(number)
    text = f"{number:.{precision}f}"
    return text.rstrip("0").rstrip(".") if precision > 0 else text


def atomic_write(path, data, *, before_replace=None):
    """Flush a sibling file, optionally validate, then replace the destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".isotome-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if before_replace is not None:
            before_replace()
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def csv_cell(value, *, decimal_places=None):
    """Format a scalar cell cleanly and neutralize CSV formula prefixes."""
    if value is None or isinstance(value, float) and not math.isfinite(value):
        return ""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and decimal_places is not None:
        from isotome_core.measurement_format import format_measurement
        return format_measurement(value, decimal_places, missing="")
    if isinstance(value, float):
        return format(value, ".10g")
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value
