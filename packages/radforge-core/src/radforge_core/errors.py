"""Structured, translation-free domain and runtime errors for RadForge."""
from __future__ import annotations

from typing import Any


def _format_code(code: str, params: dict[str, Any]) -> str:
    if not params:
        return code
    formatted = ", ".join(f"{key}={value!r}" for key, value in sorted(params.items()))
    return f"{code}({formatted})"


class RadForgeError(Exception):
    """Base error carrying a stable machine code and structured parameters."""

    def __init__(self, code: str, **params: Any) -> None:
        self.code = str(code)
        self.params = dict(params)
        super().__init__(_format_code(self.code, self.params))


class RadForgeValueError(RadForgeError, ValueError):
    """Input or domain-contract error compatible with ValueError handlers."""


class RadForgeRuntimeError(RadForgeError, RuntimeError):
    """Execution or backend capability error compatible with RuntimeError handlers."""


def error_code(error: BaseException | str) -> str:
    """Return a durable machine code for a RadForgeError, Message-bearing exception, or MemoryError."""
    if isinstance(error, RadForgeError):
        return error.code
    if isinstance(error, MemoryError):
        return "errors.outOfMemory"
    if isinstance(error, BaseException) and len(error.args) == 1:
        arg0 = error.args[0]
        key = getattr(arg0, "key", None)
        if isinstance(key, str) and key:
            return key
    key = getattr(error, "key", None)
    if isinstance(key, str) and key:
        return key
    return "errors.operationFailed"
