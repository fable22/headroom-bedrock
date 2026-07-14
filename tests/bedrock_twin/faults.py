from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import override


@unique
class FaultKind(StrEnum):
    NONE = "none"
    VALIDATION = "validation"
    THROTTLE = "throttle"
    TIMEOUT = "timeout"
    MALFORMED_SUCCESS = "malformed_success"
    MODELED_STREAM_EXCEPTION = "modeled_stream_exception"
    MIDSTREAM_DISCONNECT = "midstream_disconnect"


@dataclass(frozen=True, slots=True)
class FaultSelectionError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return f"invalid twin fault selector: {self.reason}"


@dataclass(frozen=True, slots=True)
class HttpFault:
    status_code: int
    code: str
    message: str


def select_fault(value: str | None) -> FaultKind:
    if value is None or value == "":
        return FaultKind.NONE
    try:
        return FaultKind(value)
    except ValueError:
        raise FaultSelectionError(reason="unknown_fault") from None


def http_fault(fault: FaultKind) -> HttpFault | None:
    match fault:
        case FaultKind.VALIDATION:
            return HttpFault(
                status_code=400,
                code="ValidationException",
                message="synthetic validation failure",
            )
        case FaultKind.THROTTLE:
            return HttpFault(
                status_code=429,
                code="ThrottlingException",
                message="synthetic throttle",
            )
        case FaultKind.TIMEOUT:
            return HttpFault(
                status_code=504,
                code="ModelTimeoutException",
                message="synthetic timeout",
            )
        case (
            FaultKind.NONE
            | FaultKind.MALFORMED_SUCCESS
            | FaultKind.MODELED_STREAM_EXCEPTION
            | FaultKind.MIDSTREAM_DISCONNECT
        ):
            return None
