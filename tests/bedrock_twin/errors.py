from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import override


class ContractBoundaryError(Exception):
    pass


@dataclass(slots=True)
class FixtureBoundaryError(ContractBoundaryError):
    path: Path
    reason: str

    @override
    def __str__(self) -> str:
        return f"fixture boundary error at {self.path}: {self.reason}"


@dataclass(slots=True)
class FieldConstraintError(ValueError):
    field_name: str
    reason: str

    @override
    def __str__(self) -> str:
        return f"invalid {self.field_name}: {self.reason}"


@dataclass(slots=True)
class SecretRedactionError(ValueError):
    header_names: tuple[str, ...]

    @override
    def __str__(self) -> str:
        return f"unredacted sensitive headers: {', '.join(self.header_names)}"


@dataclass(slots=True)
class RedactionReceiptError(ValueError):
    reason: str

    @override
    def __str__(self) -> str:
        return f"invalid redaction receipt: {self.reason}"


@dataclass(frozen=True, slots=True)
class GuardViolation:
    path: Path
    line: int
    rule: str


@dataclass(slots=True)
class ContractIndependenceError(ContractBoundaryError):
    violations: tuple[GuardViolation, ...]

    @override
    def __str__(self) -> str:
        return f"contract independence guard found {len(self.violations)} violation(s)"
