from __future__ import annotations

from enum import StrEnum, unique
from typing import ClassVar, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from tests.bedrock_twin.errors import RedactionReceiptError, SecretRedactionError

REDACTED_VALUE: Final = "[REDACTED]"
SENSITIVE_HEADER_NAMES: Final = frozenset({"authorization", "x-amz-security-token"})


@unique
class ProvenanceClass(StrEnum):
    SYNTHETIC_CONTRACT = "synthetic-contract"
    LIVE_CAPTURED_REPLAY = "live-captured-replay"
    LIVE_AWS = "live-aws"


class RedactedHeader(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    name: str = Field(min_length=1)
    value: str


class RedactionReceipt(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    redacted: Literal[True]
    policy_version: Literal["redaction/v1"]
    redacted_paths: tuple[str, ...] = Field(min_length=1)


def validate_redaction(
    headers: tuple[RedactedHeader, ...], receipt: RedactionReceipt
) -> None:
    sensitive_headers = tuple(
        header for header in headers if header.name.casefold() in SENSITIVE_HEADER_NAMES
    )
    unredacted_names = tuple(
        header.name for header in sensitive_headers if header.value != REDACTED_VALUE
    )
    if unredacted_names:
        raise SecretRedactionError(header_names=unredacted_names)

    expected_paths = tuple(
        f"/request/headers/{header.name.casefold()}" for header in sensitive_headers
    )
    if tuple(sorted(receipt.redacted_paths)) != tuple(sorted(expected_paths)):
        raise RedactionReceiptError(reason="paths do not match sensitive request headers")
