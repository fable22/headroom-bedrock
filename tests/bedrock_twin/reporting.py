from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from tests.bedrock_twin.cache_ledger_serialization import LedgerDocument
from tests.bedrock_twin.usage import UsageLedger

if TYPE_CHECKING:
    from tests.bedrock_twin.sigv4 import SigV4Inspection

SENSITIVE_HEADERS = frozenset({"authorization", "x-amz-security-token", "x-api-key"})


class _StrictReportModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)


class ReportHeader(_StrictReportModel):
    name: str = Field(min_length=1)
    value: str


class SigV4Report(_StrictReportModel):
    region: str
    service: str
    signed_headers: tuple[str, ...]
    payload_hash_checked: bool


class RequestReport(_StrictReportModel):
    operation: str
    model_id: str | None = None
    status_code: int
    fault: str | None = None
    headers: tuple[ReportHeader, ...]
    sigv4: SigV4Report | None = None
    usage: UsageLedger | None = None


class LedgerSnapshot(_StrictReportModel):
    request_count: int = Field(ge=0)
    ledger: LedgerDocument
    reports: tuple[RequestReport, ...]


def redact_headers(headers: Mapping[str, str]) -> tuple[ReportHeader, ...]:
    return tuple(
        ReportHeader(
            name=name.casefold(),
            value="[REDACTED]" if name.casefold() in SENSITIVE_HEADERS else value,
        )
        for name, value in sorted(headers.items(), key=lambda item: item[0].casefold())
    )


def report_sigv4(inspection: "SigV4Inspection | None") -> SigV4Report | None:
    if inspection is None:
        return None
    return SigV4Report(
        region=inspection.region,
        service=inspection.service,
        signed_headers=inspection.signed_headers,
        payload_hash_checked=inspection.payload_hash_checked,
    )
