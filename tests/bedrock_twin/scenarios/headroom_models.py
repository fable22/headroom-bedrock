from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from tests.bedrock_twin.cost_oracle import CostResult  # noqa: TC001
from tests.bedrock_twin.reporting import LedgerSnapshot  # noqa: TC001
from tests.bedrock_twin.scenarios.comparison import (
    HeadroomMetrics,  # noqa: TC001
    ScenarioAssessment,  # noqa: TC001
    ScenarioMismatch,  # noqa: TC001
)
from tests.bedrock_twin.usage import UsageLedger  # noqa: TC001


class _ScenarioModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True)


class TokenStats(_ScenarioModel):
    input: int = Field(default=0, ge=0)
    output: int = Field(default=0, ge=0)
    saved: int = Field(default=0, ge=0)


class CostStats(_ScenarioModel):
    total_cost_usd: float = 0.0
    total_savings_usd: float = 0.0


class ProxyStats(_ScenarioModel):
    tokens: TokenStats = TokenStats()
    cost: CostStats = CostStats()


class LifetimeStats(_ScenarioModel):
    tokens_saved: int = Field(default=0, ge=0)
    compression_savings_usd: float = 0.0


class StatsHistory(_ScenarioModel):
    lifetime: LifetimeStats = LifetimeStats()


class NativeCacheCreation(_ScenarioModel):
    ephemeral_5m_input_tokens: int = Field(ge=0)
    ephemeral_1h_input_tokens: int = Field(ge=0)


class NativeUsage(_ScenarioModel):
    input_tokens: int = Field(ge=0)
    cache_creation_input_tokens: int = Field(ge=0)
    cache_read_input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cache_creation: NativeCacheCreation


class NativeClientResponse(_ScenarioModel):
    usage: NativeUsage


class AnthropicUsage(_ScenarioModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class AnthropicClientResponse(_ScenarioModel):
    usage: AnthropicUsage


class PerfRecord(_ScenarioModel):
    request_id: str = ""
    model: str = ""
    tokens_before: int = Field(default=0, ge=0)
    tokens_after: int = Field(default=0, ge=0)
    tokens_saved: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)


class RuntimeVersion(_ScenarioModel):
    command: tuple[str, ...]
    exit_code: int
    stdout_sha256: str
    stderr_sha256: str
    version: Literal["0.31.0"]


class CleanupEvidence(_ScenarioModel):
    config_before_sha256: str
    config_after_sha256: str
    process_exit_code: int
    temporary_home_removed: bool
    temporary_workspace_removed: bool


class StatsObserved(_ScenarioModel):
    kind: Literal["observed"] = "observed"
    stats: ProxyStats


class StatsMissing(_ScenarioModel):
    kind: Literal["missing"] = "missing"
    cause: str


class StatsMalformed(_ScenarioModel):
    kind: Literal["malformed"] = "malformed"
    body_sha256: str


class HistoryObserved(_ScenarioModel):
    kind: Literal["observed"] = "observed"
    history: StatsHistory


class HistoryMissing(_ScenarioModel):
    kind: Literal["missing"] = "missing"
    cause: str


class HistoryMalformed(_ScenarioModel):
    kind: Literal["malformed"] = "malformed"
    body_sha256: str


class StatsEvidence(_ScenarioModel):
    stats: StatsObserved | StatsMissing | StatsMalformed
    history: HistoryObserved | HistoryMissing | HistoryMalformed


class CostObserved(_ScenarioModel):
    kind: Literal["observed"] = "observed"
    result: CostResult


class CostMissing(_ScenarioModel):
    kind: Literal["missing"] = "missing"
    cause: str


class LedgerObserved(_ScenarioModel):
    kind: Literal["observed"] = "observed"
    usage: UsageLedger


class LedgerMissing(_ScenarioModel):
    kind: Literal["missing"] = "missing"
    cause: str


class LedgerMalformed(_ScenarioModel):
    kind: Literal["malformed"] = "malformed"
    cause: str
    body_sha256: str


class UsageView(_ScenarioModel):
    source: Literal["expected", "client", "twin"]
    observation: LedgerObserved | LedgerMissing | LedgerMalformed
    cost: CostObserved | CostMissing


class HeadroomObserved(_ScenarioModel):
    kind: Literal["observed"] = "observed"
    metrics: HeadroomMetrics


class HeadroomUnavailable(_ScenarioModel):
    kind: Literal["unavailable"] = "unavailable"
    cause: str


class PerfEvidence(_ScenarioModel):
    command: tuple[str, ...]
    exit_code: int
    stdout_sha256: str
    stderr_sha256: str
    records: tuple[PerfRecord, ...]


class PerfObserved(_ScenarioModel):
    kind: Literal["observed"] = "observed"
    evidence: PerfEvidence


class PerfMissing(_ScenarioModel):
    kind: Literal["missing"] = "missing"
    evidence: PerfEvidence
    cause: str


class PerfMalformed(_ScenarioModel):
    kind: Literal["malformed"] = "malformed"
    evidence: PerfEvidence
    cause: str


class OutcomeEvidence(_ScenarioModel):
    source: Literal["proxy_log_perf"]
    records: tuple[PerfRecord, ...]


class ScenarioReport(_ScenarioModel):
    scenario: str
    command: tuple[str, ...]
    runtime_version: RuntimeVersion
    response_status: int
    response_tokens_saved: int = Field(ge=0)
    request_tool_result_tokens: int = Field(ge=0)
    expected: UsageView
    client: UsageView
    twin: UsageView
    headroom: HeadroomObserved | HeadroomUnavailable
    stats: StatsEvidence
    ledger: LedgerSnapshot
    perf: PerfObserved | PerfMissing | PerfMalformed
    outcome: OutcomeEvidence
    assessment: ScenarioAssessment
    cleanup: CleanupEvidence


class ScenarioEvidence(_ScenarioModel):
    schema_version: Literal["bedrock-task-9-headroom/v2"]
    reports: tuple[ScenarioReport, ...]


class ScenarioConfigHash(_ScenarioModel):
    scenario: str
    config_before_sha256: str
    config_after_sha256: str


class ScenarioConfigHashes(_ScenarioModel):
    schema_version: Literal["bedrock-task-9-headroom/config-hashes/v1"]
    scenarios: tuple[ScenarioConfigHash, ...]


class ScenarioMatrixRow(_ScenarioModel):
    scenario: str
    response_status: int
    expected: UsageView
    client: UsageView
    twin: UsageView
    headroom: HeadroomObserved | HeadroomUnavailable
    root: ScenarioMismatch | None
    supporting: tuple[ScenarioMismatch, ...]


class ScenarioMatrix(_ScenarioModel):
    schema_version: Literal["bedrock-task-9-headroom/matrix/v1"]
    scenarios: tuple[ScenarioMatrixRow, ...]
