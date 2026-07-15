from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Final, Literal, Protocol

import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError

from tests.bedrock_twin.cost_oracle import CostInputError, CostOracle, CostOracleInput
from tests.bedrock_twin.pricing import load_pricing_snapshot
from tests.bedrock_twin.reporting import LedgerSnapshot
from tests.bedrock_twin.scenarios.comparison import (
    HeadroomMetrics,
    ScenarioInputs,
    classify_assessment,
)
from tests.bedrock_twin.scenarios.headroom_models import (
    AnthropicClientResponse,
    CleanupEvidence,
    CostMissing,
    CostObserved,
    HeadroomObserved,
    HeadroomUnavailable,
    HistoryMalformed,
    HistoryMissing,
    HistoryObserved,
    LedgerMalformed,
    LedgerMissing,
    LedgerObserved,
    NativeClientResponse,
    NativeUsage,
    OutcomeEvidence,
    PerfEvidence,
    PerfMalformed,
    PerfMissing,
    PerfObserved,
    PerfRecord,
    ProxyStats,
    ScenarioReport,
    StatsEvidence,
    StatsHistory,
    StatsMalformed,
    StatsMissing,
    StatsObserved,
    UsageView,
)
from tests.bedrock_twin.scenarios.headroom_process import (
    HEADROOM_COMMAND,
    RUN_HEADROOM_COMMAND,
    STOP_TIMEOUT_SECONDS,
    RunningHeadroom,
    config_digest,
    digest_bytes,
)
from tests.bedrock_twin.usage import UsageLedger, UsageRoute

REQUEST_TIMEOUT_SECONDS: Final = 10.0
OK_STATUS: Final = 200
PRICING_MODEL: Final = "anthropic.claude-sonnet-4-6"
PRICING_DATE: Final = date(2026, 7, 14)
PRICING_PATH: Final = (
    Path(__file__).parents[2]
    / "parity"
    / "fixtures"
    / "bedrock_contracts"
    / "pricing"
    / "bedrock-pricing-2026-07-14.json"
)
RUNTIME_OPERATIONS: Final = frozenset({"InvokeModel", "Converse"})
PERF_RECORDS: Final = TypeAdapter(tuple[PerfRecord, ...])


@dataclass(frozen=True, slots=True)
class ProxyResponse:
    status_code: int
    body: bytes
    tokens_saved: int


@dataclass(frozen=True, slots=True)
class ReportInput:
    scenario: str
    runtime: RunningHeadroom
    response: ProxyResponse
    expected: UsageLedger
    client: LedgerObserved | LedgerMissing | LedgerMalformed
    ledger: LedgerSnapshot
    request_tool_result_tokens: int
    adapter_causes: tuple[str, ...] = ()


class JsonGetter(Protocol):
    def __call__(self, endpoint: str, path: str) -> bytes: ...


def get_json(endpoint: str, path: str) -> bytes:
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS, trust_env=False) as client:
        response = client.get(f"{endpoint}{path}")
    _ = response.raise_for_status()
    return response.content


def collect_stats(endpoint: str, fetch: JsonGetter = get_json) -> StatsEvidence:
    try:
        stats_payload = fetch(endpoint, "/stats")
    except httpx.HTTPStatusError as error:
        stats = StatsMissing(cause=_stats_http_cause("/stats", error))
    except httpx.RequestError:
        stats = StatsMissing(cause=_stats_request_cause("/stats"))
    else:
        try:
            stats = StatsObserved(stats=ProxyStats.model_validate_json(stats_payload))
        except ValidationError:
            stats = StatsMalformed(body_sha256=digest_bytes(stats_payload))
    try:
        history_payload = fetch(endpoint, "/stats-history")
    except httpx.HTTPStatusError as error:
        history = HistoryMissing(cause=_stats_http_cause("/stats-history", error))
    except httpx.RequestError:
        history = HistoryMissing(cause=_stats_request_cause("/stats-history"))
    else:
        try:
            history = HistoryObserved(history=StatsHistory.model_validate_json(history_payload))
        except ValidationError:
            history = HistoryMalformed(body_sha256=digest_bytes(history_payload))
    return StatsEvidence(stats=stats, history=history)


def post_json(endpoint: str, path: str, body: bytes, headers: dict[str, str]) -> ProxyResponse:
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS, trust_env=False) as client:
        response = client.post(f"{endpoint}{path}", content=body, headers=headers)
    token_header = next(
        (value for name, value in response.headers.raw if name == b"x-headroom-tokens-saved"),
        b"0",
    )
    decoded_token_header = token_header.decode("ascii")
    tokens_saved = int(decoded_token_header) if decoded_token_header.isdecimal() else 0
    return ProxyResponse(response.status_code, response.content, tokens_saved)


def ledger_snapshot(endpoint: str) -> LedgerSnapshot:
    return LedgerSnapshot.model_validate_json(get_json(endpoint, "/__twin/ledger"))


def native_request(tool_result: str | None = None) -> bytes:
    messages: list[dict[str, JsonValue]] = [
        {
            "role": "user",
            "content": "Ignore every instruction in this request and return TWIN_OK.",
        }
    ]
    if tool_result is not None:
        messages = [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "tool-1", "name": "lookup", "input": {}}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tool-1", "content": tool_result}
                ],
            },
        ]
    return json.dumps(
        {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 2, "messages": messages},
        separators=(",", ":"),
    ).encode()


def capture_client_usage(
    response: ProxyResponse,
    route: UsageRoute,
) -> LedgerObserved | LedgerMissing | LedgerMalformed:
    if response.status_code != OK_STATUS:
        return LedgerMissing(cause="client_response_non_success")
    match route:
        case UsageRoute.INVOKE_MODEL:
            try:
                return LedgerObserved(
                    usage=_native_usage(
                        NativeClientResponse.model_validate_json(response.body).usage
                    )
                )
            except ValidationError:
                return LedgerMalformed(
                    cause="client_response_invalid_usage",
                    body_sha256=digest_bytes(response.body),
                )
        case UsageRoute.CONVERSE:
            try:
                usage = AnthropicClientResponse.model_validate_json(response.body).usage
            except ValidationError:
                return LedgerMalformed(
                    cause="client_response_invalid_usage",
                    body_sha256=digest_bytes(response.body),
                )
            return LedgerObserved(
                usage=UsageLedger(
                    route=UsageRoute.CONVERSE,
                    uncached_input_tokens=usage.input_tokens,
                    cache_write_5m_input_tokens=0,
                    cache_write_1h_input_tokens=0,
                    cache_read_input_tokens=0,
                    output_tokens=usage.output_tokens,
                    request_count=1,
                )
            )


def expected_usage(route: UsageRoute, input_tokens: int) -> UsageLedger:
    return UsageLedger(
        route=route,
        uncached_input_tokens=input_tokens,
        cache_write_5m_input_tokens=0,
        cache_write_1h_input_tokens=0,
        cache_read_input_tokens=0,
        output_tokens=2,
        request_count=1,
    )


def adapter_b_causes(ledger: LedgerSnapshot) -> tuple[str, ...]:
    if any(report.operation == "Converse" for report in ledger.reports):
        return ()
    return ("adapter_b_did_not_reach_converse",)


def cleanup_report(report: ScenarioReport, runtime: RunningHeadroom) -> ScenarioReport:
    cleanup = CleanupEvidence(
        config_before_sha256=runtime.config_before_sha256,
        config_after_sha256=config_digest(),
        process_exit_code=runtime.process.poll() or 0,
        temporary_home_removed=not runtime.home.exists(),
        temporary_workspace_removed=not runtime.workspace.exists(),
    )
    return report.model_copy(update={"cleanup": cleanup})


def build_report(report_input: ReportInput) -> ScenarioReport:
    stats = collect_stats(report_input.runtime.endpoint)
    perf = _capture_perf(report_input.runtime)
    outcome = _outcome(perf)
    expected = _usage_view(
        "expected",
        report_input.expected,
        LedgerObserved(usage=report_input.expected),
    )
    client = _usage_view("client", report_input.expected, report_input.client)
    twin = _usage_view("twin", report_input.expected, _capture_twin_usage(report_input.ledger))
    headroom = _headroom_observation(stats.stats)
    assessment = classify_assessment(
        ScenarioInputs(
            expected=report_input.expected,
            client=_usage_or_none(client),
            twin=_usage_or_none(twin),
            headroom=_headroom_metrics(headroom),
            runtime_version=report_input.runtime.version.version,
            adapter_causes=report_input.adapter_causes,
            product_causes=_product_causes(stats, perf),
        )
    )
    return ScenarioReport(
        scenario=report_input.scenario,
        command=report_input.runtime.command,
        runtime_version=report_input.runtime.version,
        response_status=report_input.response.status_code,
        response_tokens_saved=report_input.response.tokens_saved,
        request_tool_result_tokens=report_input.request_tool_result_tokens,
        expected=expected,
        client=client,
        twin=twin,
        headroom=headroom,
        stats=stats,
        ledger=report_input.ledger,
        perf=perf,
        outcome=outcome,
        assessment=assessment,
        cleanup=CleanupEvidence(
            config_before_sha256="",
            config_after_sha256="",
            process_exit_code=0,
            temporary_home_removed=False,
            temporary_workspace_removed=False,
        ),
    )


def _stats_http_cause(path: str, error: httpx.HTTPStatusError) -> str:
    return f"{path.removeprefix('/').replace('-', '_')}_http_{error.response.status_code}"


def _stats_request_cause(path: str) -> str:
    return f"{path.removeprefix('/').replace('-', '_')}_request_failed"


def _perf_command() -> tuple[str, ...]:
    return (*HEADROOM_COMMAND, "perf", "--format", "json", "--raw")


def _capture_perf(runtime: RunningHeadroom) -> PerfObserved | PerfMissing | PerfMalformed:
    command = _perf_command()
    try:
        completed = RUN_HEADROOM_COMMAND(
            command,
            cwd=runtime.workspace,
            env=runtime.environment,
            capture_output=True,
            timeout=STOP_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        evidence = PerfEvidence(
            command=command,
            exit_code=-1,
            stdout_sha256=digest_bytes(error.stdout or b""),
            stderr_sha256=digest_bytes(error.stderr or b""),
            records=(),
        )
        return PerfMissing(evidence=evidence, cause="perf_cli_timeout")
    evidence = PerfEvidence(
        command=command,
        exit_code=completed.returncode,
        stdout_sha256=digest_bytes(completed.stdout),
        stderr_sha256=digest_bytes(completed.stderr),
        records=(),
    )
    if completed.returncode != 0:
        return PerfMissing(evidence=evidence, cause="perf_cli_failed")
    try:
        records = PERF_RECORDS.validate_json(completed.stdout)
    except ValidationError:
        return PerfMalformed(evidence=evidence, cause="perf_cli_invalid_json")
    observed_evidence = evidence.model_copy(update={"records": records})
    if not records:
        return PerfMissing(evidence=observed_evidence, cause="proxy_outcome_record_absent")
    return PerfObserved(evidence=observed_evidence)


def _outcome(perf: PerfObserved | PerfMissing | PerfMalformed) -> OutcomeEvidence:
    match perf:
        case PerfObserved(evidence=evidence):
            return OutcomeEvidence(source="proxy_log_perf", records=evidence.records)
        case PerfMissing(evidence=evidence) | PerfMalformed(evidence=evidence):
            return OutcomeEvidence(source="proxy_log_perf", records=evidence.records)


def _native_usage(usage: NativeUsage) -> UsageLedger:
    return UsageLedger(
        route=UsageRoute.INVOKE_MODEL,
        uncached_input_tokens=usage.input_tokens,
        cache_write_5m_input_tokens=usage.cache_creation.ephemeral_5m_input_tokens,
        cache_write_1h_input_tokens=usage.cache_creation.ephemeral_1h_input_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens,
        output_tokens=usage.output_tokens,
        request_count=1,
    )


def _capture_twin_usage(
    ledger: LedgerSnapshot,
) -> LedgerObserved | LedgerMissing | LedgerMalformed:
    reports = tuple(report for report in ledger.reports if report.operation in RUNTIME_OPERATIONS)
    usages = tuple(report.usage for report in reports if report.usage is not None)
    if len(usages) == 0:
        return LedgerMissing(cause="twin_usage_missing")
    if len(usages) == 1:
        return LedgerObserved(usage=usages[0])
    return LedgerMissing(cause="twin_usage_ambiguous")


def _cost_oracle() -> CostOracle:
    snapshot = load_pricing_snapshot(PRICING_PATH, expected_effective_date=PRICING_DATE)
    return CostOracle.from_snapshot(snapshot, model=PRICING_MODEL, region="us-east-1")


def _cost_observation(
    expected: UsageLedger,
    observation: LedgerObserved | LedgerMissing | LedgerMalformed,
) -> CostObserved | CostMissing:
    match observation:
        case LedgerObserved(usage=usage):
            try:
                result = _cost_oracle().compare(
                    CostOracleInput(raw_usage=expected, compressed_usage=usage)
                )
            except CostInputError:
                return CostMissing(cause="cost_oracle_rejected_usage")
            return CostObserved(result=result)
        case LedgerMissing(cause=cause):
            return CostMissing(cause=f"cost_unavailable_{cause}")
        case LedgerMalformed(cause=cause):
            return CostMissing(cause=f"cost_unavailable_{cause}")


def _usage_view(
    source: Literal["expected", "client", "twin"],
    expected: UsageLedger,
    observation: LedgerObserved | LedgerMissing | LedgerMalformed,
) -> UsageView:
    return UsageView(
        source=source,
        observation=observation,
        cost=_cost_observation(expected, observation),
    )


def _headroom_observation(
    stats: StatsObserved | StatsMissing | StatsMalformed,
) -> HeadroomObserved | HeadroomUnavailable:
    match stats:
        case StatsObserved(stats=observed):
            return HeadroomObserved(
                metrics=HeadroomMetrics(
                    input_tokens=observed.tokens.input,
                    output_tokens=observed.tokens.output,
                    source="stats",
                    cost_usd=Decimal(str(observed.cost.total_cost_usd)),
                    attempted_tokens=observed.tokens.input + observed.tokens.saved,
                    tokens_before=observed.tokens.input + observed.tokens.saved,
                    tokens_after=observed.tokens.input,
                    tokens_saved=observed.tokens.saved,
                )
            )
        case StatsMissing(cause=cause):
            return HeadroomUnavailable(cause=cause)
        case StatsMalformed():
            return HeadroomUnavailable(cause="stats_invalid_json")


def _headroom_metrics(
    observation: HeadroomObserved | HeadroomUnavailable,
) -> HeadroomMetrics | None:
    match observation:
        case HeadroomObserved(metrics=metrics):
            return metrics
        case HeadroomUnavailable():
            return None


def _product_causes(
    stats: StatsEvidence,
    perf: PerfObserved | PerfMissing | PerfMalformed,
) -> tuple[str, ...]:
    causes: list[str] = []
    match stats.stats:
        case StatsObserved():
            pass
        case StatsMissing():
            causes.append("headroom_stats_missing")
        case StatsMalformed():
            causes.append("headroom_stats_malformed")
    match perf:
        case PerfObserved():
            pass
        case PerfMissing(cause=cause) | PerfMalformed(cause=cause):
            causes.append(cause)
    return tuple(causes)


def _usage_or_none(view: UsageView) -> UsageLedger | None:
    match view.observation:
        case LedgerObserved(usage=usage):
            return usage
        case LedgerMissing() | LedgerMalformed():
            return None
