from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import ClassVar, Final, Literal, Protocol, override

import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

from tests.bedrock_twin.app import TwinConfig
from tests.bedrock_twin.cost_oracle import CostInputError, CostOracle, CostOracleInput, CostResult
from tests.bedrock_twin.pricing import load_pricing_snapshot
from tests.bedrock_twin.reporting import LedgerSnapshot
from tests.bedrock_twin.scenarios.comparison import (
    HEADROOM_VERSION,
    HeadroomMetrics,
    ScenarioAssessment,
    ScenarioInputs,
    ScenarioMismatch,
    classify_assessment,
)
from tests.bedrock_twin.server import running_server
from tests.bedrock_twin.usage import UsageLedger, UsageRoute

LITELLM_VERSION: Final = "1.88.1"
COMPRESSION_TOOL_RESULT: Final = "twin-tool-result " * 5_001
HEADROOM_COMMAND: Final = (
    "uvx",
    "--python",
    "3.13",
    "--from",
    "headroom-ai[proxy,bedrock]==0.31.0",
    "--with",
    "litellm==1.88.1",
    "headroom",
)
STARTUP_TIMEOUT_SECONDS: Final = 30.0
STOP_TIMEOUT_SECONDS: Final = 5.0
REQUEST_TIMEOUT_SECONDS: Final = 10.0
OK_STATUS: Final = 200
MODEL_ID: Final = "us.anthropic.claude-sonnet-4-6:0"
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
RUN_HEADROOM_COMMAND: Final = subprocess.run
SPAWN_HEADROOM_PROCESS: Final = subprocess.Popen
SocketName = tuple[str, int]
SOCKET_NAME: Final = TypeAdapter(SocketName)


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


class _NativeCacheCreation(_ScenarioModel):
    ephemeral_5m_input_tokens: int = Field(ge=0)
    ephemeral_1h_input_tokens: int = Field(ge=0)


class _NativeUsage(_ScenarioModel):
    input_tokens: int = Field(ge=0)
    cache_creation_input_tokens: int = Field(ge=0)
    cache_read_input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cache_creation: _NativeCacheCreation


class _NativeClientResponse(_ScenarioModel):
    usage: _NativeUsage


class _AnthropicUsage(_ScenarioModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class _AnthropicClientResponse(_ScenarioModel):
    usage: _AnthropicUsage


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


@dataclass(frozen=True, slots=True)
class RuntimeCommandOutput:
    command: tuple[str, ...]
    exit_code: int
    stdout: bytes
    stderr: bytes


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


@dataclass(slots=True)
class HeadroomRuntimeError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return f"Headroom runtime failure: {self.reason}"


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


class ProcessProbe(Protocol):
    def poll(self) -> int | None: ...


@dataclass(slots=True)
class RunningHeadroom:
    process: subprocess.Popen[bytes]
    endpoint: str
    log_path: Path
    command: tuple[str, ...]
    environment: dict[str, str]
    home: Path
    workspace: Path
    config_before_sha256: str
    version: RuntimeVersion

    def stop(self) -> None:
        if self.process.poll() is not None:
            return
        os.killpg(self.process.pid, signal.SIGTERM)
        try:
            _ = self.process.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            _ = self.process.wait(timeout=STOP_TIMEOUT_SECONDS)


def _loopback_url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        _, port = SOCKET_NAME.validate_python(listener.getsockname())
        return port


def _config_digest() -> str:
    digest = hashlib.sha256()
    for root in (Path.home() / ".config" / "headroom", Path.home() / ".headroom"):
        digest.update(str(root).encode())
        if root.exists():
            for path in sorted(item for item in root.rglob("*") if item.is_file()):
                digest.update(path.relative_to(root).as_posix().encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def _environment(home: Path, workspace: Path, port: int, upstream: str) -> dict[str, str]:
    environment = os.environ.copy()
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        _ = environment.pop(name, None)
    environment.update(
        {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "XDG_CACHE_HOME": str(home / ".cache"),
            "HEADROOM_WORKSPACE_DIR": str(workspace),
            "HEADROOM_HOST": "127.0.0.1",
            "HEADROOM_PORT": str(port),
            "HEADROOM_WORKERS": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "AWS_ACCESS_KEY_ID": "TWINHEADROOMACCESS",
            "AWS_SECRET_ACCESS_KEY": "twin-headroom-secret",
            "AWS_SESSION_TOKEN": "twin-headroom-session",
            "AWS_REGION": "us-east-1",
            "AWS_DEFAULT_REGION": "us-east-1",
            "AWS_EC2_METADATA_DISABLED": "true",
            "AWS_BEDROCK_RUNTIME_ENDPOINT": upstream,
            "AWS_ENDPOINT_URL_BEDROCK": upstream,
            "AWS_ENDPOINT_URL_BEDROCK_RUNTIME": upstream,
            "NO_PROXY": "127.0.0.1,localhost",
        }
    )
    return environment


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def capture_runtime_version(workspace: Path, environment: dict[str, str]) -> RuntimeVersion:
    command = (*HEADROOM_COMMAND, "--version")
    try:
        completed = RUN_HEADROOM_COMMAND(
            command,
            cwd=workspace,
            env=environment,
            capture_output=True,
            timeout=STARTUP_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise HeadroomRuntimeError(reason="runtime_version_timeout") from error
    return validate_runtime_version(
        RuntimeCommandOutput(
            command=command,
            exit_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
    )


def validate_runtime_version(output: RuntimeCommandOutput) -> RuntimeVersion:
    if output.exit_code != 0:
        raise HeadroomRuntimeError(reason="runtime_version_failed")
    try:
        line = output.stdout.decode("utf-8").strip()
    except UnicodeDecodeError as error:
        raise HeadroomRuntimeError(reason="runtime_version_not_utf8") from error
    prefix = "headroom, version "
    if not line.startswith(prefix):
        raise HeadroomRuntimeError(reason="runtime_version_unrecognized")
    version = line.removeprefix(prefix)
    if version != HEADROOM_VERSION:
        raise HeadroomRuntimeError(reason="stale_runtime_version")
    return RuntimeVersion(
        command=output.command,
        exit_code=output.exit_code,
        stdout_sha256=_digest(output.stdout),
        stderr_sha256=_digest(output.stderr),
        version=version,
    )


def wait_for_proxy(process: ProcessProbe, endpoint: str) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    with httpx.Client(timeout=0.5, trust_env=False) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise HeadroomRuntimeError(reason="proxy_exited_before_ready")
            try:
                response = client.get(f"{endpoint}/stats")
            except httpx.HTTPError:
                time.sleep(0.05)
                continue
            if response.status_code == OK_STATUS:
                return
            time.sleep(0.05)
    raise HeadroomRuntimeError(reason="proxy_startup_timeout")


@contextmanager
def running_headroom(upstream: str, arguments: tuple[str, ...]) -> Iterator[RunningHeadroom]:
    config_before = _config_digest()
    with tempfile.TemporaryDirectory(prefix="headroom-task-9-") as temporary:
        root = Path(temporary)
        home = root / "home"
        workspace = root / "workspace"
        home.mkdir()
        workspace.mkdir()
        port = _free_port()
        endpoint = _loopback_url(port)
        command = (*HEADROOM_COMMAND, "proxy", *arguments)
        log_path = workspace / "headroom.log"
        environment = _environment(home, workspace, port, upstream)
        version = capture_runtime_version(workspace, environment)
        with log_path.open("wb") as log_file:
            process = SPAWN_HEADROOM_PROCESS(
                command,
                cwd=workspace,
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            runtime = RunningHeadroom(
                process=process,
                endpoint=endpoint,
                log_path=log_path,
                command=command,
                environment=environment,
                home=home,
                workspace=workspace,
                config_before_sha256=config_before,
                version=version,
            )
            try:
                wait_for_proxy(process, endpoint)
                yield runtime
            finally:
                runtime.stop()
    if _config_digest() != config_before:
        raise HeadroomRuntimeError(reason="user_config_changed")


def _get_json(endpoint: str, path: str) -> bytes:
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS, trust_env=False) as client:
        response = client.get(f"{endpoint}{path}")
    _ = response.raise_for_status()
    return response.content


def _stats_http_cause(path: str, error: httpx.HTTPStatusError) -> str:
    return f"{path.removeprefix('/').replace('-', '_')}_http_{error.response.status_code}"


def _stats_request_cause(path: str) -> str:
    return f"{path.removeprefix('/').replace('-', '_')}_request_failed"


def collect_stats(endpoint: str) -> StatsEvidence:
    try:
        stats_payload = _get_json(endpoint, "/stats")
    except httpx.HTTPStatusError as error:
        stats = StatsMissing(cause=_stats_http_cause("/stats", error))
    except httpx.RequestError:
        stats = StatsMissing(cause=_stats_request_cause("/stats"))
    else:
        try:
            stats = StatsObserved(stats=ProxyStats.model_validate_json(stats_payload))
        except ValidationError:
            stats = StatsMalformed(body_sha256=_digest(stats_payload))
    try:
        history_payload = _get_json(endpoint, "/stats-history")
    except httpx.HTTPStatusError as error:
        history = HistoryMissing(cause=_stats_http_cause("/stats-history", error))
    except httpx.RequestError:
        history = HistoryMissing(cause=_stats_request_cause("/stats-history"))
    else:
        try:
            history = HistoryObserved(history=StatsHistory.model_validate_json(history_payload))
        except ValidationError:
            history = HistoryMalformed(body_sha256=_digest(history_payload))
    return StatsEvidence(stats=stats, history=history)


def _post_json(endpoint: str, path: str, body: bytes, headers: dict[str, str]) -> ProxyResponse:
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS, trust_env=False) as client:
        response = client.post(f"{endpoint}{path}", content=body, headers=headers)
    token_header = next(
        (value for name, value in response.headers.raw if name == b"x-headroom-tokens-saved"),
        b"0",
    )
    decoded_token_header = token_header.decode("ascii")
    tokens_saved = int(decoded_token_header) if decoded_token_header.isdecimal() else 0
    return ProxyResponse(response.status_code, response.content, tokens_saved)


def _ledger(endpoint: str) -> LedgerSnapshot:
    return LedgerSnapshot.model_validate_json(_get_json(endpoint, "/__twin/ledger"))


def _perf_command() -> tuple[str, ...]:
    return (*HEADROOM_COMMAND, "perf", "--format", "json", "--raw")


PERF_RECORDS: Final = TypeAdapter(tuple[PerfRecord, ...])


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
            stdout_sha256=_digest(error.stdout or b""),
            stderr_sha256=_digest(error.stderr or b""),
            records=(),
        )
        return PerfMissing(evidence=evidence, cause="perf_cli_timeout")
    evidence = PerfEvidence(
        command=command,
        exit_code=completed.returncode,
        stdout_sha256=_digest(completed.stdout),
        stderr_sha256=_digest(completed.stderr),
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


def _native_usage(usage: _NativeUsage) -> UsageLedger:
    return UsageLedger(
        route=UsageRoute.INVOKE_MODEL,
        uncached_input_tokens=usage.input_tokens,
        cache_write_5m_input_tokens=usage.cache_creation.ephemeral_5m_input_tokens,
        cache_write_1h_input_tokens=usage.cache_creation.ephemeral_1h_input_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens,
        output_tokens=usage.output_tokens,
        request_count=1,
    )


def _capture_client_usage(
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
                        _NativeClientResponse.model_validate_json(response.body).usage
                    )
                )
            except ValidationError:
                return LedgerMalformed(
                    cause="client_response_invalid_usage",
                    body_sha256=_digest(response.body),
                )
        case UsageRoute.CONVERSE:
            try:
                usage = _AnthropicClientResponse.model_validate_json(response.body).usage
            except ValidationError:
                return LedgerMalformed(
                    cause="client_response_invalid_usage",
                    body_sha256=_digest(response.body),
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


def _capture_twin_usage(ledger: LedgerSnapshot) -> LedgerObserved | LedgerMissing | LedgerMalformed:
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


def _adapter_b_cause(ledger: LedgerSnapshot) -> tuple[str, ...]:
    if any(report.operation == "Converse" for report in ledger.reports):
        return ()
    return ("adapter_b_did_not_reach_converse",)


def _cleanup(report: ScenarioReport, runtime: RunningHeadroom) -> ScenarioReport:
    cleanup = CleanupEvidence(
        config_before_sha256=runtime.config_before_sha256,
        config_after_sha256=_config_digest(),
        process_exit_code=runtime.process.poll() or 0,
        temporary_home_removed=not runtime.home.exists(),
        temporary_workspace_removed=not runtime.workspace.exists(),
    )
    return report.model_copy(update={"cleanup": cleanup})


def _report(report_input: ReportInput) -> ScenarioReport:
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


def _usage_or_none(view: UsageView) -> UsageLedger | None:
    match view.observation:
        case LedgerObserved(usage=usage):
            return usage
        case LedgerMissing() | LedgerMalformed():
            return None


def _expected_usage(route: UsageRoute, input_tokens: int) -> UsageLedger:
    return UsageLedger(
        route=route,
        uncached_input_tokens=input_tokens,
        cache_write_5m_input_tokens=0,
        cache_write_1h_input_tokens=0,
        cache_read_input_tokens=0,
        output_tokens=2,
        request_count=1,
    )


def run_adapter_a() -> ScenarioReport:
    with running_server(TwinConfig(allow_unsigned=True)) as twin:
        arguments = (
            "--bedrock-api-url",
            twin.base_url,
            "--mode",
            "token",
            "--stateless",
            "--no-cache",
            "--no-rate-limit",
        )
        with running_headroom(twin.base_url, arguments) as runtime:
            response = _post_json(
                runtime.endpoint,
                f"/model/{MODEL_ID}/invoke",
                native_request(),
                {"content-type": "application/json", "accept": "application/json"},
            )
            report = _report(
                ReportInput(
                    scenario="adapter_a_nonstream",
                    runtime=runtime,
                    response=response,
                    expected=_expected_usage(UsageRoute.INVOKE_MODEL, 1200),
                    client=_capture_client_usage(response, UsageRoute.INVOKE_MODEL),
                    ledger=_ledger(twin.base_url),
                    request_tool_result_tokens=0,
                )
            )
        return _cleanup(report, runtime)


def run_adapter_b() -> ScenarioReport:
    with running_server(TwinConfig(allow_unsigned=True)) as twin:
        arguments = (
            "--backend",
            "bedrock",
            "--region",
            "us-east-1",
            "--mode",
            "cache",
            "--stateless",
            "--no-cache",
            "--no-rate-limit",
        )
        with running_headroom(twin.base_url, arguments) as runtime:
            body = json.dumps(
                {
                    "model": MODEL_ID,
                    "max_tokens": 2,
                    "messages": [{"role": "user", "content": "Return TWIN_OK."}],
                },
                separators=(",", ":"),
            ).encode()
            response = _post_json(
                runtime.endpoint,
                "/v1/messages",
                body,
                {"content-type": "application/json", "x-api-key": "twin-client-key"},
            )
            ledger = _ledger(twin.base_url)
            report = _report(
                ReportInput(
                    scenario="adapter_b_converse",
                    runtime=runtime,
                    response=response,
                    expected=_expected_usage(UsageRoute.CONVERSE, 12),
                    client=_capture_client_usage(response, UsageRoute.CONVERSE),
                    ledger=ledger,
                    request_tool_result_tokens=0,
                    adapter_causes=_adapter_b_cause(ledger),
                )
            )
        return _cleanup(report, runtime)


def run_compression() -> ScenarioReport:
    with running_server(TwinConfig(allow_unsigned=True)) as twin:
        arguments = (
            "--bedrock-api-url",
            twin.base_url,
            "--mode",
            "token",
            "--stateless",
            "--no-cache",
            "--no-rate-limit",
        )
        with running_headroom(twin.base_url, arguments) as runtime:
            response = _post_json(
                runtime.endpoint,
                f"/model/{MODEL_ID}/invoke",
                native_request(COMPRESSION_TOOL_RESULT),
                {"content-type": "application/json", "accept": "application/json"},
            )
            report = _report(
                ReportInput(
                    scenario="compression",
                    runtime=runtime,
                    response=response,
                    expected=_expected_usage(UsageRoute.INVOKE_MODEL, 1200),
                    client=_capture_client_usage(response, UsageRoute.INVOKE_MODEL),
                    ledger=_ledger(twin.base_url),
                    request_tool_result_tokens=len(COMPRESSION_TOOL_RESULT.split()),
                )
            )
        return _cleanup(report, runtime)


def write_scenario_evidence(reports: tuple[ScenarioReport, ...], directory: Path) -> None:
    _ = directory.mkdir(parents=True, exist_ok=True)
    evidence = ScenarioEvidence(schema_version="bedrock-task-9-headroom/v2", reports=reports)
    hashes = ScenarioConfigHashes(
        schema_version="bedrock-task-9-headroom/config-hashes/v1",
        scenarios=tuple(
            ScenarioConfigHash(
                scenario=report.scenario,
                config_before_sha256=report.cleanup.config_before_sha256,
                config_after_sha256=report.cleanup.config_after_sha256,
            )
            for report in reports
        ),
    )
    matrix = ScenarioMatrix(
        schema_version="bedrock-task-9-headroom/matrix/v1",
        scenarios=tuple(
            ScenarioMatrixRow(
                scenario=report.scenario,
                response_status=report.response_status,
                expected=report.expected,
                client=report.client,
                twin=report.twin,
                headroom=report.headroom,
                root=report.assessment.root,
                supporting=report.assessment.supporting,
            )
            for report in reports
        ),
    )
    _ = (directory / "qa.json").write_text(
        f"{evidence.model_dump_json(indent=2)}\n",
        encoding="utf-8",
    )
    _ = (directory / "config-hashes.json").write_text(
        f"{hashes.model_dump_json(indent=2)}\n",
        encoding="utf-8",
    )
    _ = (directory / "scenario-matrix.json").write_text(
        f"{matrix.model_dump_json(indent=2)}\n",
        encoding="utf-8",
    )
