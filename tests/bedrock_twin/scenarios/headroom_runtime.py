from __future__ import annotations

import json
from typing import TYPE_CHECKING, Final

from tests.bedrock_twin.app import TwinConfig
from tests.bedrock_twin.scenarios.headroom_evidence import write_scenario_evidence
from tests.bedrock_twin.scenarios.headroom_models import ScenarioEvidence
from tests.bedrock_twin.scenarios.headroom_observations import (
    ReportInput,
    adapter_b_causes,
    build_report,
    capture_client_usage,
    cleanup_report,
    expected_usage,
    get_json,
    ledger_snapshot,
    native_request,
    post_json,
)
from tests.bedrock_twin.scenarios.headroom_observations import (
    collect_stats as collect_observations,
)
from tests.bedrock_twin.scenarios.headroom_process import (
    HEADROOM_COMMAND,
    HeadroomRuntimeError,
    RuntimeCommandOutput,
    running_headroom,
    validate_runtime_version,
    wait_for_proxy,
)
from tests.bedrock_twin.server import running_server
from tests.bedrock_twin.usage import UsageRoute

if TYPE_CHECKING:
    from tests.bedrock_twin.scenarios.headroom_models import ScenarioReport, StatsEvidence

COMPRESSION_TOOL_RESULT: Final = "twin-tool-result " * 5_001
MODEL_ID: Final = "us.anthropic.claude-sonnet-4-6:0"
_get_json = get_json
__all__ = (
    "COMPRESSION_TOOL_RESULT",
    "HEADROOM_COMMAND",
    "HeadroomRuntimeError",
    "RuntimeCommandOutput",
    "ScenarioEvidence",
    "collect_stats",
    "run_adapter_a",
    "run_adapter_b",
    "run_compression",
    "running_headroom",
    "validate_runtime_version",
    "wait_for_proxy",
    "write_scenario_evidence",
)


def collect_stats(endpoint: str) -> StatsEvidence:
    return collect_observations(endpoint, fetch=_get_json)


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
            response = post_json(
                runtime.endpoint,
                f"/model/{MODEL_ID}/invoke",
                native_request(),
                {"content-type": "application/json", "accept": "application/json"},
            )
            report = build_report(
                ReportInput(
                    scenario="adapter_a_nonstream",
                    runtime=runtime,
                    response=response,
                    expected=expected_usage(UsageRoute.INVOKE_MODEL, 1200),
                    client=capture_client_usage(response, UsageRoute.INVOKE_MODEL),
                    ledger=ledger_snapshot(twin.base_url),
                    request_tool_result_tokens=0,
                )
            )
        return cleanup_report(report, runtime)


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
            response = post_json(
                runtime.endpoint,
                "/v1/messages",
                body,
                {"content-type": "application/json", "x-api-key": "twin-client-key"},
            )
            ledger = ledger_snapshot(twin.base_url)
            report = build_report(
                ReportInput(
                    scenario="adapter_b_converse",
                    runtime=runtime,
                    response=response,
                    expected=expected_usage(UsageRoute.CONVERSE, 12),
                    client=capture_client_usage(response, UsageRoute.CONVERSE),
                    ledger=ledger,
                    request_tool_result_tokens=0,
                    adapter_causes=adapter_b_causes(ledger),
                )
            )
        return cleanup_report(report, runtime)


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
            response = post_json(
                runtime.endpoint,
                f"/model/{MODEL_ID}/invoke",
                native_request(COMPRESSION_TOOL_RESULT),
                {"content-type": "application/json", "accept": "application/json"},
            )
            report = build_report(
                ReportInput(
                    scenario="compression",
                    runtime=runtime,
                    response=response,
                    expected=expected_usage(UsageRoute.INVOKE_MODEL, 1200),
                    client=capture_client_usage(response, UsageRoute.INVOKE_MODEL),
                    ledger=ledger_snapshot(twin.base_url),
                    request_tool_result_tokens=len(COMPRESSION_TOOL_RESULT.split()),
                )
            )
        return cleanup_report(report, runtime)
