from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from tests.bedrock_twin.scenarios import headroom_runtime
from tests.bedrock_twin.scenarios.comparison import (
    HEADROOM_VERSION,
    HeadroomMetrics,
    MismatchClass,
    ScenarioContract,
    ScenarioInputs,
    classify_assessment,
    classify_mismatches,
    deduplicate_mismatches,
)
from tests.bedrock_twin.scenarios.headroom_process import build_headroom_environment
from tests.bedrock_twin.scenarios.headroom_runtime import (
    COMPRESSION_TOOL_RESULT,
    HEADROOM_COMMAND,
    HeadroomRuntimeError,
    RuntimeCommandOutput,
    ScenarioEvidence,
    collect_stats,
    run_adapter_a,
    run_adapter_b,
    run_compression,
    validate_runtime_version,
    wait_for_proxy,
    write_scenario_evidence,
)
from tests.bedrock_twin.usage import UsageLedger, UsageRoute


def test_classification_marks_absent_headroom_usage_as_a_product_bug() -> None:
    # Given: a successful twin and client result with Headroom reporting no usage metrics.
    inputs = ScenarioInputs(
        expected=_usage(12, 2),
        client=_usage(12, 2),
        twin=_usage(12, 2),
        headroom=HeadroomMetrics(
            input_tokens=0,
            output_tokens=0,
            source="stats",
            cost_usd=Decimal(0),
        ),
    )

    # When: the scenario reconciles all three independent views.
    mismatches = classify_mismatches(inputs)

    # Then: a zero Headroom metric is explicit characterization evidence, never a pass.
    assert mismatches[0].classification is MismatchClass.PRODUCT_BUG
    assert mismatches[0].cause == "headroom_reported_zero_usage"


def test_classification_marks_twin_usage_divergence_as_a_twin_contract_bug() -> None:
    # Given: the public client receives the fixture result but the twin ledger differs.
    inputs = ScenarioInputs(
        expected=_usage(12, 2),
        client=_usage(12, 2),
        twin=_usage(11, 2),
        headroom=HeadroomMetrics(
            input_tokens=12,
            output_tokens=2,
            source="stats",
            cost_usd=Decimal(0),
        ),
    )

    # When: the views are compared.
    mismatches = classify_mismatches(inputs)

    # Then: the ledger is identified as the failed contract boundary.
    assert mismatches[0].classification is MismatchClass.TWIN_CONTRACT_BUG
    assert mismatches[0].cause == "twin_usage_diverged_from_expected"


def test_compression_payload_is_fixed_and_exceeds_the_scenario_threshold() -> None:
    # Given / When: the compression scenario's tool-result fixture is loaded.
    token_count = len(COMPRESSION_TOOL_RESULT.split())

    # Then: it cannot silently regress below Headroom's large-input exercise threshold.
    assert token_count > 5_000


def test_scenario_contract_keeps_expected_usage_as_an_independent_typed_source() -> None:
    # Given: the contract-owned expected InvokeModel usage.
    expected = UsageLedger(
        route=UsageRoute.INVOKE_MODEL,
        uncached_input_tokens=0,
        cache_write_5m_input_tokens=1200,
        cache_write_1h_input_tokens=0,
        cache_read_input_tokens=0,
        output_tokens=2,
        request_count=1,
    )

    # When: it crosses the strict scenario boundary.
    contract = ScenarioContract(route=UsageRoute.INVOKE_MODEL, expected_usage=expected)

    # Then: expected data is a typed contract, not copied from a live ledger.
    assert contract.expected_usage == expected


def test_mismatch_prioritizes_adapter_root_and_retains_product_gaps_as_supporting() -> None:
    # Given: the adapter did not return a usable client response and observations are absent.
    inputs = ScenarioInputs(
        expected=_usage(12, 2),
        client=None,
        twin=None,
        headroom=HeadroomMetrics(
            input_tokens=0,
            output_tokens=0,
            source="stats",
            cost_usd=Decimal(0),
        ),
        adapter_causes=("adapter_b_did_not_reach_converse",),
    )

    # When: the scenario classifies all independent observations.
    assessment = classify_assessment(inputs)

    # Then: the adapter failure is root cause; lower-precedence findings remain supporting.
    assert assessment.root is not None
    assert assessment.root.classification is MismatchClass.ADAPTER_BUG
    assert assessment.root.cause == "adapter_b_did_not_reach_converse"
    assert {mismatch.classification for mismatch in assessment.supporting} == {
        MismatchClass.ADAPTER_BUG,
        MismatchClass.TWIN_CONTRACT_BUG,
        MismatchClass.PRODUCT_BUG,
    }


def test_mismatch_deduplication_collapses_same_derivative_cause() -> None:
    # Given: PERF and its derivative outcome report the same absence.
    duplicate = (
        (MismatchClass.PRODUCT_BUG, "proxy_outcome_record_absent"),
        (MismatchClass.PRODUCT_BUG, "proxy_outcome_record_absent"),
    )

    # When: the classification receives both evidence projections.
    mismatches = deduplicate_mismatches(duplicate)

    # Then: one canonical supporting cause remains.
    assert len(mismatches) == 1
    assert mismatches[0].cause == "proxy_outcome_record_absent"


def test_missing_stats_is_typed_product_observation() -> None:
    # Given / When: Headroom's public stats endpoints are unreachable on loopback.
    observations = collect_stats("http://127.0.0.1:1")

    # Then: missing data is explicit evidence, never silently zero metrics.
    assert observations.stats.kind == "missing"
    assert observations.stats.cause == "stats_request_failed"
    assert observations.history.kind == "missing"


def test_malformed_stats_is_typed_product_observation() -> None:
    # Given: both public stats endpoints respond successfully with malformed JSON.
    def _malformed_json(_endpoint: str, _path: str) -> bytes:
        return b"{"

    # When: the scenario parses the observation boundary.
    with patch.object(headroom_runtime, "_get_json", _malformed_json):
        observations = collect_stats("http://127.0.0.1")

    # Then: validation failure is retained as a typed malformed observation.
    assert observations.stats.kind == "malformed"
    assert observations.history.kind == "malformed"


def test_process_exit_is_bounded_and_reported_before_proxy_readiness() -> None:
    # Given: a process surrogate that has already exited.
    class ExitedProcess:
        def poll(self) -> int:
            return 1

    # When / Then: startup stops immediately with a typed runtime failure.
    try:
        wait_for_proxy(ExitedProcess(), "http://127.0.0.1")
    except HeadroomRuntimeError as error:
        assert error.reason == "proxy_exited_before_ready"
    else:
        raise AssertionError("an exited process must fail readiness")


def test_stale_runtime_version_is_rejected_before_proxy_startup() -> None:
    # Given: the pinned command returns a stale public Headroom version string.
    output = RuntimeCommandOutput(
        command=(*HEADROOM_COMMAND, "--version"),
        exit_code=0,
        stdout=b"headroom, version 0.30.0\n",
        stderr=b"",
    )

    # When / Then: it cannot launch a scenario against the wrong package release.
    try:
        _ = validate_runtime_version(output)
    except HeadroomRuntimeError as error:
        assert error.reason == "stale_runtime_version"
    else:
        raise AssertionError("a stale runtime version must be rejected")


def test_headroom_environment_does_not_inherit_unrelated_host_secrets(tmp_path: Path) -> None:
    # Given: a host environment containing unrelated provider, cloud, and source-control secrets.
    inherited = {
        "PATH": "/usr/bin",
        "LANG": "C.UTF-8",
        "ANTHROPIC_API_KEY": "host-anthropic-secret",
        "OPENAI_API_KEY": "host-openai-secret",
        "AWS_PROFILE": "production",
        "GITHUB_TOKEN": "host-github-secret",
    }

    # When: the loopback-only Headroom subprocess environment is built.
    environment = build_headroom_environment(
        tmp_path / "home",
        tmp_path / "workspace",
        8787,
        "http://127.0.0.1:9999",
        inherited,
    )

    # Then: required process context and Twin credentials remain without ambient secrets.
    assert environment["PATH"] == "/usr/bin"
    assert environment["LANG"] == "C.UTF-8"
    assert environment["AWS_ACCESS_KEY_ID"] == "TWINHEADROOMACCESS"
    assert environment["AWS_BEDROCK_RUNTIME_ENDPOINT"] == "http://127.0.0.1:9999"
    assert "ANTHROPIC_API_KEY" not in environment
    assert "OPENAI_API_KEY" not in environment
    assert "AWS_PROFILE" not in environment
    assert "GITHUB_TOKEN" not in environment


def test_adapter_a_nonstream_adapter_b_converse_and_compression_report_every_observed_outcome(
    tmp_path: Path,
) -> None:
    # Given: the pinned proxy and a real loopback-only Bedrock contract twin.
    reports = (run_adapter_a(), run_adapter_b(), run_compression())
    evidence_directory = tmp_path / "oracle-convergence"
    write_scenario_evidence(reports, evidence_directory)

    # When: Adapter A, Adapter B, and the oversized tool-result case traverse it.
    scenario_names = {report.scenario for report in reports}

    # Then: every scenario retains the raw observations and a non-silent classification.
    assert scenario_names == {"adapter_a_nonstream", "adapter_b_converse", "compression"}
    assert all(report.command[: len(HEADROOM_COMMAND)] == HEADROOM_COMMAND for report in reports)
    assert all(report.ledger.request_count <= 1 for report in reports)
    assert all(
        report.perf.evidence.command[-3:] == ("--format", "json", "--raw") for report in reports
    )
    assert all(report.perf.evidence.records or report.perf.kind != "observed" for report in reports)
    assert all(report.outcome.records or report.perf.kind != "observed" for report in reports)
    assert all(report.outcome.source == "proxy_log_perf" for report in reports)
    assert all(report.runtime_version.version == HEADROOM_VERSION for report in reports)
    assert all(
        report.runtime_version.command == (*HEADROOM_COMMAND, "--version") for report in reports
    )
    assert all(report.runtime_version.stdout_sha256 for report in reports)
    assert all(
        report.cleanup.config_before_sha256 == report.cleanup.config_after_sha256
        for report in reports
    )
    assert all(report.cleanup.temporary_home_removed for report in reports)
    assert all(report.cleanup.temporary_workspace_removed for report in reports)
    adapter_b = next(report for report in reports if report.scenario == "adapter_b_converse")
    assert adapter_b.assessment.root is not None
    assert adapter_b.assessment.root.cause == "adapter_b_did_not_reach_converse"
    assert adapter_b.client.observation.kind == "missing"
    assert adapter_b.twin.observation.kind == "missing"
    compression = next(report for report in reports if report.scenario == "compression")
    assert compression.headroom.kind == "observed"
    assert compression.headroom.metrics.tokens_saved > 0 or compression.assessment.root is not None
    assert (
        compression.headroom.metrics.attempted_tokens >= compression.headroom.metrics.tokens_before
    )
    assert compression.headroom.metrics.tokens_before >= compression.headroom.metrics.tokens_after
    adapter_a = next(report for report in reports if report.scenario == "adapter_a_nonstream")
    assert adapter_a.client.observation.kind == "observed"
    assert adapter_a.twin.observation.kind == "observed"
    assert adapter_a.client.observation.usage == adapter_a.ledger.reports[0].usage
    assert adapter_a.twin.observation.usage == adapter_a.ledger.reports[0].usage
    assert adapter_a.expected.cost.kind == "observed"
    assert adapter_a.expected.cost.result.compressed_provider_bill > Decimal(0)
    evidence = ScenarioEvidence.model_validate_json((evidence_directory / "qa.json").read_bytes())
    assert tuple(report.scenario for report in evidence.reports) == tuple(
        report.scenario for report in reports
    )
    assert (evidence_directory / "config-hashes.json").exists()
    assert (evidence_directory / "scenario-matrix.json").exists()


def _usage(input_tokens: int, output_tokens: int) -> UsageLedger:
    return UsageLedger(
        route=UsageRoute.INVOKE_MODEL,
        uncached_input_tokens=input_tokens,
        cache_write_5m_input_tokens=0,
        cache_write_1h_input_tokens=0,
        cache_read_input_tokens=0,
        output_tokens=output_tokens,
        request_count=1,
    )
