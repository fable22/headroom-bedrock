from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path

import httpx
import pytest

from tests.bedrock_twin.app import TwinConfig
from tests.bedrock_twin.cache_ledger import LedgerBucket, LedgerReason
from tests.bedrock_twin.drivers.claude_driver import (
    CLAUDE_CODE_VERSION,
    ClaudeDriver,
    ClaudeDriverError,
    ClaudeDriverFailure,
    ClaudeInvocation,
    ClaudeOutputFormat,
    ClaudeRoute,
    capture_host_persistence,
    isolated_claude_environment,
    isolated_max_subscription_environment,
    max_subscription_environment,
)
from tests.bedrock_twin.reporting import LedgerSnapshot
from tests.bedrock_twin.scenarios.headroom_runtime import running_headroom
from tests.bedrock_twin.server import running_server

MODEL_ID = "us.anthropic.claude-sonnet-4-6:0"
FAKE_SECRET = "twin-test-secret-must-not-leak"
REAL_SMOKE_ENABLED = os.environ.get("CLAUDE_BINARY_SMOKE") == "1"


@pytest.fixture
def fake_claude_binary(tmp_path: Path) -> Path:
    binary = tmp_path / "fake-claude"
    _ = binary.write_text(
        """#!/usr/bin/env python3
import json
import os
import signal
import sys
import time

if "--version" in sys.argv:
    print(os.environ.get("FAKE_CLAUDE_VERSION", "2.1.209 (Claude Code)"))
    raise SystemExit(0)

mode = os.environ.get("FAKE_CLAUDE_MODE", "success")
if mode == "timeout":
    time.sleep(10)
if mode == "nonzero":
    sys.stderr.write("twin-test-secret-must-not-leak")
    raise SystemExit(7)
if mode == "stderr":
    sys.stderr.write("twin-test-secret-must-not-leak")
if mode == "interrupted":
    os.kill(os.getpid(), signal.SIGINT)
if mode == "malformed_stream":
    print('{"type":')
    raise SystemExit(0)
if "stream-json" in sys.argv:
    print(json.dumps({"type": "system"}))
usage = {"input_tokens": 12, "output_tokens": 2}
model_usage = {}
if mode in ("model_usage", "partial_model_usage", "model_usage_with_uncached"):
    usage = {
        "input_tokens": 0,
        "output_tokens": 2 if mode == "partial_model_usage" else 0,
    }
    if mode == "partial_model_usage":
        usage["cache_read_input_tokens"] = 0
        usage["cache_creation_input_tokens"] = 0
    model_usage = {"model": {
        "inputTokens": 2 if mode == "model_usage_with_uncached" else 0,
        "outputTokens": 2,
        "cacheReadInputTokens": 12,
        "cacheCreationInputTokens": 0,
    }}
result = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "result": "TWIN_OK",
    "num_turns": 1,
    "duration_ms": 1,
    "usage": usage,
}
if model_usage:
    result["modelUsage"] = model_usage
print(json.dumps(result))
if mode == "trailing_event":
    print(json.dumps({"type": "system"}))
""",
        encoding="utf-8",
    )
    _ = binary.chmod(0o755)
    return binary


def _environment(mode: str) -> dict[str, str]:
    return {"PATH": os.environ["PATH"], "FAKE_CLAUDE_MODE": mode}


def _invocation(
    tmp_path: Path,
    environment: Mapping[str, str],
    output_format: ClaudeOutputFormat = ClaudeOutputFormat.JSON,
) -> ClaudeInvocation:
    return ClaudeInvocation(
        prompt="Return TWIN_OK.",
        model=MODEL_ID,
        output_format=output_format,
        timeout_seconds=0.1,
        working_directory=tmp_path,
        environment=environment,
    )


def test_fake_claude_driver_enforces_exact_version_and_summarizes_json_result(
    fake_claude_binary: Path, tmp_path: Path
) -> None:
    # Given: the pinned fake binary emits the exact Claude Code version and a JSON result.
    driver = ClaudeDriver(fake_claude_binary)
    invocation = _invocation(tmp_path, _environment("success"))

    # When: the driver verifies the executable then runs the headless command.
    version = driver.verify_version(invocation.environment, tmp_path)
    result = driver.run(invocation)

    # Then: the only retained assistant data is structural metadata and a digest.
    assert version.version == CLAUDE_CODE_VERSION
    assert result.result_sha256 == hashlib.sha256(b"TWIN_OK").hexdigest()
    assert result.result_bytes == len(b"TWIN_OK")
    assert result.usage.input_tokens == 12
    assert result.usage.output_tokens == 2
    assert result.receipt.stderr_bytes == 0


@pytest.mark.parametrize(
    ("mode", "expected_input_tokens"),
    (("model_usage", 12), ("partial_model_usage", 12), ("model_usage_with_uncached", 14)),
)
def test_fake_claude_driver_uses_model_usage_for_zero_aggregate_counters(
    fake_claude_binary: Path,
    tmp_path: Path,
    mode: str,
    expected_input_tokens: int,
) -> None:
    # Given: at least one aggregate counter is zero while per-model usage is complete.
    driver = ClaudeDriver(fake_claude_binary)
    invocation = _invocation(tmp_path, _environment(mode))

    # When: the driver summarizes the successful result.
    result = driver.run(invocation)

    # Then: cache-read input and output counters retain nonzero usage provenance.
    assert result.usage.input_tokens == expected_input_tokens
    assert result.usage.output_tokens == 2
    assert result.usage.cache_read_input_tokens == 12
    assert result.usage.cache_creation_input_tokens == 0
    assert result.usage.cache_counters_observed


def test_fake_claude_driver_rejects_a_version_other_than_2_1_209(
    fake_claude_binary: Path, tmp_path: Path
) -> None:
    # Given: a binary which reports a previously pinned Claude Code release.
    driver = ClaudeDriver(fake_claude_binary)
    environment = {**_environment("success"), "FAKE_CLAUDE_VERSION": "2.1.208 (Claude Code)"}

    # When / Then: version verification fails before any smoke invocation can run.
    with pytest.raises(ClaudeDriverError) as captured:
        _ = driver.verify_version(environment, tmp_path)

    assert captured.value.reason is ClaudeDriverFailure.VERSION_MISMATCH


@pytest.mark.parametrize(
    ("mode", "output_format", "expected_reason"),
    (
        ("nonzero", ClaudeOutputFormat.JSON, ClaudeDriverFailure.NONZERO_EXIT),
        ("stderr", ClaudeOutputFormat.JSON, ClaudeDriverFailure.UNEXPECTED_STDERR),
        ("malformed_stream", ClaudeOutputFormat.STREAM_JSON, ClaudeDriverFailure.MALFORMED_STREAM),
        ("trailing_event", ClaudeOutputFormat.STREAM_JSON, ClaudeDriverFailure.MALFORMED_STREAM),
        ("interrupted", ClaudeOutputFormat.JSON, ClaudeDriverFailure.INTERRUPTED),
    ),
)
def test_fake_claude_driver_rejects_invalid_process_outcomes(
    fake_claude_binary: Path,
    tmp_path: Path,
    mode: str,
    output_format: ClaudeOutputFormat,
    expected_reason: ClaudeDriverFailure,
) -> None:
    # Given: a fake binary configured to produce one unsafe process outcome.
    driver = ClaudeDriver(fake_claude_binary)
    invocation = _invocation(tmp_path, _environment(mode), output_format)

    # When / Then: the driver returns a typed failure without retaining output prose.
    with pytest.raises(ClaudeDriverError) as captured:
        _ = driver.run(invocation)

    assert captured.value.reason is expected_reason
    assert FAKE_SECRET not in str(captured.value)
    assert FAKE_SECRET not in repr(captured.value)


def test_fake_claude_driver_reports_missing_binary_and_bounded_timeout(tmp_path: Path) -> None:
    # Given: one absent executable and one fake executable that never completes.
    missing = ClaudeDriver(tmp_path / "missing-claude")
    timeout_binary = tmp_path / "timeout-claude"
    _ = timeout_binary.write_text("#!/bin/sh\nsleep 10\n", encoding="utf-8")
    _ = timeout_binary.chmod(0o755)

    # When / Then: both failures are typed and the timeout is bounded by the invocation.
    with pytest.raises(ClaudeDriverError) as missing_error:
        _ = missing.run(_invocation(tmp_path, _environment("success")))
    with pytest.raises(ClaudeDriverError) as timeout_error:
        _ = ClaudeDriver(timeout_binary).run(_invocation(tmp_path, _environment("timeout")))

    assert missing_error.value.reason is ClaudeDriverFailure.MISSING_BINARY
    assert timeout_error.value.reason is ClaudeDriverFailure.TIMED_OUT


def test_isolated_claude_environment_owns_temporary_config_and_bedrock_route(
    tmp_path: Path,
) -> None:
    # Given: a local Headroom endpoint and an inherited API-key credential that must not leak in.
    route = ClaudeRoute(endpoint="http://127.0.0.1:8787", model=MODEL_ID, stream=True)
    inherited = {
        "PATH": os.environ["PATH"],
        "ANTHROPIC_API_KEY": FAKE_SECRET,
        "GITHUB_TOKEN": FAKE_SECRET,
    }

    # When: the driver creates the complete isolated Claude environment.
    with isolated_claude_environment(route, inherited) as isolation:
        config_directory = isolation.config_directory
        root = isolation.root
        invocation = _invocation(tmp_path, isolation.environment, ClaudeOutputFormat.STREAM_JSON)

        # Then: the route has no host config or API-key path and blocks non-stream fallback.
        assert isolation.environment["HOME"] == str(isolation.home)
        assert isolation.environment["CLAUDE_CONFIG_DIR"] == str(config_directory)
        assert isolation.environment["ANTHROPIC_BEDROCK_BASE_URL"] == route.endpoint
        assert isolation.environment["CLAUDE_CODE_USE_BEDROCK"] == "1"
        assert isolation.environment["CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK"] == "1"
        assert "ANTHROPIC_API_KEY" not in isolation.environment
        assert "GITHUB_TOKEN" not in isolation.environment
        assert invocation.model == route.model

    assert not root.exists()
    assert not config_directory.exists()


def test_max_subscription_environment_removes_provider_routing_and_unrelated_secrets(
    tmp_path: Path,
) -> None:
    # Given: ambient provider routes and unrelated credentials surrounding intended Max auth.
    inherited = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude-config"),
        "CLAUDE_CODE_OAUTH_TOKEN": "intended-max-auth",
        "HTTPS_PROXY": "http://proxy.invalid",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "ANTHROPIC_BEDROCK_BASE_URL": "https://bedrock.invalid",
        "ANTHROPIC_API_KEY": FAKE_SECRET,
        "AWS_PROFILE": "production",
        "GITHUB_TOKEN": FAKE_SECRET,
    }

    # When: the bounded subscription preflight environment is constructed.
    environment = max_subscription_environment(inherited)

    # Then: only the intended auth/config locations survive; provider routing and secrets do not.
    assert environment["HOME"] == str(tmp_path)
    assert environment["CLAUDE_CONFIG_DIR"] == str(tmp_path / "claude-config")
    assert environment["CLAUDE_CODE_OAUTH_TOKEN"] == "intended-max-auth"
    assert environment["HTTPS_PROXY"] == "http://proxy.invalid"
    assert "CLAUDE_CODE_USE_BEDROCK" not in environment
    assert "ANTHROPIC_BEDROCK_BASE_URL" not in environment
    assert "ANTHROPIC_API_KEY" not in environment
    assert "AWS_PROFILE" not in environment
    assert "GITHUB_TOKEN" not in environment


def test_host_persistence_snapshot_detects_transcript_mutation(tmp_path: Path) -> None:
    # Given: an otherwise empty Claude home captured before a transcript is written.
    config_directory = tmp_path / ".claude"
    transcripts = config_directory / "transcripts"
    sessions = config_directory / "sessions"
    transcripts.mkdir(parents=True)
    sessions.mkdir()
    _ = (config_directory / ".credentials.json").write_text("credential", encoding="utf-8")
    _ = (sessions / "active.json").write_text("session", encoding="utf-8")
    environment = {"HOME": str(tmp_path)}
    before = capture_host_persistence(environment)

    # When: Claude writes one transcript record.
    _ = (transcripts / "run.jsonl").write_text('{"type":"result"}\n', encoding="utf-8")
    after = capture_host_persistence(environment)

    # Then: the persistence boundary observes the mutation without retaining transcript prose.
    assert before.transcripts.file_count == 0
    assert after.transcripts.file_count == 1
    assert before.transcripts.sha256 != after.transcripts.sha256
    assert before.credentials == after.credentials
    assert before.sessions == after.sessions


def test_isolated_max_environment_copies_only_credentials_and_removes_temporary_state(
    tmp_path: Path,
) -> None:
    # Given: host Claude credentials alongside settings that must not enter the preflight sandbox.
    host_home = tmp_path / "host-home"
    host_config = tmp_path / "custom-claude-config"
    host_config.mkdir(parents=True)
    _ = (host_config / ".credentials.json").write_text('{"oauth":"token"}\n', encoding="utf-8")
    _ = (host_config / "settings.json").write_text('{"private":true}\n', encoding="utf-8")
    inherited = {
        "PATH": os.environ["PATH"],
        "HOME": str(host_home),
        "CLAUDE_CONFIG_DIR": str(host_config),
    }

    # When: a Max subscription preflight environment is isolated.
    with isolated_max_subscription_environment(inherited) as isolation:
        root = isolation.root
        credentials = isolation.config_directory / ".credentials.json"

        # Then: only credentials cross the boundary and every writable location is temporary.
        assert isolation.home != host_home
        assert isolation.environment["HOME"] == str(isolation.home)
        assert isolation.environment["CLAUDE_CONFIG_DIR"] == str(isolation.config_directory)
        assert credentials.read_text(encoding="utf-8") == '{"oauth":"token"}\n'
        assert credentials.stat().st_mode & 0o777 == 0o600
        assert not (isolation.config_directory / "settings.json").exists()

    assert not root.exists()


def test_fake_preflight_attributes_writable_state_to_removed_sandbox(
    fake_claude_binary: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a host credential source and a fake Claude binary that performs no host writes.
    host_home = tmp_path / "host-home"
    host_config = host_home / ".claude"
    host_config.mkdir(parents=True)
    _ = (host_config / ".credentials.json").write_text("credential", encoding="utf-8")
    monkeypatch.setenv("HOME", str(host_home))
    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)

    # When: the full preflight executes through its isolated writable state.
    preflight = ClaudeDriver(fake_claude_binary).preflight(tmp_path)

    # Then: sandbox state is attributable and removed while host auth/session state is unchanged.
    assert preflight.isolated_before.credentials.file_count == 1
    assert preflight.isolated_before.transcripts == preflight.isolated_after.transcripts
    assert preflight.isolated_before.sessions == preflight.isolated_after.sessions
    assert preflight.temporary_state_removed
    assert preflight.before.credentials == preflight.after.credentials
    assert preflight.before.sessions == preflight.after.sessions


@pytest.mark.skipif(
    not REAL_SMOKE_ENABLED, reason="set CLAUDE_BINARY_SMOKE=1 for the real Claude smoke"
)
def test_real_claude_preflight_reports_persistence_deltas_without_assistant_prose(
    tmp_path: Path,
) -> None:
    # Given: the installed Claude Code binary and the user's existing authenticated configuration.
    driver = ClaudeDriver(Path(os.environ.get("CLAUDE_BINARY", "claude")))

    # When: two bounded no-bare headless `hi` preflights execute against the Max backend.
    first = driver.preflight(tmp_path)
    second = driver.preflight(tmp_path)

    # Then: cache telemetry is observable without retaining prose or persistent session state.
    assert first.version.version == CLAUDE_CODE_VERSION
    assert first.result.result_bytes > 0
    assert first.result.usage.cache_counters_observed
    assert first.result.usage.cache_creation_input_tokens > 0
    assert second.result.usage.cache_counters_observed
    assert second.result.usage.cache_read_input_tokens > 0
    assert (
        first.before.settings
        == first.after.settings
        == second.before.settings
        == second.after.settings
    )
    assert (
        first.before.history == first.after.history == second.before.history == second.after.history
    )
    assert (
        first.before.projects
        == first.after.projects
        == second.before.projects
        == second.after.projects
    )
    assert (
        first.before.user_metadata
        == first.after.user_metadata
        == second.before.user_metadata
        == second.after.user_metadata
    )
    assert first.before.credentials == first.after.credentials == second.before.credentials
    assert second.before.credentials == second.after.credentials
    assert first.before.sessions == first.after.sessions == second.before.sessions
    assert second.before.sessions == second.after.sessions
    assert first.isolated_before.transcripts == first.isolated_after.transcripts
    assert second.isolated_before.transcripts == second.isolated_after.transcripts
    assert first.temporary_state_removed
    assert second.temporary_state_removed


@pytest.mark.skipif(
    not REAL_SMOKE_ENABLED, reason="set CLAUDE_BINARY_SMOKE=1 for the real Claude smoke"
)
@pytest.mark.parametrize(
    ("disable_nonstreaming_fallback", "output_format"),
    (
        pytest.param(False, ClaudeOutputFormat.JSON, id="json-output"),
        pytest.param(True, ClaudeOutputFormat.STREAM_JSON, id="stream-json-output"),
    ),
)
def test_real_claude_output_modes_reach_twin_over_native_stream_transport(
    disable_nonstreaming_fallback: bool,
    output_format: ClaudeOutputFormat,
) -> None:
    # Given: an unsigned local twin and a pinned Headroom Bedrock passthrough endpoint.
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
            route = ClaudeRoute(
                endpoint=runtime.endpoint,
                model=MODEL_ID,
                stream=disable_nonstreaming_fallback,
            )
            inherited = {"PATH": os.environ["PATH"]}
            with isolated_claude_environment(route, inherited) as isolation:
                root = isolation.root
                driver = ClaudeDriver(Path(os.environ.get("CLAUDE_BINARY", "claude")))
                version = driver.verify_version(isolation.environment, isolation.workspace)
                result = driver.run(
                    ClaudeInvocation(
                        prompt="Return TWIN_OK.",
                        model=route.model,
                        output_format=output_format,
                        timeout_seconds=60.0,
                        working_directory=isolation.workspace,
                        environment=isolation.environment,
                    )
                )
            ledger = _ledger(twin.base_url)

    # Then: both output modes preserve provenance over Claude's streaming Bedrock transport.
    inference_reports = tuple(report for report in ledger.reports if report.model_id is not None)
    target_operations = tuple(
        report.operation for report in inference_reports if report.model_id == MODEL_ID
    )
    assert version.version == CLAUDE_CODE_VERSION
    assert result.result_sha256 == hashlib.sha256(b"TWIN_OK").hexdigest()
    assert result.usage.observed
    assert inference_reports
    assert any(report.model_id == MODEL_ID for report in inference_reports)
    assert "InvokeModel" not in target_operations
    assert "InvokeModelWithResponseStream" in target_operations
    assert not root.exists()


@pytest.mark.skipif(
    not REAL_SMOKE_ENABLED, reason="set CLAUDE_BINARY_SMOKE=1 for the real Claude smoke"
)
def test_real_claude_repeated_headless_request_reuses_twin_cacheable_prefix() -> None:
    # Given: one Twin and Headroom process retain state across three identical Claude invocations.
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
            route = ClaudeRoute(endpoint=runtime.endpoint, model=MODEL_ID, stream=True)
            with isolated_claude_environment(route, {"PATH": os.environ["PATH"]}) as isolation:
                driver = ClaudeDriver(Path(os.environ.get("CLAUDE_BINARY", "claude")))
                invocation = ClaudeInvocation(
                    prompt="Return TWIN_OK.",
                    model=route.model,
                    output_format=ClaudeOutputFormat.JSON,
                    timeout_seconds=60.0,
                    working_directory=isolation.workspace,
                    environment=isolation.environment,
                )

                # When: the same real Claude Code headless request runs three times.
                first = driver.run(invocation)
                second = driver.run(invocation)
                third = driver.run(invocation)
            ledger = _ledger(twin.base_url)

    # Then: the actual cacheable prefix produces one write followed by two reads.
    assert tuple(event.bucket for event in ledger.ledger.events) == (
        LedgerBucket.WRITE,
        LedgerBucket.READ,
        LedgerBucket.READ,
    )
    assert tuple(event.reason for event in ledger.ledger.events) == (
        LedgerReason.FIRST_WRITE,
        LedgerReason.CACHE_HIT,
        LedgerReason.CACHE_HIT,
    )
    assert first.usage.cache_creation_input_tokens > 0
    assert second.usage.cache_read_input_tokens > 0
    assert third.usage.cache_read_input_tokens > 0


def _ledger(base_url: str) -> LedgerSnapshot:
    with httpx.Client() as client:
        response = client.get(f"{base_url}/__twin/ledger")
    _ = response.raise_for_status()
    return LedgerSnapshot.model_validate_json(response.content)
