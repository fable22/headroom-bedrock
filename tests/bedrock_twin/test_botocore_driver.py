from __future__ import annotations

import os
import socket

import httpx
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError, EventStreamError
from pydantic import TypeAdapter

from tests.bedrock_twin.app import TwinConfig
from tests.bedrock_twin.drivers import LoopbackSocketGuard
from tests.bedrock_twin.drivers.botocore_driver import (
    BotocoreTwinDriver,
    DecodedUsage,
    DriverDecodeError,
)
from tests.bedrock_twin.faults import FaultKind
from tests.bedrock_twin.reporting import LedgerSnapshot
from tests.bedrock_twin.server import running_server


def _ledger(base_url: str) -> LedgerSnapshot:
    with httpx.Client() as client:
        response = client.get(f"{base_url}/__twin/ledger")
    _ = response.raise_for_status()
    return LedgerSnapshot.model_validate_json(response.content)


def _unbound_loopback_endpoint() -> str:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        _ = listener.bind(("127.0.0.1", 0))
        _, port = TypeAdapter(tuple[str, int]).validate_python(listener.getsockname())
    finally:
        listener.close()
    return f"http://127.0.0.1:{port}"


def test_botocore_driver_executes_the_public_five_operation_matrix() -> None:
    # Given: the signed local twin, static session credentials, and a socket-boundary guard.
    with running_server(TwinConfig()) as twin, LoopbackSocketGuard() as sockets:
        with BotocoreTwinDriver(twin.base_url) as driver:
            # When: the five generated public botocore operations execute against the twin.
            profiles = driver.list_inference_profiles()
            invoke = driver.invoke_model()
            invoke_stream = driver.invoke_model_with_response_stream()
            converse = driver.converse()
            converse_stream = driver.converse_stream()
            observations = driver.request_observations
        ledger = _ledger(twin.base_url)

    # Then: every response is decoded exactly, accounted once, and reached only loopback.
    assert profiles == ("us.anthropic.claude-sonnet-4-6",)
    assert invoke.text == "TWIN_OK"
    assert invoke.usage == DecodedUsage(
        input_tokens=0,
        cache_write_input_tokens=1200,
        cache_read_input_tokens=0,
        output_tokens=2,
    )
    assert invoke_stream.text == "TWIN_OK"
    assert invoke_stream.usage == DecodedUsage(
        input_tokens=1200,
        cache_write_input_tokens=0,
        cache_read_input_tokens=0,
        output_tokens=2,
    )
    assert converse.text == "TWIN_OK"
    assert converse.usage == DecodedUsage(
        input_tokens=12,
        cache_write_input_tokens=1200,
        cache_read_input_tokens=0,
        output_tokens=2,
    )
    assert converse_stream.text == "TWIN_OK"
    assert converse_stream.usage == DecodedUsage(
        input_tokens=12,
        cache_write_input_tokens=0,
        cache_read_input_tokens=0,
        output_tokens=2,
    )
    assert tuple(report.operation for report in ledger.reports) == (
        "ListInferenceProfiles",
        "InvokeModel",
        "InvokeModelWithResponseStream",
        "Converse",
        "ConverseStream",
    )
    assert ledger.request_count == 4
    assert tuple(event.cache_write_tokens for event in ledger.ledger.events) == (1200, 1200)
    assert all(destination.host == "127.0.0.1" for destination in sockets.attempted_destinations)
    assert len(observations) == 5


def test_botocore_driver_observes_bedrock_sigv4_and_percent_escaped_model_paths() -> None:
    # Given: a live signature-valid twin and its public botocore driver.
    with (
        running_server(TwinConfig()) as twin,
        LoopbackSocketGuard(),
        BotocoreTwinDriver(twin.base_url) as driver,
    ):
        # When: all operations send their generated requests.
        _ = driver.list_inference_profiles()
        _ = driver.invoke_model()
        _ = driver.invoke_model_with_response_stream()
        _ = driver.converse()
        _ = driver.converse_stream()
        observations = driver.request_observations

    # Then: botocore signs Bedrock scopes and encodes the `:0` model suffix on the wire.
    assert tuple(observation.credential_service for observation in observations) == (
        "bedrock",
        "bedrock",
        "bedrock",
        "bedrock",
        "bedrock",
    )
    assert all("x-amz-security-token" in observation.signed_headers for observation in observations)
    assert "%3A0" in observations[1].url
    assert "%3A0" in observations[2].url
    assert "%3A0" in observations[3].url
    assert "%3A0" in observations[4].url
    assert "x-amzn-bedrock-accept" not in observations[1].signed_headers
    assert "x-amzn-bedrock-accept" in observations[2].signed_headers


def test_botocore_driver_bounds_validation_throttle_timeout_and_modeled_stream_requests() -> None:
    # Given: a signed twin with a separate public client for each deterministic fault.
    with running_server(TwinConfig()) as twin, LoopbackSocketGuard():
        with BotocoreTwinDriver(twin.base_url, fault=FaultKind.VALIDATION) as validation_driver:
            # When: the server returns a modeled validation error.
            with pytest.raises(ClientError, match="ValidationException"):
                _ = validation_driver.invoke_model()
            validation_requests = len(validation_driver.request_observations)

        with BotocoreTwinDriver(twin.base_url, fault=FaultKind.THROTTLE) as throttle_driver:
            # When: the server returns a modeled throttle error under standard retries.
            with pytest.raises(ClientError, match="ThrottlingException"):
                _ = throttle_driver.invoke_model()
            throttle_requests = len(throttle_driver.request_observations)

        with BotocoreTwinDriver(twin.base_url, fault=FaultKind.TIMEOUT) as timeout_driver:
            # When: the server returns a modeled timeout error under standard retries.
            with pytest.raises(ClientError, match="ModelTimeoutException"):
                _ = timeout_driver.invoke_model()
            timeout_requests = len(timeout_driver.request_observations)

        with BotocoreTwinDriver(
            twin.base_url, fault=FaultKind.MODELED_STREAM_EXCEPTION
        ) as stream_driver:
            # When: a HTTP-200 EventStream carries a modeled exception member.
            with pytest.raises(EventStreamError, match="internalServerException"):
                _ = stream_driver.invoke_model_with_response_stream()
            stream_requests = len(stream_driver.request_observations)

        ledger = _ledger(twin.base_url)

    # Then: no error path can issue unbounded requests or duplicate stream accounting.
    assert validation_requests == 1
    assert throttle_requests == 3
    assert timeout_requests == 3
    assert stream_requests == 1
    assert ledger.request_count == (
        validation_requests + throttle_requests + timeout_requests + stream_requests
    )
    assert tuple(report.fault for report in ledger.reports).count("modeled_stream_exception") == 1
    assert ledger.ledger.events == ()


def test_botocore_driver_reports_missing_endpoint_and_malformed_success_as_failures() -> None:
    # Given: one unused loopback port and one server-selected malformed payload.
    missing_endpoint = _unbound_loopback_endpoint()
    with (
        LoopbackSocketGuard() as missing_sockets,
        BotocoreTwinDriver(missing_endpoint) as missing_driver,
        pytest.raises(EndpointConnectionError),
    ):
        # When: generated botocore tries the unavailable local endpoint.
        _ = missing_driver.invoke_model()

    with (
        running_server(TwinConfig()) as twin,
        LoopbackSocketGuard(),
        BotocoreTwinDriver(twin.base_url, fault=FaultKind.MALFORMED_SUCCESS) as driver,
    ):
        # When: the local server returns HTTP 200 with invalid native JSON.
        with pytest.raises(DriverDecodeError, match="invalid_native_response"):
            _ = driver.invoke_model()
        ledger = _ledger(twin.base_url)

    # Then: diagnostics stay local and the malformed response is never treated as success.
    assert tuple(destination.host for destination in missing_sockets.attempted_destinations) == (
        "127.0.0.1",
        "127.0.0.1",
        "127.0.0.1",
    )
    assert ledger.request_count == 1
    assert ledger.reports[0].fault == "malformed_success"


def test_botocore_driver_is_cleanly_reusable_after_an_interrupted_twin_restart() -> None:
    # Given: two ephemeral twin lifecycles, modeling a completed then restarted local process.
    with LoopbackSocketGuard() as sockets:
        with (
            running_server(TwinConfig()) as first,
            BotocoreTwinDriver(first.base_url) as first_driver,
        ):
            # When: the first client completes before its twin exits.
            first_profiles = first_driver.list_inference_profiles()
        with (
            running_server(TwinConfig()) as second,
            BotocoreTwinDriver(second.base_url) as second_driver,
        ):
            # When: a fresh client uses the replacement process.
            second_profiles = second_driver.list_inference_profiles()

    # Then: neither lifecycle leaks a client or routes beyond loopback.
    assert first_profiles == second_profiles == ("us.anthropic.claude-sonnet-4-6",)
    assert len(sockets.attempted_destinations) == 2
    assert all(destination.host == "127.0.0.1" for destination in sockets.attempted_destinations)


def test_botocore_driver_interoperability_owns_explicit_and_service_environment_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: no inherited service endpoint controls and a live loopback twin.
    monkeypatch.delenv("AWS_ENDPOINT_URL_BEDROCK", raising=False)
    monkeypatch.delenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", raising=False)
    with running_server(TwinConfig()) as twin, LoopbackSocketGuard() as sockets:
        with BotocoreTwinDriver(twin.base_url) as driver:
            # When: the explicit control-plane and runtime clients use the owned environment.
            assert os.environ["AWS_ENDPOINT_URL_BEDROCK"] == twin.base_url
            assert os.environ["AWS_ENDPOINT_URL_BEDROCK_RUNTIME"] == twin.base_url
            profiles = driver.list_inference_profiles()
            completion = driver.converse()
            observations = driver.request_observations
        ledger = _ledger(twin.base_url)

    # Then: explicit clients and service controls reach only the same twin and clean up.
    assert profiles == ("us.anthropic.claude-sonnet-4-6",)
    assert completion.text == "TWIN_OK"
    assert all(observation.url.startswith(twin.base_url) for observation in observations)
    assert ledger.request_count == 1
    assert all(destination.host == "127.0.0.1" for destination in sockets.attempted_destinations)
    assert "AWS_ENDPOINT_URL_BEDROCK" not in os.environ
    assert "AWS_ENDPOINT_URL_BEDROCK_RUNTIME" not in os.environ


@pytest.mark.parametrize(
    ("endpoint_variable", "reason"),
    [
        ("AWS_ENDPOINT_URL_BEDROCK", "conflicting_control_endpoint"),
        ("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "conflicting_runtime_endpoint"),
    ],
)
def test_botocore_driver_rejects_conflicting_service_endpoint(
    endpoint_variable: str, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a service endpoint that conflicts with the explicit twin endpoint.
    conflicting_endpoint = _unbound_loopback_endpoint()
    monkeypatch.setenv(endpoint_variable, conflicting_endpoint)
    with (
        running_server(TwinConfig()) as twin,
        LoopbackSocketGuard() as sockets,
        pytest.raises(DriverDecodeError) as captured,
        BotocoreTwinDriver(twin.base_url),
    ):
        # When: the driver is constructed with the conflicting endpoint control.
        pass

    # Then: no request is made and the conflict has one deterministic driver reason.
    assert captured.value.reason == reason
    assert sockets.attempted_destinations == []
    assert os.environ[endpoint_variable] == conflicting_endpoint


def test_botocore_driver_interoperability_reports_public_modeled_converse_stream_error() -> None:
    # Given: the live twin emits its modeled ConverseStream validation exception.
    with running_server(TwinConfig()) as twin, LoopbackSocketGuard() as sockets:
        with BotocoreTwinDriver(twin.base_url, fault=FaultKind.MODELED_STREAM_EXCEPTION) as driver:
            # When: the real public botocore stream is consumed.
            with pytest.raises(DriverDecodeError) as captured:
                _ = driver.converse_stream()
            request_count = len(driver.request_observations)
        ledger = _ledger(twin.base_url)

    # Then: the public member keeps its code without inventing an unavailable message.
    assert captured.value.reason == "modeled_converse_stream_error"
    assert captured.value.code == "validationException"
    assert captured.value.message is None
    assert request_count == 1
    assert ledger.request_count == 1
    assert ledger.ledger.events == ()
    assert all(destination.host == "127.0.0.1" for destination in sockets.attempted_destinations)
