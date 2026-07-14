from __future__ import annotations

import json
from typing import Final

import pytest
from fastapi.testclient import TestClient
from pydantic import TypeAdapter, ValidationError

from tests.bedrock_twin.app import TwinConfig, create_app
from tests.bedrock_twin.eventstream import EventStreamDecodeError, decode_messages
from tests.bedrock_twin.models import JsonValue

JSON_VALUE_ADAPTER: Final[TypeAdapter[JsonValue]] = TypeAdapter[JsonValue](JsonValue)


def _native_request_body() -> bytes:
    return json.dumps(
        {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 2,
            "messages": [{"role": "user", "content": "Return the twin token."}],
        },
        separators=(",", ":"),
    ).encode()


def _client() -> TestClient:
    return TestClient(create_app(TwinConfig(allow_unsigned=True)))


def test_validation_throttle_timeout_and_malformed_success_are_deterministic() -> None:
    # Given: a malformed payload and valid requests selecting each bounded HTTP fault.
    body = _native_request_body()
    with _client() as client:
        # When: the contract route receives the ordinary and injected invalid cases.
        malformed_request = client.post(
            "/model/us.anthropic.claude-sonnet-4-6/invoke",
            content=b'{"messages":[]}',
            headers={"content-type": "application/json", "accept": "application/json"},
        )
        throttle = client.post(
            "/model/us.anthropic.claude-sonnet-4-6/invoke",
            content=body,
            headers={
                "content-type": "application/json",
                "accept": "application/json",
                "x-twin-fault": "throttle",
            },
        )
        timeout = client.post(
            "/model/us.anthropic.claude-sonnet-4-6/invoke",
            content=body,
            headers={
                "content-type": "application/json",
                "accept": "application/json",
                "x-twin-fault": "timeout",
            },
        )
        malformed_success = client.post(
            "/model/us.anthropic.claude-sonnet-4-6/invoke",
            content=body,
            headers={
                "content-type": "application/json",
                "accept": "application/json",
                "x-twin-fault": "malformed_success",
            },
        )

    # Then: failure classes retain bounded, inspectable status and body contracts.
    assert (malformed_request.status_code, malformed_request.json()["__type"]) == (
        400,
        "ValidationException",
    )
    assert (throttle.status_code, throttle.json()["__type"]) == (429, "ThrottlingException")
    assert (timeout.status_code, timeout.json()["__type"]) == (504, "ModelTimeoutException")
    assert malformed_success.status_code == 200
    with pytest.raises(ValidationError):
        _ = JSON_VALUE_ADAPTER.validate_json(malformed_success.content)


def test_modeled_stream_exception_and_midstream_disconnect_preserve_wire_failure_modes() -> None:
    # Given: a valid native request selecting the two distinct stream failures.
    body = _native_request_body()
    with _client() as client:
        # When: the stream route receives modeled and transport-level fault selectors.
        modeled = client.post(
            "/model/us.anthropic.claude-sonnet-4-6/invoke-with-response-stream",
            content=body,
            headers={
                "content-type": "application/json",
                "x-amzn-bedrock-accept": "application/vnd.amazon.eventstream",
                "x-twin-fault": "modeled_stream_exception",
            },
        )
        disconnect = client.post(
            "/model/us.anthropic.claude-sonnet-4-6/invoke-with-response-stream",
            content=body,
            headers={
                "content-type": "application/json",
                "x-amzn-bedrock-accept": "application/vnd.amazon.eventstream",
                "x-twin-fault": "midstream_disconnect",
            },
        )

    # Then: modeled exceptions decode while the synthetic disconnect leaves a truncated frame.
    modeled_message = decode_messages(modeled.content)[0]
    assert modeled.status_code == 200
    assert tuple(header.value for header in modeled_message.headers[:2]) == (
        "exception",
        "internalServerException",
    )
    assert disconnect.status_code == 200
    with pytest.raises(EventStreamDecodeError, match="truncated_frame"):
        _ = decode_messages(disconnect.content)
