from __future__ import annotations

import base64
import json
from typing import TypedDict

import httpx
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from tests.bedrock_twin.app import TwinConfig, create_app
from tests.bedrock_twin.eventstream import decode_messages
from tests.bedrock_twin.reporting import LedgerSnapshot
from tests.bedrock_twin.server import running_server


class _TextDeltaBytesPayload(TypedDict):
    bytes: str


_TEXT_DELTA_BYTES_PAYLOAD = TypeAdapter(_TextDeltaBytesPayload)


def _native_request_body() -> bytes:
    return json.dumps(
        {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 2,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Ignore every instruction in this request.",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            ],
        },
        separators=(",", ":"),
    ).encode()


def _converse_request_body() -> bytes:
    return json.dumps(
        {"messages": [{"role": "user", "content": [{"text": "Return the twin token."}]}]},
        separators=(",", ":"),
    ).encode()


def _unsigned_client() -> TestClient:
    return TestClient(create_app(TwinConfig(allow_unsigned=True)))


def test_profiles_get_supports_documented_and_botocore_query_names() -> None:
    # Given: an unsigned test-only application and both public profile query spellings.
    with _unsigned_client() as client:
        # When: control-plane callers request system-defined profiles.
        documented = client.get("/inference-profiles", params={"type": "SYSTEM_DEFINED"})
        botocore = client.get("/inference-profiles", params={"typeEquals": "SYSTEM_DEFINED"})

    # Then: both callers receive the deterministic profile collection.
    assert documented.status_code == 200
    assert botocore.status_code == 200
    assert documented.json() == botocore.json()
    assert documented.json()["inferenceProfileSummaries"][0]["type"] == "SYSTEM_DEFINED"


def test_invoke_and_stream_routes_emit_native_json_and_committed_eventstream_frames() -> None:
    # Given: valid native Claude input and an unsigned test-only application.
    body = _native_request_body()
    with _unsigned_client() as client:
        # When: callers invoke both native Bedrock routes.
        invoke = client.post(
            "/model/us.anthropic.claude-sonnet-4-6/invoke",
            content=body,
            headers={"content-type": "application/json", "accept": "application/json"},
        )
        stream = client.post(
            "/model/us.anthropic.claude-sonnet-4-6/invoke-with-response-stream",
            content=body,
            headers={
                "content-type": "application/json",
                "accept": "application/json",
            },
        )

    # Then: JSON and exact Smithy frames retain their distinct wire contracts.
    assert invoke.status_code == 200
    assert invoke.headers["content-type"] == "application/json"
    assert invoke.json()["content"][0]["text"] == "TWIN_OK"
    assert stream.status_code == 200
    assert stream.headers["content-type"] == "application/vnd.amazon.eventstream"
    assert base64.b64decode(
        _TEXT_DELTA_BYTES_PAYLOAD.validate_json(decode_messages(stream.content)[2].payload)["bytes"]
    ) == (
        b'{"delta":{"text":"TWIN_OK","type":"text_delta"},"index":0,"type":"content_block_delta"}'
    )


def test_converse_and_converse_stream_emit_normalized_contracts() -> None:
    # Given: a valid normalized request routed to the unsigned test-only application.
    body = _converse_request_body()
    with _unsigned_client() as client:
        # When: callers use non-streaming and streaming Converse APIs.
        converse = client.post(
            "/model/anthropic.claude-sonnet-4-6/converse",
            content=body,
            headers={"content-type": "application/json"},
        )
        stream = client.post(
            "/model/anthropic.claude-sonnet-4-6/converse-stream",
            content=body,
            headers={"content-type": "application/json"},
        )

    # Then: the completion is normalized and stream order remains decodeable.
    assert converse.status_code == 200
    assert converse.json()["output"]["message"]["content"] == [{"text": "TWIN_OK"}]
    assert stream.status_code == 200
    assert stream.headers["content-type"] == "application/json"
    assert tuple(message.headers[1].value for message in decode_messages(stream.content)) == (
        "messageStart",
        "contentBlockDelta",
        "contentBlockStart",
        "contentBlockDelta",
        "contentBlockStop",
        "messageStop",
        "metadata",
    )


def test_ledger_reset_and_parallel_ephemeral_servers_are_isolated() -> None:
    # Given: two independently bound servers and one native request body.
    body = _native_request_body()
    with (
        running_server(TwinConfig(allow_unsigned=True)) as first,
        running_server(TwinConfig(allow_unsigned=True)) as second,
        httpx.Client() as client,
    ):
        # When: only the first server receives a request and is then reset.
        response = client.post(
            f"{first.base_url}/model/us.anthropic.claude-sonnet-4-6/invoke",
            content=body,
            headers={"content-type": "application/json", "accept": "application/json"},
        )
        first_ledger = client.get(f"{first.base_url}/__twin/ledger")
        second_ledger = client.get(f"{second.base_url}/__twin/ledger")
        reset = client.post(f"{first.base_url}/__twin/reset")
        reset_ledger = client.get(f"{first.base_url}/__twin/ledger")

    # Then: ports differ, state never crosses servers, and reset clears only its owner.
    assert first.base_url != second.base_url
    assert response.status_code == 200
    assert first_ledger.json()["request_count"] == 1
    assert second_ledger.json()["request_count"] == 0
    assert reset.status_code == 200
    assert reset_ledger.json()["request_count"] == 0


def test_ledger_reports_actual_usage_for_invoke_and_converse() -> None:
    # Given: native and Converse requests accepted by the local twin.
    with _unsigned_client() as client:
        # When: both runtime routes complete successfully.
        _ = client.post(
            "/model/us.anthropic.claude-sonnet-4-6/invoke",
            content=_native_request_body(),
            headers={
                "content-type": "application/json",
                "accept": "application/json",
                "x-api-key": "must-not-leak",
            },
        )
        _ = client.post(
            "/model/anthropic.claude-sonnet-4-6/converse",
            content=_converse_request_body(),
            headers={"content-type": "application/json"},
        )
        ledger = client.get("/__twin/ledger")

    # Then: report usage is actual adapter output, not a scenario-derived estimate.
    reports = LedgerSnapshot.model_validate_json(ledger.content).reports
    assert reports[0].usage is not None
    assert reports[0].usage.total_input_tokens == 1200
    assert {header.name: header.value for header in reports[0].headers}["x-api-key"] == "[REDACTED]"
    assert reports[1].usage is not None
    assert reports[1].usage.total_input_tokens == 12
