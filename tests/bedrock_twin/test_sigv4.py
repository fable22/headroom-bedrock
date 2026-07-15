from __future__ import annotations

import hashlib
import json

from fastapi.testclient import TestClient

from tests.bedrock_twin.app import TwinConfig, create_app
from tests.bedrock_twin.sigv4 import (
    SigV4Inspection,
    SigV4Rejection,
    SigV4RejectionReason,
    inspect_sigv4,
)


def _native_request_body() -> bytes:
    return json.dumps(
        {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 2,
            "messages": [{"role": "user", "content": "Return the twin token."}],
        },
        separators=(",", ":"),
    ).encode()


def _sigv4_headers(*, stream: bool = False, payload_hash: str | None = None) -> dict[str, str]:
    signed_headers = ["accept", "content-type", "host", "x-amz-date", "x-amz-security-token"]
    headers = {
        "accept": "application/json",
        "content-type": "application/json",
        "host": "testserver",
        "x-amz-date": "20260715T000000Z",
        "x-amz-security-token": "fake-session-token",
    }
    if stream:
        signed_headers.append("x-amzn-bedrock-accept")
        headers["x-amzn-bedrock-accept"] = "application/vnd.amazon.eventstream"
    if payload_hash is not None:
        signed_headers.append("x-amz-content-sha256")
        headers["x-amz-content-sha256"] = payload_hash
    headers["authorization"] = (
        "AWS4-HMAC-SHA256 "
        "Credential=FAKEACCESS/20260715/us-east-1/bedrock/aws4_request, "
        f"SignedHeaders={';'.join(signed_headers)}, "
        f"Signature={'0' * 64}"
    )
    return headers


def test_sigv4_rejection_reason_values_remain_wire_compatible() -> None:
    # Given: the fixed set of externally observable SigV4 rejection reasons.
    expected_values = (
        "missing_authorization",
        "invalid_algorithm",
        "invalid_authorization",
        "invalid_scope",
        "invalid_region",
        "invalid_service",
        "invalid_signed_headers",
        "missing_signed_header",
        "unsigned_session_token",
        "unsigned_stream_accept",
        "invalid_payload_hash",
        "payload_hash_mismatch",
    )

    # When: callers serialize the rejection enum for a response or report.
    values = tuple(reason.value for reason in SigV4RejectionReason)

    # Then: every wire value remains exact and in its established enum order.
    assert values == expected_values


def test_static_sigv4_accepts_valid_scope_session_and_payload_hash() -> None:
    # Given: a fully syntactic, fake SigV4 header set and its actual request bytes.
    body = _native_request_body()
    headers = _sigv4_headers(payload_hash=hashlib.sha256(body).hexdigest())

    # When: the static inspector receives the request at the offline boundary.
    result = inspect_sigv4(headers, body, region="us-east-1", requires_stream_accept=False)

    # Then: it proves syntax and metadata only, retaining no credential material.
    assert isinstance(result, SigV4Inspection)
    assert result.service == "bedrock"
    assert result.region == "us-east-1"
    assert result.payload_hash_checked is True
    assert "x-amz-security-token" in result.signed_headers


def test_static_sigv4_accepts_bedrock_runtime_credential_scope() -> None:
    # Given: a syntactically valid request using the plan-declared runtime service scope.
    body = _native_request_body()
    headers = _sigv4_headers()
    headers["authorization"] = headers["authorization"].replace(
        "/bedrock/aws4_request", "/bedrock-runtime/aws4_request"
    )

    # When: the static inspector receives that credential scope.
    result = inspect_sigv4(headers, body, region="us-east-1", requires_stream_accept=False)

    # Then: it retains the runtime service without claiming IAM acceptance.
    assert isinstance(result, SigV4Inspection)
    assert result.service == "bedrock-runtime"


def test_static_sigv4_accepts_stream_request_without_optional_bedrock_accept() -> None:
    # Given: a signed stream request matching Claude Code's observed default headers.
    body = _native_request_body()
    headers = _sigv4_headers()

    # When: the stream route inspects the request without X-Amzn-Bedrock-Accept.
    result = inspect_sigv4(headers, body, region="us-east-1", requires_stream_accept=True)

    # Then: the optional service-model member is not treated as mandatory signature input.
    assert isinstance(result, SigV4Inspection)
    assert "x-amzn-bedrock-accept" not in result.signed_headers


def test_static_sigv4_rejects_wrong_service_payload_hash_and_unsigned_stream_header() -> None:
    # Given: three faulty variants of an otherwise valid static credential request.
    body = _native_request_body()
    wrong_service = _sigv4_headers()
    wrong_service["authorization"] = wrong_service["authorization"].replace(
        "/bedrock/aws4_request", "/s3/aws4_request"
    )
    wrong_hash = _sigv4_headers(payload_hash="0" * 64)
    unsigned_stream = _sigv4_headers(stream=True)
    unsigned_stream["authorization"] = unsigned_stream["authorization"].replace(
        ";x-amzn-bedrock-accept", ""
    )

    # When: each variant crosses the static SigV4 boundary.
    service_result = inspect_sigv4(
        wrong_service,
        body,
        region="us-east-1",
        requires_stream_accept=False,
    )
    hash_result = inspect_sigv4(wrong_hash, body, region="us-east-1", requires_stream_accept=False)
    stream_result = inspect_sigv4(
        unsigned_stream,
        body,
        region="us-east-1",
        requires_stream_accept=True,
    )

    # Then: each returns a typed rejection without pretending to perform IAM validation.
    assert isinstance(service_result, SigV4Rejection)
    assert service_result.reason == "invalid_service"
    assert isinstance(hash_result, SigV4Rejection)
    assert hash_result.reason == "payload_hash_mismatch"
    assert isinstance(stream_result, SigV4Rejection)
    assert stream_result.reason == "unsigned_stream_accept"


def test_default_http_boundary_rejects_bad_signature_metadata_and_redacts_reports() -> None:
    # Given: the default signed application and a request with fake session credentials.
    body = _native_request_body()
    valid_headers = _sigv4_headers()
    bad_headers = _sigv4_headers()
    bad_headers["authorization"] = bad_headers["authorization"].replace(
        "/bedrock/aws4_request", "/s3/aws4_request"
    )
    with TestClient(create_app(TwinConfig())) as client:
        # When: one valid and one invalid request reach the HTTP boundary.
        success = client.post(
            "/model/us.anthropic.claude-sonnet-4-6/invoke",
            content=body,
            headers=valid_headers,
        )
        rejection = client.post(
            "/model/us.anthropic.claude-sonnet-4-6/invoke",
            content=body,
            headers=bad_headers,
        )
        report = client.get("/__twin/ledger")

    # Then: only syntactically valid metadata executes, and observable reports redact secrets.
    report_text = json.dumps(report.json(), sort_keys=True)
    assert success.status_code == 200
    assert (rejection.status_code, rejection.json()["__type"]) == (
        403,
        "UnrecognizedClientException",
    )
    assert "fake-session-token" not in report_text
    assert "Signature=" not in report_text
    assert "[REDACTED]" in report_text
