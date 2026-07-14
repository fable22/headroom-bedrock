from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import assert_never

import pytest

from tests.bedrock_twin.cache_ledger import CacheLedger, LedgerBucket
from tests.bedrock_twin.cache_policy import CACHE_POLICY
from tests.bedrock_twin.clock import FrozenClock, Seconds, Timestamp
from tests.bedrock_twin.eventstream import decode_messages
from tests.bedrock_twin.invoke_adapter import (
    InvokeContext,
    InvokeErrorResponse,
    InvokeJsonResponse,
    InvokeState,
    InvokeStreamResponse,
    execute_invoke,
)
from tests.bedrock_twin.invoke_models import (
    InvokeFault,
    InvokeHeaders,
    InvokeRequest,
    InvokeRoute,
    dump_invoke_fixture,
    fixture_request,
    load_invoke_fixture,
)

FIXTURE_ROOT = (
    Path(__file__).parents[1]
    / "parity"
    / "fixtures"
    / "bedrock_contracts"
    / "claude_native_invoke_model"
)


def _fixture(filename: str):
    return load_invoke_fixture(FIXTURE_ROOT / filename)


def _state(fixture):
    return InvokeState(
        cache_ledger=CacheLedger.empty(CACHE_POLICY),
        clock=FrozenClock(Timestamp(100)),
        context=InvokeContext(
            region=fixture.region,
            profile="twin-profile",
            synthetic_tokens_before_marker=fixture.synthetic_tokens_before_marker,
            cache_minimum_tokens=fixture.cache_minimum_tokens,
        ),
    )


def _wire_json(value) -> bytes:
    return f"{json.dumps(value, ensure_ascii=True, separators=(',', ':'), sort_keys=True)}\n".encode()


@pytest.mark.parametrize("filename", ["IM-01.json", "IMS-01.json", "IM-02-cache.json"])
def test_route_fixtures_round_trip_with_synthetic_provenance(filename: str) -> None:
    # Given: a committed Claude-native route fixture.
    fixture = _fixture(filename)

    # When: its strict boundary representation is serialized twice.
    first = dump_invoke_fixture(fixture)
    second = dump_invoke_fixture(fixture)

    # Then: provenance and content remain deterministic.
    assert first == second
    assert fixture.provenance_class.value == "synthetic-contract"
    assert "[REDACTED]" in first


def test_IM_01_returns_deterministic_native_json_with_usage_and_ledger() -> None:
    # Given: an InvokeModel fixture with native headers and one cache marker.
    fixture = _fixture("IM-01.json")

    # When: the strict native adapter executes the request.
    transition = execute_invoke(_state(fixture), fixture_request(fixture))

    # Then: the JSON body, snake_case usage, and cache write are fixture-defined.
    match transition.response:
        case InvokeJsonResponse(body=body, usage=usage):
            assert body == _wire_json(fixture.expected_response)
            assert usage.cache_write_5m_input_tokens == 1_200
            assert transition.state.cache_ledger.events[-1].bucket is LedgerBucket.WRITE
        case InvokeStreamResponse() | InvokeErrorResponse():
            assert_never(transition.response)


def test_IMS_01_returns_smithy_chunks_for_native_text_and_tools() -> None:
    # Given: an InvokeModelWithResponseStream fixture containing tool blocks.
    fixture = _fixture("IMS-01.json")

    # When: the native stream route executes.
    transition = execute_invoke(_state(fixture), fixture_request(fixture))

    # Then: the binary frames carry only native Claude chunk payloads.
    match transition.response:
        case InvokeStreamResponse(stream=stream, usage=usage):
            payloads = tuple(message.payload for message in decode_messages(stream))
            assert payloads == tuple(
                json.dumps(event, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()
                for event in fixture.expected_response["events"]
            )
            assert usage.output_tokens == 2
        case InvokeJsonResponse() | InvokeErrorResponse():
            assert_never(transition.response)


def test_cache_hit_transitions_from_write_to_read_with_native_usage() -> None:
    # Given: a three-marker fixture and its first completed request.
    fixture = _fixture("IM-02-cache.json")
    first = execute_invoke(_state(fixture), fixture_request(fixture))
    second_state = replace(first.state, clock=first.state.clock.advance(Seconds(1)))

    # When: the unchanged native request repeats inside its cache window.
    second = execute_invoke(second_state, fixture_request(fixture))

    # Then: the second native response and ledger are cache-read specific.
    match second.response:
        case InvokeJsonResponse(body=body, usage=usage):
            assert body == _wire_json(fixture.expected_cache_hit)
            assert usage.cache_read_input_tokens == 1_200
            assert [event.bucket for event in second.state.cache_ledger.events] == [
                LedgerBucket.WRITE,
                LedgerBucket.READ,
            ]
        case InvokeStreamResponse() | InvokeErrorResponse():
            assert_never(second.response)


def test_under_minimum_marker_succeeds_without_cache_write() -> None:
    # Given: a native marker below the fixture-carried minimum token threshold.
    fixture = _fixture("IM-03-under-min.json")

    # When: the adapter executes that request.
    transition = execute_invoke(_state(fixture), fixture_request(fixture))

    # Then: it returns the normal native response with uncached input usage.
    match transition.response:
        case InvokeJsonResponse(body=body, usage=usage):
            assert body == _wire_json(fixture.expected_response)
            assert usage.uncached_input_tokens == 1_000
            assert transition.state.cache_ledger.events[-1].bucket is LedgerBucket.NO_WRITE
        case InvokeStreamResponse() | InvokeErrorResponse():
            assert_never(transition.response)


def test_validation_throttle_and_stream_faults_are_modeled_at_the_route() -> None:
    # Given: one malformed body, a valid native request, and a stream error fixture.
    fixture = _fixture("IM-01.json")
    malformed = InvokeRequest(
        route=InvokeRoute.INVOKE_MODEL,
        model_path=fixture.model,
        headers=InvokeHeaders(content_type="application/json", accept="application/json"),
        body=b'{"messages":[]}',
    )
    stream_fixture = _fixture("IM-04-error.json")

    # When: validation, throttle, and stream-error paths are selected.
    validation = execute_invoke(_state(fixture), malformed)
    throttle = execute_invoke(_state(fixture), fixture_request(fixture), InvokeFault.THROTTLE)
    stream_error = execute_invoke(
        _state(stream_fixture), fixture_request(stream_fixture), InvokeFault.STREAM_ERROR
    )

    # Then: HTTP errors retain exact statuses and stream failure remains EventStream binary.
    match validation.response:
        case InvokeErrorResponse(status_code=status_code, code=code):
            assert (status_code, code) == (400, "ValidationException")
        case InvokeJsonResponse() | InvokeStreamResponse():
            assert_never(validation.response)
    match throttle.response:
        case InvokeErrorResponse(status_code=status_code, code=code):
            assert (status_code, code) == (429, "ThrottlingException")
        case InvokeJsonResponse() | InvokeStreamResponse():
            assert_never(throttle.response)
    match stream_error.response:
        case InvokeStreamResponse(stream=stream):
            message = decode_messages(stream)[0]
            assert tuple(header.value for header in message.headers[:2]) == (
                "exception",
                "internalServerException",
            )
        case InvokeJsonResponse() | InvokeErrorResponse():
            assert_never(stream_error.response)


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        (b'{"anthropic_version":"bedrock-2023-05-31","messages":[{"role":"user","content":[{"type":"tool_use","id":"tool-1","name":"lookup","input":{}}]}]}', InvokeHeaders(content_type="application/json", accept="application/json")),
        (b'{"anthropic_version":"bedrock-2023-05-31","messages":[{"role":"user","content":"ok"}]}', InvokeHeaders(content_type="text/plain", accept="application/json")),
        (b'{"anthropic_version":"bedrock-2023-05-31","messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":"ephemeral"}},{"type":"text","text":"b","cache_control":{"type":"ephemeral"}},{"type":"text","text":"c","cache_control":{"type":"ephemeral"}},{"type":"text","text":"d","cache_control":{"type":"ephemeral"}},{"type":"text","text":"e","cache_control":{"type":"ephemeral"}}]}]}', InvokeHeaders(content_type="application/json", accept="application/json")),
    ],
)
def test_malformed_blocks_headers_and_marker_overflow_return_validation(
    body: bytes, headers: InvokeHeaders
) -> None:
    # Given: a syntactically native request that violates one strict contract rule.
    fixture = _fixture("IM-01.json")
    request = InvokeRequest(
        route=InvokeRoute.INVOKE_MODEL,
        model_path=fixture.model,
        headers=headers,
        body=body,
    )

    # When: the route boundary processes it.
    transition = execute_invoke(_state(fixture), request)

    # Then: it rejects the request as a modeled validation response.
    match transition.response:
        case InvokeErrorResponse(status_code=status_code, code=code):
            assert (status_code, code) == (400, "ValidationException")
        case InvokeJsonResponse() | InvokeStreamResponse():
            assert_never(transition.response)
