from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, assert_never

import pytest
from pydantic import ValidationError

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
    InvokeBoundaryError,
    InvokeFault,
    InvokeFixture,
    InvokeFixtureError,
    InvokeHeaders,
    InvokeRequest,
    InvokeRoute,
    dump_invoke_fixture,
    fixture_request,
    invoke_headers,
    load_invoke_fixture,
    native_prompt_blocks,
    parse_claude_messages,
    require_invoke_model_fixture,
    require_invoke_stream_fixture,
    stream_fixture_events,
)

if TYPE_CHECKING:
    from tests.bedrock_twin.models import JsonObject

FIXTURE_ROOT = (
    Path(__file__).parents[1]
    / "parity"
    / "fixtures"
    / "bedrock_contracts"
    / "claude_native_invoke_model"
)


def _fixture(filename: str) -> InvokeFixture:
    return load_invoke_fixture(FIXTURE_ROOT / filename)


def _state(fixture: InvokeFixture) -> InvokeState:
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


def _wire_json(value: JsonObject) -> bytes:
    encoded = json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    return f"{encoded}\n".encode()


def _native_request(
    body: bytes,
    model_path: str = "us.anthropic.claude-sonnet-4-6",
) -> InvokeRequest:
    return InvokeRequest(
        route=InvokeRoute.INVOKE_MODEL,
        model_path=model_path,
        headers=invoke_headers(content_type="application/json", accept="application/json"),
        body=body,
    )


def _stream_start_payload(response: InvokeStreamResponse) -> bytes:
    return next(iter(decode_messages(response.stream))).payload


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


def test_im_01_returns_deterministic_native_json_with_usage_and_ledger() -> None:
    # Given: an InvokeModel fixture with native headers and one cache marker.
    fixture = require_invoke_model_fixture(_fixture("IM-01.json"))

    # When: the strict native adapter executes the request.
    transition = execute_invoke(_state(fixture), fixture_request(fixture))

    # Then: the JSON body, snake_case usage, and cache write are fixture-defined.
    match transition.response:
        case InvokeJsonResponse(body=body, usage=usage):
            assert body == _wire_json(fixture.expected_response)
            assert usage.cache_write_5m_input_tokens == 1_200
            assert transition.state.cache_ledger.events[-1].bucket is LedgerBucket.WRITE
        case InvokeStreamResponse() | InvokeErrorResponse():
            pytest.fail("InvokeModel fixture must return a native JSON response")
        case _:
            assert_never(transition.response)


def test_ims_01_returns_smithy_chunks_for_native_text_and_tools() -> None:
    # Given: an InvokeModelWithResponseStream fixture containing tool blocks.
    fixture = require_invoke_stream_fixture(_fixture("IMS-01.json"))

    # When: the native stream route executes.
    transition = execute_invoke(_state(fixture), fixture_request(fixture))

    # Then: the binary frames carry only native Claude chunk payloads.
    match transition.response:
        case InvokeStreamResponse(stream=stream, usage=usage):
            payloads = tuple(message.payload for message in decode_messages(stream))
            events = stream_fixture_events(fixture)
            assert payloads == tuple(
                json.dumps(event, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()
                for event in events
            )
            assert tuple(event["type"] for event in events) == (
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            )
            assert b'"stop_sequence":null' in payloads[0]
            assert b'"stop_sequence":null' in payloads[4]
            assert b'"cache_creation_input_tokens":0' in payloads[0]
            assert b'"cache_read_input_tokens":0' in payloads[0]
            assert usage is not None
            assert usage.output_tokens == 2
        case InvokeJsonResponse() | InvokeErrorResponse():
            pytest.fail("stream fixture must return EventStream chunks")
        case _:
            assert_never(transition.response)


def test_native_stream_cache_usage_transitions_from_write_to_two_reads() -> None:
    # Given: one marked streaming request and a retained Twin cache ledger.
    fixture = require_invoke_stream_fixture(_fixture("IMS-01.json"))
    request = fixture_request(fixture).model_copy(
        update={
            "body": (
                b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,'
                b'"system":[{"type":"text","text":"stable system",'
                b'"cache_control":{"type":"ephemeral"}}],'
                b'"messages":[{"role":"user","content":"unchanged message"}]}'
            )
        }
    )
    first = execute_invoke(_state(fixture), request)
    second = execute_invoke(
        replace(first.state, clock=first.state.clock.advance(Seconds(1))),
        request,
    )

    # When: the same request executes a third time inside the cache window.
    third = execute_invoke(
        replace(second.state, clock=second.state.clock.advance(Seconds(1))),
        request,
    )

    # Then: wire usage and ledger provenance agree on one creation and two reads.
    assert isinstance(first.response, InvokeStreamResponse)
    assert isinstance(second.response, InvokeStreamResponse)
    assert isinstance(third.response, InvokeStreamResponse)
    first_payload = _stream_start_payload(first.response)
    second_payload = _stream_start_payload(second.response)
    third_payload = _stream_start_payload(third.response)
    assert b'"cache_creation_input_tokens":1200' in first_payload
    assert b'"cache_read_input_tokens":0' in first_payload
    assert b'"cache_creation_input_tokens":0' in second_payload
    assert b'"cache_read_input_tokens":1200' in second_payload
    assert third_payload == second_payload
    assert [event.bucket for event in third.state.cache_ledger.events] == [
        LedgerBucket.WRITE,
        LedgerBucket.READ,
        LedgerBucket.READ,
    ]


def test_cache_hit_transitions_from_write_to_read_with_native_usage() -> None:
    # Given: a three-marker fixture and its first completed request.
    fixture = require_invoke_model_fixture(_fixture("IM-02-cache.json"))
    first = execute_invoke(_state(fixture), fixture_request(fixture))
    second_state = replace(first.state, clock=first.state.clock.advance(Seconds(1)))

    # When: the unchanged native request repeats inside its cache window.
    second = execute_invoke(second_state, fixture_request(fixture))

    # Then: the second native response and ledger are cache-read specific.
    match second.response:
        case InvokeJsonResponse(body=body, usage=usage):
            assert fixture.expected_cache_hit is not None
            assert body == _wire_json(fixture.expected_cache_hit)
            assert usage.cache_read_input_tokens == 1_200
            assert [event.bucket for event in second.state.cache_ledger.events] == [
                LedgerBucket.WRITE,
                LedgerBucket.READ,
            ]
        case InvokeStreamResponse() | InvokeErrorResponse():
            pytest.fail("cache-hit InvokeModel request must return native JSON")
        case _:
            assert_never(second.response)


def test_under_minimum_marker_succeeds_without_cache_write() -> None:
    # Given: a native marker below the fixture-carried minimum token threshold.
    fixture = require_invoke_model_fixture(_fixture("IM-03-under-min.json"))

    # When: the adapter executes that request.
    transition = execute_invoke(_state(fixture), fixture_request(fixture))

    # Then: it returns the normal native response with uncached input usage.
    match transition.response:
        case InvokeJsonResponse(body=body, usage=usage):
            assert body == _wire_json(fixture.expected_response)
            assert usage.uncached_input_tokens == 1_000
            assert transition.state.cache_ledger.events[-1].bucket is LedgerBucket.NO_WRITE
        case InvokeStreamResponse() | InvokeErrorResponse():
            pytest.fail("under-minimum InvokeModel request must return native JSON")
        case _:
            assert_never(transition.response)


def test_validation_throttle_and_stream_faults_are_modeled_at_the_route() -> None:
    # Given: one malformed body, a valid native request, and a stream error fixture.
    fixture = require_invoke_model_fixture(_fixture("IM-01.json"))
    malformed = InvokeRequest(
        route=InvokeRoute.INVOKE_MODEL,
        model_path=fixture.model,
        headers=invoke_headers(content_type="application/json", accept="application/json"),
        body=b'{"messages":[]}',
    )
    stream_fixture = require_invoke_stream_fixture(_fixture("IM-04-error.json"))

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
            pytest.fail("malformed request must return a validation response")
        case _:
            assert_never(validation.response)
    match throttle.response:
        case InvokeErrorResponse(status_code=status_code, code=code):
            assert (status_code, code) == (429, "ThrottlingException")
        case InvokeJsonResponse() | InvokeStreamResponse():
            pytest.fail("throttle fault must return a throttle response")
        case _:
            assert_never(throttle.response)
    match stream_error.response:
        case InvokeStreamResponse(stream=stream):
            message = decode_messages(stream)[0]
            assert tuple(header.value for header in message.headers[:2]) == (
                "exception",
                "internalServerException",
            )
        case InvokeJsonResponse() | InvokeErrorResponse():
            pytest.fail("stream fault must emit an EventStream exception")
        case _:
            assert_never(stream_error.response)


def test_documented_native_fields_parse_when_present() -> None:
    # Given: a documented Claude Messages request with generation, system, and tool fields.
    payload = b"""{
        "anthropic_version":"bedrock-2023-05-31",
        "max_tokens":64,
        "system":"Use the supplied tool.",
        "tools":[{
            "name":"lookup",
            "description":"Look up a value.",
            "strict":true,
            "input_schema":{"type":"object"}
        }],
        "messages":[{"role":"user","content":"Find the value."}]
    }"""

    # When: the strict native boundary parses the request.
    request = parse_claude_messages(payload)

    # Then: documented fields are retained without allowing undeclared extras.
    assert request.max_tokens == 64
    assert request.system == "Use the supplied tool."
    assert request.tools is not None
    assert request.tools[0].name == "lookup"
    assert request.tools[0].strict is True


def test_claude_code_extension_fields_parse_with_empty_tools() -> None:
    # Given: the typed extension fields emitted by pinned Claude Code 2.1.209.
    payload = b"""{
        "anthropic_version":"bedrock-2023-05-31",
        "max_tokens":4096,
        "metadata":{"user_id":"opaque-user"},
        "anthropic_beta":["interleaved-thinking-2025-05-14","claude-code-20250219","effort-2025-11-24"],
        "output_config":{"effort":"high"},
        "thinking":{"type":"enabled","budget_tokens":1024},
        "tools":[],
        "messages":[{"role":"user","content":"Return TWIN_OK."}]
    }"""

    # When: the strict native boundary parses the current Claude request.
    request = parse_claude_messages(payload)

    # Then: extensions remain typed while the explicitly empty tool set is retained.
    assert request.tools == ()
    assert request.metadata is not None
    assert request.metadata.user_id == "opaque-user"
    assert request.anthropic_beta == (
        "interleaved-thinking-2025-05-14",
        "claude-code-20250219",
        "effort-2025-11-24",
    )
    assert request.output_config is not None
    assert request.output_config.effort == "high"
    assert request.thinking is not None
    assert request.thinking.thinking_type == "enabled"


def test_colon_suffixed_bedrock_model_id_constructs_request() -> None:
    # Given: a public Bedrock Claude model identifier with a version suffix.
    model_id = "anthropic.claude-opus-4-1-20250805-v1:0"

    # When: the InvokeModel request boundary is constructed.
    request = InvokeRequest(
        route=InvokeRoute.INVOKE_MODEL,
        model_path=model_id,
        headers=invoke_headers(content_type="application/json", accept="application/json"),
        body=b'{"anthropic_version":"bedrock-2023-05-31","messages":[{"role":"user","content":"ok"}]}',
    )

    # Then: the path is preserved exactly for the native response contract.
    assert request.model_path == model_id


@pytest.mark.parametrize(
    "model_id",
    [
        "",
        "anthropic.claude-opus-4-1-20250805-v1:",
        "anthropic.claude-opus-4-1-20250805-v1/../../outside:0",
    ],
)
def test_model_id_rejects_empty_suffix_and_path_injection(model_id: str) -> None:
    # Given: an empty or path-like model identifier.
    headers = invoke_headers(content_type="application/json", accept="application/json")

    # When: the InvokeModel boundary constructs the request.
    with pytest.raises(ValidationError) as captured_error:
        _ = InvokeRequest(
            route=InvokeRoute.INVOKE_MODEL,
            model_path=model_id,
            headers=headers,
            body=b'{"anthropic_version":"bedrock-2023-05-31","messages":[{"role":"user","content":"ok"}]}',
        )

    # Then: no invalid model identifier can reach the route adapter.
    assert "model_path" in str(captured_error.value)


def test_load_invoke_fixture_raises_typed_error_when_file_is_invalid_utf8(tmp_path: Path) -> None:
    # Given: a fixture file that cannot be decoded as UTF-8.
    path = tmp_path / "invalid-utf8.json"
    _ = path.write_bytes(b"\xff")

    # When: the fixture boundary loads it.
    with pytest.raises(InvokeFixtureError) as captured_error:
        _ = load_invoke_fixture(path)

    # Then: callers receive the deterministic Todo 5 fixture error.
    assert captured_error.value.reason == "invalid_fixture"


def test_system_mutation_before_message_marker_writes_again() -> None:
    # Given: two otherwise-identical requests whose system prompt differs before a message marker.
    fixture = require_invoke_model_fixture(_fixture("IM-02-cache.json"))
    first_request = InvokeRequest(
        route=InvokeRoute.INVOKE_MODEL,
        model_path=fixture.model,
        headers=invoke_headers(content_type="application/json", accept="application/json"),
        body=b"""{
                "anthropic_version":"bedrock-2023-05-31",
                "max_tokens":64,
                "system":"system A",
            "messages":[{"role":"user","content":[{
                "type":"text","text":"stable message",
                "cache_control":{"type":"ephemeral"}
            }]}]
        }""",
    )
    second_request = InvokeRequest(
        route=InvokeRoute.INVOKE_MODEL,
        model_path=fixture.model,
        headers=invoke_headers(content_type="application/json", accept="application/json"),
        body=b"""{
                "anthropic_version":"bedrock-2023-05-31",
                "max_tokens":64,
                "system":"system B",
            "messages":[{"role":"user","content":[{
                "type":"text","text":"stable message",
                "cache_control":{"type":"ephemeral"}
            }]}]
        }""",
    )
    first = execute_invoke(_state(fixture), first_request)

    # When: the changed system request runs within the original cache window.
    second_state = replace(first.state, clock=first.state.clock.advance(Seconds(1)))
    second = execute_invoke(second_state, second_request)

    # Then: the changed prefix misses and writes a new cache entry.
    assert [event.bucket for event in second.state.cache_ledger.events] == [
        LedgerBucket.WRITE,
        LedgerBucket.WRITE,
    ]


def test_system_marker_creates_native_cache_write() -> None:
    # Given: a typed system text block carrying the native cache-control marker.
    fixture = require_invoke_model_fixture(_fixture("IM-02-cache.json"))
    request = InvokeRequest(
        route=InvokeRoute.INVOKE_MODEL,
        model_path=fixture.model,
        headers=invoke_headers(content_type="application/json", accept="application/json"),
        body=b"""{
                "anthropic_version":"bedrock-2023-05-31",
                "max_tokens":64,
                "system":[{
                "type":"text","text":"stable system",
                "cache_control":{"type":"ephemeral"}
            }],
            "messages":[{"role":"user","content":"unchanged message"}]
        }""",
    )

    # When: the native adapter executes the marked system request.
    transition = execute_invoke(_state(fixture), request)

    # Then: the system marker creates the native write bucket and usage.
    match transition.response:
        case InvokeJsonResponse(usage=usage):
            assert usage.cache_write_5m_input_tokens == 1_200
            assert [event.bucket for event in transition.state.cache_ledger.events] == [
                LedgerBucket.WRITE
            ]
        case InvokeStreamResponse() | InvokeErrorResponse():
            pytest.fail("marked system request must return a native JSON response")
        case _:
            assert_never(transition.response)


def test_native_prompt_blocks_order_tools_system_then_messages() -> None:
    # Given: tools, a marked system block, and a marked user message.
    request = parse_claude_messages(
        b"""{
            "anthropic_version":"bedrock-2023-05-31",
            "max_tokens":64,
            "tools":[{
                "name":"lookup","input_schema":{"type":"object"},
                "cache_control":{"type":"ephemeral"}
            }],
            "system":[{
                "type":"text","text":"system context",
                "cache_control":{"type":"ephemeral"}
            }],
            "tool_choice":{"type":"auto"},
            "messages":[{"role":"user","content":[{
                "type":"text","text":"message context",
                "cache_control":{"type":"ephemeral"}
            }]}]
        }"""
    )

    # When: the typed prompt projection builds cache material.
    blocks = native_prompt_blocks(request)

    # Then: tool, system, tool-choice, and message bytes are canonical for caching.
    assert tuple(json.loads(block.prompt_bytes) for block in blocks) == (
        {"scope": "tools", "tool": {"input_schema": {"type": "object"}, "name": "lookup"}},
        {"content": {"text": "system context", "type": "text"}, "scope": "system"},
        {"scope": "tool_choice", "type": "auto"},
        {"content": {"text": "message context", "type": "text"}, "scope": "user"},
    )
    assert tuple(block.cache_control is not None for block in blocks) == (
        True,
        True,
        False,
        True,
    )


def test_max_tokens_is_required_at_the_native_boundary() -> None:
    # Given: a Claude Messages request without the required generation limit.
    payload = (
        b'{"anthropic_version":"bedrock-2023-05-31","messages":[{"role":"user","content":"ok"}]}'
    )

    # When: the strict native boundary parses the request.
    with pytest.raises(InvokeBoundaryError) as captured_error:
        _ = parse_claude_messages(payload)

    # Then: the missing max_tokens field is rejected deterministically.
    assert captured_error.value.reason == "invalid_claude_messages"


def test_generation_fields_do_not_change_native_cache_identity() -> None:
    # Given: cache-marked requests differing only in accepted generation fields.
    fixture = require_invoke_model_fixture(_fixture("IM-02-cache.json"))
    first = _native_request(
        b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,"temperature":0.1,"top_p":0.9,"top_k":10,"stop_sequences":["END"],"messages":[{"role":"user","content":[{"type":"text","text":"stable","cache_control":{"type":"ephemeral"}}]}]}'
    )
    second = _native_request(
        b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":128,"temperature":0.8,"top_p":0.5,"top_k":20,"stop_sequences":["STOP"],"messages":[{"role":"user","content":[{"type":"text","text":"stable","cache_control":{"type":"ephemeral"}}]}]}'
    )
    first_transition = execute_invoke(_state(fixture), first)

    # When: the second request executes inside the cache window.
    second_transition = execute_invoke(
        replace(first_transition.state, clock=first_transition.state.clock.advance(Seconds(1))),
        second,
    )

    # Then: generation controls do not affect the typed cache prefix.
    assert [event.bucket for event in second_transition.state.cache_ledger.events] == [
        LedgerBucket.WRITE,
        LedgerBucket.READ,
    ]


def test_explicit_and_implicit_custom_tools_share_cache_identity() -> None:
    # Given: equivalent cache-marked custom tool definitions with and without type=custom.
    fixture = require_invoke_model_fixture(_fixture("IM-02-cache.json"))
    explicit = _native_request(
        b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,"tools":[{"type":"custom","name":"lookup","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"ok"}]}'
    )
    implicit = _native_request(
        b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,"tools":[{"name":"lookup","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"ok"}]}'
    )
    first = execute_invoke(_state(fixture), explicit)

    # When: the implicit equivalent runs inside the cache window.
    second = execute_invoke(
        replace(first.state, clock=first.state.clock.advance(Seconds(1))),
        implicit,
    )

    # Then: explicit custom notation does not change canonical cache bytes.
    assert [event.bucket for event in second.state.cache_ledger.events] == [
        LedgerBucket.WRITE,
        LedgerBucket.READ,
    ]


@pytest.mark.parametrize(
    "tool_choice",
    [b'{"type":"auto"}', b'{"type":"any"}', b'{"type":"tool","name":"lookup"}'],
)
def test_tool_choice_accepts_declared_ga_variants(tool_choice: bytes) -> None:
    # Given: a declared custom tool and one GA tool-choice variant.
    payload = (
        b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,"tools":[{"type":"custom","name":"lookup","input_schema":{"type":"object"}}],"tool_choice":'
        + tool_choice
        + b',"messages":[{"role":"user","content":"ok"}]}'
    )

    # When: the strict boundary parses the tool-choice request.
    request = parse_claude_messages(payload)

    # Then: the typed choice is retained for canonical prompt projection.
    assert request.tool_choice is not None


@pytest.mark.parametrize(
    ("tool_choice", "reason"),
    [
        (b'{"type":"none"}', "invalid_claude_messages"),
        (b'{"type":"tool","name":"missing"}', "undeclared_tool_choice"),
    ],
)
def test_tool_choice_rejects_non_ga_or_undeclared_tools(tool_choice: bytes, reason: str) -> None:
    # Given: an unsupported or undeclared tool-choice request.
    payload = (
        b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,"tools":[{"type":"custom","name":"lookup","input_schema":{"type":"object"}}],"tool_choice":'
        + tool_choice
        + b',"messages":[{"role":"user","content":"ok"}]}'
    )

    # When: the strict boundary parses it.
    with pytest.raises(InvokeBoundaryError) as captured_error:
        _ = parse_claude_messages(payload)

    # Then: the invalid choice cannot reach native cache projection.
    assert captured_error.value.reason == reason


@pytest.mark.parametrize(
    "body",
    [
        b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"tool-1","name":"lookup","input":{},"cache_control":{"type":"ephemeral"}}]}]}',
        b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"tool-1","name":"lookup","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"tool-1","content":"ok","cache_control":{"type":"ephemeral"}}]}]}',
    ],
)
def test_tool_use_and_result_markers_replay_as_native_cache_read(body: bytes) -> None:
    # Given: an accepted marked tool-use or string-only tool-result message sequence.
    fixture = require_invoke_model_fixture(_fixture("IM-02-cache.json"))
    request = _native_request(body)
    first = execute_invoke(_state(fixture), request)

    # When: the unchanged request repeats inside the cache window.
    second = execute_invoke(
        replace(first.state, clock=first.state.clock.advance(Seconds(1))),
        request,
    )

    # Then: each native tool marker creates a write followed by a read.
    assert [event.bucket for event in second.state.cache_ledger.events] == [
        LedgerBucket.WRITE,
        LedgerBucket.READ,
    ]


def test_apac_geography_prefix_constructs_invoke_request() -> None:
    # Given: a documented APAC inference-profile Claude identifier.
    model_id = "apac.anthropic.claude-sonnet-4-6"

    # When: the strict InvokeModel boundary constructs the request.
    request = _native_request(
        b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,"messages":[{"role":"user","content":"ok"}]}',
        model_path=model_id,
    )

    # Then: the closed documented geography prefix is preserved.
    assert request.model_path == model_id


@pytest.mark.parametrize(
    "payload",
    [
        b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,"anthropic_beta":["x"],"messages":[{"role":"user","content":"ok"}]}',
        b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,"tools":[{"type":"computer_20241022","name":"computer","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"ok"}]}',
        b'{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"tool-1","content":[]}]}]}',
    ],
)
def test_beta_extended_and_non_string_tool_result_content_remain_forbidden(payload: bytes) -> None:
    # Given: a beta/extended request or a non-string tool-result content value.

    # When: the strict GA-only boundary parses it.
    with pytest.raises(InvokeBoundaryError) as captured_error:
        _ = parse_claude_messages(payload)

    # Then: out-of-scope fields and content variants stay forbidden.
    assert captured_error.value.reason == "invalid_claude_messages"


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        (
            b'{"anthropic_version":"bedrock-2023-05-31","messages":[{"role":"user","content":[{"type":"tool_use","id":"tool-1","name":"lookup","input":{}}]}]}',
            invoke_headers(content_type="application/json", accept="application/json"),
        ),
        (
            b'{"anthropic_version":"bedrock-2023-05-31","messages":[{"role":"user","content":"ok"}]}',
            invoke_headers(content_type="text/plain", accept="application/json"),
        ),
        (
            b'{"anthropic_version":"bedrock-2023-05-31","messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":"ephemeral"}},{"type":"text","text":"b","cache_control":{"type":"ephemeral"}},{"type":"text","text":"c","cache_control":{"type":"ephemeral"}},{"type":"text","text":"d","cache_control":{"type":"ephemeral"}},{"type":"text","text":"e","cache_control":{"type":"ephemeral"}}]}]}',
            invoke_headers(content_type="application/json", accept="application/json"),
        ),
    ],
)
def test_malformed_blocks_headers_and_marker_overflow_return_validation(
    body: bytes, headers: InvokeHeaders
) -> None:
    # Given: a syntactically native request that violates one strict contract rule.
    fixture = require_invoke_model_fixture(_fixture("IM-01.json"))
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
            pytest.fail("invalid route input must return a validation response")
        case _:
            assert_never(transition.response)
