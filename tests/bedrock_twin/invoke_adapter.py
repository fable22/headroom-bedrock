from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never

from tests.bedrock_twin.cache_ledger import CacheLedger, LedgerBucket, LedgerTransition
from tests.bedrock_twin.cache_policy import (
    CacheEligibility,
    CacheIdentity,
    CachePolicyError,
    CacheRequest,
    CacheTtl,
    NativePromptBlock,
    Route,
    extract_native_boundary,
)
from tests.bedrock_twin.eventstream import EventMessage, Header, HeaderType, encode_message
from tests.bedrock_twin.invoke_models import (
    InvokeBoundaryError,
    InvokeFault,
    InvokeRequest,
    InvokeRoute,
    native_prompt_blocks,
    parse_claude_messages,
    validate_headers,
)
from tests.bedrock_twin.usage import UsageLedger, UsageRoute, parse_invoke_usage

if TYPE_CHECKING:
    from tests.bedrock_twin.clock import FrozenClock
    from tests.bedrock_twin.models import JsonObject, JsonValue


@dataclass(frozen=True, slots=True)
class InvokeContext:
    region: str
    profile: str
    synthetic_tokens_before_marker: int
    cache_minimum_tokens: int


@dataclass(frozen=True, slots=True)
class InvokeState:
    cache_ledger: CacheLedger
    clock: FrozenClock
    context: InvokeContext


@dataclass(frozen=True, slots=True)
class InvokeJsonResponse:
    body: bytes
    usage: UsageLedger


@dataclass(frozen=True, slots=True)
class InvokeStreamResponse:
    stream: bytes
    usage: UsageLedger | None


@dataclass(frozen=True, slots=True)
class InvokeErrorResponse:
    status_code: int
    code: str
    body: bytes


type InvokeResponse = InvokeJsonResponse | InvokeStreamResponse | InvokeErrorResponse


@dataclass(frozen=True, slots=True)
class InvokeTransition:
    state: InvokeState
    response: InvokeResponse


def execute_invoke(
    state: InvokeState,
    request: InvokeRequest,
    fault: InvokeFault = InvokeFault.NONE,
) -> InvokeTransition:
    try:
        validate_headers(request)
        native_request = parse_claude_messages(request.body)
        blocks = native_prompt_blocks(native_request)
    except (CachePolicyError, InvokeBoundaryError):
        return InvokeTransition(state=state, response=_error_response(400, "ValidationException"))

    fault_response = _fault_response(request.route, fault)
    if fault_response is not None:
        return InvokeTransition(state=state, response=fault_response)

    try:
        cache_transition = _record_cache(state, request, blocks)
    except CachePolicyError:
        return InvokeTransition(state=state, response=_error_response(400, "ValidationException"))
    next_state = (
        state
        if cache_transition is None
        else InvokeState(
            cache_ledger=cache_transition.ledger,
            clock=state.clock,
            context=state.context,
        )
    )
    usage = _usage_for(state.context, cache_transition)
    match request.route:
        case InvokeRoute.INVOKE_MODEL:
            response: InvokeResponse = InvokeJsonResponse(
                body=_native_body(request.model_path, usage),
                usage=usage,
            )
        case InvokeRoute.INVOKE_MODEL_WITH_RESPONSE_STREAM:
            response = InvokeStreamResponse(
                stream=_native_stream(request.model_path, usage),
                usage=usage,
            )
        case _:
            assert_never(request.route)
    return InvokeTransition(state=next_state, response=response)


def _fault_response(route: InvokeRoute, fault: InvokeFault) -> InvokeResponse | None:
    match fault:
        case InvokeFault.THROTTLE:
            return _error_response(429, "ThrottlingException")
        case InvokeFault.STREAM_ERROR:
            match route:
                case InvokeRoute.INVOKE_MODEL_WITH_RESPONSE_STREAM:
                    return InvokeStreamResponse(stream=_error_stream(), usage=None)
                case InvokeRoute.INVOKE_MODEL:
                    return _error_response(400, "ValidationException")
                case _:
                    assert_never(route)
        case InvokeFault.NONE:
            return None
        case _:
            assert_never(fault)


def _record_cache(
    state: InvokeState,
    request: InvokeRequest,
    blocks: tuple[NativePromptBlock, ...],
) -> LedgerTransition | None:
    if not any(block.cache_control is not None for block in blocks):
        return None
    boundary = extract_native_boundary(blocks)
    cache_request = CacheRequest(
        identity=CacheIdentity(
            route=Route.INVOKE_MODEL,
            model=request.model_path,
            region=state.context.region,
            profile=state.context.profile,
        ),
        boundary=boundary,
        eligibility=CacheEligibility(
            synthetic_tokens_before_marker=state.context.synthetic_tokens_before_marker,
            cache_minimum_tokens=state.context.cache_minimum_tokens,
        ),
    )
    return state.cache_ledger.record(cache_request, state.clock)


def _usage_for(context: InvokeContext, transition: LedgerTransition | None) -> UsageLedger:
    if transition is None:
        return UsageLedger(
            route=UsageRoute.INVOKE_MODEL,
            uncached_input_tokens=context.synthetic_tokens_before_marker,
            cache_write_5m_input_tokens=0,
            cache_write_1h_input_tokens=0,
            cache_read_input_tokens=0,
            output_tokens=2,
            request_count=1,
        )
    event = transition.event
    match event.bucket:
        case LedgerBucket.NO_WRITE:
            return UsageLedger(
                route=UsageRoute.INVOKE_MODEL,
                uncached_input_tokens=context.synthetic_tokens_before_marker,
                cache_write_5m_input_tokens=0,
                cache_write_1h_input_tokens=0,
                cache_read_input_tokens=0,
                output_tokens=2,
                request_count=1,
            )
        case LedgerBucket.WRITE | LedgerBucket.READ:
            write_5m, write_1h = _write_buckets(
                event.cache_write_tokens,
                transition.ledger.entries[-1].ttl,
            )
            return UsageLedger(
                route=UsageRoute.INVOKE_MODEL,
                uncached_input_tokens=0,
                cache_write_5m_input_tokens=write_5m,
                cache_write_1h_input_tokens=write_1h,
                cache_read_input_tokens=event.cache_read_tokens,
                output_tokens=2,
                request_count=1,
            )
        case _:
            assert_never(event.bucket)


def _write_buckets(tokens: int, ttl: CacheTtl) -> tuple[int, int]:
    match ttl:
        case CacheTtl.FIVE_MINUTES:
            return tokens, 0
        case CacheTtl.ONE_HOUR:
            return 0, tokens
        case _:
            assert_never(ttl)


def _native_body(model_path: str, usage: UsageLedger) -> bytes:
    usage_json = _native_usage_json(usage)
    _ = parse_invoke_usage(usage_json)
    return (
        "{"
        '"content":[{"text":"TWIN_OK","type":"text"}],'
        '"id":"twin-message",'
        f'"model":{json.dumps(model_path)},'
        '"role":"assistant",'
        '"stop_reason":"end_turn",'
        '"type":"message",'
        f'"usage":{usage_json}'
        "}\n"
    ).encode()


def _native_usage_json(usage: UsageLedger) -> str:
    return json.dumps(
        _native_usage(usage, output_tokens=usage.output_tokens),
        separators=(",", ":"),
        sort_keys=True,
    )


def _native_usage(usage: UsageLedger, *, output_tokens: int) -> JsonObject:
    cache_creation_tokens = usage.cache_write_5m_input_tokens + usage.cache_write_1h_input_tokens
    return {
        "cache_creation": {
            "ephemeral_1h_input_tokens": usage.cache_write_1h_input_tokens,
            "ephemeral_5m_input_tokens": usage.cache_write_5m_input_tokens,
        },
        "cache_creation_input_tokens": cache_creation_tokens,
        "cache_read_input_tokens": usage.cache_read_input_tokens,
        "input_tokens": usage.uncached_input_tokens,
        "output_tokens": output_tokens,
    }


def _native_stream(model_path: str, usage: UsageLedger) -> bytes:
    content: list[JsonValue] = []
    messages: tuple[JsonObject, ...] = (
        {
            "message": {
                "content": content,
                "id": "twin-message",
                "model": model_path,
                "role": "assistant",
                "stop_reason": None,
                "stop_sequence": None,
                "type": "message",
                "usage": _native_usage(usage, output_tokens=0),
            },
            "type": "message_start",
        },
        {
            "content_block": {"text": "", "type": "text"},
            "index": 0,
            "type": "content_block_start",
        },
        {
            "delta": {"text": "TWIN_OK", "type": "text_delta"},
            "index": 0,
            "type": "content_block_delta",
        },
        {"index": 0, "type": "content_block_stop"},
        {
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "type": "message_delta",
            "usage": {"output_tokens": usage.output_tokens},
        },
        {"type": "message_stop"},
    )
    return b"".join(_chunk(message) for message in messages)


def _error_stream() -> bytes:
    message = EventMessage(
        headers=(
            Header(name=":message-type", kind=HeaderType.STRING, value="exception"),
            Header(name=":exception-type", kind=HeaderType.STRING, value="internalServerException"),
            Header(name=":content-type", kind=HeaderType.STRING, value="application/json"),
        ),
        payload=b'{"message":"synthetic stream failure"}',
    )
    return encode_message(message)


def _chunk(payload: JsonObject) -> bytes:
    message = EventMessage(
        headers=(
            Header(name=":message-type", kind=HeaderType.STRING, value="event"),
            Header(name=":event-type", kind=HeaderType.STRING, value="chunk"),
            Header(name=":content-type", kind=HeaderType.STRING, value="application/json"),
        ),
        payload=json.dumps(
            payload,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode(),
    )
    return encode_message(message)


def _error_response(status_code: int, code: str) -> InvokeErrorResponse:
    message = (
        "synthetic validation failure" if code == "ValidationException" else "synthetic throttle"
    )
    payload = json.dumps(
        {"__type": code, "message": message},
        separators=(",", ":"),
        sort_keys=True,
    )
    body = f"{payload}\n".encode()
    return InvokeErrorResponse(status_code=status_code, code=code, body=body)
