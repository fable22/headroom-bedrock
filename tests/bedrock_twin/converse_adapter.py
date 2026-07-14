from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

from pydantic import ValidationError

from tests.bedrock_twin.cache_ledger import CacheLedger, LedgerTransition  # noqa: TC001
from tests.bedrock_twin.cache_policy import (
    CacheEligibility,
    CacheIdentity,
    CachePolicyError,
    CacheRequest,
    ConverseCachePointBlock,
    ConverseContentBlock,
    ConversePromptBlock,
    Route,
    extract_converse_boundary,
)
from tests.bedrock_twin.clock import FrozenClock  # noqa: TC001
from tests.bedrock_twin.converse_models import (
    CONVERSE_REQUEST_ADAPTER,
    JSON_OBJECT_ADAPTER,
    CacheDetail,
    CachePointBlock,
    CompletionMessage,
    CompletionOutput,
    ConverseCompletion,
    ConverseFixture,
    ConverseMetrics,
    ConverseRequest,
    ConverseStreamEventError,
    MessageContent,
    NormalizedUsage,
    TextBlock,
    ToolResultBlock,
    ToolSpecBlock,
    ToolUseBlock,
    ValidationException,
)
from tests.bedrock_twin.models import JsonObject, JsonValue  # noqa: TC001
from tests.bedrock_twin.usage import UsageLedger, parse_converse_usage


@dataclass(frozen=True, slots=True)
class ConverseExecution:
    fixture: ConverseFixture
    request: ConverseRequest
    ledger: CacheLedger
    clock: FrozenClock


@dataclass(frozen=True, slots=True)
class ConverseResult:
    completion: ConverseCompletion
    cache_ledger: CacheLedger
    usage_ledger: UsageLedger
    cache_transition: LedgerTransition | None


@dataclass(frozen=True, slots=True)
class ConverseStreamEvent:
    name: str
    payload: JsonObject


@dataclass(frozen=True, slots=True)
class ConverseStreamResult:
    completion: ConverseCompletion
    events: tuple[ConverseStreamEvent, ...]


MIN_STREAM_EVENTS = 4


def parse_converse_request(payload: bytes) -> ConverseRequest:
    try:
        request = CONVERSE_REQUEST_ADAPTER.validate_json(payload)
    except ValidationError:
        raise ValidationException(reason="invalid_request") from None
    for pointer in request.additional_model_response_field_paths:
        _ = _pointer_segments(pointer)
    _validate_message_pairing(request)
    return request


def execution_for_fixture(
    fixture: ConverseFixture, ledger: CacheLedger, clock: FrozenClock
) -> ConverseExecution:
    return ConverseExecution(
        fixture=fixture,
        request=parse_converse_request(fixture.request_json()),
        ledger=ledger,
        clock=clock,
    )


def complete_converse(execution: ConverseExecution) -> ConverseResult:
    fixture = execution.fixture
    if fixture.expected is None:
        raise ValidationException(reason="missing_synthetic_response")
    _validate_prompt_resource_conflict(fixture, execution.request)
    transition = _record_cache(execution)
    usage = _normalized_usage(
        fixture.expected.input_tokens,
        fixture.expected.output_tokens,
        transition,
    )
    completion = ConverseCompletion(
        output=CompletionOutput(
            message=CompletionMessage(role="assistant", content=fixture.expected.content)
        ),
        stopReason=fixture.expected.stop_reason,
        usage=usage,
        metrics=ConverseMetrics(latencyMs=fixture.expected.latency_ms),
        trace=fixture.expected.trace,
        additionalModelResponseFields=_requested_fields(
            fixture.expected.native_response_fields,
            execution.request.additional_model_response_field_paths,
        ),
    )
    usage_ledger = parse_converse_usage(completion.usage.model_dump_json(by_alias=True))
    return ConverseResult(
        completion=completion,
        cache_ledger=transition.ledger if transition is not None else execution.ledger,
        usage_ledger=usage_ledger,
        cache_transition=transition,
    )


def stream_converse(execution: ConverseExecution) -> ConverseStreamResult:
    result = complete_converse(execution)
    events: list[ConverseStreamEvent] = [
        ConverseStreamEvent(name="messageStart", payload={"role": "assistant"})
    ]
    for index, content in enumerate(result.completion.output.message.content):
        match content:
            case TextBlock(text=text):
                events.append(
                    ConverseStreamEvent(
                        name="contentBlockDelta",
                        payload={"contentBlockIndex": index, "delta": {"text": text}},
                    )
                )
            case ToolUseBlock(tool_use=tool_use):
                events.extend(
                    (
                        ConverseStreamEvent(
                            name="contentBlockStart",
                            payload={
                                "contentBlockIndex": index,
                                "start": {
                                    "toolUse": {
                                        "toolUseId": tool_use.tool_use_id,
                                        "name": tool_use.name,
                                    }
                                },
                            },
                        ),
                        ConverseStreamEvent(
                            name="contentBlockDelta",
                            payload={
                                "contentBlockIndex": index,
                                "delta": {
                                    "toolUse": {
                                        "input": JSON_OBJECT_ADAPTER.dump_json(
                                            tool_use.input
                                        ).decode()
                                    }
                                },
                            },
                        ),
                        ConverseStreamEvent(
                            name="contentBlockStop", payload={"contentBlockIndex": index}
                        ),
                    )
                )
            case unreachable:
                assert_never(unreachable)
    events.extend(
        (
            ConverseStreamEvent(
                name="messageStop",
                payload={"stopReason": result.completion.stop_reason},
            ),
            ConverseStreamEvent(
                name="metadata",
            payload=result.completion.model_dump(
                by_alias=True, exclude={"output", "stop_reason"}
            ),
            ),
        )
    )
    stream_events = tuple(events)
    validate_converse_stream(stream_events)
    return ConverseStreamResult(completion=result.completion, events=stream_events)


def parse_stream_event(payload: str) -> ConverseStreamEvent:
    try:
        document = JSON_OBJECT_ADAPTER.validate_json(payload)
    except ValidationError:
        raise ConverseStreamEventError(reason="invalid_event") from None
    if len(document) != 1:
        raise ConverseStreamEventError(reason="multi_member")
    name, value = next(iter(document.items()))
    match value:
        case dict() as event_payload:
            payload_object = event_payload
        case _:
            raise ConverseStreamEventError(reason="invalid_event")
    if name == "metadata" and "usage" not in payload_object:
        raise ConverseStreamEventError(reason="missing_usage")
    if name not in {
        "messageStart",
        "contentBlockDelta",
        "contentBlockStart",
        "contentBlockStop",
        "messageStop",
        "metadata",
        "validationException",
    }:
        raise ConverseStreamEventError(reason="unknown_event")
    return ConverseStreamEvent(name=name, payload=payload_object)


def validate_converse_stream(events: tuple[ConverseStreamEvent, ...]) -> None:
    if len(events) == 1 and events[0].name == "validationException":
        return
    names = tuple(event.name for event in events)
    if (
        len(names) < MIN_STREAM_EVENTS
        or names[0] != "messageStart"
        or names[-2:] != ("messageStop", "metadata")
    ):
        raise ConverseStreamEventError(reason="out_of_order")
    cursor = 1
    while cursor < len(names) - 2:
        match names[cursor]:
            case "contentBlockDelta":
                cursor += 1
            case "contentBlockStart":
                if names[cursor + 1 : cursor + 3] != ("contentBlockDelta", "contentBlockStop"):
                    raise ConverseStreamEventError(reason="out_of_order")
                cursor += 3
            case _:
                raise ConverseStreamEventError(reason="out_of_order")
    if "usage" not in events[-1].payload:
        raise ConverseStreamEventError(reason="missing_usage")


def _validate_message_pairing(request: ConverseRequest) -> None:
    tool_ids: set[str] = set()
    for message in request.messages:
        for content in message.content:
            match content:
                case ToolUseBlock(tool_use=tool_use):
                    if message.role != "assistant":
                        raise ValidationException(reason="invalid_role")
                    tool_ids.add(tool_use.tool_use_id)
                case ToolResultBlock(tool_result=tool_result):
                    if message.role != "user" or tool_result.tool_use_id not in tool_ids:
                        raise ValidationException(reason="invalid_tool_pairing")
                case TextBlock() | CachePointBlock():
                    continue
                case unreachable:
                    assert_never(unreachable)


def _validate_prompt_resource_conflict(fixture: ConverseFixture, request: ConverseRequest) -> None:
    if ":prompt/" not in fixture.model_id:
        return
    if (
        request.additional_model_request_fields is not None
        or request.inference_config is not None
        or request.system
        or request.tool_config is not None
    ):
        raise ValidationException(reason="prompt_resource_conflict")


def _record_cache(execution: ConverseExecution) -> LedgerTransition | None:
    blocks = _prompt_blocks(execution.request)
    has_marker = False
    for block in blocks:
        match block:
            case ConverseCachePointBlock():
                has_marker = True
            case ConverseContentBlock():
                continue
            case unreachable:
                assert_never(unreachable)
    if not has_marker:
        return None
    try:
        boundary = extract_converse_boundary(blocks)
    except CachePolicyError as error:
        raise ValidationException(reason=str(error.reason)) from None
    fixture = execution.fixture
    return execution.ledger.record(
        CacheRequest(
            identity=CacheIdentity(
                route=Route.CONVERSE,
                model=fixture.model_id,
                region=fixture.region,
                profile=fixture.profile,
            ),
            boundary=boundary,
            eligibility=CacheEligibility(
                synthetic_tokens_before_marker=fixture.synthetic_tokens_before_marker,
                cache_minimum_tokens=fixture.cache_minimum_tokens,
            ),
        ),
        execution.clock,
    )


def _prompt_blocks(request: ConverseRequest) -> tuple[ConversePromptBlock, ...]:
    blocks: list[ConversePromptBlock] = []
    if request.tool_config is not None:
        blocks.extend(_tool_blocks(request.tool_config.tools))
    blocks.extend(_content_blocks(request.system))
    for message in request.messages:
        blocks.extend(_content_blocks(message.content))
    return tuple(blocks)


def _tool_blocks(
    blocks: tuple[ToolSpecBlock | CachePointBlock, ...],
) -> tuple[ConversePromptBlock, ...]:
    prompt_blocks: list[ConversePromptBlock] = []
    for block in blocks:
        match block:
            case ToolSpecBlock():
                prompt_blocks.append(
                    ConverseContentBlock(block.model_dump_json(by_alias=True).encode())
                )
            case CachePointBlock(cache_point=cache_point):
                prompt_blocks.append(ConverseCachePointBlock(cache_point))
            case unreachable:
                assert_never(unreachable)
    return tuple(prompt_blocks)


def _content_blocks(
    blocks: tuple[MessageContent, ...] | tuple[TextBlock | CachePointBlock, ...],
) -> tuple[ConversePromptBlock, ...]:
    prompt_blocks: list[ConversePromptBlock] = []
    for block in blocks:
        match block:
            case CachePointBlock(cache_point=cache_point):
                prompt_blocks.append(ConverseCachePointBlock(cache_point))
            case TextBlock() | ToolUseBlock() | ToolResultBlock():
                prompt_blocks.append(
                    ConverseContentBlock(block.model_dump_json(by_alias=True).encode())
                )
            case unreachable:
                assert_never(unreachable)
    return tuple(prompt_blocks)


def _normalized_usage(
    input_tokens: int, output_tokens: int, transition: LedgerTransition | None
) -> NormalizedUsage:
    cache_read = transition.event.cache_read_tokens if transition is not None else 0
    cache_write = transition.event.cache_write_tokens if transition is not None else 0
    details = (
        (
            CacheDetail(
                inputTokens=cache_write,
                ttl=transition.ledger.entries[-1].ttl,
            ),
        )
        if transition is not None and cache_write > 0
        else ()
    )
    return NormalizedUsage(
        inputTokens=input_tokens,
        cacheWriteInputTokens=cache_write,
        cacheReadInputTokens=cache_read,
        outputTokens=output_tokens,
        totalTokens=input_tokens + cache_write + cache_read + output_tokens,
        cacheDetails=details,
    )


def _pointer_segments(pointer: str) -> tuple[str, ...]:
    if not pointer or not pointer.startswith("/"):
        raise ValidationException(reason="invalid_json_pointer")
    segments: list[str] = []
    for raw_segment in pointer[1:].split("/"):
        decoded = ""
        offset = 0
        while offset < len(raw_segment):
            char = raw_segment[offset]
            if char != "~":
                decoded += char
                offset += 1
                continue
            if offset + 1 >= len(raw_segment) or raw_segment[offset + 1] not in "01":
                raise ValidationException(reason="invalid_json_pointer")
            decoded += "~" if raw_segment[offset + 1] == "0" else "/"
            offset += 2
        segments.append(decoded)
    return tuple(segments)


def _requested_fields(source: JsonObject, pointers: tuple[str, ...]) -> JsonObject | None:
    selected: JsonObject = {}
    for pointer in pointers:
        segments = _pointer_segments(pointer)
        value = _resolve_pointer(source, segments)
        if value is not None:
            _insert_pointer(selected, segments, value)
    return selected or None


def _resolve_pointer(source: JsonObject, segments: tuple[str, ...]) -> JsonValue | None:
    current: JsonValue = source
    for segment in segments:
        match current:
            case dict() as record:
                current = record.get(segment)
            case list() as values if segment.isdecimal() and int(segment) < len(values):
                current = values[int(segment)]
            case _:
                return None
        if current is None:
            return None
    return current


def _insert_pointer(target: JsonObject, segments: tuple[str, ...], value: JsonValue) -> None:
    current = target
    for segment in segments[:-1]:
        nested = current.get(segment)
        match nested:
            case dict() as existing:
                current = existing
            case _:
                child: JsonObject = {}
                current[segment] = child
                current = child
    current[segments[-1]] = value
