from __future__ import annotations

from dataclasses import dataclass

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
    CacheDetail,
    CachePointBlock,
    CompletionMessage,
    CompletionOutput,
    ConverseCompletion,
    ConverseFixture,
    ConverseMetrics,
    ConverseRequest,
    MessageContent,
    NormalizedUsage,
    TextBlock,
    ToolResultBlock,
    ToolSpecBlock,
    ToolUseBlock,
    ValidationException,
)
from tests.bedrock_twin.converse_projection import project_json_fields, validate_json_pointer
from tests.bedrock_twin.converse_stream import (
    ConverseStreamEvent,
    ConverseStreamResult,
    build_converse_stream,
)
from tests.bedrock_twin.converse_stream import (
    parse_stream_event as _parse_stream_event,
)
from tests.bedrock_twin.converse_stream import (
    validate_converse_stream as _validate_converse_stream,
)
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


def parse_converse_request(payload: bytes) -> ConverseRequest:
    try:
        request = ConverseRequest.model_validate_json(payload)
    except ValidationError:
        raise ValidationException(reason="invalid_request") from None
    for pointer in request.additional_model_response_field_paths:
        _ = validate_json_pointer(pointer)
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
        additionalModelResponseFields=project_json_fields(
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
    return ConverseStreamResult(
        completion=result.completion,
        events=build_converse_stream(result.completion),
    )


def parse_stream_event(payload: str) -> ConverseStreamEvent:
    return _parse_stream_event(payload)


def validate_converse_stream(events: tuple[ConverseStreamEvent, ...]) -> None:
    _validate_converse_stream(events)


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
