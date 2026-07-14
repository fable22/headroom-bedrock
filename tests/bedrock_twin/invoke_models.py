from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum, unique
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, assert_never, override

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from tests.bedrock_twin.cache_policy import NativeCacheControl, NativePromptBlock
from tests.bedrock_twin.models import FixtureBase, JsonObject


@unique
class InvokeRoute(StrEnum):
    INVOKE_MODEL = "invoke_model"
    INVOKE_MODEL_WITH_RESPONSE_STREAM = "invoke_model_with_response_stream"


@unique
class InvokeFault(StrEnum):
    NONE = "none"
    THROTTLE = "throttle"
    STREAM_ERROR = "stream_error"


@unique
class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class _StrictInvokeModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, populate_by_name=True, strict=True
    )


@dataclass(frozen=True, slots=True)
class InvokeBoundaryError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return f"Claude InvokeModel boundary rejected request: {self.reason}"


@dataclass(frozen=True, slots=True)
class InvokeFixtureError(Exception):
    path: Path
    reason: str

    @override
    def __str__(self) -> str:
        return f"Claude InvokeModel fixture rejected {self.path}: {self.reason}"


class TextBlock(_StrictInvokeModel):
    block_type: Literal["text"] = Field(alias="type")
    text: str = Field(min_length=1)
    cache_control: NativeCacheControl | None = None


class ToolUseBlock(_StrictInvokeModel):
    block_type: Literal["tool_use"] = Field(alias="type")
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    input: JsonObject


class ToolResultBlock(_StrictInvokeModel):
    block_type: Literal["tool_result"] = Field(alias="type")
    tool_use_id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    is_error: bool | None = None


type ContentBlock = Annotated[
    TextBlock | ToolUseBlock | ToolResultBlock,
    Field(discriminator="block_type"),
]


class ClaudeMessage(_StrictInvokeModel):
    role: MessageRole
    content: Annotated[str, Field(min_length=1)] | Annotated[
        tuple[ContentBlock, ...], Field(min_length=1)
    ]

    @property
    def blocks(self) -> tuple[ContentBlock, ...]:
        match self.content:
            case str():
                return ()
            case tuple() as blocks:
                return blocks
            case unreachable:
                assert_never(unreachable)

    @model_validator(mode="after")
    def role_matches_content_blocks(self) -> ClaudeMessage:
        for block in self.blocks:
            match (self.role, block):
                case (MessageRole.USER, ToolUseBlock()):
                    raise InvokeBoundaryError(reason="user_tool_use_block")
                case (MessageRole.ASSISTANT, ToolResultBlock()):
                    raise InvokeBoundaryError(reason="assistant_tool_result_block")
                case (MessageRole.USER | MessageRole.ASSISTANT, TextBlock() | ToolUseBlock() | ToolResultBlock()):
                    pass
                case unreachable:
                    assert_never(unreachable)
        return self


class ClaudeMessagesRequest(_StrictInvokeModel):
    anthropic_version: Literal["bedrock-2023-05-31"]
    messages: tuple[ClaudeMessage, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def tool_results_reference_prior_tool_use(self) -> ClaudeMessagesRequest:
        tool_use_ids: set[str] = set()
        for message in self.messages:
            for block in message.blocks:
                match block:
                    case ToolUseBlock(id=tool_use_id):
                        if tool_use_id in tool_use_ids:
                            raise InvokeBoundaryError(reason="duplicate_tool_use_id")
                        tool_use_ids.add(tool_use_id)
                    case ToolResultBlock(tool_use_id=tool_use_id):
                        if tool_use_id not in tool_use_ids:
                            raise InvokeBoundaryError(reason="unknown_tool_result_id")
                    case TextBlock():
                        pass
                    case unreachable:
                        assert_never(unreachable)
        return self


class InvokeHeaders(_StrictInvokeModel):
    content_type: str = Field(alias="content-type", min_length=1)
    accept: str = Field(min_length=1)
    trace: Literal["ENABLED", "DISABLED", "ENABLED_FULL"] | None = Field(
        alias="x-amzn-bedrock-trace", default=None
    )
    performance_config_latency: Literal["standard", "optimized"] | None = Field(
        alias="x-amzn-bedrock-performance-config-latency", default=None
    )
    service_tier: Literal["default", "priority", "flex", "reserved"] | None = Field(
        alias="x-amzn-bedrock-service-tier", default=None
    )


class InvokeRequest(_StrictInvokeModel):
    route: InvokeRoute
    model_path: str = Field(pattern=r"^(?:[a-z]{2}\.)?anthropic\.claude-[a-z0-9.-]+$")
    headers: InvokeHeaders
    body: bytes = Field(min_length=1)


class InvokeFixture(FixtureBase):
    route: InvokeRoute
    expected_cache_hit: JsonObject | None = None


CLAUDE_REQUEST_ADAPTER: Final = TypeAdapter(ClaudeMessagesRequest)
INVOKE_FIXTURE_ADAPTER: Final = TypeAdapter(InvokeFixture)
_HEADER_NAMES: Final = frozenset(
    {
        "content-type",
        "accept",
        "x-amzn-bedrock-trace",
        "x-amzn-bedrock-performance-config-latency",
        "x-amzn-bedrock-service-tier",
    }
)


def parse_claude_messages(payload: bytes) -> ClaudeMessagesRequest:
    try:
        return CLAUDE_REQUEST_ADAPTER.validate_json(payload)
    except ValidationError:
        raise InvokeBoundaryError(reason="invalid_claude_messages") from None


def validate_headers(request: InvokeRequest) -> None:
    match request.route:
        case InvokeRoute.INVOKE_MODEL:
            valid = (
                request.headers.content_type == "application/json"
                and request.headers.accept == "application/json"
            )
        case InvokeRoute.INVOKE_MODEL_WITH_RESPONSE_STREAM:
            valid = (
                request.headers.content_type == "application/json"
                and request.headers.accept == "application/vnd.amazon.eventstream"
            )
        case unreachable:
            assert_never(unreachable)
    if not valid:
        raise InvokeBoundaryError(reason="content_or_accept_mismatch")


def native_prompt_blocks(request: ClaudeMessagesRequest) -> tuple[NativePromptBlock, ...]:
    blocks: list[NativePromptBlock] = []
    for message in request.messages:
        match message.content:
            case str() as content:
                blocks.append(
                    NativePromptBlock(
                        prompt_bytes=_json_bytes({"content": content, "role": message.role.value})
                    )
                )
            case tuple() as content_blocks:
                blocks.extend(
                    _message_prompt_block(message.role, block) for block in content_blocks
                )
            case unreachable:
                assert_never(unreachable)
    return tuple(blocks)


def load_invoke_fixture(path: Path) -> InvokeFixture:
    try:
        payload = path.read_text(encoding="utf-8")
    except OSError:
        raise InvokeFixtureError(path=path, reason="unreadable_fixture") from None
    try:
        return INVOKE_FIXTURE_ADAPTER.validate_json(payload)
    except ValidationError:
        raise InvokeFixtureError(path=path, reason="invalid_fixture") from None


def dump_invoke_fixture(fixture: InvokeFixture) -> str:
    return f"{fixture.model_dump_json(by_alias=True, indent=2)}\n"


def fixture_request(fixture: InvokeFixture) -> InvokeRequest:
    header_values = {
        header.name.casefold(): header.value
        for header in fixture.request.headers
        if header.name.casefold() in _HEADER_NAMES
    }
    try:
        headers = InvokeHeaders.model_validate(header_values)
    except ValidationError:
        raise InvokeBoundaryError(reason="missing_or_invalid_headers") from None
    body = _json_bytes(fixture.request.body)
    return InvokeRequest(
        route=fixture.route,
        model_path=fixture.model,
        headers=headers,
        body=body,
    )


def _message_prompt_block(role: MessageRole, block: ContentBlock) -> NativePromptBlock:
    match block:
        case TextBlock() as text_block:
            return _text_prompt_block(role.value, text_block)
        case ToolUseBlock(id=tool_use_id, input=tool_input, name=name):
            return NativePromptBlock(
                prompt_bytes=_json_bytes(
                    {"content": {"id": tool_use_id, "input": tool_input, "name": name, "type": "tool_use"}, "role": role.value}
                )
            )
        case ToolResultBlock(content=content, is_error=is_error, tool_use_id=tool_use_id):
            return NativePromptBlock(
                prompt_bytes=_json_bytes(
                    {
                        "content": {
                            "content": content,
                            "is_error": is_error,
                            "tool_use_id": tool_use_id,
                            "type": "tool_result",
                        },
                        "role": role.value,
                    }
                )
            )
        case unreachable:
            assert_never(unreachable)


def _text_prompt_block(scope: str, block: TextBlock) -> NativePromptBlock:
    return NativePromptBlock(
        prompt_bytes=_json_bytes({"content": {"text": block.text, "type": "text"}, "scope": scope}),
        cache_control=block.cache_control,
    )


def _json_bytes(value: JsonObject) -> bytes:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()
