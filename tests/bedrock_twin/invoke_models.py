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
    cache_control: NativeCacheControl | None = None


class ToolResultBlock(_StrictInvokeModel):
    block_type: Literal["tool_result"] = Field(alias="type")
    tool_use_id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    is_error: bool | None = None
    cache_control: NativeCacheControl | None = None


type ContentBlock = Annotated[
    TextBlock | ToolUseBlock | ToolResultBlock,
    Field(discriminator="block_type"),
]


class ClaudeMessage(_StrictInvokeModel):
    role: MessageRole
    content: (
        Annotated[str, Field(min_length=1)]
        | Annotated[tuple[ContentBlock, ...], Field(min_length=1)]
    )

    @property
    def blocks(self) -> tuple[ContentBlock, ...]:
        match self.content:
            case str():
                return ()
            case tuple() as blocks:
                return blocks
            case _:
                assert_never(self.content)

    @model_validator(mode="after")
    def role_matches_content_blocks(self) -> ClaudeMessage:
        for block in self.blocks:
            match (self.role, block):
                case (MessageRole.USER, ToolUseBlock()):
                    raise InvokeBoundaryError(reason="user_tool_use_block")
                case (MessageRole.ASSISTANT, ToolResultBlock()):
                    raise InvokeBoundaryError(reason="assistant_tool_result_block")
                case (
                    MessageRole.USER | MessageRole.ASSISTANT,
                    TextBlock() | ToolUseBlock() | ToolResultBlock(),
                ):
                    pass
        return self


class ClaudeToolDefinition(_StrictInvokeModel):
    tool_type: Literal["custom"] | None = Field(default=None, alias="type")
    name: str = Field(min_length=1)
    description: str | None = None
    strict: bool | None = None
    input_schema: JsonObject
    cache_control: NativeCacheControl | None = None


type ClaudeSystemContent = (
    Annotated[str, Field(min_length=1)] | Annotated[tuple[TextBlock, ...], Field(min_length=1)]
)


class ToolChoiceAuto(_StrictInvokeModel):
    choice_type: Literal["auto"] = Field(alias="type")


class ToolChoiceAny(_StrictInvokeModel):
    choice_type: Literal["any"] = Field(alias="type")


class ToolChoiceTool(_StrictInvokeModel):
    choice_type: Literal["tool"] = Field(alias="type")
    name: str = Field(min_length=1)


type ToolChoice = Annotated[
    ToolChoiceAuto | ToolChoiceAny | ToolChoiceTool,
    Field(discriminator="choice_type"),
]


class ClaudeMetadata(_StrictInvokeModel):
    user_id: str | None = None


class ClaudeOutputConfig(_StrictInvokeModel):
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None


class ThinkingConfigDisabled(_StrictInvokeModel):
    thinking_type: Literal["disabled"] = Field(alias="type")


class ThinkingConfigEnabled(_StrictInvokeModel):
    thinking_type: Literal["enabled"] = Field(alias="type")
    budget_tokens: int = Field(ge=1024)
    display: Literal["summarized", "omitted"] | None = None


class ThinkingConfigAdaptive(_StrictInvokeModel):
    thinking_type: Literal["adaptive"] = Field(alias="type")
    display: Literal["summarized", "omitted"] | None = None


type ThinkingConfig = Annotated[
    ThinkingConfigDisabled | ThinkingConfigEnabled | ThinkingConfigAdaptive,
    Field(discriminator="thinking_type"),
]


type ClaudeBeta = Literal[
    "interleaved-thinking-2025-05-14",
    "claude-code-20250219",
    "effort-2025-11-24",
]


class ClaudeMessagesRequest(_StrictInvokeModel):
    anthropic_version: Literal["bedrock-2023-05-31"]
    messages: tuple[ClaudeMessage, ...] = Field(min_length=1)
    max_tokens: int = Field(ge=1)
    system: ClaudeSystemContent | None = None
    tools: tuple[ClaudeToolDefinition, ...] | None = None
    tool_choice: ToolChoice | None = None
    metadata: ClaudeMetadata | None = None
    anthropic_beta: tuple[ClaudeBeta, ...] | None = Field(default=None, min_length=1)
    output_config: ClaudeOutputConfig | None = None
    thinking: ThinkingConfig | None = None
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, ge=0)
    top_k: int | None = Field(default=None, ge=1)
    stop_sequences: tuple[str, ...] | None = Field(default=None, min_length=1)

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
                    case _:
                        assert_never(block)
        _validate_tool_choice(self.tools, self.tool_choice)
        return self


class InvokeHeaders(_StrictInvokeModel):
    content_type: str = Field(alias="content-type", min_length=1)
    accept: str | None = Field(default=None, min_length=1)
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
    model_path: str = Field(
        pattern=r"^(?:(?:us|eu|apac|jp|au)\.)?anthropic\.claude-[a-z0-9]+(?:[.-][a-z0-9]+)*(?::[a-z0-9]+(?:[.-][a-z0-9]+)*)?$"
    )
    headers: InvokeHeaders
    body: bytes = Field(min_length=1)


class InvokeFixture(FixtureBase):
    route: InvokeRoute
    expected_cache_hit: JsonObject | None = None


class InvokeStreamFixtureProjection(_StrictInvokeModel):
    events: tuple[JsonObject, ...] | None = None
    event: str | None = None
    message: str | None = None


CLAUDE_REQUEST_ADAPTER: Final = TypeAdapter(ClaudeMessagesRequest)
INVOKE_FIXTURE_ADAPTER: Final = TypeAdapter(InvokeFixture)
_HEADER_NAMES: Final = frozenset(
    {
        "content-type",
        "accept",
        "x-amzn-bedrock-accept",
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
                and request.headers.accept
                in (None, "application/json", "application/vnd.amazon.eventstream")
            )
        case _:
            assert_never(request.route)
    if not valid:
        raise InvokeBoundaryError(reason="content_or_accept_mismatch")


def _validate_tool_choice(
    tools: tuple[ClaudeToolDefinition, ...] | None,
    choice: ToolChoice | None,
) -> None:
    match choice:
        case ToolChoiceTool(name=name):
            if tools is None or name not in {tool.name for tool in tools}:
                raise InvokeBoundaryError(reason="undeclared_tool_choice")
        case ToolChoiceAuto() | ToolChoiceAny() | None:
            pass
        case _:
            assert_never(choice)


def native_prompt_blocks(request: ClaudeMessagesRequest) -> tuple[NativePromptBlock, ...]:
    blocks: list[NativePromptBlock] = []
    if request.tools is not None:
        blocks.extend(_tool_prompt_block(tool) for tool in request.tools)
    match request.system:
        case None:
            pass
        case str() as system:
            blocks.append(
                NativePromptBlock(prompt_bytes=_json_bytes({"content": system, "scope": "system"}))
            )
        case tuple() as system_blocks:
            blocks.extend(_text_prompt_block("system", block) for block in system_blocks)
        case _:
            assert_never(request.system)
    if request.tool_choice is not None:
        blocks.append(_tool_choice_prompt_block(request.tool_choice))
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
            case _:
                assert_never(message.content)
    return tuple(blocks)


def load_invoke_fixture(path: Path) -> InvokeFixture:
    try:
        payload = path.read_text(encoding="utf-8")
    except OSError:
        raise InvokeFixtureError(path=path, reason="unreadable_fixture") from None
    except UnicodeDecodeError:
        raise InvokeFixtureError(path=path, reason="invalid_fixture") from None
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
    match fixture.route:
        case InvokeRoute.INVOKE_MODEL:
            pass
        case InvokeRoute.INVOKE_MODEL_WITH_RESPONSE_STREAM:
            if "x-amzn-bedrock-accept" in header_values:
                header_values["accept"] = header_values.pop("x-amzn-bedrock-accept")
        case _:
            assert_never(fixture.route)
    try:
        headers = InvokeHeaders.model_validate(header_values)
    except ValidationError:
        raise InvokeBoundaryError(reason="missing_or_invalid_headers") from None
    body = _json_bytes({"max_tokens": 2, **fixture.request.body})
    return InvokeRequest(
        route=fixture.route,
        model_path=fixture.model,
        headers=headers,
        body=body,
    )


def invoke_headers(content_type: str, accept: str | None) -> InvokeHeaders:
    return InvokeHeaders.model_validate(
        {"content-type": content_type, "accept": accept},
    )


def require_invoke_model_fixture(fixture: InvokeFixture) -> InvokeFixture:
    match fixture.route:
        case InvokeRoute.INVOKE_MODEL:
            return fixture
        case InvokeRoute.INVOKE_MODEL_WITH_RESPONSE_STREAM:
            raise InvokeBoundaryError(reason="expected_invoke_model_fixture")
        case _:
            assert_never(fixture.route)


def require_invoke_stream_fixture(fixture: InvokeFixture) -> InvokeFixture:
    match fixture.route:
        case InvokeRoute.INVOKE_MODEL:
            raise InvokeBoundaryError(reason="expected_invoke_stream_fixture")
        case InvokeRoute.INVOKE_MODEL_WITH_RESPONSE_STREAM:
            return fixture
        case _:
            assert_never(fixture.route)


def stream_fixture_events(fixture: InvokeFixture) -> tuple[JsonObject, ...]:
    stream_fixture = require_invoke_stream_fixture(fixture)
    try:
        response = InvokeStreamFixtureProjection.model_validate_json(
            json.dumps(stream_fixture.expected_response),
        )
    except ValidationError:
        raise InvokeBoundaryError(reason="invalid_stream_fixture_response") from None
    match response.events:
        case tuple() as events:
            return events
        case None:
            raise InvokeBoundaryError(reason="missing_stream_fixture_events")
        case _:
            assert_never(response.events)


def _message_prompt_block(role: MessageRole, block: ContentBlock) -> NativePromptBlock:
    match block:
        case TextBlock() as text_block:
            return _text_prompt_block(role.value, text_block)
        case ToolUseBlock(id=tool_use_id, input=tool_input, name=name) as tool_use:
            return NativePromptBlock(
                prompt_bytes=_json_bytes(
                    {
                        "content": {
                            "id": tool_use_id,
                            "input": tool_input,
                            "name": name,
                            "type": "tool_use",
                        },
                        "role": role.value,
                    }
                ),
                cache_control=tool_use.cache_control,
            )
        case (
            ToolResultBlock(
                content=content,
                is_error=is_error,
                tool_use_id=tool_use_id,
            ) as tool_result
        ):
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
                ),
                cache_control=tool_result.cache_control,
            )
        case _:
            assert_never(block)


def _tool_prompt_block(tool: ClaudeToolDefinition) -> NativePromptBlock:
    tool_content: JsonObject = {
        "input_schema": tool.input_schema,
        "name": tool.name,
    }
    if tool.description is not None:
        tool_content["description"] = tool.description
    if tool.strict is not None:
        tool_content["strict"] = tool.strict
    return NativePromptBlock(
        prompt_bytes=_json_bytes({"scope": "tools", "tool": tool_content}),
        cache_control=tool.cache_control,
    )


def _tool_choice_prompt_block(choice: ToolChoice) -> NativePromptBlock:
    match choice:
        case ToolChoiceAuto():
            payload: JsonObject = {"scope": "tool_choice", "type": "auto"}
        case ToolChoiceAny():
            payload = {"scope": "tool_choice", "type": "any"}
        case ToolChoiceTool(name=name):
            payload = {"name": name, "scope": "tool_choice", "type": "tool"}
        case _:
            assert_never(choice)
    return NativePromptBlock(prompt_bytes=_json_bytes(payload))


def _text_prompt_block(scope: str, block: TextBlock) -> NativePromptBlock:
    return NativePromptBlock(
        prompt_bytes=_json_bytes({"content": {"text": block.text, "type": "text"}, "scope": scope}),
        cache_control=block.cache_control,
    )


def _json_bytes(value: JsonObject) -> bytes:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()
