from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal, Self, override

from pydantic import BaseModel, ConfigDict, Field, RootModel, ValidationError, model_validator

from tests.bedrock_twin.cache_policy import CacheTtl, ConverseCachePoint  # noqa: TC001
from tests.bedrock_twin.models import JsonObject, JsonValue


class StrictConverseModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)


class ConverseJsonObject(RootModel[JsonObject]):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, strict=True)


@dataclass(frozen=True, slots=True)
class ValidationExceptionError(Exception):
    reason: str
    status_code: Literal[400] = 400
    code: Literal["ValidationException"] = "ValidationException"

    @override
    def __str__(self) -> str:
        return f"{self.code}: {self.reason}"


ValidationException = ValidationExceptionError


@dataclass(frozen=True, slots=True)
class ConverseStreamEventError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return f"ConverseStream event error: {self.reason}"


@dataclass(frozen=True, slots=True)
class ConverseFixtureError(Exception):
    path: Path
    reason: str

    @override
    def __str__(self) -> str:
        return f"Converse fixture error at {self.path}: {self.reason}"


class TextBlock(StrictConverseModel):
    text: str = Field(min_length=1)


class CachePointBlock(StrictConverseModel):
    cache_point: ConverseCachePoint = Field(alias="cachePoint")


class ToolUse(StrictConverseModel):
    tool_use_id: str = Field(alias="toolUseId", min_length=1)
    name: str = Field(min_length=1, max_length=64)
    input: JsonObject


class ToolUseBlock(StrictConverseModel):
    tool_use: ToolUse = Field(alias="toolUse")


class ToolResultText(StrictConverseModel):
    text: str = Field(min_length=1)


class ToolResultJson(StrictConverseModel):
    json_value: JsonValue = Field(alias="json")


type ToolResultContent = ToolResultText | ToolResultJson


class ToolResult(StrictConverseModel):
    tool_use_id: str = Field(alias="toolUseId", min_length=1)
    content: tuple[ToolResultContent, ...] = Field(min_length=1)
    status: Literal["success", "error"] = "success"


class ToolResultBlock(StrictConverseModel):
    tool_result: ToolResult = Field(alias="toolResult")


type MessageContent = TextBlock | CachePointBlock | ToolUseBlock | ToolResultBlock
type OutputContent = TextBlock | ToolUseBlock
type SystemContent = TextBlock | CachePointBlock
type StopReason = Literal["end_turn", "tool_use", "max_tokens", "stop_sequence"]


class Message(StrictConverseModel):
    role: Literal["user", "assistant"]
    content: tuple[MessageContent, ...] = Field(min_length=1)


class ToolInputSchema(StrictConverseModel):
    json_value: JsonObject = Field(alias="json")


class ToolSpec(StrictConverseModel):
    name: str = Field(min_length=1, max_length=64)
    description: str | None = Field(default=None, min_length=1)
    input_schema: ToolInputSchema = Field(alias="inputSchema")


class ToolSpecBlock(StrictConverseModel):
    tool_spec: ToolSpec = Field(alias="toolSpec")


type ToolBlock = ToolSpecBlock | CachePointBlock


class ToolConfig(StrictConverseModel):
    tools: tuple[ToolBlock, ...] = Field(min_length=1)


class InferenceConfig(StrictConverseModel):
    max_tokens: int | None = Field(default=None, alias="maxTokens", ge=1)
    stop_sequences: tuple[str, ...] | None = Field(default=None, alias="stopSequences")
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, alias="topP", ge=0)


class ConverseRequest(StrictConverseModel):
    messages: tuple[Message, ...] = Field(min_length=1)
    system: tuple[SystemContent, ...] = ()
    tool_config: ToolConfig | None = Field(default=None, alias="toolConfig")
    inference_config: InferenceConfig | None = Field(default=None, alias="inferenceConfig")
    additional_model_request_fields: JsonObject | None = Field(
        default=None, alias="additionalModelRequestFields"
    )
    additional_model_response_field_paths: tuple[str, ...] = Field(
        default=(), alias="additionalModelResponseFieldPaths", max_length=10
    )


class SyntheticResponse(StrictConverseModel):
    content: tuple[OutputContent, ...] = Field(min_length=1)
    stop_reason: StopReason = Field(alias="stopReason")
    input_tokens: int = Field(alias="inputTokens", ge=0)
    output_tokens: int = Field(alias="outputTokens", ge=0)
    latency_ms: int = Field(alias="latencyMs", ge=0)
    native_response_fields: JsonObject = Field(default_factory=dict, alias="nativeResponseFields")
    trace: JsonObject | None = None


class ConverseFixture(StrictConverseModel):
    fixture_id: str = Field(alias="fixtureId", pattern=r"^(CV|CVS)-[A-Za-z0-9-]+$")
    schema_version: Literal["bedrock-converse/v1"]
    provenance_class: Literal["synthetic-contract"] = Field(alias="provenanceClass")
    route: Literal["converse", "converse_stream"]
    model_id: str = Field(alias="modelId", min_length=1)
    region: str = Field(min_length=1)
    profile: str = Field(min_length=1)
    synthetic_tokens_before_marker: int = Field(alias="syntheticTokensBeforeMarker", ge=0)
    cache_minimum_tokens: int = Field(alias="cacheMinimumTokens", gt=0)
    request: JsonObject
    expected: SyntheticResponse | None = None
    stream_events: tuple[JsonObject, ...] = Field(default=(), alias="streamEvents")

    def request_json(self) -> bytes:
        return ConverseJsonObject(self.request).model_dump_json().encode()

    def stream_event_json(self, index: int) -> str:
        return ConverseJsonObject(self.stream_events[index]).model_dump_json()


class CacheDetail(StrictConverseModel):
    input_tokens: int = Field(alias="inputTokens", ge=0)
    ttl: CacheTtl


class NormalizedUsage(StrictConverseModel):
    input_tokens: int = Field(alias="inputTokens", ge=0)
    cache_write_input_tokens: int = Field(alias="cacheWriteInputTokens", ge=0)
    cache_read_input_tokens: int = Field(alias="cacheReadInputTokens", ge=0)
    output_tokens: int = Field(alias="outputTokens", ge=0)
    total_tokens: int = Field(alias="totalTokens", ge=0)
    cache_details: tuple[CacheDetail, ...] = Field(alias="cacheDetails")

    @model_validator(mode="after")
    def total_matches_buckets(self) -> Self:
        if self.total_tokens != (
            self.input_tokens
            + self.cache_write_input_tokens
            + self.cache_read_input_tokens
            + self.output_tokens
        ):
            raise ValidationException(reason="invalid_total_tokens")
        return self


class CompletionMessage(StrictConverseModel):
    role: Literal["assistant"]
    content: tuple[OutputContent, ...]


class CompletionOutput(StrictConverseModel):
    message: CompletionMessage


class ConverseMetrics(StrictConverseModel):
    latency_ms: int = Field(alias="latencyMs", ge=0)


class ConverseCompletion(StrictConverseModel):
    output: CompletionOutput
    stop_reason: StopReason = Field(alias="stopReason")
    usage: NormalizedUsage
    metrics: ConverseMetrics
    trace: JsonObject | None = None
    additional_model_response_fields: JsonObject | None = Field(
        default=None, alias="additionalModelResponseFields"
    )


def load_converse_fixture(path: Path) -> ConverseFixture:
    try:
        return ConverseFixture.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValidationError, ValidationException):
        raise ConverseFixtureError(path=path, reason="invalid_fixture") from None
