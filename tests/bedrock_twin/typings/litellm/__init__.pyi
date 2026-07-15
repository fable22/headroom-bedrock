from collections.abc import Iterator
from typing import Literal, NotRequired, Protocol, TypedDict, overload

type JsonValue = str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]

class CacheControl(TypedDict):
    type: Literal["ephemeral"]

class ToolFunction(TypedDict):
    name: str
    description: NotRequired[str]
    parameters: dict[str, JsonValue]

class ToolParam(TypedDict):
    type: Literal["function"]
    function: ToolFunction
    cache_control: NotRequired[CacheControl]

class DumpableResponse(Protocol):
    def model_dump(self) -> object: ...

class StreamResponse(Iterator[DumpableResponse], Protocol): ...

@overload
def completion(
    *,
    model: str,
    messages: object,
    max_tokens: int,
    stream: Literal[True],
    stream_options: object,
    aws_bedrock_runtime_endpoint: str,
) -> StreamResponse: ...
@overload
def completion(
    *,
    model: str,
    messages: object,
    max_tokens: int,
    tools: list[ToolParam],
    aws_bedrock_runtime_endpoint: str,
) -> DumpableResponse: ...
@overload
def completion(
    *,
    model: str,
    messages: object,
    max_tokens: int,
    aws_bedrock_runtime_endpoint: str,
) -> DumpableResponse: ...
