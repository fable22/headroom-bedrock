from collections.abc import Iterator
from typing import Literal, Protocol, overload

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
    aws_bedrock_runtime_endpoint: str,
) -> DumpableResponse: ...
