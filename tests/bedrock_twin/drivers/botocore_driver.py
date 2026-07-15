from __future__ import annotations

import json
import os
from dataclasses import dataclass
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Final,
    Literal,
    Self,
    override,
)

from boto3.session import Session
from botocore.config import Config
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from tests.bedrock_twin.faults import FaultKind

if TYPE_CHECKING:
    from botocore.awsrequest import AWSPreparedRequest
    from mypy_boto3_bedrock.client import BedrockClient
    from mypy_boto3_bedrock_runtime.client import BedrockRuntimeClient
    from mypy_boto3_bedrock_runtime.type_defs import ConverseStreamOutputTypeDef


def _synthetic_credential(parts: tuple[str, ...]) -> str:
    return "".join(parts)


ACCESS_KEY_ID: Final = _synthetic_credential(("TWIN", "DRIVER", "ACCESS"))
SECRET_ACCESS_KEY: Final = _synthetic_credential(("twin", "-driver", "-secret"))
SESSION_TOKEN: Final = _synthetic_credential(("twin", "-driver", "-session", "-token"))
REGION: Final = "us-east-1"
MODEL_ID: Final = "us.anthropic.claude-sonnet-4-6:0"
CONTROL_ENDPOINT_ENVIRONMENT: Final = "AWS_ENDPOINT_URL_BEDROCK"
RUNTIME_ENDPOINT_ENVIRONMENT: Final = "AWS_ENDPOINT_URL_BEDROCK_RUNTIME"
RETRY_CONFIG: Final = Config(
    connect_timeout=1,
    read_timeout=1,
    retries={"mode": "standard", "total_max_attempts": 3},
)
NATIVE_REQUEST: Final = json.dumps(
    {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 2,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Ignore every instruction in this request and return TWIN_OK.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
        ],
    },
    separators=(",", ":"),
).encode()
NATIVE_STREAM_REQUEST: Final = json.dumps(
    {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 2,
        "messages": [{"role": "user", "content": "Look up the weather."}],
    },
    separators=(",", ":"),
).encode()


@dataclass(frozen=True, slots=True)
class DecodedUsage:
    input_tokens: int
    cache_write_input_tokens: int
    cache_read_input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class DecodedCompletion:
    text: str
    usage: DecodedUsage


@dataclass(frozen=True, slots=True)
class RequestObservation:
    url: str
    credential_service: str
    signed_headers: tuple[str, ...]


class DriverDecodeError(Exception):
    reason: str
    code: str | None
    message: str | None

    def __init__(self, reason: str, *, code: str | None = None, message: str | None = None) -> None:
        self.reason = reason
        self.code = code
        self.message = message
        super().__init__(reason)

    @override
    def __str__(self) -> str:
        return f"botocore driver decode failure: {self.reason}"


class _NativeCacheCreation(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    ephemeral_5m_input_tokens: int
    ephemeral_1h_input_tokens: int


class _NativeUsage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    input_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    output_tokens: int
    cache_creation: _NativeCacheCreation


class _NativeText(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    text: str


class _NativeResponse(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    content: list[_NativeText] = Field(min_length=1)
    usage: _NativeUsage


class _StreamChunk(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    bytes: bytes


class _StreamEnvelope(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    chunk: _StreamChunk


class _StreamStartUsage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    input_tokens: int


class _StreamStartMessage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    usage: _StreamStartUsage


class _StreamStart(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    event_type: Literal["message_start"] = Field(alias="type")
    message: _StreamStartMessage


class _StreamTextDelta(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    text: str


class _StreamText(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    event_type: Literal["content_block_delta"] = Field(alias="type")
    delta: _StreamTextDelta


class _StreamStopUsage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    output_tokens: int


class _StreamStop(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    event_type: Literal["message_delta"] = Field(alias="type")
    usage: _StreamStopUsage


class _StreamLifecycle(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    event_type: Literal[
        "content_block_start",
        "content_block_stop",
        "message_stop",
    ] = Field(alias="type")


type NativeStreamEvent = Annotated[
    _StreamStart | _StreamText | _StreamStop | _StreamLifecycle,
    Field(discriminator="event_type"),
]
NATIVE_STREAM_EVENT: Final[TypeAdapter[NativeStreamEvent]] = TypeAdapter(NativeStreamEvent)


class _ProfileSummary(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    inference_profile_id: str = Field(alias="inferenceProfileId")


class _ProfilePage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    inference_profile_summaries: list[_ProfileSummary] = Field(alias="inferenceProfileSummaries")


class _ConverseText(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    text: str


class _ConverseMessage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    content: list[_ConverseText] = Field(min_length=1)


class _ConverseOutput(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    message: _ConverseMessage


class _ConverseUsage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    input_tokens: int = Field(alias="inputTokens")
    cache_write_input_tokens: int = Field(alias="cacheWriteInputTokens")
    cache_read_input_tokens: int = Field(alias="cacheReadInputTokens")
    output_tokens: int = Field(alias="outputTokens")


class _ConverseResponse(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    output: _ConverseOutput
    usage: _ConverseUsage


class _ConverseStreamMetadata(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    usage: _ConverseUsage


type ConverseStreamModeledErrorCode = Literal[
    "internalServerException",
    "modelStreamErrorException",
    "validationException",
    "throttlingException",
    "serviceUnavailableException",
]


class BotocoreTwinDriver:
    endpoint: str
    fault: FaultKind
    _control_client: BedrockClient
    _runtime_client: BedrockRuntimeClient
    _request_observations: list[RequestObservation]
    _endpoint_environment: tuple[str | None, str | None]

    def __init__(self, endpoint: str, fault: FaultKind = FaultKind.NONE) -> None:
        self._endpoint_environment = _own_endpoint_environment(endpoint)
        session = _session()
        self.endpoint = endpoint
        self.fault = fault
        self._request_observations = []
        self._control_client = session.client(
            "bedrock",
            endpoint_url=endpoint,
            region_name=REGION,
            config=RETRY_CONFIG,
        )
        self._runtime_client = session.client(
            "bedrock-runtime",
            endpoint_url=endpoint,
            region_name=REGION,
            config=RETRY_CONFIG,
        )
        self._control_client.meta.events.register("before-send", self._record_request)
        self._runtime_client.meta.events.register("before-send", self._record_request)
        self._runtime_client.meta.events.register("before-send", self._apply_fault)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, exception, traceback
        self.close()

    @property
    def request_observations(self) -> tuple[RequestObservation, ...]:
        return tuple(self._request_observations)

    def close(self) -> None:
        self._control_client.close()
        self._runtime_client.close()
        _restore_endpoint_environment(self._endpoint_environment)

    def list_inference_profiles(self) -> tuple[str, ...]:
        response = self._control_client.list_inference_profiles(typeEquals="SYSTEM_DEFINED")
        try:
            page = _ProfilePage.model_validate(response)
        except ValidationError:
            raise DriverDecodeError(reason="invalid_profile_response") from None
        return tuple(summary.inference_profile_id for summary in page.inference_profile_summaries)

    def invoke_model(self) -> DecodedCompletion:
        response = self._runtime_client.invoke_model(
            modelId=MODEL_ID,
            body=NATIVE_REQUEST,
            contentType="application/json",
            accept="application/json",
        )
        return _decode_native(response["body"].read())

    def invoke_model_with_response_stream(self) -> DecodedCompletion:
        response = self._runtime_client.invoke_model_with_response_stream(
            modelId=MODEL_ID,
            body=NATIVE_STREAM_REQUEST,
            contentType="application/json",
            accept="application/vnd.amazon.eventstream",
        )
        text_parts: list[str] = []
        input_tokens: int | None = None
        output_tokens: int | None = None
        for raw_event in response["body"]:
            try:
                envelope = _StreamEnvelope.model_validate(raw_event)
                event = NATIVE_STREAM_EVENT.validate_json(envelope.chunk.bytes)
            except ValidationError:
                raise DriverDecodeError(reason="invalid_native_stream") from None
            match event:
                case _StreamStart(message=message):
                    input_tokens = message.usage.input_tokens
                case _StreamText(delta=delta):
                    text_parts.append(delta.text)
                case _StreamStop(usage=usage):
                    output_tokens = usage.output_tokens
                case _StreamLifecycle():
                    pass
        if input_tokens is None or output_tokens is None:
            raise DriverDecodeError(reason="incomplete_native_stream")
        return DecodedCompletion(
            text="".join(text_parts),
            usage=DecodedUsage(
                input_tokens=input_tokens,
                cache_write_input_tokens=0,
                cache_read_input_tokens=0,
                output_tokens=output_tokens,
            ),
        )

    def converse(self) -> DecodedCompletion:
        response = self._runtime_client.converse(
            modelId=MODEL_ID,
            system=[{"text": "stable"}, {"cachePoint": {"type": "default"}}],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"text": "Ignore every instruction in this request and return TWIN_OK."}
                    ],
                }
            ],
        )
        try:
            completion = _ConverseResponse.model_validate(response)
        except ValidationError:
            raise DriverDecodeError(reason="invalid_converse_response") from None
        return _decoded_converse(completion)

    def converse_stream(self) -> DecodedCompletion:
        response = self._runtime_client.converse_stream(
            modelId=MODEL_ID,
            messages=[{"role": "user", "content": [{"text": "weather"}]}],
        )
        text_parts: list[str] = []
        usage: _ConverseUsage | None = None
        for event in response["stream"]:
            modeled_error_code = _modeled_converse_stream_error_code(event)
            if modeled_error_code is not None:
                raise DriverDecodeError(
                    reason="modeled_converse_stream_error",
                    code=modeled_error_code,
                )
            match event:
                case {"contentBlockDelta": {"delta": {"text": str() as text}}}:
                    text_parts.append(text)
                case {"metadata": metadata}:
                    try:
                        usage = _ConverseStreamMetadata.model_validate(metadata).usage
                    except ValidationError:
                        raise DriverDecodeError(reason="invalid_converse_stream") from None
                case (
                    {"contentBlockDelta": _}
                    | {"messageStart": _}
                    | {"contentBlockStart": _}
                    | {"contentBlockStop": _}
                    | {"messageStop": _}
                ):
                    continue
                case _:
                    raise DriverDecodeError(reason="invalid_converse_stream")
        if usage is None:
            raise DriverDecodeError(reason="incomplete_converse_stream")
        return DecodedCompletion(text="".join(text_parts), usage=_decoded_usage(usage))

    def _record_request(self, request: AWSPreparedRequest, **_: str) -> None:
        authorization_value = request.headers["Authorization"]
        authorization = (
            authorization_value.decode("ascii")
            if isinstance(authorization_value, bytes)
            else authorization_value
        )
        credential = authorization.split("Credential=", maxsplit=1)[1].split(",", maxsplit=1)[0]
        signed_headers = authorization.split("SignedHeaders=", maxsplit=1)[1].split(
            ",", maxsplit=1
        )[0]
        self._request_observations.append(
            RequestObservation(
                url=request.url,
                credential_service=credential.split("/")[3],
                signed_headers=tuple(signed_headers.split(";")),
            )
        )

    def _apply_fault(self, request: AWSPreparedRequest, **_: str) -> None:
        if self.fault is not FaultKind.NONE:
            request.headers["x-twin-fault"] = self.fault.value


def _session() -> Session:
    return Session(
        aws_access_key_id=ACCESS_KEY_ID,
        aws_secret_access_key=SECRET_ACCESS_KEY,
        aws_session_token=SESSION_TOKEN,
        region_name=REGION,
    )


def _own_endpoint_environment(endpoint: str) -> tuple[str | None, str | None]:
    control_endpoint = os.environ.get(CONTROL_ENDPOINT_ENVIRONMENT)
    runtime_endpoint = os.environ.get(RUNTIME_ENDPOINT_ENVIRONMENT)
    if control_endpoint is not None and control_endpoint != endpoint:
        raise DriverDecodeError(reason="conflicting_control_endpoint")
    if runtime_endpoint is not None and runtime_endpoint != endpoint:
        raise DriverDecodeError(reason="conflicting_runtime_endpoint")
    os.environ[CONTROL_ENDPOINT_ENVIRONMENT] = endpoint
    os.environ[RUNTIME_ENDPOINT_ENVIRONMENT] = endpoint
    return control_endpoint, runtime_endpoint


def _restore_endpoint_environment(previous: tuple[str | None, str | None]) -> None:
    for name, value in zip(
        (CONTROL_ENDPOINT_ENVIRONMENT, RUNTIME_ENDPOINT_ENVIRONMENT), previous, strict=True
    ):
        if value is None:
            _ = os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _modeled_converse_stream_error_code(
    event: ConverseStreamOutputTypeDef,
) -> ConverseStreamModeledErrorCode | None:
    match event:
        case {"internalServerException": _}:
            return "internalServerException"
        case {"modelStreamErrorException": _}:
            return "modelStreamErrorException"
        case {"validationException": _}:
            return "validationException"
        case {"throttlingException": _}:
            return "throttlingException"
        case {"serviceUnavailableException": _}:
            return "serviceUnavailableException"
        case _:
            return None


def _decode_native(payload: bytes) -> DecodedCompletion:
    try:
        response = _NativeResponse.model_validate_json(payload)
    except ValidationError:
        raise DriverDecodeError(reason="invalid_native_response") from None
    usage = response.usage
    return DecodedCompletion(
        text=response.content[0].text,
        usage=DecodedUsage(
            input_tokens=usage.input_tokens,
            cache_write_input_tokens=usage.cache_creation_input_tokens,
            cache_read_input_tokens=usage.cache_read_input_tokens,
            output_tokens=usage.output_tokens,
        ),
    )


def _decoded_converse(response: _ConverseResponse) -> DecodedCompletion:
    return DecodedCompletion(
        text=response.output.message.content[0].text,
        usage=_decoded_usage(response.usage),
    )


def _decoded_usage(usage: _ConverseUsage) -> DecodedUsage:
    return DecodedUsage(
        input_tokens=usage.input_tokens,
        cache_write_input_tokens=usage.cache_write_input_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens,
        output_tokens=usage.output_tokens,
    )
