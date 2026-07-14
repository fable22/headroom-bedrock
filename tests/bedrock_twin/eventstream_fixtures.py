from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal, override

from pydantic import TypeAdapter, ValidationError, model_validator

from tests.bedrock_twin.eventstream import EventMessage, Header, HeaderType, encode_message
from tests.bedrock_twin.models import JsonObject, StrictFixtureModel

EXPECTED_CONVERSE_ORDER: Final = (
    "messageStart",
    "contentBlockDelta",
    "contentBlockStart",
    "contentBlockDelta",
    "contentBlockStop",
    "messageStop",
    "metadata",
)


class StreamRoute(StrEnum):
    INVOKE_MODEL_WITH_RESPONSE_STREAM = "invoke_model_with_response_stream"
    CONVERSE_STREAM = "converse_stream"
    ERROR_STREAM = "error_stream"


class EventKind(StrEnum):
    EVENT = "event"
    EXCEPTION = "exception"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class EventStreamRouteError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return f"event stream route error: {self.reason}"


class CorpusEvent(StrictFixtureModel):
    kind: EventKind
    name: str
    payload: JsonObject
    error_message: str | None = None

    @model_validator(mode="after")
    def error_message_matches_kind(self) -> CorpusEvent:
        match self.kind:
            case EventKind.ERROR:
                if self.error_message is None:
                    raise EventStreamRouteError(reason="missing_error_message")
            case EventKind.EVENT | EventKind.EXCEPTION:
                if self.error_message is not None:
                    raise EventStreamRouteError(reason="unexpected_error_message")
        return self


class StreamSource(StrictFixtureModel):
    name: str
    route: StreamRoute
    filename: str
    events: tuple[CorpusEvent, ...]


class EventStreamCorpus(StrictFixtureModel):
    schema_version: Literal["bedrock-contract-eventstream/v1"]
    provenance_class: Literal["synthetic-contract"]
    streams: tuple[StreamSource, ...]


CORPUS_ADAPTER: Final = TypeAdapter(EventStreamCorpus)


@dataclass(frozen=True, slots=True)
class EventStreamFixtureError(Exception):
    path: Path
    reason: str

    @override
    def __str__(self) -> str:
        return f"event stream fixture error at {self.path}: {self.reason}"


@dataclass(frozen=True, slots=True)
class GeneratedFixture:
    name: str
    filename: str
    route: StreamRoute
    wire_bytes: bytes


def load_corpus(path: Path) -> EventStreamCorpus:
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as error:
        raise EventStreamFixtureError(path=path, reason="unreadable_corpus") from error
    try:
        return CORPUS_ADAPTER.validate_json(content)
    except ValidationError as error:
        raise EventStreamFixtureError(path=path, reason="invalid_corpus") from error


def build_fixtures(corpus: EventStreamCorpus) -> tuple[GeneratedFixture, ...]:
    fixtures: list[GeneratedFixture] = []
    for source in corpus.streams:
        match source.route:
            case StreamRoute.CONVERSE_STREAM:
                validate_converse_order(source.events)
            case StreamRoute.INVOKE_MODEL_WITH_RESPONSE_STREAM | StreamRoute.ERROR_STREAM:
                pass
        wire_bytes = b"".join(encode_message(_event_message(event)) for event in source.events)
        fixtures.append(
            GeneratedFixture(
                name=source.name,
                filename=source.filename,
                route=source.route,
                wire_bytes=wire_bytes,
            )
        )
    return tuple(fixtures)


def write_fixtures(corpus_path: Path, output_directory: Path) -> tuple[GeneratedFixture, ...]:
    fixtures = build_fixtures(load_corpus(corpus_path))
    for fixture in fixtures:
        _ = (output_directory / fixture.filename).write_bytes(fixture.wire_bytes)
    return fixtures


def validate_converse_order(events: tuple[CorpusEvent, ...]) -> None:
    if tuple(event.name for event in events) != EXPECTED_CONVERSE_ORDER:
        raise EventStreamRouteError(reason="invalid_converse_event_order")


def _event_message(event: CorpusEvent) -> EventMessage:
    headers = (Header(name=":message-type", kind=HeaderType.STRING, value=event.kind.value),)
    match event.kind:
        case EventKind.EVENT:
            headers += (Header(name=":event-type", kind=HeaderType.STRING, value=event.name),)
        case EventKind.EXCEPTION:
            headers += (Header(name=":exception-type", kind=HeaderType.STRING, value=event.name),)
        case EventKind.ERROR:
            if event.error_message is None:
                raise EventStreamRouteError(reason="missing_error_message")
            headers += (
                Header(name=":error-code", kind=HeaderType.STRING, value=event.name),
                Header(name=":error-message", kind=HeaderType.STRING, value=event.error_message),
            )
    headers += (Header(name=":content-type", kind=HeaderType.STRING, value="application/json"),)
    payload = json.dumps(
        event.payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode()
    return EventMessage(headers=headers, payload=payload)
