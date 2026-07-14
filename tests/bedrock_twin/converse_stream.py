from __future__ import annotations

from dataclasses import dataclass
from typing import TypeIs

from pydantic import ValidationError

from tests.bedrock_twin.converse_models import (
    ConverseCompletion,
    ConverseJsonObject,
    ConverseStreamEventError,
    TextBlock,
    ToolUseBlock,
)
from tests.bedrock_twin.models import JsonObject, JsonValue  # noqa: TC001


@dataclass(frozen=True, slots=True)
class ConverseStreamEvent:
    name: str
    payload: JsonObject


@dataclass(frozen=True, slots=True)
class ConverseStreamResult:
    completion: ConverseCompletion
    events: tuple[ConverseStreamEvent, ...]


MIN_STREAM_EVENTS = 4


def build_converse_stream(completion: ConverseCompletion) -> tuple[ConverseStreamEvent, ...]:
    events: list[ConverseStreamEvent] = [
        ConverseStreamEvent(name="messageStart", payload={"role": "assistant"})
    ]
    for index, content in enumerate(completion.output.message.content):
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
                                        "input": ConverseJsonObject(
                                            tool_use.input
                                        ).model_dump_json()
                                    }
                                },
                            },
                        ),
                        ConverseStreamEvent(
                            name="contentBlockStop", payload={"contentBlockIndex": index}
                        ),
                    )
                )
    events.extend(
        (
            ConverseStreamEvent(
                name="messageStop",
                payload={"stopReason": completion.stop_reason},
            ),
            ConverseStreamEvent(
                name="metadata",
                payload=ConverseJsonObject.model_validate_json(
                    completion.model_dump_json(
                        by_alias=True, exclude={"output", "stop_reason"}
                    )
                ).root,
            ),
        )
    )
    stream_events = tuple(events)
    validate_converse_stream(stream_events)
    return stream_events


def parse_stream_event(payload: str) -> ConverseStreamEvent:
    try:
        document = ConverseJsonObject.model_validate_json(payload).root
    except ValidationError:
        raise ConverseStreamEventError(reason="invalid_event") from None
    if len(document) != 1:
        raise ConverseStreamEventError(reason="multi_member")
    name, value = next(iter(document.items()))
    if not _is_json_object(value):
        raise ConverseStreamEventError(reason="invalid_event")
    if name == "metadata" and "usage" not in value:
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
    return ConverseStreamEvent(name=name, payload=value)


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


def _is_json_object(value: JsonValue) -> TypeIs[JsonObject]:
    return isinstance(value, dict)
