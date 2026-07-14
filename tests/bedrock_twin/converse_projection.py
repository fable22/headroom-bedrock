from __future__ import annotations

from typing import TypeIs

from tests.bedrock_twin.converse_models import ValidationException
from tests.bedrock_twin.models import JsonObject, JsonValue  # noqa: TC001


def validate_json_pointer(pointer: str) -> tuple[str, ...]:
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


def project_json_fields(source: JsonObject, pointers: tuple[str, ...]) -> JsonObject | None:
    selected: JsonObject = {}
    for pointer in pointers:
        segments = validate_json_pointer(pointer)
        value = _resolve_pointer(source, segments)
        if value is not None:
            _insert_pointer(selected, segments, value)
    return selected or None


def _is_json_object(value: JsonValue) -> TypeIs[JsonObject]:
    return isinstance(value, dict)


def _is_json_array(value: JsonValue) -> TypeIs[list[JsonValue]]:
    return isinstance(value, list)


def _resolve_pointer(source: JsonObject, segments: tuple[str, ...]) -> JsonValue | None:
    current: JsonValue = source
    for segment in segments:
        if _is_json_object(current):
            current = current.get(segment)
        elif _is_json_array(current) and segment.isdecimal() and int(segment) < len(current):
            current = current[int(segment)]
        else:
            return None
        if current is None:
            return None
    return current


def _insert_pointer(target: JsonObject, segments: tuple[str, ...], value: JsonValue) -> None:
    current = target
    for segment in segments[:-1]:
        nested = current.get(segment)
        if _is_json_object(nested):
            current = nested
            continue
        child: JsonObject = {}
        current[segment] = child
        current = child
    current[segments[-1]] = value
