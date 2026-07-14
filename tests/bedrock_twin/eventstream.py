from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from enum import IntEnum
from typing import Final, final, override
from uuid import UUID

PRELUDE_BYTES: Final = 12
MESSAGE_CRC_BYTES: Final = 4
MIN_MESSAGE_BYTES: Final = PRELUDE_BYTES + MESSAGE_CRC_BYTES
MAX_PAYLOAD_BYTES: Final = 24 * 1024 * 1024
MAX_HEADER_BYTES: Final = 128 * 1024
MAX_HEADER_NAME_BYTES: Final = 255
MAX_HEADER_VALUE_BYTES: Final = 32767
CRC_MASK: Final = 0xFFFFFFFF


class HeaderType(IntEnum):
    TRUE = 0
    FALSE = 1
    BYTE = 2
    SHORT = 3
    INTEGER = 4
    LONG = 5
    BYTE_ARRAY = 6
    STRING = 7
    TIMESTAMP = 8
    UUID = 9


BOOLEAN_VALUES: Final = {HeaderType.TRUE: True, HeaderType.FALSE: False}
NUMBER_FORMATS: Final = {
    HeaderType.BYTE: (">b", 1),
    HeaderType.SHORT: (">h", 2),
    HeaderType.INTEGER: (">i", 4),
    HeaderType.LONG: (">q", 8),
    HeaderType.TIMESTAMP: (">q", 8),
}


type HeaderValue = bool | bytes | int | str | UUID


@dataclass(frozen=True, slots=True)
class Header:
    name: str
    kind: HeaderType
    value: HeaderValue


@dataclass(frozen=True, slots=True)
class EventMessage:
    headers: tuple[Header, ...]
    payload: bytes


@dataclass(frozen=True, slots=True)
class EventStreamEncodeError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return f"event stream encoding error: {self.reason}"


@dataclass(frozen=True, slots=True)
class EventStreamDecodeError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return f"event stream decoding error: {self.reason}"


def encode_message(message: EventMessage) -> bytes:
    _validate_pseudo_headers(message.headers, EventStreamEncodeError)
    if len(message.payload) > MAX_PAYLOAD_BYTES:
        raise EventStreamEncodeError(reason="payload_limit_exceeded")
    encoded_headers = b"".join(_encode_header(header) for header in message.headers)
    if len(encoded_headers) > MAX_HEADER_BYTES:
        raise EventStreamEncodeError(reason="header_limit_exceeded")
    total_length = MIN_MESSAGE_BYTES + len(encoded_headers) + len(message.payload)
    prelude = struct.pack(">II", total_length, len(encoded_headers))
    prelude_crc = struct.pack(">I", zlib.crc32(prelude) & CRC_MASK)
    body = prelude + prelude_crc + encoded_headers + message.payload
    return body + struct.pack(">I", zlib.crc32(body) & CRC_MASK)


def decode_messages(data: bytes) -> tuple[EventMessage, ...]:
    decoder = EventStreamDecoder()
    messages = decoder.feed(data)
    decoder.finish()
    return messages


@final
class EventStreamDecoder:
    def __init__(self) -> None:
        self._buffer: bytearray = bytearray()

    def feed(self, data: bytes) -> tuple[EventMessage, ...]:
        self._buffer.extend(data)
        messages: list[EventMessage] = []
        while len(self._buffer) >= PRELUDE_BYTES:
            total_length = int.from_bytes(self._buffer[:4], byteorder="big")
            header_length = int.from_bytes(self._buffer[4:8], byteorder="big")
            actual_prelude_crc = int.from_bytes(self._buffer[8:PRELUDE_BYTES], byteorder="big")
            if zlib.crc32(self._buffer[:8]) & CRC_MASK != actual_prelude_crc:
                raise EventStreamDecodeError(reason="prelude_crc_mismatch")
            _validate_lengths(total_length, header_length)
            if len(self._buffer) < total_length:
                break
            frame = bytes(self._buffer[:total_length])
            del self._buffer[:total_length]
            messages.append(_decode_frame(frame, header_length))
        return tuple(messages)

    def finish(self) -> None:
        if self._buffer:
            raise EventStreamDecodeError(reason="truncated_frame")


def _encode_header(header: Header) -> bytes:
    try:
        name = header.name.encode("utf-8")
    except UnicodeEncodeError as error:
        raise EventStreamEncodeError(reason="invalid_header_name") from error
    if not name or len(name) > MAX_HEADER_NAME_BYTES:
        raise EventStreamEncodeError(reason="invalid_header_name")
    match header.kind:
        case HeaderType.TRUE | HeaderType.FALSE:
            value = _encode_boolean(header.value, expected=BOOLEAN_VALUES[header.kind])
        case (
            HeaderType.BYTE
            | HeaderType.SHORT
            | HeaderType.INTEGER
            | HeaderType.LONG
            | HeaderType.TIMESTAMP
        ):
            value = _encode_integer(NUMBER_FORMATS[header.kind][0], header.value)
        case HeaderType.BYTE_ARRAY:
            value = _encode_variable_bytes(header.value)
        case HeaderType.STRING:
            value = _encode_variable_text(header.value)
        case HeaderType.UUID:
            value = _encode_uuid(header.value)
    return bytes((len(name),)) + name + bytes((header.kind,)) + value


def _encode_boolean(value: HeaderValue, expected: bool) -> bytes:
    if type(value) is not bool or value is not expected:
        raise EventStreamEncodeError(reason="invalid_header_value")
    return b""


def _encode_integer(format_string: str, value: HeaderValue) -> bytes:
    if type(value) is not int:
        raise EventStreamEncodeError(reason="invalid_header_value")
    try:
        return struct.pack(format_string, value)
    except struct.error as error:
        raise EventStreamEncodeError(reason="header_integer_out_of_range") from error


def _encode_variable_bytes(value: HeaderValue) -> bytes:
    if not isinstance(value, bytes) or not 0 < len(value) <= MAX_HEADER_VALUE_BYTES:
        raise EventStreamEncodeError(reason="invalid_header_value")
    return struct.pack(">H", len(value)) + value


def _encode_variable_text(value: HeaderValue) -> bytes:
    if not isinstance(value, str):
        raise EventStreamEncodeError(reason="invalid_header_value")
    return _encode_variable_bytes(value.encode("utf-8"))


def _encode_uuid(value: HeaderValue) -> bytes:
    if not isinstance(value, UUID):
        raise EventStreamEncodeError(reason="invalid_header_value")
    return value.bytes


def _decode_frame(frame: bytes, header_length: int) -> EventMessage:
    expected_crc = int.from_bytes(frame[-MESSAGE_CRC_BYTES:], byteorder="big")
    if zlib.crc32(frame[:-MESSAGE_CRC_BYTES]) & CRC_MASK != expected_crc:
        raise EventStreamDecodeError(reason="message_crc_mismatch")
    header_end = PRELUDE_BYTES + header_length
    headers = _decode_headers(frame[PRELUDE_BYTES:header_end])
    _validate_pseudo_headers(headers, EventStreamDecodeError)
    return EventMessage(headers=headers, payload=frame[header_end:-MESSAGE_CRC_BYTES])


def _decode_headers(data: bytes) -> tuple[Header, ...]:
    headers: list[Header] = []
    offset = 0
    while offset < len(data):
        name_length = data[offset]
        type_offset = offset + 1 + name_length
        if name_length == 0 or type_offset >= len(data):
            raise EventStreamDecodeError(reason="malformed_header")
        try:
            name = data[offset + 1 : type_offset].decode("utf-8")
        except UnicodeDecodeError as error:
            raise EventStreamDecodeError(reason="invalid_header_name") from error
        raw_type = data[type_offset]
        try:
            header_type = HeaderType(raw_type)
        except ValueError as error:
            raise EventStreamDecodeError(reason="unknown_header_type") from error
        value, offset = _decode_header_value(header_type, data, type_offset + 1)
        headers.append(Header(name=name, kind=header_type, value=value))
    return tuple(headers)


def _decode_header_value(
    header_type: HeaderType, data: bytes, offset: int
) -> tuple[HeaderValue, int]:
    match header_type:
        case HeaderType.TRUE:
            return True, offset
        case HeaderType.FALSE:
            return False, offset
        case (
            HeaderType.BYTE
            | HeaderType.SHORT
            | HeaderType.INTEGER
            | HeaderType.LONG
            | HeaderType.TIMESTAMP
        ):
            width = NUMBER_FORMATS[header_type][1]
            end_offset = offset + width
            if end_offset > len(data):
                raise EventStreamDecodeError(reason="malformed_header")
            return int.from_bytes(data[offset:end_offset], byteorder="big", signed=True), end_offset
        case HeaderType.BYTE_ARRAY:
            return _decode_variable_bytes(data, offset)
        case HeaderType.STRING:
            raw_value, end_offset = _decode_variable_bytes(data, offset)
            try:
                return raw_value.decode("utf-8"), end_offset
            except UnicodeDecodeError as error:
                raise EventStreamDecodeError(reason="invalid_header_value") from error
        case HeaderType.UUID:
            end_offset = offset + 16
            if end_offset > len(data):
                raise EventStreamDecodeError(reason="malformed_header")
            return UUID(bytes=data[offset:end_offset]), end_offset


def _decode_variable_bytes(data: bytes, offset: int) -> tuple[bytes, int]:
    if offset + 2 > len(data):
        raise EventStreamDecodeError(reason="malformed_header")
    value_length = int.from_bytes(data[offset : offset + 2], byteorder="big")
    if not 0 < value_length <= MAX_HEADER_VALUE_BYTES:
        raise EventStreamDecodeError(reason="invalid_header_value")
    end_offset = offset + 2 + value_length
    if end_offset > len(data):
        raise EventStreamDecodeError(reason="malformed_header")
    return data[offset + 2 : end_offset], end_offset


def _validate_lengths(total_length: int, header_length: int) -> None:
    if total_length < MIN_MESSAGE_BYTES or header_length > total_length - MIN_MESSAGE_BYTES:
        raise EventStreamDecodeError(reason="invalid_prelude")
    payload_length = total_length - MIN_MESSAGE_BYTES - header_length
    if header_length > MAX_HEADER_BYTES:
        raise EventStreamDecodeError(reason="header_limit_exceeded")
    if payload_length > MAX_PAYLOAD_BYTES:
        raise EventStreamDecodeError(reason="payload_limit_exceeded")


def _validate_pseudo_headers(
    headers: tuple[Header, ...],
    error_type: type[EventStreamEncodeError | EventStreamDecodeError],
) -> None:
    header_names = tuple(header.name for header in headers)
    if len(header_names) != len(set(header_names)):
        raise error_type(reason="duplicate_header")
    pseudo_headers = {
        header.name: header.value for header in headers if header.name.startswith(":")
    }
    message_type = pseudo_headers.get(":message-type")
    match message_type:
        case "event":
            if ":event-type" not in pseudo_headers:
                raise error_type(reason="missing_event_type")
        case "exception":
            if ":exception-type" not in pseudo_headers:
                raise error_type(reason="missing_exception_type")
        case "error":
            if ":error-code" not in pseudo_headers or ":error-message" not in pseudo_headers:
                raise error_type(reason="missing_error_headers")
        case _:
            raise error_type(reason="missing_or_invalid_message_type")
