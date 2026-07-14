from __future__ import annotations

import subprocess
import sys
import zlib
from pathlib import Path
from uuid import UUID

import pytest

from tests.bedrock_twin.eventstream import (
    MAX_HEADER_BYTES,
    MAX_HEADER_VALUE_BYTES,
    MAX_PAYLOAD_BYTES,
    MIN_MESSAGE_BYTES,
    PRELUDE_BYTES,
    EventMessage,
    EventStreamDecodeError,
    EventStreamDecoder,
    EventStreamEncodeError,
    Header,
    HeaderType,
    decode_messages,
    encode_message,
)
from tests.bedrock_twin.eventstream_fixtures import (
    EventStreamRouteError,
    build_fixtures,
    load_corpus,
    validate_converse_order,
    write_fixtures,
)

EVENTSTREAM_ROOT = (
    Path(__file__).parents[1] / "parity" / "fixtures" / "bedrock_contracts" / "eventstream"
)
BOTOCORE_DECODE_SCRIPT = (
    "from pathlib import Path\n"
    "from botocore.eventstream import EventStreamBuffer\n"
    "import sys\n"
    "for filename in sys.argv[1:]:\n"
    "    buffer = EventStreamBuffer()\n"
    "    buffer.add_data(Path(filename).read_bytes())\n"
    "    print(len(tuple(buffer)))\n"
)


def _event_message(payload: bytes = b"{}") -> EventMessage:
    return EventMessage(
        headers=(
            Header(name=":message-type", kind=HeaderType.STRING, value="event"),
            Header(name=":event-type", kind=HeaderType.STRING, value="chunk"),
        ),
        payload=payload,
    )


def _prelude(total_length: int, header_length: int) -> bytes:
    prelude = total_length.to_bytes(4, byteorder="big") + header_length.to_bytes(4, byteorder="big")
    return prelude + (zlib.crc32(prelude) & 0xFFFFFFFF).to_bytes(4, byteorder="big")


def test_message_round_trip_when_event_has_required_pseudo_headers() -> None:
    # Given: a Smithy event message with its route-neutral pseudo-headers.
    message = EventMessage(
        headers=(
            Header(name=":message-type", kind=HeaderType.STRING, value="event"),
            Header(name=":event-type", kind=HeaderType.STRING, value="chunk"),
            Header(name=":content-type", kind=HeaderType.STRING, value="application/json"),
        ),
        payload=b'{"type":"message_start"}',
    )

    # When: the message crosses the standalone binary codec.
    encoded = encode_message(message)
    decoded = decode_messages(encoded)

    # Then: both Smithy CRC domains and the original message are preserved.
    total_length = int.from_bytes(encoded[:4], byteorder="big")
    prelude_crc = int.from_bytes(encoded[8:12], byteorder="big")
    message_crc = int.from_bytes(encoded[-4:], byteorder="big")
    assert total_length == len(encoded)
    assert prelude_crc == zlib.crc32(encoded[:8]) & 0xFFFFFFFF
    assert message_crc == zlib.crc32(encoded[:-4]) & 0xFFFFFFFF
    assert decoded == (message,)


def test_message_round_trips_when_each_smithy_header_type_is_present() -> None:
    # Given: every EventStream header type alongside the required event pseudo-headers.
    message = EventMessage(
        headers=(
            Header(name=":message-type", kind=HeaderType.STRING, value="event"),
            Header(name=":event-type", kind=HeaderType.STRING, value="chunk"),
            Header(name="true", kind=HeaderType.TRUE, value=True),
            Header(name="false", kind=HeaderType.FALSE, value=False),
            Header(name="byte", kind=HeaderType.BYTE, value=-8),
            Header(name="short", kind=HeaderType.SHORT, value=-32000),
            Header(name="integer", kind=HeaderType.INTEGER, value=2_000_000_000),
            Header(name="long", kind=HeaderType.LONG, value=-9_000_000_000),
            Header(name="bytes", kind=HeaderType.BYTE_ARRAY, value=b"\x00\xff"),
            Header(name="timestamp", kind=HeaderType.TIMESTAMP, value=1_700_000_000_000),
            Header(
                name="uuid",
                kind=HeaderType.UUID,
                value=UUID("12345678-1234-5678-1234-567812345678"),
            ),
        ),
        payload=b"{}",
    )

    # When: the independent codec serializes and parses the full header matrix.
    decoded = decode_messages(encode_message(message))

    # Then: every header value retains its Smithy wire representation.
    assert decoded == (message,)


def test_route_corpus_has_native_and_normalized_stream_semantics() -> None:
    # Given: the committed readable source for the three synthetic streams.
    fixtures = build_fixtures(load_corpus(EVENTSTREAM_ROOT / "corpus.json"))
    by_name = {fixture.name: fixture for fixture in fixtures}

    # When: each independently generated wire stream is decoded locally.
    native = decode_messages(by_name["invoke-model-with-response-stream"].wire_bytes)
    converse = decode_messages(by_name["converse-stream"].wire_bytes)

    # Then: native chunks and Converse text/tool/usage metadata retain route-specific order.
    assert tuple(message.payload for message in native)[1] == (
        b'{"delta":{"text":"TWIN_OK","type":"text_delta"},'
        b'"index":0,"type":"content_block_delta"}'
    )
    assert tuple(message.headers[1].value for message in converse) == (
        "messageStart",
        "contentBlockDelta",
        "contentBlockStart",
        "contentBlockDelta",
        "contentBlockStop",
        "messageStop",
        "metadata",
    )
    assert b'"usage":{"cacheReadInputTokens":0,"cacheWriteInputTokens":0,"inputTokens":12,' in (
        converse[-1].payload
    )
    assert by_name["converse-stream"].wire_bytes == (
        EVENTSTREAM_ROOT / "converse-stream.bin"
    ).read_bytes()


def test_one_byte_feeds_match_whole_buffer_decode() -> None:
    # Given: one complete encoded message.
    encoded = encode_message(_event_message())
    decoder = EventStreamDecoder()

    # When: transport supplies one byte at a time.
    decoded = tuple(message for byte in encoded for message in decoder.feed(bytes((byte,))))
    decoder.finish()

    # Then: the incremental result matches the whole-buffer contract.
    assert decoded == decode_messages(encoded)


def test_coalesced_feeds_decode_each_complete_message() -> None:
    # Given: two independent frames in one transport write.
    first, second = _event_message(b'{"index":1}'), _event_message(b'{"index":2}')
    decoder = EventStreamDecoder()

    # When: the decoder receives the concatenated frames.
    decoded = decoder.feed(encode_message(first) + encode_message(second))
    decoder.finish()

    # Then: both members arrive in order.
    assert decoded == (first, second)


@pytest.mark.parametrize(
    ("offset", "reason"),
    [(8, "prelude_crc_mismatch"), (-1, "message_crc_mismatch")],
)
def test_corrupt_crc_is_rejected_when_frame_is_received(offset: int, reason: str) -> None:
    # Given: a valid frame with one checksum byte selected for corruption.
    encoded = bytearray(encode_message(_event_message()))

    # When: the selected CRC byte changes.
    encoded[offset] ^= 1

    # Then: framing terminates with the exact checksum reason.
    with pytest.raises(EventStreamDecodeError, match=reason):
        _ = decode_messages(bytes(encoded))


@pytest.mark.parametrize(
    ("total_length", "header_length", "reason"),
    [
        (MIN_MESSAGE_BYTES + MAX_HEADER_BYTES + 1, MAX_HEADER_BYTES + 1, "header_limit_exceeded"),
        (MIN_MESSAGE_BYTES + MAX_PAYLOAD_BYTES + 1, 0, "payload_limit_exceeded"),
    ],
)
def test_oversized_components_are_rejected_from_prelude(
    total_length: int, header_length: int, reason: str
) -> None:
    # Given: a CRC-valid prelude declaring a bounded component above its limit.
    decoder = EventStreamDecoder()

    # When: the decoder receives that prelude before any declared body bytes.
    # Then: it rejects the declaration without buffering an oversized frame.
    with pytest.raises(EventStreamDecodeError, match=reason):
        _ = decoder.feed(_prelude(total_length, header_length))


def test_unknown_header_type_is_rejected_when_message_crc_is_valid() -> None:
    # Given: a valid frame whose first header tag will become unassigned.
    encoded = bytearray(encode_message(_event_message()))
    type_offset = PRELUDE_BYTES + 1 + len(":message-type")

    # When: the unknown tag is covered by a newly calculated message CRC.
    encoded[type_offset] = 10
    encoded[-4:] = (zlib.crc32(encoded[:-4]) & 0xFFFFFFFF).to_bytes(4, byteorder="big")

    # Then: the parser attributes rejection to the header tag rather than the checksum.
    with pytest.raises(EventStreamDecodeError, match="unknown_header_type"):
        _ = decode_messages(bytes(encoded))


def test_truncated_frame_is_rejected_when_stream_finishes() -> None:
    # Given: every byte except the final message CRC byte.
    decoder = EventStreamDecoder()

    # When: the transport closes before the full frame arrives.
    assert decoder.feed(encode_message(_event_message())[:-1]) == ()

    # Then: finalization reports a truncated frame.
    with pytest.raises(EventStreamDecodeError, match="truncated_frame"):
        decoder.finish()


def test_multi_member_event_is_rejected_when_pseudo_header_is_duplicated() -> None:
    # Given: a purported Converse event that claims two event-union members.
    base = _event_message()
    valid = EventMessage(
        headers=(
            *base.headers,
            Header(name="other-event", kind=HeaderType.STRING, value="messageStop"),
        ),
        payload=base.payload,
    )
    encoded = bytearray(encode_message(valid))
    name_offset = encoded.index(b"other-event")

    # When: the frame's second event member becomes a CRC-valid duplicate header.
    encoded[name_offset : name_offset + len("other-event")] = b":event-type"
    encoded[-4:] = (zlib.crc32(encoded[:-4]) & 0xFFFFFFFF).to_bytes(4, byteorder="big")

    # Then: duplicate header names reject the ambiguous union member selection.
    with pytest.raises(EventStreamDecodeError, match="duplicate_header"):
        _ = decode_messages(bytes(encoded))


@pytest.mark.parametrize(
    ("headers", "reason"),
    [
        (
            (Header(name=":message-type", kind=HeaderType.STRING, value="event"),),
            "missing_event_type",
        ),
        (
            (Header(name=":message-type", kind=HeaderType.STRING, value="exception"),),
            "missing_exception_type",
        ),
        (
            (
                Header(name=":message-type", kind=HeaderType.STRING, value="error"),
                Header(name=":error-code", kind=HeaderType.STRING, value="InternalError"),
            ),
            "missing_error_headers",
        ),
    ],
)
def test_missing_pseudo_headers_are_rejected(headers: tuple[Header, ...], reason: str) -> None:
    # Given: a message type without its required Smithy routing pseudo-header.
    message = EventMessage(headers=headers, payload=b"{}")

    # When: the standalone encoder validates the message envelope.
    # Then: the exact missing pseudo-header reason is exposed as a typed error.
    with pytest.raises(EventStreamEncodeError, match=reason):
        _ = encode_message(message)


@pytest.mark.parametrize(
    ("kind", "value"), [(HeaderType.STRING, ""), (HeaderType.BYTE_ARRAY, b"")]
)
def test_encoder_rejects_empty_variable_header_values(kind: HeaderType, value: str | bytes) -> None:
    # Given: a Smithy variable-value header with zero encoded bytes.
    message = EventMessage((*_event_message().headers, Header("x", kind, value)), b"")

    # When: the codec validates the variable-value boundary.
    # Then: it rejects the empty value with a typed encoding error.
    with pytest.raises(EventStreamEncodeError, match="invalid_header_value"):
        _ = encode_message(message)


def test_decoder_rejects_variable_header_value_above_smithy_bound() -> None:
    # Given: an otherwise valid frame containing a 32 KiB variable header value.
    encoded = encode_message(_event_message())
    header_length = int.from_bytes(encoded[4:8], byteorder="big")
    value = b"x" * (MAX_HEADER_VALUE_BYTES + 1)
    oversized = b"\x01x\x06" + len(value).to_bytes(2, "big") + value
    headers = encoded[PRELUDE_BYTES : PRELUDE_BYTES + header_length] + oversized
    frame = _prelude(MIN_MESSAGE_BYTES + len(headers), len(headers)) + headers
    frame += (zlib.crc32(frame) & 0xFFFFFFFF).to_bytes(4, byteorder="big")

    # When: the standalone decoder parses the header length prefix.
    # Then: it rejects the oversized value before allocation or payload parsing.
    with pytest.raises(EventStreamDecodeError, match="invalid_header_value"):
        _ = decode_messages(frame)


def test_encoder_wraps_surrogate_header_name_with_typed_cause() -> None:
    # Given: a header name that cannot be encoded as UTF-8.
    string_type = HeaderType.STRING
    message = EventMessage((*_event_message().headers, Header("\ud800", string_type, "x")), b"")

    # When: the codec encodes the header name.
    # Then: it exposes a typed boundary error while preserving UnicodeEncodeError as its cause.
    with pytest.raises(EventStreamEncodeError, match="invalid_header_name") as captured_error:
        _ = encode_message(message)
    assert type(captured_error.value.__cause__) is UnicodeEncodeError


def test_out_of_order_converse_members_are_rejected() -> None:
    # Given: the committed Converse sequence with its member order reversed.
    corpus = load_corpus(EVENTSTREAM_ROOT / "corpus.json")
    converse = next(source for source in corpus.streams if source.name == "converse-stream")

    # When: route validation receives the invalid ordering.
    # Then: it rejects the sequence before emitting bytes.
    with pytest.raises(EventStreamRouteError, match="invalid_converse_event_order"):
        validate_converse_order(tuple(reversed(converse.events)))


def test_regeneration_matches_committed_eventstream_binaries(tmp_path: Path) -> None:
    # Given: the readable synthetic source and an empty output directory.
    fixtures = write_fixtures(EVENTSTREAM_ROOT / "corpus.json", tmp_path)

    # When: deterministic generation writes every stream binary.
    regenerated = tuple((tmp_path / fixture.filename).read_bytes() for fixture in fixtures)

    # Then: each emitted byte sequence equals the committed corpus.
    assert regenerated == tuple(
        (EVENTSTREAM_ROOT / fixture.filename).read_bytes() for fixture in fixtures
    )


def test_botocore_decodes_all_valid_generated_streams() -> None:
    # Given: all committed synthetic EventStream binaries.
    fixtures = build_fixtures(load_corpus(EVENTSTREAM_ROOT / "corpus.json"))

    # When: botocore's independent EventStreamBuffer decodes each stream in a child process.
    result = subprocess.run(  # noqa: S603 - only this interpreter, static script, committed fixture paths
        [
            sys.executable,
            "-c",
            BOTOCORE_DECODE_SCRIPT,
            *(str(EVENTSTREAM_ROOT / fixture.filename) for fixture in fixtures),
        ],
        capture_output=True,
        check=True,
        text=True,
    )

    # Then: every route produces one botocore-decoded event per source member.
    assert result.stdout.splitlines() == ["3", "7", "2"]
