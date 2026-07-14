from __future__ import annotations

import json
from decimal import Decimal

import pytest
from pydantic import ValidationError

from tests.bedrock_twin.usage import (
    UsageBoundaryError,
    UsageLedger,
    UsageRoute,
    dump_route_usage,
    parse_converse_usage,
    parse_invoke_usage,
)


def test_invoke_usage_maps_native_cache_duration_fields() -> None:
    # Given
    payload = json.dumps(
        {
            "input_tokens": 700,
            "cache_creation_input_tokens": 500,
            "cache_read_input_tokens": 300,
            "output_tokens": 100,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 200,
                "ephemeral_1h_input_tokens": 300,
            },
        }
    )

    # When
    usage = parse_invoke_usage(payload)

    # Then
    assert usage == UsageLedger(
        route=UsageRoute.INVOKE_MODEL,
        uncached_input_tokens=700,
        cache_write_5m_input_tokens=200,
        cache_write_1h_input_tokens=300,
        cache_read_input_tokens=300,
        output_tokens=100,
        request_count=1,
    )
    assert usage.total_input_tokens == 1_500


def test_converse_usage_maps_route_fields_with_cache_allocation() -> None:
    # Given
    payload = json.dumps(
        {
            "inputTokens": 700,
            "cacheWriteInputTokens": 500,
            "cacheReadInputTokens": 300,
            "outputTokens": 100,
            "totalTokens": 1_600,
            "cacheDetails": [
                {"inputTokens": 300, "ttl": "1h"},
                {"inputTokens": 200, "ttl": "5m"},
            ],
        }
    )

    # When
    usage = parse_converse_usage(payload)

    # Then
    assert usage == UsageLedger(
        route=UsageRoute.CONVERSE,
        uncached_input_tokens=700,
        cache_write_5m_input_tokens=200,
        cache_write_1h_input_tokens=300,
        cache_read_input_tokens=300,
        output_tokens=100,
        request_count=1,
    )


def test_route_usage_dump_is_deterministic_and_uses_native_names() -> None:
    # Given
    usage = UsageLedger(
        route=UsageRoute.INVOKE_MODEL,
        uncached_input_tokens=7,
        cache_write_5m_input_tokens=2,
        cache_write_1h_input_tokens=3,
        cache_read_input_tokens=5,
        output_tokens=11,
        request_count=1,
    )

    # When
    first = dump_route_usage(usage)
    second = dump_route_usage(usage)

    # Then
    assert first == second
    assert json.loads(first) == {
        "cache_creation": {
            "ephemeral_1h_input_tokens": 3,
            "ephemeral_5m_input_tokens": 2,
        },
        "cache_creation_input_tokens": 5,
        "cache_read_input_tokens": 5,
        "input_tokens": 7,
        "output_tokens": 11,
    }


def test_route_usage_dump_aggregates_converse_cache_writes() -> None:
    # Given
    usage = UsageLedger(
        route=UsageRoute.CONVERSE,
        uncached_input_tokens=7,
        cache_write_5m_input_tokens=2,
        cache_write_1h_input_tokens=3,
        cache_read_input_tokens=5,
        output_tokens=11,
        request_count=1,
    )

    # When
    payload = dump_route_usage(usage)

    # Then
    assert '"cacheReadInputTokens": 5' in payload
    assert '"cacheWriteInputTokens": 5' in payload
    assert '"inputTokens": 3' in payload
    assert '"ttl": "1h"' in payload
    assert '"inputTokens": 2' in payload
    assert '"ttl": "5m"' in payload
    assert '"totalTokens": 28' in payload


@pytest.mark.parametrize(
    "field_name",
    [
        "uncached_input_tokens",
        "cache_write_5m_input_tokens",
        "cache_write_1h_input_tokens",
        "cache_read_input_tokens",
        "output_tokens",
        "request_count",
    ],
)
def test_negative_usage_is_rejected(field_name: str) -> None:
    # Given
    values = {
        "route": UsageRoute.INVOKE_MODEL,
        "uncached_input_tokens": 1,
        "cache_write_5m_input_tokens": 1,
        "cache_write_1h_input_tokens": 1,
        "cache_read_input_tokens": 1,
        "output_tokens": 1,
        "request_count": 1,
    }
    values[field_name] = -1

    # When / Then
    with pytest.raises(ValidationError):
        _ = UsageLedger.model_validate(values)


def test_float_usage_is_rejected() -> None:
    # Given
    payload = json.dumps(
        {
            "input_tokens": 1.5,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 1,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 0,
                "ephemeral_1h_input_tokens": 0,
            },
        }
    )

    # When / Then
    with pytest.raises(UsageBoundaryError):
        _ = parse_invoke_usage(payload)


def test_inconsistent_invoke_cache_creation_total_is_rejected() -> None:
    # Given
    payload = json.dumps(
        {
            "input_tokens": 1,
            "cache_creation_input_tokens": 3,
            "cache_read_input_tokens": 0,
            "output_tokens": 1,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 1,
                "ephemeral_1h_input_tokens": 1,
            },
        }
    )

    # When / Then
    with pytest.raises(UsageBoundaryError):
        _ = parse_invoke_usage(payload)


def test_inconsistent_converse_total_is_rejected() -> None:
    # Given
    payload = json.dumps(
        {
            "inputTokens": 7,
            "cacheWriteInputTokens": 5,
            "cacheReadInputTokens": 5,
            "outputTokens": 11,
            "totalTokens": 27,
            "cacheDetails": [
                {"inputTokens": 3, "ttl": "1h"},
                {"inputTokens": 2, "ttl": "5m"},
            ],
        }
    )

    # When / Then
    with pytest.raises(UsageBoundaryError):
        _ = parse_converse_usage(payload)


def test_inconsistent_converse_cache_allocation_is_rejected() -> None:
    # Given
    payload = json.dumps(
        {
            "inputTokens": 7,
            "cacheWriteInputTokens": 5,
            "cacheReadInputTokens": 5,
            "outputTokens": 11,
            "totalTokens": 28,
            "cacheDetails": [
                {"inputTokens": 3, "ttl": "1h"},
                {"inputTokens": 1, "ttl": "5m"},
            ],
        }
    )

    # When / Then
    with pytest.raises(UsageBoundaryError):
        _ = parse_converse_usage(payload)


def test_unknown_converse_cache_ttl_is_rejected() -> None:
    # Given
    payload = json.dumps(
        {
            "inputTokens": 7,
            "cacheWriteInputTokens": 5,
            "cacheReadInputTokens": 5,
            "outputTokens": 11,
            "totalTokens": 28,
            "cacheDetails": [{"inputTokens": 5, "ttl": "2h"}],
        }
    )

    # When / Then
    with pytest.raises(UsageBoundaryError):
        _ = parse_converse_usage(payload)


def test_usage_fields_are_integer_only_at_runtime() -> None:
    # Given
    values = {
        "route": UsageRoute.INVOKE_MODEL,
        "uncached_input_tokens": Decimal("1.1"),
        "cache_write_5m_input_tokens": 0,
        "cache_write_1h_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens": 1,
        "request_count": 1,
    }

    # When / Then
    with pytest.raises(ValidationError):
        _ = UsageLedger.model_validate(values)
