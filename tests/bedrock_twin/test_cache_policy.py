from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from tests.bedrock_twin.cache_policy import (
    CACHE_POLICY,
    CACHE_POLICY_VERSION,
    CacheEligibility,
    CacheIdentity,
    CachePolicyError,
    CachePolicyReason,
    CacheRequest,
    CacheTtl,
    ConverseCachePoint,
    ConverseCachePointBlock,
    ConverseContentBlock,
    MarkerMovementPolicy,
    NativeCacheControl,
    NativePromptBlock,
    PrefixBoundary,
    Route,
    extract_converse_boundary,
    extract_native_boundary,
    parse_converse_cache_point,
    parse_native_cache_control,
    ttl_seconds,
)
from tests.bedrock_twin.clock import ClockAdvanceError, FrozenClock, Seconds, Timestamp


def _identity() -> CacheIdentity:
    return CacheIdentity(
        route=Route.INVOKE_MODEL,
        model="anthropic.claude-sonnet-4-6",
        region="us-east-1",
        profile="profile-a",
    )


def _eligibility() -> CacheEligibility:
    return CacheEligibility(synthetic_tokens_before_marker=1200, cache_minimum_tokens=1024)


def _native_boundary(
    *,
    prefix: bytes = b"stable-prefix",
    delta: bytes = b"request-delta",
    ttl: str = "5m",
) -> PrefixBoundary:
    marker = parse_native_cache_control(
        f'{{"type":"ephemeral","ttl":"{ttl}"}}'.encode(),
    )
    return extract_native_boundary(
        (
            NativePromptBlock(prompt_bytes=prefix, cache_control=marker),
            NativePromptBlock(prompt_bytes=delta),
        )
    )


def test_frozen_clock_advances_without_mutating_the_original() -> None:
    given_clock = FrozenClock(Timestamp(100))

    advanced_clock = given_clock.advance(Seconds(25))

    assert given_clock.now() == Timestamp(100)
    assert advanced_clock.now() == Timestamp(125)


def test_frozen_clock_rejects_negative_advance_with_typed_error() -> None:
    given_clock = FrozenClock(Timestamp(100))

    with pytest.raises(ClockAdvanceError) as captured_error:
        _ = given_clock.advance(Seconds(-1))

    assert captured_error.value.seconds == Seconds(-1)


def test_cache_policy_is_versioned_and_declares_marker_movement() -> None:
    assert CACHE_POLICY.version == CACHE_POLICY_VERSION
    assert CACHE_POLICY.marker_movement is MarkerMovementPolicy.FORWARD_PREFIX_HIT


def test_native_cache_control_and_converse_cache_point_remain_distinct() -> None:
    native_marker = parse_native_cache_control(b'{"type":"ephemeral"}')
    converse_marker = parse_converse_cache_point(b'{"type":"default"}')

    native_boundary = extract_native_boundary(
        (NativePromptBlock(prompt_bytes=b"same", cache_control=native_marker),)
    )
    converse_boundary = extract_converse_boundary(
        (
            ConverseContentBlock(prompt_bytes=b"same"),
            ConverseCachePointBlock(cache_point=converse_marker),
        )
    )

    assert type(native_marker) is not type(converse_marker)
    assert native_boundary.prefix_bytes == converse_boundary.prefix_bytes == b"same"


def test_prefix_boundary_uses_exact_bytes_through_last_native_marker() -> None:
    boundary = _native_boundary(prefix=b"A\x00B", delta=b"ignored-delta")

    assert boundary.prefix_bytes == b"A\x00B"
    assert boundary.full_prompt_bytes == b"A\x00Bignored-delta"
    assert boundary.marker_count == 1


def test_converse_prefix_boundary_excludes_cache_point_transport_bytes() -> None:
    marker = parse_converse_cache_point(b'{"type":"default","ttl":"1h"}')

    boundary = extract_converse_boundary(
        (
            ConverseContentBlock(prompt_bytes=b"tools-system"),
            ConverseCachePointBlock(cache_point=marker),
            ConverseContentBlock(prompt_bytes=b"messages-delta"),
        )
    )

    assert boundary.prefix_bytes == b"tools-system"
    assert boundary.full_prompt_bytes == b"tools-systemmessages-delta"
    assert boundary.ttl is CacheTtl.ONE_HOUR


def test_default_and_explicit_ttls_are_five_minutes_and_one_hour() -> None:
    default_marker = parse_native_cache_control(b'{"type":"ephemeral"}')
    hour_marker = parse_converse_cache_point(b'{"type":"default","ttl":"1h"}')

    assert default_marker.ttl is CacheTtl.FIVE_MINUTES
    assert ttl_seconds(default_marker.ttl) == Seconds(300)
    assert ttl_seconds(hour_marker.ttl) == Seconds(3600)


def test_fifth_marker_is_rejected_with_typed_reason() -> None:
    marker = parse_native_cache_control(b'{"type":"ephemeral"}')
    blocks = tuple(
        NativePromptBlock(prompt_bytes=str(index).encode(), cache_control=marker)
        for index in range(5)
    )

    with pytest.raises(CachePolicyError) as captured_error:
        _ = extract_native_boundary(blocks)

    assert captured_error.value.reason is CachePolicyReason.FIFTH_MARKER


def test_marker_order_rejects_one_hour_after_five_minute() -> None:
    five_minutes = parse_native_cache_control(b'{"type":"ephemeral"}')
    one_hour = parse_native_cache_control(b'{"type":"ephemeral","ttl":"1h"}')

    with pytest.raises(CachePolicyError) as captured_error:
        _ = extract_native_boundary(
            (
                NativePromptBlock(prompt_bytes=b"first", cache_control=five_minutes),
                NativePromptBlock(prompt_bytes=b"second", cache_control=one_hour),
            )
        )

    assert captured_error.value.reason is CachePolicyReason.MARKER_ORDER


@pytest.mark.parametrize(
    ("parser", "payload"),
    [
        (parse_native_cache_control, b'{"type":"default"}'),
        (parse_converse_cache_point, b'{"type":"ephemeral"}'),
        (parse_native_cache_control, b'{"type":"ephemeral","ttl":"30m"}'),
        (parse_converse_cache_point, b"{"),
    ],
)
def test_malformed_markers_raise_typed_policy_error(
    parser: Callable[[bytes], NativeCacheControl | ConverseCachePoint],
    payload: bytes,
) -> None:
    with pytest.raises(CachePolicyError) as captured_error:
        _ = parser(payload)

    assert captured_error.value.reason is CachePolicyReason.MALFORMED_MARKER


def test_model_region_profile_route_and_ttl_are_cache_key_boundaries() -> None:
    boundary = _native_boundary()
    base_request = CacheRequest(identity=_identity(), boundary=boundary, eligibility=_eligibility())
    base_key = CACHE_POLICY.key_for(base_request)
    identities = (
        replace(base_request.identity, model="other-model"),
        replace(base_request.identity, region="eu-west-1"),
        replace(base_request.identity, profile="profile-b"),
        replace(base_request.identity, route=Route.CONVERSE),
    )
    changed_requests = (
        *(replace(base_request, identity=identity) for identity in identities),
        replace(base_request, boundary=_native_boundary(ttl="1h")),
    )

    assert all(CACHE_POLICY.key_for(request) != base_key for request in changed_requests)


def test_after_marker_delta_does_not_change_cache_key() -> None:
    first = CacheRequest(
        identity=_identity(),
        boundary=_native_boundary(delta=b"first-delta"),
        eligibility=_eligibility(),
    )
    second = replace(first, boundary=_native_boundary(delta=b"second-delta"))

    assert CACHE_POLICY.key_for(first) == CACHE_POLICY.key_for(second)


def test_prefix_mutation_changes_cache_key_by_one_byte() -> None:
    first = CacheRequest(
        identity=_identity(),
        boundary=_native_boundary(prefix=b"prefix-A"),
        eligibility=_eligibility(),
    )
    second = replace(first, boundary=_native_boundary(prefix=b"prefix-B"))

    assert CACHE_POLICY.key_for(first) != CACHE_POLICY.key_for(second)
