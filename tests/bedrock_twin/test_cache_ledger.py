from __future__ import annotations

from dataclasses import replace

import pytest

from tests.bedrock_twin.cache_ledger import (
    CacheLedger,
    CacheLedgerError,
    CacheLedgerErrorReason,
    LedgerBucket,
    LedgerReason,
)
from tests.bedrock_twin.cache_policy import (
    CACHE_POLICY,
    CACHE_POLICY_VERSION,
    CacheEligibility,
    CacheIdentity,
    CacheRequest,
    NativePromptBlock,
    PrefixBoundary,
    Route,
    extract_native_boundary,
    parse_native_cache_control,
)
from tests.bedrock_twin.clock import FrozenClock, Seconds, Timestamp


def _identity() -> CacheIdentity:
    return CacheIdentity(
        route=Route.INVOKE_MODEL,
        model="anthropic.claude-sonnet-4-6",
        region="us-east-1",
        profile="profile-a",
    )


def _boundary(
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


def _request() -> CacheRequest:
    return CacheRequest(
        identity=_identity(),
        boundary=_boundary(),
        eligibility=CacheEligibility(
            synthetic_tokens_before_marker=1200,
            cache_minimum_tokens=1024,
        ),
    )


def test_write_read_read_records_exact_transition_sequence() -> None:
    request = _request()
    clock = FrozenClock(Timestamp(100))
    ledger = CacheLedger.empty(CACHE_POLICY)

    first = ledger.record(request, clock)
    second = first.ledger.record(request, clock.advance(Seconds(10)))
    third = second.ledger.record(request, clock.advance(Seconds(20)))

    assert [event.bucket for event in third.ledger.events] == [
        LedgerBucket.WRITE,
        LedgerBucket.READ,
        LedgerBucket.READ,
    ]
    assert [event.reason for event in third.ledger.events] == [
        LedgerReason.FIRST_WRITE,
        LedgerReason.CACHE_HIT,
        LedgerReason.CACHE_HIT,
    ]
    assert third.event.expires_at == Timestamp(420)


def test_delta_hit_ignores_changes_after_the_last_marker() -> None:
    first_request = _request()
    second_request = replace(first_request, boundary=_boundary(delta=b"different-delta"))
    ledger = CacheLedger.empty(CACHE_POLICY)
    clock = FrozenClock(Timestamp(0))

    written = ledger.record(first_request, clock)
    read = written.ledger.record(second_request, clock)

    assert read.event.bucket is LedgerBucket.READ
    assert read.event.reason is LedgerReason.CACHE_HIT
    assert read.event.cache_read_tokens == 1200
    assert read.event.cache_write_tokens == 0


@pytest.mark.parametrize(("ttl", "expiry"), [("5m", 300), ("1h", 3600)])
def test_expired_five_minute_and_one_hour_entries_are_rewritten(
    ttl: str,
    expiry: int,
) -> None:
    request = replace(_request(), boundary=_boundary(ttl=ttl))
    ledger = CacheLedger.empty(CACHE_POLICY)
    clock = FrozenClock(Timestamp(0))

    written = ledger.record(request, clock)
    expired = written.ledger.record(request, clock.advance(Seconds(expiry)))

    assert expired.event.bucket is LedgerBucket.WRITE
    assert expired.event.reason is LedgerReason.EXPIRED
    assert expired.event.cache_write_tokens == 1200


def test_cache_hit_refreshes_the_expiry_window() -> None:
    request = _request()
    ledger = CacheLedger.empty(CACHE_POLICY)
    clock = FrozenClock(Timestamp(0))

    written = ledger.record(request, clock)
    read = written.ledger.record(request, clock.advance(Seconds(299)))
    refreshed = read.ledger.record(request, clock.advance(Seconds(301)))

    assert read.event.expires_at == Timestamp(599)
    assert refreshed.event.bucket is LedgerBucket.READ


def test_prefix_mutation_is_a_miss_and_writes_a_new_entry() -> None:
    first_request = _request()
    mutated_request = replace(first_request, boundary=_boundary(prefix=b"stable-prefiy"))
    ledger = CacheLedger.empty(CACHE_POLICY)
    clock = FrozenClock(Timestamp(0))

    written = ledger.record(first_request, clock)
    mutation = written.ledger.record(mutated_request, clock)

    assert mutation.event.bucket is LedgerBucket.WRITE
    assert mutation.event.reason is LedgerReason.PREFIX_MUTATION


def test_forward_marker_movement_is_a_delta_hit() -> None:
    marker = parse_native_cache_control(b'{"type":"ephemeral"}')
    first_boundary = extract_native_boundary(
        (
            NativePromptBlock(prompt_bytes=b"A", cache_control=marker),
            NativePromptBlock(prompt_bytes=b"B"),
        )
    )
    moved_boundary = extract_native_boundary(
        (
            NativePromptBlock(prompt_bytes=b"A"),
            NativePromptBlock(prompt_bytes=b"B", cache_control=marker),
        )
    )
    first_request = replace(
        _request(),
        boundary=first_boundary,
        eligibility=CacheEligibility(1000, 1),
    )
    moved_request = replace(
        first_request,
        boundary=moved_boundary,
        eligibility=CacheEligibility(1200, 1),
    )
    ledger = CacheLedger.empty(CACHE_POLICY)
    clock = FrozenClock(Timestamp(0))

    written = ledger.record(first_request, clock)
    moved = written.ledger.record(moved_request, clock)

    assert moved.event.bucket is LedgerBucket.READ
    assert moved.event.reason is LedgerReason.DELTA_HIT
    assert moved.event.cache_read_tokens == 1000
    assert moved.event.cache_write_tokens == 200


def test_backward_marker_movement_is_a_policy_miss() -> None:
    marker = parse_native_cache_control(b'{"type":"ephemeral"}')
    long_boundary = extract_native_boundary(
        (
            NativePromptBlock(prompt_bytes=b"A"),
            NativePromptBlock(prompt_bytes=b"B", cache_control=marker),
        )
    )
    short_boundary = extract_native_boundary(
        (
            NativePromptBlock(prompt_bytes=b"A", cache_control=marker),
            NativePromptBlock(prompt_bytes=b"B"),
        )
    )
    long_request = replace(_request(), boundary=long_boundary)
    short_request = replace(_request(), boundary=short_boundary)
    ledger = CacheLedger.empty(CACHE_POLICY)
    clock = FrozenClock(Timestamp(0))

    written = ledger.record(long_request, clock)
    moved = written.ledger.record(short_request, clock)

    assert moved.event.bucket is LedgerBucket.WRITE
    assert moved.event.reason is LedgerReason.MARKER_MOVED


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("model", "other-model", LedgerReason.MODEL_CHANGED),
        ("region", "eu-west-1", LedgerReason.REGION_CHANGED),
        ("profile", "profile-b", LedgerReason.PROFILE_CHANGED),
    ],
)
def test_model_region_profile_keys_miss_independently(
    field: str,
    value: str,
    reason: LedgerReason,
) -> None:
    request = _request()
    changed_identity = replace(request.identity, **{field: value})
    changed_request = replace(request, identity=changed_identity)
    ledger = CacheLedger.empty(CACHE_POLICY)
    clock = FrozenClock(Timestamp(0))

    written = ledger.record(request, clock)
    changed = written.ledger.record(changed_request, clock)

    assert changed.event.bucket is LedgerBucket.WRITE
    assert changed.event.reason is reason


def test_below_minimum_succeeds_without_cache_write() -> None:
    request = replace(
        _request(),
        eligibility=CacheEligibility(
            synthetic_tokens_before_marker=1023,
            cache_minimum_tokens=1024,
        ),
    )
    ledger = CacheLedger.empty(CACHE_POLICY)

    transition = ledger.record(request, FrozenClock(Timestamp(0)))

    assert transition.event.bucket is LedgerBucket.NO_WRITE
    assert transition.event.reason is LedgerReason.BELOW_MINIMUM
    assert transition.ledger.entries == ()


def test_serializable_ledger_reload_preserves_interrupted_state() -> None:
    request = _request()
    clock = FrozenClock(Timestamp(0))
    written = CacheLedger.empty(CACHE_POLICY).record(request, clock)

    first_payload = written.ledger.to_json()
    reloaded = CacheLedger.from_json(first_payload, CACHE_POLICY)
    second_payload = reloaded.to_json()
    resumed = reloaded.record(request, clock.advance(Seconds(1)))

    assert first_payload == second_payload
    assert "stable-prefix" not in first_payload
    assert resumed.event.bucket is LedgerBucket.READ


def test_stale_clock_after_ledger_reload_is_rejected() -> None:
    request = _request()
    written = CacheLedger.empty(CACHE_POLICY).record(request, FrozenClock(Timestamp(100)))
    reloaded = CacheLedger.from_json(written.ledger.to_json(), CACHE_POLICY)

    with pytest.raises(CacheLedgerError) as captured_error:
        _ = reloaded.record(request, FrozenClock(Timestamp(99)))

    assert captured_error.value.reason is CacheLedgerErrorReason.STALE_CLOCK


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ("{", CacheLedgerErrorReason.MALFORMED_LEDGER),
        (
            '{"policy_version":"bedrock-cache-policy/v0","entries":[],"events":[]}',
            CacheLedgerErrorReason.POLICY_VERSION_MISMATCH,
        ),
    ],
)
def test_malformed_or_stale_ledger_reload_has_typed_reason(
    payload: str,
    reason: CacheLedgerErrorReason,
) -> None:
    with pytest.raises(CacheLedgerError) as captured_error:
        _ = CacheLedger.from_json(payload, CACHE_POLICY)

    assert captured_error.value.reason is reason
    assert CACHE_POLICY_VERSION in str(CacheLedger.empty(CACHE_POLICY).policy.version)
