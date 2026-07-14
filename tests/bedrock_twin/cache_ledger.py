from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import Final, override

from pydantic import ValidationError

from tests.bedrock_twin.cache_ledger_serialization import (
    CacheEntry,
    LedgerBucket,
    LedgerDocument,
    LedgerEvent,
    LedgerReason,
    dump_document,
    load_document,
)
from tests.bedrock_twin.cache_policy import (
    ByteDigest,
    CacheKey,
    CachePolicy,
    CacheRequest,
    digest_bytes,
    ttl_seconds,
)
from tests.bedrock_twin.clock import FrozenClock, Timestamp

__all__: Final = (
    "CacheLedger",
    "CacheLedgerError",
    "CacheLedgerErrorReason",
    "LedgerBucket",
    "LedgerReason",
)


@unique
class CacheLedgerErrorReason(StrEnum):
    STALE_CLOCK = "stale_clock"
    MALFORMED_LEDGER = "malformed_ledger"
    POLICY_VERSION_MISMATCH = "policy_version_mismatch"


@dataclass(frozen=True, slots=True)
class CacheLedgerError(ValueError):
    reason: CacheLedgerErrorReason

    @override
    def __str__(self) -> str:
        return f"cache ledger rejected state: {self.reason}"


@dataclass(frozen=True, slots=True)
class LedgerTransition:
    ledger: CacheLedger
    event: LedgerEvent


@dataclass(frozen=True, slots=True)
class CacheLedger:
    policy: CachePolicy
    entries: tuple[CacheEntry, ...]
    events: tuple[LedgerEvent, ...]

    @classmethod
    def empty(cls, policy: CachePolicy) -> CacheLedger:
        return cls(policy=policy, entries=(), events=())

    @classmethod
    def from_json(cls, payload: str, policy: CachePolicy) -> CacheLedger:
        try:
            document = load_document(payload)
        except ValidationError:
            raise CacheLedgerError(reason=CacheLedgerErrorReason.MALFORMED_LEDGER) from None
        if document.policy_version != policy.version:
            raise CacheLedgerError(
                reason=CacheLedgerErrorReason.POLICY_VERSION_MISMATCH,
            )
        return cls(policy=policy, entries=document.entries, events=document.events)

    def to_json(self) -> str:
        document = LedgerDocument(
            policy_version=str(self.policy.version),
            entries=self.entries,
            events=self.events,
        )
        return dump_document(document)

    def record(self, request: CacheRequest, clock: FrozenClock) -> LedgerTransition:
        now = clock.now()
        if self.events and now < self.events[-1].at:
            raise CacheLedgerError(reason=CacheLedgerErrorReason.STALE_CLOCK)
        if (
            request.eligibility.synthetic_tokens_before_marker
            < request.eligibility.cache_minimum_tokens
        ):
            return self._without_write(now)

        key = self.policy.key_for(request)
        exact_entry = next((entry for entry in self.entries if entry.key == key), None)
        if exact_entry is not None:
            if now >= exact_entry.expires_at:
                return self._write(request, now, key, LedgerReason.EXPIRED)
            return self._read(request, now, exact_entry, LedgerReason.CACHE_HIT)

        prefix_entry = self._longest_prefix_entry(request)
        if prefix_entry is not None:
            if now >= prefix_entry.expires_at:
                return self._write(request, now, key, LedgerReason.EXPIRED)
            return self._read(request, now, prefix_entry, LedgerReason.DELTA_HIT)
        return self._write(request, now, key, self._miss_reason(request))

    def _without_write(self, now: Timestamp) -> LedgerTransition:
        event = LedgerEvent(
            sequence=len(self.events) + 1,
            bucket=LedgerBucket.NO_WRITE,
            reason=LedgerReason.BELOW_MINIMUM,
            at=now,
            expires_at=None,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )
        return LedgerTransition(
            ledger=CacheLedger(self.policy, self.entries, (*self.events, event)),
            event=event,
        )

    def _write(
        self,
        request: CacheRequest,
        now: Timestamp,
        key: CacheKey,
        reason: LedgerReason,
    ) -> LedgerTransition:
        expires_at = Timestamp(now + ttl_seconds(request.boundary.ttl))
        entry = _entry_from_request(request, key, expires_at)
        event = LedgerEvent(
            sequence=len(self.events) + 1,
            bucket=LedgerBucket.WRITE,
            reason=reason,
            at=now,
            expires_at=expires_at,
            cache_read_tokens=0,
            cache_write_tokens=request.eligibility.synthetic_tokens_before_marker,
        )
        entries = _upsert_entry(self.entries, entry)
        return LedgerTransition(
            ledger=CacheLedger(self.policy, entries, (*self.events, event)),
            event=event,
        )

    def _read(
        self,
        request: CacheRequest,
        now: Timestamp,
        matched_entry: CacheEntry,
        reason: LedgerReason,
    ) -> LedgerTransition:
        expires_at = Timestamp(now + ttl_seconds(request.boundary.ttl))
        key = self.policy.key_for(request)
        candidate_entry = _entry_from_request(request, key, expires_at)
        refreshed_entry = matched_entry.model_copy(update={"expires_at": expires_at})
        entries = _upsert_entry(_upsert_entry(self.entries, refreshed_entry), candidate_entry)
        read_tokens = matched_entry.synthetic_tokens
        write_tokens = request.eligibility.synthetic_tokens_before_marker - read_tokens
        event = LedgerEvent(
            sequence=len(self.events) + 1,
            bucket=LedgerBucket.READ,
            reason=reason,
            at=now,
            expires_at=expires_at,
            cache_read_tokens=read_tokens,
            cache_write_tokens=write_tokens,
        )
        return LedgerTransition(
            ledger=CacheLedger(self.policy, entries, (*self.events, event)),
            event=event,
        )

    def _longest_prefix_entry(self, request: CacheRequest) -> CacheEntry | None:
        candidates = tuple(
            entry
            for entry in self.entries
            if _same_scope(entry, request)
            and entry.prefix_length < len(request.boundary.prefix_bytes)
            and digest_bytes(request.boundary.prefix_bytes[: entry.prefix_length])
            == entry.prefix_digest
        )
        return max(candidates, key=lambda entry: entry.prefix_length, default=None)

    def _miss_reason(self, request: CacheRequest) -> LedgerReason:
        prefix_digest = digest_bytes(request.boundary.prefix_bytes)
        full_digest = digest_bytes(request.boundary.full_prompt_bytes)
        for entry in reversed(self.entries):
            reason = _entry_miss_reason(entry, request, prefix_digest, full_digest)
            if reason is not None:
                return reason
        return LedgerReason.FIRST_WRITE


def _entry_from_request(
    request: CacheRequest,
    key: CacheKey,
    expires_at: Timestamp,
) -> CacheEntry:
    return CacheEntry(
        key=key,
        identity=request.identity,
        ttl=request.boundary.ttl,
        prefix_digest=digest_bytes(request.boundary.prefix_bytes),
        prefix_length=len(request.boundary.prefix_bytes),
        full_prompt_digest=digest_bytes(request.boundary.full_prompt_bytes),
        synthetic_tokens=request.eligibility.synthetic_tokens_before_marker,
        expires_at=expires_at,
    )


def _upsert_entry(entries: tuple[CacheEntry, ...], candidate: CacheEntry) -> tuple[CacheEntry, ...]:
    return (*tuple(entry for entry in entries if entry.key != candidate.key), candidate)


def _same_scope(entry: CacheEntry, request: CacheRequest) -> bool:
    return entry.identity == request.identity and entry.ttl is request.boundary.ttl


def _same_prefix(
    entry: CacheEntry,
    request: CacheRequest,
    prefix_digest: ByteDigest,
) -> bool:
    return entry.prefix_digest == prefix_digest and entry.prefix_length == len(
        request.boundary.prefix_bytes
    )


def _entry_miss_reason(
    entry: CacheEntry,
    request: CacheRequest,
    prefix_digest: ByteDigest,
    full_digest: ByteDigest,
) -> LedgerReason | None:
    if entry.identity == request.identity and entry.ttl is request.boundary.ttl:
        return (
            LedgerReason.MARKER_MOVED
            if entry.full_prompt_digest == full_digest
            else LedgerReason.PREFIX_MUTATION
        )
    if not _same_prefix(entry, request, prefix_digest):
        return None
    identity = request.identity
    differences = (
        (entry.identity.model != identity.model, LedgerReason.MODEL_CHANGED),
        (entry.identity.region != identity.region, LedgerReason.REGION_CHANGED),
        (entry.identity.profile != identity.profile, LedgerReason.PROFILE_CHANGED),
    )
    return next((reason for changed, reason in differences if changed), None)
