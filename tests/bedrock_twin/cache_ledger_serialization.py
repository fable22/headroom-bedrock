from __future__ import annotations

from enum import StrEnum, unique
from typing import ClassVar, Final, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from tests.bedrock_twin.cache_policy import ByteDigest, CacheIdentity, CacheKey, CacheTtl
from tests.bedrock_twin.clock import Timestamp
from tests.bedrock_twin.errors import FieldConstraintError


@unique
class LedgerBucket(StrEnum):
    WRITE = "write"
    READ = "read"
    NO_WRITE = "no_write"


@unique
class LedgerReason(StrEnum):
    FIRST_WRITE = "first_write"
    CACHE_HIT = "cache_hit"
    DELTA_HIT = "delta_hit"
    EXPIRED = "expired"
    PREFIX_MUTATION = "prefix_mutation"
    MARKER_MOVED = "marker_moved"
    MODEL_CHANGED = "model_changed"
    REGION_CHANGED = "region_changed"
    PROFILE_CHANGED = "profile_changed"
    BELOW_MINIMUM = "below_minimum"


class _StrictLedgerModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)


class CacheEntry(_StrictLedgerModel):
    key: CacheKey
    identity: CacheIdentity
    ttl: CacheTtl
    prefix_digest: ByteDigest
    prefix_length: int = Field(ge=0)
    full_prompt_digest: ByteDigest
    synthetic_tokens: int = Field(ge=0)
    expires_at: Timestamp


class LedgerEvent(_StrictLedgerModel):
    sequence: int = Field(gt=0)
    bucket: LedgerBucket
    reason: LedgerReason
    at: Timestamp
    expires_at: Timestamp | None
    cache_read_tokens: int = Field(ge=0)
    cache_write_tokens: int = Field(ge=0)


class LedgerDocument(_StrictLedgerModel):
    policy_version: str
    entries: tuple[CacheEntry, ...]
    events: tuple[LedgerEvent, ...]

    @model_validator(mode="after")
    def events_must_be_contiguous_and_chronological(self) -> Self:
        sequences = tuple(event.sequence for event in self.events)
        timestamps = tuple(event.at for event in self.events)
        expected_sequences = tuple(range(1, len(self.events) + 1))
        if sequences != expected_sequences or timestamps != tuple(sorted(timestamps)):
            raise FieldConstraintError(
                field_name="events",
                reason="must be contiguous and chronological",
            )
        return self


_ = LedgerDocument.model_rebuild(
    _types_namespace={
        "ByteDigest": ByteDigest,
        "CacheIdentity": CacheIdentity,
        "CacheKey": CacheKey,
        "CacheTtl": CacheTtl,
        "Timestamp": Timestamp,
    }
)
LEDGER_ADAPTER: Final[TypeAdapter[LedgerDocument]] = TypeAdapter(LedgerDocument)


def load_document(payload: str) -> LedgerDocument:
    return LEDGER_ADAPTER.validate_json(payload)


def dump_document(document: LedgerDocument) -> str:
    return f"{document.model_dump_json(indent=2)}\n"
