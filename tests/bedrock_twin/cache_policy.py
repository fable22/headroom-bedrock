from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from hashlib import sha256
from typing import ClassVar, Final, Literal, NewType, assert_never, override

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from tests.bedrock_twin.clock import Seconds

PolicyVersion = NewType("PolicyVersion", str)
CacheKey = NewType("CacheKey", str)
ByteDigest = NewType("ByteDigest", str)
CACHE_POLICY_VERSION: Final = PolicyVersion("bedrock-cache-policy/v1")
MAX_CACHE_MARKERS: Final = 4


@unique
class Route(StrEnum):
    INVOKE_MODEL = "invoke_model"
    CONVERSE = "converse"


@unique
class CacheTtl(StrEnum):
    FIVE_MINUTES = "5m"
    ONE_HOUR = "1h"


@unique
class MarkerMovementPolicy(StrEnum):
    FORWARD_PREFIX_HIT = "forward_prefix_hit"


@unique
class CachePolicyReason(StrEnum):
    MALFORMED_MARKER = "malformed_marker"
    FIFTH_MARKER = "fifth_marker"
    MARKER_ORDER = "marker_order"
    MISSING_MARKER = "missing_marker"


@dataclass(frozen=True, slots=True)
class CachePolicyError(ValueError):
    reason: CachePolicyReason
    field_name: str

    @override
    def __str__(self) -> str:
        return f"cache policy rejected {self.field_name}: {self.reason}"


class _StrictMarker(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)


class NativeCacheControl(_StrictMarker):
    marker_type: Literal["ephemeral"] = Field(alias="type")
    ttl: CacheTtl = CacheTtl.FIVE_MINUTES


class ConverseCachePoint(_StrictMarker):
    marker_type: Literal["default"] = Field(alias="type")
    ttl: CacheTtl = CacheTtl.FIVE_MINUTES


NATIVE_MARKER_ADAPTER: Final[TypeAdapter[NativeCacheControl]] = TypeAdapter(NativeCacheControl)
CONVERSE_MARKER_ADAPTER: Final[TypeAdapter[ConverseCachePoint]] = TypeAdapter(ConverseCachePoint)


@dataclass(frozen=True, slots=True)
class NativePromptBlock:
    prompt_bytes: bytes
    cache_control: NativeCacheControl | None = None


@dataclass(frozen=True, slots=True)
class ConverseContentBlock:
    prompt_bytes: bytes


@dataclass(frozen=True, slots=True)
class ConverseCachePointBlock:
    cache_point: ConverseCachePoint


type ConversePromptBlock = ConverseContentBlock | ConverseCachePointBlock


@dataclass(frozen=True, slots=True)
class PrefixBoundary:
    prefix_bytes: bytes
    full_prompt_bytes: bytes
    marker_count: int
    marker_ordinal: int
    ttl: CacheTtl


@dataclass(frozen=True, slots=True)
class CacheIdentity:
    route: Route
    model: str
    region: str
    profile: str


@dataclass(frozen=True, slots=True)
class CacheEligibility:
    synthetic_tokens_before_marker: int
    cache_minimum_tokens: int


@dataclass(frozen=True, slots=True)
class CacheRequest:
    identity: CacheIdentity
    boundary: PrefixBoundary
    eligibility: CacheEligibility


@dataclass(frozen=True, slots=True)
class CachePolicy:
    version: PolicyVersion
    marker_movement: MarkerMovementPolicy

    def key_for(self, request: CacheRequest) -> CacheKey:
        hasher = sha256()
        values = (
            str(self.version),
            request.identity.route.value,
            request.identity.model,
            request.identity.region,
            request.identity.profile,
            request.boundary.ttl.value,
        )
        for value in values:
            encoded = value.encode()
            hasher.update(len(encoded).to_bytes(8, "big"))
            hasher.update(encoded)
        hasher.update(len(request.boundary.prefix_bytes).to_bytes(8, "big"))
        hasher.update(request.boundary.prefix_bytes)
        return CacheKey(hasher.hexdigest())


CACHE_POLICY: Final = CachePolicy(
    version=CACHE_POLICY_VERSION,
    marker_movement=MarkerMovementPolicy.FORWARD_PREFIX_HIT,
)


def parse_native_cache_control(payload: bytes) -> NativeCacheControl:
    try:
        return NATIVE_MARKER_ADAPTER.validate_json(payload)
    except ValidationError:
        raise CachePolicyError(
            reason=CachePolicyReason.MALFORMED_MARKER,
            field_name="cache_control",
        ) from None


def parse_converse_cache_point(payload: bytes) -> ConverseCachePoint:
    try:
        return CONVERSE_MARKER_ADAPTER.validate_json(payload)
    except ValidationError:
        raise CachePolicyError(
            reason=CachePolicyReason.MALFORMED_MARKER,
            field_name="cachePoint",
        ) from None


def extract_native_boundary(blocks: tuple[NativePromptBlock, ...]) -> PrefixBoundary:
    prompt_parts: list[bytes] = []
    markers: list[tuple[int, CacheTtl]] = []
    for block in blocks:
        prompt_parts.append(block.prompt_bytes)
        if block.cache_control is not None:
            markers.append((len(prompt_parts), block.cache_control.ttl))
    return _build_boundary(tuple(prompt_parts), tuple(markers))


def extract_converse_boundary(blocks: tuple[ConversePromptBlock, ...]) -> PrefixBoundary:
    prompt_parts: list[bytes] = []
    markers: list[tuple[int, CacheTtl]] = []
    for block in blocks:
        match block:
            case ConverseContentBlock(prompt_bytes=prompt_bytes):
                prompt_parts.append(prompt_bytes)
            case ConverseCachePointBlock(cache_point=cache_point):
                markers.append((len(prompt_parts), cache_point.ttl))
            case _:
                assert_never(block)
    return _build_boundary(tuple(prompt_parts), tuple(markers))


def _build_boundary(
    prompt_parts: tuple[bytes, ...],
    markers: tuple[tuple[int, CacheTtl], ...],
) -> PrefixBoundary:
    if not markers:
        raise CachePolicyError(
            reason=CachePolicyReason.MISSING_MARKER,
            field_name="prompt",
        )
    if len(markers) > MAX_CACHE_MARKERS:
        raise CachePolicyError(
            reason=CachePolicyReason.FIFTH_MARKER,
            field_name="prompt",
        )
    _validate_marker_order(tuple(ttl for _, ttl in markers))
    marker_ordinal, ttl = markers[-1]
    return PrefixBoundary(
        prefix_bytes=b"".join(prompt_parts[:marker_ordinal]),
        full_prompt_bytes=b"".join(prompt_parts),
        marker_count=len(markers),
        marker_ordinal=marker_ordinal,
        ttl=ttl,
    )


def _validate_marker_order(ttls: tuple[CacheTtl, ...]) -> None:
    saw_five_minutes = False
    for ttl in ttls:
        match ttl:
            case CacheTtl.FIVE_MINUTES:
                saw_five_minutes = True
            case CacheTtl.ONE_HOUR:
                if saw_five_minutes:
                    raise CachePolicyError(
                        reason=CachePolicyReason.MARKER_ORDER,
                        field_name="ttl",
                    )
            case _:
                assert_never(ttl)


def ttl_seconds(ttl: CacheTtl) -> Seconds:
    match ttl:
        case CacheTtl.FIVE_MINUTES:
            return Seconds(300)
        case CacheTtl.ONE_HOUR:
            return Seconds(3600)
        case _:
            assert_never(ttl)


def digest_bytes(payload: bytes) -> ByteDigest:
    return ByteDigest(sha256(payload).hexdigest())
