from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar, Final, override

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from tests.bedrock_twin.errors import FieldConstraintError


class UsageRoute(StrEnum):
    INVOKE_MODEL = "invoke_model"
    CONVERSE = "converse"


class CacheTtl(StrEnum):
    FIVE_MINUTES = "5m"
    ONE_HOUR = "1h"


@dataclass(frozen=True, slots=True)
class UsageBoundaryError(Exception):
    route: UsageRoute
    reason: str

    @override
    def __str__(self) -> str:
        return f"invalid {self.route.value} usage: {self.reason}"


class _StrictUsageModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)


class UsageLedger(_StrictUsageModel):
    route: UsageRoute
    uncached_input_tokens: int = Field(ge=0)
    cache_write_5m_input_tokens: int = Field(ge=0)
    cache_write_1h_input_tokens: int = Field(ge=0)
    cache_read_input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    request_count: int = Field(ge=0)

    @property
    def total_input_tokens(self) -> int:
        return (
            self.uncached_input_tokens
            + self.cache_write_5m_input_tokens
            + self.cache_write_1h_input_tokens
            + self.cache_read_input_tokens
        )


class _NativeCacheCreation(_StrictUsageModel):
    ephemeral_5m_input_tokens: int = Field(ge=0)
    ephemeral_1h_input_tokens: int = Field(ge=0)


class _NativeUsage(_StrictUsageModel):
    input_tokens: int = Field(ge=0)
    cache_creation_input_tokens: int = Field(ge=0)
    cache_read_input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cache_creation: _NativeCacheCreation

    @model_validator(mode="after")
    def cache_creation_total_must_match_details(self) -> _NativeUsage:
        detailed_total = (
            self.cache_creation.ephemeral_5m_input_tokens
            + self.cache_creation.ephemeral_1h_input_tokens
        )
        if self.cache_creation_input_tokens != detailed_total:
            raise FieldConstraintError(
                field_name="cache_creation_input_tokens",
                reason="must equal the 5m and 1h detail sum",
            )
        return self


class _CacheDetail(_StrictUsageModel):
    input_tokens: int = Field(alias="inputTokens", ge=0)
    ttl: CacheTtl


class _ConverseUsage(_StrictUsageModel):
    input_tokens: int = Field(alias="inputTokens", ge=0)
    cache_write_input_tokens: int = Field(alias="cacheWriteInputTokens", ge=0)
    cache_read_input_tokens: int = Field(alias="cacheReadInputTokens", ge=0)
    output_tokens: int = Field(alias="outputTokens", ge=0)
    total_tokens: int = Field(alias="totalTokens", ge=0)
    cache_details: tuple[_CacheDetail, ...] = Field(alias="cacheDetails")

    @model_validator(mode="after")
    def total_must_match_all_buckets(self) -> _ConverseUsage:
        calculated_total = (
            self.input_tokens
            + self.cache_write_input_tokens
            + self.cache_read_input_tokens
            + self.output_tokens
        )
        if self.total_tokens != calculated_total:
            raise FieldConstraintError(
                field_name="totalTokens",
                reason="must equal all input buckets plus outputTokens",
            )
        detailed_total = sum(detail.input_tokens for detail in self.cache_details)
        if self.cache_write_input_tokens != detailed_total:
            raise FieldConstraintError(
                field_name="cacheWriteInputTokens",
                reason="must equal the cacheDetails token sum",
            )
        return self


_NATIVE_USAGE_ADAPTER: Final = TypeAdapter(_NativeUsage)
_CONVERSE_USAGE_ADAPTER: Final = TypeAdapter(_ConverseUsage)


def parse_invoke_usage(payload: str) -> UsageLedger:
    try:
        usage = _NATIVE_USAGE_ADAPTER.validate_json(payload)
    except ValidationError:
        raise UsageBoundaryError(
            route=UsageRoute.INVOKE_MODEL,
            reason="typed validation failed",
        ) from None
    return UsageLedger(
        route=UsageRoute.INVOKE_MODEL,
        uncached_input_tokens=usage.input_tokens,
        cache_write_5m_input_tokens=usage.cache_creation.ephemeral_5m_input_tokens,
        cache_write_1h_input_tokens=usage.cache_creation.ephemeral_1h_input_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens,
        output_tokens=usage.output_tokens,
        request_count=1,
    )


def parse_converse_usage(payload: str) -> UsageLedger:
    try:
        usage = _CONVERSE_USAGE_ADAPTER.validate_json(payload)
    except ValidationError:
        raise UsageBoundaryError(
            route=UsageRoute.CONVERSE,
            reason="typed validation failed",
        ) from None
    write_5m, write_1h = _cache_write_buckets(usage.cache_details)
    return UsageLedger(
        route=UsageRoute.CONVERSE,
        uncached_input_tokens=usage.input_tokens,
        cache_write_5m_input_tokens=write_5m,
        cache_write_1h_input_tokens=write_1h,
        cache_read_input_tokens=usage.cache_read_input_tokens,
        output_tokens=usage.output_tokens,
        request_count=1,
    )


def _cache_write_buckets(details: tuple[_CacheDetail, ...]) -> tuple[int, int]:
    totals = {CacheTtl.FIVE_MINUTES: 0, CacheTtl.ONE_HOUR: 0}
    for detail in details:
        totals[detail.ttl] += detail.input_tokens
    return totals[CacheTtl.FIVE_MINUTES], totals[CacheTtl.ONE_HOUR]


def _dump_invoke_usage(usage: UsageLedger) -> str:
    route_usage = _NativeUsage(
        input_tokens=usage.uncached_input_tokens,
        cache_creation_input_tokens=(
            usage.cache_write_5m_input_tokens + usage.cache_write_1h_input_tokens
        ),
        cache_read_input_tokens=usage.cache_read_input_tokens,
        output_tokens=usage.output_tokens,
        cache_creation=_NativeCacheCreation(
            ephemeral_5m_input_tokens=usage.cache_write_5m_input_tokens,
            ephemeral_1h_input_tokens=usage.cache_write_1h_input_tokens,
        ),
    )
    return f"{route_usage.model_dump_json(by_alias=True, indent=2)}\n"


def _dump_converse_usage(usage: UsageLedger) -> str:
    route_usage = _ConverseUsage(
        inputTokens=usage.uncached_input_tokens,
        cacheWriteInputTokens=(
            usage.cache_write_5m_input_tokens + usage.cache_write_1h_input_tokens
        ),
        cacheReadInputTokens=usage.cache_read_input_tokens,
        outputTokens=usage.output_tokens,
        totalTokens=usage.total_input_tokens + usage.output_tokens,
        cacheDetails=(
            _CacheDetail(
                inputTokens=usage.cache_write_1h_input_tokens,
                ttl=CacheTtl.ONE_HOUR,
            ),
            _CacheDetail(
                inputTokens=usage.cache_write_5m_input_tokens,
                ttl=CacheTtl.FIVE_MINUTES,
            ),
        ),
    )
    return f"{route_usage.model_dump_json(by_alias=True, indent=2)}\n"


_ROUTE_DUMPERS: Final[Mapping[UsageRoute, Callable[[UsageLedger], str]]] = {
    UsageRoute.INVOKE_MODEL: _dump_invoke_usage,
    UsageRoute.CONVERSE: _dump_converse_usage,
}


def dump_route_usage(usage: UsageLedger) -> str:
    return _ROUTE_DUMPERS[usage.route](usage)
