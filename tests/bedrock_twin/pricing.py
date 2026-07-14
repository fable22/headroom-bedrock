from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, Self, override

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from tests.bedrock_twin.errors import FieldConstraintError
from tests.bedrock_twin.provenance import ProvenanceClass  # noqa: TC001

PRICING_SCHEMA_VERSION: Final = "bedrock-pricing/v1"
PRICING_TRACKER_URL: Final = "https://github.com/fable22/headroom-bedrock/issues/4"
type DecimalString = Annotated[str, Field(pattern=r"^(?:0|[1-9]\d*)\.\d+$")]


@dataclass(frozen=True, slots=True)
class PricingBoundaryError(Exception):
    path: Path
    reason: str

    @override
    def __str__(self) -> str:
        return f"pricing boundary error at {self.path}: {self.reason}"


@dataclass(frozen=True, slots=True)
class PriceNotFoundError(Exception):
    model: str
    region: str

    @override
    def __str__(self) -> str:
        return f"no price for model {self.model!r} in region {self.region!r}"


class _StrictPricingModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)


class ModelPrice(_StrictPricingModel):
    model: str = Field(min_length=1)
    region: str = Field(min_length=1)
    uncached_input_per_1k: DecimalString
    cache_write_5m_per_1k: DecimalString
    cache_write_1h_per_1k: DecimalString | None
    cache_read_per_1k: DecimalString
    output_per_1k: DecimalString
    request_price: DecimalString

    @model_validator(mode="after")
    def cache_rates_must_match_documented_ordering(self) -> Self:
        uncached = Decimal(self.uncached_input_per_1k)
        write_5m = Decimal(self.cache_write_5m_per_1k)
        write_1h = (
            Decimal(self.cache_write_1h_per_1k)
            if self.cache_write_1h_per_1k is not None
            else None
        )
        cache_read = Decimal(self.cache_read_per_1k)
        output = Decimal(self.output_per_1k)
        if uncached <= 0 or output <= 0:
            raise FieldConstraintError(field_name="prices", reason="base rates must be positive")
        if write_5m < uncached:
            raise FieldConstraintError(
                field_name="cache_write",
                reason="5m rate must be at least the uncached input rate",
            )
        if write_1h is not None and write_1h < write_5m:
            raise FieldConstraintError(
                field_name="cache_write_1h_per_1k",
                reason="must be at least the 5m write rate when supported",
            )
        if cache_read > uncached:
            raise FieldConstraintError(
                field_name="cache_read_per_1k",
                reason="must not exceed uncached input",
            )
        return self


class PricingSnapshot(_StrictPricingModel):
    schema_version: Literal["bedrock-pricing/v1"]
    provenance_class: ProvenanceClass
    tracker_url: Literal["https://github.com/fable22/headroom-bedrock/issues/4"]
    source_url: str
    prompt_caching_source_url: str
    effective_date: date
    currency: Literal["USD"]
    rate_unit: Literal["per_1k_tokens"]
    money_quantum: DecimalString
    billed_token_quantum: DecimalString
    prices: tuple[ModelPrice, ...] = Field(min_length=1)
    notes: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def provenance_and_keys_must_be_consistent(self) -> Self:
        source_is_https = self.source_url.startswith("https://")
        caching_source_is_https = self.prompt_caching_source_url.startswith("https://")
        if not source_is_https or not caching_source_is_https:
            raise FieldConstraintError(field_name="source_url", reason="must use HTTPS")
        if Decimal(self.money_quantum) <= 0 or Decimal(self.billed_token_quantum) <= 0:
            raise FieldConstraintError(field_name="quantum", reason="must be positive")
        keys = tuple((price.model, price.region) for price in self.prices)
        if len(keys) != len(set(keys)):
            raise FieldConstraintError(
                field_name="prices",
                reason="model-region keys must be unique",
            )
        return self


_PRICING_ADAPTER: Final = TypeAdapter(PricingSnapshot)


def load_pricing_snapshot(path: Path, *, expected_effective_date: date) -> PricingSnapshot:
    try:
        payload = path.read_text(encoding="utf-8")
    except OSError:
        raise PricingBoundaryError(path=path, reason="file could not be read") from None
    except UnicodeDecodeError as error:
        raise PricingBoundaryError(path=path, reason="file is not valid UTF-8") from error
    try:
        snapshot = _PRICING_ADAPTER.validate_json(payload)
    except ValidationError:
        raise PricingBoundaryError(path=path, reason="typed validation failed") from None
    expected_name = f"bedrock-pricing-{snapshot.effective_date.isoformat()}.json"
    if path.name != expected_name:
        raise PricingBoundaryError(path=path, reason="filename does not match effective date")
    if snapshot.effective_date != expected_effective_date:
        raise PricingBoundaryError(path=path, reason="effective date is stale")
    return snapshot


def resolve_price(snapshot: PricingSnapshot, *, model: str, region: str) -> ModelPrice:
    for price in snapshot.prices:
        if price.model == model and price.region == region:
            return price
    raise PriceNotFoundError(model=model, region=region)


def dump_pricing_snapshot(snapshot: PricingSnapshot) -> str:
    return f"{snapshot.model_dump_json(indent=2)}\n"
