from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import ClassVar, Final, Literal, override

from pydantic import BaseModel, ConfigDict

from tests.bedrock_twin.pricing import ModelPrice, PricingSnapshot, resolve_price
from tests.bedrock_twin.usage import UsageLedger

COST_FORMULA_VERSION: Final = "bedrock-cost/v1"


@dataclass(frozen=True, slots=True)
class CostInputError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return f"invalid cost comparison: {self.reason}"


class _StrictCostModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)


class CostOracleInput(_StrictCostModel):
    raw_usage: UsageLedger
    compressed_usage: UsageLedger


_ = CostOracleInput.model_rebuild(_types_namespace={"UsageLedger": UsageLedger})


class CostResult(_StrictCostModel):
    formula_version: Literal["bedrock-cost/v1"]
    model: str
    region: str
    currency: Literal["USD"]
    raw_provider_bill: Decimal
    compressed_provider_bill: Decimal
    provider_native_cache_discount: Decimal
    headroom_compression_savings: Decimal
    headroom_attributable_cache_effect: Decimal
    billed_token_equivalent: Decimal


@dataclass(frozen=True, slots=True)
class CostOracle:
    price: ModelPrice
    money_quantum: Decimal
    billed_token_quantum: Decimal

    @classmethod
    def from_snapshot(cls, snapshot: PricingSnapshot, *, model: str, region: str) -> CostOracle:
        return cls(
            price=resolve_price(snapshot, model=model, region=region),
            money_quantum=Decimal(snapshot.money_quantum),
            billed_token_quantum=Decimal(snapshot.billed_token_quantum),
        )

    def compare(self, inputs: CostOracleInput) -> CostResult:
        raw = inputs.raw_usage
        compressed = inputs.compressed_usage
        if raw.route != compressed.route:
            raise CostInputError(reason="raw and compressed routes must match")
        if raw.output_tokens != compressed.output_tokens:
            raise CostInputError(reason="raw and compressed output tokens must match")
        if raw.request_count != compressed.request_count:
            raise CostInputError(reason="raw and compressed request counts must match")
        if compressed.total_input_tokens > raw.total_input_tokens:
            raise CostInputError(reason="compressed input cannot exceed raw input")

        raw_bill = self._bill(raw)
        compressed_bill = self._bill(compressed)
        compressed_cache_discount = self._cache_discount(compressed)
        compression_savings = self._money(
            self._token_cost(
                raw.total_input_tokens - compressed.total_input_tokens,
                self.price.uncached_input_per_1k,
            )
        )
        attributable_cache_effect = self._money(
            compressed_cache_discount - self._cache_discount(raw)
        )
        billed_token_equivalent = (
            compressed_bill / (Decimal(self.price.uncached_input_per_1k) / Decimal(1000))
        ).quantize(self.billed_token_quantum, rounding=ROUND_HALF_UP)
        return CostResult(
            formula_version=COST_FORMULA_VERSION,
            model=self.price.model,
            region=self.price.region,
            currency="USD",
            raw_provider_bill=raw_bill,
            compressed_provider_bill=compressed_bill,
            provider_native_cache_discount=compressed_cache_discount,
            headroom_compression_savings=compression_savings,
            headroom_attributable_cache_effect=attributable_cache_effect,
            billed_token_equivalent=billed_token_equivalent,
        )

    def _bill(self, usage: UsageLedger) -> Decimal:
        bill = sum(
            (
                self._token_cost(
                    usage.uncached_input_tokens,
                    self.price.uncached_input_per_1k,
                ),
                self._token_cost(
                    usage.cache_write_5m_input_tokens,
                    self.price.cache_write_5m_per_1k,
                ),
                self._token_cost(
                    usage.cache_write_1h_input_tokens,
                    self._one_hour_rate(usage.cache_write_1h_input_tokens),
                ),
                self._token_cost(
                    usage.cache_read_input_tokens,
                    self.price.cache_read_per_1k,
                ),
                self._token_cost(usage.output_tokens, self.price.output_per_1k),
                Decimal(usage.request_count) * Decimal(self.price.request_price),
            ),
            Decimal(0),
        )
        return self._money(bill)

    def _cache_discount(self, usage: UsageLedger) -> Decimal:
        no_cache_bill = self._money(
            self._token_cost(usage.total_input_tokens, self.price.uncached_input_per_1k)
            + self._token_cost(usage.output_tokens, self.price.output_per_1k)
            + Decimal(usage.request_count) * Decimal(self.price.request_price)
        )
        return self._money(no_cache_bill - self._bill(usage))

    @staticmethod
    def _token_cost(tokens: int, rate_per_1k: str) -> Decimal:
        return Decimal(tokens) * Decimal(rate_per_1k) / Decimal(1000)

    def _one_hour_rate(self, tokens: int) -> str:
        rate = self.price.cache_write_1h_per_1k
        if rate is None and tokens > 0:
            raise CostInputError(reason="model does not support one-hour cache writes")
        return "0.000000" if rate is None else rate

    def _money(self, amount: Decimal) -> Decimal:
        return amount.quantize(self.money_quantum, rounding=ROUND_HALF_UP)


def dump_cost_result(result: CostResult) -> str:
    return f"{result.model_dump_json(indent=2)}\n"
