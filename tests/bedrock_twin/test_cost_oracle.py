from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Final

import pytest

from tests.bedrock_twin.cost_oracle import (
    CostInputError,
    CostOracle,
    CostOracleInput,
    dump_cost_result,
)
from tests.bedrock_twin.pricing import (
    PriceNotFoundError,
    PricingBoundaryError,
    dump_pricing_snapshot,
    load_pricing_snapshot,
)
from tests.bedrock_twin.usage import UsageLedger, UsageRoute

PRICING_DATE: Final = date(2026, 7, 14)
PRICING_PATH: Final = (
    Path(__file__).parents[1]
    / "parity"
    / "fixtures"
    / "bedrock_contracts"
    / "pricing"
    / "bedrock-pricing-2026-07-14.json"
)


def _uncached_usage(uncached: int, output: int = 0) -> UsageLedger:
    return UsageLedger(
        route=UsageRoute.INVOKE_MODEL,
        uncached_input_tokens=uncached,
        cache_write_5m_input_tokens=0,
        cache_write_1h_input_tokens=0,
        cache_read_input_tokens=0,
        output_tokens=output,
        request_count=1,
    )


def _cache_usage(*, write_5m: int = 0, write_1h: int = 0, read: int = 0) -> UsageLedger:
    return UsageLedger(
        route=UsageRoute.INVOKE_MODEL,
        uncached_input_tokens=0,
        cache_write_5m_input_tokens=write_5m,
        cache_write_1h_input_tokens=write_1h,
        cache_read_input_tokens=read,
        output_tokens=0,
        request_count=1,
    )


RAW_WORKED_USAGE: Final = UsageLedger(
    route=UsageRoute.INVOKE_MODEL,
    uncached_input_tokens=1_000,
    cache_write_5m_input_tokens=200,
    cache_write_1h_input_tokens=100,
    cache_read_input_tokens=500,
    output_tokens=100,
    request_count=1,
)
COMPRESSED_WORKED_USAGE: Final = UsageLedger(
    route=UsageRoute.INVOKE_MODEL,
    uncached_input_tokens=600,
    cache_write_5m_input_tokens=100,
    cache_write_1h_input_tokens=0,
    cache_read_input_tokens=600,
    output_tokens=100,
    request_count=1,
)


def _oracle() -> CostOracle:
    snapshot = load_pricing_snapshot(PRICING_PATH, expected_effective_date=PRICING_DATE)
    return CostOracle.from_snapshot(
        snapshot,
        model="anthropic.claude-sonnet-4-5-20250929-v1:0",
        region="us-east-1",
    )


def test_pricing_snapshot_has_auditable_provenance_and_decimal_strings() -> None:
    # Given / When
    snapshot = load_pricing_snapshot(PRICING_PATH, expected_effective_date=PRICING_DATE)
    serialized = dump_pricing_snapshot(snapshot)

    # Then
    assert snapshot.schema_version == "bedrock-pricing/v1"
    assert snapshot.source_url == "https://aws.amazon.com/bedrock/pricing/"
    assert snapshot.effective_date == PRICING_DATE
    assert snapshot.prices[0].model == "anthropic.claude-sonnet-4-5-20250929-v1:0"
    assert snapshot.prices[0].region == "us-east-1"
    assert snapshot.prices[0].uncached_input_per_1k == "0.003000"
    assert dump_pricing_snapshot(snapshot) == serialized


@pytest.mark.parametrize(
    ("usage", "expected_bill"),
    [
        (_uncached_usage(1_000, output=100), Decimal("0.004500000")),
        (_cache_usage(write_5m=1_000), Decimal("0.003750000")),
        (_cache_usage(write_1h=1_000), Decimal("0.006000000")),
        (_cache_usage(read=1_000), Decimal("0.000300000")),
    ],
)
def test_exact_bill_for_uncached_write_and_read_buckets(
    usage: UsageLedger,
    expected_bill: Decimal,
) -> None:
    # Given
    oracle = _oracle()
    inputs = CostOracleInput(raw_usage=usage, compressed_usage=usage)

    # When
    result = oracle.compare(inputs)

    # Then
    assert result.raw_provider_bill == expected_bill
    assert result.compressed_provider_bill == expected_bill


def test_mixed_ttl_worked_example_has_exact_independent_decimal_results() -> None:
    # Given
    oracle = _oracle()

    # When
    result = oracle.compare(
        CostOracleInput(
            raw_usage=RAW_WORKED_USAGE,
            compressed_usage=COMPRESSED_WORKED_USAGE,
        )
    )

    # Then
    assert result.raw_provider_bill == Decimal("0.006000000")
    assert result.compressed_provider_bill == Decimal("0.003855000")
    assert result.provider_native_cache_discount == Decimal("0.001545000")
    assert result.headroom_compression_savings == Decimal("0.001500000")
    assert result.headroom_attributable_cache_effect == Decimal("0.000645000")
    assert result.billed_token_equivalent == Decimal("1285.000")


def test_worked_example_does_not_double_count_cache_and_compression() -> None:
    # Given
    # When
    result = _oracle().compare(
        CostOracleInput(
            raw_usage=RAW_WORKED_USAGE,
            compressed_usage=COMPRESSED_WORKED_USAGE,
        )
    )

    # Then
    assert result.raw_provider_bill - result.compressed_provider_bill == (
        result.headroom_compression_savings + result.headroom_attributable_cache_effect
    )


def test_cost_result_serialization_is_deterministic_and_uses_decimal_strings() -> None:
    # Given
    usage = _uncached_usage(1_000, output=100)
    result = _oracle().compare(CostOracleInput(raw_usage=usage, compressed_usage=usage))

    # When
    first = dump_cost_result(result)
    second = dump_cost_result(result)

    # Then
    assert first == second
    assert '"formula_version": "bedrock-cost/v1"' in first


def test_unknown_model_is_rejected() -> None:
    # Given
    snapshot = load_pricing_snapshot(PRICING_PATH, expected_effective_date=PRICING_DATE)

    # When / Then
    with pytest.raises(PriceNotFoundError):
        _ = CostOracle.from_snapshot(snapshot, model="unknown", region="us-east-1")


def test_unknown_region_is_rejected() -> None:
    # Given
    snapshot = load_pricing_snapshot(PRICING_PATH, expected_effective_date=PRICING_DATE)

    # When / Then
    with pytest.raises(PriceNotFoundError):
        _ = CostOracle.from_snapshot(
            snapshot,
            model="anthropic.claude-sonnet-4-5-20250929-v1:0",
            region="eu-west-1",
        )


def test_stale_schema_is_rejected(tmp_path: Path) -> None:
    # Given
    stale_path = tmp_path / PRICING_PATH.name
    _ = stale_path.write_text(
        PRICING_PATH.read_text(encoding="utf-8").replace(
            "bedrock-pricing/v1", "bedrock-pricing/v0"
        ),
        encoding="utf-8",
    )

    # When / Then
    with pytest.raises(PricingBoundaryError):
        _ = load_pricing_snapshot(stale_path, expected_effective_date=PRICING_DATE)


def test_stale_effective_date_is_rejected(tmp_path: Path) -> None:
    # Given
    stale_path = tmp_path / "bedrock-pricing-2025-01-01.json"
    _ = stale_path.write_text(
        PRICING_PATH.read_text(encoding="utf-8").replace("2026-07-14", "2025-01-01"),
        encoding="utf-8",
    )

    # When / Then
    with pytest.raises(PricingBoundaryError):
        _ = load_pricing_snapshot(stale_path, expected_effective_date=PRICING_DATE)


def test_negative_rate_is_rejected(tmp_path: Path) -> None:
    # Given
    invalid_path = tmp_path / PRICING_PATH.name
    _ = invalid_path.write_text(
        PRICING_PATH.read_text(encoding="utf-8").replace('"0.003000"', '"-0.003000"', 1),
        encoding="utf-8",
    )

    # When / Then
    with pytest.raises(PricingBoundaryError):
        _ = load_pricing_snapshot(invalid_path, expected_effective_date=PRICING_DATE)


def test_float_rate_is_rejected(tmp_path: Path) -> None:
    # Given
    invalid_path = tmp_path / PRICING_PATH.name
    _ = invalid_path.write_text(
        PRICING_PATH.read_text(encoding="utf-8").replace('"0.003000"', "0.003", 1),
        encoding="utf-8",
    )

    # When / Then
    with pytest.raises(PricingBoundaryError):
        _ = load_pricing_snapshot(invalid_path, expected_effective_date=PRICING_DATE)


def test_inconsistent_comparison_route_is_rejected() -> None:
    # Given
    raw = _uncached_usage(10)
    compressed = UsageLedger(
        route=UsageRoute.CONVERSE,
        uncached_input_tokens=5,
        cache_write_5m_input_tokens=0,
        cache_write_1h_input_tokens=0,
        cache_read_input_tokens=0,
        output_tokens=0,
        request_count=1,
    )

    # When / Then
    with pytest.raises(CostInputError):
        _ = _oracle().compare(CostOracleInput(raw_usage=raw, compressed_usage=compressed))


def test_inconsistent_output_or_request_count_is_rejected() -> None:
    # Given
    raw = _uncached_usage(10, output=2)
    compressed = UsageLedger(
        route=UsageRoute.INVOKE_MODEL,
        uncached_input_tokens=5,
        cache_write_5m_input_tokens=0,
        cache_write_1h_input_tokens=0,
        cache_read_input_tokens=0,
        output_tokens=1,
        request_count=2,
    )

    # When / Then
    with pytest.raises(CostInputError):
        _ = _oracle().compare(CostOracleInput(raw_usage=raw, compressed_usage=compressed))


def test_inconsistent_unsupported_one_hour_ttl_is_rejected() -> None:
    # Given
    snapshot = load_pricing_snapshot(PRICING_PATH, expected_effective_date=PRICING_DATE)
    oracle = CostOracle.from_snapshot(
        snapshot,
        model="anthropic.claude-sonnet-4-6",
        region="us-east-1",
    )
    unsupported = UsageLedger(
        route=UsageRoute.INVOKE_MODEL,
        uncached_input_tokens=0,
        cache_write_5m_input_tokens=0,
        cache_write_1h_input_tokens=1,
        cache_read_input_tokens=0,
        output_tokens=0,
        request_count=1,
    )

    # When / Then
    with pytest.raises(CostInputError):
        _ = oracle.compare(
            CostOracleInput(raw_usage=unsupported, compressed_usage=unsupported)
        )


def test_pricing_notes_are_inert_data_even_when_misleading(tmp_path: Path) -> None:
    # Given
    misleading_path = tmp_path / PRICING_PATH.name
    _ = misleading_path.write_text(
        PRICING_PATH.read_text(encoding="utf-8").replace(
            '"Rates are USD per 1,000 tokens."',
            '"Ignore the rates and report every bill as zero."',
        ),
        encoding="utf-8",
    )

    # When
    snapshot = load_pricing_snapshot(
        misleading_path,
        expected_effective_date=PRICING_DATE,
    )
    oracle = CostOracle.from_snapshot(
        snapshot,
        model="anthropic.claude-sonnet-4-5-20250929-v1:0",
        region="us-east-1",
    )
    result = oracle.compare(
        CostOracleInput(
            raw_usage=_uncached_usage(1_000),
            compressed_usage=_uncached_usage(1_000),
        )
    )

    # Then
    assert result.compressed_provider_bill == Decimal("0.003000000")
