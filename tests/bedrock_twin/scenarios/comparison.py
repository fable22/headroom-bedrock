from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from typing import ClassVar, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from tests.bedrock_twin.usage import UsageLedger, UsageRoute

HEADROOM_VERSION: Final = "0.31.0"


class _StrictScenarioModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)


class MismatchClass(StrEnum):
    TWIN_CONTRACT_BUG = "twin_contract_bug"
    ADAPTER_BUG = "adapter_bug"
    PRODUCT_BUG = "product_bug"


class ScenarioContract(_StrictScenarioModel):
    route: UsageRoute
    expected_usage: UsageLedger


_ = ScenarioContract.model_rebuild(_types_namespace={"UsageLedger": UsageLedger})


class HeadroomMetrics(_StrictScenarioModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    source: Literal["stats", "stats-history", "outcome"]
    cost_usd: Decimal
    attempted_tokens: int = Field(default=0, ge=0)
    tokens_before: int = Field(default=0, ge=0)
    tokens_after: int = Field(default=0, ge=0)
    tokens_saved: int = Field(default=0, ge=0)


class ScenarioInputs(_StrictScenarioModel):
    expected: UsageLedger
    client: UsageLedger | None
    twin: UsageLedger | None
    headroom: HeadroomMetrics | None
    runtime_version: str = HEADROOM_VERSION
    adapter_causes: tuple[str, ...] = ()
    twin_causes: tuple[str, ...] = ()
    product_causes: tuple[str, ...] = ()


_ = ScenarioInputs.model_rebuild(_types_namespace={"UsageLedger": UsageLedger})


class ScenarioMismatch(_StrictScenarioModel):
    classification: MismatchClass
    cause: str = Field(min_length=1)


class ScenarioAssessment(_StrictScenarioModel):
    root: ScenarioMismatch | None
    supporting: tuple[ScenarioMismatch, ...]


def deduplicate_mismatches(
    candidates: tuple[tuple[MismatchClass, str], ...],
) -> tuple[ScenarioMismatch, ...]:
    seen: set[tuple[MismatchClass, str]] = set()
    unique: list[ScenarioMismatch] = []
    for classification, cause in candidates:
        candidate = (classification, cause)
        if candidate in seen:
            continue
        seen.add(candidate)
        unique.append(ScenarioMismatch(classification=classification, cause=cause))
    return tuple(unique)


def classify_assessment(inputs: ScenarioInputs) -> ScenarioAssessment:
    stale_runtime = _stale_runtime(inputs)
    adapter = _adapter_mismatches(inputs)
    twin = _twin_mismatches(inputs)
    product = _product_mismatches(inputs)
    root, supporting = _select_root(stale_runtime, adapter, twin, product)
    return ScenarioAssessment(root=root, supporting=supporting)


def classify_mismatches(inputs: ScenarioInputs) -> tuple[ScenarioMismatch, ...]:
    assessment = classify_assessment(inputs)
    if assessment.root is None:
        return assessment.supporting
    return (assessment.root, *assessment.supporting)


def _stale_runtime(inputs: ScenarioInputs) -> tuple[tuple[MismatchClass, str], ...]:
    if inputs.runtime_version == HEADROOM_VERSION:
        return ()
    return ((MismatchClass.PRODUCT_BUG, "stale_headroom_version"),)


def _adapter_mismatches(inputs: ScenarioInputs) -> tuple[tuple[MismatchClass, str], ...]:
    candidates: list[tuple[MismatchClass, str]] = [
        (MismatchClass.ADAPTER_BUG, cause) for cause in inputs.adapter_causes
    ]
    if inputs.client is None:
        candidates.append((MismatchClass.ADAPTER_BUG, "client_usage_missing"))
    elif inputs.client != inputs.expected:
        candidates.append((MismatchClass.ADAPTER_BUG, "client_usage_diverged_from_expected"))
    return tuple(candidates)


def _twin_mismatches(inputs: ScenarioInputs) -> tuple[tuple[MismatchClass, str], ...]:
    candidates: list[tuple[MismatchClass, str]] = [
        (MismatchClass.TWIN_CONTRACT_BUG, cause) for cause in inputs.twin_causes
    ]
    if inputs.twin is None:
        candidates.append((MismatchClass.TWIN_CONTRACT_BUG, "twin_usage_missing"))
    elif inputs.twin != inputs.expected:
        candidates.append((MismatchClass.TWIN_CONTRACT_BUG, "twin_usage_diverged_from_expected"))
    return tuple(candidates)


def _product_mismatches(inputs: ScenarioInputs) -> tuple[tuple[MismatchClass, str], ...]:
    candidates: list[tuple[MismatchClass, str]] = [
        (MismatchClass.PRODUCT_BUG, cause) for cause in inputs.product_causes
    ]
    if inputs.headroom is None:
        candidates.append((MismatchClass.PRODUCT_BUG, "headroom_usage_unavailable"))
        return tuple(candidates)
    expected_input = inputs.expected.total_input_tokens
    if expected_input > 0 and inputs.headroom.input_tokens == 0:
        candidates.append((MismatchClass.PRODUCT_BUG, "headroom_reported_zero_usage"))
    elif inputs.headroom.input_tokens != expected_input:
        candidates.append(
            (MismatchClass.PRODUCT_BUG, "headroom_input_usage_diverged_from_expected")
        )
    if inputs.expected.output_tokens > 0 and inputs.headroom.output_tokens == 0:
        candidates.append((MismatchClass.PRODUCT_BUG, "headroom_reported_zero_output_usage"))
    elif inputs.headroom.output_tokens != inputs.expected.output_tokens:
        candidates.append(
            (MismatchClass.PRODUCT_BUG, "headroom_output_usage_diverged_from_expected")
        )
    return tuple(candidates)


def _select_root(
    stale_runtime: tuple[tuple[MismatchClass, str], ...],
    adapter: tuple[tuple[MismatchClass, str], ...],
    twin: tuple[tuple[MismatchClass, str], ...],
    product: tuple[tuple[MismatchClass, str], ...],
) -> tuple[ScenarioMismatch | None, tuple[ScenarioMismatch, ...]]:
    ordered = (
        deduplicate_mismatches(stale_runtime),
        deduplicate_mismatches(adapter),
        deduplicate_mismatches(twin),
        deduplicate_mismatches(product),
    )
    candidates = tuple(mismatch for group in ordered for mismatch in group)
    if not candidates:
        return None, ()
    return candidates[0], deduplicate_mismatches(
        tuple((mismatch.classification, mismatch.cause) for mismatch in candidates[1:])
    )
