from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Final, Literal, override

from pydantic import BaseModel, ConfigDict, Field

SYSTEM_DEFINED: Final = "SYSTEM_DEFINED"
FIRST_PAGE_CURSOR: Final = "0"


class _StrictControlModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)


class ProfileModel(_StrictControlModel):
    model_arn: str = Field(alias="modelArn")


class InferenceProfileSummary(_StrictControlModel):
    inference_profile_id: str = Field(alias="inferenceProfileId")
    inference_profile_arn: str = Field(alias="inferenceProfileArn")
    inference_profile_name: str = Field(alias="inferenceProfileName")
    status: Literal["ACTIVE"]
    profile_type: Literal["SYSTEM_DEFINED"] = Field(alias="type")
    models: tuple[ProfileModel, ...] = Field(min_length=1)


class InferenceProfilePage(_StrictControlModel):
    inference_profile_summaries: tuple[InferenceProfileSummary, ...] = Field(
        alias="inferenceProfileSummaries"
    )
    next_token: str | None = Field(default=None, alias="nextToken")


@dataclass(frozen=True, slots=True)
class ControlPlaneError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return f"control plane rejected request: {self.reason}"


SYSTEM_PROFILE: Final = InferenceProfileSummary(
    inferenceProfileId="us.anthropic.claude-sonnet-4-6",
    inferenceProfileArn=(
        "arn:aws:bedrock:us-east-1:000000000000:inference-profile/us.anthropic.claude-sonnet-4-6"
    ),
    inferenceProfileName="US Anthropic Claude Sonnet 4.6",
    status="ACTIVE",
    type=SYSTEM_DEFINED,
    models=(
        ProfileModel(
            modelArn="arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-6"
        ),
    ),
)


def list_inference_profiles(
    profile_type: str | None,
    max_results: int | None,
    next_token: str | None,
) -> InferenceProfilePage:
    if profile_type is not None and profile_type != SYSTEM_DEFINED:
        return InferenceProfilePage(inferenceProfileSummaries=())
    if max_results is not None and max_results < 1:
        raise ControlPlaneError(reason="invalid_max_results")
    if next_token is not None and next_token != FIRST_PAGE_CURSOR:
        raise ControlPlaneError(reason="invalid_next_token")
    if next_token == FIRST_PAGE_CURSOR:
        return InferenceProfilePage(inferenceProfileSummaries=())
    return InferenceProfilePage(inferenceProfileSummaries=(SYSTEM_PROFILE,))
