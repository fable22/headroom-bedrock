from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, NewType, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from tests.bedrock_twin.errors import FieldConstraintError
from tests.bedrock_twin.provenance import (
    ProvenanceClass,
    RedactedHeader,
    RedactionReceipt,
    validate_redaction,
)

SCHEMA_VERSION: Final = "bedrock-contract/v1"
TRACKER_URL: Final = "https://github.com/fable22/headroom-bedrock/issues/4"
FixtureId = NewType("FixtureId", str)
type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, JsonValue]


class StrictFixtureModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)


class ManifestEntry(StrictFixtureModel):
    fixture_id: FixtureId = Field(pattern=r"^[A-Z]{2,4}-\d{2}$")
    path: str

    @field_validator("path")
    @classmethod
    def path_must_be_a_local_json_file(cls, value: str) -> str:
        path = Path(value)
        if path.name != value or path.suffix != ".json":
            raise FieldConstraintError(field_name="path", reason="must be a local JSON filename")
        return value


class ContractManifest(StrictFixtureModel):
    schema_version: Literal["bedrock-contract/v1"]
    fixtures: tuple[ManifestEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def fixture_ids_must_be_unique(self) -> Self:
        fixture_ids = tuple(entry.fixture_id for entry in self.fixtures)
        if len(fixture_ids) != len(set(fixture_ids)):
            raise FieldConstraintError(field_name="fixtures", reason="fixture IDs must be unique")
        return self


class RequestPayload(StrictFixtureModel):
    headers: tuple[RedactedHeader, ...]
    body: JsonObject


class FixtureBase(StrictFixtureModel):
    fixture_id: FixtureId = Field(pattern=r"^[A-Z]{2,4}-\d{2}$")
    schema_version: Literal["bedrock-contract/v1"]
    provenance_class: ProvenanceClass
    tracker_url: Literal["https://github.com/fable22/headroom-bedrock/issues/4"]
    source_url: str
    effective_date: date
    model: str = Field(min_length=1)
    region: str = Field(min_length=1)
    request: RequestPayload
    synthetic_tokens_before_marker: int = Field(ge=0)
    cache_minimum_tokens: int = Field(gt=0)
    expected_response: JsonObject
    expected_ledger: JsonObject
    redaction_receipt: RedactionReceipt

    @field_validator("source_url")
    @classmethod
    def source_url_must_use_https(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise FieldConstraintError(field_name="source_url", reason="must use HTTPS")
        return value

    @model_validator(mode="after")
    def request_redaction_must_match_receipt(self) -> Self:
        validate_redaction(headers=self.request.headers, receipt=self.redaction_receipt)
        return self


class InvokeModelFixture(FixtureBase):
    route: Literal["invoke_model"]


class ConverseFixture(FixtureBase):
    route: Literal["converse"]


type ContractFixture = Annotated[
    InvokeModelFixture | ConverseFixture,
    Field(discriminator="route"),
]

FIXTURE_ADAPTER: Final[TypeAdapter[ContractFixture]] = TypeAdapter(ContractFixture)
MANIFEST_ADAPTER: Final[TypeAdapter[ContractManifest]] = TypeAdapter(ContractManifest)


class LoadedContract(StrictFixtureModel):
    manifest: ContractManifest
    fixtures: tuple[ContractFixture, ...]


class FixtureLoadSummary(StrictFixtureModel):
    schema_version: Literal["bedrock-contract/v1"]
    fixture_count: int = Field(ge=1)
    redacted: Literal[True]
