"""Loads committed Bedrock contract fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

from pydantic import BaseModel, TypeAdapter, ValidationError

from tests.bedrock_twin.errors import FixtureBoundaryError
from tests.bedrock_twin.models import (
    FIXTURE_ADAPTER,
    MANIFEST_ADAPTER,
    SCHEMA_VERSION,
    ContractFixture,
    ContractManifest,
    FixtureLoadSummary,
    LoadedContract,
)


def _read_model[ModelT: BaseModel](path: Path, adapter: TypeAdapter[ModelT]) -> ModelT:
    try:
        payload = path.read_text(encoding="utf-8")
    except OSError:
        raise FixtureBoundaryError(path=path, reason="file could not be read") from None
    except UnicodeDecodeError as error:
        raise FixtureBoundaryError(path=path, reason="file is not valid UTF-8") from error

    try:
        return adapter.validate_json(payload)
    except ValidationError:
        raise FixtureBoundaryError(path=path, reason="typed validation failed") from None


def load_contract(manifest_path: Path) -> LoadedContract:
    manifest = _read_model(manifest_path, MANIFEST_ADAPTER)
    fixtures = tuple(
        _read_model(manifest_path.parent / entry.path, FIXTURE_ADAPTER)
        for entry in manifest.fixtures
    )
    _verify_manifest_fixture_ids(manifest, fixtures, manifest_path)
    return LoadedContract(manifest=manifest, fixtures=fixtures)


def _verify_manifest_fixture_ids(
    manifest: ContractManifest,
    fixtures: tuple[ContractFixture, ...],
    manifest_path: Path,
) -> None:
    for entry, fixture in zip(manifest.fixtures, fixtures, strict=True):
        if entry.fixture_id != fixture.fixture_id:
            raise FixtureBoundaryError(path=manifest_path, reason="manifest fixture ID mismatch")


def dump_contract(contract: LoadedContract) -> str:
    return f"{contract.model_dump_json(indent=2)}\n"


def load_summary(manifest_path: Path) -> FixtureLoadSummary:
    contract = load_contract(manifest_path)
    return FixtureLoadSummary(
        schema_version=SCHEMA_VERSION,
        fixture_count=len(contract.fixtures),
        redacted=True,
    )


def _main(arguments: tuple[str, ...]) -> int:
    if len(arguments) != 1:
        raise FixtureBoundaryError(path=Path("<command-line>"), reason="expected one manifest path")
    summary = load_summary(Path(arguments[0]))
    _ = sys.stdout.write(f"{summary.model_dump_json()}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(tuple(sys.argv[1:])))
