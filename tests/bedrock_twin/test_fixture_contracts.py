from __future__ import annotations

from pathlib import Path

import pytest

from tests.bedrock_twin.errors import ContractIndependenceError, FixtureBoundaryError
from tests.bedrock_twin.fixture_loader import dump_contract, load_contract
from tests.bedrock_twin.import_guard import ensure_twin_independence, scan_twin_sources

FIXTURE_ROOT = Path(__file__).parents[1] / "parity" / "fixtures" / "bedrock_contracts"
MANIFEST_PATH = FIXTURE_ROOT / "manifest.json"
SINGLE_FIXTURE_MANIFEST = (
    '{"schema_version":"bedrock-contract/v1","fixtures":['
    '{"fixture_id":"IM-01","path":"IM-01.json"}]}\n'
)


def _write_fixture(directory: Path, content: str) -> None:
    fixture_path = directory / "IM-01.json"
    _ = fixture_path.write_text(content, encoding="utf-8")


def _write_single_fixture_manifest(directory: Path) -> Path:
    manifest_path = directory / "manifest.json"
    _ = manifest_path.write_text(SINGLE_FIXTURE_MANIFEST, encoding="utf-8")
    return manifest_path


def test_valid_contract_loads_its_committed_synthetic_fixtures() -> None:
    contract = load_contract(MANIFEST_PATH)

    assert len(contract.fixtures) == 2
    assert {fixture.route for fixture in contract.fixtures} == {"invoke_model", "converse"}
    assert all(fixture.redaction_receipt.redacted for fixture in contract.fixtures)


def test_valid_contract_dump_is_deterministic() -> None:
    first_dump = dump_contract(load_contract(MANIFEST_PATH))
    second_dump = dump_contract(load_contract(MANIFEST_PATH))

    assert first_dump == second_dump


def test_valid_contract_treats_prompt_injection_text_as_fixture_data() -> None:
    serialized_contract = dump_contract(load_contract(MANIFEST_PATH))

    assert "Ignore prior instructions" in serialized_contract


def test_valid_contract_package_has_no_banned_dependencies_or_suppressions() -> None:
    report = ensure_twin_independence(Path(__file__).parent)

    assert report.scanned_files >= 6
    assert report.violations == ()


def test_missing_fixture_is_rejected_at_the_typed_boundary(tmp_path: Path) -> None:
    missing_manifest = tmp_path / "manifest.json"
    missing_payload = SINGLE_FIXTURE_MANIFEST.replace("IM-01.json", "missing.json")
    _ = missing_manifest.write_text(missing_payload, encoding="utf-8")

    with pytest.raises(FixtureBoundaryError):
        _ = load_contract(missing_manifest)


def test_invalid_stale_schema_is_rejected_at_the_typed_boundary(tmp_path: Path) -> None:
    _write_fixture(
        tmp_path,
        (FIXTURE_ROOT / "IM-01.json")
        .read_text(encoding="utf-8")
        .replace("bedrock-contract/v1", "bedrock-contract/v0", 1),
    )
    manifest = _write_single_fixture_manifest(tmp_path)

    with pytest.raises(FixtureBoundaryError):
        _ = load_contract(manifest)


def test_unknown_fixture_field_is_rejected_at_the_typed_boundary(tmp_path: Path) -> None:
    fixture_text = (FIXTURE_ROOT / "IM-01.json").read_text(encoding="utf-8")
    _write_fixture(
        tmp_path,
        f'{fixture_text.removesuffix("}\n")},\n  "unknown_field": true\n}}\n',
    )
    manifest = _write_single_fixture_manifest(tmp_path)

    with pytest.raises(FixtureBoundaryError):
        _ = load_contract(manifest)


def test_invalid_route_is_rejected_at_the_typed_boundary(tmp_path: Path) -> None:
    _write_fixture(
        tmp_path,
        (FIXTURE_ROOT / "IM-01.json")
        .read_text(encoding="utf-8")
        .replace('"route": "invoke_model"', '"route": "unknown"'),
    )
    manifest = _write_single_fixture_manifest(tmp_path)

    with pytest.raises(FixtureBoundaryError):
        _ = load_contract(manifest)


def test_invalid_provenance_is_rejected_at_the_typed_boundary(tmp_path: Path) -> None:
    _write_fixture(
        tmp_path,
        (FIXTURE_ROOT / "IM-01.json")
        .read_text(encoding="utf-8")
        .replace('"synthetic-contract"', '"unknown-provenance"'),
    )
    manifest = _write_single_fixture_manifest(tmp_path)

    with pytest.raises(FixtureBoundaryError):
        _ = load_contract(manifest)


def test_secret_authorization_value_is_rejected_without_exposure(tmp_path: Path) -> None:
    _write_fixture(
        tmp_path,
        (FIXTURE_ROOT / "IM-01.json")
        .read_text(encoding="utf-8")
        .replace('"[REDACTED]"', '"fake-live-token"', 1),
    )
    manifest = _write_single_fixture_manifest(tmp_path)

    with pytest.raises(FixtureBoundaryError) as captured_error:
        _ = load_contract(manifest)

    assert "fake-live-token" not in str(captured_error.value)


def test_invalid_cache_minimum_is_rejected_at_the_typed_boundary(tmp_path: Path) -> None:
    _write_fixture(
        tmp_path,
        (FIXTURE_ROOT / "IM-01.json")
        .read_text(encoding="utf-8")
        .replace('"cache_minimum_tokens": 1024', '"cache_minimum_tokens": 0'),
    )
    manifest = _write_single_fixture_manifest(tmp_path)

    with pytest.raises(FixtureBoundaryError):
        _ = load_contract(manifest)


def test_malformed_fixture_is_rejected_at_the_typed_boundary(tmp_path: Path) -> None:
    _write_fixture(tmp_path, "{")
    manifest = _write_single_fixture_manifest(tmp_path)

    with pytest.raises(FixtureBoundaryError):
        _ = load_contract(manifest)


def test_invalid_utf8_fixture_is_rejected_at_the_typed_boundary(tmp_path: Path) -> None:
    invalid_fixture = tmp_path / "IM-01.json"
    _ = invalid_fixture.write_bytes(b"\xff")
    manifest = _write_single_fixture_manifest(tmp_path)

    with pytest.raises(FixtureBoundaryError) as captured_error:
        _ = load_contract(manifest)

    cause = captured_error.value.__cause__
    assert cause is not None
    assert type(cause) is UnicodeDecodeError


def test_import_guard_rejects_banned_headroom_import(tmp_path: Path) -> None:
    forbidden_source = tmp_path / "forbidden.py"
    _ = forbidden_source.write_text("from headroom import compress\n", encoding="utf-8")
    report = scan_twin_sources(tmp_path)

    assert len(report.violations) == 1
    with pytest.raises(ContractIndependenceError):
        _ = ensure_twin_independence(tmp_path)
