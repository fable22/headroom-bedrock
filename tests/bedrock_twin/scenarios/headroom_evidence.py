from __future__ import annotations

from pathlib import Path

from tests.bedrock_twin.scenarios.headroom_models import (
    ScenarioConfigHash,
    ScenarioConfigHashes,
    ScenarioEvidence,
    ScenarioMatrix,
    ScenarioMatrixRow,
    ScenarioReport,
)


def write_scenario_evidence(reports: tuple[ScenarioReport, ...], directory: Path) -> None:
    _ = directory.mkdir(parents=True, exist_ok=True)
    evidence = ScenarioEvidence(schema_version="bedrock-task-9-headroom/v2", reports=reports)
    hashes = ScenarioConfigHashes(
        schema_version="bedrock-task-9-headroom/config-hashes/v1",
        scenarios=tuple(
            ScenarioConfigHash(
                scenario=report.scenario,
                config_before_sha256=report.cleanup.config_before_sha256,
                config_after_sha256=report.cleanup.config_after_sha256,
            )
            for report in reports
        ),
    )
    matrix = ScenarioMatrix(
        schema_version="bedrock-task-9-headroom/matrix/v1",
        scenarios=tuple(
            ScenarioMatrixRow(
                scenario=report.scenario,
                response_status=report.response_status,
                expected=report.expected,
                client=report.client,
                twin=report.twin,
                headroom=report.headroom,
                root=report.assessment.root,
                supporting=report.assessment.supporting,
            )
            for report in reports
        ),
    )
    _ = (directory / "qa.json").write_text(
        f"{evidence.model_dump_json(indent=2)}\n",
        encoding="utf-8",
    )
    _ = (directory / "config-hashes.json").write_text(
        f"{hashes.model_dump_json(indent=2)}\n",
        encoding="utf-8",
    )
    _ = (directory / "scenario-matrix.json").write_text(
        f"{matrix.model_dump_json(indent=2)}\n",
        encoding="utf-8",
    )
