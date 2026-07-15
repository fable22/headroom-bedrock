"""Offline contract tests for the Bedrock twin CI routing boundary."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
TWIN_ONLY_PATHS = (
    "tests/bedrock_twin/test_server.py",
    "tests/test_bedrock_twin_contract_suite.py",
    "tests/parity/fixtures/bedrock_contracts/manifest.json",
    ".github/workflows/bedrock-twin.yml",
)
MIXED_PATHS = (
    "headroom/backends/bedrock.py",
    "tests/bedrock_twin/test_server.py",
)
TWIN_EXCLUSIONS = (
    "tests/bedrock_twin/**",
    "tests/test_bedrock_twin_*.py",
    "tests/parity/fixtures/bedrock_contracts/**",
    ".github/workflows/bedrock-twin.yml",
)


def _read_workflow(name: str) -> str:
    return (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")


def _ci_routing_results(paths: tuple[str, ...]) -> dict[str, str]:
    workflow = _read_workflow("ci.yml")
    step_start = workflow.index("id: classify-code")
    script_start = workflow.index("run: |", step_start) + len("run: |\n")
    script_lines: list[str] = []
    for line in workflow[script_start:].splitlines():
        if not line:
            script_lines.append(line)
            continue
        if not line.startswith("          "):
            break
        script_lines.append(line.removeprefix("          "))

    with TemporaryDirectory() as temporary_directory:
        output_path = Path(temporary_directory) / "github-output"
        environment = os.environ | {
            "CODE_FILES": json.dumps(paths),
            "GITHUB_OUTPUT": str(output_path),
            "FILTER_NATIVE": "true",
            "FILTER_DASHBOARD": "true",
            "FILTER_PACKAGING": "true",
            "FILTER_WORKFLOWS": "true",
        }
        result = subprocess.run(
            ("sh", "-c", "\n".join(script_lines)),
            check=False,
            capture_output=True,
            env=environment,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        return dict(
            line.split("=", maxsplit=1)
            for line in output_path.read_text(encoding="utf-8").splitlines()
        )


def test_ci_code_filter_excludes_twin_only_changes_and_keeps_mixed_changes() -> None:
    # Given: a diff made only of dedicated-twin inputs and a production-plus-twin diff.
    # When: CI executes its checked-in code-routing reducer for each changed-file list.
    twin_only = _ci_routing_results(TWIN_ONLY_PATHS)
    mixed = _ci_routing_results(MIXED_PATHS)

    # Then: twin-only work cannot start any heavy job, while broad filters survive mixed diffs.
    assert twin_only == {
        "code": "false",
        "native": "false",
        "dashboard": "false",
        "packaging": "false",
        "workflows": "false",
    }
    assert mixed == {
        "code": "true",
        "native": "true",
        "dashboard": "true",
        "packaging": "true",
        "workflows": "true",
    }


def test_rust_workflow_excludes_twin_inputs_but_includes_mixed_production_paths() -> None:
    # Given: the two GitHub event path-filter blocks.
    workflow = _read_workflow("rust.yml")

    # When / Then: each event excludes every twin-only input but retains production source.
    for event in ("push", "pull_request"):
        event_start = workflow.index(f"  {event}:")
        event_end = workflow.find("  schedule:", event_start)
        event_block = workflow[event_start:] if event_end == -1 else workflow[event_start:event_end]
        assert "'headroom/**'" in event_block
        for excluded_path in TWIN_EXCLUSIONS:
            assert f"'!{excluded_path}'" in event_block


def test_ci_preserves_workflow_validation_detection() -> None:
    workflow = _read_workflow("ci.yml")
    workflows_start = workflow.index("            workflows:")
    workflows_end = workflow.index("\n      - id: classify-code", workflows_start)
    workflows_filter = workflow[workflows_start:workflows_end]

    assert "'.github/workflows/**'" in workflows_filter
    assert "if: needs.changes.outputs.workflows == 'true'" in workflow


def test_dedicated_workflow_runs_only_the_locked_offline_twin_gate() -> None:
    # Given: the dedicated workflow for the twin contract.
    workflow = _read_workflow("bedrock-twin.yml")

    # When / Then: all required twin paths trigger only locked offline Python checks.
    for path in TWIN_EXCLUSIONS:
        assert f"'{path}'" in workflow
    for command in (
        "uv sync --locked --project tests/bedrock_twin",
        "uv run --project tests/bedrock_twin pytest tests/bedrock_twin tests/test_bedrock_twin_*.py -q",
        "uv run --project tests/bedrock_twin ruff check tests/bedrock_twin tests/test_bedrock_twin_*.py",
        "uv run --project tests/bedrock_twin ruff format --check tests/bedrock_twin tests/test_bedrock_twin_*.py",
        "uv run --project tests/bedrock_twin basedpyright --project tests/bedrock_twin/pyproject.toml tests/bedrock_twin tests/test_bedrock_twin_*.py",
        "ensure_twin_independence",
    ):
        assert command in workflow
    for forbidden_tool in ("cargo", "wheel", "rust", "claude", "aws"):
        assert forbidden_tool not in workflow.lower()
