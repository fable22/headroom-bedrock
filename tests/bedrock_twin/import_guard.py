from __future__ import annotations

import ast
import tokenize
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Final

from tests.bedrock_twin.errors import ContractIndependenceError, GuardViolation

BANNED_TYPING_NAMES: Final = frozenset({"Any", "cast"})
BANNED_COMMENT_MARKERS: Final = ("# type: ignore", "# pyright: ignore")


@dataclass(frozen=True, slots=True)
class GuardReport:
    scanned_files: int
    violations: tuple[GuardViolation, ...]


def scan_twin_sources(root: Path) -> GuardReport:
    paths = tuple(
        path
        for path in sorted(root.rglob("*.py"))
        if ".venv" not in path.parts and "__pycache__" not in path.parts
    )
    violations = tuple(violation for path in paths for violation in _scan_file(path))
    return GuardReport(scanned_files=len(paths), violations=violations)


def ensure_twin_independence(root: Path) -> GuardReport:
    report = scan_twin_sources(root)
    if report.violations:
        raise ContractIndependenceError(violations=report.violations)
    return report


def _scan_file(path: Path) -> tuple[GuardViolation, ...]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations = [*_scan_imports(path, tree), *_scan_comments(path, source)]
    return tuple(violations)


def _scan_imports(path: Path, tree: ast.Module) -> tuple[GuardViolation, ...]:
    violations: list[GuardViolation] = []
    for node in ast.walk(tree):
        match node:
            case ast.Import(names=names):
                violations.extend(
                    GuardViolation(path=path, line=node.lineno, rule="headroom import")
                    for name in names
                    if name.name == "headroom" or name.name.startswith("headroom.")
                )
            case ast.ImportFrom(module=module, names=names) if module is not None:
                if module == "headroom" or module.startswith("headroom."):
                    violations.append(
                        GuardViolation(path=path, line=node.lineno, rule="headroom import")
                    )
                if module == "typing":
                    violations.extend(
                        GuardViolation(path=path, line=node.lineno, rule=f"typing.{name.name}")
                        for name in names
                        if name.name in BANNED_TYPING_NAMES
                    )
            case ast.Attribute(value=ast.Name(id="typing"), attr=attribute):
                if attribute in BANNED_TYPING_NAMES:
                    violations.append(
                        GuardViolation(path=path, line=node.lineno, rule=f"typing.{attribute}")
                    )
            case _:
                pass
    return tuple(violations)


def _scan_comments(path: Path, source: str) -> tuple[GuardViolation, ...]:
    violations: list[GuardViolation] = []
    for token in tokenize.generate_tokens(StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            violations.extend(
                GuardViolation(path=path, line=token.start[0], rule=marker)
                for marker in BANNED_COMMENT_MARKERS
                if marker in token.string
            )
    return tuple(violations)
