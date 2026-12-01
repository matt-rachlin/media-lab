"""Smoke test: verify the workspace top-level directory layout exists.

These tests are zero-dependency (stdlib only) so they can run before any heavy
deps are installed in the workspace venv.
"""
from __future__ import annotations

from pathlib import Path

import pytest

REQUIRED_DIRS = [
    "docs",
    "docs/stages",
    "pipelines",
    "tools",
    "tools/shared",
    "tools/pipeline",
    "pieces/_template",
    "pieces/_template/_image-set-template",
    "experiments",
    "research",
    "data",
    "data/db",
    ".claude",
    ".claude/agents",
    ".claude/skills",
]

REQUIRED_FILES = [
    "CLAUDE.md",
    "pyproject.toml",
    "justfile",
    "conftest.py",
    ".gitignore",
    ".gitattributes",
    "docs/critical_learnings.md",
    "docs/decision_tree.md",
    "docs/feedback_loop.md",
    "docs/README.md",
    "pipelines/01_inspect.py",
    "pipelines/09_output.py",
    "tools/shared/io.py",
    "tools/shared/manifest.py",
    "tools/pipeline/manifest.py",
    ".claude/settings.json",
]


@pytest.mark.fast
@pytest.mark.parametrize("rel", REQUIRED_DIRS)
def test_required_dir_exists(workspace_root: Path, rel: str) -> None:
    p = workspace_root / rel
    assert p.is_dir(), f"required directory missing: {rel}"


@pytest.mark.fast
@pytest.mark.parametrize("rel", REQUIRED_FILES)
def test_required_file_exists(workspace_root: Path, rel: str) -> None:
    p = workspace_root / rel
    assert p.is_file(), f"required file missing: {rel}"
