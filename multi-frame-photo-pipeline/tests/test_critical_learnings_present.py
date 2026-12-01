"""Verify the banned-techniques registry in critical_learnings.md is intact.

This is a guard against an agent accidentally deleting the canonical bans
(CLAHE in particular — banned by user fiat, must remain banned).
"""
from __future__ import annotations

from pathlib import Path

import pytest

REQUIRED_BANS = [
    "CLAHE",
    "AI denoise",
    "USM strength > 0.30",
    "OKLCh chroma boost > 25%",
    "Per-pixel argmax fusion",
]


@pytest.mark.fast
def test_critical_learnings_file_exists(docs_dir: Path) -> None:
    p = docs_dir / "critical_learnings.md"
    assert p.is_file(), f"missing: {p}"


@pytest.mark.fast
@pytest.mark.parametrize("phrase", REQUIRED_BANS)
def test_banned_technique_listed(docs_dir: Path, phrase: str) -> None:
    text = (docs_dir / "critical_learnings.md").read_text()
    assert phrase in text, f"critical_learnings.md no longer mentions: {phrase!r}"


@pytest.mark.fast
def test_banned_section_header_present(docs_dir: Path) -> None:
    text = (docs_dir / "critical_learnings.md").read_text()
    assert "ABSOLUTELY BANNED" in text or "BANNED" in text.upper(), (
        "critical_learnings.md must have a BANNED section header"
    )
