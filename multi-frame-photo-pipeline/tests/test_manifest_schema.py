"""Round-trip a sample manifest through tools/pipeline/manifest.py."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_manifest_module(workspace_root: Path):
    """Load tools/pipeline/manifest.py without requiring the tools package."""
    p = workspace_root / "tools" / "pipeline" / "manifest.py"
    spec = importlib.util.spec_from_file_location("pipeline_manifest", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pipeline_manifest"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@pytest.mark.fast
def test_manifest_init_and_roundtrip(tmp_set: Path, workspace_root: Path) -> None:
    m = _load_manifest_module(workspace_root)
    manifest = m.init(tmp_set, piece_name="test-piece", set_name="test-set")
    assert manifest["piece"] == "test-piece"
    assert manifest["set"] == "test-set"
    assert "stages" in manifest
    # All canonical stages should be initialized.
    for stage in m.STAGES:
        assert stage in manifest["stages"]
        assert manifest["stages"][stage]["status"] == "pending"

    # Re-load and verify identity of key fields.
    loaded = m.load(tmp_set)
    assert loaded["piece"] == manifest["piece"]
    assert loaded["set"] == manifest["set"]
    assert set(loaded["stages"].keys()) == set(manifest["stages"].keys())


@pytest.mark.fast
def test_manifest_validate_catches_missing_fields(workspace_root: Path) -> None:
    m = _load_manifest_module(workspace_root)
    errs = m.validate({})
    assert errs, "validate() must report missing required fields on empty manifest"
    assert any("piece" in e for e in errs)
    assert any("set" in e for e in errs)


@pytest.mark.fast
def test_manifest_stage_transitions(tmp_set: Path, workspace_root: Path) -> None:
    m = _load_manifest_module(workspace_root)
    m.init(tmp_set, piece_name="p", set_name="s")
    m.mark_stage_running(tmp_set, "01_inspect")
    assert m.stage_status(m.load(tmp_set), "01_inspect") == "running"
    m.mark_stage_complete(tmp_set, "01_inspect", outputs=["foo.json"])
    assert m.stage_status(m.load(tmp_set), "01_inspect") == "complete"
    m.mark_stage_failed(tmp_set, "02_bgremove", "test error")
    assert m.stage_status(m.load(tmp_set), "02_bgremove") == "failed"
