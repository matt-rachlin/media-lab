"""Pipeline-version capture + drift-detection tests."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


def _load(workspace_root: Path, modname: str, relpath: str):
    p = workspace_root / relpath
    spec = importlib.util.spec_from_file_location(modname, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@pytest.fixture
def mf(workspace_root: Path):
    return _load(workspace_root, "_t_mf2", "tools/pipeline/manifest.py")


@pytest.fixture
def pv(workspace_root: Path, mf):
    return _load(workspace_root, "_t_version", "tools/pipeline/version.py")


@pytest.mark.fast
def test_pipeline_version_constant_present(workspace_root: Path) -> None:
    """pipelines/__version__.py exposes PIPELINE_VERSION."""
    sys.path.insert(0, str(workspace_root))
    from pipelines.__version__ import PIPELINE_VERSION  # type: ignore
    assert isinstance(PIPELINE_VERSION, str)
    # Semver-shape
    parts = PIPELINE_VERSION.split(".")
    assert len(parts) == 3
    for p in parts:
        assert p.isdigit(), f"non-numeric semver component: {p}"


@pytest.mark.fast
def test_build_version_block_shape(pv) -> None:
    block = pv.build_version_block()
    assert set(block) >= {"version", "git_sha", "mcam_version",
                          "models", "captured_at"}
    assert isinstance(block["version"], str)
    assert "models" in block
    assert set(block["models"]) >= {"embedding", "rmbg", "birefnet"}


@pytest.mark.fast
def test_get_pipeline_version_reads_constant(pv) -> None:
    sys.path.insert(0, str(Path(pv.REPO_ROOT)))
    from pipelines.__version__ import PIPELINE_VERSION  # type: ignore
    assert pv.get_pipeline_version() == PIPELINE_VERSION


@pytest.mark.fast
def test_get_mcam_version_resolves(pv) -> None:
    v = pv.get_mcam_version()
    # apps/mcam/pyproject.toml has version = "0.1.0"
    assert v is not None
    assert v.count(".") >= 1


@pytest.mark.fast
def test_git_sha_fallback_when_not_in_repo(pv, tmp_path: Path) -> None:
    # Pass a path that is not a git repo.
    sha = pv.get_git_sha(repo=tmp_path)
    assert sha is None


@pytest.mark.fast
def test_capture_writes_block_once(tmp_set: Path, mf, pv) -> None:
    mf.init(tmp_set, "p", "s")
    block = pv.capture(tmp_set)
    m = mf.load(tmp_set)
    assert m["pipeline_version"] == block
    # Second call without force returns existing block; doesn't refresh
    # captured_at.
    first_ts = block["captured_at"]
    block2 = pv.capture(tmp_set)
    assert block2["captured_at"] == first_ts


@pytest.mark.fast
def test_capture_force_overwrites(tmp_set: Path, mf, pv) -> None:
    mf.init(tmp_set, "p", "s")
    pv.capture(tmp_set)
    m = mf.load(tmp_set)
    m["pipeline_version"]["version"] = "9.9.9"
    mf.save(tmp_set, m)
    # Force should rewrite from live state.
    block = pv.capture(tmp_set, force=True)
    assert block["version"] != "9.9.9"


@pytest.mark.fast
def test_check_drift_no_diff(tmp_set: Path, mf, pv) -> None:
    mf.init(tmp_set, "p", "s")
    pv.capture(tmp_set)
    res = pv.check_drift(tmp_set)
    # The model probes return None at test time and so will match.
    # Version, git_sha, mcam_version should also match (live == recorded).
    drift = res["drift"]
    # No drift in version itself; model fields may be empty if probes fail.
    assert "version" not in drift
    assert "mcam_version" not in drift


@pytest.mark.fast
def test_check_drift_detects_version_change(tmp_set: Path, mf, pv) -> None:
    mf.init(tmp_set, "p", "s")
    pv.capture(tmp_set)
    m = mf.load(tmp_set)
    m["pipeline_version"]["version"] = "0.0.1"  # simulate an old recorded run
    mf.save(tmp_set, m)
    res = pv.check_drift(tmp_set)
    assert "version" in res["drift"]
    assert res["drift"]["version"]["recorded"] == "0.0.1"


@pytest.mark.fast
def test_check_drift_missing_block(tmp_set: Path, mf, pv) -> None:
    mf.init(tmp_set, "p", "s")
    res = pv.check_drift(tmp_set)
    assert "__missing__" in res["drift"]


@pytest.mark.fast
def test_schema_includes_pipeline_version(workspace_root: Path) -> None:
    schema_path = workspace_root / "pipelines" / "manifest_schema.json"
    schema = json.loads(schema_path.read_text())
    props = schema["properties"]
    assert "pipeline_version" in props
    pv_schema = props["pipeline_version"]
    assert pv_schema["type"] == "object"
    inner = pv_schema["properties"]
    assert {"version", "git_sha", "mcam_version", "models",
            "captured_at"} <= set(inner)


@pytest.mark.fast
def test_schema_includes_last_heartbeat(workspace_root: Path) -> None:
    schema_path = workspace_root / "pipelines" / "manifest_schema.json"
    schema = json.loads(schema_path.read_text())
    stages_schema = schema["properties"]["stages"]["additionalProperties"]
    assert "last_heartbeat" in stages_schema["properties"]
