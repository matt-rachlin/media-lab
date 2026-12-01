"""Crash-recovery + heartbeat + resume protocol tests."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest


def _load(workspace_root: Path, modname: str, relpath: str):
    """Load a python file as a module without installing the package."""
    p = workspace_root / relpath
    spec = importlib.util.spec_from_file_location(modname, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@pytest.fixture
def mf(workspace_root: Path):
    return _load(workspace_root, "_t_manifest", "tools/pipeline/manifest.py")


@pytest.fixture
def health(workspace_root: Path, mf):
    # health.py imports manifest via sys.path; reuse the already-loaded mf.
    return _load(workspace_root, "_t_health", "tools/pipeline/health.py")


@pytest.mark.fast
def test_heartbeat_keeps_stage_fresh(tmp_set: Path, mf) -> None:
    mf.init(tmp_set, "p", "s")
    mf.mark_stage_running(tmp_set, "01_inspect")
    m = mf.load(tmp_set)
    rec = m["stages"]["01_inspect"]
    assert "last_heartbeat" in rec
    assert "started_at" in rec
    initial = rec["last_heartbeat"]
    time.sleep(1.05)
    mf.heartbeat(tmp_set, "01_inspect")
    m2 = mf.load(tmp_set)
    assert m2["stages"]["01_inspect"]["last_heartbeat"] != initial


@pytest.mark.fast
def test_heartbeat_no_op_on_non_running_stage(tmp_set: Path, mf) -> None:
    mf.init(tmp_set, "p", "s")
    mf.mark_stage_complete(tmp_set, "01_inspect", outputs=[])
    before = mf.load(tmp_set)["stages"]["01_inspect"]
    mf.heartbeat(tmp_set, "01_inspect")
    after = mf.load(tmp_set)["stages"]["01_inspect"]
    # Complete stage should be unchanged (no heartbeat written).
    assert before == after


@pytest.mark.fast
def test_stale_detection(tmp_set: Path, mf) -> None:
    mf.init(tmp_set, "p", "s")
    mf.mark_stage_running(tmp_set, "01_inspect")
    m = mf.load(tmp_set)
    # No stale yet.
    assert mf.stale_stages(m, max_age_secs=300) == []
    # Force an old heartbeat by editing the manifest.
    old = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 600))
    m["stages"]["01_inspect"]["last_heartbeat"] = old
    m["stages"]["01_inspect"]["started_at"] = old
    mf.save(tmp_set, m)
    m = mf.load(tmp_set)
    stale = mf.stale_stages(m, max_age_secs=300)
    assert len(stale) == 1
    name, age = stale[0]
    assert name == "01_inspect"
    assert age >= 600 - 5  # within tolerance


@pytest.mark.fast
def test_health_returns_warn_on_stale(tmp_set: Path, mf, health) -> None:
    mf.init(tmp_set, "p", "s")
    mf.mark_stage_running(tmp_set, "02_bgremove")
    m = mf.load(tmp_set)
    old = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 1000))
    m["stages"]["02_bgremove"]["last_heartbeat"] = old
    m["stages"]["02_bgremove"]["started_at"] = old
    mf.save(tmp_set, m)
    rep = health.assess(tmp_set, max_age_secs=300)
    assert rep["status"] == "WARN"
    assert len(rep["stale"]) == 1
    assert rep["stale"][0]["stage"] == "02_bgremove"


@pytest.mark.fast
def test_health_returns_fail_on_failed_stage(tmp_set: Path, mf, health) -> None:
    mf.init(tmp_set, "p", "s")
    mf.mark_stage_failed(tmp_set, "03_align", "boom")
    rep = health.assess(tmp_set)
    assert rep["status"] == "FAIL"
    assert "03_align" in rep["failed"]


@pytest.mark.fast
def test_health_ok_when_clean(tmp_set: Path, mf, health) -> None:
    mf.init(tmp_set, "p", "s")
    rep = health.assess(tmp_set)
    assert rep["status"] == "OK"
    assert rep["stale"] == []
    assert rep["failed"] == []


@pytest.mark.fast
def test_resume_marks_stale_as_failed(tmp_set: Path, workspace_root, mf) -> None:
    """resume.py --from-stale promotes stale running stages to failed."""
    resume = _load(workspace_root, "_t_resume", "tools/pipeline/resume.py")
    mf.init(tmp_set, "p", "s")
    mf.mark_stage_running(tmp_set, "02_bgremove")
    m = mf.load(tmp_set)
    old = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 1000))
    m["stages"]["02_bgremove"]["last_heartbeat"] = old
    m["stages"]["02_bgremove"]["started_at"] = old
    mf.save(tmp_set, m)
    # Promote stale → failed via the resume helper directly (avoids subprocess).
    stale = resume._mark_stale_failed(tmp_set, m, max_age_secs=300)
    assert len(stale) == 1
    m2 = mf.load(tmp_set)
    assert m2["stages"]["02_bgremove"]["status"] == "failed"
    assert "stale" in m2["stages"]["02_bgremove"]["error"]


@pytest.mark.fast
def test_resume_refuses_missing_complete_outputs(tmp_set: Path, workspace_root,
                                                  mf) -> None:
    resume = _load(workspace_root, "_t_resume", "tools/pipeline/resume.py")
    mf.init(tmp_set, "p", "s")
    mf.mark_stage_complete(tmp_set, "01_inspect",
                           outputs=["stats/inventory.json"])
    # File doesn't exist.
    m = mf.load(tmp_set)
    missing = resume._verify_complete_outputs(tmp_set, m)
    assert any("inventory.json" in s for s in missing)


@pytest.mark.fast
def test_resume_accepts_present_complete_outputs(tmp_set: Path, workspace_root,
                                                  mf) -> None:
    resume = _load(workspace_root, "_t_resume", "tools/pipeline/resume.py")
    mf.init(tmp_set, "p", "s")
    # Create the file the stage claims to have written.
    (tmp_set / "stats").mkdir(parents=True, exist_ok=True)
    (tmp_set / "stats" / "inventory.json").write_text("{}")
    mf.mark_stage_complete(tmp_set, "01_inspect",
                           outputs=["stats/inventory.json"])
    m = mf.load(tmp_set)
    missing = resume._verify_complete_outputs(tmp_set, m)
    assert missing == []


@pytest.mark.fast
def test_failed_stages_listing(tmp_set: Path, mf) -> None:
    mf.init(tmp_set, "p", "s")
    mf.mark_stage_failed(tmp_set, "02_bgremove", "x")
    mf.mark_stage_failed(tmp_set, "04_upscale", "y")
    m = mf.load(tmp_set)
    fs = mf.failed_stages(m)
    assert set(fs) == {"02_bgremove", "04_upscale"}
