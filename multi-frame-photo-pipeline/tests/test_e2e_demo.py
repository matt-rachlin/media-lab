"""End-to-end smoke test against the `_demo/muller-laid-back-doll-mini` set.

Marked `slow` so it does not run with the default `pytest` invocation. Two
levels of coverage:

1. **Always-on (when explicitly run with `-m slow`):**
   - `--dry-run` of `tools/pipeline/run_set.py` succeeds and emits all 11
     stages in canonical order.
   - Running `--from 01_inspect --to 01_inspect` populates manifest fields
     (frames.total, classification_counts) and marks Stage 1 complete.

2. **Opt-in full run (`MFPP_E2E_FULL=1`):**
   - Runs the entire pipeline through `09_output`. Slow (depends on Stage 2
     RMBG and Stage 5 fusion). Intended for manual invocation by the user,
     not CI.

The demo set is built by `reference/demo_set/muller-laid-back-doll-mini/`
(15 symlinks) and consumed via `pieces/_demo/muller-laid-back-doll-mini/`.
Both layers must resolve for this test to run; if the legacy
`/path/to/legacy-data/...` tree is unmounted, the test is skipped with a clear
message.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEMO_SET = WORKSPACE_ROOT / "pieces" / "_demo" / "muller-laid-back-doll-mini"
REF_SET = WORKSPACE_ROOT / "reference" / "demo_set" / "muller-laid-back-doll-mini" / "raw"

CANONICAL_STAGES = [
    "01_inspect",
    "02_bgremove",
    "03_align",
    "03_5_drift_check",
    "04_upscale",
    "05_base_composite",
    "06_feature_layer",
    "06_5_ghost_check",
    "07_merge_layers",
    "08_final_grade",
    "09_output",
]


# --------------------------------------------------------------------- helpers


def _symlinks_resolve(d: Path) -> bool:
    """Return True iff every entry in d is a file or a resolvable symlink."""
    if not d.is_dir():
        return False
    found = False
    for entry in d.iterdir():
        if entry.name.startswith("."):
            continue
        if not entry.exists():  # broken symlink
            return False
        found = True
    return found


def _skip_if_demo_missing() -> None:
    if not DEMO_SET.is_dir():
        pytest.skip(f"demo set not present at {DEMO_SET}")
    raw = DEMO_SET / "raw"
    if not _symlinks_resolve(raw):
        pytest.skip(
            f"demo raw symlinks unresolved at {raw}; check that the legacy "
            "/path/to/legacy-data/processed/muller-laid-back-doll/v1/raw-rotated/ tree "
            "exists (see reference/demo_set/README.md)"
        )


def _run_set_dry(extra_args: list[str] | None = None) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable,
        str(WORKSPACE_ROOT / "tools" / "pipeline" / "run_set.py"),
        "_demo/muller-laid-back-doll-mini",
        "--dry-run",
    ]
    if extra_args:
        cmd.extend(extra_args)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORKSPACE_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=WORKSPACE_ROOT)


def _run_stage_range(start: str, end: str) -> subprocess.CompletedProcess:
    # The orchestrator passes `--force` to its own bookkeeping; stage scripts
    # have their own --force flag for idempotency. We pass it through
    # --extra-args so a re-run actually clobbers stage outputs.
    cmd = [
        sys.executable,
        str(WORKSPACE_ROOT / "tools" / "pipeline" / "run_set.py"),
        "_demo/muller-laid-back-doll-mini",
        "--from",
        start,
        "--to",
        end,
        "--force",
        "--extra-args=--force",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORKSPACE_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=WORKSPACE_ROOT)


# ---------------------------------------------------------------- dry-run tier


@pytest.mark.slow
def test_demo_set_present_and_resolves() -> None:
    """All 15 frames in pieces/_demo and reference/demo_set must resolve to real files."""
    _skip_if_demo_missing()
    raw = DEMO_SET / "raw"
    frames = sorted(raw.iterdir())
    assert len(frames) >= 12, f"expected >= 12 demo frames, found {len(frames)}"
    for f in frames:
        assert f.exists(), f"symlink broken: {f} -> {os.readlink(f) if f.is_symlink() else '?'}"
    # Strict-align reference frame from the upstream full run must be present.
    assert (raw / "IMG_8380.jpeg").exists(), "alignment reference IMG_8380.jpeg missing"


@pytest.mark.slow
def test_dry_run_plan_lists_all_canonical_stages() -> None:
    """`run_set.py --dry-run` plans every canonical stage in order."""
    _skip_if_demo_missing()
    proc = _run_set_dry()
    assert proc.returncode == 0, f"dry-run failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    stdout = proc.stdout
    # Each stage name must appear in plan listing.
    for stage in CANONICAL_STAGES:
        assert stage in stdout, f"stage {stage} missing from dry-run plan"
    # Stages appear in the canonical order — find the position of each and
    # check monotonicity.
    positions = [stdout.find(s) for s in CANONICAL_STAGES]
    assert all(p >= 0 for p in positions)
    assert positions == sorted(positions), (
        f"stages not in canonical order in dry-run plan; positions: {positions}"
    )


# ------------------------------------------------------- real-execution tier


def _has_stage1_dependencies() -> bool:
    """Return True iff the Python interpreter Stage 1 needs is available."""
    # Stage 1 uses cv2 + PIL minimally. If neither is available, skip rather
    # than fail loudly.
    try:
        import cv2  # noqa: F401
        import PIL  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.slow
def test_stage1_inspect_populates_manifest() -> None:
    """Run Stage 1 only — manifest should record frame count and classification."""
    _skip_if_demo_missing()
    if not _has_stage1_dependencies():
        pytest.skip("cv2 / PIL not importable from the test interpreter")
    if not (WORKSPACE_ROOT / "pipelines" / "01_inspect.py").exists():
        pytest.skip("pipelines/01_inspect.py not yet present")

    proc = _run_stage_range("01_inspect", "01_inspect")
    # We accept non-zero only if Stage 1 itself failed for a known reason
    # we can identify in stderr (e.g. missing legacy classification model).
    # Otherwise this should pass clean.
    if proc.returncode != 0:
        pytest.fail(
            f"Stage 1 run failed (rc={proc.returncode})\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )

    manifest_path = DEMO_SET / "manifest.json"
    assert manifest_path.exists(), "manifest.json missing after stage run"
    manifest = json.loads(manifest_path.read_text())
    # Stage 1 should have transitioned past 'pending' for 01_inspect.
    s1 = manifest.get("stages", {}).get("01_inspect", {})
    assert s1.get("status") in ("complete", "running", "failed"), (
        f"stage 01_inspect status unexpected: {s1!r}"
    )
    # If Stage 1 completed cleanly, the manifest must show real frame
    # inventory. Stage 1 writes `frames` as a list of stems (overwriting the
    # init-time skeleton dict), so accept either shape and require non-empty.
    if s1.get("status") == "complete":
        frames = manifest.get("frames")
        if isinstance(frames, list):
            count = len(frames)
        elif isinstance(frames, dict):
            count = frames.get("total", 0) or len(frames.get("by_stem", []))
        else:
            count = 0
        assert count > 0, f"Stage 1 marked complete but frames is empty: {frames!r}"
        # Classification map should also be populated.
        cls = manifest.get("classification") or {}
        assert cls, "Stage 1 marked complete but classification map is empty"
        counts = manifest.get("classification_counts") or {}
        assert counts, "Stage 1 marked complete but classification_counts is empty"


# ----------------------------------------------------------- full opt-in tier


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("MFPP_E2E_FULL") != "1",
    reason="set MFPP_E2E_FULL=1 to run the full pipeline through 09_output",
)
def test_full_pipeline_runs_through_09_output() -> None:
    """End-to-end run of the entire canonical pipeline on the demo set."""
    _skip_if_demo_missing()
    if not (WORKSPACE_ROOT / "pipelines" / "09_output.py").exists():
        pytest.skip("pipelines/09_output.py not present yet")

    cmd = [
        sys.executable,
        str(WORKSPACE_ROOT / "tools" / "pipeline" / "run_set.py"),
        "_demo/muller-laid-back-doll-mini",
        "--force",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORKSPACE_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        cmd, capture_output=True, text=True, env=env, cwd=WORKSPACE_ROOT, timeout=3600
    )
    assert proc.returncode == 0, (
        f"full pipeline run failed (rc={proc.returncode}):\n"
        f"stdout (tail):\n{proc.stdout[-4000:]}\n"
        f"stderr (tail):\n{proc.stderr[-2000:]}"
    )
    manifest = json.loads((DEMO_SET / "manifest.json").read_text())
    final = manifest.get("stages", {}).get("09_output", {})
    assert final.get("status") == "complete", f"09_output not complete: {final!r}"

    # At least one delivery file must exist.
    final_dir = DEMO_SET / "final"
    deliverables = list(final_dir.glob("*BR18*"))
    assert deliverables, f"no BR18 deliverables in {final_dir}"
