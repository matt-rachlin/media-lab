"""Tests for ``pipelines/02b_birefnet_refine.py``.

Covers:
* Module imports cleanly.
* Stub inference produces a uint8 alpha with the same dims as the input mask.
* Manifest stage 02b is recorded after main() runs in stub mode.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest


WORKSPACE = Path(__file__).resolve().parents[2]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))


def _load_module():
    """Load pipelines/02b_birefnet_refine.py by path (digit prefix)."""
    p = WORKSPACE / "pipelines" / "02b_birefnet_refine.py"
    spec = importlib.util.spec_from_file_location("birefnet_refine", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _make_synthetic_set(set_dir: Path, n_frames: int = 3) -> dict:
    """Build a synthetic set with raw frames + RMBG masks."""
    raw_dir = set_dir / "raw"
    rmbg_dir = set_dir / "bgremoved_each" / "_alpha_only"
    logs = set_dir / "logs"
    for d in (raw_dir, rmbg_dir, logs):
        d.mkdir(parents=True, exist_ok=True)

    H, W = 64, 64
    for i in range(n_frames):
        # Raw: gradient with a centered light disc.
        bgr = np.full((H, W, 3), 30 + i * 5, dtype=np.uint8)
        cv2.circle(bgr, (W // 2, H // 2), 18, (180, 180, 180), -1)
        cv2.imwrite(str(raw_dir / f"IMG_{i:04d}.jpeg"), bgr)
        # RMBG hard mask: white disc on black.
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.circle(mask, (W // 2, H // 2), 18, 255, -1)
        cv2.imwrite(str(rmbg_dir / f"IMG_{i:04d}.png"), mask)

    manifest = {
        "piece": "synthetic",
        "set": "test-set",
        "version": "v1",
        "rotation": 0,
        "features": [],
        "stages": {"02_bgremove": {"status": "complete"}},
    }
    (set_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


@pytest.mark.fast
def test_module_imports() -> None:
    """Bare-import smoke test — catches syntax errors and broken top-level
    imports without needing the model to load."""
    mod = _load_module()
    assert hasattr(mod, "main")
    assert hasattr(mod, "_stub_refine")
    assert hasattr(mod, "_BiRefNetSession")


@pytest.mark.fast
def test_stub_refine_contract(tmp_path: Path) -> None:
    """``_stub_refine`` returns a uint8 array with the same shape as input."""
    mod = _load_module()
    mask = np.zeros((128, 96), dtype=np.uint8)
    cv2.circle(mask, (48, 64), 30, 255, -1)
    refined = mod._stub_refine(mask)
    assert refined.shape == mask.shape
    assert refined.dtype == np.uint8
    # Stub feathers the boundary, so there must be intermediate values.
    assert refined.min() == 0
    assert refined.max() <= 255
    # Should have some soft intermediate values (the feather).
    assert ((refined > 0) & (refined < 255)).any(), "feather should produce mid-values"


@pytest.mark.fast
def test_main_stub_mode_records_manifest(tmp_path: Path) -> None:
    """End-to-end main() in --stub mode writes refined alphas + manifest."""
    mod = _load_module()
    set_dir = tmp_path / "piece" / "set"
    _make_synthetic_set(set_dir, n_frames=3)

    rc = mod.main(str(set_dir), force=True, stub=True)
    assert rc == 0

    # Refined outputs exist with the same dims as the inputs.
    in_dir = set_dir / "bgremoved_each" / "_alpha_only"
    out_dir = set_dir / "bgremoved_each" / "_alpha_birefnet"
    for inp in in_dir.glob("*.png"):
        outp = out_dir / inp.name
        assert outp.exists(), f"missing refined: {outp}"
        a = cv2.imread(str(inp), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(outp), cv2.IMREAD_GRAYSCALE)
        assert a.shape == b.shape
        assert b.dtype == np.uint8

    # Manifest stage 02b recorded.
    m = json.loads((set_dir / "manifest.json").read_text())
    stage = m["stages"]["02b_birefnet_refine"]
    assert stage["status"] == "complete"
    assert "stub_mode=True" in stage["notes"]


@pytest.mark.fast
def test_main_idempotent_without_force(tmp_path: Path) -> None:
    """A second invocation without --force is a no-op."""
    mod = _load_module()
    set_dir = tmp_path / "piece" / "set"
    _make_synthetic_set(set_dir, n_frames=2)
    assert mod.main(str(set_dir), force=True, stub=True) == 0
    assert mod.main(str(set_dir), force=False, stub=True) == 0
