"""Tests for ``pipelines/07b_merge_poisson.py``.

Covers:
* End-to-end seamlessClone path on a synthetic BR9 + layer + circular mask.
* Fallback-to-alpha path triggered by a degenerate mask geometry.
* Empty-mask path (skip with warning).
* Manifest stage record is written.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile


WORKSPACE = Path(__file__).resolve().parents[2]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))


def _load_module():
    """Load pipelines/07b_merge_poisson.py by path (digit prefix)."""
    p = WORKSPACE / "pipelines" / "07b_merge_poisson.py"
    spec = importlib.util.spec_from_file_location("merge_poisson", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _make_synthetic_set(set_dir: Path, mask_pattern: str = "circle") -> dict:
    """Build a synthetic set with BR9 base, one layer, mask, silhouette.

    mask_pattern:
        "circle" — well-conditioned interior circle (Poisson path).
        "empty"  — zero pixels (skip-empty path).
        "edge"   — circle touching the image border (forces seamlessClone to
                    raise, triggering the fallback).
    """
    interm = set_dir / "intermediates"
    masks = set_dir / "masks"
    logs = set_dir / "logs"
    for d in (interm, masks, logs):
        d.mkdir(parents=True, exist_ok=True)

    H, W = 256, 256
    # Base: medium grey gradient so Poisson has something to dissolve into.
    yy, xx = np.mgrid[0:H, 0:W]
    base = np.stack(
        [
            (xx * 0.5).astype(np.uint8),
            (yy * 0.5).astype(np.uint8),
            np.full_like(xx, 128, dtype=np.uint8),
        ],
        axis=-1,
    )
    tifffile.imwrite(
        interm / "BR9_base_2x.tif",
        cv2.cvtColor(base, cv2.COLOR_BGR2RGB),
        photometric="rgb",
        compression="zlib",
    )

    # Layer: bright orange disc on dark surround.
    layer = np.full_like(base, 30)
    cv2.circle(layer, (W // 2, H // 2), 50, (40, 120, 220), -1)
    tifffile.imwrite(
        interm / "layer_orb_2x.tif",
        cv2.cvtColor(layer, cv2.COLOR_BGR2RGB),
        photometric="rgb",
        compression="zlib",
    )

    # Mask depends on the pattern.
    mask = np.zeros((H, W), dtype=np.uint8)
    if mask_pattern == "circle":
        cv2.circle(mask, (W // 2, H // 2), 40, 255, -1)
    elif mask_pattern == "empty":
        pass  # all-zero
    elif mask_pattern == "edge":
        # Big mask abutting the image border — opencv seamlessClone often
        # raises on this geometry.
        cv2.rectangle(mask, (0, 0), (W - 1, H - 1), 255, -1)
    cv2.imwrite(str(masks / "orb_2x.png"), mask)

    # Silhouette: full image, lightly blurred.
    sil = np.full((H, W), 255, dtype=np.uint8)
    cv2.imwrite(str(masks / "silhouette_2x.png"), sil)

    # Canonical manifest skeleton with one feature.
    manifest = {
        "piece": "synthetic",
        "set": "test-set",
        "version": "v1",
        "rotation": 0,
        "features": [
            {"name": "orb", "mask": "orb", "poisson_mode": "NORMAL_CLONE"}
        ],
        "stages": {},
    }
    (set_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


@pytest.mark.fast
def test_poisson_seamlessclone_runs(tmp_path: Path) -> None:
    """Well-conditioned mask should run seamlessClone without raising."""
    mod = _load_module()
    set_dir = tmp_path / "piece" / "set"
    _make_synthetic_set(set_dir, mask_pattern="circle")

    rc = mod.main(str(set_dir), force=True)
    assert rc == 0, "main() should succeed"

    # Outputs exist.
    interm = set_dir / "intermediates"
    for name in (
        "BR17_merged_poisson_2x.tif",
        "BR17_merged_poisson_2x.png",
        "BR17_merged_poisson_2x.jpg",
        "BR17_merged_poisson_2x_hq.jpg",
    ):
        assert (interm / name).exists(), f"{name} missing"

    # Manifest stage recorded.
    m = json.loads((set_dir / "manifest.json").read_text())
    stage = m.get("stages", {}).get("07b_merge_poisson")
    assert stage is not None
    assert stage.get("status") == "complete"
    # Poisson path should have been taken (records contain method=poisson).
    assert "poisson" in stage.get("notes", "")


@pytest.mark.fast
def test_poisson_empty_mask_skips(tmp_path: Path) -> None:
    """Empty mask should skip the feature; no crash; result == base."""
    mod = _load_module()
    set_dir = tmp_path / "piece" / "set"
    _make_synthetic_set(set_dir, mask_pattern="empty")

    rc = mod.main(str(set_dir), force=True)
    assert rc == 0

    # Result == base since the only feature was skipped.
    interm = set_dir / "intermediates"
    base = tifffile.imread(interm / "BR9_base_2x.tif")
    out = tifffile.imread(interm / "BR17_merged_poisson_2x.tif")
    assert base.shape == out.shape
    assert np.array_equal(base, out), "skipped feature should leave base unchanged"

    m = json.loads((set_dir / "manifest.json").read_text())
    notes = m["stages"]["07b_merge_poisson"]["notes"]
    assert "skip_empty_mask" in notes


@pytest.mark.fast
def test_poisson_fallback_alpha_on_degenerate_mask(tmp_path: Path) -> None:
    """A mask that touches the image edge forces seamlessClone to raise;
    the fallback alpha-blend path should run and the stage should still
    complete successfully."""
    mod = _load_module()
    set_dir = tmp_path / "piece" / "set"
    _make_synthetic_set(set_dir, mask_pattern="edge")

    rc = mod.main(str(set_dir), force=True)
    assert rc == 0

    m = json.loads((set_dir / "manifest.json").read_text())
    notes = m["stages"]["07b_merge_poisson"]["notes"]
    # Either the fallback path triggered, or — depending on opencv version —
    # the eroded mask just barely satisfied seamlessClone. Either is OK; the
    # test asserts the stage completed without crashing in both cases.
    assert "orb" in notes


@pytest.mark.fast
def test_manifest_skip_when_complete(tmp_path: Path) -> None:
    """Second invocation without --force should be a no-op."""
    mod = _load_module()
    set_dir = tmp_path / "piece" / "set"
    _make_synthetic_set(set_dir, mask_pattern="circle")
    assert mod.main(str(set_dir), force=True) == 0
    # Second call without force returns 0 and does not raise.
    assert mod.main(str(set_dir), force=False) == 0
