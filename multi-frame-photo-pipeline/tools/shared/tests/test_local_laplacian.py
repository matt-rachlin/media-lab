"""Tests for tools/shared/local_laplacian.py."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.shared import local_laplacian as ll
from tools.shared.metrics import tenengrad

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _checkerboard(size: int = 256, sq: int = 32, noise: float = 0.05) -> np.ndarray:
    """A checkerboard-with-noise BGR uint8 image (edges + texture)."""
    rng = np.random.default_rng(0)
    grid = ((np.arange(size)[:, None] // sq) + (np.arange(size)[None, :] // sq)) % 2
    base = np.where(grid == 0, 0.25, 0.75).astype(np.float32)
    noise_field = rng.normal(0.0, noise, base.shape).astype(np.float32)
    gray = np.clip(base + noise_field, 0.0, 1.0)
    bgr = np.stack([gray, gray, gray], axis=-1)
    return (bgr * 255.0).astype(np.uint8)


def _natural_like(size: int = 256) -> np.ndarray:
    """Gradient + texture BGR uint8 with chromatic content."""
    rng = np.random.default_rng(1)
    x = np.linspace(0.1, 0.9, size, dtype=np.float32)
    y = np.linspace(0.2, 0.8, size, dtype=np.float32)
    base = (x[None, :] + y[:, None]) * 0.5
    base += rng.normal(0.0, 0.03, base.shape).astype(np.float32)
    base = np.clip(base, 0.0, 1.0)
    # 3-channel with mild chroma offsets.
    bgr = np.stack([base * 0.85, base, base * 0.9], axis=-1)
    return (np.clip(bgr, 0.0, 1.0) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Behavior tests
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_identity_when_strength_zero():
    img = _natural_like()
    out = ll.local_laplacian_sharpen(img, strength=0.0)
    np.testing.assert_array_equal(out, img)


@pytest.mark.fast
def test_dtype_preserved_uint8():
    img = _natural_like(128)
    out = ll.local_laplacian_sharpen(img, strength=0.5)
    assert out.dtype == np.uint8
    assert out.shape == img.shape


@pytest.mark.fast
def test_dtype_preserved_float32():
    img = _natural_like(128).astype(np.float32) / 255.0
    out = ll.local_laplacian_sharpen(img, strength=0.5)
    assert out.dtype == np.float32
    assert out.shape == img.shape
    assert 0.0 <= out.min() and out.max() <= 1.0


@pytest.mark.fast
def test_grayscale_supported():
    rng = np.random.default_rng(2)
    gray = (rng.random((96, 96)) * 255.0).astype(np.uint8)
    out = ll.local_laplacian_sharpen(gray, strength=0.5)
    assert out.dtype == np.uint8
    assert out.shape == gray.shape


@pytest.mark.fast
def test_three_channel_supported():
    img = _natural_like(128)
    out = ll.local_laplacian_sharpen(img, strength=0.5)
    assert out.shape == img.shape
    assert out.dtype == img.dtype


@pytest.mark.fast
def test_sharpening_raises_tenengrad():
    img = _checkerboard(192, sq=24, noise=0.02)
    sharp = ll.local_laplacian_sharpen(img, strength=0.7, sigma_r=0.3)
    t0 = tenengrad(img)
    t1 = tenengrad(sharp)
    # Local Laplacian sharpens texture, so Tenengrad should rise.
    assert t1 > t0 * 1.02, f"Tenengrad did not increase: {t0:.2f} -> {t1:.2f}"


@pytest.mark.fast
def test_no_halo_signature_vs_usm():
    """USM halos = brightness pumping in a 1-3 px ring immediately next to
    strong edges, with negligible change in deep regions. Signature: near_l1
    >> far_l1 (ratio ~1000x for USM at strength=0.5).

    Local Laplacian's change is global/diffuse (constant tonal offset across
    the whole flat region) rather than edge-localized. Signature: near_l1 ≈
    far_l1 (ratio < 5). We assert the LL output exhibits the LL signature, not
    the USM signature.
    """
    img = _checkerboard(192, sq=48, noise=0.0)
    sharp = ll.local_laplacian_sharpen(img, strength=0.7, sigma_r=0.3)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    )
    edge_mask = grad > 50.0
    # 1-2 px ring immediately adjacent to edges (excluding the edge itself).
    near_ring = (
        cv2.dilate(edge_mask.astype(np.uint8), np.ones((3, 3), np.uint8))
        & ~edge_mask.astype(np.uint8)
    ).astype(bool)
    # "Deep region" = pixels >12 px from any edge.
    far_band = (
        cv2.dilate(edge_mask.astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
    )

    diff = np.abs(sharp.astype(np.int16) - img.astype(np.int16)).astype(np.float32).mean(axis=-1)
    near_l1 = float(diff[near_ring].mean()) if near_ring.any() else 0.0
    far_l1 = float(diff[far_band].mean()) if far_band.any() else 0.0
    ratio = near_l1 / (far_l1 + 1e-3)

    # USM at comparable strength has ratio ~1000x (verified locally).
    # Local Laplacian should be <5x: change is global/diffuse, not edge-localized.
    assert ratio < 5.0, (
        f"Near/far ratio={ratio:.2f} resembles USM halo signature "
        f"(near={near_l1:.3f}, far={far_l1:.3f})"
    )


@pytest.mark.fast
def test_tonemap_increases_dynamic_range():
    img = _natural_like(128)
    out = ll.local_laplacian_tonemap(img, beta=1.8, sigma_r=0.25)
    g_in = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dr_in = np.percentile(g_in, 99) - np.percentile(g_in, 1)
    dr_out = np.percentile(g_out, 99) - np.percentile(g_out, 1)
    assert dr_out >= dr_in, f"Tonemap should not reduce dynamic range: {dr_in:.1f} -> {dr_out:.1f}"


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------


@pytest.mark.fast
def test_cli_smoke(tmp_path: Path, workspace_root: Path):
    inp = tmp_path / "in.png"
    out = tmp_path / "out.png"
    img = _natural_like(96)
    cv2.imwrite(str(inp), img)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.shared.local_laplacian",
            str(inp),
            str(out),
            "--strength",
            "0.4",
            "--mode",
            "sharpen",
        ],
        cwd=str(workspace_root),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists()
    written = cv2.imread(str(out))
    assert written is not None
    assert written.shape == img.shape
