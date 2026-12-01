#!/usr/bin/env python3
"""Local Laplacian Filter — edge-aware detail/tonal manipulation.

Implements Paris, Hasinoff, Kautz "Local Laplacian Filters: Edge-aware Image
Processing with a Laplacian Pyramid" (SIGGRAPH 2011) using the fast
discretized-intensity approximation from Aubry et al. "Fast Local Laplacian
Filters" (TOG 2014).

Motivation
----------
USM > 0.30 is banned (halos at high-contrast edges). Local Laplacian Filter is
edge-aware by construction: detail is selectively boosted only when the local
remap window stays close to the level's reference intensity. Halos that USM
generates at strong edges are absent.

Two modes
---------
* sharpen — alpha < 1 enhances detail (default mapping: strength 0..1 → alpha 1..0.2)
* tonemap — beta > 1 enhances tonal contrast

Color handling
--------------
For RGB inputs we operate on YCrCb luma (Y) only, then re-merge. This avoids
hue shift that comes from independent per-channel processing.

References
----------
Paris, Hasinoff, Kautz, SIGGRAPH 2011.
Aubry, Paris, Hasinoff, Kautz, Durand, TOG 2014.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from .lap_pyramid import (
    gaussian_pyramid,
    laplacian_pyramid,
    reconstruct_from_laplacian,
)

# ---------------------------------------------------------------------------
# Remapping function (Paris 2011, Eq. 3-4)
# ---------------------------------------------------------------------------


def _remap(values: np.ndarray, g0: float, sigma_r: float, alpha: float, beta: float) -> np.ndarray:
    """Paris 2011 remapping function.

    For pixels within sigma_r of the level reference g0 (the "detail" regime),
    apply the alpha (detail) transform: residual^alpha modulation.
    For pixels outside sigma_r (the "edge" regime), apply the beta (tonal)
    transform: linear scale of the offset.
    """
    diff = values - g0
    abs_diff = np.abs(diff)
    sign = np.sign(diff)

    # Detail regime |diff| <= sigma_r
    detail = g0 + sign * sigma_r * np.power(abs_diff / sigma_r + 1e-12, alpha)
    # Edge regime |diff| > sigma_r
    edge = g0 + sign * (beta * (abs_diff - sigma_r) + sigma_r)

    return np.where(abs_diff <= sigma_r, detail, edge).astype(np.float32)


# ---------------------------------------------------------------------------
# Core algorithm (fast approximation via discretized intensity samples)
# ---------------------------------------------------------------------------


def _local_laplacian_single(
    luma: np.ndarray,
    sigma_r: float,
    alpha: float,
    beta: float,
    n_levels: int,
    n_samples: int,
) -> np.ndarray:
    """Fast Local Laplacian on a single-channel float32 image in [0,1].

    Build n_samples remapped Laplacian pyramids at uniformly spaced reference
    intensities; for each level pixel select via linear interpolation in g0.
    """
    luma = luma.astype(np.float32)
    # Gaussian pyramid of the input (provides per-level reference values g0).
    gp_in = gaussian_pyramid(luma, n_levels)

    # Sample intensities across [0, 1].
    samples = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)

    # Build one Laplacian pyramid per sample.
    sample_lps = []
    for g0 in samples:
        remapped = _remap(luma, float(g0), sigma_r, alpha, beta)
        sample_lps.append(laplacian_pyramid(remapped, n_levels))

    # For each level, interpolate between adjacent sample pyramids based on
    # the input's Gaussian-pyramid value at that level (Aubry 2014 §3.1).
    out_lp = []
    for lvl in range(n_levels):
        g = gp_in[lvl]
        # Clamp to [0,1] (the input may have been remapped slightly out of range
        # for synthetic test data).
        g_c = np.clip(g, 0.0, 1.0)
        # Lower sample index and fractional weight.
        idx_f = g_c * (n_samples - 1)
        idx_lo = np.floor(idx_f).astype(np.int32)
        idx_lo = np.clip(idx_lo, 0, n_samples - 2)
        idx_hi = idx_lo + 1
        t = (idx_f - idx_lo).astype(np.float32)

        # Gather the Laplacian residual at this level from each candidate sample
        # pyramid. We build an (n_samples, H, W) stack for the level, then index.
        stack = np.stack([lp[lvl] for lp in sample_lps], axis=0)
        H, W = g.shape[:2]
        # Advanced indexing per pixel.
        rows = np.arange(H)[:, None]
        cols = np.arange(W)[None, :]
        lo_vals = stack[idx_lo, rows, cols]
        hi_vals = stack[idx_hi, rows, cols]
        out_lp.append((1.0 - t) * lo_vals + t * hi_vals)

    return reconstruct_from_laplacian(out_lp)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def local_laplacian(
    image: np.ndarray,
    sigma_r: float,
    alpha: float,
    beta: float = 1.0,
    n_levels: int = 8,
    quality: Literal["fast", "reference"] = "fast",
    luma_only: bool = True,
) -> np.ndarray:
    """Local Laplacian Filter (Paris 2011).

    Parameters
    ----------
    image : numpy array, uint8 or float32 in [0,1]. Grayscale (H,W) or color (H,W,3).
    sigma_r : range parameter — detail/edge split threshold in luma units.
    alpha : detail manipulation. alpha < 1 = sharpen, alpha > 1 = smooth detail.
    beta : tonal manipulation. beta > 1 = boost contrast at edges, < 1 = compress.
    n_levels : Laplacian pyramid depth. 8 is plenty for 4032×3024.
    quality : "fast" uses 8 discrete intensity samples; "reference" uses 16.
    luma_only : for 3-channel inputs, process YCrCb luma only (avoids hue shift).

    Returns
    -------
    Same shape and dtype as the input.
    """
    is_uint8 = image.dtype == np.uint8
    if is_uint8:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)

    n_samples = 16 if quality == "reference" else 8

    if img.ndim == 2:
        out = _local_laplacian_single(img, sigma_r, alpha, beta, n_levels, n_samples)
    elif img.ndim == 3 and img.shape[2] == 3:
        if luma_only:
            # OpenCV uses BGR; convert to YCrCb to extract Y.
            bgr_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
            ycrcb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2YCrCb).astype(np.float32) / 255.0
            y_new = _local_laplacian_single(
                ycrcb[..., 0], sigma_r, alpha, beta, n_levels, n_samples
            )
            ycrcb[..., 0] = np.clip(y_new, 0.0, 1.0)
            out_u8 = cv2.cvtColor(
                np.clip(ycrcb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR
            )
            out = out_u8.astype(np.float32) / 255.0
        else:
            channels = [
                _local_laplacian_single(
                    img[..., c], sigma_r, alpha, beta, n_levels, n_samples
                )
                for c in range(3)
            ]
            out = np.stack(channels, axis=-1)
    else:
        raise ValueError(f"unsupported image shape: {image.shape}")

    out = np.clip(out, 0.0, 1.0)
    if is_uint8:
        return (out * 255.0 + 0.5).astype(np.uint8)
    return out.astype(np.float32)


def local_laplacian_sharpen(
    image: np.ndarray, strength: float = 0.5, sigma_r: float = 0.4, n_levels: int = 8
) -> np.ndarray:
    """Convenience sharpen wrapper.

    strength ∈ [0, 1] maps to alpha ∈ [1.0, 0.2]. strength=0 is identity.
    Default strength=0.5 (alpha=0.6) is comparable to USM strength≈0.15-0.20.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength == 0.0:
        return image.copy() if isinstance(image, np.ndarray) else image
    alpha = 1.0 - 0.8 * strength  # 1.0 .. 0.2
    return local_laplacian(image, sigma_r=sigma_r, alpha=alpha, beta=1.0, n_levels=n_levels)


def local_laplacian_tonemap(
    image: np.ndarray, beta: float = 1.5, sigma_r: float = 0.3, n_levels: int = 8
) -> np.ndarray:
    """Convenience tonemap wrapper. beta > 1 boosts tonal contrast at edges."""
    return local_laplacian(image, sigma_r=sigma_r, alpha=1.0, beta=beta, n_levels=n_levels)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Local Laplacian Filter sharpen/tonemap.")
    p.add_argument("input", type=Path, help="input image (TIF/PNG/JPG).")
    p.add_argument("output", type=Path, help="output image (TIF/PNG/JPG).")
    p.add_argument("--strength", type=float, default=0.5)
    p.add_argument("--sigma-r", type=float, default=0.4)
    p.add_argument("--beta", type=float, default=1.5)
    p.add_argument("--n-levels", type=int, default=8)
    p.add_argument("--mode", choices=("sharpen", "tonemap"), default="sharpen")
    p.add_argument("--quality", choices=("fast", "reference"), default="fast")
    args = p.parse_args(argv)

    # Lazy import to keep module-load cheap for tests.
    from .io import read_image

    img = read_image(args.input)
    if args.mode == "sharpen":
        out = local_laplacian_sharpen(
            img, strength=args.strength, sigma_r=args.sigma_r, n_levels=args.n_levels
        )
    else:
        out = local_laplacian_tonemap(
            img, beta=args.beta, sigma_r=args.sigma_r, n_levels=args.n_levels
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() in (".tif", ".tiff"):
        from .io import write_tif

        write_tif(args.output, out)
    else:
        cv2.imwrite(str(args.output), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
