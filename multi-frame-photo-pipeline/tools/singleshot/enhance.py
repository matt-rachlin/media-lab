"""Enhancement primitives — see CATALOG.md §7."""
from __future__ import annotations

import cv2
import numpy as np

USM_MAX_AMOUNT = 0.30  # workspace cap from docs/critical_learnings.md


def sharpen_unsharp(
    bgr: np.ndarray, sigma: float = 1.5, amount: float = 0.25
) -> np.ndarray:
    """Classic unsharp-mask: out = in + amount * (in - blur(in, sigma)).

    `amount` is clipped to [0, USM_MAX_AMOUNT] per workspace policy
    (banned-techniques cap; see docs/critical_learnings.md).
    """
    amount = float(max(0.0, min(amount, USM_MAX_AMOUNT)))
    if amount == 0.0 or sigma <= 0:
        return bgr.copy()
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    diff = bgr.astype(np.float32) - blurred.astype(np.float32)
    out = bgr.astype(np.float32) + amount * diff
    return np.clip(out, 0, 255).astype(np.uint8)


def denoise_bilateral(
    bgr: np.ndarray, d: int = 9, sigma_color: float = 75.0, sigma_space: float = 75.0
) -> np.ndarray:
    """Edge-preserving bilateral denoise. Safe for product photography."""
    return cv2.bilateralFilter(bgr, d, sigma_color, sigma_space)


def denoise_nlm(bgr: np.ndarray, h: float = 10.0, h_color: float = 10.0) -> np.ndarray:
    """Non-local means denoise. CPU implementation; slow on large images."""
    return cv2.fastNlMeansDenoisingColored(bgr, None, h, h_color, 7, 21)


def vignette_radial(
    bgr: np.ndarray,
    inner: float = 0.70,
    outer: float = 1.40,
    strength: float = 0.30,
) -> np.ndarray:
    """Radial darkening. inner/outer are fractions of half-diagonal.

    strength=0 is identity; strength=1 fully darkens at outer radius.
    """
    if strength <= 0:
        return bgr.copy()
    h, w = bgr.shape[:2]
    cy, cx = h / 2.0, w / 2.0
    half_diag = float(np.hypot(cx, cy))
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / half_diag
    # falloff: 1 inside `inner`, smoothly drops to 1-strength at `outer` and beyond
    falloff = np.clip((r - inner) / max(outer - inner, 1e-6), 0.0, 1.0)
    factor = 1.0 - strength * falloff
    factor = factor[..., None].astype(np.float32)
    out = bgr.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)
