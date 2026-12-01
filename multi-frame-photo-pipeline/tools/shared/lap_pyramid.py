#!/usr/bin/env python3
"""Burt-Adelson Laplacian pyramid blending.

Used by Stage 5 to mix the median (low-frequency, color stability) layer with
the sharpness-softmax (high-frequency, detail) layer without the soft seam the
legacy σ=2 Gaussian split produces.

Why the previous attempt (legacy BR10) failed
---------------------------------------------
BR10 used hand-tuned weights `[0.2, 0.4, 0.6, 0.8, 1.0]` at each level. That is
NOT how Burt-Adelson works: the per-level mask is the weight schedule. At each
pyramid level you blend the two Laplacian residuals using a Gaussian-blurred
mask that has been downsampled to that level. The frequency band naturally
modulates the mask softness — no hand-tuning needed.

References
----------
P. Burt, E. Adelson, "A multiresolution spline with application to image
mosaics" (ACM TOG, 1983). Replicated faithfully here.
"""
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def _to_float32(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.float32:
        return image
    if image.dtype == np.float64:
        return image.astype(np.float32)
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    if image.dtype == np.uint16:
        return image.astype(np.float32) / 65535.0
    return image.astype(np.float32)


def gaussian_pyramid(image: np.ndarray, levels: int = 6) -> list[np.ndarray]:
    """Build a Gaussian pyramid with `levels` entries (level 0 == input scale)."""
    if levels < 1:
        raise ValueError("levels must be >= 1")
    out = [_to_float32(image)]
    for _ in range(levels - 1):
        out.append(cv2.pyrDown(out[-1]))
    return out


def laplacian_pyramid(image: np.ndarray, levels: int = 6) -> list[np.ndarray]:
    """Build a Laplacian pyramid. Last entry holds the residual Gaussian (DC)."""
    gp = gaussian_pyramid(image, levels)
    lp: list[np.ndarray] = []
    for i in range(levels - 1):
        upsampled = cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
        lp.append(gp[i] - upsampled)
    lp.append(gp[-1])
    return lp


def reconstruct_from_laplacian(pyramid: Sequence[np.ndarray]) -> np.ndarray:
    """Invert the Laplacian pyramid back to a full-resolution image."""
    if len(pyramid) == 0:
        raise ValueError("pyramid must be non-empty")
    cur = pyramid[-1]
    for i in range(len(pyramid) - 2, -1, -1):
        cur = cv2.pyrUp(cur, dstsize=(pyramid[i].shape[1], pyramid[i].shape[0])) + pyramid[i]
    return cur


def blend_laplacian(
    image_a: np.ndarray,
    image_b: np.ndarray,
    mask: np.ndarray,
    levels: int = 6,
) -> np.ndarray:
    """Burt-Adelson blend: image_a where mask==1, image_b where mask==0.

    The mask is built into a Gaussian pyramid as a smooth weight schedule.
    Each level blends `lap_a[k] * gp_mask[k] + lap_b[k] * (1 - gp_mask[k])`.

    Parameters
    ----------
    image_a, image_b : same shape, will be promoted to float32 [0,1] if uint8.
    mask : float32 in [0,1] or uint8 in [0,255], same H×W as inputs.
    levels : pyramid depth. 6 covers ~32× scale on typical 24MP frames.

    Returns
    -------
    Blended image, same dtype semantics as the inputs (uint8 in → uint8 out).
    """
    a32 = _to_float32(image_a)
    b32 = _to_float32(image_b)
    if a32.shape != b32.shape:
        raise ValueError(f"shape mismatch: {a32.shape} vs {b32.shape}")
    if mask.dtype == np.uint8:
        m32 = mask.astype(np.float32) / 255.0
    else:
        m32 = mask.astype(np.float32)
    if m32.ndim == 2 and a32.ndim == 3:
        m32 = m32[..., None]
    if m32.shape[:2] != a32.shape[:2]:
        raise ValueError(f"mask shape {m32.shape[:2]} != image {a32.shape[:2]}")

    lp_a = laplacian_pyramid(a32, levels)
    lp_b = laplacian_pyramid(b32, levels)
    # For the mask, build a Gaussian pyramid on the single-channel weight,
    # then broadcast to match channel count.
    if m32.ndim == 3:
        gp_m_singleband = gaussian_pyramid(m32[..., 0], levels)
        gp_m = [g[..., None] for g in gp_m_singleband]
    else:
        gp_m = gaussian_pyramid(m32, levels)

    blended_pyr = []
    for la, lb, gm in zip(lp_a, lp_b, gp_m):
        blended_pyr.append(la * gm + lb * (1.0 - gm))
    out = reconstruct_from_laplacian(blended_pyr)

    if image_a.dtype == np.uint8:
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)
    if image_a.dtype == np.uint16:
        return np.clip(out * 65535.0, 0, 65535).astype(np.uint16)
    return out.astype(image_a.dtype)
