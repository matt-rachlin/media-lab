#!/usr/bin/env python3
"""Per-frame and per-region metric primitives.

Canonical metric conventions (legacy compatible):
  - Tenengrad: sqrt(sx^2 + sy^2) where sx, sy = Sobel(gray, ksize=3); reported as
    the mean over a mask region (default: subject silhouette). Higher = sharper.
  - chroma_p95: 95th percentile of OKLab chroma C = sqrt(a^2 + b^2) over a mask.
  - opal_score (canonical): chroma_p95 * (1 - |luma - 130| / 130), with luma in
    [0, 255]. Picks frames that are simultaneously chromatic AND mid-luminance.
  - Forstner coherence: ratio of large to small eigenvalue of the structure
    tensor; high = locally directional edge; low = isotropic/textured.
  - exposure_score: Gaussian centered on L=0.5 (OKLab) with sigma=0.2.
"""
from __future__ import annotations

import cv2
import numpy as np

from .colorspaces import bgr_to_oklab, chroma_map


def tenengrad(bgr_u8: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean Sobel gradient magnitude over `mask` (or whole image)."""
    g = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(sx * sx + sy * sy)
    if mask is None:
        return float(grad.mean())
    m = mask if mask.dtype == bool else mask > 0
    if m.sum() == 0:
        return 0.0
    return float(grad[m].mean())


def tenengrad_map(bgr_u8: np.ndarray, blur_sigma: float = 2.0) -> np.ndarray:
    """Per-pixel local-sharpness map (Laplacian magnitude blurred by sigma)."""
    g = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    return cv2.GaussianBlur(lap, (0, 0), sigmaX=blur_sigma).astype(np.float32)


def forstner_coherence(
    bgr_u8: np.ndarray, sigma: float = 1.5, mask: np.ndarray | None = None
) -> float:
    """Mean coherence (ratio of structure-tensor eigenvalues) over mask.

    coherence = (lambda1 - lambda2) / (lambda1 + lambda2 + eps)
    1.0 = perfectly directional, 0.0 = isotropic.
    """
    g = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    Ix = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    Jxx = cv2.GaussianBlur(Ix * Ix, (0, 0), sigmaX=sigma)
    Jyy = cv2.GaussianBlur(Iy * Iy, (0, 0), sigmaX=sigma)
    Jxy = cv2.GaussianBlur(Ix * Iy, (0, 0), sigmaX=sigma)
    tr = Jxx + Jyy
    det = Jxx * Jyy - Jxy * Jxy
    disc = np.sqrt(np.maximum(tr * tr / 4.0 - det, 0.0))
    l1 = tr / 2.0 + disc
    l2 = tr / 2.0 - disc
    coh = (l1 - l2) / (l1 + l2 + 1e-9)
    if mask is None:
        return float(coh.mean())
    m = mask if mask.dtype == bool else mask > 0
    if m.sum() == 0:
        return 0.0
    return float(coh[m].mean())


def chroma_p95(bgr_u8: np.ndarray, mask: np.ndarray | None = None) -> float:
    """95th percentile of OKLab chroma over mask."""
    c = chroma_map(bgr_u8)
    if mask is None:
        return float(np.percentile(c, 95))
    m = mask if mask.dtype == bool else mask > 0
    if m.sum() == 0:
        return 0.0
    return float(np.percentile(c[m], 95))


def chroma_mean(bgr_u8: np.ndarray, mask: np.ndarray | None = None) -> float:
    c = chroma_map(bgr_u8)
    if mask is None:
        return float(c.mean())
    m = mask if mask.dtype == bool else mask > 0
    if m.sum() == 0:
        return 0.0
    return float(c[m].mean())


def mean_luma(bgr_u8: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean grayscale luma in [0, 255] over mask."""
    g = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if mask is None:
        return float(g.mean())
    m = mask if mask.dtype == bool else mask > 0
    if m.sum() == 0:
        return 0.0
    return float(g[m].mean())


def opal_score(bgr_u8: np.ndarray, opal_mask: np.ndarray) -> float:
    """Canonical opal_score: chroma_p95 * (1 - |luma - 130| / 130).

    `opal_mask` is the opal-cabochon region. Luma is computed in [0, 255].
    """
    m = opal_mask if opal_mask.dtype == bool else opal_mask > 0
    if m.sum() == 0:
        return 0.0
    c_p95 = chroma_p95(bgr_u8, m)
    luma = mean_luma(bgr_u8, m)
    luma_weight = max(0.0, 1.0 - abs(luma - 130.0) / 130.0)
    return float(c_p95 * luma_weight)


def exposure_score(bgr_u8: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Gaussian on OKLab L centered at 0.5, sigma=0.2. Normalized to peak=1.0."""
    bgr_f = bgr_u8.astype(np.float32) / 255.0
    L = bgr_to_oklab(bgr_f)[..., 0].astype(np.float32)
    w = np.exp(-0.5 * ((L - 0.5) / 0.20) ** 2)
    if mask is None:
        return float(w.mean())
    m = mask if mask.dtype == bool else mask > 0
    if m.sum() == 0:
        return 0.0
    return float(w[m].mean())


def edge_contrast(bgr_u8: np.ndarray, boundary_mask: np.ndarray) -> float:
    """Mean gradient along boundary (silhouette dilation - erosion)."""
    return tenengrad(bgr_u8, boundary_mask)


def dynamic_range(bgr_u8: np.ndarray, mask: np.ndarray | None = None) -> float:
    """p99 - p1 of luma over mask."""
    g = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    arr = g if mask is None else g[mask if mask.dtype == bool else mask > 0]
    if arr.size == 0:
        return 0.0
    return float(np.percentile(arr, 99) - np.percentile(arr, 1))
