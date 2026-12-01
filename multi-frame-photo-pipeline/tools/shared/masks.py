#!/usr/bin/env python3
"""Mask manipulation helpers.

Conventions:
  - Input masks may be bool, uint8 (0/255), or float [0,1]. Output of helpers is
    documented per-function.
  - Feathered masks are float32 in [0,1] suitable for blending.
"""
from __future__ import annotations

import cv2
import numpy as np


def as_bool(mask: np.ndarray, thresh: int = 127) -> np.ndarray:
    if mask.dtype == bool:
        return mask
    if mask.dtype == np.float32 or mask.dtype == np.float64:
        return mask > 0.5
    return mask > thresh


def as_uint8(mask: np.ndarray) -> np.ndarray:
    if mask.dtype == bool:
        return mask.astype(np.uint8) * 255
    if mask.dtype == np.float32 or mask.dtype == np.float64:
        return np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    return mask.astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill internal holes in a binary mask. Returns bool."""
    m = as_uint8(mask)
    h, w = m.shape
    flood = m.copy()
    flood_filled = np.zeros((h + 2, w + 2), dtype=np.uint8)
    inv = cv2.bitwise_not(flood)
    cv2.floodFill(inv, flood_filled, (0, 0), 0)
    return (m | cv2.bitwise_not(inv)) > 127


def dilate(mask: np.ndarray, k: int) -> np.ndarray:
    """Dilate by a k×k kernel. Returns bool."""
    m = as_uint8(mask)
    if k <= 0:
        return as_bool(m)
    out = cv2.dilate(m, np.ones((k, k), np.uint8))
    return out > 127


def erode(mask: np.ndarray, k: int) -> np.ndarray:
    """Erode by a k×k kernel. Returns bool."""
    m = as_uint8(mask)
    if k <= 0:
        return as_bool(m)
    out = cv2.erode(m, np.ones((k, k), np.uint8))
    return out > 127


def feather(mask: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    """Gaussian-blur mask into float32 [0,1]."""
    m = as_uint8(mask).astype(np.float32) / 255.0
    out = cv2.GaussianBlur(m, (0, 0), sigmaX=float(sigma))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def silhouette_clean(
    mask: np.ndarray, dilate_px: int = 5, fill: bool = True, feather_sigma: float = 0.0
) -> np.ndarray:
    """Standard silhouette cleanup: dilate -> fill holes -> optional feather.

    Returns bool if feather_sigma==0, else float32 [0,1].
    """
    out = dilate(mask, dilate_px) if dilate_px > 0 else as_bool(mask)
    if fill:
        out = fill_holes(out)
    if feather_sigma > 0:
        return feather(out, feather_sigma)
    return out


def boundary_ring(mask: np.ndarray, k: int = 5) -> np.ndarray:
    """Boundary ring = dilate(mask, k) AND NOT erode(mask, k). Returns bool."""
    return dilate(mask, k) & ~erode(mask, k)


def ring_outside(mask: np.ndarray, inner_k: int, outer_k: int) -> np.ndarray:
    """Ring just outside the mask: dilate(outer) AND NOT dilate(inner). Returns bool."""
    inner = dilate(mask, inner_k)
    outer = dilate(mask, outer_k)
    return outer & ~inner


def mask_weighted_blend(
    base_bgr: np.ndarray, overlay_bgr: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Blend overlay onto base where mask is non-zero.

    `mask` can be bool, uint8 (0/255), or float [0,1]. Output dtype matches base.
    """
    if mask.dtype == bool:
        w = mask.astype(np.float32)
    elif mask.dtype == np.uint8:
        w = mask.astype(np.float32) / 255.0
    else:
        w = np.clip(mask.astype(np.float32), 0.0, 1.0)
    w3 = w[..., None]
    out = base_bgr.astype(np.float32) * (1.0 - w3) + overlay_bgr.astype(np.float32) * w3
    if base_bgr.dtype == np.uint8:
        return np.clip(out, 0, 255).astype(np.uint8)
    return out.astype(base_bgr.dtype)


def mask_bbox(mask: np.ndarray, pad: int = 0) -> tuple[int, int, int, int] | None:
    """Return (x0, y0, x1, y1) bounding box of mask, optionally padded."""
    m = as_bool(mask)
    if not m.any():
        return None
    ys, xs = np.where(m)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    H, W = m.shape
    return (
        max(0, x0 - pad),
        max(0, y0 - pad),
        min(W, x1 + pad),
        min(H, y1 + pad),
    )
