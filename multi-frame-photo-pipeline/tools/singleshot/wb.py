"""White-balance primitives — see CATALOG.md §3."""
from __future__ import annotations

import numpy as np


def _apply_gains(bgr: np.ndarray, gains_bgr: np.ndarray) -> np.ndarray:
    out = bgr.astype(np.float32) * gains_bgr.reshape(1, 1, 3)
    return np.clip(out, 0, 255).astype(np.uint8)


def white_balance_gray_world(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply gray-world WB. Returns (corrected_bgr, per-channel gains BGR).

    NOTE: gray-world fails when a strongly-coloured subject dominates the frame
    (typical for pendant photography). Use only as a conservative fallback when
    the image is dominated by truly neutral content, or when comparing against
    iPhone ISP's AWB. See research/findings/SH_color_science.md.
    """
    means = bgr.reshape(-1, 3).mean(axis=0)  # B, G, R
    target = float(means.mean())
    gains = np.where(means > 1e-6, target / means, 1.0).astype(np.float32)
    return _apply_gains(bgr, gains), gains


def white_balance_max_rgb(bgr: np.ndarray, percentile: float = 99.0) -> tuple[np.ndarray, np.ndarray]:
    """Scale each channel so its given percentile maps to 255."""
    flat = bgr.reshape(-1, 3).astype(np.float32)
    p = np.percentile(flat, percentile, axis=0)
    gains = np.where(p > 1e-6, 255.0 / p, 1.0).astype(np.float32)
    return _apply_gains(bgr, gains), gains


def white_balance_neutral_patch(
    bgr: np.ndarray, patch_xywh: tuple[int, int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Use a user-marked neutral patch (a known gray area). Returns (corrected, gains)."""
    x, y, w, h = patch_xywh
    patch = bgr[y : y + h, x : x + w]
    if patch.size == 0:
        raise ValueError(f"empty patch at {patch_xywh}")
    means = patch.reshape(-1, 3).mean(axis=0)
    target = float(means.mean())
    gains = np.where(means > 1e-6, target / means, 1.0).astype(np.float32)
    return _apply_gains(bgr, gains), gains
