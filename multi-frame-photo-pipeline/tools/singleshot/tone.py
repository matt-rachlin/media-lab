"""Tone & exposure primitives — see CATALOG.md §4."""
from __future__ import annotations

import cv2
import numpy as np


def _luma(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)[..., 0]


def tone_curve_s(bgr: np.ndarray, strength: float = 0.10) -> np.ndarray:
    """Sine-modulated S-curve on luma. strength=0 is identity.

    Per workspace policy: ``x + strength * sin(2*pi*x) / (2*pi)``.
    """
    if strength == 0:
        return bgr.copy()
    if strength < 0 or strength > 0.30:
        raise ValueError(
            f"strength must be in [0, 0.30] per docs/critical_learnings.md (got {strength})"
        )
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV).astype(np.float32) / 255.0
    y = yuv[..., 0]
    y2 = y + strength * np.sin(2 * np.pi * y) / (2 * np.pi)
    y2 = np.clip(y2, 0.0, 1.0)
    yuv[..., 0] = y2
    yuv = (yuv * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def black_point_p1(bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Subtract the 1st-percentile luma so the darkest pixels reach 0.

    Operates in YUV space on Y only. If mask is provided, percentile is computed
    inside the mask but the subtraction is applied globally.
    """
    luma = _luma(bgr).astype(np.float32)
    if mask is not None:
        m = mask > 0
        if m.sum() == 0:
            return bgr.copy()
        bp = float(np.percentile(luma[m], 1.0))
    else:
        bp = float(np.percentile(luma, 1.0))
    if bp <= 0:
        return bgr.copy()
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV).astype(np.float32)
    yuv[..., 0] = np.clip(yuv[..., 0] - bp, 0, 255)
    yuv = yuv.clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def expose_ev(bgr: np.ndarray, ev: float) -> np.ndarray:
    """Apply exposure compensation in EV (stops). ev=0 is identity.

    Operates in linear light then converts back: out_linear = in_linear * 2^ev.
    """
    if ev == 0:
        return bgr.copy()
    # sRGB approx gamma 2.2 (cheap path; for high precision use colorspaces module).
    linear = (bgr.astype(np.float32) / 255.0) ** 2.2
    linear *= float(2.0 ** ev)
    linear = np.clip(linear, 0.0, 1.0)
    out = (linear ** (1.0 / 2.2)) * 255.0
    return out.clip(0, 255).astype(np.uint8)
