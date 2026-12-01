#!/usr/bin/env python3
"""OKLab / OKLCh color-space helpers.

Ported from photo_stack.oklab (Ottosson 2020). Pure NumPy.

Conventions:
  - Input arrays are BGR (OpenCV order), float in [0, 1] (sRGB-encoded).
  - OKLab channels are (L, a, b); OKLCh channels are (L, C, h) with h in radians.
"""
from __future__ import annotations

import numpy as np

M1_LIN_RGB_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
M2_LMS_CR_TO_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)
M1_INV = np.linalg.inv(M1_LIN_RGB_TO_LMS).astype(np.float64)
M2_INV = np.linalg.inv(M2_LMS_CR_TO_OKLAB).astype(np.float64)


def srgb_to_linear01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    low = x / 12.92
    safe = np.maximum(x + 0.055, 0.0) / 1.055
    high = np.power(safe, 2.4)
    return np.where(x <= 0.04045, low, high)


def linear_to_srgb01(x: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    low = 12.92 * x
    high = 1.055 * np.power(x, 1.0 / 2.4) - 0.055
    return np.where(x <= 0.0031308, low, high)


def bgr_to_oklab(bgr_float_0_1: np.ndarray) -> np.ndarray:
    """BGR float [0,1] (sRGB) -> OKLab. Channel order (L, a, b)."""
    arr = np.asarray(bgr_float_0_1, dtype=np.float64)
    rgb = arr[..., ::-1]
    lin = srgb_to_linear01(rgb)
    lms = lin @ M1_LIN_RGB_TO_LMS.T
    lms_cr = np.cbrt(lms)
    lab = lms_cr @ M2_LMS_CR_TO_OKLAB.T
    return lab


def oklab_to_bgr(oklab: np.ndarray) -> np.ndarray:
    """OKLab -> BGR float [0,1] (sRGB)."""
    arr = np.asarray(oklab, dtype=np.float64)
    lms_cr = arr @ M2_INV.T
    lms = lms_cr ** 3
    lin = lms @ M1_INV.T
    rgb = linear_to_srgb01(lin)
    bgr = rgb[..., ::-1]
    return np.clip(bgr, 0.0, 1.0)


def bgr_to_oklch(bgr_float_0_1: np.ndarray) -> np.ndarray:
    """BGR float [0,1] -> OKLCh. (L, C, h) with h in radians."""
    lab = bgr_to_oklab(bgr_float_0_1)
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    C = np.sqrt(a * a + b * b)
    h = np.arctan2(b, a)
    return np.stack([L, C, h], axis=-1)


def oklch_to_bgr(oklch: np.ndarray) -> np.ndarray:
    """OKLCh -> BGR float [0,1]."""
    arr = np.asarray(oklch, dtype=np.float64)
    L = arr[..., 0]
    C = arr[..., 1]
    h = arr[..., 2]
    a = C * np.cos(h)
    b = C * np.sin(h)
    lab = np.stack([L, a, b], axis=-1)
    return oklab_to_bgr(lab)


def oklch_saturation_boost(
    bgr_u8: np.ndarray,
    factor: float,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Multiply OKLCh chroma by `factor` (e.g. 1.08 = +8%).

    factor>1 boosts saturation. If `mask` is provided (float [0,1] or bool),
    the boost is applied only where mask is non-zero, with smooth weighting
    if float.

    Per CLAUDE.md: factor > 1.25 is forbidden (painterly look).
    """
    if factor > 1.25:
        raise ValueError(f"OKLCh chroma boost {factor:.2f} > 1.25 is banned")
    bgr_f = bgr_u8.astype(np.float32) / 255.0
    ok = bgr_to_oklab(bgr_f).astype(np.float32)
    L = ok[..., 0]
    a = ok[..., 1]
    b = ok[..., 2]
    C = np.sqrt(a * a + b * b)
    h = np.arctan2(b, a)
    if mask is None:
        gain = factor
    else:
        if mask.dtype == bool:
            mw = mask.astype(np.float32)
        else:
            mw = np.clip(mask.astype(np.float32), 0.0, 1.0)
        gain = 1.0 + (factor - 1.0) * mw
    C_new = C * gain
    a_new = C_new * np.cos(h)
    b_new = C_new * np.sin(h)
    new_ok = np.stack([L, a_new, b_new], axis=-1).astype(np.float32)
    out = oklab_to_bgr(new_ok) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def chroma_map(bgr_u8: np.ndarray, strip: int = 512) -> np.ndarray:
    """Per-pixel OKLab chroma C = sqrt(a^2 + b^2). Strip-processed for memory."""
    H, W = bgr_u8.shape[:2]
    out = np.empty((H, W), dtype=np.float32)
    for s in range((H + strip - 1) // strip):
        y0 = s * strip
        y1 = min((s + 1) * strip, H)
        ok = bgr_to_oklab(bgr_u8[y0:y1].astype(np.float32) / 255.0).astype(np.float32)
        out[y0:y1] = np.sqrt(ok[..., 1] ** 2 + ok[..., 2] ** 2)
    return out
