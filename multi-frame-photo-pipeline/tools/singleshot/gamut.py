"""Gamut clipping & bit-depth helpers — see CATALOG.md §10."""
from __future__ import annotations

import numpy as np


def gamut_clip_srgb(bgr_f32_linear: np.ndarray) -> np.ndarray:
    """Hard-clip to [0, 1]. Loses gamut data outside sRGB but is safe & fast."""
    return np.clip(bgr_f32_linear, 0.0, 1.0)


def convert_8_to_16(bgr_u8: np.ndarray) -> np.ndarray:
    """Map 8-bit to 16-bit by multiplying by 257 (so 0→0, 255→65535)."""
    if bgr_u8.dtype != np.uint8:
        raise TypeError(f"expected uint8 (got {bgr_u8.dtype})")
    return (bgr_u8.astype(np.uint16) * 257)


def convert_16_to_8(bgr_u16: np.ndarray) -> np.ndarray:
    """Lossy downcast 16→8 via /257 rounding (matches the inverse of convert_8_to_16)."""
    if bgr_u16.dtype != np.uint16:
        raise TypeError(f"expected uint16 (got {bgr_u16.dtype})")
    return ((bgr_u16.astype(np.float32) + 128.0) / 257.0).clip(0, 255).astype(np.uint8)
