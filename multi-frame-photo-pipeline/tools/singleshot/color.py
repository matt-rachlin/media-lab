"""Colour grading helpers — see CATALOG.md §2, §5."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms

from tools.shared.colorspaces import (
    bgr_to_oklch,
    oklch_to_bgr,
)


def detect_color_profile(path: str | Path) -> str:
    """Return one of: 'srgb', 'display_p3', 'adobergb', 'unknown'."""
    path = Path(path)
    with Image.open(path) as im:
        icc = im.info.get("icc_profile")
    if not icc:
        return "unknown"
    try:
        prof = ImageCms.ImageCmsProfile(__import__("io").BytesIO(icc))
        desc = (ImageCms.getProfileDescription(prof) or "").lower()
    except Exception:
        return "unknown"
    if "p3" in desc:
        return "display_p3"
    if "adobe" in desc and "rgb" in desc:
        return "adobergb"
    if "srgb" in desc:
        return "srgb"
    return "unknown"


def saturation_oklch_regional(
    bgr: np.ndarray,
    mask: np.ndarray,
    factor: float,
    *,
    ceiling: float = 1.25,
) -> np.ndarray:
    """Boost OKLCh chroma inside `mask` by `factor` (1.0 = identity).

    Per workspace policy: absolute ceiling +25% (factor ≤ 1.25).
    Pixels outside mask are unchanged.
    """
    if factor < 0:
        raise ValueError(f"factor must be >= 0 (got {factor})")
    if factor > ceiling:
        factor = ceiling
    if abs(factor - 1.0) < 1e-6:
        return bgr.copy()
    if mask.shape[:2] != bgr.shape[:2]:
        raise ValueError(
            f"mask shape {mask.shape[:2]} != bgr {bgr.shape[:2]}"
        )

    bgr_f = bgr.astype(np.float32) / 255.0
    oklch = bgr_to_oklch(bgr_f)
    # Multiplicative C scaling preserves hue; no need to clamp L.
    oklch[..., 1] *= factor
    out_lin = oklch_to_bgr(oklch)
    out = np.clip(out_lin * 255.0, 0, 255).astype(np.uint8)
    m = (mask > 0).astype(np.float32)
    if m.ndim == 2:
        m = m[..., None]
    blended = bgr.astype(np.float32) * (1.0 - m) + out.astype(np.float32) * m
    return blended.clip(0, 255).astype(np.uint8)


def saturation_oklch_global(bgr: np.ndarray, factor: float = 1.15) -> np.ndarray:
    """Global OKLCh chroma boost, no mask. Absolute ceiling +25%."""
    if factor > 1.25:
        factor = 1.25
    if factor < 0:
        raise ValueError(f"factor must be >= 0 (got {factor})")
    if abs(factor - 1.0) < 1e-6:
        return bgr.copy()
    bgr_f = bgr.astype(np.float32) / 255.0
    oklch = bgr_to_oklch(bgr_f)
    oklch[..., 1] *= factor
    out_lin = oklch_to_bgr(oklch)
    return np.clip(out_lin * 255.0, 0, 255).astype(np.uint8)
