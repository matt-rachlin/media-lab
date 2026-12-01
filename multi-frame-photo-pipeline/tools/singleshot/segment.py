"""Segmentation & compositing primitives — see CATALOG.md §6.

bg_remove_rmbg is a stub that loads RMBG-2.0 lazily via huggingface_hub if available.
If the model can't load (no transformers / no GPU / no cache), it falls back to a
deterministic "Otsu on saturation" pseudo-mask so the rest of the pipeline can
run in tests/CI. The stub is marked clearly so callers know it isn't the real
production segmentation.
"""
from __future__ import annotations

from typing import Literal

import cv2
import numpy as np


def composite_on_color(
    bgr: np.ndarray, alpha: np.ndarray, bg_color: tuple[int, int, int] = (255, 255, 255)
) -> np.ndarray:
    """Alpha-composite BGR over a solid bg_color (BGR uint8)."""
    if alpha.shape[:2] != bgr.shape[:2]:
        raise ValueError(
            f"alpha shape {alpha.shape} != bgr shape {bgr.shape[:2]}"
        )
    a = alpha.astype(np.float32) / 255.0
    if a.ndim == 2:
        a = a[..., None]
    bg = np.full_like(bgr, bg_color, dtype=np.uint8)
    out = bgr.astype(np.float32) * a + bg.astype(np.float32) * (1.0 - a)
    return out.clip(0, 255).astype(np.uint8)


def composite_transparent(bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Stack BGR + alpha into BGRA uint8 for transparent PNG output."""
    if alpha.shape[:2] != bgr.shape[:2]:
        raise ValueError(
            f"alpha shape {alpha.shape} != bgr shape {bgr.shape[:2]}"
        )
    bgra = np.dstack([bgr, alpha.astype(np.uint8)])
    return bgra


def bg_remove_fallback_saturation(bgr: np.ndarray) -> np.ndarray:
    """Quick non-AI fallback: Otsu threshold on HSV saturation.

    Decent for high-saturation subjects on neutral backgrounds; bad for
    low-saturation subjects (white glass on white bg). Only used when RMBG
    isn't available. Returns uint8 alpha [0, 255].
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[..., 1]
    _, mask = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Light cleanup: close small holes, then feather.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.5)
    return mask


def bg_remove_rmbg(bgr: np.ndarray, fallback: bool = True) -> tuple[np.ndarray, str]:
    """Run RMBG-2.0 on BGR uint8. Returns (alpha_u8, source: 'rmbg' | 'fallback').

    Lazy-imports torch + transformers. Loads the model cached by HF Hub.
    """
    try:  # heavy imports kept lazy so pure-CPU tests don't pay the cost
        import torch
        from transformers import AutoModelForImageSegmentation
        from torchvision import transforms
        from PIL import Image
    except ImportError:
        if not fallback:
            raise
        return bg_remove_fallback_saturation(bgr), "fallback"

    try:
        model = AutoModelForImageSegmentation.from_pretrained(
            "briaai/RMBG-2.0", trust_remote_code=True
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
    except Exception:  # pragma: no cover - model unavailable
        if not fallback:
            raise
        return bg_remove_fallback_saturation(bgr), "fallback"

    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    tfm = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    with torch.no_grad():
        x = tfm(pil).unsqueeze(0).to(device)
        with torch.cuda.amp.autocast(enabled=(device == "cuda")):
            preds = model(x)[-1].sigmoid().cpu()
    pred = preds[0].squeeze().numpy()  # 1024×1024 float [0,1]
    alpha = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha_u8 = (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    return alpha_u8, "rmbg"
