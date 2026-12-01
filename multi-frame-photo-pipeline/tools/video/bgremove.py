"""Background removal for video frames.

Wraps RMBG-2.0 (briaai/RMBG-2.0). Model is loaded lazily on first call.
The heavy lifting lives in mcam's bgremove module; this thin wrapper
keeps the video toolkit's API focused (single frame RGB in, RGBA out).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _load_rmbg(device: str = "auto", lowvram: bool = False):
    """Load and cache the RMBG-2.0 model. Prefers mcam's implementation."""
    # Try the canonical mcam location first (later this will resolve once
    # multi-frame-photo-pipeline's mcam package is in place).
    try:
        from mfpp_apps.mcam import bgremove as _mc  # type: ignore
        return ("mcam", _mc.load_model(device=device, lowvram=lowvram))
    except Exception:
        pass
    # Fallback: load directly via transformers (mirrors legacy/remove_bg_glass.py).
    import torch
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    os.environ.setdefault("HF_HOME", str(Path(os.environ.get("TMPDIR", "/tmp")) / "hf-cache"))
    model = AutoModelForImageSegmentation.from_pretrained("briaai/RMBG-2.0", trust_remote_code=True)
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if (device == "auto" and torch.cuda.is_available()) else (device if device != "auto" else "cpu")
    if lowvram:
        # smaller intermediate size
        pass
    model.to(dev).eval()
    transform_image = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return ("direct", (model, transform_image, dev))


def remove_bg(
    rgb: np.ndarray,
    method: str = "rmbg2",
    device: str = "auto",
    lowvram: bool = False,
) -> np.ndarray:
    """Remove background from an RGB uint8 frame. Returns RGBA uint8.

    method='rmbg2' currently the only option. Loads model on first call.
    """
    if method != "rmbg2":
        raise ValueError(f"unsupported method: {method}")

    backend, payload = _load_rmbg(device=device, lowvram=lowvram)
    h, w = rgb.shape[:2]

    if backend == "mcam":
        # mcam.bgremove.predict_mask(rgb) -> float32 [0,1] mask
        mask = payload.predict_mask(rgb)  # type: ignore[attr-defined]
    else:
        import torch
        from PIL import Image
        model, transform_image, dev = payload
        pil = Image.fromarray(rgb, mode="RGB")
        x = transform_image(pil).unsqueeze(0).to(dev)
        with torch.no_grad():
            preds = model(x)[-1].sigmoid().cpu()
        from torchvision import transforms as tvtf
        mask_small = tvtf.ToPILImage()(preds[0].squeeze())
        mask = np.asarray(mask_small.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.0

    alpha = (mask * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
    return np.dstack([rgb, alpha])


def remove_bg_batch(
    frames: list[np.ndarray],
    method: str = "rmbg2",
    device: str = "auto",
    lowvram: bool = False,
) -> list[np.ndarray]:
    """Remove backgrounds from a list of frames. Model is loaded once."""
    return [remove_bg(f, method=method, device=device, lowvram=lowvram) for f in frames]


def composite_on_bg(rgba: np.ndarray, bg_color: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Flatten an RGBA frame onto a solid background. Returns RGB uint8."""
    rgb = rgba[:, :, :3].astype(np.float32)
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    bg = np.array(bg_color, dtype=np.float32)
    bg_arr = np.broadcast_to(bg, rgb.shape)
    out = rgb * a + bg_arr * (1.0 - a)
    return out.clip(0, 255).astype(np.uint8)
