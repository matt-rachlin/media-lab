"""Geometry & EXIF primitives — see CATALOG.md §1."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def inspect_metadata(path: str | Path) -> dict:
    """Read EXIF + ICC + dimensions. Returns a dict with the keys CATALOG promises."""
    path = Path(path)
    with Image.open(path) as im:
        w, h = im.size
        exif = im.getexif() or {}
        orientation = int(exif.get(0x0112, 1)) if exif else 1
        icc = im.info.get("icc_profile")
        icc_present = bool(icc)
        make = exif.get(0x010F)
        model = exif.get(0x0110)
        camera = f"{make} {model}".strip() if (make or model) else None
        exif_datetime = exif.get(0x0132)
    return {
        "path": str(path),
        "width": w,
        "height": h,
        "megapixels": round(w * h / 1_000_000, 2),
        "exif_orientation": orientation,
        "icc_present": icc_present,
        "camera": camera,
        "exif_datetime": exif_datetime,
        "bytes": path.stat().st_size if path.exists() else None,
    }


def exif_transpose_inplace(bgr: np.ndarray, orientation: int) -> np.ndarray:
    """Apply EXIF orientation (1..8) to a BGR uint8 array. Returns oriented copy."""
    if orientation == 1:
        return bgr.copy()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    # Synthesise an EXIF dict with just the orientation tag, then transpose.
    exif = im.getexif()
    exif[0x0112] = orientation
    im.info["exif"] = exif.tobytes()
    im2 = ImageOps.exif_transpose(im)
    return cv2.cvtColor(np.asarray(im2), cv2.COLOR_RGB2BGR)


def rotate_n90(bgr: np.ndarray, k: int) -> np.ndarray:
    """Rotate by k×90° CCW. k may be negative; mod 4."""
    k = int(k) % 4
    if k == 0:
        return bgr.copy()
    return np.rot90(bgr, k=k).copy()


def rotate_arbitrary(
    bgr: np.ndarray, degrees: float, bg: tuple[int, int, int] = (0, 0, 0)
) -> np.ndarray:
    """Rotate by arbitrary degrees with Lanczos resampling; expands canvas."""
    if abs(degrees) < 1e-6:
        return bgr.copy()
    h, w = bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    m = cv2.getRotationMatrix2D((cx, cy), degrees, 1.0)
    # Expand canvas to fit rotated content.
    cos_a, sin_a = abs(m[0, 0]), abs(m[0, 1])
    new_w = int(h * sin_a + w * cos_a + 0.5)
    new_h = int(h * cos_a + w * sin_a + 0.5)
    m[0, 2] += (new_w / 2.0) - cx
    m[1, 2] += (new_h / 2.0) - cy
    return cv2.warpAffine(
        bgr, m, (new_w, new_h), flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT, borderValue=bg,
    )


def resize_lanczos(bgr: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    """Lanczos-4 resize to exact dimensions."""
    if dst_w <= 0 or dst_h <= 0:
        raise ValueError(f"dst_w and dst_h must be positive (got {dst_w}, {dst_h})")
    return cv2.resize(bgr, (dst_w, dst_h), interpolation=cv2.INTER_LANCZOS4)


def resize_longest_edge(bgr: np.ndarray, target_px: int) -> np.ndarray:
    """Scale so the longest edge equals `target_px`, preserving aspect ratio."""
    if target_px <= 0:
        raise ValueError(f"target_px must be positive (got {target_px})")
    h, w = bgr.shape[:2]
    if max(h, w) == target_px:
        return bgr.copy()
    scale = target_px / max(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    interp = cv2.INTER_LANCZOS4 if scale < 1.0 else cv2.INTER_LANCZOS4
    return cv2.resize(bgr, (new_w, new_h), interpolation=interp)


def crop_rect(bgr: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Crop a rectangular region. Clips to image bounds."""
    H, W = bgr.shape[:2]
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(W, int(x + w))
    y1 = min(H, int(y + h))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"empty crop: {(x, y, w, h)} on {(H, W)}")
    return bgr[y0:y1, x0:x1].copy()


def crop_from_mask(
    bgr: np.ndarray, mask: np.ndarray, pad_pct: float = 0.05
) -> np.ndarray:
    """Crop to the mask bounding box plus padding. mask: uint8, non-zero = subject."""
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D (got shape {mask.shape})")
    ys, xs = np.nonzero(mask > 0)
    if xs.size == 0:
        return bgr.copy()
    H, W = bgr.shape[:2]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    pad_w = int(round((x1 - x0) * pad_pct))
    pad_h = int(round((y1 - y0) * pad_pct))
    x0 = max(0, x0 - pad_w)
    y0 = max(0, y0 - pad_h)
    x1 = min(W - 1, x1 + pad_w)
    y1 = min(H - 1, y1 + pad_h)
    return bgr[y0 : y1 + 1, x0 : x1 + 1].copy()
