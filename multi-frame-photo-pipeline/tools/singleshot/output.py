"""Output bundle writers — see CATALOG.md §9.

Reuses tools.shared.io.write_image_tagged for ICC v4 embedding.
Bundle adds 2048px and 1080-square previews per research/findings/SH_output_formats.md.

`write_image_tagged` from `tools.shared.io` expects:
- RGB layout (NOT BGR — we convert)
- profile_path = absolute path to an .icc file

We resolve the sRGB v4 profile from `data/icc/sRGB_v4_ICC_preference.icc` shipped
with the workspace.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tools.shared.io import write_image_tagged as _write_tagged
from tools.singleshot.geometry import resize_longest_edge

_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
_PROFILES = {
    "srgb": _WORKSPACE_ROOT / "data" / "icc" / "sRGB_v4_ICC_preference.icc",
}


def _resolve_profile(name: str) -> Path:
    p = _PROFILES.get(name.lower())
    if p is None:
        raise ValueError(f"unknown profile {name!r}; known: {list(_PROFILES)}")
    if not p.exists():
        raise FileNotFoundError(f"profile {name} missing at {p}")
    return p


def _write_with_profile(path: Path, bgr_or_bgra: np.ndarray, profile: str = "srgb",
                       quality: int = 95) -> None:
    """Convert BGR(A) → RGB(A) and delegate to write_image_tagged."""
    if bgr_or_bgra.shape[-1] == 4:
        rgb = cv2.cvtColor(bgr_or_bgra, cv2.COLOR_BGRA2RGBA)
    elif bgr_or_bgra.shape[-1] == 3:
        rgb = cv2.cvtColor(bgr_or_bgra, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"unsupported channels: {bgr_or_bgra.shape}")
    _write_tagged(path, rgb, _resolve_profile(profile), quality=quality)


def write_preview_jpeg(
    path: str | Path,
    bgr: np.ndarray,
    longest_edge: int = 1200,
    quality: int = 92,
) -> Path:
    """Resize to `longest_edge` (px) and write JPEG with sRGB v4 ICC."""
    resized = resize_longest_edge(bgr, longest_edge)
    path = Path(path)
    _write_with_profile(path, resized, profile="srgb", quality=quality)
    return path


def write_square_canvas(
    path: str | Path,
    bgr: np.ndarray,
    size_px: int = 1080,
    bg: tuple[int, int, int] = (255, 255, 255),
    quality: int = 90,
) -> Path:
    """Write a centred square-cropped/padded JPEG (Instagram-style)."""
    h, w = bgr.shape[:2]
    scale = size_px / max(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    canvas = np.full((size_px, size_px, 3), bg, dtype=np.uint8)
    y_off = (size_px - new_h) // 2
    x_off = (size_px - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    path = Path(path)
    _write_with_profile(path, canvas, profile="srgb", quality=quality)
    return path


def write_output_bundle(
    out_dir: str | Path,
    base_name: str,
    bgr: np.ndarray,
    *,
    alpha: np.ndarray | None = None,
    profile: str = "srgb",
) -> dict:
    """Write the full default output bundle:

    - `{base}.tif`  (archival, 8-bit sRGB)
    - `{base}.png`  (RGBA if alpha provided, else RGB)
    - `{base}_hq.jpg`  (Q95 full size)
    - `{base}_2048.jpg`  (Q92, 2048 px longest edge)
    - `{base}_1200.jpg`  (Q92, 1200 px longest edge)
    - `{base}_1080sq.jpg`  (Q90, 1080 × 1080 centred)

    Returns {key: path} dict.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    paths["tif"] = out_dir / f"{base_name}.tif"
    _write_with_profile(paths["tif"], bgr, profile=profile)

    if alpha is not None:
        bgra = np.dstack([bgr, alpha])
        paths["png"] = out_dir / f"{base_name}.png"
        _write_with_profile(paths["png"], bgra, profile=profile)
    else:
        paths["png"] = out_dir / f"{base_name}.png"
        _write_with_profile(paths["png"], bgr, profile=profile)

    paths["hq_jpg"] = out_dir / f"{base_name}_hq.jpg"
    _write_with_profile(paths["hq_jpg"], bgr, profile=profile, quality=95)

    paths["jpg_2048"] = write_preview_jpeg(
        out_dir / f"{base_name}_2048.jpg", bgr, longest_edge=2048, quality=92
    )
    paths["jpg_1200"] = write_preview_jpeg(
        out_dir / f"{base_name}_1200.jpg", bgr, longest_edge=1200, quality=92
    )
    paths["jpg_1080sq"] = write_square_canvas(
        out_dir / f"{base_name}_1080sq.jpg", bgr, size_px=1080, quality=90
    )

    return paths
