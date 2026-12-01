#!/usr/bin/env python3
"""Inspect a frame or directory: EXIF, dims, mean luma, sharpness, chroma, bucket.

Classification buckets (matches legacy 02_pipeline classification):
  dark_bg, mid_bg, colored_light, uv, white_bg

CLI:
  python inspect.py <frame-or-dir> [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.colorspaces import bgr_to_oklch  # noqa: E402
from shared.io import iter_image_files, read_image  # noqa: E402
from shared.metrics import chroma_p95, mean_luma, tenengrad  # noqa: E402


def read_exif(path: Path) -> dict:
    """Read minimal EXIF: ISO, shutter, fnumber, exposure_bias, datetime, white_balance."""
    out: dict = {}
    try:
        img = Image.open(path)
        exif_data = img._getexif() if hasattr(img, "_getexif") else None
        if exif_data is None:
            return out
        for tag, val in exif_data.items():
            name = ExifTags.TAGS.get(tag, str(tag))
            if name in (
                "ISOSpeedRatings",
                "ExposureTime",
                "FNumber",
                "ExposureBiasValue",
                "DateTimeOriginal",
                "WhiteBalance",
                "Flash",
                "FocalLength",
            ):
                if hasattr(val, "numerator"):
                    val = float(val.numerator) / max(float(val.denominator), 1e-9)
                out[name] = val
    except Exception as e:
        out["_exif_error"] = str(e)
    return out


def classify_bucket(bgr_u8: np.ndarray) -> str:
    """Heuristic bucket classification.

    UV: dominant blue/violet hue + low overall luma.
    dark_bg: image mean luma low (corners dark).
    white_bg: corners near saturated white.
    colored_light: high chroma in overall image (not just subject).
    mid_bg: everything else (grayish/neutral mid background).
    """
    H, W = bgr_u8.shape[:2]
    corners = np.concatenate([
        bgr_u8[: H // 8, : W // 8].reshape(-1, 3),
        bgr_u8[: H // 8, -W // 8 :].reshape(-1, 3),
        bgr_u8[-H // 8 :, : W // 8].reshape(-1, 3),
        bgr_u8[-H // 8 :, -W // 8 :].reshape(-1, 3),
    ])
    corner_mean = corners.mean(axis=0)
    corner_lum = float(corner_mean.mean())

    full_lum = mean_luma(bgr_u8)
    oklch = bgr_to_oklch(bgr_u8.astype(np.float32) / 255.0)
    C = oklch[..., 1]
    h = oklch[..., 2]
    full_chroma_p95 = float(np.percentile(C, 95))
    # UV detection: blue/violet hue (h in [-pi*0.9, -pi*0.4] roughly) + high chroma
    # OKLab blue is in negative-b territory; in OKLCh, blue h ~ -1.6 to -2.5 rad
    if full_lum < 60 and full_chroma_p95 > 0.06:
        # Test if dominant chroma is in blue-violet
        high_c = C > np.percentile(C, 90)
        if high_c.sum() > 0:
            mean_h = float(np.mean(h[high_c]))
            if -2.7 < mean_h < -1.3:
                return "uv"
    if corner_lum < 30:
        return "dark_bg"
    if corner_lum > 220:
        return "white_bg"
    if full_chroma_p95 > 0.12 and corner_lum > 80:
        return "colored_light"
    return "mid_bg"


def inspect_one(path: Path) -> dict:
    bgr = read_image(path)
    H, W = bgr.shape[:2]
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    oklch = bgr_to_oklch(bgr.astype(np.float32) / 255.0)
    C = oklch[..., 1]
    h = oklch[..., 2]
    # dominant chroma: weighted hue mean over high-chroma pixels
    high_c = C > np.percentile(C, 90)
    dom_hue_rad = float(np.mean(h[high_c])) if high_c.any() else 0.0
    return {
        "path": str(path),
        "dims": [int(W), int(H)],
        "channels": int(bgr.shape[2]),
        "exif": read_exif(path),
        "mean_luma": round(float(g.mean()), 2),
        "tenengrad": round(tenengrad(bgr), 2),
        "chroma_p95": round(chroma_p95(bgr), 4),
        "dominant_hue_rad": round(dom_hue_rad, 3),
        "bucket": classify_bucket(bgr),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", help="frame file or directory")
    ap.add_argument("--json", action="store_true", help="emit JSON")
    args = ap.parse_args()

    p = Path(args.path)
    if not p.exists():
        print(f"error: not found: {p}", file=sys.stderr)
        return 1

    results = []
    if p.is_dir():
        files = iter_image_files(p)
        for f in files:
            try:
                results.append(inspect_one(f))
            except Exception as e:
                results.append({"path": str(f), "error": str(e)})
    else:
        results.append(inspect_one(p))

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            if "error" in r:
                print(f"{r['path']}: ERROR {r['error']}")
                continue
            print(
                f"{r['path']}  {r['dims'][0]}×{r['dims'][1]}  "
                f"luma={r['mean_luma']:.1f}  ten={r['tenengrad']:.1f}  "
                f"chroma_p95={r['chroma_p95']:.3f}  bucket={r['bucket']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
