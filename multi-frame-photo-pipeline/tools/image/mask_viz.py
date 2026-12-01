#!/usr/bin/env python3
"""Overlay a mask on a frame at chosen opacity/color.

CLI:
  python mask_viz.py <frame> <mask> [--color R,G,B] [--alpha 0.5] [--out path]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.io import read_image, read_mask  # noqa: E402


def overlay(bgr_u8: np.ndarray, mask_bool: np.ndarray, color_rgb: tuple[int, int, int],
            alpha: float, draw_outline: bool = True) -> np.ndarray:
    if mask_bool.shape != bgr_u8.shape[:2]:
        mask_bool = cv2.resize(
            mask_bool.astype(np.uint8),
            (bgr_u8.shape[1], bgr_u8.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    r, g, b = color_rgb
    color_bgr = np.array([b, g, r], dtype=np.float32)
    out = bgr_u8.astype(np.float32).copy()
    if mask_bool.any():
        out[mask_bool] = (1.0 - alpha) * out[mask_bool] + alpha * color_bgr
    out = np.clip(out, 0, 255).astype(np.uint8)
    if draw_outline and mask_bool.any():
        contours, _ = cv2.findContours(
            mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        cv2.drawContours(out, contours, -1, (int(b), int(g), int(r)), 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("frame")
    ap.add_argument("mask")
    ap.add_argument("--color", default="255,0,255", help="R,G,B overlay color")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--out", help="output path (default: <frame>_overlay.png)")
    ap.add_argument("--no-outline", action="store_true", help="suppress contour line")
    args = ap.parse_args()

    fp = Path(args.frame)
    mp = Path(args.mask)
    if not fp.exists():
        print(f"error: frame not found: {fp}", file=sys.stderr)
        return 1
    if not mp.exists():
        print(f"error: mask not found: {mp}", file=sys.stderr)
        return 1

    parts = [int(x) for x in args.color.split(",")]
    if len(parts) != 3:
        print("error: --color must be R,G,B", file=sys.stderr)
        return 1
    color = (parts[0], parts[1], parts[2])

    bgr = read_image(fp)
    mask = read_mask(mp)
    out = overlay(bgr, mask, color, args.alpha, draw_outline=not args.no_outline)

    if args.out:
        out_path = Path(args.out)
    else:
        out_path = fp.with_name(fp.stem + "_overlay.png")
    cv2.imwrite(str(out_path), out)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
