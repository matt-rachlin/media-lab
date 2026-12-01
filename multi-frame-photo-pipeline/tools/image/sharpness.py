#!/usr/bin/env python3
"""Tenengrad sharpness + local sharpness map.

For a directory, ranks frames by Tenengrad and prints the top-N.
For a single image, also writes a local-sharpness heat map next to the image.

CLI:
  python sharpness.py <image-or-dir> [--top-n N] [--mask path] [--map] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.io import iter_image_files, read_image, read_mask  # noqa: E402
from shared.metrics import forstner_coherence, tenengrad, tenengrad_map  # noqa: E402


def write_sharpness_map(bgr_u8: np.ndarray, out_path: Path) -> Path:
    """Write a heatmap visualization of the local-sharpness map."""
    smap = tenengrad_map(bgr_u8, blur_sigma=2.0)
    # normalize to 0-255
    p99 = float(np.percentile(smap, 99))
    if p99 > 0:
        norm = np.clip(smap / p99, 0.0, 1.0) * 255.0
    else:
        norm = smap
    heat = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    overlay = cv2.addWeighted(bgr_u8, 0.4, heat, 0.6, 0)
    cv2.imwrite(str(out_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", help="image file or directory")
    ap.add_argument("--top-n", type=int, default=20, help="for directories, show top-N")
    ap.add_argument("--mask", help="optional mask (applied to each image)")
    ap.add_argument("--map", action="store_true", help="write sharpness heatmap")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    p = Path(args.path)
    if not p.exists():
        print(f"error: not found: {p}", file=sys.stderr)
        return 1

    mask = None
    if args.mask:
        if not Path(args.mask).exists():
            print(f"error: mask not found: {args.mask}", file=sys.stderr)
            return 1
        mask = read_mask(args.mask)

    if p.is_dir():
        files = iter_image_files(p)
        scores = []
        for f in files:
            try:
                bgr = read_image(f)
                # Resize mask if shape mismatched
                m = mask
                if m is not None and m.shape != bgr.shape[:2]:
                    m = cv2.resize(
                        m.astype(np.uint8),
                        (bgr.shape[1], bgr.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                t = tenengrad(bgr, m)
                scores.append({"path": str(f), "tenengrad": round(t, 2)})
            except Exception as e:
                scores.append({"path": str(f), "error": str(e)})
        scores.sort(key=lambda r: -r.get("tenengrad", -1))
        top = scores[: args.top_n]
        if args.json:
            print(json.dumps({"top_n": args.top_n, "ranked": top, "total": len(scores)}, indent=2))
        else:
            print(f"ranked {len(scores)} frames; top {args.top_n}:")
            for i, r in enumerate(top, 1):
                if "error" in r:
                    print(f"  #{i:>3}  ERROR  {r['path']}: {r['error']}")
                else:
                    print(f"  #{i:>3}  ten={r['tenengrad']:>8.2f}  {Path(r['path']).name}")
        return 0

    bgr = read_image(p)
    m = mask
    if m is not None and m.shape != bgr.shape[:2]:
        m = cv2.resize(
            m.astype(np.uint8),
            (bgr.shape[1], bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    t = tenengrad(bgr, m)
    coh = forstner_coherence(bgr, mask=m)
    result = {"path": str(p), "tenengrad": round(t, 2), "forstner_coherence": round(coh, 4)}

    if args.map:
        out_path = p.with_name(p.stem + "_sharpmap.jpg")
        write_sharpness_map(bgr, out_path)
        result["sharpness_map"] = str(out_path)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"tenengrad: {t:.2f}")
        print(f"forstner_coherence: {coh:.4f}")
        if args.map:
            print(f"wrote sharpness map: {result['sharpness_map']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
