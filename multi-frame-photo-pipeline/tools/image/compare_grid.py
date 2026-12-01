#!/usr/bin/env python3
"""Side-by-side comparison grid (full subject + per-region 100% crops).

Consolidates the legacy 32_/34_/42_/45_ grid scripts.

CLI:
  python compare_grid.py \
      --candidates a=path/a.tif b=path/b.tif c=path/c.tif \
      --regions opal=cx,cy,size [--regions teeth=cx,cy,size ...] \
      [--full-mask sil.png] \
      [--out-dir grids/]

Outputs:
  <out>/grid_full.jpg              full-subject row grid (all candidates side-by-side)
  <out>/grid_<region>.jpg          100%-zoom region grid per region spec
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.io import read_image, read_mask  # noqa: E402


def parse_candidates(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for kv in items:
        if "=" not in kv:
            raise ValueError(f"candidate must be name=path: {kv}")
        name, p = kv.split("=", 1)
        out[name] = Path(p)
    return out


def parse_regions(items: list[str] | None) -> list[tuple[str, int, int, int]]:
    if not items:
        return []
    out: list[tuple[str, int, int, int]] = []
    for kv in items:
        if "=" not in kv:
            raise ValueError(f"region must be name=cx,cy,size: {kv}")
        name, spec = kv.split("=", 1)
        parts = spec.split(",")
        if len(parts) != 3:
            raise ValueError(f"region spec must be cx,cy,size: {spec}")
        cx, cy, size = (int(p) for p in parts)
        out.append((name, cx, cy, size))
    return out


def crop_region(bgr: np.ndarray, cx: int, cy: int, size: int) -> np.ndarray:
    H, W = bgr.shape[:2]
    half = size // 2
    x0 = max(0, cx - half)
    x1 = min(W, cx + half)
    y0 = max(0, cy - half)
    y1 = min(H, cy + half)
    return bgr[y0:y1, x0:x1]


def grid_row(
    crops: dict[str, np.ndarray],
    cell_width: int = 600,
    label_height: int = 40,
    pad: int = 20,
    bg: tuple[int, int, int] = (30, 30, 30),
) -> np.ndarray:
    """Arrange named crops in a single horizontal row with labels above each."""
    resized: dict[str, np.ndarray] = {}
    for name, c in crops.items():
        h, w = c.shape[:2]
        s = cell_width / w
        resized[name] = cv2.resize(c, (cell_width, int(h * s)), interpolation=cv2.INTER_AREA)
    labels = list(crops.keys())
    heights = [resized[label].shape[0] for label in labels]
    gh = max(heights) + label_height
    gw = sum(resized[label].shape[1] for label in labels) + pad * (len(labels) + 1)
    grid = np.full((gh, gw, 3), bg, dtype=np.uint8)
    x = pad
    for label in labels:
        c = resized[label]
        grid[label_height : label_height + c.shape[0], x : x + c.shape[1]] = c
        cv2.putText(
            grid, label, (x, label_height - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
        )
        x += c.shape[1] + pad
    return grid


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", nargs="+", required=True,
                    help="name=path pairs")
    ap.add_argument("--regions", nargs="*",
                    help="region=cx,cy,size specs (multiple allowed)")
    ap.add_argument("--full-mask", help="optional silhouette mask to crop the full grid to")
    ap.add_argument("--out-dir", default=".", help="output directory")
    ap.add_argument("--full-cell-width", type=int, default=600)
    ap.add_argument("--region-cell-width", type=int, default=350)
    args = ap.parse_args()

    candidates = parse_candidates(args.candidates)
    regions = parse_regions(args.regions)

    imgs: dict[str, np.ndarray] = {}
    for name, p in candidates.items():
        if not p.exists():
            print(f"warning: missing candidate {name}: {p}", file=sys.stderr)
            continue
        imgs[name] = read_image(p)
    if not imgs:
        print("error: no candidates loaded", file=sys.stderr)
        return 1
    for name, img in imgs.items():
        print(f"loaded {name}: {img.shape[1]}×{img.shape[0]}", file=sys.stderr)

    # Normalize to common shape (resize to the largest)
    max_h = max(img.shape[0] for img in imgs.values())
    max_w = max(img.shape[1] for img in imgs.values())
    for name, img in list(imgs.items()):
        if img.shape[:2] != (max_h, max_w):
            imgs[name] = cv2.resize(img, (max_w, max_h), interpolation=cv2.INTER_AREA)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Crop to silhouette bbox if mask provided
    full_crops: dict[str, np.ndarray] = {}
    if args.full_mask:
        if not Path(args.full_mask).exists():
            print(f"error: mask not found: {args.full_mask}", file=sys.stderr)
            return 1
        sil = read_mask(args.full_mask)
        if sil.shape != (max_h, max_w):
            sil = cv2.resize(sil.astype(np.uint8), (max_w, max_h), cv2.INTER_NEAREST).astype(bool)
        ys, xs = np.where(sil)
        if ys.size == 0:
            print("warning: empty silhouette mask; using full frame", file=sys.stderr)
            for name, img in imgs.items():
                full_crops[name] = img
        else:
            pad = 80
            y0 = max(0, int(ys.min()) - pad)
            y1 = min(max_h, int(ys.max()) + pad)
            x0 = max(0, int(xs.min()) - pad)
            x1 = min(max_w, int(xs.max()) + pad)
            for name, img in imgs.items():
                full_crops[name] = img[y0:y1, x0:x1]
    else:
        for name, img in imgs.items():
            full_crops[name] = img

    # Build full grid
    full_grid = grid_row(full_crops, cell_width=args.full_cell_width)
    full_p = out_dir / "grid_full.jpg"
    cv2.imwrite(str(full_p), full_grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"wrote {full_p}  ({full_grid.shape[1]}×{full_grid.shape[0]})")

    # Region grids — full-res crops, not downsampled
    for region_name, cx, cy, size in regions:
        crops = {name: crop_region(img, cx, cy, size) for name, img in imgs.items()}
        rg = grid_row(crops, cell_width=args.region_cell_width)
        rp = out_dir / f"grid_{region_name}.jpg"
        cv2.imwrite(str(rp), rg, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"wrote {rp}  ({rg.shape[1]}×{rg.shape[0]})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
