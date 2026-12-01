#!/usr/bin/env python3
"""Generic metrics computation.

Supported --metric values:
  tenengrad       Mean Sobel gradient over mask (sharpness)
  forstner        Mean Forstner coherence over mask
  chroma_p95      95th percentile OKLab chroma
  chroma_mean     Mean OKLab chroma
  opal_score      chroma_p95 * (1 - |luma - 130| / 130) — uses mask as opal
  mean_luma       Mean grayscale luma
  exposure        Gaussian-on-L exposure score
  edge_contrast   Mean gradient on mask boundary ring
  dyn_range       p99 - p1 of luma
  all             All of the above (mask interpretation differs)

CLI:
  python metrics_cli.py <image> [--metric NAME] [--mask path] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.io import read_image, read_mask  # noqa: E402
from shared.masks import boundary_ring  # noqa: E402
from shared.metrics import (  # noqa: E402
    chroma_mean,
    chroma_p95,
    dynamic_range,
    edge_contrast,
    exposure_score,
    forstner_coherence,
    mean_luma,
    opal_score,
    tenengrad,
)

METRICS = {
    "tenengrad": lambda bgr, m: tenengrad(bgr, m),
    "forstner": lambda bgr, m: forstner_coherence(bgr, mask=m),
    "chroma_p95": lambda bgr, m: chroma_p95(bgr, m),
    "chroma_mean": lambda bgr, m: chroma_mean(bgr, m),
    "mean_luma": lambda bgr, m: mean_luma(bgr, m),
    "exposure": lambda bgr, m: exposure_score(bgr, m),
    "dyn_range": lambda bgr, m: dynamic_range(bgr, m),
}


def compute_all(bgr: np.ndarray, mask: np.ndarray | None) -> dict:
    out: dict = {}
    for name, fn in METRICS.items():
        out[name] = round(float(fn(bgr, mask)), 4)
    if mask is not None:
        out["opal_score"] = round(opal_score(bgr, mask), 4)
        ring = boundary_ring(mask, k=5)
        out["edge_contrast"] = round(edge_contrast(bgr, ring), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--metric", default="all",
                    help="metric name or 'all' (default)")
    ap.add_argument("--mask", help="optional mask")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    p = Path(args.image)
    if not p.exists():
        print(f"error: not found: {p}", file=sys.stderr)
        return 1
    bgr = read_image(p)
    mask = None
    if args.mask:
        if not Path(args.mask).exists():
            print(f"error: mask not found: {args.mask}", file=sys.stderr)
            return 1
        mask = read_mask(args.mask)
        if mask.shape != bgr.shape[:2]:
            mask = cv2.resize(
                mask.astype(np.uint8), (bgr.shape[1], bgr.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

    result: dict = {"image": str(p)}
    if args.metric == "all":
        result.update(compute_all(bgr, mask))
    elif args.metric == "opal_score":
        if mask is None:
            print("error: opal_score requires --mask (the opal region)", file=sys.stderr)
            return 1
        result["opal_score"] = round(opal_score(bgr, mask), 4)
    elif args.metric == "edge_contrast":
        if mask is None:
            print("error: edge_contrast requires --mask", file=sys.stderr)
            return 1
        ring = boundary_ring(mask, k=5)
        result["edge_contrast"] = round(edge_contrast(bgr, ring), 4)
    elif args.metric in METRICS:
        result[args.metric] = round(float(METRICS[args.metric](bgr, mask)), 4)
    else:
        print(f"error: unknown metric '{args.metric}'. choices: "
              f"{list(METRICS.keys()) + ['opal_score', 'edge_contrast', 'all']}",
              file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for k, v in result.items():
            if k == "image":
                print(f"{k}: {v}")
            else:
                print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
