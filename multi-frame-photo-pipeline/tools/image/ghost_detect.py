#!/usr/bin/env python3
"""Ghost detection for per-feature detail layers.

Compares Laplacian high-frequency energy in the masked region between the base
composite and a candidate feature layer. If the layer roughly doubles the
energy in thin-feature zones, that indicates duplicated/doubled edges
(carved-line ghosting). Flag with `decision: drop`.

Heuristic ratio (energy_layer / energy_base):
   < 1.4    -> keep (additive detail expected)
   1.4..2.0 -> warn (review visually)
   >= 2.0   -> drop (likely ghosting)

CLI:
  python ghost_detect.py --base BASE --layer LAYER --mask MASK [--json]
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


def hf_energy(bgr_u8: np.ndarray, mask: np.ndarray) -> float:
    """Mean |Laplacian| over masked region."""
    g = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    m = mask if mask.dtype == bool else mask > 0
    if m.sum() == 0:
        return 0.0
    return float(lap[m].mean())


def thin_zone_mask(mask: np.ndarray, max_thickness_px: int = 8) -> np.ndarray:
    """Subset of mask that lies within `max_thickness_px` of a mask edge."""
    m = mask if mask.dtype == bool else mask > 0
    if not m.any():
        return m
    eroded = cv2.erode(m.astype(np.uint8), np.ones((max_thickness_px, max_thickness_px), np.uint8))
    return m & ~eroded.astype(bool)


def detect(
    base_bgr: np.ndarray,
    layer_bgr: np.ndarray,
    mask: np.ndarray,
    warn_ratio: float = 1.4,
    drop_ratio: float = 2.0,
) -> dict:
    if base_bgr.shape != layer_bgr.shape:
        # resize layer to base
        H, W = base_bgr.shape[:2]
        layer_bgr = cv2.resize(layer_bgr, (W, H), interpolation=cv2.INTER_AREA)
    if mask.shape != base_bgr.shape[:2]:
        mask = cv2.resize(
            mask.astype(np.uint8),
            (base_bgr.shape[1], base_bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    thin = thin_zone_mask(mask, max_thickness_px=8)
    full_mask = mask if mask.dtype == bool else mask > 0
    e_base_full = hf_energy(base_bgr, full_mask)
    e_layer_full = hf_energy(layer_bgr, full_mask)
    e_base_thin = hf_energy(base_bgr, thin) if thin.any() else 0.0
    e_layer_thin = hf_energy(layer_bgr, thin) if thin.any() else 0.0

    ratio_full = e_layer_full / max(e_base_full, 1e-6)
    ratio_thin = e_layer_thin / max(e_base_thin, 1e-6) if e_base_thin > 0 else 1.0

    if ratio_thin >= drop_ratio:
        decision = "drop"
    elif ratio_thin >= warn_ratio:
        decision = "warn"
    else:
        decision = "keep"

    return {
        "energy_base_full": round(e_base_full, 3),
        "energy_layer_full": round(e_layer_full, 3),
        "energy_base_thin": round(e_base_thin, 3),
        "energy_layer_thin": round(e_layer_thin, 3),
        "ratio_full": round(float(ratio_full), 3),
        "ratio_thin": round(float(ratio_thin), 3),
        "ghost_score": round(float(ratio_thin), 3),
        "decision": decision,
        "thresholds": {"warn": warn_ratio, "drop": drop_ratio},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="base composite image")
    ap.add_argument("--layer", required=True, help="candidate feature layer image")
    ap.add_argument("--mask", required=True, help="feature mask")
    ap.add_argument("--warn-ratio", type=float, default=1.4)
    ap.add_argument("--drop-ratio", type=float, default=2.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    for label, path in (("base", args.base), ("layer", args.layer), ("mask", args.mask)):
        if not Path(path).exists():
            print(f"error: {label} not found: {path}", file=sys.stderr)
            return 1

    base = read_image(args.base)
    layer = read_image(args.layer)
    mask = read_mask(args.mask)

    result = detect(base, layer, mask, args.warn_ratio, args.drop_ratio)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"hf energy (full mask)  base={result['energy_base_full']:.2f}  "
              f"layer={result['energy_layer_full']:.2f}  ratio={result['ratio_full']:.2f}")
        print(f"hf energy (thin zone)  base={result['energy_base_thin']:.2f}  "
              f"layer={result['energy_layer_thin']:.2f}  ratio={result['ratio_thin']:.2f}")
        print(f"ghost_score={result['ghost_score']:.2f}  decision={result['decision'].upper()}")
        print(f"  (warn>={args.warn_ratio}, drop>={args.drop_ratio})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
