#!/usr/bin/env python3
"""OKLab/OKLCh region color report.

Output:
  - chroma percentiles (p25/p50/p75/p95/p99)
  - mean L, a, b
  - hue histogram (12 bins around the wheel)
  - CCT estimate (correlated color temperature, McCamy approximation from xy)

CLI:
  python color_analysis.py <image> [--mask path] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.colorspaces import bgr_to_oklab, bgr_to_oklch, srgb_to_linear01  # noqa: E402
from shared.io import read_image, read_mask  # noqa: E402


def cct_mccamy(bgr_u8: np.ndarray, mask: np.ndarray | None = None) -> float:
    """McCamy CCT approximation from CIE xy chromaticity.

    n = (x - 0.3320) / (0.1858 - y)
    CCT = 449 n^3 + 3525 n^2 + 6823.3 n + 5520.33
    """
    # linear sRGB -> CIE XYZ (D65)
    rgb_lin = srgb_to_linear01(bgr_u8[..., ::-1].astype(np.float64) / 255.0)
    M = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    XYZ = rgb_lin @ M.T
    if mask is not None:
        m = mask if mask.dtype == bool else mask > 127
        if m.sum() == 0:
            return 0.0
        X = XYZ[..., 0][m].mean()
        Y = XYZ[..., 1][m].mean()
        Z = XYZ[..., 2][m].mean()
    else:
        X = XYZ[..., 0].mean()
        Y = XYZ[..., 1].mean()
        Z = XYZ[..., 2].mean()
    s = X + Y + Z + 1e-9
    x = X / s
    y = Y / s
    n = (x - 0.3320) / (0.1858 - y + 1e-9)
    cct = 449 * n**3 + 3525 * n**2 + 6823.3 * n + 5520.33
    return float(cct)


def hue_histogram(h_rad: np.ndarray, weights: np.ndarray, bins: int = 12) -> list[float]:
    """Weighted hue histogram in `bins` even slices of [-pi, pi]."""
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    hist, _ = np.histogram(h_rad.ravel(), bins=edges, weights=weights.ravel())
    total = hist.sum()
    if total == 0:
        return [0.0] * bins
    return [float(v / total) for v in hist]


def analyze(bgr_u8: np.ndarray, mask: np.ndarray | None = None) -> dict:
    H, W = bgr_u8.shape[:2]
    lab = bgr_to_oklab(bgr_u8.astype(np.float32) / 255.0)
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    oklch = bgr_to_oklch(bgr_u8.astype(np.float32) / 255.0)
    C = oklch[..., 1]
    h = oklch[..., 2]

    if mask is not None:
        m = mask if mask.dtype == bool else mask > 127
    else:
        m = np.ones((H, W), dtype=bool)

    if m.sum() == 0:
        return {"error": "mask is empty"}

    pcts = np.percentile(C[m], [25, 50, 75, 95, 99])
    return {
        "n_pixels": int(m.sum()),
        "chroma_percentiles": {
            "p25": round(float(pcts[0]), 4),
            "p50": round(float(pcts[1]), 4),
            "p75": round(float(pcts[2]), 4),
            "p95": round(float(pcts[3]), 4),
            "p99": round(float(pcts[4]), 4),
        },
        "oklab_mean": {
            "L": round(float(L[m].mean()), 4),
            "a": round(float(a[m].mean()), 4),
            "b": round(float(b[m].mean()), 4),
        },
        "hue_histogram_12bin": hue_histogram(h[m], C[m]),
        "cct_estimate_K": round(cct_mccamy(bgr_u8, m), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", help="image file")
    ap.add_argument("--mask", help="optional mask file (PNG, threshold > 127)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    img_p = Path(args.image)
    if not img_p.exists():
        print(f"error: not found: {img_p}", file=sys.stderr)
        return 1
    bgr = read_image(img_p)
    mask = None
    if args.mask:
        if not Path(args.mask).exists():
            print(f"error: mask not found: {args.mask}", file=sys.stderr)
            return 1
        mask = read_mask(args.mask)

    result = analyze(bgr, mask)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        if "error" in result:
            print(f"error: {result['error']}")
            return 1
        cp = result["chroma_percentiles"]
        om = result["oklab_mean"]
        print(f"pixels: {result['n_pixels']}")
        print(f"chroma p25/p50/p75/p95/p99: "
              f"{cp['p25']:.3f}/{cp['p50']:.3f}/{cp['p75']:.3f}/"
              f"{cp['p95']:.3f}/{cp['p99']:.3f}")
        print(f"oklab mean: L={om['L']:.3f}  a={om['a']:+.3f}  b={om['b']:+.3f}")
        print(f"CCT estimate: {result['cct_estimate_K']:.0f} K")
        hh = result["hue_histogram_12bin"]
        print("hue histogram (12 bins, -pi to +pi):")
        for i, v in enumerate(hh):
            bar = "#" * int(v * 60)
            print(f"  bin {i:2d}: {v:.3f}  {bar}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
