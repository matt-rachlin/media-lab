"""Image-quality assessment — see CATALOG.md §8.

Combines:
- Existing classical primitives from `tools.shared.metrics` (Tenengrad, chroma, luma, dynamic range)
- pyiqa-based NR scores (TOPIQ-NR, LIQE) via `tools.image.iqa_suite`

The per-axis composite returns a dict that the gate consumes.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tools.shared.metrics import (
    chroma_mean,
    chroma_p95,
    dynamic_range,
    edge_contrast,
    mean_luma,
    tenengrad,
)


def iqa_per_axis(bgr: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Compute classical IQA primitives. Each score is normalised to [0, 1]
    where higher = better (sharpness, dynamic range, edge contrast) or
    closer-to-target (exposure)."""

    # Sharpness — Tenengrad is unbounded; normalise to a heuristic 0..1.
    # Provisional /400 scaling, tuned to give ~0.1 for typical iPhone photos
    # of cabinet-housed subjects (lots of dark background dragging the mean
    # down). Real calibration is open question OQ-SH-04 in SH_iqa.md.
    teng = tenengrad(bgr, mask)
    sharpness = float(np.clip(teng / 400.0, 0.0, 1.0))

    # Exposure: closer to 128 luma is better. Normalise distance to 1.
    luma = mean_luma(bgr, mask)
    exposure = float(np.clip(1.0 - abs(luma - 128.0) / 128.0, 0.0, 1.0))

    # Chroma — too low = muddy; too high = oversaturated. Target around 0.10–0.15 OKLab C.
    cp95 = float(chroma_p95(bgr, mask))
    if cp95 <= 0.0:
        colour = 0.0
    elif cp95 <= 0.15:
        colour = float(cp95 / 0.15)
    elif cp95 <= 0.25:
        colour = 1.0
    else:
        # gentle falloff past 0.25 (over-saturated)
        colour = float(max(0.0, 1.0 - (cp95 - 0.25) / 0.25))

    # Noise proxy — bilateral residual vs original (lower residual = less noise).
    blurred = cv2.bilateralFilter(bgr, 5, 25, 25)
    residual = np.abs(bgr.astype(np.float32) - blurred.astype(np.float32))
    if mask is not None:
        m = mask > 0
        if m.any():
            residual_mean = float(residual[m].mean())
        else:
            residual_mean = float(residual.mean())
    else:
        residual_mean = float(residual.mean())
    noise = float(np.clip(1.0 - residual_mean / 20.0, 0.0, 1.0))

    # Dynamic range (already in tools.shared.metrics; normalise to [0,1])
    dr = float(dynamic_range(bgr, mask))
    dynamic = float(np.clip(dr / 255.0, 0.0, 1.0))

    return {
        "sharpness": round(sharpness, 4),
        "exposure": round(exposure, 4),
        "colour": round(colour, 4),
        "noise": round(noise, 4),
        "dynamic_range": round(dynamic, 4),
        "tenengrad_raw": round(teng, 1),
        "mean_luma": round(luma, 1),
        "chroma_p95_raw": round(cp95, 4),
    }


def iqa_topiq_nr_score(image_path: str | Path) -> dict:
    """Run TOPIQ-NR via the existing iqa_suite. Returns {topiq_nr: float | None}."""
    try:
        from tools.image.iqa_suite import score
        result = score(Path(image_path), ["topiq_nr"])
        return {"topiq_nr": float(result.get("topiq_nr", 0.0))}
    except Exception as e:
        return {"topiq_nr": None, "error": str(e)}


# Provisional thresholds — pending calibration against workspace feedback.jsonl
# per research/findings/SH_iqa.md "Gate B" recommendations (ARNIQA / TOPIQ-NR
# floor + per-axis classical primitives). The sharpness floor in particular is
# conservative because Tenengrad on a whole frame (no subject mask) is
# dominated by dark background regions; once segment stage produces a subject
# mask the per-axis call should pass the mask through.
DEFAULT_THRESHOLDS = {
    "sharpness": 0.05,
    "exposure": 0.30,
    "colour": 0.20,
    "noise": 0.20,
    "dynamic_range": 0.25,
}


def iqa_gate(
    scores: dict, thresholds: dict | None = None
) -> tuple[bool, list[str]]:
    """Apply per-axis thresholds. Returns (pass, reasons-for-failure)."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    reasons: list[str] = []
    for key, min_val in th.items():
        score = scores.get(key)
        if score is None:
            continue
        if score < min_val:
            reasons.append(f"{key}={score:.3f} < {min_val:.2f}")
    return (len(reasons) == 0), reasons
