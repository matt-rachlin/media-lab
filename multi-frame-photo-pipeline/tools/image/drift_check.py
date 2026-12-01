#!/usr/bin/env python3
"""Drift-check across a stack of warped frames (Stage 3.5 metric).

For each frame in the stack, registers it to a reference (median of the stack)
with cv2.findTransformECC at affine level and reports the residual translation
magnitude in pixels. Returns the median shift across the set; if median > 0.5px
(default), recommends re-running the multi-stage refinement OR taking the
union-silhouette + per-frame inpaint path.

CLI:
  python drift_check.py <warped-dir> [--threshold 0.5] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.io import iter_image_files, read_image  # noqa: E402


def measure_shifts(frames_bgr: list[np.ndarray]) -> list[float]:
    """For each frame, ECC-align grayscale to median; return residual shift magnitude."""
    if len(frames_bgr) < 2:
        return []
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames_bgr]
    # Reference = median across stack
    ref = np.median(np.stack(grays, axis=0), axis=0).astype(np.float32)
    shifts: list[float] = []
    for g in grays:
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            criteria = (
                cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                50,
                1e-5,
            )
            _, warp = cv2.findTransformECC(
                ref, g, warp, cv2.MOTION_AFFINE, criteria, None, 5
            )
            tx = float(warp[0, 2])
            ty = float(warp[1, 2])
            shifts.append(float(np.hypot(tx, ty)))
        except cv2.error:
            shifts.append(float("nan"))
    return shifts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("warped_dir", help="directory of aligned frames")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="median shift threshold in px above which drift is flagged")
    ap.add_argument("--max-frames", type=int, default=50,
                    help="cap frames loaded (memory)")
    ap.add_argument("--downsample", type=int, default=2,
                    help="downsample factor for ECC (sub-pixel still measured at that scale)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    d = Path(args.warped_dir)
    if not d.is_dir():
        print(f"error: not a directory: {d}", file=sys.stderr)
        return 1

    files = iter_image_files(d)[: args.max_frames]
    if len(files) < 2:
        print(f"error: need >= 2 frames, found {len(files)}", file=sys.stderr)
        return 1

    print(f"loading {len(files)} frames...", file=sys.stderr)
    frames = []
    for f in files:
        bgr = read_image(f)
        if args.downsample > 1:
            bgr = cv2.resize(
                bgr,
                (bgr.shape[1] // args.downsample, bgr.shape[0] // args.downsample),
                interpolation=cv2.INTER_AREA,
            )
        frames.append(bgr)

    print("measuring shifts...", file=sys.stderr)
    shifts = measure_shifts(frames)
    # Convert downsample-domain shifts back to full-res pixels
    shifts = [s * args.downsample for s in shifts]
    valid = [s for s in shifts if not np.isnan(s)]
    median_shift = float(np.median(valid)) if valid else float("nan")
    max_shift = float(np.max(valid)) if valid else float("nan")

    if np.isnan(median_shift):
        recommendation = "ecc-failed-on-most-frames"
    elif median_shift <= args.threshold:
        recommendation = "stack is well aligned; proceed"
    else:
        recommendation = (
            f"median shift {median_shift:.2f}px > {args.threshold}px; "
            "re-run refinement OR use union silhouette + per-frame inpaint"
        )

    out = {
        "n_frames": len(files),
        "n_valid": len(valid),
        "threshold_px": args.threshold,
        "median_shift_px": round(median_shift, 4) if not np.isnan(median_shift) else None,
        "max_shift_px": round(max_shift, 4) if not np.isnan(max_shift) else None,
        "per_frame": [
            {"name": f.name, "shift_px": round(s, 4) if not np.isnan(s) else None}
            for f, s in zip(files, shifts)
        ],
        "recommendation": recommendation,
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"frames: {len(files)}  valid: {len(valid)}")
        print(f"median shift: {median_shift:.3f}px  max shift: {max_shift:.3f}px")
        print(f"threshold: {args.threshold}px")
        print(f"recommendation: {recommendation}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
