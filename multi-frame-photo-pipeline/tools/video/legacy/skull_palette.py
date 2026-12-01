#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
# ]
# ///
"""Classify every pixel into one of 10 named colour buckets, then replace each
pixel with the average colour of its bucket.

Buckets: white, black, tan, brown, red, orange, yellow, green, blue, purple.
Classification is done in HSV so the rules are intuitive — see `classify()`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SRC = Path("/path/to/source-image.png")
DST = Path(__file__).resolve().parent / "skull_palette.png"

# Bucket names in label order.
NAMES = [
    "white", "black", "tan", "brown",
    "red", "orange", "yellow", "green", "blue", "purple",
]
WHITE, BLACK, TAN, BROWN, RED, ORANGE, YELLOW, GREEN, BLUE, PURPLE = range(10)


def classify(bgr: np.ndarray) -> np.ndarray:
    """Returns an int8 label image (-1 for unclassified, but everything is
    classified by the end of this function)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lbl = np.full(bgr.shape[:2], -1, dtype=np.int8)

    # 1. Black: very dark, regardless of hue.
    lbl[v < 40] = BLACK
    # 2. White: very desaturated and very bright.
    m = (lbl == -1) & (s < 35) & (v > 210)
    lbl[m] = WHITE
    # 3. Achromatic remainder (low saturation greys) → brown if dark-ish, tan if light.
    achro = (lbl == -1) & (s < 35)
    lbl[achro & (v < 130)] = BROWN
    lbl[achro & (v >= 130)] = TAN

    # Warm hue region: red-orange-yellow (Hue 0-35, plus red wrap 170-179).
    warm = ((h <= 35) | (h >= 170))

    # 4. Brown: warm hue, decent sat but dark value.
    m = (lbl == -1) & warm & (v < 115) & (s >= 35)
    lbl[m] = BROWN
    # 5. Tan: warm hue, modest sat, medium-light value (beige/skin tones).
    m = (lbl == -1) & warm & (s < 110) & (v >= 115)
    lbl[m] = TAN

    # 6. Pure hue buckets for everything that's left.
    rem = (lbl == -1)
    lbl[rem & ((h <= 10) | (h >= 170))] = RED
    rem = (lbl == -1)
    lbl[rem & (h > 10) & (h <= 22)] = ORANGE
    rem = (lbl == -1)
    lbl[rem & (h > 22) & (h <= 35)] = YELLOW
    rem = (lbl == -1)
    lbl[rem & (h > 35) & (h <= 85)] = GREEN
    rem = (lbl == -1)
    lbl[rem & (h > 85) & (h <= 130)] = BLUE
    rem = (lbl == -1)
    lbl[rem & (h > 130) & (h < 170)] = PURPLE

    # Any leftover stragglers → black (shouldn't happen, but be safe).
    lbl[lbl == -1] = BLACK
    return lbl


def palettise(bgr: np.ndarray, lbl: np.ndarray) -> np.ndarray:
    out = bgr.copy()
    print(f"{'bucket':>7}  {'px':>9}  {'%':>5}   avg BGR")
    total = bgr.shape[0] * bgr.shape[1]
    # Force every non-black bucket to pure white.
    force_white = {WHITE, TAN, BROWN, RED, ORANGE, YELLOW, GREEN, BLUE, PURPLE}
    for i, name in enumerate(NAMES):
        m = lbl == i
        n = int(m.sum())
        if n == 0:
            print(f"{name:>7}  {n:>9}  {0.0:>4.1f}%   —")
            continue
        if i in force_white:
            colour = np.array([255, 255, 255], dtype=np.uint8)
            note = "  (→ white)"
        else:
            colour = bgr[m].mean(axis=0).astype(np.uint8)
            note = ""
        out[m] = colour
        pct = 100.0 * n / total
        print(f"{name:>7}  {n:>9}  {pct:>4.1f}%   "
              f"({int(colour[2]):3d},{int(colour[1]):3d},{int(colour[0]):3d}) RGB{note}")
    return out


def main() -> int:
    bgr = cv2.imread(str(SRC), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(SRC)
    print(f"loaded {SRC}  {bgr.shape[1]}x{bgr.shape[0]}")
    lbl = classify(bgr)
    out = palettise(bgr, lbl)
    cv2.imwrite(str(DST), out)
    kb = DST.stat().st_size / 1024
    print(f"wrote {DST}  ({kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
