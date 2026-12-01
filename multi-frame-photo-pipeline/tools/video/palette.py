"""Palette extraction from images (refactored from legacy/skull_palette.py).

Two approaches:
- `classify_buckets`: rule-based HSV bucketing (10 named colours). Fast, deterministic.
- `extract_palette`: k-means on a downsampled pixel population. Adaptive to the image.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Named buckets (RGB order)
BUCKETS = [
    ("white",  (255, 255, 255)),
    ("black",  (0, 0, 0)),
    ("tan",    (210, 180, 140)),
    ("brown",  (139, 90, 43)),
    ("red",    (220, 40, 40)),
    ("orange", (240, 140, 30)),
    ("yellow", (245, 220, 50)),
    ("green",  (90, 200, 80)),
    ("blue",   (60, 120, 220)),
    ("purple", (180, 80, 220)),
]
BUCKET_NAMES = [b[0] for b in BUCKETS]


def classify_buckets(rgb: np.ndarray) -> np.ndarray:
    """HSV rule-based classification. Returns int8 label map (0..9)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lbl = np.full(rgb.shape[:2], -1, dtype=np.int8)
    WHITE, BLACK, TAN, BROWN, RED, ORANGE, YELLOW, GREEN, BLUE, PURPLE = range(10)

    lbl[v < 40] = BLACK
    m = (lbl == -1) & (s < 35) & (v > 210)
    lbl[m] = WHITE
    achro = (lbl == -1) & (s < 35)
    lbl[achro & (v < 130)] = BROWN
    lbl[achro & (v >= 130)] = TAN

    warm = ((h <= 35) | (h >= 170))
    m = (lbl == -1) & warm & (v < 115) & (s >= 35)
    lbl[m] = BROWN
    m = (lbl == -1) & warm & (s < 110) & (v >= 115)
    lbl[m] = TAN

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
    lbl[lbl == -1] = BLACK
    return lbl


def palettise_buckets(rgb: np.ndarray, lbl: np.ndarray, force_white_idx: set[int] | None = None) -> np.ndarray:
    """Replace each pixel with its bucket's mean color (or pure white if in force_white_idx)."""
    out = rgb.copy()
    for i in range(len(BUCKETS)):
        m = lbl == i
        if not m.any():
            continue
        if force_white_idx and i in force_white_idx:
            color = np.array([255, 255, 255], dtype=np.uint8)
        else:
            color = rgb[m].mean(axis=0).astype(np.uint8)
        out[m] = color
    return out


def extract_palette(rgb: np.ndarray, k: int = 8, sample: int = 50000, seed: int = 0) -> np.ndarray:
    """k-means dominant colours. Returns (k, 3) RGB uint8 sorted by population (desc)."""
    pixels = rgb.reshape(-1, 3).astype(np.float32)
    if len(pixels) > sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pixels), size=sample, replace=False)
        pixels = pixels[idx]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(-counts)
    return centers[order].astype(np.uint8)


def render_palette_strip(colors: np.ndarray, output_size: tuple[int, int] = (1080, 200)) -> np.ndarray:
    """Render a horizontal palette strip (RGB uint8)."""
    w, h = output_size
    strip = np.zeros((h, w, 3), dtype=np.uint8)
    k = len(colors)
    sw = w // k
    for i, c in enumerate(colors):
        x0, x1 = i * sw, (i + 1) * sw if i < k - 1 else w
        strip[:, x0:x1] = c
    return strip


def save_palette_image(rgb: np.ndarray, output: Path | str, k: int = 8) -> Path:
    """Convenience: extract palette + render strip + save."""
    colors = extract_palette(rgb, k=k)
    strip = render_palette_strip(colors)
    bgr = cv2.cvtColor(strip, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output), bgr)
    return Path(output)
