#!/usr/bin/env python3
"""Padded canvas + validity-mask helpers for affine warping.

Replaces the legacy `cv2.warpAffine(..., borderMode=BORDER_REFLECT)` pattern with
BORDER_CONSTANT=0 on a padded canvas plus an explicit uint8 validity mask
indicating where actual pixel content (not the zero-fill) exists. Downstream
fusion can intersect these masks to operate only on the valid region.

Conventions
-----------
- Images are BGR uint8 unless otherwise noted.
- Validity masks are uint8 with values 0 (invalid / zero-fill) and 255 (valid).
- `pad_px` defaults to 30: enough headroom for ~10px translation residuals plus
  a small safety margin without doubling memory.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import cv2
import numpy as np


def pad_canvas(image: np.ndarray, pad_px: int = 30) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad `image` with BORDER_CONSTANT=0 by `pad_px` on every side.

    Returns
    -------
    padded : np.ndarray
        Image padded to shape (H + 2*pad_px, W + 2*pad_px, ...). Same dtype.
    offset : (dy, dx)
        Pixel offset of the original top-left within the padded canvas (== pad_px).
    """
    if pad_px < 0:
        raise ValueError(f"pad_px must be >= 0, got {pad_px}")
    if pad_px == 0:
        return image.copy(), (0, 0)
    pad = int(pad_px)
    padded = cv2.copyMakeBorder(
        image, pad, pad, pad, pad, borderType=cv2.BORDER_CONSTANT, value=0
    )
    return padded, (pad, pad)


def warp_with_validity(
    image: np.ndarray,
    M: np.ndarray,
    dst_shape: tuple[int, int],
    pad_px: int = 30,
    flags: int = cv2.INTER_LANCZOS4,
    inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp `image` to `dst_shape` with BORDER_CONSTANT=0, returning (warped, validity).

    `validity` is a uint8 mask with the same H×W as `warped`. 255 marks pixels
    whose source coordinate was inside the input image (i.e. real content);
    0 marks the zero-filled fringe.

    The trick: warp a same-shape ones-mask through the identical transform, then
    threshold. INTER_NEAREST avoids edge interpolation softening the mask.

    Parameters
    ----------
    image : np.ndarray
        BGR or grayscale, uint8 or float32.
    M : np.ndarray
        2×3 affine matrix.
    dst_shape : (H, W)
        Output spatial shape.
    pad_px : int
        Unused here directly (caller pre-pads if desired). Retained for API
        clarity — typical pattern is `pad_canvas(...)` → `warp_with_validity(...)`.
    flags : int
        Interpolation for the image warp. Validity warp always uses NEAREST.
    inverse : bool
        Apply `cv2.WARP_INVERSE_MAP` (when M maps dst→src).

    Returns
    -------
    warped, validity
    """
    H, W = dst_shape
    base_flags = flags
    if inverse:
        base_flags = base_flags | cv2.WARP_INVERSE_MAP

    warped = cv2.warpAffine(
        image,
        M,
        (W, H),
        flags=base_flags,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    ones = np.full(image.shape[:2], 255, dtype=np.uint8)
    nearest_flags = cv2.INTER_NEAREST | (cv2.WARP_INVERSE_MAP if inverse else 0)
    validity = cv2.warpAffine(
        ones,
        M,
        (W, H),
        flags=nearest_flags,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    validity = (validity > 127).astype(np.uint8) * 255
    return warped, validity


def crop_to_intersection(
    images: Sequence[np.ndarray],
    validity_masks: Sequence[np.ndarray],
    min_coverage: int = 0,
) -> tuple[list[np.ndarray], tuple[int, int, int, int]]:
    """Intersect all validity masks; crop every image to that bbox.

    Parameters
    ----------
    images : sequence of arrays (same H×W)
    validity_masks : sequence of uint8 masks (same H×W)
    min_coverage : int
        If the intersection bbox has fewer than this many valid pixels, returns
        the input images unmodified. Set to 0 to always crop.

    Returns
    -------
    cropped : list of arrays cropped to the intersection bbox
    bbox : (y0, x0, y1, x1) — half-open
    """
    if len(images) == 0:
        return [], (0, 0, 0, 0)
    if len(images) != len(validity_masks):
        raise ValueError("images and validity_masks must have the same length")

    H, W = images[0].shape[:2]
    intersection = np.full((H, W), 255, dtype=np.uint8)
    for v in validity_masks:
        if v.shape[:2] != (H, W):
            raise ValueError(
                f"validity mask shape {v.shape[:2]} != image shape {(H, W)}"
            )
        intersection = np.minimum(intersection, v)

    if int((intersection > 0).sum()) <= min_coverage:
        return [im.copy() for im in images], (0, 0, H, W)

    ys, xs = np.where(intersection > 0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = [im[y0:y1, x0:x1].copy() for im in images]
    return cropped, (y0, x0, y1, x1)


def intersect_validity_masks(masks: Iterable[np.ndarray]) -> np.ndarray:
    """Per-pixel AND across a list of uint8 validity masks. Returns uint8 (0/255)."""
    masks = list(masks)
    if not masks:
        raise ValueError("intersect_validity_masks requires >=1 mask")
    out = masks[0].copy()
    for m in masks[1:]:
        out = np.minimum(out, m)
    return (out > 127).astype(np.uint8) * 255
