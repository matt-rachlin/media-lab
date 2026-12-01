#!/usr/bin/env python3
"""Feature detection utilities — blobs and ridges.

Replaces brittle `cv2.HoughCircles` calls on circular features that contain
internal dark marks (carved button cross-marks, opal striations, etc.).
SimpleBlobDetector evaluates blob candidates by area + circularity rather than
by edge gradient, so internal marks don't confuse it.

For carved relief / line features, `detect_ridges` wraps `skimage.filters.sato`
(Hessian-based ridge detector) producing a continuous ridge response map.

Both functions are pure detectors — feature mask binarization happens in the
calling pipeline stage.
"""
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def detect_blobs(
    image: np.ndarray,
    min_area: float = 1000.0,
    max_area: float = 200000.0,
    min_circularity: float = 0.65,
    min_convexity: float = 0.85,
    min_inertia: float = 0.20,
    filter_by_color: bool = False,
    blob_color: int = 255,
    invert: bool = True,
) -> list[cv2.KeyPoint]:
    """Detect blob candidates via cv2.SimpleBlobDetector.

    Parameters
    ----------
    image : grayscale uint8 (or BGR — will be converted).
    min_area / max_area : pixel area bounds.
    min_circularity : 4πA / P². 1.0 is a perfect circle.
    min_convexity : area / convex-hull-area.
    min_inertia : 0 == line, 1 == circle (related to second moments).
    filter_by_color : if True, also filter by `blob_color` (0 or 255).
    invert : SimpleBlobDetector finds dark blobs by default. Set True for
        light blobs on a dark background (typical for opal cabochons on a
        backlit subject); the input is inverted before detection.

    Returns
    -------
    list of cv2.KeyPoint (pt = (x, y), size = diameter).
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    if invert:
        gray = 255 - gray

    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = float(min_area)
    params.maxArea = float(max_area)
    params.filterByCircularity = True
    params.minCircularity = float(min_circularity)
    params.filterByConvexity = True
    params.minConvexity = float(min_convexity)
    params.filterByInertia = True
    params.minInertiaRatio = float(min_inertia)
    params.filterByColor = bool(filter_by_color)
    if filter_by_color:
        params.blobColor = int(blob_color)

    detector = cv2.SimpleBlobDetector_create(params)
    return list(detector.detect(gray))


def keypoints_to_mask(
    keypoints: Sequence[cv2.KeyPoint],
    shape: tuple,
    radius_scale: float = 0.46,
    soft_sigma: float = 5.0,
) -> np.ndarray:
    """Render keypoints (pt + size) as a filled circular mask, optionally feathered.

    `radius_scale=0.46` shrinks the keypoint diameter ~8% (legacy 0.92x of r
    used for opal Hough output) so the mask sits inside the actual feature.
    Soft Gaussian `soft_sigma` matches the legacy chromax feather.
    """
    H, W = shape[:2]
    out = np.zeros((H, W), dtype=np.float32)
    for kp in keypoints:
        x, y = kp.pt
        r = max(1.0, float(kp.size) * radius_scale)
        cv2.circle(out, (int(round(x)), int(round(y))), int(round(r)), 1.0, -1)
    if soft_sigma > 0:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=float(soft_sigma))
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def detect_ridges(
    image: np.ndarray,
    sigmas: Sequence[float] = (1.0, 2.0, 4.0),
    black_ridges: bool = True,
) -> np.ndarray:
    """Hessian-based ridge detection via skimage.filters.sato.

    Returns a float32 ridge-response map normalized to [0,1]. Threshold the
    output in the caller to produce a binary feature mask.

    Parameters
    ----------
    image : grayscale uint8 / float, or BGR.
    sigmas : multi-scale Hessian widths in pixels. The default (1, 2, 4)
        covers fine carved marks through medium-width grooves at 1x; double
        them at 2x.
    black_ridges : True for dark grooves on a bright body; False for bright
        ridges on a darker body.
    """
    try:
        from skimage.filters import sato
    except ImportError as e:
        raise RuntimeError(
            "detect_ridges requires scikit-image: pip install scikit-image"
        ) from e

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    if gray.dtype != np.float32:
        gray = gray.astype(np.float32) / 255.0
    response = sato(gray, sigmas=list(sigmas), black_ridges=bool(black_ridges))
    mx = float(response.max())
    if mx > 0:
        response = response / mx
    return response.astype(np.float32)
