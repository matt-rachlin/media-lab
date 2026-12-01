#!/usr/bin/env python3
"""Fusion primitives shared across pipeline stages.

All fusion methods accept a stack of BGR uint8 frames as `(N, H, W, 3)` (or as
a list of `(H, W, 3)` arrays). Return values are BGR uint8 unless otherwise
noted.

Methods provided here:
- sigma_clip_fuse       outlier-robust per-pixel mean (astrophotography)
- yuv_fuse              sharpness-softmax on Y; Mertens-style mean on UV
- specular_max_projection  max-projection masked to high-luma pixels (opal)

The legacy median / Mertens / sharpness-softmax variants live in
`pipelines/05_base_composite.py`; future refactors may pull them here.
"""
from __future__ import annotations

import cv2
import numpy as np


def _stack_as_array(stack) -> np.ndarray:
    if isinstance(stack, np.ndarray):
        if stack.ndim != 4:
            raise ValueError(f"expected (N, H, W, 3), got {stack.shape}")
        return stack
    arrs = list(stack)
    if not arrs:
        raise ValueError("empty stack")
    return np.stack(arrs, axis=0)


def sigma_clip_fuse(
    stack,
    sigma: float = 2.0,
    max_iter: int = 3,
) -> np.ndarray:
    """Per-pixel sigma-clipped mean over a stack of BGR uint8 frames.

    Astropy-style algorithm:
      1. Compute per-pixel mean and std across N frames.
      2. Mask values further than `sigma` standard deviations from the mean.
      3. Recompute mean/std over the surviving values.
      4. Repeat up to `max_iter` times or until no new values are rejected.
      5. Return the final per-pixel mean (falls back to plain mean where every
         value was rejected — should not happen in practice).

    Operates per channel. Memory: O(N * H * W * 3 * 4 bytes) of float32.
    """
    arr = _stack_as_array(stack).astype(np.float32)
    N = arr.shape[0]
    if N < 2:
        return arr[0].astype(np.uint8) if arr.dtype != np.uint8 else arr[0]

    # Per-pixel mask: True == include this sample.
    valid = np.ones_like(arr, dtype=bool)

    for _ in range(max_iter):
        masked = np.where(valid, arr, np.nan)
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(masked, axis=0, keepdims=True)
            std = np.nanstd(masked, axis=0, keepdims=True)
        std = np.where(std < 1e-6, 1e-6, std)
        diff = np.abs(arr - mean)
        new_valid = diff <= sigma * std
        if np.array_equal(new_valid, valid):
            break
        valid = new_valid

    masked = np.where(valid, arr, np.nan)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(masked, axis=0)
    # If every sample at a pixel was rejected (shouldn't happen but guard),
    # fall back to plain mean.
    fallback = np.mean(arr, axis=0)
    out = np.where(np.isnan(out), fallback, out)
    return np.clip(out, 0, 255).astype(np.uint8)


def _sharpness_map(gray: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    return cv2.GaussianBlur(lap, (0, 0), sigmaX=float(sigma))


def yuv_fuse(stack, tau: float = 0.05, sharp_sigma: float = 2.0) -> np.ndarray:
    """Sharpness-softmax on Y; Mertens-style well-exposed mean on Cb/Cr.

    Preserves chroma variation across lighting angles while letting the
    sharpest frame's structure dominate. Listed in the research report as a
    low-risk fusion candidate; not (yet) canonical.

    Parameters
    ----------
    stack : (N, H, W, 3) BGR uint8 or list-of-frames.
    tau : softmax temperature on the per-frame sharpness map (default 0.05).
    sharp_sigma : Gaussian smoothing of the Laplacian sharpness map.
    """
    arr = _stack_as_array(stack)
    N, H, W, _ = arr.shape
    arr_f = arr.astype(np.float32)

    # Convert each frame to YCrCb (Y is luma; Cb/Cr are chroma).
    yuv = np.empty_like(arr_f)
    for i in range(N):
        yuv[i] = cv2.cvtColor(arr[i], cv2.COLOR_BGR2YCrCb).astype(np.float32)

    # Sharpness on Y.
    sharp = np.empty((N, H, W), dtype=np.float32)
    for i in range(N):
        sharp[i] = _sharpness_map(yuv[i, ..., 0], sigma=sharp_sigma)
    sp_max = sharp.max(axis=0, keepdims=True) + 1e-6
    sp_norm = sharp / sp_max
    w_y = np.exp(sp_norm / max(tau, 1e-6))
    w_y /= w_y.sum(axis=0, keepdims=True) + 1e-6
    y_fused = (w_y * yuv[..., 0]).sum(axis=0)

    # Mertens-style "well-exposed" weights for chroma:
    # exp(-(L - 0.5)^2 / (2 * 0.2^2)) using normalized Y in [0,1].
    y_norm = yuv[..., 0] / 255.0
    w_uv = np.exp(-0.5 * (y_norm - 0.5) ** 2 / (0.2 ** 2))
    w_uv /= w_uv.sum(axis=0, keepdims=True) + 1e-6
    cb_fused = (w_uv * yuv[..., 1]).sum(axis=0)
    cr_fused = (w_uv * yuv[..., 2]).sum(axis=0)

    out_yuv = np.stack([y_fused, cb_fused, cr_fused], axis=-1)
    out_yuv = np.clip(out_yuv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_yuv, cv2.COLOR_YCrCb2BGR)


def specular_max_projection(
    stack,
    luma_threshold: int = 200,
    fallback_mode: str = "median",
) -> np.ndarray:
    """Per-pixel max-projection only where some frame has Y > threshold.

    Recovers iridescent peaks the Mertens / median fusion averages away.
    Where no frame is above the luma threshold, falls back to the chosen
    fusion (`median` or `mean`).

    Parameters
    ----------
    stack : (N, H, W, 3) BGR uint8 or list-of-frames.
    luma_threshold : per-pixel Y must exceed this in at least one frame
        for the max-projection to kick in (default 200, i.e. specular peaks).
    fallback_mode : 'median' or 'mean' for the non-specular fallback.
    """
    arr = _stack_as_array(stack)
    N, H, W, _ = arr.shape
    arr_f = arr.astype(np.float32)

    # Y per frame.
    Y = np.empty((N, H, W), dtype=np.float32)
    for i in range(N):
        Y[i] = cv2.cvtColor(arr[i], cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Pick the frame with max Y per pixel.
    idx = Y.argmax(axis=0)  # (H, W)
    yy, xx = np.mgrid[0:H, 0:W]
    max_frame = arr_f[idx, yy, xx]  # (H, W, 3)
    max_Y = Y[idx, yy, xx]  # (H, W)

    if fallback_mode == "median":
        fallback = np.median(arr_f, axis=0)
    elif fallback_mode == "mean":
        fallback = np.mean(arr_f, axis=0)
    else:
        raise ValueError(f"fallback_mode must be 'median' or 'mean', got {fallback_mode}")

    is_specular = (max_Y > luma_threshold)[..., None]
    out = np.where(is_specular, max_frame, fallback)
    return np.clip(out, 0, 255).astype(np.uint8)
