#!/usr/bin/env python3
"""Photometric stereo — recover surface normals from a stack of same-pose,
varied-light frames.

Two backends:
  - ``sdm_unips``: SDM-UniPS (Ikehata 2023). Best quality, requires paper-
    author repo + weight download. Lazy import, errors with install path if
    missing. See: https://github.com/satoshi-ikehata/SDM-UniPS-CVPR2023
  - ``woodham``: Classical uncalibrated Woodham 1980 — SVD of the masked
    intensity matrix gives a depth-of-3 factorization L*N, with GBR
    ambiguity unresolved. Good enough for frame-selection scoring where
    relative cos(N·L) matters more than absolute orientation.

CLI:
    python photometric_stereo.py --frames a.tif b.tif c.tif ... \\
        --mask silhouette.png --out normals \\
        [--method woodham|sdm_unips]

Output:
    <out>.npy       (H, W, 3) float32 unit normals
    <out>.png       8-bit (n+1)/2 visualization
    <out>_meta.json {method, n_frames, ...}

The output normal map can be paired with ``frame_selector_normals.py``
to rank input frames by per-region cos(N·L) match score, replacing the
hand-tuned ``opal_score`` heuristic.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def _load_frames(paths, mask):
    """Load frames as grayscale float [0,1], same shape as mask."""
    H, W = mask.shape
    imgs = []
    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            # try tifffile for TIFs
            try:
                import tifffile
                arr = tifffile.imread(str(p))
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    bgr = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR)
                else:
                    bgr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
            except Exception as e:
                raise FileNotFoundError(f"cannot read {p}: {e}")
        if bgr.shape[:2] != (H, W):
            bgr = cv2.resize(bgr, (W, H), cv2.INTER_AREA)
        # Use luminance for PS — simpler and what the algorithms expect.
        y = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        imgs.append(y)
    return imgs


def woodham_ps(frames, mask):
    """Classical Woodham 1980 uncalibrated photometric stereo via SVD.

    Args:
        frames: list of (H, W) float32 grayscale luminance [0,1].
        mask: (H, W) bool — pixels to use.

    Returns:
        normals: (H, W, 3) float32 unit normals (NaN outside mask).
        light_dirs: (N, 3) float32 estimated light directions (GBR-ambiguous).

    Math:
        I (P_in, N_frames) = L (N_frames, 3) @ N (3, P_in)
        SVD of I^T -> U S V^T; truncate to rank 3.
        L = U_3 @ sqrt(S_3); N = sqrt(S_3) @ V_3^T (normalized).
    """
    H, W = mask.shape
    pix_idx = np.where(mask.ravel())[0]

    intensity = np.stack(
        [f.reshape(-1)[pix_idx] for f in frames], axis=0
    )  # (N_frames, P)
    # Subtract per-frame mean (handles ambient).
    intensity = intensity - intensity.mean(axis=1, keepdims=True)

    U, S, Vt = np.linalg.svd(intensity, full_matrices=False)
    S3 = np.sqrt(S[:3])
    L = U[:, :3] * S3[None, :]
    N = (Vt[:3, :].T * S3[None, :]).T  # (3, P)

    norms = np.linalg.norm(N, axis=0)
    norms[norms < 1e-6] = 1.0
    N = N / norms

    normals = np.full((H * W, 3), np.nan, dtype=np.float32)
    normals[pix_idx] = N.T.astype(np.float32)
    normals = normals.reshape(H, W, 3)
    return normals, L.astype(np.float32)


def sdm_unips_ps(frames, mask):
    """Run SDM-UniPS (Ikehata 2023). Lazy import.

    Raises a clear error with install instructions if not available.
    """
    try:
        # The paper-author repo is github.com/satoshi-ikehata/SDM-UniPS-CVPR2023
        # If installed as a package via `pip install -e .` from that repo,
        # importable as `sdm_unips`.
        import sdm_unips  # type: ignore  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "SDM-UniPS not installed. To use --method sdm_unips:\n"
            "  git clone https://github.com/satoshi-ikehata/SDM-UniPS-CVPR2023\n"
            "  cd SDM-UniPS-CVPR2023\n"
            "  pip install -e .\n"
            "  # download weights per repo README\n"
            f"  (original error: {e})\n"
            "Fall back to --method woodham for a fast uncalibrated baseline."
        )
    # The SDM-UniPS public API may evolve. The intent below is a sketch —
    # adapt to whatever the installed version exposes.
    raise NotImplementedError(
        "SDM-UniPS wrapper stub: see source for expected API. Once you have "
        "the package, replace this body with the real call."
    )


def save_normal_visualization(normals, path):
    """Save 8-bit (n+1)/2 RGB visualization. NaN pixels are black."""
    vis = np.zeros((*normals.shape[:2], 3), dtype=np.uint8)
    valid = ~np.isnan(normals[..., 0])
    nv = normals[valid]
    nv_rgb = ((nv + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
    vis[valid] = nv_rgb
    # convert NRm convention (XYZ) to BGR for cv2
    cv2.imwrite(str(path), vis[..., ::-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", nargs="+", required=True,
                    help="Same-pose, varied-light frames (>=3, typically >=6).")
    ap.add_argument("--mask", required=True,
                    help="Silhouette / valid-pixel mask.")
    ap.add_argument("--out", required=True, help="Output basename (no ext).")
    ap.add_argument("--method", default="woodham",
                    choices=["woodham", "sdm_unips"])
    args = ap.parse_args(argv)

    mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"ERROR: cannot read mask {args.mask}", file=sys.stderr)
        return 2
    mask_b = mask > 127
    if mask_b.sum() < 100:
        print("ERROR: mask has < 100 valid pixels", file=sys.stderr)
        return 2

    frames = _load_frames(args.frames, mask_b)
    if len(frames) < 3:
        print(f"ERROR: need >=3 frames, got {len(frames)}", file=sys.stderr)
        return 2

    if args.method == "woodham":
        normals, lights = woodham_ps(frames, mask_b)
        meta = {"method": "woodham", "n_frames": len(frames),
                "light_dirs_estimated": lights.tolist(),
                "frames": [str(p) for p in args.frames]}
    else:
        normals = sdm_unips_ps(frames, mask_b)
        meta = {"method": args.method, "n_frames": len(frames),
                "frames": [str(p) for p in args.frames]}

    out = Path(args.out)
    np.save(str(out) + ".npy", normals)
    save_normal_visualization(normals, str(out) + ".png")
    (Path(str(out) + "_meta.json")).write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"OK photometric_stereo: {out}.npy + {out}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
