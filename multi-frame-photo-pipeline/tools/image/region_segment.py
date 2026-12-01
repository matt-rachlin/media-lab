#!/usr/bin/env python3
"""Hertzmann-Seitz GMM region segmentation on chroma (+ chroma-threshold mode).

Two modes:
  --mode gmm    Fit a Gaussian Mixture (k components, default 5) to subject-pixel
                OKLab (L, a, b) and label each pixel by GMM component.
  --mode thresh Simple chroma threshold + connected-components for high-chroma
                regions only.

Outputs per-region PNG masks + a labels PNG colorized for inspection.

CLI:
  python region_segment.py <image> --silhouette mask.png [--mode gmm|thresh] [--k 5]
       [--chroma-thresh 0.08] [--out-dir masks/]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import multivariate_normal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.colorspaces import bgr_to_oklab, chroma_map  # noqa: E402
from shared.io import read_image, read_mask  # noqa: E402


def fit_gmm_em(features: np.ndarray, k: int, max_iter: int = 30,
               seed: int = 0) -> np.ndarray:
    """Tiny EM-GMM (diagonal covariance). Returns hard labels (N,)."""
    rng = np.random.default_rng(seed)
    N, D = features.shape
    if N <= k:
        return np.arange(N) % k
    # init: k-means++ style
    idx = [int(rng.integers(N))]
    for _ in range(k - 1):
        d2 = np.min(
            np.array([np.sum((features - features[i]) ** 2, axis=1) for i in idx]),
            axis=0,
        )
        s = d2.sum()
        if s == 0:
            idx.append(int(rng.integers(N)))
            continue
        idx.append(int(rng.choice(N, p=d2 / s)))
    means = features[idx].copy()
    cov = np.tile(features.var(axis=0) + 1e-6, (k, 1))
    weights = np.full(k, 1.0 / k)

    for _ in range(max_iter):
        # E-step
        log_resp = np.zeros((N, k))
        for j in range(k):
            try:
                log_resp[:, j] = np.log(weights[j] + 1e-12) + multivariate_normal.logpdf(
                    features, mean=means[j], cov=np.diag(cov[j])
                )
            except Exception:
                log_resp[:, j] = -1e10
        m = log_resp.max(axis=1, keepdims=True)
        log_resp_norm = log_resp - m - np.log(np.exp(log_resp - m).sum(axis=1, keepdims=True))
        resp = np.exp(log_resp_norm)
        # M-step
        Nk = resp.sum(axis=0) + 1e-12
        new_means = (resp.T @ features) / Nk[:, None]
        new_cov = np.zeros_like(cov)
        for j in range(k):
            diff = features - new_means[j]
            new_cov[j] = (resp[:, j : j + 1] * diff * diff).sum(axis=0) / Nk[j] + 1e-6
        weights = Nk / N
        if np.allclose(means, new_means, atol=1e-4):
            means = new_means
            cov = new_cov
            break
        means = new_means
        cov = new_cov

    # final hard assignment
    log_resp = np.zeros((N, k))
    for j in range(k):
        try:
            log_resp[:, j] = np.log(weights[j] + 1e-12) + multivariate_normal.logpdf(
                features, mean=means[j], cov=np.diag(cov[j])
            )
        except Exception:
            log_resp[:, j] = -1e10
    return np.argmax(log_resp, axis=1)


def segment_gmm(bgr_u8: np.ndarray, sil: np.ndarray, k: int) -> tuple[np.ndarray, int]:
    """Returns (labels HxW int, k_used)."""
    lab = bgr_to_oklab(bgr_u8.astype(np.float32) / 255.0).astype(np.float32)
    H, W = bgr_u8.shape[:2]
    mask = sil if sil.dtype == bool else sil > 0
    feats = lab[mask]  # (N, 3)
    if feats.shape[0] < 10:
        return -np.ones((H, W), dtype=np.int32), 0
    # Sub-sample for speed
    if feats.shape[0] > 50000:
        rng = np.random.default_rng(0)
        sub_idx = rng.choice(feats.shape[0], 50000, replace=False)
        sub = feats[sub_idx]
    else:
        sub = feats
    # Fit on sub, label all (assign each pixel to nearest cluster mean of fit)
    sub_labels = fit_gmm_em(sub, k=k)
    means = np.zeros((k, 3), dtype=np.float32)
    for j in range(k):
        sel = sub_labels == j
        if sel.any():
            means[j] = sub[sel].mean(axis=0)
        else:
            means[j] = sub.mean(axis=0)
    # Assign all subject pixels by nearest mean
    dists = np.sum((feats[:, None, :] - means[None, :, :]) ** 2, axis=-1)
    labels_flat = np.argmin(dists, axis=1).astype(np.int32)
    labels = -np.ones((H, W), dtype=np.int32)
    labels[mask] = labels_flat
    return labels, k


def segment_chroma_thresh(bgr_u8: np.ndarray, sil: np.ndarray, thresh: float
                           ) -> tuple[np.ndarray, int]:
    """High-chroma regions via threshold + connected components."""
    C = chroma_map(bgr_u8)
    mask = (C > thresh) & (sil if sil.dtype == bool else sil > 0)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    H, W = bgr_u8.shape[:2]
    labels = -np.ones((H, W), dtype=np.int32)
    out_id = 0
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 200:
            continue
        labels[lbl == i] = out_id
        out_id += 1
    return labels, out_id


def colorize_labels(labels: np.ndarray) -> np.ndarray:
    """Color-code labels for visualization. -1 = black."""
    H, W = labels.shape
    out = np.zeros((H, W, 3), dtype=np.uint8)
    n = int(labels.max()) + 1 if labels.max() >= 0 else 0
    if n == 0:
        return out
    rng = np.random.default_rng(42)
    colors = (rng.random((n, 3)) * 220 + 35).astype(np.uint8)
    for j in range(n):
        out[labels == j] = colors[j]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--silhouette", required=True, help="silhouette mask")
    ap.add_argument("--mode", choices=["gmm", "thresh"], default="gmm")
    ap.add_argument("--k", type=int, default=5, help="GMM components")
    ap.add_argument("--chroma-thresh", type=float, default=0.08)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    if not Path(args.image).exists():
        print(f"error: not found: {args.image}", file=sys.stderr)
        return 1
    if not Path(args.silhouette).exists():
        print(f"error: silhouette not found: {args.silhouette}", file=sys.stderr)
        return 1

    bgr = read_image(args.image)
    sil = read_mask(args.silhouette)
    if sil.shape != bgr.shape[:2]:
        sil = cv2.resize(sil.astype(np.uint8), (bgr.shape[1], bgr.shape[0]),
                         cv2.INTER_NEAREST).astype(bool)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "gmm":
        labels, n = segment_gmm(bgr, sil, args.k)
        print(f"GMM segmented into {n} components")
    else:
        labels, n = segment_chroma_thresh(bgr, sil, args.chroma_thresh)
        print(f"chroma-thresh produced {n} components (thresh={args.chroma_thresh})")

    for j in range(n):
        m = (labels == j).astype(np.uint8) * 255
        cv2.imwrite(str(out_dir / f"region_{j}.png"), m)
    viz = colorize_labels(labels)
    cv2.imwrite(str(out_dir / "regions_viz.png"), viz)
    print(f"wrote {n} region masks + regions_viz.png to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
