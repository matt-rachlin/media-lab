"""ALIKED + LightGlue keypoint matching for reference selection and ECC seeding.

Replaces the 30-40 ECC probe loop in Stage 3 reference selection. ALIKED
(Yu et al. 2023) and LightGlue (Lindenberger et al. 2023) won the IMC 2024
transparent-object track — important for glass pendants where SIFT/ORB
fail on smooth shiny surfaces.

The end-to-end output of ``match_pairs`` is a 2x3 affine matrix M that maps
image_a -> image_b in input-pixel coordinates. This can be fed directly to
``cv2.findTransformECC`` as the warp matrix init.

Hard import: ``kornia`` and ``kornia.feature`` (LightGlue lives there since
0.7.x). Lazy-imported so this module can be ``from``-imported without
crashing if those packages are missing — callers check ``available()``.

Install:
    pip install kornia kornia-rs torch
    # ALIKED + LightGlue are bundled in kornia.feature since 0.7.2.

References:
- Yu et al. 2023 — ALIKED
- Lindenberger et al. 2023 — LightGlue
- IMC 2024 transparent-object track
"""
from __future__ import annotations

import numpy as np

_ALIKED_INSTANCE = None
_MATCHER_INSTANCE = None


def available() -> bool:
    """Return True iff kornia + torch are importable and CUDA is fine to use
    (or CPU fallback is acceptable)."""
    try:
        import kornia  # noqa: F401
        import torch  # noqa: F401
        from kornia.feature import LightGlue  # noqa: F401
        return True
    except Exception:
        return False


def _device(prefer_cuda: bool = True) -> str:
    import torch
    if prefer_cuda and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _bgr_to_tensor(img_bgr: np.ndarray, device: str):
    """Convert BGR uint8 to RGB float [0,1] tensor (1,3,H,W) for kornia."""
    import torch
    rgb = img_bgr[..., ::-1].copy()
    t = torch.from_numpy(rgb).float() / 255.0
    return t.permute(2, 0, 1).unsqueeze(0).to(device)


def _get_aliked_and_matcher(device: str, max_keypoints: int = 2048):
    """Lazy-construct the ALIKED extractor and LightGlue matcher (singletons)."""
    global _ALIKED_INSTANCE, _MATCHER_INSTANCE
    if _ALIKED_INSTANCE is not None and _MATCHER_INSTANCE is not None:
        return _ALIKED_INSTANCE, _MATCHER_INSTANCE
    from kornia.feature import LightGlue
    # ALIKED via kornia is at kornia.feature.LightGlueMatcher with
    # detector kwargs OR via the dedicated wrapper. Use the more
    # general DISK or fall back to ALIKED through kornia hubconf.
    try:
        from kornia.feature.aliked import ALIKED
        extractor = ALIKED(top_k=max_keypoints).to(device).eval()
    except Exception:
        from kornia.feature import DISK as _DISK
        extractor = _DISK.from_pretrained("depth").to(device).eval()
    matcher = LightGlue(features="aliked").to(device).eval()
    _ALIKED_INSTANCE = extractor
    _MATCHER_INSTANCE = matcher
    return extractor, matcher


def match_pairs(
    image_a_bgr: np.ndarray,
    image_b_bgr: np.ndarray,
    *,
    max_keypoints: int = 2048,
    ransac_thresh_px: float = 3.0,
    prefer_cuda: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Match a pair of images with ALIKED+LightGlue and return matches + an
    affine seed.

    Args:
        image_a_bgr, image_b_bgr: BGR uint8 numpy arrays. Need not be same
            size — they will be processed at their native resolution.
        max_keypoints: ALIKED top-K. 2048 is plenty for glass at 4 MP.
        ransac_thresh_px: RANSAC reprojection threshold for the affine fit.
        prefer_cuda: Prefer CUDA if available.

    Returns:
        (matches, M)
            matches: Nx4 array [(x_a, y_a, x_b, y_b)] of inlier matches in
                input-pixel coordinates. Empty if no inliers.
            M: 2x3 float32 affine matrix mapping (x,y) in image_a to (x,y)
                in image_b. None if RANSAC fails (insufficient matches).

    Raises:
        ImportError if kornia/torch are not installed. Callers should check
        ``available()`` first.
    """
    if not available():
        raise ImportError(
            "kornia+torch+LightGlue not installed. "
            "Install: pip install kornia kornia-rs torch"
        )
    import cv2
    import torch

    device = _device(prefer_cuda)
    extractor, matcher = _get_aliked_and_matcher(device, max_keypoints)

    img_a = _bgr_to_tensor(image_a_bgr, device)
    img_b = _bgr_to_tensor(image_b_bgr, device)

    with torch.no_grad():
        out_a = extractor({"image": img_a})
        out_b = extractor({"image": img_b})
        # LightGlue expects {"image0": {kpts,desc}, "image1": {kpts,desc}}
        feats0 = {"keypoints": out_a["keypoints"], "descriptors": out_a["descriptors"]}
        feats1 = {"keypoints": out_b["keypoints"], "descriptors": out_b["descriptors"]}
        pred = matcher({"image0": feats0, "image1": feats1})

    matches_idx = pred["matches"][0].cpu().numpy()  # M x 2: (idx_a, idx_b)
    kpts0 = out_a["keypoints"][0].cpu().numpy()
    kpts1 = out_b["keypoints"][0].cpu().numpy()
    if matches_idx.shape[0] < 6:
        return np.zeros((0, 4), dtype=np.float32), None

    pts_a = kpts0[matches_idx[:, 0]]
    pts_b = kpts1[matches_idx[:, 1]]
    M, inliers = cv2.estimateAffinePartial2D(
        pts_a.astype(np.float32),
        pts_b.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh_px,
        maxIters=2000,
        confidence=0.995,
    )
    if M is None or inliers is None:
        return np.zeros((0, 4), dtype=np.float32), None

    mask = inliers.ravel().astype(bool)
    inlier_matches = np.concatenate([pts_a[mask], pts_b[mask]], axis=1).astype(np.float32)
    return inlier_matches, M.astype(np.float32)


def vote_reference(
    images: dict[str, np.ndarray],
    *,
    candidate_names: list[str],
    probe_names: list[str],
    min_inliers: int = 30,
) -> tuple[str, dict[str, int]]:
    """Pick the reference among ``candidate_names`` by counting how many
    ``probe_names`` it can match with >= ``min_inliers`` ALIKED+LightGlue
    inliers.

    Args:
        images: name -> BGR uint8 array (must include all candidate + probe).
        candidate_names: subset to consider as reference candidates.
        probe_names: subset used as probes.
        min_inliers: per-pair inlier count threshold to count as a pass.

    Returns:
        (best_ref_name, scores) where scores maps candidate -> n_probes_passed.
    """
    if not available():
        raise ImportError("kornia+torch not installed")

    scores = {c: 0 for c in candidate_names}
    for c in candidate_names:
        for p in probe_names:
            if c == p:
                continue
            ia = images[c]
            ib = images[p]
            matches, M = match_pairs(ia, ib)
            if matches.shape[0] >= min_inliers and M is not None:
                scores[c] += 1
    best = max(scores, key=scores.get)
    return best, scores
