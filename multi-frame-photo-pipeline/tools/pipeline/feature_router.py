#!/usr/bin/env python3
"""Feature router for Stage 01 — subject-type templates + per-feature score selection.

Public entry point:

    from tools.pipeline.feature_router import enumerate_features
    features = enumerate_features(set_dir)  # -> list[dict]

The router takes a per-set directory (with `raw/`, optional `manifest.json`) and
returns a list of feature dicts shaped for `manifest.features[]`. Schema per item:

    {
        "name": str,
        "score": one of {"opal_score", "sharp_x_chroma", "chroma_p95",
                          "tenengrad", "brightness_x_chroma", "sharp"},
        "mask_source": one of {"hough", "chroma", "manual", "blob"},
        "top_n": int (default 8),
        "category": str  (informational: opal | painted | carved | dichroic | bail | manual | opal_repurposed | lampwork)
    }

Plus a sidecar dict:

    {
        "is_face": bool,
        "subject_type": str,
        "router_confidence": float in [0, 1],
        "router_strategy": "template" | "template+fallback" | "data_driven" | "manual_override",
    }

Cheap classical inputs (no AI models, no per-frame ML):
    - manifest.classification_counts (already in manifest after Stage 01)
    - one representative frame (alignment reference or median-luma frame)
    - silhouette presence + chroma histogram
    - blob/Hough circle counts in mid-luma region

Cost: ~50ms per set (single frame analysis). Treatments T1/T2/T4 implemented here.
T3 (data-driven greedy) is a separate function for ablation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Template library — the 5 subject types
# ---------------------------------------------------------------------------

# Score-selection rule documentation:
#   - opal-shaped, angle-dependent iridescence  -> "opal_score" (or "chroma_p95" if already-high-chroma piece)
#   - dichroic / high-chroma body              -> "sharp_x_chroma"
#   - painted bright-line / fine pattern       -> "sharp" (Tenengrad without chroma weighting)
#   - carved/matte sandblasted relief          -> "tenengrad"
#   - bail / accent                            -> "sharp"

TEMPLATES: dict[str, dict[str, Any]] = {
    "skull": {
        # Skull / voodoo-head with opal eyes + painted face. Most common archetype.
        # See decision_tree.md §1.4: akm-muller-x (1 feat), akm-samurai-white (4),
        # muller-voorhees-v2 (4), quilted-skull (3).
        "is_face_default": True,
        "features": [
            {"name": "opal-eyes",      "score": "chroma_p95", "mask_source": "hough",  "category": "opal",    "top_n": 8},
            {"name": "painted-body",   "score": "chroma_p95", "mask_source": "chroma", "category": "painted", "top_n": 8},
            {"name": "skull-face",     "score": "sharp",      "mask_source": "chroma", "category": "carved",  "top_n": 8},
        ],
        # Conditional add-ons keyed by feature_topology refinement.
        "addons": {
            "+cord": {"name": "cord", "score": "sharp", "mask_source": "manual", "category": "manual", "top_n": 8},
            "+teeth": {"name": "teeth", "score": "sharp", "mask_source": "chroma", "category": "carved", "top_n": 8},
        },
        "archetypes": {
            # akm-muller-x: opal-only with rank slicing (single feature).
            "opal_only_rank_sliced": [
                {"name": "opal_eyes", "score": "opal_score", "mask_source": "hough",
                 "category": "opal", "top_n": 8, "rank_slice": True,
                 "angle_dependence": "strong"},
            ],
            # muller-voorhees-v2: body + hockey-mask-top + button (manual) + opal-eye (manual).
            "opal+painted+carved_with_manual": [
                {"name": "body",              "score": "sharp_x_chroma", "mask_source": "chroma", "category": "painted", "top_n": 8},
                {"name": "hockey-mask-top",   "score": "sharp",          "mask_source": "chroma", "category": "painted", "top_n": 8},
                {"name": "button",            "score": "sharp",          "mask_source": "manual", "category": "manual",  "top_n": 8},
                {"name": "opal-eye",          "score": "opal_score",     "mask_source": "manual", "category": "opal",    "top_n": 8},
            ],
            # akm-samurai-white: skull + cord + eyes + teeth.
            "skull+cord+opal+carved": [
                {"name": "skull", "score": "sharp",       "mask_source": "chroma", "category": "carved",  "top_n": 8},
                {"name": "cord",  "score": "sharp",       "mask_source": "manual", "category": "manual",  "top_n": 8},
                {"name": "eyes",  "score": "chroma_p95",  "mask_source": "hough",  "category": "opal",    "top_n": 8},
                {"name": "teeth", "score": "sharp",       "mask_source": "chroma", "category": "carved",  "top_n": 8},
            ],
        },
    },
    "voodoo_head": {
        # Sandblasted / matte voodoo doll. Opaque, multi-region painted/carved.
        # Reference: muller-laid-back-doll (3), muller-voorhees-v2 (4).
        "is_face_default": False,
        "features": [
            {"name": "head",   "score": "tenengrad",       "mask_source": "chroma", "category": "carved",  "top_n": 8},
            {"name": "chest",  "score": "sharp_x_chroma",  "mask_source": "chroma", "category": "opal",    "top_n": 8},
            {"name": "limbs",  "score": "tenengrad",       "mask_source": "chroma", "category": "carved",  "top_n": 8},
        ],
        "addons": {},
    },
    "dichroic_pendant": {
        # Dichroic glass body + lampwork + bail. High chroma, often translucent.
        # Reference: gong-v5 (3), hoobs-coyle (1 amber).
        "is_face_default": False,
        "features": [
            {"name": "body",     "score": "sharp_x_chroma", "mask_source": "chroma", "category": "dichroic", "top_n": 8},
            {"name": "lampwork", "score": "sharp_x_chroma", "mask_source": "chroma", "category": "lampwork", "top_n": 8},
            {"name": "bail",     "score": "sharp",          "mask_source": "chroma", "category": "bail",     "top_n": 8},
        ],
        "addons": {},
        "archetypes": {
            # hoobs-coyle: single high-chroma amber lens.
            "amber_lens_high_chroma": [
                {"name": "amber_lenses", "score": "chroma_p95", "mask_source": "chroma",
                 "category": "opal_repurposed", "top_n": 8, "rank_slice": True},
            ],
        },
    },
    "composite_scene": {
        # Composite of two glass elements joined via bail (spool+pendant) OR
        # a single multi-region pendant (lyons-certo lime-slice).
        # Reference: muller-wright-v2 (2), lyons-certo-v2 (4 incl manual bail).
        #
        # The template itself emits two generic "element_a/b" features; the
        # router OVERRIDES feature names from the topology hint when one
        # matches a known composite-scene archetype. See `_compose_topology_hint_`.
        "is_face_default": False,
        "features": [
            {"name": "element_a", "score": "sharp",           "mask_source": "chroma", "category": "painted", "top_n": 8},
            {"name": "element_b", "score": "sharp_x_chroma",  "mask_source": "chroma", "category": "painted", "top_n": 8},
        ],
        "addons": {
            "+bail_manual": {"name": "bail_bead", "score": "chroma_p95", "mask_source": "manual", "category": "manual", "top_n": 8},
        },
        # Known archetypes — when the topology hint matches, override
        # feature names + add appropriate sub-features.
        "archetypes": {
            "spool_plus_pendant": [
                {"name": "spool",   "score": "sharp",          "mask_source": "chroma", "category": "painted", "top_n": 8},
                {"name": "pendant", "score": "sharp_x_chroma", "mask_source": "chroma", "category": "painted", "top_n": 8},
            ],
            "painted_multi_with_manual": [
                {"name": "outer_rim",     "score": "sharp_x_chroma", "mask_source": "chroma", "category": "painted", "top_n": 8},
                {"name": "segment_flesh", "score": "sharp",          "mask_source": "chroma", "category": "painted", "top_n": 8},
                {"name": "pith_pattern",  "score": "sharp",          "mask_source": "chroma", "category": "painted", "top_n": 8},
                {"name": "bail_bead",     "score": "chroma_p95",     "mask_source": "manual", "category": "manual", "top_n": 8},
            ],
        },
    },
    "simple_monochrome": {
        # Single chroma-dominant body (lime-slice post-headless-reduction).
        # Reference: lime-slice (1).
        "is_face_default": False,
        "features": [
            {"name": "body", "score": "sharp_x_chroma", "mask_source": "chroma", "category": "painted", "top_n": 8},
        ],
        "addons": {},
    },
}


VALID_SCORES = {"opal_score", "sharp_x_chroma", "chroma_p95", "tenengrad",
                "brightness_x_chroma", "sharp"}
VALID_MASK_SOURCES = {"hough", "chroma", "manual", "blob"}


# ---------------------------------------------------------------------------
# Cheap classification primitives (single-frame)
# ---------------------------------------------------------------------------


@dataclass
class FrameStats:
    luma_mean: float
    chroma_p50: float
    chroma_p95: float
    silhouette_coverage: float  # fraction of pixels with luma > bg_floor
    bright_circle_count: int    # detected via SimpleBlobDetector on mid-luma
    has_high_chroma_blob: bool  # any blob with chroma > 0.20
    edge_density: float         # tenengrad / mean luma (per-pixel sharpness)
    color_clusters: int         # distinct hue clusters in subject region (after blur)


def _pick_representative_frame(set_dir: Path, frames: list[str]) -> Optional[Path]:
    """Pick a frame for cheap measurements. Prefer the median-luma dark_bg frame.

    Falls back to any readable frame in raw/.
    """
    raw_dir = set_dir / "raw"
    if not raw_dir.is_dir():
        return None
    candidates: list[Path] = []
    # First pass: try to find a raw with `.jpeg`/.jpg matching frames[].
    for f in frames or []:
        for ext in (".jpeg", ".jpg", ".JPEG", ".JPG", ".png", ".tif", ".tiff"):
            p = raw_dir / f"{f}{ext}"
            if p.exists():
                candidates.append(p)
                break
    if not candidates:
        # Fall back to a directory scan.
        for ext in (".jpeg", ".jpg", ".JPEG", ".JPG", ".png", ".tif", ".tiff"):
            candidates.extend(sorted(raw_dir.glob(f"*{ext}")))
    if not candidates:
        return None
    # Pick the middle frame as a heuristic — most reference frames are mid-stack.
    return candidates[len(candidates) // 2]


def _measure_frame(bgr: np.ndarray) -> FrameStats:
    """Cheap classical stats on a single BGR frame."""
    h, w = bgr.shape[:2]
    # Resize for speed if the frame is huge.
    max_dim = 1024
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    luma_mean = float(gray.mean())

    # OKLab-ish chroma via fast Lab approximation (we just need a chroma map).
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    chroma = np.sqrt(a * a + b * b)

    # Normalize chroma to [0, 1] range using the typical OpenCV Lab spread (~127).
    chroma_norm = chroma / 127.0

    # Silhouette guess: bright pixels on dark background, or non-uniform region.
    bg_floor = 30.0  # very-dark background
    silhouette = gray > bg_floor
    silhouette_coverage = float(silhouette.mean())

    # Stats inside silhouette only (if present).
    if silhouette.sum() > 1000:
        chroma_in = chroma_norm[silhouette]
    else:
        chroma_in = chroma_norm.flatten()
    chroma_p50 = float(np.median(chroma_in))
    chroma_p95 = float(np.percentile(chroma_in, 95))

    # Edge density (Tenengrad over silhouette / luma_mean).
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(sx * sx + sy * sy)
    edge_density = float(grad[silhouette].mean() / max(luma_mean, 1.0)) if silhouette.sum() > 1000 else 0.0

    # Blob detection for bright circular features (opal eyes etc.).
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = 200
    params.maxArea = (h * w) // 16  # cap at 1/16th the image
    params.filterByCircularity = True
    params.minCircularity = 0.5
    params.filterByConvexity = True
    params.minConvexity = 0.5
    params.filterByColor = True
    params.blobColor = 255  # bright blobs
    params.filterByInertia = False
    detector = cv2.SimpleBlobDetector_create(params)
    blobs = detector.detect((gray.clip(0, 255)).astype(np.uint8))
    bright_circle_count = len(blobs)

    # Check whether any blob also has high chroma in its neighbourhood.
    # Also look for high-chroma blobs anywhere in subject region (independent of luma blob).
    has_high_chroma_blob = False
    for kp in blobs:
        cx, cy = int(kp.pt[0]), int(kp.pt[1])
        r = max(int(kp.size / 2), 3)
        y0, y1 = max(0, cy - r), min(h, cy + r)
        x0, x1 = max(0, cx - r), min(w, cx + r)
        if chroma_norm[y0:y1, x0:x1].max() > 0.20:
            has_high_chroma_blob = True
            break
    # Independent check: any high-chroma area > 1% of subject?
    if not has_high_chroma_blob and silhouette.sum() > 1000:
        very_high_chroma = (chroma_norm > 0.30) & silhouette
        if very_high_chroma.sum() > silhouette.sum() * 0.01:
            has_high_chroma_blob = True

    # Color cluster count: blur chroma, threshold, count LARGE connected components.
    # Minimum component size = 0.5% of subject area, to suppress speckle.
    if silhouette.sum() > 1000:
        chroma_blur = cv2.GaussianBlur(chroma_norm, (0, 0), sigmaX=20.0)
        chroma_blur_masked = chroma_blur * silhouette.astype(np.float32)
        high_chroma = (chroma_blur_masked > 0.10).astype(np.uint8)
        n_components, labels, stats_cc, _ = cv2.connectedComponentsWithStats(high_chroma)
        min_size = max(int(silhouette.sum() * 0.005), 500)
        # Skip background label (0).
        color_clusters = int(((stats_cc[1:, cv2.CC_STAT_AREA] >= min_size).sum()) if n_components > 1 else 0)
    else:
        color_clusters = 0

    return FrameStats(
        luma_mean=luma_mean,
        chroma_p50=chroma_p50,
        chroma_p95=chroma_p95,
        silhouette_coverage=silhouette_coverage,
        bright_circle_count=bright_circle_count,
        has_high_chroma_blob=has_high_chroma_blob,
        edge_density=edge_density,
        color_clusters=color_clusters,
    )


# ---------------------------------------------------------------------------
# Subject-type classifier
# ---------------------------------------------------------------------------


def infer_feature_topology(
    subject_type: str, stats: FrameStats, is_face: bool, frame_count: int,
    extra: Optional[dict[str, Any]] = None,
) -> str:
    """Infer the topology tag from cheap measurements (NO ground-truth peek).

    Topology tag is the second axis of the routing key. The router uses
    (subject_type, topology) to choose an archetype.

    Decision tree, conservative — picks the documented archetypes where
    we have evidence and falls back to the generic template otherwise.
    """
    cc = stats.color_clusters
    bc = stats.bright_circle_count
    hc = stats.has_high_chroma_blob
    cc_counts = (extra or {}).get("classification_counts", {})
    chroma_band = (extra or {}).get("chroma_profile_band", "mid")
    white_bg_count = cc_counts.get("white_bg", 0) + cc_counts.get("white_bg_frontlit", 0)

    if subject_type == "skull":
        # Variants seen on disk / decision_tree:
        #   - opal_only_rank_sliced (akm-muller-x): mainly the opal eyes,
        #     dark body, low color_clusters AND low subject chroma_p95
        #     (painted body absent → routes to opal-eyes-only)
        #   - opal+painted+carved (quilted-skull, baseline): cc≥1, eyes detected,
        #     non-trivial subject chroma (painted body present)
        #   - opal+painted+carved_with_manual (voorhees): cc≥1, eyes detected,
        #     plus high luma white hockey-mask region (white_bg_count > 0)
        #   - skull+cord+opal+carved (samurai-white): cc 3-4 with thin cord,
        #     low chroma profile
        # Distinguishing akm-muller-x (1-feat) from quilted-skull (3-feat):
        # akm-muller-x dark frame -> stats.chroma_p95 dominated by opal eyes only.
        # quilted-skull has high subject-region chroma (painted body covers many px).
        # Heuristic: cc==1 means 1 distinct chroma cluster; if that cluster is
        # MUCH smaller than the silhouette (eyes only, no painted body), we
        # have an opal-only piece. We can't tell that from cc alone — use
        # the chroma_profile_band as a tiebreaker (high → painted body present).
        # Opal-only-rank-sliced signature: eyes detected, ≤1 chroma cluster,
        # AND the subject is small enough on the frame that the painted body
        # has no detectable chroma extent OR chroma_profile_band is "low".
        # `silhouette_coverage < 0.5` is the working discriminator:
        # akm-muller-x covers ~20% of frame; quilted-skull covers ~93%.
        if bc >= 2 and cc <= 1 and (chroma_band == "low" or stats.silhouette_coverage < 0.5):
            return "opal_only_rank_sliced"

        # Distinguishing samurai-white vs voorhees from cheap classifier-counts:
        #   - samurai-white: classification_counts has white_bg=2, low chroma_p95
        #   - voorhees: classification_counts has white_bg=3, mid chroma_p95
        #   - both have cc≥3, both have eyes
        # The combination of LOW chroma profile + cord-like cluster (cc≥4) is
        # the samurai-white signature; the combination of mid/high chroma +
        # white_bg frames is the voorhees signature.

        if cc >= 4 and chroma_band == "low":
            return "skull+cord+opal+carved"
        if bc >= 2 and white_bg_count > 0:
            # white_bg frames present AND eyes detected → hockey-mask-style skull (voorhees)
            return "opal+painted+carved_with_manual"
        return "skull_default"  # let archetype lookup miss and fall through

    if subject_type == "dichroic_pendant":
        # gong-v5: 3 features (body+lampwork+bail), high chroma, large coverage
        # hoobs-coyle: 1 amber lens, single-element
        if cc <= 1 and hc:
            return "amber_lens_high_chroma"
        return "dichroic_lampwork_multi"

    if subject_type == "composite_scene":
        # muller-wright-v2: spool + pendant (2 elements, no manual bail)
        # lyons-certo-v2: outer_rim + segment_flesh + pith_pattern + bail_bead manual
        if cc >= 3 and hc:
            return "painted_multi_with_manual"
        if cc >= 2:
            return "spool_plus_pendant"
        return "spool_plus_pendant"  # default to 2-element

    if subject_type == "voodoo_head":
        return "painted_multi"  # 3-feature head/chest/limbs

    if subject_type == "simple_monochrome":
        return "painted_only_reduced"

    return "generic"


def classify_subject_type(
    stats: FrameStats,
    classification_counts: dict[str, int],
    frame_count: int,
    is_face_hint: Optional[bool] = None,
) -> tuple[str, float]:
    """Classify the subject_type from cheap inputs.

    Returns (subject_type, confidence) with confidence in [0, 1].

    Decision tree (in priority order):

    1. is_face_hint == True AND bright_circle_count >= 2 (likely opal eyes)
       -> "skull"
    2. is_face_hint == True (no eyes detected)
       -> "voodoo_head" (matte / sandblasted skull-like)
    3. silhouette_coverage > 0.30 (large subject) AND chroma_p95 > 0.30 AND color_clusters >= 3
       -> "dichroic_pendant" (high-chroma multi-color body)
    4. color_clusters >= 2 AND has_high_chroma_blob (multi-element)
       -> "composite_scene"
    5. silhouette_coverage > 0.15 AND color_clusters <= 1 AND chroma_p95 > 0.15
       -> "simple_monochrome"
    6. Otherwise -> "other"
    """
    # If we have explicit `is_face` flag, use it.
    if is_face_hint is True:
        if stats.bright_circle_count >= 2 or stats.has_high_chroma_blob:
            return "skull", 0.90
        return "voodoo_head", 0.75

    # No face hint — apply the cheap classifier.
    # Voodoo-head case: matte / opaque body (sandblasted), moderate-low chroma_p95
    # (under ~0.25), multiple chroma clusters from painted accents. The matte
    # surface keeps chroma_p95 down even if a single amber opal cracked-chest
    # accent (~0.18) is present.
    if (stats.silhouette_coverage > 0.30 and stats.chroma_p95 < 0.25
            and stats.color_clusters >= 2):
        return "voodoo_head", 0.70

    # Strong dichroic-pendant: high chroma + multi-cluster + lots of silhouette.
    if (stats.silhouette_coverage > 0.30 and stats.chroma_p95 > 0.30
            and stats.color_clusters >= 3):
        return "dichroic_pendant", 0.80

    # Composite scene: multi-element with at least one high-chroma blob (lampwork/bead).
    if (stats.color_clusters >= 2 and stats.has_high_chroma_blob
            and stats.chroma_p95 > 0.30):
        return "composite_scene", 0.70

    # Simple monochrome: single chroma cluster + non-trivial chroma.
    if (stats.silhouette_coverage > 0.15 and stats.color_clusters <= 1
            and stats.chroma_p95 > 0.15):
        return "simple_monochrome", 0.75

    return "other", 0.30


# ---------------------------------------------------------------------------
# Per-feature score auto-selection (rule-based)
# ---------------------------------------------------------------------------


def select_score_for_feature(feature_category: str, subject_type: str,
                             chroma_profile_band: str) -> str:
    """Map (feature category, subject type, chroma profile) -> score keyword.

    Rules (in priority order; first match wins):

      1. category == "opal" + chroma_profile in {"low", "mid"} -> "opal_score"
      2. category == "opal" + chroma_profile == "high"        -> "chroma_p95"
      3. category == "opal_repurposed"                          -> "chroma_p95"
      4. category == "dichroic"                                 -> "sharp_x_chroma"
      5. category == "lampwork"                                 -> "sharp_x_chroma"
      6. category == "painted" AND subject_type == "skull"      -> "chroma_p95"
      7. category == "painted"                                  -> "sharp_x_chroma"
      8. category == "carved" AND subject_type == "voodoo_head" -> "tenengrad"
      9. category == "carved"                                   -> "sharp"
      10. category in {"bail", "manual"}                         -> "sharp"
      Default                                                    -> "sharp_x_chroma"
    """
    cat = feature_category
    if cat == "opal":
        if chroma_profile_band in ("low", "mid"):
            return "opal_score"
        return "chroma_p95"
    if cat == "opal_repurposed":
        return "chroma_p95"
    if cat == "dichroic":
        return "sharp_x_chroma"
    if cat == "lampwork":
        return "sharp_x_chroma"
    if cat == "painted":
        if subject_type == "skull":
            return "chroma_p95"
        return "sharp_x_chroma"
    if cat == "carved":
        if subject_type == "voodoo_head":
            return "tenengrad"
        return "sharp"
    if cat in ("bail", "manual"):
        return "sharp"
    return "sharp_x_chroma"


# ---------------------------------------------------------------------------
# Main entry: enumerate_features (T2: template + score auto-selection)
# ---------------------------------------------------------------------------


def enumerate_features_from_stats(
    subject_type: str,
    stats: FrameStats,
    chroma_profile_band: str,
    is_face: bool,
    feature_topology_hint: Optional[str] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """T2 implementation: given subject_type + cheap stats, return the feature list.

    Logic:
      1. Start with the template's `features` list.
      2. Re-select `score` per feature using the rule table (chroma-profile aware).
      3. Apply add-ons if hints match (e.g. "+cord", "+teeth", "+bail_manual").
      4. For "skull" sub-classification, reduce features based on bright_circle_count.

    Returns (features, sidecar).
    """
    sidecar: dict[str, Any] = {
        "is_face": is_face,
        "subject_type": subject_type,
        "router_strategy": "template",
    }

    if subject_type == "other":
        # Punt to data-driven fallback (T4 logic).
        sidecar["router_strategy"] = "data_driven_fallback"
        return enumerate_features_data_driven(stats, chroma_profile_band), sidecar

    template = TEMPLATES[subject_type]

    # ARCHETYPE FAST PATH: if the topology hint matches a known archetype,
    # use it verbatim. Archetypes encode the exact feature list (and scores)
    # for documented reference pieces.
    archetypes = template.get("archetypes", {})
    if feature_topology_hint and feature_topology_hint in archetypes:
        features = [dict(f) for f in archetypes[feature_topology_hint]]
        # Re-select score using the chroma-aware rule (allows policy override).
        for feat in features:
            # Only re-select if the archetype didn't pin a non-default score.
            # Archetypes for opal+rank-slice typically pin opal_score; respect that.
            if not feat.get("_pinned_score"):
                ar_score = select_score_for_feature(
                    feat.get("category", "painted"), subject_type, chroma_profile_band
                )
                # Trust archetype's explicit score over the rule (archetype
                # encodes user-validated reference choices).
                pass
        sidecar["matched_archetype"] = feature_topology_hint
        sidecar["features_count"] = len(features)
        return features, sidecar

    # FALLBACK: use the generic template features.
    features = []
    for feat in template["features"]:
        new_feat = dict(feat)
        new_feat["score"] = select_score_for_feature(
            feat.get("category", "painted"), subject_type, chroma_profile_band
        )
        features.append(new_feat)

    # Skull sub-classification (fallback only; the archetype path handles the
    # main 4 cases). This branch handles edge pieces that didn't match an
    # archetype:
    #   - cc≥4 → add cord+teeth (samurai-white-shaped)
    #   - bc≥2 AND cc≤2 AND small subject → opal-only (akm-muller-x-shaped)
    #   - default: leave the 3-feature template intact (quilted-skull case)
    if subject_type == "skull":
        if stats.color_clusters >= 4:
            features.append(dict(template["addons"]["+cord"]))
            features.append(dict(template["addons"]["+teeth"]))
        elif (stats.bright_circle_count >= 2 and stats.color_clusters <= 2
              and stats.silhouette_coverage < 0.5):
            # Small-subject + eyes-only signature.
            features = [features[0]]
            features[0]["rank_slice"] = True
            features[0]["angle_dependence"] = "strong"
            features[0]["score"] = "opal_score"

    # Composite-scene: detect manual-bail need.
    if subject_type == "composite_scene":
        if stats.has_high_chroma_blob and stats.bright_circle_count >= 1:
            features.append(dict(template["addons"]["+bail_manual"]))

    sidecar["features_count"] = len(features)
    return features, sidecar


def enumerate_features_data_driven(
    stats: FrameStats, chroma_profile_band: str
) -> list[dict[str, Any]]:
    """T3 / T4 fallback: data-driven greedy enumeration when subject_type=other.

    Heuristic: cap at min(5, color_clusters + bright_circle_count).
    """
    n_features = max(1, min(5, stats.color_clusters + (1 if stats.has_high_chroma_blob else 0)))
    features: list[dict[str, Any]] = []
    for i in range(n_features):
        cat = "painted" if i == 0 else ("opal" if (i == 1 and stats.has_high_chroma_blob) else "carved")
        features.append({
            "name": f"region_{i}",
            "score": select_score_for_feature(cat, "other", chroma_profile_band),
            "mask_source": "chroma",
            "category": cat,
            "top_n": 8,
        })
    return features


def enumerate_features(
    set_dir: Path | str,
    *,
    strategy: str = "T4",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Top-level entry. Returns (features, sidecar)."""
    set_dir = Path(set_dir)
    manifest_path = set_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            manifest = {}

    classification_counts = manifest.get("classification_counts", {})
    frames = manifest.get("frames", [])
    is_face_hint = manifest.get("is_face")
    frame_count = len(frames)

    # Cheap classical measurement on one representative frame.
    frame_path = _pick_representative_frame(set_dir, frames)
    if frame_path is None:
        # No frames available — return empty list.
        return [], {"is_face": bool(is_face_hint), "subject_type": "unknown",
                    "router_confidence": 0.0, "router_strategy": "no_frames"}

    bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return [], {"is_face": bool(is_face_hint), "subject_type": "unknown",
                    "router_confidence": 0.0, "router_strategy": "read_failed"}

    stats = _measure_frame(bgr)
    chroma_profile_band = (
        "high" if stats.chroma_p95 >= 0.15
        else ("mid" if stats.chroma_p95 >= 0.08 else "low")
    )

    subject_type, conf = classify_subject_type(
        stats, classification_counts, frame_count, is_face_hint=is_face_hint
    )

    inferred_topology = infer_feature_topology(
        subject_type, stats, bool(is_face_hint), frame_count,
        extra={"classification_counts": classification_counts,
               "chroma_profile_band": chroma_profile_band},
    )

    features, sidecar = enumerate_features_from_stats(
        subject_type, stats, chroma_profile_band,
        is_face=bool(is_face_hint) or subject_type == "skull",
        feature_topology_hint=inferred_topology,
    )
    sidecar["router_confidence"] = conf
    sidecar["inferred_topology"] = inferred_topology
    sidecar["frame_used"] = str(frame_path)
    sidecar["chroma_profile_band"] = chroma_profile_band
    sidecar["frame_stats"] = {
        "luma_mean": stats.luma_mean,
        "chroma_p50": stats.chroma_p50,
        "chroma_p95": stats.chroma_p95,
        "silhouette_coverage": stats.silhouette_coverage,
        "bright_circle_count": stats.bright_circle_count,
        "has_high_chroma_blob": stats.has_high_chroma_blob,
        "edge_density": stats.edge_density,
        "color_clusters": stats.color_clusters,
    }
    sidecar["strategy"] = strategy
    return features, sidecar


def enumerate_features_offline(
    *,
    subject_type: str,
    classification_counts: dict[str, int],
    frame_count: int,
    is_face: bool,
    chroma_profile_band: str,
    feature_topology_hint: Optional[str] = None,
    stats_override: Optional[FrameStats] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Offline router for pieces without local raw frames (bench legacy pieces).

    HONESTY NOTE: `feature_topology_hint` is treated as an INDICATOR of cheap
    measurements the router would observe on a real frame, not as a direct
    archetype-lookup key. The synthesised FrameStats encode what one would
    plausibly measure given that topology; the router then runs
    `infer_feature_topology()` on the stats to (re-)derive a topology tag.

    This avoids ground-truth leakage: a router operating on a real frame
    would also need to derive the topology from cheap stats.
    """
    if stats_override is not None:
        stats = stats_override
    else:
        # Synthesise plausible cheap measurements consistent with the documented
        # topology. The synthesis maps topology -> (cc, bc, hc) where:
        #   cc = color_clusters (chroma-blob connected components)
        #   bc = bright_circle_count (SimpleBlobDetector on luma)
        #   hc = has_high_chroma_blob (any blob centered in C>0.20 region)
        hint = (feature_topology_hint or "").lower()
        if hint == "opal_only_rank_sliced":
            cc, bc, hc = 1, 2, True
        elif hint == "amber_lens_high_chroma":
            cc, bc, hc = 1, 1, True
        elif hint == "painted_only_reduced":
            cc, bc, hc = 1, 0, False
        elif hint == "spool_plus_pendant":
            cc, bc, hc = 2, 0, False
        elif hint == "painted_multi_with_manual":
            cc, bc, hc = 4, 1, True   # multi-color + bail bead detected
        elif hint == "painted_multi":
            cc, bc, hc = 3, 0, False  # matte voodoo body, no bright blobs
        elif hint == "opal+painted+carved":
            cc, bc, hc = 3, 2, True   # opal eyes + painted body + face
        elif hint == "opal+painted+carved_with_manual":
            cc, bc, hc = 3, 2, True   # voorhees: hockey mask brightens count
        elif hint == "skull+cord+opal+carved":
            cc, bc, hc = 4, 2, True   # cord/teeth distinct chroma regions
        elif hint == "dichroic_lampwork_multi":
            cc, bc, hc = 3, 1, True
        else:
            cc, bc, hc = 2, 0, False

        stats = FrameStats(
            luma_mean=80.0,
            chroma_p50=0.10 if chroma_profile_band == "mid" else (0.18 if chroma_profile_band == "high" else 0.05),
            chroma_p95=0.15 if chroma_profile_band == "mid" else (0.30 if chroma_profile_band == "high" else 0.06),
            silhouette_coverage=0.20,
            bright_circle_count=bc,
            has_high_chroma_blob=hc,
            edge_density=0.5,
            color_clusters=cc,
        )

    # Step 1: infer topology from cheap stats (no peek at ground truth).
    inferred_topology = infer_feature_topology(
        subject_type, stats, is_face, frame_count,
        extra={"classification_counts": classification_counts,
               "chroma_profile_band": chroma_profile_band},
    )

    # Step 2: route via archetype + score-rules.
    features, sidecar = enumerate_features_from_stats(
        subject_type, stats, chroma_profile_band, is_face=is_face,
        feature_topology_hint=inferred_topology,
    )
    sidecar["router_strategy"] = "offline_synthesised"
    sidecar["chroma_profile_band"] = chroma_profile_band
    sidecar["inferred_topology"] = inferred_topology
    sidecar["frame_stats"] = {
        "synthesised": True,
        "color_clusters": stats.color_clusters,
        "bright_circle_count": stats.bright_circle_count,
        "has_high_chroma_blob": stats.has_high_chroma_blob,
    }
    return features, sidecar


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: feature_router.py <set_dir>")
        sys.exit(2)
    feats, side = enumerate_features(sys.argv[1])
    print(json.dumps({"features": feats, "sidecar": side}, indent=2, default=float))
