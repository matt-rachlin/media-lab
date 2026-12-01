"""Stage-2 feature-mask detection router (E-A3 deliverable).

Given a per-feature spec from `manifest.features[*]` plus upstream signals
from E-A1 (`feature_router`) and E-A2 (`segmentation_router`), choose:

- detector (`"hough"` | `"blob"` | `"chroma_gmm"` | `"manual"`)
- detector parameters (per-detector dict)
- fallback chain (list of detectors to try if primary returns empty mask)
- confidence (HIGH / MEDIUM / LOW reflecting bench coverage)

The routing table is the OUTPUT of E-A3; numbers in this module reflect the
verdict in `experiments/active/feature_mask_routing/REPORT.md` (see
`decision.md` for the binding adoption status).

Cheap-signals contract: the router NEVER loads a heavy model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional


@dataclass
class FeatureMaskConfig:
    detector: str
    params: dict[str, Any] = field(default_factory=dict)
    fallback_chain: list[str] = field(default_factory=list)
    rationale: str = ""
    confidence: str = "MEDIUM"  # HIGH | MEDIUM | LOW

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Archetype lookup (per E-A1 + E-A3 bench finding for bail)
# ---------------------------------------------------------------------------

# Features that should ALWAYS route to manual regardless of topology/chroma.
# Drawn from E-A1 archetypes + the E-A3 bench finding that lyons-certo
# bail_bead achieves IoU=1.000 with manual vs IoU=0.016 with auto.
MANUAL_ARCHETYPES: set[tuple[str, str]] = {
    ("lyons-certo-v2", "bail_bead"),
    ("muller-voorhees-v2", "button"),
    ("muller-voorhees-v2", "opal-eye"),
    ("akm-samurai-white", "cord"),
    ("muller-laid-back-doll-mini", "head"),
    ("muller-laid-back-doll-mini", "chest"),
    ("muller-laid-back-doll-mini", "limbs"),
}


# ---------------------------------------------------------------------------
# Internal-marks detector (cheap classical signal)
# ---------------------------------------------------------------------------

def detect_internal_marks(bgr, mask=None) -> dict:
    """Return {edge_density: float, has_marks: bool}.

    Sobel-gradient mean inside `mask` (or whole frame if None).
    Threshold: edge_density > 25 on uint8-gradient -> marks present.

    Calibrated on E-A3 bench:
      - quilted-skull opal-eyes (real iridescence): ed ~ 37 -> True
      - lyons-certo bail_bead (clean lampwork): ed ~ 5 -> False
    """
    import cv2
    import numpy as np
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(sx * sx + sy * sy)
    if mask is None:
        ed = float(grad.mean())
    else:
        inside = mask > 64
        if inside.sum() == 0:
            return {"edge_density": 0.0, "has_marks": False}
        ed = float(grad[inside].mean())
    return {"edge_density": ed, "has_marks": bool(ed > 25.0)}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def _chroma_gmm_params(chroma_band: str, base_min: float = 0.05,
                        base_hue_tol: float = 0.6,
                        base_top_p: int = 80,
                        base_close: int = 15) -> dict:
    """Adapt chroma_gmm parameters by chroma profile band (E-A3 T4 win)."""
    if chroma_band == "low":
        return {"chroma_min": round(base_min * 0.7, 4), "hue_tol": base_hue_tol,
                "top_k_p": base_top_p, "morph_close_px": base_close}
    if chroma_band == "high":
        return {"chroma_min": round(base_min * 1.3, 4),
                "hue_tol": min(1.0, base_hue_tol * 1.2),
                "top_k_p": base_top_p, "morph_close_px": base_close}
    return {"chroma_min": base_min, "hue_tol": base_hue_tol,
            "top_k_p": base_top_p, "morph_close_px": base_close}


def choose_feature_mask(
    set_dir: Path | str,
    feature: dict,
    features: Optional[list[dict]] = None,
    seg_config: Any = None,
    *,
    piece_id_override: Optional[str] = None,
    silhouette_bbox_diag: Optional[float] = None,
) -> FeatureMaskConfig:
    """Return a FeatureMaskConfig for the given feature.

    Inputs (all optional except feature):
      - set_dir: per-set directory. Used to read manifest for piece_id
        (parent dir name) and chroma_profile_band (from
        manifest.router_sidecar.01_features.chroma_profile_band).
      - feature: one entry from manifest.features[]. Required keys:
          name (str)
        Optional keys read by the router:
          mask_source (str)            -- operator override; if set to
                                          anything but "auto", router defers
          internal_marks_present (bool)-- if absent, will be inferred at
                                          runtime by caller via
                                          detect_internal_marks()
          category (str)               -- from E-A1 feature_router
                                          (opal | painted | carved | bail |
                                           manual | dichroic | lampwork |
                                           opal_repurposed)
      - features: full feature list (unused at v1; reserved for cross-feature
        consistency checks)
      - seg_config: output of E-A2 segmentation_router (unused at v1;
        reserved for resolution-scaling)
      - piece_id_override: if set, used instead of set_dir.parent.name for
        archetype lookup (useful for bench / testing)
      - silhouette_bbox_diag: bbox diagonal in pixels. If provided, the
        adaptive parameter scaling (T4) kicks in.

    Operator-override rule: if `feature.get("mask_source")` is one of
    {"hough", "chroma", "blob", "manual"}, the router returns a config
    using that detector with default params, marked `rationale=operator_override`.
    """
    set_dir = Path(set_dir) if set_dir else None

    # 1. Operator override path.
    op_ms = feature.get("mask_source")
    if op_ms in ("hough", "chroma", "chroma_gmm", "blob", "manual",
                 "simple_blob_detector", "hertzmann_seitz_gmm"):
        # Map legacy names.
        ALIASES = {
            "chroma": "chroma_gmm", "hertzmann_seitz_gmm": "chroma_gmm",
            "simple_blob_detector": "blob",
        }
        det = ALIASES.get(op_ms, op_ms)
        # Default params per detector
        defaults = _default_params(det, feature, "mid")
        return FeatureMaskConfig(
            detector=det,
            params=defaults,
            fallback_chain=["manual"] if det != "manual" else [],
            rationale=f"operator override (mask_source={op_ms})",
            confidence="HIGH",
        )

    # 2. Archetype lookup.
    piece_id = piece_id_override
    if piece_id is None and set_dir is not None:
        # Walk up to find piece_id (parent of set_dir is the piece root in standard layout).
        piece_id = set_dir.parent.name if set_dir.parent else None
    if piece_id and (piece_id, feature.get("name")) in MANUAL_ARCHETYPES:
        return FeatureMaskConfig(
            detector="manual",
            params={},
            fallback_chain=[],
            rationale=f"archetype-pinned manual: ({piece_id}, {feature.get('name')})",
            confidence="HIGH",
        )

    # 3. Topology-based routing.
    topology = _infer_topology(feature)
    marks = bool(feature.get("internal_marks_present", False))
    chroma_band = _read_chroma_band(set_dir) if set_dir else "mid"

    return _route_by_topology(topology, marks, chroma_band, feature,
                               silhouette_bbox_diag=silhouette_bbox_diag)


def _default_params(detector: str, feature: dict, chroma_band: str) -> dict:
    if detector == "hough":
        return {"dp": 1.5, "min_dist": 80, "param1": 80, "param2": 30,
                "min_r": 30, "max_r": 120}
    if detector == "blob":
        return {"min_area": 1000, "max_area": 200000,
                "min_circularity": 0.6, "invert": True}
    if detector == "chroma_gmm":
        return _chroma_gmm_params(
            chroma_band,
            base_min=feature.get("chroma_min", 0.05),
            base_hue_tol=feature.get("hue_tol", 0.6),
        )
    return {}


def _infer_topology(feature: dict) -> str:
    """Infer topology tag from feature category/name."""
    # E-A1 category mapping
    cat = (feature.get("category") or "").lower()
    name = (feature.get("name") or "").lower()
    if cat == "opal" or "opal" in name or "eye" in name:
        return "opal"
    if cat == "bail" or "bail" in name:
        return "bail"
    # Decal-style first (thin radiating lines / divider patterns)
    if "pith" in name or "decal" in name or "divider" in name or "stripe" in name:
        return "painted_decal"
    if cat in ("painted",) or "painted" in name or "body" in name or "flesh" in name or "rim" in name:
        return "painted"
    if cat == "carved" or "carved" in name or "face" in name or "skull" in name:
        return "carved_relief"
    if cat in ("dichroic",):
        return "dichroic"
    if cat in ("lampwork",):
        return "lampwork"
    if cat in ("manual",):
        return "manual_other"
    if "cord" in name or "chain" in name or "hair" in name:
        return "cord"
    return "painted"  # safe default


def _read_chroma_band(set_dir: Path) -> str:
    """Read chroma_profile_band from manifest.router_sidecar.01_features if set."""
    try:
        m = json.loads((set_dir / "manifest.json").read_text())
    except Exception:
        return "mid"
    return (m.get("router_sidecar", {})
              .get("01_features", {})
              .get("chroma_profile_band", "mid"))


def _route_by_topology(
    topology: str, marks: bool, chroma_band: str, feature: dict,
    *, silhouette_bbox_diag: Optional[float] = None,
) -> FeatureMaskConfig:
    """Core routing table. See PIPELINE_SPEC.md §3."""

    # opal — split by internal_marks_present
    if topology == "opal":
        if marks:
            # E-A3 bench: real iridescent opal-eyes — blob fails (returns 0),
            # Hough over-detects (98 circles at canonical params). Manual is
            # the operationally correct answer.
            return FeatureMaskConfig(
                detector="manual",
                params={},
                fallback_chain=[],
                rationale=("topology=opal with internal marks -> manual "
                           "(E-A3 finding: both auto-detectors fail on real "
                           "iridescent opal)"),
                confidence="LOW",
            )
        # Clean opal — blob first, hough fallback
        bp = {"min_area": 1000, "max_area": 200000,
              "min_circularity": 0.6, "invert": True}
        if silhouette_bbox_diag is not None:
            s2 = (silhouette_bbox_diag / 2400.0) ** 2
            bp["min_area"] = max(100, int(round(bp["min_area"] * s2)))
            bp["max_area"] = max(1000, int(round(bp["max_area"] * s2)))
        return FeatureMaskConfig(
            detector="blob",
            params=bp,
            fallback_chain=["hough", "manual"],
            rationale="topology=opal clean -> blob; hough fallback",
            confidence="LOW",  # uncovered stratum
        )

    # bail — always manual
    if topology == "bail":
        return FeatureMaskConfig(
            detector="manual",
            params={},
            fallback_chain=[],
            rationale=("topology=bail -> manual archetype default "
                       "(E-A3: +0.984 IoU vs auto on lyons-certo bail_bead)"),
            confidence="HIGH",
        )

    # painted (clean)
    if topology == "painted":
        params = _chroma_gmm_params(chroma_band)
        return FeatureMaskConfig(
            detector="chroma_gmm",
            params=params,
            fallback_chain=["manual"],
            rationale=f"topology=painted, chroma_band={chroma_band} -> chroma_gmm",
            confidence="MEDIUM",
        )

    # painted_decal — use T3 settings (T4 over-aggressive)
    if topology == "painted_decal":
        return FeatureMaskConfig(
            detector="chroma_gmm",
            params={"chroma_min": 0.05, "hue_tol": 0.6,
                    "top_k_p": 85, "morph_close_px": 25},
            fallback_chain=["manual"],
            rationale=("topology=painted_decal -> chroma_gmm with "
                       "top_k_p=85, larger close (E-A3: T3 +0.009 over T1/T2; "
                       "T4's adaptive scaling regressed -0.028 here, NOT used)"),
            confidence="LOW",  # N=1 row
        )

    # carved_relief — raise chroma_min to exclude painted body overlap
    if topology == "carved_relief":
        return FeatureMaskConfig(
            detector="chroma_gmm",
            params={"chroma_min": 0.08, "hue_tol": 0.6,
                    "top_k_p": 80, "morph_close_px": 15},
            fallback_chain=["manual"],
            rationale=("topology=carved_relief -> chroma_gmm with chroma_min "
                       "raised to 0.08 to exclude painted overlap "
                       "(E-A3: NO INDEPENDENT GT ROW — quilted-skull skull-face "
                       "is duplicate of painted-body)"),
            confidence="LOW",
        )

    # cord / dichroic / lampwork — manual (uncovered)
    if topology in ("cord", "dichroic", "lampwork", "manual_other"):
        return FeatureMaskConfig(
            detector="manual",
            params={},
            fallback_chain=[],
            rationale=f"topology={topology} -> manual (E-A3: uncovered stratum, no auto evidence)",
            confidence="LOW",
        )

    # default safe permissive
    return FeatureMaskConfig(
        detector="chroma_gmm",
        params=_chroma_gmm_params(chroma_band),
        fallback_chain=["manual"],
        rationale=f"default chroma_gmm for unknown topology={topology}",
        confidence="LOW",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli():
    import sys
    if len(sys.argv) < 3:
        print("usage: feature_mask_router.py <set_dir> <feature_index>")
        sys.exit(2)
    set_dir = Path(sys.argv[1])
    idx = int(sys.argv[2])
    m = json.loads((set_dir / "manifest.json").read_text())
    feature = m["features"][idx]
    cfg = choose_feature_mask(set_dir, feature, features=m.get("features"))
    print(json.dumps(cfg.to_dict(), indent=2, default=str))


if __name__ == "__main__":
    _cli()
