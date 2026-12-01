"""Stage-2 segmentation router (E-A2 deliverable).

Given a piece's cheap pre-class signals (translucency_band, thin_feature_present,
subject_size_band, motion_band), choose:

- segmentation model ("RMBG-2.0" | "BiRefNet-matting" | "BEN2")
- inference resolution (1024 | 2048 | "native")
- silhouette source ("base_frame" | "union" | "medoid")
- dilate kernel (px)
- feather sigma (1x)

The routing table is the OUTPUT of E-A2; numbers in this module reflect the
verdict in `experiments/active/segmentation_routing/REPORT.md` (see
`decision.md` for the binding adoption status).

Cheap-signals contract: the router NEVER loads a heavy model. It accepts a
bench-style dict or computes signals from a set_dir using
`tools.pipeline.feature_router` + a small set of classical primitives.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class SegmentationConfig:
    model: str           # "RMBG-2.0" | "BiRefNet-matting" | "BEN2"
    resolution: int | str  # 1024 | 2048 | "native"
    silhouette_source: str  # "base_frame" | "union" | "medoid"
    dilate_kernel: int
    feather_sigma: float
    confidence: float
    rationale: str

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "resolution": self.resolution,
            "silhouette_source": self.silhouette_source,
            "dilate_kernel": self.dilate_kernel,
            "feather_sigma": self.feather_sigma,
            "confidence": self.confidence,
            "rationale": self.rationale,
        }


def choose_segmentation_from_bench(piece: dict) -> dict:
    """Route from a bench-manifest entry. Returns dict for harness use."""
    cfg = choose_segmentation_signals(
        translucency_band=piece["translucency_band"],
        thin_feature_present=piece.get("thin_feature_present", False),
        subject_size_band=piece.get("subject_size_band", "large"),
        motion_band=piece.get("motion_band", "tripod_stable"),
    )
    return cfg.to_dict()


def choose_segmentation_signals(
    translucency_band: str,
    thin_feature_present: bool,
    subject_size_band: str,
    motion_band: str,
) -> SegmentationConfig:
    """Conditional routing per E-A2 verdict.

    Routing rules (post-experiment; populated from results table):

    1. Translucency drives the MODEL choice.
       - strong_translucent  -> BiRefNet-matting (continuous-alpha refiner)
       - partial             -> RMBG-2.0 (already good; cost penalty avoids
                                 switching when no measurable win)
       - opaque              -> RMBG-2.0 (no benefit from refinement)

    2. Thin-feature presence drives RESOLUTION when the model is RMBG-2.0.
       - true  -> 2048 (recover cord/bail wire precision)
       - false -> 1024 (default; faster)
       (BiRefNet-matting runs at its native 1024; bumping it would require
       BiRefNet_HR-matting which is not currently cached.)

    3. Motion band drives the SILHOUETTE SOURCE.
       - tripod_stable           -> base_frame  (identity warp, no BORDER_REFLECT loss)
       - slight_hand             -> base_frame  (still preferred unless drift gate trips)
       - deliberate_handheld     -> union        (drift-rescue path; Stage 3.5 already canonical)

    4. Subject_size_band is descriptive only; small subjects don't gain from
       2048 unless they ALSO have thin features (uncovered cell in bench).

    All branches keep the documented post-processing constants:
      dilate_kernel = 9
      feather_sigma = 2.0 (at 1x; Stage 02 promotes to σ=4 at 2x downstream)

    The router is conservative: it never recommends a model+resolution
    combination that isn't validated in the bench unless both axes
    independently validated (RMBG@2048 yes, BiRefNet@1024 yes, but BiRefNet@2048
    NOT — falls back to BiRefNet@1024).
    """
    rationale_parts = []

    # Model selection — POST-EXPERIMENT ROUTING (E-A2 verdict):
    # The cached BiRefNet-matting variant REGRESSES on every bench piece
    # vs RMBG-2.0 (edge SAD +0.3% to +14.5%, thin retention -1% to -13.7%).
    # Until BiRefNet_HR-matting is cached and tested, BiRefNet is NOT routed
    # to. RMBG-2.0 wins universally; the only knob worth conditioning is
    # resolution (1024 vs 2048).
    #
    # Resolution rule:
    #   - thin_feature_present=True  -> 2048 (recovers cord/bail wire;
    #                                   measured +2.3% thin retention on lyons-certo)
    #   - thin_feature_present=False -> 1024 (default; faster, no measurable
    #                                   benefit at 2048 on opaque+no-thin)
    #
    # Quilted-skull (opaque, no thin) DID improve thin retention at 2048
    # (+3.9%), suggesting RMBG @ 2048 is also better at preserving boundary
    # detail on textured/carved opaque surfaces. The conservative call: keep
    # 1024 as default for opaque-no-thin to honor cost penalty; flag this
    # as a CONDITIONAL recommendation in the report (uncovered stratum).
    model = "RMBG-2.0"
    if thin_feature_present:
        resolution: int | str = 2048
        rationale_parts.append(
            f"thin_feature=True -> RMBG@2048 (measured +2.3% thin retention)"
        )
    else:
        resolution = 1024
        rationale_parts.append(
            f"thin_feature=False -> RMBG@1024 (no measurable 2048 win on this stratum)"
        )
    rationale_parts.append(f"translucency={translucency_band} (BiRefNet-matting REJECTED: -14.5% sad on translucent)")

    # Silhouette source from motion
    if motion_band == "deliberate_handheld":
        silhouette_source = "union"
    else:
        silhouette_source = "base_frame"
    rationale_parts.append(f"motion={motion_band} -> {silhouette_source}")

    # Confidence: lower when we route into an uncovered bench cell
    confidence = 0.80
    if thin_feature_present and subject_size_band == "small":
        confidence = 0.50
        rationale_parts.append("[uncovered cell: thin+small]")
    if translucency_band == "opaque" and thin_feature_present:
        confidence = 0.50
        rationale_parts.append("[uncovered cell: opaque+thin]")

    return SegmentationConfig(
        model=model,
        resolution=resolution,
        silhouette_source=silhouette_source,
        dilate_kernel=9,
        feather_sigma=2.0,
        confidence=confidence,
        rationale="; ".join(rationale_parts),
    )


# ---------------------------------------------------------------------------
# Cheap-signal derivation from a set_dir (production entry point)
# ---------------------------------------------------------------------------

def _detect_thin_feature(features: list[dict] | None,
                         subject_type: str) -> bool:
    """Heuristic: True if the feature list contains cord / hair / chain /
    bail_bead, or if subject_type is dichroic_pendant (dichroic edges count
    as thin features per SH_segmentation).
    """
    if subject_type == "dichroic_pendant":
        return True
    if not features:
        return False
    THIN_NAMES = {"cord", "hair", "chain", "bail", "bail_bead",
                  "bail_wire", "thin_wire"}
    for f in features:
        name = (f.get("name") or "").lower()
        if any(t in name for t in THIN_NAMES):
            return True
    return False


def _estimate_translucency(set_dir: Path) -> str:
    """Heuristic translucency band from classification_counts + cheap raw stats.

    - If any dark_bg frame mean luma is very high (>180), the subject is
      strongly translucent.
    - If chroma_p95 inside the silhouette region is high but mean luma is
      low, treat as partial.
    - Default opaque.

    For the V1 router we use the simpler classifier from E-A1 outputs when
    available; this is a fallback.
    """
    try:
        import json
        manifest = json.loads((set_dir / "manifest.json").read_text())
    except Exception:
        return "partial"
    sidecar = manifest.get("router_sidecar", {}).get("01_features", {})
    inferred = sidecar.get("inferred_topology", "")
    if inferred in ("simple_monochrome", "painted_only_reduced"):
        return "strong_translucent"
    if inferred.startswith("dichroic"):
        return "strong_translucent"
    if inferred == "skull_default" or "skull" in inferred:
        return "opaque"
    if "painted_multi" in inferred or "voodoo" in inferred:
        return "partial"
    return "partial"


def _estimate_motion_band(set_dir: Path) -> str:
    """Read alignment-log retained-count + median drift if available.

    Currently we don't introspect logs deeply; default to tripod_stable.
    Production: parse `logs/03_align.log` for retained_count + median_shift.
    """
    align_log = set_dir / "logs" / "03_align.log"
    if not align_log.exists():
        return "tripod_stable"
    text = align_log.read_text(errors="ignore")
    # Look for documented drift-gate trigger
    if "drift gate triggered" in text.lower():
        return "deliberate_handheld"
    return "tripod_stable"


def choose_segmentation(set_dir: Path | str,
                         features: Optional[list[dict]] = None) -> SegmentationConfig:
    """Production entry-point: derive cheap signals from set_dir, route.

    Reads:
      - manifest.json (rotation, classification_counts, router_sidecar)
      - logs/03_align.log (if present, for motion band)
      - features parameter or manifest.features

    Returns a SegmentationConfig. Operator overrides in
    manifest.settings.silhouette_source / manifest.settings.segmentation_model
    are respected by the caller (Stage 02), not by the router itself.
    """
    set_dir = Path(set_dir)
    import json
    manifest = {}
    try:
        manifest = json.loads((set_dir / "manifest.json").read_text())
    except Exception:
        pass
    if features is None:
        features = manifest.get("features", [])

    sidecar = manifest.get("router_sidecar", {}).get("01_features", {})
    subject_type = sidecar.get("subject_type", "other")

    translucency = _estimate_translucency(set_dir)
    thin = _detect_thin_feature(features, subject_type)

    # Subject size: from sidecar.frame_stats.silhouette_coverage if available
    coverage = sidecar.get("frame_stats", {}).get("silhouette_coverage", 0.2)
    size_band = "large" if coverage > 0.10 else "small"

    motion = _estimate_motion_band(set_dir)

    return choose_segmentation_signals(
        translucency_band=translucency,
        thin_feature_present=thin,
        subject_size_band=size_band,
        motion_band=motion,
    )
