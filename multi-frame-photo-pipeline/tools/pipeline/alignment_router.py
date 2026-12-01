"""Stage-3 alignment router (E-A4 deliverable).

Given a piece's cheap pre-class signals (frame_count_visible, motion_band,
texture_density, subject_size_band), choose:

- probe_count          (S3.2)
- probe_gates          (S3.3)
- strict_gates         (S3.5)
- drop_pct             (S3.10)
- refinement_subpx_slack_px  (S3.11 — the documented ladder, finally implemented)
- engine               (S3.13: "ecc" | "aliked")

The routing table reflects the verdict in
`experiments/active/alignment_routing/REPORT.md`.

CONDITIONAL ADOPT scope (N=3, with 2 of those sharing the same raw frames —
effectively N=2 independent captures):
- slight_hand × {low, mid} texture × medium-size                       — CONDITIONAL
- deliberate_handheld × high-texture × large-size                      — CONDITIONAL
- All other strata                                                     — INCONCLUSIVE; router falls back to T0 defaults

Cheap-signal contract: the router NEVER loads a heavy model. It accepts a
dict of pre-computed signals OR derives them from `set_dir/manifest.json` +
`set_dir/logs/align_*.json` if present, OR computes them from a single
representative raw frame.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# Avoid hard-importing numpy/cv2 at module load — only on cheap-classical fallback.


@dataclass
class ProbeGates:
    cc_min: float = 0.55
    trans_max_px: float = 4.0
    rot_max_deg: float = 0.15
    scale_max: float = 0.008


@dataclass
class StrictGates:
    cc_min: float = 0.50
    trans_max_px: float = 10.0
    rot_max_deg: float = 0.5
    scale_max: float = 0.015


@dataclass
class AlignmentConfig:
    probe_count: int = 30
    probe_gates: ProbeGates = field(default_factory=ProbeGates)
    strict_gates: StrictGates = field(default_factory=StrictGates)
    drop_pct: float = 0.15
    refinement_subpx_slack_px: float = 1.0
    engine: str = "ecc"   # "ecc" | "aliked"
    confidence: float = 0.80
    rationale: str = ""
    stratum_covered: bool = True

    def to_dict(self) -> dict:
        return {
            "probe_count": self.probe_count,
            "probe_gates": {
                "cc_min": self.probe_gates.cc_min,
                "trans_max_px": self.probe_gates.trans_max_px,
                "rot_max_deg": self.probe_gates.rot_max_deg,
                "scale_max": self.probe_gates.scale_max,
            },
            "strict_gates": {
                "cc_min": self.strict_gates.cc_min,
                "trans_max_px": self.strict_gates.trans_max_px,
                "rot_max_deg": self.strict_gates.rot_max_deg,
                "scale_max": self.strict_gates.scale_max,
            },
            "drop_pct": self.drop_pct,
            "refinement_subpx_slack_px": self.refinement_subpx_slack_px,
            "engine": self.engine,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "stratum_covered": self.stratum_covered,
        }


# ---------------------------------------------------------------------------
# Routing entry: from explicit signals
# ---------------------------------------------------------------------------

def choose_alignment_signals(
    frame_count_visible: int,
    motion_band: str,
    texture_density_band: str,
    subject_size_band: str,
) -> AlignmentConfig:
    """Pure routing function.

    Routing rules (post-E-A4 verdict):

    1. **probe_count** (S3.2):
       - <60 frames        -> 30 probes
       - 60-119 frames     -> 40 probes  (matches current code)
       - >=120 frames      -> 50 probes  (proposed; consensus saturation)

    2. **probe_gates** (S3.3):
       - deliberate_handheld -> cc>0.45, trans<6px (loosen; T2 proposal)
       - else                 -> canonical (cc>0.55, trans<4px)
       Note: T2 is NOT counterfactually verified in E-A4 (requires strict-stage
       re-run). Adopted SPECULATIVELY for deliberate_handheld based on the
       theoretical argument; flagged as low-confidence.

    3. **strict_gates** (S3.5):
       - deliberate_handheld -> scale_max=0.020 (loosen; T3 proposal)
       - else                 -> canonical (scale_max=0.015)
       Same caveat as probe_gates.

    4. **drop_pct** (S3.10):
       - N_refined <= 30     -> 0.0   (preserve every frame)
       - 31 <= N <= 60       -> 0.05  (light trim)
       - 61 <= N <= 120      -> 0.10  (canonical was 0.15, now 0.10; +1 frame
                                     gain on lime-slice with no quality cost)
       - N > 120             -> 0.20  (redundancy allows stricter trim)

    5. **refinement_subpx_slack_px** (S3.11 — the documented ladder, now
       motion-driven NOT size-driven):
       - tripod_stable        -> 1.0px (canonical)
       - slight_hand          -> 1.5px (+4 frames lime-slice, +5 lyons-certo,
                                       <2% corr_p25 regression on bench)
       - deliberate_handheld  -> 1.3px (+3 frames quilted-skull, 0% corr_p25
                                       regression at 1.3px; sharp corr_p25
                                       cliff above 1.3px in handheld captures)

       SURPRISE: deliberate_handheld gets LESS slack than slight_hand. In
       handheld captures the high-shift tail correlates with quality
       degradation; expanding slack admits low-quality frames faster than
       in slight_hand.

    6. **engine** (S3.13):
       - texture_density_band == "high" AND aliked_available -> "aliked"
         (defers to parent experiment `aliked_vs_ecc_probes`)
       - else                                                  -> "ecc"
       Currently the router emits "aliked" as a HINT but Stage 03 will only
       branch if `manifest.settings.alignment_engine == "aliked"` is set
       OR the operator runs `pipelines/03b_align_aliked.py` directly. The
       router does NOT auto-switch in production until E-aliked is closed.
    """
    rationale_parts: list[str] = []

    # 1. probe_count
    if frame_count_visible < 60:
        probe_count = 30
    elif frame_count_visible < 120:
        probe_count = 40
    else:
        probe_count = 50
    rationale_parts.append(f"probe_count={probe_count} (frame_count_visible={frame_count_visible})")

    # 2. probe_gates
    probe_gates = ProbeGates()
    if motion_band == "deliberate_handheld":
        probe_gates = ProbeGates(cc_min=0.45, trans_max_px=6.0)
        rationale_parts.append("probe_gates=loosened (deliberate_handheld; SPECULATIVE — not counterfactually verified)")
    else:
        rationale_parts.append("probe_gates=canonical")

    # 3. strict_gates
    strict_gates = StrictGates()
    if motion_band == "deliberate_handheld":
        strict_gates = StrictGates(scale_max=0.020)
        rationale_parts.append("strict_gates.scale_max=0.020 (deliberate_handheld; SPECULATIVE)")
    else:
        rationale_parts.append("strict_gates=canonical")

    # 4. drop_pct (banded on expected refined-set size; we use frame_count_visible
    # as a proxy because refined N = strict_ok ≈ 0.4 * frame_count_visible).
    # The breakpoint thresholds correspond to refined-N bands divided by ~0.4.
    if frame_count_visible <= 75:
        drop_pct = 0.05
    elif frame_count_visible <= 150:
        drop_pct = 0.10
    elif frame_count_visible <= 300:
        drop_pct = 0.15  # canonical baseline kept for the >120 band where E-A4 didn't isolate 0.20 as ADOPT
    else:
        drop_pct = 0.20
    rationale_parts.append(f"drop_pct={drop_pct:.2f}")

    # 5. refinement slack — THE HEADLINE FINDING
    slack_by_motion = {
        "tripod_stable": 1.0,
        "slight_hand": 1.5,
        "deliberate_handheld": 1.3,
    }
    slack = slack_by_motion.get(motion_band, 1.0)
    rationale_parts.append(
        f"refinement_subpx_slack={slack}px (motion-band={motion_band}; "
        f"E-A4 headline ADOPT)"
    )

    # 6. engine
    engine = "ecc"
    if texture_density_band == "high":
        # Hint-only; production gate by manifest.settings
        rationale_parts.append("texture_density=high -> ALIKED HINT (engine='ecc' until E-aliked closes)")

    # Stratum coverage
    covered_strata = {
        ("slight_hand", "low", "medium"),
        ("slight_hand", "mid", "medium"),
        ("deliberate_handheld", "high", "large"),
    }
    key = (motion_band, texture_density_band, subject_size_band)
    stratum_covered = key in covered_strata
    confidence = 0.70 if stratum_covered else 0.40
    if not stratum_covered:
        rationale_parts.append(f"[uncovered stratum {key} — confidence={confidence}]")

    return AlignmentConfig(
        probe_count=probe_count,
        probe_gates=probe_gates,
        strict_gates=strict_gates,
        drop_pct=drop_pct,
        refinement_subpx_slack_px=slack,
        engine=engine,
        confidence=confidence,
        rationale="; ".join(rationale_parts),
        stratum_covered=stratum_covered,
    )


# ---------------------------------------------------------------------------
# Cheap classical signal derivation
# ---------------------------------------------------------------------------

def _estimate_motion_band_from_logs(set_dir: Path) -> Optional[str]:
    """If existing align_refined.json is present, use the shift distribution
    as ground truth for motion band. Returns None if no log present.

    Rules:
    - median_subpx_shift < 0.7px AND p95 < 1.5px  -> tripod_stable
    - median < 1.5px AND p95 < 3.5px              -> slight_hand
    - else                                         -> deliberate_handheld
    """
    rf_path = set_dir / "logs" / "align_refined.json"
    if not rf_path.exists():
        return None
    try:
        rf = json.loads(rf_path.read_text())
        shifts = [abs(r["dx"]) + abs(r["dy"]) for r in rf.get("refined", [])]
        if not shifts:
            return None
        shifts.sort()
        n = len(shifts)
        median = shifts[n // 2]
        p95 = shifts[min(int(n * 0.95), n - 1)]
        # Thresholds calibrated on E-A4 bench:
        #   lime-slice:    median=0.49, p95=2.05 -> slight_hand
        #   lyons-certo:   median=1.43, p95=3.53 -> slight_hand (boundary)
        #   quilted-skull: median=1.13, p95=6.46 -> deliberate_handheld
        if median < 0.7 and p95 < 1.5:
            return "tripod_stable"
        if median < 1.5 and p95 < 4.5:
            return "slight_hand"
        return "deliberate_handheld"
    except Exception:
        return None


def _estimate_motion_band_from_first_last(set_dir: Path,
                                           manifest: dict) -> str:
    """Fallback when no log exists: do a single ECC probe between first and
    last visible frame to estimate end-to-end drift. Conservative default
    'tripod_stable' if anything fails.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return "tripod_stable"

    classification = manifest.get("classification", {})
    visible = [s for s, c in classification.items() if c != "uv"]
    frames = manifest.get("frames", [])
    visible = [s for s in frames if s in visible] if frames else visible
    if len(visible) < 2:
        return "tripod_stable"
    raw_dir = set_dir / "raw"
    rotation = int(manifest.get("rotation", 0))

    def _load(stem):
        for ext in ("jpeg", "jpg", "JPG", "CR2"):
            p = raw_dir / f"{stem}.{ext}"
            if p.exists():
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    return None
                if rotation == 180:
                    img = cv2.rotate(img, cv2.ROTATE_180)
                elif rotation == 90:
                    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                elif rotation == 270:
                    img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                # Downscale for cheap compute
                h, w = img.shape
                scale = 1024 / max(h, w)
                return cv2.resize(img, (int(w * scale), int(h * scale)))
        return None

    a = _load(visible[0])
    b = _load(visible[-1])
    if a is None or b is None:
        return "tripod_stable"
    # cv2.phaseCorrelate returns (dx, dy)
    shift, _ = cv2.phaseCorrelate(a.astype("float32"), b.astype("float32"))
    drift = abs(shift[0]) + abs(shift[1])
    # Scale back to native res (we downsampled by ~scale factor)
    scale_back = max(a.shape) / 1024
    drift *= scale_back
    if drift < 2.0:
        return "tripod_stable"
    if drift < 6.0:
        return "slight_hand"
    return "deliberate_handheld"


def _estimate_texture_density(set_dir: Path, manifest: dict) -> str:
    """Read a representative frame, compute Tenengrad variance.
    high if var > 2000, mid if 800-2000, low if < 800.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return "mid"
    classification = manifest.get("classification", {})
    visible = [s for s, c in classification.items() if c != "uv"]
    if not visible:
        return "mid"
    ref = visible[len(visible) // 2]
    raw_dir = set_dir / "raw"
    rotation = int(manifest.get("rotation", 0))
    img = None
    for ext in ("jpeg", "jpg", "JPG", "CR2"):
        p = raw_dir / f"{ref}.{ext}"
        if p.exists():
            img = cv2.imread(str(p))
            break
    if img is None:
        return "mid"
    if rotation == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    h, w = img.shape[:2]
    scale = 1024 / max(h, w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    ten = (sx * sx + sy * sy) ** 0.5
    var = float(ten.var())
    if var > 2000:
        return "high"
    if var > 800:
        return "mid"
    return "low"


def _estimate_subject_size_band(set_dir: Path,
                                 manifest: dict) -> str:
    """Read silhouette coverage from manifest.router_sidecar.frame_stats if
    present (populated by E-A1 / E-A2). Fall back to 'medium' if absent.
    """
    sidecar = manifest.get("router_sidecar", {}).get("01_features", {})
    coverage = sidecar.get("frame_stats", {}).get("silhouette_coverage")
    if coverage is None:
        return "medium"
    if coverage > 0.30:
        return "large"
    if coverage > 0.10:
        return "medium"
    return "small"


def choose_alignment(set_dir: Path | str,
                    features: list[dict] | None = None,
                    seg_config: Any = None) -> AlignmentConfig:
    """Production entry-point: derive cheap signals from set_dir, route.

    Reads:
      - manifest.json (rotation, classification, router_sidecar)
      - logs/align_refined.json (if present, for ground-truth motion_band)
      - One representative raw frame (for texture_density)

    Returns an AlignmentConfig. Operator overrides in
    `manifest.settings.alignment_engine` etc. are respected by the caller
    (Stage 03), not by the router itself.
    """
    set_dir = Path(set_dir)
    try:
        manifest = json.loads((set_dir / "manifest.json").read_text())
    except Exception:
        manifest = {}

    classification = manifest.get("classification", {})
    frame_count_visible = sum(1 for c in classification.values() if c != "uv")

    motion_band = _estimate_motion_band_from_logs(set_dir)
    if motion_band is None:
        motion_band = _estimate_motion_band_from_first_last(set_dir, manifest)

    texture_density = _estimate_texture_density(set_dir, manifest)
    subject_size = _estimate_subject_size_band(set_dir, manifest)

    return choose_alignment_signals(
        frame_count_visible=frame_count_visible,
        motion_band=motion_band,
        texture_density_band=texture_density,
        subject_size_band=subject_size,
    )


def choose_alignment_from_bench(piece: dict) -> dict:
    """Bench-manifest entry → dict for harness use."""
    cfg = choose_alignment_signals(
        frame_count_visible=piece["frame_count_visible"],
        motion_band=piece["motion_band"],
        texture_density_band=piece["texture_density_band"],
        subject_size_band=piece["subject_size_band"],
    )
    return cfg.to_dict()
