#!/usr/bin/env python3
"""Stage 06.5: ghost-check — detect doubled thin-line edges in feature layers.

Background:
  When a per-feature Mertens fusion includes frames that are sub-pixel
  misaligned, thin dark structural lines (carving, painted strokes, opal
  edges) get rendered as a doubled / ghosted edge. Globally this also
  manifests as elevated Laplacian energy in regions where the base has
  thin dark lines.

Heuristic:
  * On the BR9 base, build a "thin-line" mask: high-pass Laplacian energy
    where local mean luma deviates from median by >= 20 (either dark or
    bright) within the silhouette. Dark catches carved dividers / stitches;
    bright catches painted pith / kanji strokes / sandblasted highlights.
    Both have the same sub-pixel-drift Mertens-doubling failure mode.
  * For each feature layer L, compute Laplacian energy in those same
    pixels. If layer energy / base energy > GHOST_RATIO (default 1.6),
    the layer has materially more edge energy on the base's thin lines
    → flag as ghosting.

Output: logs/ghost_check.json with per-layer {energy_ratio, decision,
reason}. Stage stores its decisions in manifest['stages']['06_5_ghost_check']
but does NOT modify layer files. 07_merge_layers reads this file to decide
which feature layers to include.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import tifffile

try:
    from tools.shared.logging import open_stage_log
    from tools.shared.manifest import load_manifest, record_stage, save_manifest
except Exception:

    def load_manifest(set_dir):
        return json.loads((Path(set_dir) / "manifest.json").read_text())

    def save_manifest(set_dir, m):
        (Path(set_dir) / "manifest.json").write_text(json.dumps(m, indent=2, default=str))

    def record_stage(m, s, outputs, notes=""):
        m.setdefault("stages", {})[s] = {
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "outputs": [str(o) for o in outputs],
            "notes": notes,
        }

    def open_stage_log(set_dir, stage):
        d = Path(set_dir) / "logs"
        d.mkdir(parents=True, exist_ok=True)
        return open(d / f"{stage}.log", "w")


GHOST_RATIO = 1.6


def _thin_line_mask(base_bgr, sil_bool):
    g = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    lap_blur = cv2.GaussianBlur(lap, (0, 0), sigmaX=2.0)
    # Thin-line areas: both dark (carving / stitch) and bright (painted
    # pith dividers / kanji strokes / sandblasted highlights). Both have the
    # same Mertens sub-pixel-doubling failure mode — inverted polarity, same
    # geometry. Limited to >= 20 luma offset from median to suppress noise.
    med = float(np.median(g[sil_bool]))
    dark = (g < med - 20) & sil_bool
    bright = (g > med + 20) & sil_bool
    thin_region = dark | bright
    if not thin_region.any():
        return None, None
    thr = float(np.percentile(lap_blur[thin_region], 90))
    line_mask = (lap_blur > thr) & thin_region
    return line_mask, lap_blur


def _layer_energy(layer_bgr, line_mask):
    g = cv2.cvtColor(layer_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    lap_blur = cv2.GaussianBlur(lap, (0, 0), sigmaX=2.0)
    return float(lap_blur[line_mask].mean())


def _check_feature(set_dir, feature_name, base_bgr, base_energy, line_mask, log):
    layer_p = set_dir / "intermediates" / f"layer_{feature_name}_2x.tif"
    if not layer_p.exists():
        return {"feature": feature_name, "decision": "skip", "reason": "layer file missing"}
    layer_bgr = cv2.cvtColor(tifffile.imread(layer_p), cv2.COLOR_RGB2BGR)
    layer_energy = _layer_energy(layer_bgr, line_mask)
    ratio = layer_energy / max(base_energy, 1e-6)
    decision = "drop" if ratio > GHOST_RATIO else "keep"
    log.write(
        f"  {feature_name}: base_e={base_energy:.3f} layer_e={layer_energy:.3f} "
        f"ratio={ratio:.3f} -> {decision}\n"
    )
    return {
        "feature": feature_name,
        "base_energy": base_energy,
        "layer_energy": layer_energy,
        "energy_ratio": ratio,
        "threshold": GHOST_RATIO,
        "decision": decision,
        "reason": "thin-line energy doubled" if decision == "drop" else "within bound",
    }


def main(set_dir, force=False):
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "06_5_ghost_check")
    try:
        manifest = load_manifest(set_dir)
        if not force and manifest.get("stages", {}).get("06_5_ghost_check"):
            log.write("06_5_ghost_check already completed\n")
            print("06_5_ghost_check already completed; pass --force to re-run", file=sys.stderr)
            return 0

        interm = set_dir / "intermediates"
        masks_dir = set_dir / "masks"
        base_p = interm / "BR9_base_2x.tif"
        if not base_p.exists():
            raise FileNotFoundError(f"{base_p} missing — run 05_base_composite first")
        base_bgr = cv2.cvtColor(tifffile.imread(base_p), cv2.COLOR_RGB2BGR)
        sil_full = cv2.imread(str(masks_dir / "silhouette_2x.png"), cv2.IMREAD_GRAYSCALE)
        sil_bool = sil_full > 127

        line_mask, _lap = _thin_line_mask(base_bgr, sil_bool)
        if line_mask is None:
            log.write("  no thin-line region in base — every layer auto-keep\n")
            decisions = [
                {"feature": f["name"], "decision": "keep", "reason": "no thin-line region"}
                for f in manifest.get("features", [])
            ]
        else:
            base_energy = _layer_energy(base_bgr, line_mask)
            log.write(
                f"  thin-line coverage: {line_mask.mean() * 100:.3f}% base_energy={base_energy:.3f}\n"
            )
            decisions = []
            for f in manifest.get("features", []):
                decisions.append(
                    _check_feature(set_dir, f["name"], base_bgr, base_energy, line_mask, log)
                )

        out_p = set_dir / "logs" / "ghost_check.json"
        out_p.write_text(
            json.dumps(
                {"ratio_threshold": GHOST_RATIO, "decisions": decisions}, indent=2, default=float
            )
        )

        n_drop = sum(1 for d in decisions if d["decision"] == "drop")
        record_stage(
            manifest,
            "06_5_ghost_check",
            outputs=[str(out_p)],
            notes=f"{n_drop}/{len(decisions)} flagged for drop",
        )
        save_manifest(set_dir, manifest)
        print(f"OK 06_5_ghost_check: {len(decisions)} layers, {n_drop} flagged drop")
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 06_5_ghost_check: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force))
