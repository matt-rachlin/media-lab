#!/usr/bin/env python3
"""Stage 03.5: drift-check — conditional union silhouette + per-frame bg inpaint.

Triggers ONLY when stage 03 reports drift signals:
  - median sub-pixel shift > 1.5 px, OR
  - refined-kept count < 30.

When triggered, runs the legacy 55_union_silhouette.py + 56_clean_warped.py
flow to recover edge fidelity:

  * Union silhouette: warp each kept frame's RMBG mask by its (translation-only)
    strict-alignment matrix and take pixel-wise max. Dilate + feather. Written
    to ``masks/silhouette_union.png`` and used as the operational silhouette
    for downstream stages when drift is detected.
  * Per-frame background inpaint: for each kept warped frame, the per-frame
    alpha is warped the same way; any pixel that lies inside the union but is
    background in that particular frame is inpainted with TELEA so it
    contributes neutrally to fusion.

If no drift signals fire, this is a no-op (it still writes a decision log).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import tifffile

try:
    from tools.shared.manifest import load_manifest, save_manifest, record_stage
    from tools.shared.logging import open_stage_log
except Exception:
    def load_manifest(set_dir): return json.loads((Path(set_dir) / "manifest.json").read_text())
    def save_manifest(set_dir, m): (Path(set_dir) / "manifest.json").write_text(json.dumps(m, indent=2, default=str))
    def record_stage(m, s, outputs, notes=""):
        m.setdefault("stages", {})[s] = {"completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                          "outputs": [str(o) for o in outputs], "notes": notes}
    def open_stage_log(set_dir, stage):
        d = Path(set_dir) / "logs"; d.mkdir(parents=True, exist_ok=True)
        return open(d / f"{stage}.log", "w")


DRIFT_SHIFT = 1.5    # px median sub-pixel shift
DRIFT_KEPT = 30      # kept frame count


def _build_union(set_dir: Path, kept: list, ref_name: str, log) -> Path:
    masks_dir = set_dir / "masks"
    alpha_dir = set_dir / "bgremoved_each" / "_alpha_only"
    align_strict = json.loads((set_dir / "logs" / "align_strict.json").read_text())

    sil_ref = cv2.imread(str(masks_dir / "silhouette.png"), cv2.IMREAD_GRAYSCALE)
    H, W = sil_ref.shape

    warp_by_name = {}
    for r in align_strict["results"]:
        if r.get("ok") and "metrics" in r:
            m = r["metrics"]
            warp_by_name[r["name"]] = np.array(
                [[1.0, 0.0, m["dx"]], [0.0, 1.0, m["dy"]]], dtype=np.float32)

    union = np.zeros((H, W), dtype=np.uint8)
    ref_mask = cv2.imread(str(alpha_dir / f"{ref_name}.png"), cv2.IMREAD_GRAYSCALE)
    if ref_mask is not None:
        union = np.maximum(union, ref_mask)
    n = 1 if ref_mask is not None else 0
    for name in kept:
        if name == ref_name:
            continue
        mp = alpha_dir / f"{name}.png"
        if not mp.exists():
            continue
        m_img = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m_img is None:
            continue
        if name in warp_by_name:
            mw = cv2.warpAffine(m_img, warp_by_name[name], (W, H),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        else:
            mw = m_img
        union = np.maximum(union, mw)
        n += 1
    log.write(f"  union'd {n} per-frame RMBG masks\n")

    bin_u = (union > 100).astype(np.uint8) * 255
    n_lbl, lbl, st, _ = cv2.connectedComponentsWithStats((bin_u > 0).astype(np.uint8), connectivity=8)
    if n_lbl > 1:
        biggest = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
        sil = (lbl == biggest).astype(np.uint8) * 255
    else:
        sil = bin_u
    contours, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(sil)
    cv2.drawContours(filled, contours, -1, 255, -1)
    filled = cv2.dilate(filled, np.ones((9, 9), np.uint8))
    sil_soft = cv2.GaussianBlur(filled.astype(np.float32), (0, 0), sigmaX=2.5)
    sil_soft = np.clip(sil_soft, 0, 255).astype(np.uint8)

    out_p = masks_dir / "silhouette_union.png"
    cv2.imwrite(str(out_p), sil_soft)
    log.write(f"  union silhouette coverage={(sil_soft > 127).mean()*100:.3f}%\n")
    return out_p


def _clean_warped(set_dir: Path, kept: list, log) -> int:
    warped = set_dir / "warped_refined" / "visible"
    alpha_dir = set_dir / "bgremoved_each" / "_alpha_only"
    backup = set_dir / "warped_refined" / "visible_original"
    backup.mkdir(parents=True, exist_ok=True)

    sil = cv2.imread(str(set_dir / "masks" / "silhouette_union.png"), cv2.IMREAD_GRAYSCALE)
    H, W = sil.shape
    sil_bool = sil > 100

    align_strict = json.loads((set_dir / "logs" / "align_strict.json").read_text())
    warp_by_name = {}
    for r in align_strict["results"]:
        if r.get("ok") and "metrics" in r:
            m = r["metrics"]
            warp_by_name[r["name"]] = np.array(
                [[1.0, 0.0, m["dx"]], [0.0, 1.0, m["dy"]]], dtype=np.float32)

    n_done = 0
    for name in kept:
        src = warped / f"{name}.tif"
        bak = backup / f"{name}.tif"
        alpha_p = alpha_dir / f"{name}.png"
        if not src.exists() or not alpha_p.exists():
            continue
        if not bak.exists():
            shutil.copy(src, bak)
        bgr = cv2.cvtColor(tifffile.imread(src), cv2.COLOR_RGB2BGR)
        alpha = cv2.imread(str(alpha_p), cv2.IMREAD_GRAYSCALE)
        if alpha is None:
            continue
        if name in warp_by_name:
            aw = cv2.warpAffine(alpha, warp_by_name[name], (W, H),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        else:
            aw = alpha
        frame_bg = aw < 100
        inpaint_mask = (sil_bool & frame_bg).astype(np.uint8) * 255
        if inpaint_mask.sum() > 0:
            bgr_clean = cv2.inpaint(bgr, inpaint_mask, 7, cv2.INPAINT_TELEA)
        else:
            bgr_clean = bgr
        tifffile.imwrite(src, cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2RGB),
                         photometric="rgb", compression="zlib")
        n_done += 1
        if n_done % 5 == 0:
            log.write(f"    cleaned {n_done}/{len(kept)}\n")
        del bgr, alpha, aw, bgr_clean
    return n_done


def main(set_dir, force=False):
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "03_5_drift_check")
    try:
        manifest = load_manifest(set_dir)
        if not force and manifest.get("stages", {}).get("03_5_drift_check"):
            log.write("03_5_drift_check already completed\n")
            print("03_5_drift_check already completed; pass --force to re-run", file=sys.stderr)
            return 0

        refined = json.loads((set_dir / "logs" / "align_refined.json").read_text())
        kept = refined.get("kept", [])
        median_shift = float(refined.get("median_subpx_shift", 0.0))
        n_kept = len(kept)

        triggered = (median_shift > DRIFT_SHIFT) or (n_kept < DRIFT_KEPT)
        decision = {
            "triggered": bool(triggered),
            "median_subpx_shift": median_shift,
            "kept_count": n_kept,
            "thresholds": {"shift_px": DRIFT_SHIFT, "min_kept": DRIFT_KEPT},
        }
        log.write(f"  median_shift={median_shift:.3f}px  kept={n_kept}  triggered={triggered}\n")

        outputs = []
        if triggered:
            strict = json.loads((set_dir / "logs" / "align_strict.json").read_text())
            ref_name = strict["reference"]
            union_p = _build_union(set_dir, kept, ref_name, log)
            outputs.append(str(union_p))
            n_cleaned = _clean_warped(set_dir, kept, log)
            decision["n_cleaned"] = n_cleaned
            log.write(f"  cleaned {n_cleaned} warped frames\n")
            # Switch the operational silhouette to the union one.
            manifest["operational_silhouette"] = "silhouette_union.png"
        else:
            manifest["operational_silhouette"] = "silhouette.png"
            log.write("  no drift signals — no-op\n")

        (set_dir / "logs" / "drift_decision.json").write_text(
            json.dumps(decision, indent=2, default=float)
        )
        outputs.append(str(set_dir / "logs" / "drift_decision.json"))
        record_stage(manifest, "03_5_drift_check", outputs=outputs,
                     notes=f"triggered={triggered} shift={median_shift:.3f} kept={n_kept}")
        save_manifest(set_dir, manifest)
        print(f"OK 03_5_drift_check: triggered={triggered}")
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 03_5_drift_check: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force))
