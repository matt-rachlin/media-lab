#!/usr/bin/env python3
"""Stage 03b (CANDIDATE): ALIKED+LightGlue reference selection + ECC seeding.

Alternative to ``03_align.py``. Replaces the ~30-40 ECC probe loop in the
reference-selection step with a single ALIKED+LightGlue match pass and
seeds the per-frame ECC alignment with an affine from the keypoint matches
instead of identity.

ALIKED+LightGlue won the IMC 2024 transparent-object track — relevant
because glass pendants have minimal SIFT-detectable features and the
existing ECC probe loop is what makes Stage 3 ~10 minutes per piece.

STATUS: EXPERIMENTAL CANDIDATE. Will fall back to ``03_align.py`` behavior
if kornia/torch/lightglue are not installed.

Inputs (same as 03_align.py):
  raw/                          Raw frames (rotated via manifest['rotation']).
  bgremoved_each/_alpha_only/<stem>.png  Per-frame RMBG alpha.
  masks/silhouette.png          Consensus silhouette from 02_bgremove.
  manifest.json                 frames + classification (UV is excluded).

Outputs:
  warped_strict/visible/<stem>.tif      ECC-affine aligned (with kp seed).
  warped_refined/visible/<stem>.tif     Phase-corr refined (identical to 03).
  logs/align_strict.json                ref + per-frame; adds 'seed_M_kp'.
  logs/align_refined.json               Same as 03_align.py.
  logs/aliked_match_<ref>.json          Per-frame match counts (debug).

Dependencies:
  pip install kornia kornia-rs torch

CLI matches 03_align.py:
  python 03b_align_aliked.py --set-dir <PATH> [--force]
"""
from __future__ import annotations

import argparse
import gc
import json
import random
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
    from tools.shared.aliked_lightglue import (
        available as aliked_available,
        match_pairs,
        vote_reference,
    )
except Exception:
    def load_manifest(set_dir): return json.loads((Path(set_dir) / "manifest.json").read_text())
    def save_manifest(set_dir, m): (Path(set_dir) / "manifest.json").write_text(json.dumps(m, indent=2, default=str))
    def record_stage(m, s, outputs, notes=""):
        m.setdefault("stages", {})[s] = {"completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                          "outputs": [str(o) for o in outputs], "notes": notes}
    def open_stage_log(set_dir, stage):
        d = Path(set_dir) / "logs"; d.mkdir(parents=True, exist_ok=True)
        return open(d / f"{stage}.log", "w")
    # Force fallback to ECC-only path.
    def aliked_available(): return False
    def match_pairs(*a, **kw): raise ImportError
    def vote_reference(*a, **kw): raise ImportError


RAW_EXTS = (".jpeg", ".jpg", ".tif", ".tiff", ".png")


def _read_raw_rotated(p, rotation):
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    if rotation == 180:
        bgr = cv2.rotate(bgr, cv2.ROTATE_180)
    elif rotation == 90:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    elif rotation == 270:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def _find_raw(raw_dir, stem):
    for ext in RAW_EXTS:
        p = raw_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _comp_gray(bgr, a):
    bg = np.full_like(bgr, 110)
    c = bgr.astype(np.float32) * a[..., None] + bg.astype(np.float32) * (1 - a[..., None])
    return cv2.cvtColor(np.clip(c, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)


def _down(img, target=1024):
    h, w = img.shape[:2]
    s = target / max(h, w)
    if s < 1.0:
        return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s
    return img.copy(), 1.0


def _ecc_with_seed(ref_g, cand_g, seed_M=None):
    """ECC translation->affine with optional seed warp.

    seed_M : 2x3 affine seed; if None, uses identity.
    """
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    if seed_M is None:
        seed_M = np.eye(2, 3, dtype=np.float32)
    else:
        seed_M = seed_M.astype(np.float32)
    try:
        _, w0 = cv2.findTransformECC(ref_g, cand_g, seed_M,
                                     cv2.MOTION_AFFINE, crit, None, 5)
    except cv2.error:
        return None
    a_, b_ = float(w0[0, 0]), float(w0[0, 1])
    return {"cc": 0.0, "dx": float(w0[0, 2]), "dy": float(w0[1, 2]),
            "rot_deg": float(np.degrees(np.arctan2(b_, a_))),
            "scale": float(np.sqrt(a_ * a_ + b_ * b_)),
            "warp": w0}


def _aliked_strict_align(set_dir, manifest, log):
    """Strict alignment using ALIKED+LightGlue for ref selection + ECC seed."""
    raw_dir = set_dir / "raw"
    alpha_dir = set_dir / "bgremoved_each" / "_alpha_only"
    out_dir = set_dir / "warped_strict" / "visible"
    out_dir.mkdir(parents=True, exist_ok=True)

    rotation = int(manifest.get("rotation", 0))
    classification = manifest.get("classification", {})
    stems = [s for s in manifest.get("frames", [])
             if classification.get(s, "mid_bg") != "uv"]
    log.write(f"  visible frames (UV excluded): {len(stems)}\n")

    def load_ba(stem):
        raw = _find_raw(raw_dir, stem)
        if raw is None:
            return None, None
        bgr = _read_raw_rotated(raw, rotation)
        if bgr is None:
            return None, None
        a_p = alpha_dir / f"{stem}.png"
        if not a_p.exists():
            return None, None
        a = cv2.imread(str(a_p), cv2.IMREAD_GRAYSCALE)
        if a is None:
            return None, None
        if a.shape != bgr.shape[:2]:
            a = cv2.resize(a, (bgr.shape[1], bgr.shape[0]), cv2.INTER_LINEAR)
        return bgr, a.astype(np.float32) / 255.0

    # Sharpness ranking — same as 03_align.py.
    sharps = []
    for s in stems:
        bgr, a = load_ba(s)
        if bgr is None:
            continue
        g = _comp_gray(bgr, a)
        sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        sharps.append((s, float(np.sqrt(sx * sx + sy * sy).mean())))
        del bgr, a, g, sx, sy
    if not sharps:
        raise RuntimeError("no visible frames")
    sharps.sort(key=lambda kv: -kv[1])
    log.write(f"  top-5 sharpest: {[s for s, _ in sharps[:5]]}\n")

    # ALIKED reference vote: instead of 30-40 ECC probes per candidate,
    # we match a single ALIKED+LightGlue pass per (candidate, probe) pair.
    n_visible = len(sharps)
    n_probes = 30 if n_visible < 60 else 40
    top20 = [s for s, _ in sharps[:min(20, n_visible)]]
    probe_pool = [s for s, _ in sharps[20:]] or [s for s, _ in sharps[:n_probes]]
    random.seed(42)
    probe_set = random.sample(probe_pool, min(n_probes, len(probe_pool)))

    # Load grayscale (downsampled) for matching — speed.
    candidate_imgs = {}
    for s in top20:
        bgr, a = load_ba(s)
        if bgr is None:
            continue
        g = _comp_gray(bgr, a)
        gd, _ = _down(g, 1024)
        candidate_imgs[s] = cv2.cvtColor(gd, cv2.COLOR_GRAY2BGR)

    probe_imgs = {}
    for s in probe_set:
        bgr, a = load_ba(s)
        if bgr is None:
            continue
        g = _comp_gray(bgr, a)
        gd, _ = _down(g, 1024)
        probe_imgs[s] = cv2.cvtColor(gd, cv2.COLOR_GRAY2BGR)

    images = {**candidate_imgs, **probe_imgs}
    log.write(f"  ALIKED ref-vote: {len(candidate_imgs)} cand x {len(probe_imgs)} probes\n")
    best_ref, scores = vote_reference(
        images,
        candidate_names=list(candidate_imgs.keys()),
        probe_names=list(probe_imgs.keys()),
        min_inliers=30,
    )
    log.write(f"  reference: {best_ref} (scores={scores})\n")

    # Now align everything to the reference using ALIKED-seeded ECC.
    ref_bgr, ref_a = load_ba(best_ref)
    ref_g = _comp_gray(ref_bgr, ref_a)
    H, W = ref_g.shape
    ref_down, sf = _down(ref_g, 1024)
    scale_back = 1.0 / sf

    results = []
    ok_count = 0
    for s in stems:
        bgr, a = load_ba(s)
        if bgr is None:
            results.append({"name": s, "ok": False, "reason": "load"})
            continue
        cg = _comp_gray(bgr, a)
        cd, _ = _down(cg, 1024)

        # ALIKED affine seed (downsampled coords; ECC operates in downsampled).
        try:
            _, M_kp = match_pairs(
                cv2.cvtColor(cd, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(ref_down, cv2.COLOR_GRAY2BGR),
            )
        except Exception as e:
            M_kp = None
            log.write(f"    {s}: ALIKED failed ({e}); identity seed\n")
        m = _ecc_with_seed(ref_down, cd, M_kp)
        if m is None:
            results.append({"name": s, "ok": False, "reason": "ecc"})
            continue
        if (abs(m["dx"]) + abs(m["dy"]) >= 10
                or abs(m["rot_deg"]) >= 0.5
                or abs(m["scale"] - 1.0) >= 0.015):
            results.append({"name": s, "ok": False, "reason": "off",
                            "metrics": {k: m[k] for k in ("dx", "dy", "rot_deg", "scale")}})
            continue

        w = m["warp"].copy()
        w[0, 2] *= scale_back
        w[1, 2] *= scale_back
        aligned = cv2.warpAffine(bgr, w, (W, H),
                                 flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REFLECT)
        out_p = out_dir / f"{s}.tif"
        tifffile.imwrite(out_p, cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB),
                         photometric="rgb", compression="zlib")
        results.append({"name": s, "ok": True,
                        "metrics": {k: m[k] for k in ("dx", "dy", "rot_deg", "scale")},
                        "seed": "aliked" if M_kp is not None else "identity",
                        "out": str(out_p)})
        ok_count += 1

    log_data = {"reference": best_ref, "ref_scores": scores,
                "results": results, "ok_count": ok_count,
                "method": "aliked+lightglue+ecc"}
    (set_dir / "logs" / "align_strict.json").write_text(
        json.dumps(log_data, indent=2, default=float))
    log.write(f"  STRICT aligned (ALIKED-seeded): {ok_count}/{len(results)}\n")
    return log_data


def main(set_dir, force=False):
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "03b_align_aliked")
    try:
        # Fallback if dependencies missing — just call the standard 03_align.
        if not aliked_available():
            log.write("kornia/lightglue not installed; falling back to 03_align.py\n")
            import subprocess
            cmd = [sys.executable,
                   str(Path(__file__).parent / "03_align.py"),
                   "--set-dir", str(set_dir)]
            if force:
                cmd.append("--force")
            r = subprocess.run(cmd)
            return r.returncode

        manifest = load_manifest(set_dir)
        if not force and manifest.get("stages", {}).get("03b_align_aliked"):
            log.write("03b_align_aliked already completed\n")
            print("03b_align_aliked already completed; pass --force to re-run",
                  file=sys.stderr)
            return 0

        strict = _aliked_strict_align(set_dir, manifest, log)
        if strict["ok_count"] == 0:
            raise RuntimeError("zero frames passed ALIKED-seeded strict alignment")

        # Refinement: identical to 03_align.py — delegate by importing.
        # We reuse the refinement function without re-running strict.
        from importlib import util
        spec = util.spec_from_file_location("_canon03",
                                            Path(__file__).parent / "03_align.py")
        canon = util.module_from_spec(spec)
        spec.loader.exec_module(canon)  # type: ignore
        refined = canon._refine(set_dir, log)

        record_stage(manifest, "03b_align_aliked",
                     outputs=[str(set_dir / "logs" / "align_strict.json"),
                              str(set_dir / "logs" / "align_refined.json")],
                     notes=f"strict_ok={strict['ok_count']} "
                           f"refined_kept={len(refined['kept'])} "
                           f"(aliked-seeded)")
        save_manifest(set_dir, manifest)
        print(f"OK 03b_align_aliked: strict={strict['ok_count']} "
              f"refined_kept={len(refined['kept'])}")
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 03b_align_aliked: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force))
