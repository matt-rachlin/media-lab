#!/usr/bin/env python3
"""Stage 03: align — ECC affine alignment + multi-stage sub-pixel refinement.

Inputs:
  raw/                          Raw frames (rotated via manifest['rotation']).
  bgremoved_each/_alpha_only/<stem>.png  Per-frame RMBG alpha.
  masks/silhouette.png          Consensus silhouette from 02_bgremove.
  masks/silhouette_<base>_proper.png  Optional per-base silhouette (preferred for ECC mask).
  manifest.json                 frames + classification (UV is excluded).

Outputs:
  warped_strict/visible/<stem>.tif       ECC-affine aligned frames @ 1x.
  warped_strict/visible/<stem>.mask.png  uint8 validity mask (255 == real pixel).
  warped_refined/visible/<stem>.tif      Phase-correlation refined @ 1x.
  warped_refined/visible/<stem>.mask.png Validity mask after refinement.
  logs/align_strict.json                 Reference frame + per-frame metrics.
  logs/align_refined.json                Kept/dropped frames + sub-pixel shifts.
  logs/03_align.log

Algorithm (legacy-equivalent, UV-excluded; K1.1/K1.2/K1.3 patches applied):
  Phase A — STRICT ECC alignment
    1. Compose subject-only gray (rmbg alpha over mid-gray bg).
    2. Sharpness-rank visible frames (Sobel mean).
    3. Reference vote: top-20 frames probed against 30 (if N<60) or 40 random
       remaining frames; winner = max passing-probe count.
    4. K1.1: cv2.findTransformECCWithMask gated on the upscaled silhouette,
       so specular highlights and background pixels do not confound the
       objective. Falls back to mask-less call if silhouette is unavailable
       (logged warning) or --no-mask is set (for ablation).
    5. K1.2: cv2.warpAffine with BORDER_CONSTANT=0 + paired validity-mask warp
       (NEAREST). Replaces BORDER_REFLECT to eliminate edge content loss.
       Validity masks saved alongside each warped frame as `<stem>.mask.png`.
    6. Strict thresholds: |dx|+|dy|<10, rot<0.5°, |scale-1|<0.015, cc>0.5.
  Phase B — Multi-stage refinement (memory-safe; matches 22_multistage_align.py)
    1. Re-rank strict survivors by Sobel-on-silhouette Tenengrad.
    2. Build a ref-median from top-3 (re-read from disk, no caching).
    3. K1.3: skimage.registration.phase_cross_correlation(upsample_factor=100)
       on near-full-res frames replaces the legacy phaseCorrelate-at-1500px
       approach. Achieves ~0.01px residual; sub-pixel shift logged in floats
       to 3 decimals.
    4. K1.2: refined warp uses BORDER_CONSTANT=0 + validity mask AND-ed with
       the strict-stage validity mask (so any zero-fill from strict carries
       through).
    5. Drop frames in bottom 15% by tile_corr OR with sub-pixel shift > 1.0px.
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
    from tools.shared.canvas import warp_with_validity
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

    # Local fallback for warp_with_validity (matches tools/shared/canvas.py).
    def warp_with_validity(image, M, dst_shape, pad_px=30, flags=cv2.INTER_LANCZOS4, inverse=False):
        H, W = dst_shape
        f = flags | (cv2.WARP_INVERSE_MAP if inverse else 0)
        warped = cv2.warpAffine(
            image, M, (W, H), flags=f, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        ones = np.full(image.shape[:2], 255, dtype=np.uint8)
        nf = cv2.INTER_NEAREST | (cv2.WARP_INVERSE_MAP if inverse else 0)
        validity = cv2.warpAffine(
            ones, M, (W, H), flags=nf, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        return warped, (validity > 127).astype(np.uint8) * 255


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


def _gray_down(g, target=1024):
    h, w = g.shape
    s = target / max(h, w)
    if s < 1.0:
        return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s
    return g, 1.0


def _ecc(ref, cand, ref_mask=None):
    """ECC translation→affine. K1.1: pass mask if available (silhouette-gated).

    `ref_mask`: uint8 mask same size as `ref` (255 = inside subject, 0 = outside).
    The same mask is supplied as both templateMask and inputMask — restricts
    the ECC objective to the subject silhouette.

    OpenCV 4.13 changed the positional order of `findTransformECCWithMask`
    to `(templateImage, inputImage, templateMask, inputMask, warpMatrix,
    motionType, criteria, gaussFiltSize)`. Prior workspace code passed the
    pre-4.13 order and silently fell back to maskless ECC. Restored here.
    """
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    use_mask = ref_mask is not None and hasattr(cv2, "findTransformECCWithMask")
    try:
        if use_mask:
            _, w0 = cv2.findTransformECCWithMask(
                ref,
                cand,
                ref_mask,
                ref_mask,
                np.eye(2, 3, dtype=np.float32),
                cv2.MOTION_TRANSLATION,
                crit,
                5,
            )
        else:
            _, w0 = cv2.findTransformECC(
                ref, cand, np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION, crit, None, 5
            )
    except cv2.error:
        return None
    w = w0
    cc = 0.0
    try:
        if use_mask:
            cc, w = cv2.findTransformECCWithMask(
                ref, cand, ref_mask, ref_mask, w0.copy(), cv2.MOTION_AFFINE, crit, 5
            )
        else:
            cc, w = cv2.findTransformECC(ref, cand, w0.copy(), cv2.MOTION_AFFINE, crit, None, 5)
    except cv2.error:
        pass
    a_, b_ = float(w[0, 0]), float(w[0, 1])
    return {
        "cc": float(cc),
        "dx": float(w[0, 2]),
        "dy": float(w[1, 2]),
        "rot_deg": float(np.degrees(np.arctan2(b_, a_))),
        "scale": float(np.sqrt(a_ * a_ + b_ * b_)),
        "warp": w,
    }


def _load_ecc_mask(masks_dir, ref_stem, target_shape, log, use_mask=True):
    """Return uint8 mask resized to `target_shape` (H, W), or None.

    Preference order per K1.1 spec:
      1. masks/silhouette_<ref_stem>_proper.png  (per-base silhouette)
      2. masks/silhouette.png                    (consensus silhouette)
    """
    if not use_mask:
        return None
    candidates = [
        masks_dir / f"silhouette_{ref_stem}_proper.png",
        masks_dir / "silhouette.png",
    ]
    for p in candidates:
        if p.exists():
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            if m.shape != target_shape:
                m = cv2.resize(
                    m, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST
                )
            m = (m > 127).astype(np.uint8) * 255
            log.write(f"  ECC mask: {p.name} -> {target_shape} (coverage={int((m > 0).sum())}px)\n")
            return m
    log.write("  ECC mask: none found — falling back to mask-less ECC (degraded)\n")
    return None


def _strict_align(set_dir, manifest, log, use_mask=True):
    raw_dir = set_dir / "raw"
    alpha_dir = set_dir / "bgremoved_each" / "_alpha_only"
    masks_dir = set_dir / "masks"
    out_dir = set_dir / "warped_strict" / "visible"
    out_dir.mkdir(parents=True, exist_ok=True)

    rotation = int(manifest.get("rotation", 0))
    classification = manifest.get("classification", {})
    stems = [s for s in manifest.get("frames", []) if classification.get(s, "mid_bg") != "uv"]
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

    # Sharpness ranking for ref selection.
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
        raise RuntimeError("no visible frames to align")
    sharps.sort(key=lambda kv: -kv[1])
    log.write(f"  top-5 sharpest: {[s for s, _ in sharps[:5]]}\n")

    n_visible = len(sharps)
    n_probes = 30 if n_visible < 60 else 40
    top20 = sharps[: min(20, n_visible)]
    top20_grays = {}
    for s, _ in top20:
        bgr, a = load_ba(s)
        if bgr is None:
            continue
        gd, _ = _gray_down(_comp_gray(bgr, a))
        top20_grays[s] = gd
    probe_pool = [s for s, _ in sharps[20:]] or [s for s, _ in sharps[:n_probes]]
    random.seed(42)
    probes = random.sample(probe_pool, min(n_probes, len(probe_pool)))
    probe_grays = {}
    for s in probes:
        bgr, a = load_ba(s)
        if bgr is None:
            continue
        gd, _ = _gray_down(_comp_gray(bgr, a))
        probe_grays[s] = gd

    score = {}
    for cand, cg in top20_grays.items():
        # K1.1: per-candidate mask at the downsampled resolution.
        cand_mask = _load_ecc_mask(masks_dir, cand, cg.shape, log, use_mask=use_mask)
        n_pass = 0
        for pg in probe_grays.values():
            m = _ecc(cg, pg, ref_mask=cand_mask)
            if m and (
                abs(m["dx"]) + abs(m["dy"]) < 4
                and abs(m["rot_deg"]) < 0.15
                and abs(m["scale"] - 1.0) < 0.008
                and m["cc"] > 0.55
            ):
                n_pass += 1
        score[cand] = n_pass
    best_ref = max(score, key=score.get)
    log.write(f"  reference: {best_ref} ({score[best_ref]}/{len(probe_grays)} probes)\n")

    # Now align everything to the reference.
    ref_bgr, ref_a = load_ba(best_ref)
    ref_gray = _comp_gray(ref_bgr, ref_a)
    ref_h, ref_w = ref_gray.shape
    ref_down, sf = _gray_down(ref_gray)
    scale_back = 1.0 / sf

    # K1.1: load the silhouette mask at the downsampled resolution for ECC.
    ecc_mask = _load_ecc_mask(masks_dir, best_ref, ref_down.shape, log, use_mask=use_mask)

    results = []
    ok_count = 0
    for s in stems:
        bgr, a = load_ba(s)
        if bgr is None:
            results.append({"name": s, "ok": False, "reason": "load"})
            continue
        cg = _comp_gray(bgr, a)
        cd, _ = _gray_down(cg)
        m = _ecc(ref_down, cd, ref_mask=ecc_mask)
        if m is None:
            results.append({"name": s, "ok": False, "reason": "ecc"})
            continue
        if (
            abs(m["dx"]) + abs(m["dy"]) >= 10
            or abs(m["rot_deg"]) >= 0.5
            or abs(m["scale"] - 1.0) >= 0.015
            or m["cc"] < 0.50
        ):
            results.append(
                {
                    "name": s,
                    "ok": False,
                    "reason": "off",
                    "metrics": {k: m[k] for k in ("cc", "dx", "dy", "rot_deg", "scale")},
                }
            )
            continue
        w = m["warp"].copy()
        w[0, 2] *= scale_back
        w[1, 2] *= scale_back

        # K1.2: BORDER_CONSTANT=0 + validity mask, replacing BORDER_REFLECT.
        # Note: the legacy code uses WARP_INVERSE_MAP because ECC returns a
        # forward warp at the downsampled resolution and we scale only the
        # translation back to native; the rotation/scale block is direction-
        # agnostic enough to keep this contract.
        aligned, valid = warp_with_validity(
            bgr,
            w,
            (ref_h, ref_w),
            flags=cv2.INTER_LANCZOS4,
            inverse=True,
        )
        out_p = out_dir / f"{s}.tif"
        out_mask_p = out_dir / f"{s}.mask.png"
        tifffile.imwrite(
            out_p, cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB), photometric="rgb", compression="zlib"
        )
        cv2.imwrite(str(out_mask_p), valid)
        results.append(
            {
                "name": s,
                "ok": True,
                "metrics": {k: m[k] for k in ("cc", "dx", "dy", "rot_deg", "scale")},
                "out": str(out_p),
                "valid_mask": str(out_mask_p),
            }
        )
        ok_count += 1

    log_data = {
        "reference": best_ref,
        "results": results,
        "ok_count": ok_count,
        "ecc_masked": ecc_mask is not None,
    }
    (set_dir / "logs" / "align_strict.json").write_text(
        json.dumps(log_data, indent=2, default=float)
    )
    log.write(f"  STRICT aligned: {ok_count}/{len(results)} (ecc_masked={ecc_mask is not None})\n")
    return log_data


def _phase_correlate_subpixel(ref_gray, cand_gray, upsample_factor=100):
    """K1.3: skimage phase_cross_correlation with upsample_factor=100.

    Returns (dx, dy, response). `dx, dy` are floats accurate to ~1/upsample_factor.
    Falls back to cv2.phaseCorrelate if skimage is unavailable.
    """
    try:
        from skimage.registration import phase_cross_correlation

        # phase_cross_correlation returns (shift_yx, error, phasediff). Shift is
        # the (y, x) shift to apply to `moving_image` to align it with
        # `reference_image`. We use moving=cand to mean "shift cand by `dy, dx`".
        # The function expects (reference, moving) and returns the shift that
        # was applied to moving — equivalent contract to cv2.phaseCorrelate
        # (which returns the shift of `arr1` relative to `arr2`).
        shift, error, _ = phase_cross_correlation(
            ref_gray, cand_gray, upsample_factor=int(upsample_factor)
        )
        dy, dx = float(shift[0]), float(shift[1])
        # `error` is the translation-invariant normalized RMS error in [0, 1];
        # convert to a response-like score in [0, 1] where higher = better.
        response = float(max(0.0, 1.0 - error))
        return dx, dy, response
    except ImportError:
        shift, response = cv2.phaseCorrelate(
            cand_gray.astype(np.float32), ref_gray.astype(np.float32)
        )
        return float(shift[0]), float(shift[1]), float(response)


def _refine(set_dir, log):
    """Memory-safe multi-stage refinement.

    K1.3: skimage.registration.phase_cross_correlation(upsample_factor=100)
    instead of cv2.phaseCorrelate. Records sub-pixel shifts to 3 decimals.

    K1.2: BORDER_CONSTANT=0 + validity mask warp; AND with the strict-stage
    validity mask if present so any zero-fill from strict carries through.
    """
    masks_dir = set_dir / "masks"
    logs_dir = set_dir / "logs"
    warped_s = set_dir / "warped_strict" / "visible"
    warped_r = set_dir / "warped_refined" / "visible"
    warped_r.mkdir(parents=True, exist_ok=True)

    align = json.loads((logs_dir / "align_strict.json").read_text())
    paths = [r["out"] for r in align["results"] if r["ok"]]
    names = [r["name"] for r in align["results"] if r["ok"]]
    log.write(f"  refining {len(paths)} strict-aligned frames\n")

    sil = cv2.imread(str(masks_dir / "silhouette.png"), cv2.IMREAD_GRAYSCALE) > 127
    H, W = sil.shape

    # PATCH: store only (name, p, ten) — never cache BGR data.
    sharps = []
    for name, p in zip(names, paths):
        bgr = cv2.cvtColor(tifffile.imread(p), cv2.COLOR_RGB2BGR)
        if bgr.shape[:2] != (H, W):
            bgr = cv2.resize(bgr, (W, H))
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        ten = float(np.sqrt(sx * sx + sy * sy)[sil].mean())
        sharps.append((name, p, ten))
        del bgr, g, sx, sy
    sharps.sort(key=lambda kv: -kv[2])
    top3 = sharps[:3]
    log.write(f"  top-3 (ref base): {[n for n, _, _ in top3]}\n")

    # Build ref-median by re-reading top-3 from disk.
    top3_bgrs = []
    for _, p, _ in top3:
        b = cv2.cvtColor(tifffile.imread(p), cv2.COLOR_RGB2BGR)
        if b.shape[:2] != (H, W):
            b = cv2.resize(b, (W, H))
        top3_bgrs.append(b)
    ref_stack = np.stack(top3_bgrs, axis=0).astype(np.float32)
    del top3_bgrs
    ref_median = np.median(ref_stack, axis=0).astype(np.uint8)
    del ref_stack
    ref_gray = cv2.cvtColor(ref_median, cv2.COLOR_BGR2GRAY).astype(np.float32)
    del ref_median
    gc.collect()

    refined = []
    for i, (name, p, ten) in enumerate(sharps):
        bgr = cv2.cvtColor(tifffile.imread(p), cv2.COLOR_RGB2BGR)
        if bgr.shape[:2] != (H, W):
            bgr = cv2.resize(bgr, (W, H))
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # K1.3: sub-pixel phase correlation with upsample_factor=100.
        dx, dy, response = _phase_correlate_subpixel(ref_gray, g, upsample_factor=100)

        # Convention: phase_cross_correlation returns the shift that, applied
        # to the moving image (here cand `g`), aligns it to the reference.
        # We translate cand by (dx, dy) — cv2.warpAffine M[:, 2] = (dx, dy).
        # K1.2: BORDER_CONSTANT=0 + validity mask.
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        bgr_refined, refine_valid = warp_with_validity(
            bgr,
            M,
            (H, W),
            flags=cv2.INTER_LANCZOS4,
            inverse=False,
        )

        # AND with the strict-stage validity mask if present.
        strict_mask_p = warped_s / f"{name}.mask.png"
        if strict_mask_p.exists():
            strict_valid = cv2.imread(str(strict_mask_p), cv2.IMREAD_GRAYSCALE)
            if strict_valid is not None:
                # The strict mask is in the same (H, W); warp it through the
                # refinement translation so it stays aligned to the output.
                shifted_strict, _ = warp_with_validity(
                    strict_valid,
                    M,
                    (H, W),
                    flags=cv2.INTER_NEAREST,
                    inverse=False,
                )
                refine_valid = np.minimum(refine_valid, shifted_strict)

        g_r = cv2.cvtColor(bgr_refined, cv2.COLOR_BGR2GRAY).astype(np.float32)
        TILE, STRIDE = 64, 32
        corrs = []
        for y in range(0, H - TILE, STRIDE):
            for x in range(0, W - TILE, STRIDE):
                if not sil[y + TILE // 2, x + TILE // 2]:
                    continue
                pa = g_r[y : y + TILE, x : x + TILE].flatten()
                pb = ref_gray[y : y + TILE, x : x + TILE].flatten()
                if pa.std() < 1.0 or pb.std() < 1.0:
                    continue
                corrs.append(float(np.corrcoef(pa, pb)[0, 1]))
        tile_corr = float(np.mean(corrs)) if corrs else 0.0
        out_p = warped_r / Path(p).name
        out_mask_p = warped_r / f"{name}.mask.png"
        tifffile.imwrite(
            out_p,
            cv2.cvtColor(bgr_refined, cv2.COLOR_BGR2RGB),
            photometric="rgb",
            compression="zlib",
        )
        cv2.imwrite(str(out_mask_p), refine_valid)
        refined.append(
            {
                "name": name,
                "ten": ten,
                "dx": round(dx, 3),
                "dy": round(dy, 3),
                "phase_response": float(response),
                "tile_corr_full": tile_corr,
                "out": str(out_p),
                "valid_mask": str(out_mask_p),
            }
        )
        del bgr, g, bgr_refined, g_r
        if i % 20 == 0 or i == len(sharps) - 1:
            log.write(
                f"    [{i + 1}/{len(sharps)}] {name} corr={tile_corr:.3f} dx={dx:.3f} dy={dy:.3f}\n"
            )

    refined.sort(key=lambda r: r["tile_corr_full"])
    N = len(refined)
    n_drop = max(int(N * 0.15), 5)
    drop_corr = {r["name"] for r in refined[:n_drop]}
    drop_shift = {r["name"] for r in refined if abs(r["dx"]) > 1.0 or abs(r["dy"]) > 1.0}
    drop_set = drop_corr | drop_shift
    kept = [r for r in refined if r["name"] not in drop_set]
    log.write(f"  tightened rejection: dropped {len(drop_set)}, kept {len(kept)}\n")

    log_data = {
        "reference": [n for n, _, _ in top3],
        "refined": refined,
        "kept": [r["name"] for r in kept],
        "dropped": sorted(drop_set),
        "median_subpx_shift": round(
            float(np.median([abs(r["dx"]) + abs(r["dy"]) for r in refined])), 3
        )
        if refined
        else 0.0,
    }
    (set_dir / "logs" / "align_refined.json").write_text(
        json.dumps(log_data, indent=2, default=float)
    )
    return log_data


def main(set_dir, force=False, no_mask=False):
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "03_align")
    try:
        manifest = load_manifest(set_dir)
        if not force and manifest.get("stages", {}).get("03_align"):
            log.write("03_align already completed\n")
            print("03_align already completed; pass --force to re-run", file=sys.stderr)
            return 0

        log.write(f"  K1.1 ECC mask: {'DISABLED (--no-mask)' if no_mask else 'enabled'}\n")
        strict = _strict_align(set_dir, manifest, log, use_mask=not no_mask)
        if strict["ok_count"] == 0:
            raise RuntimeError("zero frames passed strict alignment")
        refined = _refine(set_dir, log)

        record_stage(
            manifest,
            "03_align",
            outputs=[
                str(set_dir / "logs" / "align_strict.json"),
                str(set_dir / "logs" / "align_refined.json"),
            ],
            notes=f"strict_ok={strict['ok_count']} refined_kept={len(refined['kept'])} "
            f"ecc_masked={strict.get('ecc_masked', False)}",
        )
        save_manifest(set_dir, manifest)
        print(f"OK 03_align: strict={strict['ok_count']} refined_kept={len(refined['kept'])}")
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 03_align: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--no-mask", action="store_true", help="Disable K1.1 silhouette-gated ECC mask (ablation)."
    )
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force, no_mask=args.no_mask))
