#!/usr/bin/env python3
"""Stage 06: feature layer — generalized per-feature builder.

Inputs:
  intermediates/BR9_base_2x.tif        Base composite.
  warped_refined/visible/<stem>.tif    1x frames (for metric calculation).
  warped_refined/upscaled_2x/<stem>.tif 2x frames (for fusion).
  masks/<feature>.png                  Feature mask (1x).
  masks/<feature>_2x.png               Feature mask (2x).
  masks/silhouette_2x.png              Silhouette.
  manifest.json                        Feature spec (name, mask, score, top_n,
                                       optional rank_slice).

Outputs:
  intermediates/layer_<feature>_2x.tif
  intermediates/layer_<feature>_2x.png
  intermediates/layer_<feature>_2x.jpg
  intermediates/layer_<feature>_2x_hq.jpg
  logs/06_feature_layer_<feature>.log

Algorithm (adapted from 65_feature_layer.py):
  1. Score every refined-kept frame against the feature mask using one of the
     named score formulas (sharp, chroma_p95, sharp_x_chroma, lum_low,
     lum_high) or a custom expression over {sharp, chroma_mean, chroma_p95,
     lum, lum_dev}.
  2. Select top-N OR rank-slice [start, end).
  3. Crop ROI around the feature mask at 2x with PAD=200.
  4. Mertens-fuse the cropped frames.
  5. Luma-match to the base composite within the feature mask.
  6. Feathered blend (σ=40) into the base composite.

Use --feature to process one feature; default is "all features in manifest".
"""
from __future__ import annotations

import argparse
import gc
import json
import struct
import sys
import time
import traceback
import zlib
from pathlib import Path

import cv2
import numpy as np
import tifffile

try:
    from tools.shared.manifest import load_manifest, save_manifest, record_stage
    from tools.shared.logging import open_stage_log
    from tools.shared.color import bgr_to_oklab
    from tools.shared.io import write_png_rgba
except Exception:
    def load_manifest(set_dir): return json.loads((Path(set_dir) / "manifest.json").read_text())
    def save_manifest(set_dir, m): (Path(set_dir) / "manifest.json").write_text(json.dumps(m, indent=2, default=str))
    def record_stage(m, s, outputs, notes=""):
        m.setdefault("stages", {})[s] = {"completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                          "outputs": [str(o) for o in outputs], "notes": notes}
    def open_stage_log(set_dir, stage):
        d = Path(set_dir) / "logs"; d.mkdir(parents=True, exist_ok=True)
        return open(d / f"{stage}.log", "w")

    def bgr_to_oklab(bgr01):
        srgb = bgr01[..., ::-1]
        lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        l = 0.4122214708 * lin[..., 0] + 0.5363325363 * lin[..., 1] + 0.0514459929 * lin[..., 2]
        m_ = 0.2119034982 * lin[..., 0] + 0.6806995451 * lin[..., 1] + 0.1073969566 * lin[..., 2]
        s = 0.0883024619 * lin[..., 0] + 0.2817188376 * lin[..., 1] + 0.6299787005 * lin[..., 2]
        l_, m__, s_ = np.cbrt(l), np.cbrt(m_), np.cbrt(s)
        L = 0.2104542553 * l_ + 0.7936177850 * m__ - 0.0040720468 * s_
        a = 1.9779984951 * l_ - 2.4285922050 * m__ + 0.4505937099 * s_
        b = 0.0259040371 * l_ + 0.7827717662 * m__ - 0.8086757660 * s_
        return np.stack([L, a, b], axis=-1)

    def write_png_rgba(path, rgba_u8):
        h, w = rgba_u8.shape[:2]
        sig = b'\x89PNG\r\n\x1a\n'
        ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)
        be = np.ascontiguousarray(rgba_u8, dtype='u1').tobytes()
        bpr = w * 4
        filtered = bytearray()
        for y in range(h):
            filtered.append(0); filtered.extend(be[y * bpr:(y + 1) * bpr])
        idat = zlib.compress(bytes(filtered), 6)

        def _ck(t, d):
            crc = zlib.crc32(t + d)
            return struct.pack('>I', len(d)) + t + d + struct.pack('>I', crc)
        with open(path, 'wb') as f:
            f.write(sig); f.write(_ck(b'IHDR', ihdr))
            f.write(_ck(b'IDAT', idat)); f.write(_ck(b'IEND', b''))


def _score_frames(set_dir, kept, mask_bool_1x, score_expr, log):
    warped_r = set_dir / "warped_refined" / "visible"
    upscaled = set_dir / "warped_refined" / "upscaled_2x"
    scores = []
    for name in kept:
        p_2x = upscaled / f"{name}.tif"
        p_1x = warped_r / f"{name}.tif"
        if not p_2x.exists() or not p_1x.exists():
            continue
        bgr = cv2.cvtColor(tifffile.imread(p_1x), cv2.COLOR_RGB2BGR)
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ok = bgr_to_oklab(bgr.astype(np.float32) / 255.0).astype(np.float32)
        c = np.sqrt(ok[..., 1] ** 2 + ok[..., 2] ** 2)
        sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        ten = np.sqrt(sx * sx + sy * sy)
        if not mask_bool_1x.any():
            continue
        sharp = float(ten[mask_bool_1x].mean())
        chroma_mean = float(c[mask_bool_1x].mean())
        chroma_p95 = float(np.percentile(c[mask_bool_1x], 95))
        lum = float(g[mask_bool_1x].mean())
        lum_dev = abs(lum - 130) / 130 + 0.05
        if score_expr == "sharp":
            s = sharp
        elif score_expr == "chroma_p95":
            s = chroma_p95 * (1.0 - abs(lum - 130) / 130)
        elif score_expr == "sharp_x_chroma":
            s = sharp * chroma_mean * (1.0 - abs(lum - 130) / 200)
        elif score_expr == "lum_high":
            s = lum * (1 + 0.5 * chroma_mean) * (1 + 0.001 * sharp)
        elif score_expr == "lum_low":
            s = (1 / max(lum, 1)) * chroma_p95
        else:
            ns = {"sharp": sharp, "chroma_p95": chroma_p95, "chroma_mean": chroma_mean,
                  "lum": lum, "lum_dev": lum_dev}
            try:
                s = float(eval(score_expr, {"__builtins__": {}}, ns))
            except Exception as e:
                raise RuntimeError(f"bad score expression {score_expr!r}: {e}")
        scores.append({"name": name, "path_2x": str(p_2x), "score": s,
                       "sharp": sharp, "chroma_p95": chroma_p95, "lum": lum})
    scores.sort(key=lambda f: -f["score"])
    return scores


def _build_one_feature(set_dir, feature, log):
    masks_dir = set_dir / "masks"
    interm = set_dir / "intermediates"
    interm.mkdir(parents=True, exist_ok=True)

    name = feature["name"]
    mask_name = feature.get("mask", name)
    score_expr = feature.get("score", "sharp_x_chroma")
    top_n = int(feature.get("top_n", 8))
    rank_slice = feature.get("rank_slice")

    br9_p = interm / "BR9_base_2x.tif"
    if not br9_p.exists():
        raise FileNotFoundError(f"{br9_p} missing — run 05_base_composite first")
    br9 = cv2.cvtColor(tifffile.imread(br9_p), cv2.COLOR_RGB2BGR)
    H, W = br9.shape[:2]

    sil_full = cv2.imread(str(masks_dir / "silhouette_2x.png"), cv2.IMREAD_GRAYSCALE)
    mask_1x = cv2.imread(str(masks_dir / f"{mask_name}.png"), cv2.IMREAD_GRAYSCALE)
    if mask_1x is None:
        raise FileNotFoundError(f"feature mask masks/{mask_name}.png missing")
    mask_2x_path = masks_dir / f"{mask_name}_2x.png"
    if mask_2x_path.exists():
        mask_2x = cv2.imread(str(mask_2x_path), cv2.IMREAD_GRAYSCALE)
    else:
        mask_2x = cv2.resize(mask_1x, (mask_1x.shape[1] * 2, mask_1x.shape[0] * 2),
                             cv2.INTER_LANCZOS4)
    mask_bool_1x = mask_1x > 100
    mask_bool_2x = mask_2x > 100
    log.write(f"  feature={name} mask={mask_name} cov1x={mask_bool_1x.mean()*100:.2f}% "
              f"score={score_expr} N={top_n} slice={rank_slice}\n")

    refined = json.loads((set_dir / "logs" / "align_refined.json").read_text())
    kept = refined["kept"]
    scores = _score_frames(set_dir, kept, mask_bool_1x, score_expr, log)

    if rank_slice:
        start = int(rank_slice.get("start", 0))
        end = int(rank_slice.get("end", start + top_n))
        chosen = scores[start:end]
    else:
        chosen = scores[:top_n]
    log.write(f"  chose {len(chosen)} frames\n")
    for f in chosen:
        log.write(f"    {f['name']:<28} score={f['score']:.3f} sharp={f['sharp']:.1f} "
                  f"c95={f['chroma_p95']:.3f} lum={f['lum']:.1f}\n")

    rows = np.where(mask_bool_2x.sum(axis=1) > 0)[0]
    cols = np.where(mask_bool_2x.sum(axis=0) > 0)[0]
    if len(rows) == 0 or len(cols) == 0:
        raise RuntimeError(f"feature mask {mask_name} is empty at 2x")
    PAD = 200
    y0 = max(0, int(rows.min()) - PAD); y1 = min(H, int(rows.max()) + PAD)
    x0 = max(0, int(cols.min()) - PAD); x1 = min(W, int(cols.max()) + PAD)
    log.write(f"  ROI: ({x0},{y0})->({x1},{y1})\n")

    top_roi = []
    for f in chosen:
        full = cv2.cvtColor(tifffile.imread(f["path_2x"]), cv2.COLOR_RGB2BGR)
        top_roi.append(full[y0:y1, x0:x1].copy())
        del full
    if not top_roi:
        raise RuntimeError("no frames loaded for fusion")

    merge = cv2.createMergeMertens()
    mertens_roi = merge.process(top_roi)
    mertens_roi = np.clip(mertens_roi * 255.0, 0, 255).astype(np.uint8)
    del top_roi
    gc.collect()

    fmask_roi = mask_2x[y0:y1, x0:x1].astype(np.float32) / 255.0
    feather = cv2.GaussianBlur(fmask_roi, (0, 0), sigmaX=40.0)
    feather = np.clip(feather, 0, 1)
    br9_roi = br9[y0:y1, x0:x1]
    strict = fmask_roi > 0.5
    if strict.any():
        br9_lum = float(cv2.cvtColor(br9_roi, cv2.COLOR_BGR2GRAY)[strict].mean())
        mer_lum = float(cv2.cvtColor(mertens_roi, cv2.COLOR_BGR2GRAY)[strict].mean())
        gain = br9_lum / max(mer_lum, 1.0)
        mertens_matched = np.clip(mertens_roi.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        log.write(f"  luma BR9={br9_lum:.1f} Mertens={mer_lum:.1f} gain={gain:.3f}\n")
    else:
        mertens_matched = mertens_roi

    blend = (br9_roi.astype(np.float32) * (1 - feather[..., None])
             + mertens_matched.astype(np.float32) * feather[..., None])
    blend = np.clip(blend, 0, 255).astype(np.uint8)
    result = br9.copy()
    result[y0:y1, x0:x1] = blend

    tif_p = interm / f"layer_{name}_2x.tif"
    png_p = interm / f"layer_{name}_2x.png"
    jpg_p = interm / f"layer_{name}_2x.jpg"
    hq_p = interm / f"layer_{name}_2x_hq.jpg"
    tifffile.imwrite(tif_p, cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
                     photometric="rgb", compression="zlib")
    alpha = cv2.GaussianBlur(sil_full.astype(np.float32), (0, 0), sigmaX=1.5)
    alpha = np.clip(alpha, 0, 255).astype(np.uint8)
    rgba = np.dstack([cv2.cvtColor(result, cv2.COLOR_BGR2RGB), alpha])
    write_png_rgba(str(png_p), rgba)
    cv2.imwrite(str(hq_p), result, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(jpg_p), cv2.resize(result, (1200, int(H * 1200 / W)), cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    return [tif_p, png_p, jpg_p, hq_p]


def main(set_dir, feature=None, force=False):
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "06_feature_layer")
    try:
        manifest = load_manifest(set_dir)
        features = manifest.get("features", [])
        if not features:
            # Empty features list is a known degraded mode. Per docs, Stage 7
            # supports zero per-feature layers ("0 kept → passthrough base as
            # BR17_merged"). Skip cleanly rather than raising so the rest of
            # the pipeline (07 → 08 → 09) still produces deliverables.
            log.write("INFO: no features in manifest — skipping 06_feature_layer "
                      "(Stage 7 will passthrough base composite)\n")
            print("06_feature_layer: no features in manifest; skipping "
                  "(Stage 7 will passthrough base)", file=sys.stderr)
            record_stage(manifest, "06_feature_layer",
                         outputs=[],
                         notes="skipped: empty features list (passthrough mode)")
            manifest.setdefault("stages", {}).setdefault("06_feature_layer", {})[
                "skipped_empty_features"
            ] = True
            save_manifest(set_dir, manifest)
            return 0
        if feature is not None:
            features = [f for f in features if f["name"] == feature]
            if not features:
                raise RuntimeError(f"feature {feature!r} not in manifest")

        stage_key = "06_feature_layer"
        if not force and manifest.get("stages", {}).get(stage_key) and feature is None:
            log.write(f"{stage_key} already completed\n")
            print(f"{stage_key} already completed; pass --force to re-run", file=sys.stderr)
            return 0

        all_outputs = []
        for f in features:
            try:
                outs = _build_one_feature(set_dir, f, log)
                all_outputs.extend(outs)
                log.write(f"  feature {f['name']} OK\n")
            except Exception as e:
                log.write(f"  feature {f['name']} FAILED: {e}\n{traceback.format_exc()}\n")

        if not all_outputs:
            raise RuntimeError("no feature layers built")
        record_stage(manifest, stage_key, outputs=[str(p) for p in all_outputs],
                     notes=f"{len(features)} features")
        save_manifest(set_dir, manifest)
        print(f"OK 06_feature_layer: {len(features)} features -> {len(all_outputs)} files")
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 06_feature_layer: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--feature", default=None,
                    help="Build a single feature by name (default: all from manifest).")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sys.exit(main(args.set_dir, feature=args.feature, force=args.force))
