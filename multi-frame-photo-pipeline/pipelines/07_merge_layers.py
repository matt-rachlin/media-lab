#!/usr/bin/env python3
"""Stage 07: merge layers — auto-pick mask-weighted or blur+Mertens.

Inputs:
  intermediates/BR9_base_2x.tif        Base composite.
  intermediates/layer_<feature>_2x.tif One per feature in manifest.
  masks/<feature>_2x.png               Per-feature feathering mask.
  masks/silhouette_2x.png              Silhouette.
  logs/ghost_check.json                Per-layer keep/drop decisions.

Outputs:
  intermediates/BR17_merged_2x.tif
  intermediates/BR17_merged_2x.png
  intermediates/BR17_merged_2x.jpg
  intermediates/BR17_merged_2x_hq.jpg

Merge strategy (auto):
  * If exactly one feature is configured with rank_slice == True
    (single-feature, multi-stack akm-muller-x-style), use the legacy
    blur(σ=4) + Mertens recipe.
  * Otherwise, use mask-weighted compositing (legacy 70_merge_layers.py):
    iterate layers in manifest order, blending each through its feathered
    mask into a running result starting from BR9.

Layers flagged "drop" in ghost_check.json are excluded.
"""
from __future__ import annotations

import argparse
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


def _load_ghost_decisions(set_dir):
    p = set_dir / "logs" / "ghost_check.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    return {d["feature"]: d["decision"] for d in data.get("decisions", [])}


def _mask_weighted_merge(set_dir, base_bgr, features, sil_a, log):
    masks_dir = set_dir / "masks"
    interm = set_dir / "intermediates"
    result = base_bgr.astype(np.float32).copy()
    for f in features:
        name = f["name"]
        mask_name = f.get("mask", name)
        layer_p = interm / f"layer_{name}_2x.tif"
        mask_p = masks_dir / f"{mask_name}_2x.png"
        if not layer_p.exists():
            log.write(f"  skip {name}: layer missing\n")
            continue
        if not mask_p.exists():
            log.write(f"  skip {name}: mask missing\n")
            continue
        layer = cv2.cvtColor(tifffile.imread(layer_p), cv2.COLOR_RGB2BGR).astype(np.float32)
        mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        mask_a = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigmaX=24.0)
        mask_a = np.clip(mask_a, 0, 1)
        result = result * (1 - mask_a[..., None]) + layer * mask_a[..., None]
        log.write(f"  blended {name:12s}  cov(>0.3)={(mask_a > 0.3).mean()*100:.2f}%\n")
        del layer, mask, mask_a
    # Background outside silhouette stays as base.
    result = result * sil_a[..., None] + base_bgr.astype(np.float32) * (1 - sil_a[..., None])
    return np.clip(result, 0, 255).astype(np.uint8)


def _blur_mertens_merge(set_dir, base_bgr, features, log):
    """Legacy 60_br17 pattern: blur each layer with σ=4 then Mertens-merge."""
    interm = set_dir / "intermediates"
    layers = []
    for f in features:
        p = interm / f"layer_{f['name']}_2x.tif"
        if not p.exists():
            log.write(f"  skip {f['name']}: layer missing\n")
            continue
        l = cv2.cvtColor(tifffile.imread(p), cv2.COLOR_RGB2BGR)
        l_blur = cv2.GaussianBlur(l, (0, 0), sigmaX=4.0)
        layers.append(l_blur)
    if not layers:
        log.write("  blur-mertens: no layers, returning base\n")
        return base_bgr
    layers.insert(0, base_bgr)
    merge = cv2.createMergeMertens()
    out = merge.process(layers)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def main(set_dir, force=False):
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "07_merge_layers")
    try:
        manifest = load_manifest(set_dir)
        if not force and manifest.get("stages", {}).get("07_merge_layers"):
            log.write("07_merge_layers already completed\n")
            print("07_merge_layers already completed; pass --force to re-run", file=sys.stderr)
            return 0

        interm = set_dir / "intermediates"
        masks_dir = set_dir / "masks"
        base_p = interm / "BR9_base_2x.tif"
        if not base_p.exists():
            raise FileNotFoundError(f"{base_p} missing")
        base_bgr = cv2.cvtColor(tifffile.imread(base_p), cv2.COLOR_RGB2BGR)
        H, W = base_bgr.shape[:2]
        sil_full = cv2.imread(str(masks_dir / "silhouette_2x.png"), cv2.IMREAD_GRAYSCALE)
        sil_a = sil_full.astype(np.float32) / 255.0

        features = list(manifest.get("features", []))
        decisions = _load_ghost_decisions(set_dir)
        active = [f for f in features if decisions.get(f["name"], "keep") != "drop"]
        dropped = [f["name"] for f in features if decisions.get(f["name"]) == "drop"]
        if dropped:
            log.write(f"  ghost-check dropped: {dropped}\n")

        # Auto-pick merge strategy.
        is_single_rank_sliced = (
            len(features) == 1
            and bool(features[0].get("rank_slice"))
        )
        strategy = "blur_mertens" if is_single_rank_sliced else "mask_weighted"
        log.write(f"  strategy={strategy} active_layers={len(active)}\n")

        if not active:
            log.write("  no active layers — result is BR9\n")
            result = base_bgr.copy()
        elif strategy == "blur_mertens":
            result = _blur_mertens_merge(set_dir, base_bgr, active, log)
        else:
            result = _mask_weighted_merge(set_dir, base_bgr, active, sil_a, log)

        tif_p = interm / "BR17_merged_2x.tif"
        png_p = interm / "BR17_merged_2x.png"
        jpg_p = interm / "BR17_merged_2x.jpg"
        hq_p = interm / "BR17_merged_2x_hq.jpg"
        tifffile.imwrite(tif_p, cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
                         photometric="rgb", compression="zlib")
        alpha = cv2.GaussianBlur(sil_full.astype(np.float32), (0, 0), sigmaX=1.5)
        alpha = np.clip(alpha, 0, 255).astype(np.uint8)
        rgba = np.dstack([cv2.cvtColor(result, cv2.COLOR_BGR2RGB), alpha])
        write_png_rgba(str(png_p), rgba)
        cv2.imwrite(str(hq_p), result, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(jpg_p), cv2.resize(result, (1200, int(H * 1200 / W)), cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])

        record_stage(manifest, "07_merge_layers",
                     outputs=[str(tif_p), str(png_p), str(jpg_p), str(hq_p)],
                     notes=f"strategy={strategy} active={len(active)} dropped={dropped}")
        save_manifest(set_dir, manifest)
        print(f"OK 07_merge_layers: {strategy}, {len(active)} layers, dropped={dropped}")
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 07_merge_layers: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force))
