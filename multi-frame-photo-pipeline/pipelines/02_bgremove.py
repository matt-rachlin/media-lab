#!/usr/bin/env python3
"""Stage 02: bgremove — RMBG-2.0 per frame + base silhouette + feature masks.

Inputs:
  raw/                          Raw frames (post-rotation; if manifest['rotation']
                                != 0 frames are rotated on read).
  manifest.json                 frames list, classification, features list.

Outputs:
  bgremoved_each/_alpha_only/<stem>.png   Per-frame RMBG alpha masks.
  masks/silhouette.png                    Consensus / Beer-Lambert silhouette (1x).
  masks/<feature>.png                     One per feature in manifest.features
                                          (Hough → chroma fallback → manual ROI).
  logs/02_bgremove.log

Algorithm:
  1. RMBG-2.0 per frame (cached if already present).
  2. Silhouette: if >=5 backlit_white / mid_bg / white_bg frames meet the
     Beer-Lambert criterion (bg_bright - center_bright > 50), use median
     Beer-Lambert alpha. Else fall back to IoU consensus medoid (legacy logic).
  3. Per-feature masks:
       a) If the manifest entry has 'mask_roi' (ellipse spec or polygon),
          materialize it directly (manual ROI override).
       b) Else try Hough (for round features matching mask_name == 'opal').
       c) Else chroma-threshold within the silhouette using OKLab.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

try:
    from tools.shared.manifest import load_manifest, save_manifest, record_stage
    from tools.shared.logging import open_stage_log
    from tools.shared.color import bgr_to_oklab
except Exception:
    # Local fallbacks (see 01_inspect.py for rationale).
    def load_manifest(set_dir): return json.loads((Path(set_dir) / "manifest.json").read_text())
    def save_manifest(set_dir, m): (Path(set_dir) / "manifest.json").write_text(json.dumps(m, indent=2, default=str))
    def record_stage(m, s, outputs, notes=""):
        m.setdefault("stages", {})[s] = {"completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                          "outputs": [str(o) for o in outputs], "notes": notes}
    def open_stage_log(set_dir, stage):
        d = Path(set_dir) / "logs"; d.mkdir(parents=True, exist_ok=True)
        return open(d / f"{stage}.log", "w")
    def bgr_to_oklab(bgr01):
        # Minimal OKLab approximation — only used for chroma masking heuristics.
        # Real implementation lives in tools/shared/color.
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

os.environ.setdefault("HF_HOME", "/tmp/hf-cache")

RAW_EXTS = (".jpeg", ".jpg", ".tif", ".tiff", ".png")


def _read_raw_rotated(p: Path, rotation: int):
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


def _rmbg_per_frame(raw_dir: Path, out_dir: Path, rotation: int, log) -> list:
    """Run RMBG-2.0 on each raw if its mask doesn't yet exist."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in RAW_EXTS:
        paths.extend(raw_dir.glob(f"*{ext}"))
    paths.sort(key=lambda p: p.stem)

    todo = [p for p in paths if not (out_dir / f"{p.stem}.png").exists()]
    masks = [out_dir / f"{p.stem}.png" for p in paths]
    if not todo:
        log.write(f"  RMBG masks already exist for all {len(paths)} frames\n")
        return masks

    import torch
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    log.write(f"  loading briaai/RMBG-2.0 (todo={len(todo)})\n")
    model = AutoModelForImageSegmentation.from_pretrained("briaai/RMBG-2.0", trust_remote_code=True)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    tf = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    for i, p in enumerate(todo):
        bgr = _read_raw_rotated(p, rotation)
        if bgr is None:
            log.write(f"    unreadable {p.name}\n")
            continue
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb, mode="RGB")
        x = tf(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(x)[-1].sigmoid().cpu()
        mask_small = transforms.ToPILImage()(pred[0].squeeze())
        mask = mask_small.resize((w, h), Image.LANCZOS)
        cv2.imwrite(str(out_dir / f"{p.stem}.png"), np.asarray(mask, dtype=np.uint8))
        if i % 10 == 0 or i == len(todo) - 1:
            log.write(f"    [{i+1}/{len(todo)}] {p.stem}\n")
    del model
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    return masks


def _silhouette_consensus(alpha_files: list, log, down_w: int = 1024) -> np.ndarray:
    """IoU medoid silhouette from per-frame RMBG masks (legacy fallback)."""
    bin_masks = {}
    for ap in alpha_files:
        m = cv2.imread(str(ap), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        h, w = m.shape
        s = down_w / w
        bm = cv2.resize(m, (down_w, int(h * s)), cv2.INTER_LINEAR) > 127
        bin_masks[ap.stem] = bm.astype(np.uint8)
    names = sorted(bin_masks.keys())
    n = len(names)
    log.write(f"  computing {n}x{n} IoU matrix\n")
    iou = np.eye(n, dtype=np.float32)
    for i, a in enumerate(names):
        for j in range(i + 1, n):
            inter = int(np.logical_and(bin_masks[a], bin_masks[names[j]]).sum())
            union = int(np.logical_or(bin_masks[a], bin_masks[names[j]]).sum())
            iou[i, j] = iou[j, i] = inter / max(union, 1)
    cluster_idx = None
    for tau in (0.99, 0.985, 0.98, 0.975, 0.97, 0.965, 0.95, 0.9):
        adj = iou >= tau
        peer = adj.sum(axis=1) - 1
        if peer.max() >= min(20, max(2, n // 3)):
            seed = int(peer.argmax())
            cluster_idx = np.where(adj[seed])[0]
            break
    if cluster_idx is None:
        cluster_idx = np.arange(n)
    sub = iou[np.ix_(cluster_idx, cluster_idx)]
    distances = 1.0 - sub
    np.fill_diagonal(distances, 0)
    medoid_local = int(distances.sum(axis=1).argmin())
    medoid_name = names[cluster_idx[medoid_local]]
    log.write(f"  RMBG medoid: {medoid_name}, cluster_size={len(cluster_idx)}\n")
    medoid_path = next(ap for ap in alpha_files if ap.stem == medoid_name)
    return cv2.imread(str(medoid_path), cv2.IMREAD_GRAYSCALE)


def _silhouette_beer_lambert(raw_dir, inventory, rotation, log) -> np.ndarray:
    backlit = [r for r in inventory
               if r.get("category") in ("white_bg", "backlit_white", "mid_bg")
               and (r.get("bg_bright", 0) - r.get("center_bright", 0) > 50)]
    backlit.sort(key=lambda r: -(r["bg_bright"] - r["center_bright"]))
    if len(backlit) < 5:
        return None
    log.write(f"  {len(backlit)} backlit candidates — using Beer-Lambert\n")
    abs_stack = []
    for r in backlit[:18]:
        for ext in RAW_EXTS:
            p = raw_dir / f"{r['stem']}{ext}"
            if p.exists():
                break
        else:
            continue
        bgr = _read_raw_rotated(p, rotation)
        if bgr is None:
            continue
        y = (0.0722 * bgr[..., 0] + 0.7152 * bgr[..., 1] + 0.2126 * bgr[..., 2])
        bm = y > np.percentile(y, 98)
        if bm.sum() < 100:
            continue
        w_ref = float(y[bm].mean())
        if w_ref < 100:
            continue
        t = np.clip(y / w_ref, 0, 1)
        abs_stack.append(1.0 - t)
    if not abs_stack:
        return None
    stack = np.stack(abs_stack, axis=0)
    alpha = (np.median(stack, axis=0) * 255).astype(np.uint8)

    bin_a = (alpha > 127).astype(np.uint8) * 255
    n_lbl, lbl, st, _ = cv2.connectedComponentsWithStats(
        (bin_a > 0).astype(np.uint8), connectivity=4)
    if n_lbl > 1:
        biggest = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
        sil = (lbl == biggest).astype(np.uint8) * 255
    else:
        sil = bin_a
    contours, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(sil)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return cv2.morphologyEx(filled, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


def _hough_circles(silhouette: np.ndarray, mean_bgr: np.ndarray) -> list:
    g = cv2.cvtColor(mean_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(g, (0, 0), sigmaX=3.0)
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.5, minDist=80,
                               param1=80, param2=30, minRadius=30, maxRadius=120)
    if circles is None:
        return []
    out = []
    sb = silhouette > 127
    for cx, cy, r in circles[0]:
        if 0 <= int(cy) < sb.shape[0] and 0 <= int(cx) < sb.shape[1] and sb[int(cy), int(cx)]:
            out.append((float(cx), float(cy), float(r)))
    return out


def _blob_circles(silhouette: np.ndarray, mean_bgr: np.ndarray, log=None) -> list:
    """K1.5: cv2.SimpleBlobDetector for circular features.

    More robust than HoughCircles on features with internal dark marks (carved
    button cross-marks, opal striations). Returns (cx, cy, r) triples filtered
    to those inside the silhouette.
    """
    try:
        from tools.image.detect_features import detect_blobs
    except Exception:
        if log is not None:
            log.write("  blob detector: detect_features import failed\n")
        return []
    # Detect light blobs against dark surround (typical for opals on backlit
    # subjects). Default tuning: 1000–200000 px² covers small opals to medium
    # cabochons at 1x.
    keypoints = detect_blobs(
        mean_bgr,
        min_area=1000.0,
        max_area=200000.0,
        min_circularity=0.6,
        invert=True,
    )
    out = []
    sb = silhouette > 127
    for kp in keypoints:
        cx, cy = kp.pt
        r = float(kp.size) / 2.0
        ci, cj = int(cy), int(cx)
        if 0 <= ci < sb.shape[0] and 0 <= cj < sb.shape[1] and sb[ci, cj]:
            out.append((float(cx), float(cy), float(r)))
    if log is not None:
        log.write(f"  blob detector: found {len(out)} in-silhouette circle(s)\n")
    return out


def _draw_roi(shape, roi_spec) -> np.ndarray:
    """roi_spec: {'ellipse': [cx, cy, rx, ry]} or {'polygon': [[x,y],...]} or
                 {'rect': [x0, y0, x1, y1]}."""
    out = np.zeros(shape, dtype=np.uint8)
    if "ellipse" in roi_spec:
        cx, cy, rx, ry = roi_spec["ellipse"]
        cv2.ellipse(out, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, 255, -1)
    elif "polygon" in roi_spec:
        pts = np.array(roi_spec["polygon"], dtype=np.int32)
        cv2.fillPoly(out, [pts], 255)
    elif "rect" in roi_spec:
        x0, y0, x1, y1 = [int(v) for v in roi_spec["rect"]]
        cv2.rectangle(out, (x0, y0), (x1, y1), 255, -1)
    return out


def _chroma_mask(mean_bgr: np.ndarray, sil_bool: np.ndarray, hue_target=None,
                 hue_tol=0.6, chroma_min=0.05) -> np.ndarray:
    ok = bgr_to_oklab(mean_bgr.astype(np.float32) / 255.0).astype(np.float32)
    a, b = ok[..., 1], ok[..., 2]
    c = np.sqrt(a * a + b * b)
    h = np.arctan2(b, a)
    sel = (c > chroma_min) & sil_bool
    if hue_target is not None:
        hd = np.abs(((h - hue_target + np.pi) % (2 * np.pi)) - np.pi)
        sel &= hd < hue_tol
    return sel.astype(np.uint8) * 255


def main(set_dir, force=False):
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "02_bgremove")
    try:
        manifest = load_manifest(set_dir)
        if not force and manifest.get("stages", {}).get("02_bgremove"):
            log.write("02_bgremove already completed\n")
            print("02_bgremove already completed; pass --force to re-run", file=sys.stderr)
            return 0

        rotation = int(manifest.get("rotation", 0))
        raw_dir = set_dir / "raw"
        out_alpha = set_dir / "bgremoved_each" / "_alpha_only"
        masks_dir = set_dir / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)

        log.write(f"rotation={rotation}\n")
        masks = _rmbg_per_frame(raw_dir, out_alpha, rotation, log)
        existing = [p for p in masks if p.exists()]
        log.write(f"  {len(existing)} RMBG alpha files\n")

        # Silhouette
        inv = json.loads((set_dir / "stats" / "inventory.json").read_text())["per_frame"] \
            if (set_dir / "stats" / "inventory.json").exists() else []
        sil = _silhouette_beer_lambert(raw_dir, inv, rotation, log)
        if sil is None:
            log.write("  falling back to RMBG IoU medoid\n")
            sil = _silhouette_consensus(existing, log)

        sil_soft = cv2.GaussianBlur(sil.astype(np.float32), (0, 0), sigmaX=1.5)
        sil_soft = np.clip(sil_soft, 0, 255).astype(np.uint8)
        sil_path = masks_dir / "silhouette.png"
        cv2.imwrite(str(sil_path), sil_soft)
        log.write(f"  silhouette coverage(>127)={(sil_soft > 127).mean()*100:.2f}%\n")

        # Build a mean image (for Hough + chroma) from a small sample.
        sample = existing[:min(20, len(existing))]
        mean_acc, n_acc = None, 0
        for ap in sample:
            stem = ap.stem
            for ext in RAW_EXTS:
                rp = raw_dir / f"{stem}{ext}"
                if rp.exists():
                    break
            else:
                continue
            bgr = _read_raw_rotated(rp, rotation)
            if bgr is None:
                continue
            if mean_acc is None:
                mean_acc = bgr.astype(np.float32)
                n_acc = 1
            else:
                if bgr.shape == mean_acc.shape:
                    mean_acc += bgr.astype(np.float32)
                    n_acc += 1
        mean_bgr = (mean_acc / max(n_acc, 1)).astype(np.uint8) if mean_acc is not None else None

        sil_bool = sil_soft > 127

        # Per-feature masks (from manifest).
        features = manifest.get("features", [])
        produced = []
        for f in features:
            name = f["name"]
            mask_name = f.get("mask", name)
            out_p = masks_dir / f"{mask_name}.png"
            if out_p.exists() and not force:
                log.write(f"  feature {name}: mask already exists at {out_p.name}\n")
                produced.append(str(out_p))
                continue
            roi_spec = f.get("mask_roi")
            if roi_spec:
                # Manual ROI override.
                m = _draw_roi(sil_soft.shape, roi_spec)
                m = (m.astype(bool) & sil_bool).astype(np.uint8) * 255
                m = cv2.GaussianBlur(m, (0, 0), sigmaX=f.get("feather_sigma", 20.0))
                cv2.imwrite(str(out_p), m)
                f["mask_source"] = "manual"
                log.write(f"  feature {name}: manual ROI written -> {out_p.name}\n")
            elif mask_name == "opal" and mean_bgr is not None:
                # K1.5: try SimpleBlobDetector → Hough → chroma → manual.
                circles = _blob_circles(sil_soft, mean_bgr, log=log)
                detect_via = "blob"
                if not circles:
                    circles = _hough_circles(sil_soft, mean_bgr)
                    detect_via = "hough" if circles else "none"
                m = np.zeros_like(sil_soft, dtype=np.float32)
                if circles:
                    for cx, cy, r in circles[:2]:
                        cv2.circle(m, (int(cx), int(cy)), int(r * 0.92), 1.0, -1)
                    m = cv2.GaussianBlur(m, (0, 0), sigmaX=5.0)
                    cv2.imwrite(str(out_p), np.clip(m * 255, 0, 255).astype(np.uint8))
                    f["mask_source"] = detect_via
                    log.write(f"  feature {name}: {detect_via} found {len(circles)} circle(s)\n")
                else:
                    # Chroma fallback (high-chroma blob within silhouette).
                    cm = _chroma_mask(mean_bgr, sil_bool, chroma_min=0.1)
                    cm = cv2.GaussianBlur(cm, (0, 0), sigmaX=20.0)
                    cv2.imwrite(str(out_p), cm)
                    f["mask_source"] = "chroma"
                    log.write(f"  feature {name}: chroma fallback\n")
            elif mean_bgr is not None:
                # Generic chroma-threshold mask (no hue target — caller may
                # override later via manual ROI).
                cm = _chroma_mask(mean_bgr, sil_bool,
                                  hue_target=f.get("hue_target"),
                                  hue_tol=f.get("hue_tol", 0.6),
                                  chroma_min=f.get("chroma_min", 0.05))
                cm = cv2.GaussianBlur(cm, (0, 0), sigmaX=f.get("feather_sigma", 20.0))
                cv2.imwrite(str(out_p), cm)
                f["mask_source"] = "chroma"
                log.write(f"  feature {name}: chroma mask\n")
            else:
                log.write(f"  feature {name}: SKIP (no mean image, no manual roi)\n")
                continue
            produced.append(str(out_p))

        record_stage(manifest, "02_bgremove",
                     outputs=[str(sil_path)] + produced,
                     notes=f"silhouette + {len(produced)} feature masks")
        manifest["features"] = features
        save_manifest(set_dir, manifest)
        print(f"OK 02_bgremove: silhouette + {len(produced)} feature masks")
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 02_bgremove: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force))
