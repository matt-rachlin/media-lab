#!/usr/bin/env python3
"""Stage 08: final grade — region-aware OKLCh saturation + sine S-curve.

Inputs:
  intermediates/BR17_merged_2x.tif    Merged composite.
  masks/silhouette_2x.png             Silhouette.
  masks/opal_2x.png                   Opal mask (optional).
  manifest.json                       'final_grade' parameters.

Outputs:
  intermediates/BR18_color_boost.tif
  intermediates/BR18_color_boost.png
  intermediates/BR18_color_boost.jpg
  intermediates/BR18_color_boost_hq.jpg

Behavior (legacy 61_br18_color_boost.py, trimmed):
  * Per-pixel chroma boost:
      base 1.0 outside silhouette
      base 1+chroma_boost_base in subject
      +chroma_boost_painted in painted (high-chroma, non-opal) regions
    clipped at 1.30.
  * Mild S-curve via Y in YCrCb (sine-modulated, subject only).
  * NO sharpening, NO vignette here — those belong to stage 05.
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
    from tools.shared.color import bgr_to_oklab, oklab_to_bgr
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

    def _srgb_to_lin(x):
        return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

    def _lin_to_srgb(x):
        x = np.clip(x, 0, 1)
        return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1 / 2.4)) - 0.055)

    def bgr_to_oklab(bgr01):
        srgb = bgr01[..., ::-1]
        lin = _srgb_to_lin(srgb)
        l = 0.4122214708 * lin[..., 0] + 0.5363325363 * lin[..., 1] + 0.0514459929 * lin[..., 2]
        m_ = 0.2119034982 * lin[..., 0] + 0.6806995451 * lin[..., 1] + 0.1073969566 * lin[..., 2]
        s = 0.0883024619 * lin[..., 0] + 0.2817188376 * lin[..., 1] + 0.6299787005 * lin[..., 2]
        l_, m__, s_ = np.cbrt(l), np.cbrt(m_), np.cbrt(s)
        L = 0.2104542553 * l_ + 0.7936177850 * m__ - 0.0040720468 * s_
        a = 1.9779984951 * l_ - 2.4285922050 * m__ + 0.4505937099 * s_
        b = 0.0259040371 * l_ + 0.7827717662 * m__ - 0.8086757660 * s_
        return np.stack([L, a, b], axis=-1)

    def oklab_to_bgr(lab):
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
        m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
        s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
        r = 4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_
        g = -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_
        b_ = -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_
        rgb = np.stack([_lin_to_srgb(r), _lin_to_srgb(g), _lin_to_srgb(b_)], axis=-1)
        return rgb[..., ::-1]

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

STRIP = 256


def main(set_dir, force=False):
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "08_final_grade")
    try:
        manifest = load_manifest(set_dir)
        if not force and manifest.get("stages", {}).get("08_final_grade"):
            log.write("08_final_grade already completed\n")
            print("08_final_grade already completed; pass --force to re-run", file=sys.stderr)
            return 0

        # Schema places tunables under settings.final_grade; tolerate legacy
        # top-level placement too.
        fg = (
            manifest.get("settings", {}).get("final_grade")
            or manifest.get("final_grade", {})
        )
        boost_base = float(fg.get("chroma_boost_base", 0.15))
        boost_painted = float(fg.get("chroma_boost_painted", 0.10))
        s_strength = float(fg.get("s_curve_strength", 0.10))
        log.write(f"  boost_base={boost_base} boost_painted={boost_painted} s_curve={s_strength}\n")

        interm = set_dir / "intermediates"
        masks_dir = set_dir / "masks"
        src_p = interm / "BR17_merged_2x.tif"
        if not src_p.exists():
            raise FileNotFoundError(f"{src_p} missing — run 07_merge_layers first")
        src = cv2.cvtColor(tifffile.imread(src_p), cv2.COLOR_RGB2BGR)
        H, W = src.shape[:2]
        sil_full = cv2.imread(str(masks_dir / "silhouette_2x.png"), cv2.IMREAD_GRAYSCALE)
        sil_a = sil_full.astype(np.float32) / 255.0
        sil = sil_full > 127
        opal_full = cv2.imread(str(masks_dir / "opal_2x.png"), cv2.IMREAD_GRAYSCALE)
        opal_bool = (opal_full > 100) if opal_full is not None else np.zeros_like(sil, dtype=bool)

        # Build chroma map and painted region
        chroma = np.empty((H, W), dtype=np.float32)
        for s_idx in range((H + STRIP - 1) // STRIP):
            y0 = s_idx * STRIP
            y1 = min((s_idx + 1) * STRIP, H)
            ok = bgr_to_oklab(src[y0:y1].astype(np.float32) / 255.0).astype(np.float32)
            chroma[y0:y1] = np.sqrt(ok[..., 1] ** 2 + ok[..., 2] ** 2)
        painted_mask = (chroma > 0.05) & sil & (~opal_bool)
        painted_soft = cv2.GaussianBlur(painted_mask.astype(np.float32), (0, 0), sigmaX=15.0)
        painted_soft = np.clip(painted_soft, 0, 1)

        boost_map = (1.0 + boost_base) * sil_a + 1.0 * (1 - sil_a)
        boost_map += boost_painted * painted_soft
        boost_map = np.clip(boost_map, 1.0, 1.0 + boost_base + boost_painted + 0.05)
        log.write(f"  boost subject mean={boost_map[sil].mean():.3f} painted={boost_map[painted_mask].mean():.3f}\n")

        boosted = np.empty_like(src)
        for s_idx in range((H + STRIP - 1) // STRIP):
            y0 = s_idx * STRIP
            y1 = min((s_idx + 1) * STRIP, H)
            ok = bgr_to_oklab(src[y0:y1].astype(np.float32) / 255.0).astype(np.float32)
            L_, a_, b_ = ok[..., 0], ok[..., 1], ok[..., 2]
            C = np.sqrt(a_ * a_ + b_ * b_)
            h = np.arctan2(b_, a_)
            C_new = C * boost_map[y0:y1]
            a_new = C_new * np.cos(h); b_new = C_new * np.sin(h)
            new_ok = np.stack([L_, a_new, b_new], axis=-1).astype(np.float32)
            boosted[y0:y1] = np.clip(oklab_to_bgr(new_ok) * 255.0, 0, 255).astype(np.uint8)
        result = boosted

        # S-curve, subject only
        ycc = cv2.cvtColor(result, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y = ycc[..., 0] / 255.0
        delta = s_strength * np.sin(np.pi * y) * (2 * y - 1) * 0.5
        y_new = np.clip(y + delta, 0, 1)
        ycc[..., 0] = np.where(sil, y_new * 255.0, ycc[..., 0])
        result = cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)

        tif_p = interm / "BR18_color_boost.tif"
        png_p = interm / "BR18_color_boost.png"
        jpg_p = interm / "BR18_color_boost.jpg"
        hq_p = interm / "BR18_color_boost_hq.jpg"
        tifffile.imwrite(tif_p, cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
                         photometric="rgb", compression="zlib")
        alpha = cv2.GaussianBlur(sil_full.astype(np.float32), (0, 0), sigmaX=1.5)
        alpha = np.clip(alpha, 0, 255).astype(np.uint8)
        rgba = np.dstack([cv2.cvtColor(result, cv2.COLOR_BGR2RGB), alpha])
        write_png_rgba(str(png_p), rgba)
        cv2.imwrite(str(hq_p), result, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(jpg_p), cv2.resize(result, (1200, int(H * 1200 / W)), cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])

        record_stage(manifest, "08_final_grade",
                     outputs=[str(tif_p), str(png_p), str(jpg_p), str(hq_p)],
                     notes=f"boost={boost_base}+painted={boost_painted} s={s_strength}")
        save_manifest(set_dir, manifest)
        print(f"OK 08_final_grade: -> {tif_p}")
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 08_final_grade: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force))
