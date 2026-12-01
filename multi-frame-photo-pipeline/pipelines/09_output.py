#!/usr/bin/env python3
"""Stage 09: output — assemble final deliverables under final/.

Inputs:
  intermediates/BR18_color_boost.tif   The graded composite.
  masks/silhouette_2x.png              Alpha source.
  manifest.json                        piece + set names.

Outputs:
  final/<piece>_<set>_BR18.tif         16-bit-friendly TIF (RGB).
  final/<piece>_<set>_BR18.png         RGBA PNG.
  final/<piece>_<set>_BR18.jpg         1200-wide preview JPG (Q92).
  final/<piece>_<set>_BR18_hq.jpg      Full-resolution JPG (Q95).

Updates manifest['outputs'] with the four paths (relative to set-dir).
"""
from __future__ import annotations

import argparse
import json
import re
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
    from tools.shared.io import write_png_rgba, write_image_tagged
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

    write_image_tagged = None  # type: ignore


# Canonical ICC profile per docs/color_policy.md. Resolved at runtime from
# the workspace data/ tree.
_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ICC_PROFILE = _WORKSPACE_ROOT / "data" / "icc" / "sRGB_v4_ICC_preference.icc"
DEFAULT_ICC_DESCRIPTION = "sRGB v4 ICC preference"


def _sanitize(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_") or "set"


def main(set_dir, force=False):
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "09_output")
    try:
        manifest = load_manifest(set_dir)
        if not force and manifest.get("stages", {}).get("09_output"):
            log.write("09_output already completed\n")
            print("09_output already completed; pass --force to re-run", file=sys.stderr)
            return 0

        interm = set_dir / "intermediates"
        masks_dir = set_dir / "masks"
        src_p = interm / "BR18_color_boost.tif"
        if not src_p.exists():
            raise FileNotFoundError(f"{src_p} missing — run 08_final_grade first")
        src = cv2.cvtColor(tifffile.imread(src_p), cv2.COLOR_RGB2BGR)
        H, W = src.shape[:2]
        sil_full = cv2.imread(str(masks_dir / "silhouette_2x.png"), cv2.IMREAD_GRAYSCALE)

        piece = _sanitize(manifest.get("piece") or set_dir.parent.name)
        set_name = _sanitize(manifest.get("set") or set_dir.name)
        stem = f"{piece}_{set_name}_BR18"

        final_dir = set_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        tif_p = final_dir / f"{stem}.tif"
        png_p = final_dir / f"{stem}.png"
        jpg_p = final_dir / f"{stem}.jpg"
        hq_p = final_dir / f"{stem}_hq.jpg"

        src_rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
        alpha = cv2.GaussianBlur(sil_full.astype(np.float32), (0, 0), sigmaX=1.5)
        alpha = np.clip(alpha, 0, 255).astype(np.uint8)
        rgba = np.dstack([src_rgb, alpha])
        preview_rgb = cv2.resize(
            src_rgb, (1200, int(H * 1200 / W)), interpolation=cv2.INTER_AREA
        )

        icc_path = DEFAULT_ICC_PROFILE
        color_profile_label = DEFAULT_ICC_DESCRIPTION
        if write_image_tagged is not None and icc_path.exists():
            write_image_tagged(tif_p, src_rgb, icc_path)
            write_image_tagged(png_p, rgba, icc_path)
            write_image_tagged(hq_p, src_rgb, icc_path, quality=95)
            write_image_tagged(jpg_p, preview_rgb, icc_path, quality=92)
            log.write(f"  embedded ICC profile: {icc_path}\n")
        else:
            if write_image_tagged is None:
                log.write("  write_image_tagged unavailable; writing untagged outputs\n")
            else:
                log.write(f"  ICC profile missing ({icc_path}); writing untagged outputs\n")
            color_profile_label = "untagged sRGB"
            tifffile.imwrite(tif_p, src_rgb, photometric="rgb", compression="zlib")
            write_png_rgba(str(png_p), rgba)
            cv2.imwrite(str(hq_p), src, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(jpg_p),
                        cv2.resize(src, (1200, int(H * 1200 / W)), cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])

        # Schema-canonical keys (see manifest_schema.json -> outputs).
        manifest["outputs"] = {
            "final_tif": str(tif_p.relative_to(set_dir)),
            "final_png": str(png_p.relative_to(set_dir)),
            "final_hq_jpg": str(hq_p.relative_to(set_dir)),
            "preview_jpg": str(jpg_p.relative_to(set_dir)),
            "color_profile": color_profile_label,
        }
        record_stage(manifest, "09_output",
                     outputs=[str(tif_p), str(png_p), str(jpg_p), str(hq_p)],
                     notes=f"{stem}")
        save_manifest(set_dir, manifest)
        log.write(f"  wrote 4 deliverables under {final_dir}\n")
        print(f"OK 09_output: {stem}.{{tif,png,jpg,_hq.jpg}}")
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 09_output: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force))
