#!/usr/bin/env python3
"""Stage 04b (CANDIDATE): Drizzle 2x multi-frame super-resolution.

Alternative to ``04_upscale.py``. Uses the per-frame ECC affine matrices from
``logs/align_refined.json`` to shift-and-accumulate aligned sub-pixel frames
onto a 2x output grid. This is the classical Drizzle algorithm (Fruchter &
Hook 2002) that astronomers use for HST mosaics. Not AI — it is the same
linear pixel redistribution math.

STATUS: EXPERIMENTAL CANDIDATE. Do not promote to canonical until the
``drizzle_vs_lanczos`` experiment shows a measurable improvement in
frequency-domain energy / sharpness over the Lanczos default.

Inputs (same as 04_upscale.py):
  warped_refined/visible/<stem>.tif     1x ECC+refined frames.
  masks/silhouette.png                  Base silhouette.
  masks/<feature>.png                   One per manifest feature.
  logs/align_refined.json               Kept list + per-frame {dx, dy}.
  logs/align_strict.json                Per-frame strict ECC warps (for the
                                        affine seed used by Drizzle).

Outputs:
  warped_refined/upscaled_2x_drizzle/<stem>.tif   Per-frame 2x drizzled.
                                                  (Optional — if --per-frame
                                                  is set; default is a single
                                                  combined mosaic.)
  intermediates/drizzle_combined_2x.tif           Combined 2x stack drizzle.
  masks/silhouette_2x.png                         2x operational silhouette
                                                  (Lanczos — masks do not
                                                  drizzle).
  masks/<feature>_2x.png                          Per-feature 2x masks.

Dependencies:
  pip install drizzle    # https://pypi.org/project/drizzle/  (stsci)

If the ``drizzle`` package is missing, this script logs the install hint and
exits with code 3 (so callers can detect & fall back to ``04_upscale.py``).

CLI matches ``04_upscale.py``:
  python 04b_drizzle.py --set-dir <PATH> [--force] [--pixfrac 0.7]
                       [--kernel square|gaussian|turbo|lanczos2|lanczos3]
                       [--per-frame]

``--pixfrac`` is the Drizzle drop-size parameter (1.0 = full pixel; smaller
values sharpen at the cost of coverage gaps; the Fruchter-Hook recommended
default for 2x is 0.7-0.8).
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


def _have_drizzle():
    try:
        import drizzle  # noqa: F401
        return True
    except Exception:
        return False


def _drizzle_one_channel(frames_1x, shifts, out_h, out_w, pixfrac, kernel, log):
    """Drizzle one color channel.

    frames_1x : list[np.ndarray (H, W) float32 in [0,1]]
    shifts    : list[(dx, dy)] per-frame sub-pixel offset to the reference grid
                in input-pixel units.
    out_h, out_w : output grid (2x of input).

    Returns: combined out (out_h, out_w) float32 in [0,1].
    """
    from drizzle.resample import Drizzle

    drz = Drizzle(out_shape=(out_h, out_w), kernel=kernel, fillval=0.0,
                  pixfrac=pixfrac)
    H, W = frames_1x[0].shape
    # Linear map (input pixel) -> (output pixel) for 2x:
    # x_out = 2 * x_in - 2*dx ; y_out = 2 * y_in - 2*dy
    # drizzle.resample uses a pixmap of shape (H, W, 2) = (x_out, y_out).
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float64),
                         np.arange(H, dtype=np.float64))
    for f, (dx, dy) in zip(frames_1x, shifts):
        pixmap = np.empty((H, W, 2), dtype=np.float64)
        pixmap[..., 0] = 2.0 * xs - 2.0 * dx
        pixmap[..., 1] = 2.0 * ys - 2.0 * dy
        # weight = ones (could be silhouette mask in future)
        drz.add_image(f.astype(np.float64), pixmap)
    return drz.out_img.astype(np.float32)


def _drizzle_stack(frames, shifts, pixfrac, kernel, log):
    """Drizzle all 3 BGR channels of a stack to 2x.

    frames : list[np.ndarray (H, W, 3) uint8]
    shifts : list[(dx, dy)] per-frame sub-pixel offsets

    Returns: (H*2, W*2, 3) uint8.
    """
    H, W = frames[0].shape[:2]
    out_h, out_w = H * 2, W * 2
    out = np.empty((out_h, out_w, 3), dtype=np.float32)
    for c in range(3):
        chans = [f[..., c].astype(np.float32) / 255.0 for f in frames]
        out[..., c] = _drizzle_one_channel(chans, shifts, out_h, out_w,
                                           pixfrac, kernel, log)
        log.write(f"    channel {c} drizzled\n")
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def main(set_dir, force=False, pixfrac=0.7, kernel="square", per_frame=False):
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "04b_drizzle")
    try:
        if not _have_drizzle():
            log.write("ERROR drizzle package not installed.\n"
                      "  install: pip install drizzle\n"
                      "  see: https://pypi.org/project/drizzle/\n")
            print("FAIL 04b_drizzle: drizzle not installed (pip install drizzle)",
                  file=sys.stderr)
            return 3

        manifest = load_manifest(set_dir)
        if not force and manifest.get("stages", {}).get("04b_drizzle"):
            log.write("04b_drizzle already completed\n")
            print("04b_drizzle already completed; pass --force to re-run",
                  file=sys.stderr)
            return 0

        warped = set_dir / "warped_refined" / "visible"
        drizzled_dir = set_dir / "warped_refined" / "upscaled_2x_drizzle"
        if per_frame:
            drizzled_dir.mkdir(parents=True, exist_ok=True)
        interm = set_dir / "intermediates"
        interm.mkdir(parents=True, exist_ok=True)
        masks_dir = set_dir / "masks"

        refined = json.loads((set_dir / "logs" / "align_refined.json").read_text())
        kept = refined["kept"]
        shifts_by_name = {r["name"]: (float(r["dx"]), float(r["dy"]))
                          for r in refined.get("refined", [])}

        log.write(f"  pixfrac={pixfrac} kernel={kernel} per_frame={per_frame}\n")
        log.write(f"  drizzling {len(kept)} frames\n")

        # Load all kept frames.
        frames, shifts, names = [], [], []
        for name in kept:
            src = warped / f"{name}.tif"
            if not src.exists():
                log.write(f"    skip missing {name}\n")
                continue
            bgr = cv2.cvtColor(tifffile.imread(src), cv2.COLOR_RGB2BGR)
            frames.append(bgr)
            shifts.append(shifts_by_name.get(name, (0.0, 0.0)))
            names.append(name)
        if not frames:
            raise RuntimeError("no input frames to drizzle")

        H, W = frames[0].shape[:2]
        log.write(f"  input shape ({H}, {W}), output ({H*2}, {W*2})\n")

        if per_frame:
            # One drizzle per frame (single frame at 2x, but with the kernel
            # smoothing applied — useful for downstream Mertens fusion at 2x).
            for f, (dx, dy), name in zip(frames, shifts, names):
                dst = drizzled_dir / f"{name}.tif"
                if dst.exists() and not force:
                    continue
                one = _drizzle_stack([f], [(dx, dy)], pixfrac, kernel, log)
                tifffile.imwrite(dst, cv2.cvtColor(one, cv2.COLOR_BGR2RGB),
                                 photometric="rgb", compression="zlib")
                log.write(f"    per-frame {name}\n")
                del one

        combined = _drizzle_stack(frames, shifts, pixfrac, kernel, log)
        combined_p = interm / "drizzle_combined_2x.tif"
        tifffile.imwrite(combined_p, cv2.cvtColor(combined, cv2.COLOR_BGR2RGB),
                         photometric="rgb", compression="zlib")
        log.write(f"  combined -> {combined_p.name}\n")

        # Upscale masks via Lanczos (masks don't drizzle).
        operational_sil = manifest.get("operational_silhouette", "silhouette.png")
        produced = []
        for name in [operational_sil]:
            src_p = masks_dir / name
            if not src_p.exists():
                src_p = masks_dir / "silhouette.png"
            m = cv2.imread(str(src_p), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise RuntimeError(f"failed to read silhouette {src_p}")
            mh, mw = m.shape
            m_2x = cv2.resize(m, (mw * 2, mh * 2), interpolation=cv2.INTER_LANCZOS4)
            out_p = masks_dir / "silhouette_2x.png"
            cv2.imwrite(str(out_p), m_2x)
            produced.append(str(out_p))

        for f in manifest.get("features", []):
            mname = f.get("mask", f["name"])
            src_p = masks_dir / f"{mname}.png"
            if not src_p.exists():
                continue
            m = cv2.imread(str(src_p), cv2.IMREAD_GRAYSCALE)
            mh, mw = m.shape
            m_2x = cv2.resize(m, (mw * 2, mh * 2), interpolation=cv2.INTER_LANCZOS4)
            out_p = masks_dir / f"{mname}_2x.png"
            cv2.imwrite(str(out_p), m_2x)
            produced.append(str(out_p))

        record_stage(manifest, "04b_drizzle",
                     outputs=[str(combined_p), *produced],
                     notes=f"drizzle pixfrac={pixfrac} kernel={kernel} "
                           f"n_frames={len(frames)} per_frame={per_frame}")
        save_manifest(set_dir, manifest)
        print(f"OK 04b_drizzle: {len(frames)} frames -> {combined_p.name}")
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 04b_drizzle: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--pixfrac", type=float, default=0.7,
                    help="Drizzle drop size (0.5-1.0; smaller = sharper). Default 0.7.")
    ap.add_argument("--kernel", default="square",
                    choices=["square", "gaussian", "turbo", "lanczos2", "lanczos3"],
                    help="Drizzle kernel.")
    ap.add_argument("--per-frame", action="store_true",
                    help="Also write per-frame 2x drizzled outputs.")
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force, pixfrac=args.pixfrac,
                  kernel=args.kernel, per_frame=args.per_frame))
