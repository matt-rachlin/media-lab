#!/usr/bin/env python3
"""Stage 04: upscale — 2x Lanczos of refined-kept frames + silhouette + feature masks.

Inputs:
  warped_refined/visible/<stem>.tif   1x ECC+refined frames.
  masks/silhouette.png                Base silhouette (or silhouette_union.png
                                      if drift-check triggered).
  masks/<feature>.png                 One per manifest feature.
  logs/align_refined.json             Kept list.

Outputs:
  warped_refined/upscaled_2x/<stem>.tif      2x frames.
  masks/silhouette_2x.png                    2x operational silhouette.
  masks/<feature>_2x.png                     One per feature.

Notes:
  * No skip rule (empirically there is none — see audit Q3). All refined-kept
    frames are unconditionally upscaled regardless of stack size.
  * TODO: at ~24MP × 2x × N≈50 frames, the working set can exceed VRAM.
    A tiled 2x Lanczos pass via cv2.resize on quadrant tiles would let us
    skip the whole-frame allocation; not implemented because no run yet has
    actually OOMed at this stage. Add when first OOM lands.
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
    from tools.shared.notify import notify_long_task_complete
except Exception:  # noqa: BLE001
    def notify_long_task_complete(task, duration_sec, outcome="ok", extra=None):
        return None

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


def main(set_dir, force=False):
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "04_upscale")
    _start_mono = time.monotonic()
    try:
        manifest = load_manifest(set_dir)
        if not force and manifest.get("stages", {}).get("04_upscale"):
            log.write("04_upscale already completed\n")
            print("04_upscale already completed; pass --force to re-run", file=sys.stderr)
            return 0

        warped = set_dir / "warped_refined" / "visible"
        upscaled = set_dir / "warped_refined" / "upscaled_2x"
        upscaled.mkdir(parents=True, exist_ok=True)
        masks_dir = set_dir / "masks"

        refined = json.loads((set_dir / "logs" / "align_refined.json").read_text())
        kept = refined["kept"]
        log.write(f"  upscaling {len(kept)} frames\n")

        for i, name in enumerate(kept):
            src = warped / f"{name}.tif"
            dst = upscaled / f"{name}.tif"
            if dst.exists() and not force:
                continue
            if not src.exists():
                log.write(f"    skip missing {name}\n")
                continue
            bgr = cv2.cvtColor(tifffile.imread(src), cv2.COLOR_RGB2BGR)
            h, w = bgr.shape[:2]
            bgr_2x = cv2.resize(bgr, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
            tifffile.imwrite(dst, cv2.cvtColor(bgr_2x, cv2.COLOR_BGR2RGB),
                             photometric="rgb", compression="zlib")
            if i % 5 == 0 or i == len(kept) - 1:
                log.write(f"    [{i+1}/{len(kept)}] {name}\n")
            del bgr, bgr_2x

        # Silhouette + feature masks
        operational_sil = manifest.get("operational_silhouette", "silhouette.png")
        produced = []
        for name in [operational_sil]:
            src_p = masks_dir / name
            if not src_p.exists():
                log.write(f"    silhouette {name} missing — using silhouette.png\n")
                src_p = masks_dir / "silhouette.png"
            m = cv2.imread(str(src_p), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise RuntimeError(f"failed to read silhouette {src_p}")
            h, w = m.shape
            m_2x = cv2.resize(m, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
            out_p = masks_dir / "silhouette_2x.png"
            cv2.imwrite(str(out_p), m_2x)
            produced.append(str(out_p))
            log.write(f"    upscaled silhouette -> {out_p.name} {m_2x.shape}\n")

        for f in manifest.get("features", []):
            mname = f.get("mask", f["name"])
            src_p = masks_dir / f"{mname}.png"
            if not src_p.exists():
                log.write(f"    feature mask missing {src_p.name}\n")
                continue
            m = cv2.imread(str(src_p), cv2.IMREAD_GRAYSCALE)
            h, w = m.shape
            m_2x = cv2.resize(m, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
            out_p = masks_dir / f"{mname}_2x.png"
            cv2.imwrite(str(out_p), m_2x)
            produced.append(str(out_p))

        record_stage(manifest, "04_upscale",
                     outputs=[str(upscaled), *produced],
                     notes=f"{len(kept)} frames upscaled")
        save_manifest(set_dir, manifest)
        print(f"OK 04_upscale: {len(kept)} frames + {len(produced)} masks")
        notify_long_task_complete(
            task=f"04_upscale {set_dir.parent.name}/{set_dir.name}",
            duration_sec=time.monotonic() - _start_mono,
            outcome="ok",
            extra=f"{len(kept)} frames",
        )
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 04_upscale: {e}", file=sys.stderr)
        notify_long_task_complete(
            task=f"04_upscale {set_dir.parent.name}/{set_dir.name}",
            duration_sec=time.monotonic() - _start_mono,
            outcome="fail",
            extra=str(e)[:120],
        )
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force))
