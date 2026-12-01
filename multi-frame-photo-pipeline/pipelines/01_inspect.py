#!/usr/bin/env python3
"""Stage 01: inspect — inventory + classify frames + write initial manifest.

Inputs (relative to ``--set-dir``):
  raw/                          Raw camera JPEGs/TIFs (or symlinks).

Outputs:
  manifest.json                 Frames list, classification, rotation, features list.
  logs/01_inspect.log           Stage log.
  stats/inventory.json          Per-frame classification metrics.

Decisions made here:
  * Per-frame category in {dark_bg, mid_bg, colored_light, uv, white_bg, backlit_white}.
    Logic mirrors legacy 02_pipeline.py STAGE 1 (no thresholds touched).
  * Rotation: pulled from manifest if present, else heuristic — assumes 0 by
    default. Use ``--rotation 180`` (or set in manifest) to override.
  * Features list: pulled from manifest if already present. If absent and
    ``--features`` is not supplied, stage exits 0 with a TODO note. (Feature
    enumeration is intentionally manual unless a future autoenum is wired in.)

Run as:
    python 01_inspect.py --set-dir pieces/<piece>/<set>/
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

try:
    from tools.shared.manifest import load_manifest, save_manifest, record_stage
    from tools.shared.logging import open_stage_log
except Exception:
    # Fallback so the file is importable / runnable before tools/shared/ exists.
    def load_manifest(set_dir: Path) -> dict:
        mp = set_dir / "manifest.json"
        if mp.exists():
            return json.loads(mp.read_text())
        return {"piece": set_dir.parent.name, "set": set_dir.name, "version": "v1"}

    def save_manifest(set_dir: Path, manifest: dict) -> None:
        (set_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    def record_stage(manifest: dict, stage: str, outputs: list, notes: str = "") -> None:
        manifest.setdefault("stages", {})[stage] = {
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "outputs": [str(o) for o in outputs],
            "notes": notes,
        }

    def open_stage_log(set_dir: Path, stage: str):
        log_dir = set_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        return open(log_dir / f"{stage}.log", "w")


RAW_EXTS = (".jpeg", ".jpg", ".JPEG", ".JPG", ".tif", ".tiff", ".TIF", ".TIFF", ".png", ".PNG")


def _classify_frame(bgr: np.ndarray) -> dict:
    """Classify one frame using the same metric set as legacy 02_pipeline.

    Returns a dict with category + the per-frame metrics so downstream stages
    can re-decide if thresholds need tweaking.
    """
    h, w = bgr.shape[:2]
    patch = 96
    corners = [
        bgr[0:patch, 0:patch],
        bgr[0:patch, w - patch:w],
        bgr[h - patch:h, 0:patch],
        bgr[h - patch:h, w - patch:w],
    ]
    corner = np.concatenate([c.reshape(-1, 3) for c in corners], axis=0)
    bg_mean = corner.mean(axis=0)
    bg_bright = float(bg_mean.mean())
    cy, cx = h // 2, w // 2
    cr = min(h, w) // 4
    center_mean = bgr[cy - cr:cy + cr, cx - cr:cx + cr].reshape(-1, 3).mean(axis=0)
    center_bright = float(center_mean.mean())
    whole_mean = bgr.reshape(-1, 3).astype(np.float32).mean(axis=0)
    b_dom = float(whole_mean[0] / max(whole_mean[1], whole_mean[2], 1))
    is_uv = b_dom > 1.25
    is_backlit_white = bg_bright > 150 and center_bright < bg_bright * 0.55 and not is_uv
    is_white_bg = bg_bright > 120 and not is_backlit_white and not is_uv
    is_dark_bg = bg_bright < 65 and not is_uv
    cast_b = float(corner.mean(axis=0)[0] - corner.mean(axis=0)[1])
    cast_r = float(corner.mean(axis=0)[2] - corner.mean(axis=0)[1])
    is_colored = (abs(cast_b) > 15 or abs(cast_r) > 15) and not is_uv and not is_backlit_white

    if is_uv:
        cat = "uv"
    elif is_backlit_white:
        cat = "backlit_white"
    elif is_white_bg:
        cat = "white_bg"
    elif is_dark_bg:
        cat = "dark_bg"
    elif is_colored:
        cat = "colored_light"
    else:
        cat = "mid_bg"

    return {
        "category": cat,
        "bg_bright": bg_bright,
        "center_bright": center_bright,
        "b_dominance": b_dom,
        "cast_b": cast_b,
        "cast_r": cast_r,
    }


def _find_raws(raw_dir: Path) -> list:
    out = []
    for ext in RAW_EXTS:
        out.extend(raw_dir.glob(f"*{ext}"))
    # Stable order by stem then ext.
    out.sort(key=lambda p: (p.stem, p.suffix.lower()))
    # Deduplicate by stem (keep first encountered).
    seen, dedup = set(), []
    for p in out:
        if p.stem in seen:
            continue
        seen.add(p.stem)
        dedup.append(p)
    return dedup


def main(set_dir, rotation=None, features=None, force=False):
    set_dir = Path(set_dir)
    raw_dir = set_dir / "raw"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"no raw/ dir under {set_dir}")

    log = open_stage_log(set_dir, "01_inspect")
    try:
        manifest = load_manifest(set_dir)
        # Don't clobber an existing inspect record without --force.
        if not force and manifest.get("stages", {}).get("01_inspect"):
            log.write(f"01_inspect already completed; pass force=True to re-run\n")
            print("01_inspect already completed; pass --force to re-run", file=sys.stderr)
            return 0

        paths = _find_raws(raw_dir)
        if not paths:
            raise RuntimeError(f"no raw frames found under {raw_dir}")
        log.write(f"found {len(paths)} raw frames\n")

        inventory, cat_counts = [], {}
        for p in paths:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                log.write(f"  skip unreadable {p.name}\n")
                continue
            r = _classify_frame(bgr)
            r["name"] = p.name
            r["stem"] = p.stem
            inventory.append(r)
            cat_counts[r["category"]] = cat_counts.get(r["category"], 0) + 1

        log.write(f"category counts: {cat_counts}\n")

        stats_dir = set_dir / "stats"
        stats_dir.mkdir(parents=True, exist_ok=True)
        (stats_dir / "inventory.json").write_text(
            json.dumps({"categories": cat_counts, "per_frame": inventory},
                       indent=2, default=float)
        )

        # Write manifest core fields.
        manifest["piece"] = manifest.get("piece") or set_dir.parent.name
        manifest["set"] = manifest.get("set") or set_dir.name
        manifest["version"] = manifest.get("version") or "v1"
        manifest["frames"] = [r["stem"] for r in inventory]
        manifest["classification"] = {r["stem"]: r["category"] for r in inventory}
        manifest["classification_counts"] = cat_counts
        if rotation is not None:
            manifest["rotation"] = int(rotation)
        manifest.setdefault("rotation", 0)
        if features is not None:
            manifest["features"] = features
        elif "features" not in manifest:
            log.write("WARN: no features list in manifest and none supplied — set 'features' "
                      "before running 06_feature_layer.py.\n")

        record_stage(manifest, "01_inspect",
                     outputs=[str(stats_dir / "inventory.json"), str(set_dir / "manifest.json")],
                     notes=f"{len(inventory)} frames; {cat_counts}")
        save_manifest(set_dir, manifest)
        log.write("done\n")
        print(f"OK 01_inspect: {len(inventory)} frames, {cat_counts}")
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 01_inspect: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--rotation", type=int, choices=[0, 90, 180, 270], default=None)
    ap.add_argument("--features", default=None,
                    help="JSON list of feature dicts to inject into manifest.")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    feats = json.loads(args.features) if args.features else None
    sys.exit(main(args.set_dir, rotation=args.rotation, features=feats, force=args.force))
