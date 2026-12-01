#!/usr/bin/env python3
"""Stage 07b: Poisson / gradient-domain layer merge.

Drop-in alternative to ``pipelines/07_merge_layers.py`` that composites each
per-feature layer into the running base via ``cv2.seamlessClone`` (Poisson
seamless cloning) instead of mask-weighted alpha blending. K2.4 in the
toolbox; gates the ``experiments/active/poisson_vs_maskweighted`` experiment.

CLI:
    python 07b_merge_poisson.py --set-dir <piece>/<set> [--force]

Inputs:
    intermediates/BR9_base_2x.tif        Base composite.
    intermediates/layer_<feature>_2x.tif One per feature in manifest.
    masks/<feature>_2x.png               Per-feature mask (used as the
                                         seamlessClone boundary).
    masks/silhouette_2x.png              Silhouette (for the output alpha).
    logs/ghost_check.json                Per-layer keep/drop decisions.

Outputs:
    intermediates/BR17_merged_poisson_2x.tif
    intermediates/BR17_merged_poisson_2x.png
    intermediates/BR17_merged_poisson_2x.jpg
    intermediates/BR17_merged_poisson_2x_hq.jpg
    manifest stage ``07b_merge_poisson`` recorded.

Mode selection:
    Per-feature, via ``manifest.features[i].poisson_mode``. One of
    ``NORMAL_CLONE``, ``MIXED_CLONE``, ``MONOCHROME_TRANSFER``. Default is
    ``NORMAL_CLONE``. NORMAL preserves source gradients (good for opal
    iridescence); MIXED picks the strongest gradient at each pixel (good for
    thin features over textured base); MONOCHROME for line-art transfers.

Edge cases:
    * Mask is binarised to uint8 {0,255} before being passed to OpenCV.
    * Empty / near-empty masks (<100 nonzero pixels at the seamlessClone scale)
      are skipped with a logged warning.
    * If ``cv2.seamlessClone`` raises (degenerate mask geometry, mask touching
      image border, etc.), the feature falls back to a feathered alpha blend
      and the fallback is logged.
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
except Exception:  # pragma: no cover - shim path for direct execution
    def load_manifest(set_dir):
        return json.loads((Path(set_dir) / "manifest.json").read_text())

    def save_manifest(set_dir, m):
        (Path(set_dir) / "manifest.json").write_text(
            json.dumps(m, indent=2, default=str)
        )

    def record_stage(m, s, outputs, notes=""):
        m.setdefault("stages", {})[s] = {
            "status": "complete",
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "outputs": [str(o) for o in outputs],
            "notes": notes,
        }

    def open_stage_log(set_dir, stage):
        d = Path(set_dir) / "logs"
        d.mkdir(parents=True, exist_ok=True)
        return open(d / f"{stage}.log", "w")

    def write_png_rgba(path, rgba_u8):
        h, w = rgba_u8.shape[:2]
        sig = b"\x89PNG\r\n\x1a\n"
        ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
        be = np.ascontiguousarray(rgba_u8, dtype="u1").tobytes()
        bpr = w * 4
        filtered = bytearray()
        for y in range(h):
            filtered.append(0)
            filtered.extend(be[y * bpr : (y + 1) * bpr])
        idat = zlib.compress(bytes(filtered), 6)

        def _ck(t, d):
            crc = zlib.crc32(t + d)
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", crc)

        with open(path, "wb") as f:
            f.write(sig)
            f.write(_ck(b"IHDR", ihdr))
            f.write(_ck(b"IDAT", idat))
            f.write(_ck(b"IEND", b""))


# ---------------------------------------------------------------------------
# Helpers


_POISSON_MODES = {
    "NORMAL_CLONE": cv2.NORMAL_CLONE,
    "MIXED_CLONE": cv2.MIXED_CLONE,
    "MONOCHROME_TRANSFER": cv2.MONOCHROME_TRANSFER,
}


def _load_ghost_decisions(set_dir: Path) -> dict:
    p = set_dir / "logs" / "ghost_check.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    return {d["feature"]: d["decision"] for d in data.get("decisions", [])}


def _binarize_mask(mask: np.ndarray) -> np.ndarray:
    """Return a strict uint8 {0, 255} mask. seamlessClone is finicky if not.

    A small erosion shrinks the boundary one pixel inward to keep the
    seamlessClone region strictly inside the source layer, which avoids the
    common "mask touches edge" assertion failure.
    """
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    bin_u8 = (mask > 127).astype(np.uint8) * 255
    # Pull the boundary in by one pixel so seamlessClone never receives a
    # mask that abuts the image edge or extends past the source.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.erode(bin_u8, kernel, iterations=1)


def _mask_center(mask_u8: np.ndarray) -> tuple[int, int] | None:
    """Return the (x, y) centroid of a binary mask, or None if empty.

    seamlessClone's ``p`` argument is the *destination* center where the
    bounding box of the source mask will be placed. Since our layers are
    already aligned to the base in the same coordinate frame, the centroid of
    the mask is the correct ``p``.
    """
    nonzero = int((mask_u8 > 0).sum())
    if nonzero < 100:
        return None
    m = cv2.moments(mask_u8, binaryImage=True)
    if m["m00"] <= 0:
        return None
    cx = int(round(m["m10"] / m["m00"]))
    cy = int(round(m["m01"] / m["m00"]))
    return cx, cy


def _alpha_blend_fallback(
    dst_bgr: np.ndarray, src_bgr: np.ndarray, mask_u8: np.ndarray, sigma: float = 24.0
) -> np.ndarray:
    """Feathered alpha-blend fallback (matches 07_merge_layers.py heuristic).

    Used when seamlessClone raises or the mask is otherwise unusable. Keeps
    the pipeline producing an output even if Poisson cannot be applied to a
    given feature.
    """
    soft = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=sigma)
    soft = np.clip(soft, 0, 1)[..., None]
    out = dst_bgr.astype(np.float32) * (1 - soft) + src_bgr.astype(np.float32) * soft
    return np.clip(out, 0, 255).astype(np.uint8)


def _poisson_blend_feature(
    dst_bgr: np.ndarray,
    layer_bgr: np.ndarray,
    mask: np.ndarray,
    mode: int,
    log,
    name: str,
) -> tuple[np.ndarray, str]:
    """Poisson-clone ``layer_bgr`` into ``dst_bgr`` using ``mask``.

    Returns ``(result_bgr, method)`` where ``method`` is one of
    ``"poisson"`` or ``"fallback_alpha"``. The mask is binarised + eroded
    internally.
    """
    mask_u8 = _binarize_mask(mask)
    nonzero = int((mask_u8 > 0).sum())
    if nonzero < 100:
        log.write(f"    {name}: mask near-empty (nz={nonzero}); skipping\n")
        return dst_bgr, "skip_empty_mask"
    center = _mask_center(mask_u8)
    if center is None:
        log.write(f"    {name}: mask centroid undefined; skipping\n")
        return dst_bgr, "skip_no_center"
    try:
        result = cv2.seamlessClone(
            layer_bgr, dst_bgr, mask_u8, center, mode
        )
        log.write(
            f"    {name}: poisson mode={mode} center={center} nz={nonzero}\n"
        )
        return result, "poisson"
    except cv2.error as e:
        log.write(f"    {name}: seamlessClone raised ({e}); falling back to alpha\n")
        result = _alpha_blend_fallback(dst_bgr, layer_bgr, mask_u8)
        return result, "fallback_alpha"


def _poisson_merge(
    set_dir: Path,
    base_bgr: np.ndarray,
    features: list,
    sil_a: np.ndarray,
    log,
) -> tuple[np.ndarray, list]:
    """Iterate kept features and Poisson-blend each into the running result.

    Returns (final_bgr, per_feature_records) where each record is a dict with
    keys ``name``, ``method`` (poisson | fallback_alpha | skip_empty_mask |
    skip_no_center | skip_missing), and ``mode``.
    """
    interm = set_dir / "intermediates"
    masks_dir = set_dir / "masks"
    result = base_bgr.copy()
    records: list = []

    for f in features:
        name = f["name"]
        mask_name = f.get("mask", name)
        mode_str = str(f.get("poisson_mode", "NORMAL_CLONE")).upper()
        mode = _POISSON_MODES.get(mode_str, cv2.NORMAL_CLONE)

        layer_p = interm / f"layer_{name}_2x.tif"
        mask_p = masks_dir / f"{mask_name}_2x.png"
        if not layer_p.exists():
            log.write(f"  skip {name}: layer missing ({layer_p.name})\n")
            records.append({"name": name, "method": "skip_missing", "mode": mode_str})
            continue
        if not mask_p.exists():
            log.write(f"  skip {name}: mask missing ({mask_p.name})\n")
            records.append({"name": name, "method": "skip_missing", "mode": mode_str})
            continue

        layer_rgb = tifffile.imread(layer_p)
        layer_bgr = cv2.cvtColor(layer_rgb, cv2.COLOR_RGB2BGR)
        mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        log.write(f"  blending {name} (mode={mode_str})\n")
        result, method = _poisson_blend_feature(
            result, layer_bgr, mask, mode, log, name
        )
        records.append({"name": name, "method": method, "mode": mode_str})

    # Composite stays inside the silhouette; outside, fall back to BR9 base
    # so we don't leak background gradient artefacts from seamlessClone.
    sil_a3 = sil_a[..., None]
    blended = result.astype(np.float32) * sil_a3 + base_bgr.astype(np.float32) * (1.0 - sil_a3)
    return np.clip(blended, 0, 255).astype(np.uint8), records


# ---------------------------------------------------------------------------
# Entry point


def main(set_dir, force: bool = False) -> int:
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "07b_merge_poisson")
    try:
        manifest = load_manifest(set_dir)
        stage_rec = manifest.get("stages", {}).get("07b_merge_poisson")
        if not force and stage_rec and stage_rec.get("status") == "complete":
            log.write("07b_merge_poisson already complete\n")
            print(
                "07b_merge_poisson already completed; pass --force to re-run",
                file=sys.stderr,
            )
            return 0

        interm = set_dir / "intermediates"
        masks_dir = set_dir / "masks"
        base_p = interm / "BR9_base_2x.tif"
        if not base_p.exists():
            raise FileNotFoundError(f"{base_p} missing")
        base_bgr = cv2.cvtColor(tifffile.imread(base_p), cv2.COLOR_RGB2BGR)
        H, W = base_bgr.shape[:2]

        sil_p = masks_dir / "silhouette_2x.png"
        if sil_p.exists():
            sil_full = cv2.imread(str(sil_p), cv2.IMREAD_GRAYSCALE)
        else:
            sil_full = np.full((H, W), 255, dtype=np.uint8)
        sil_a = (sil_full.astype(np.float32) / 255.0).clip(0, 1)

        features = list(manifest.get("features", []))
        decisions = _load_ghost_decisions(set_dir)
        active = [f for f in features if decisions.get(f["name"], "keep") != "drop"]
        dropped = [f["name"] for f in features if decisions.get(f["name"]) == "drop"]
        if dropped:
            log.write(f"  ghost-check dropped: {dropped}\n")

        log.write(f"  active layers: {[f['name'] for f in active]}\n")
        if not active:
            log.write("  no active layers — result is BR9\n")
            result = base_bgr.copy()
            records: list = []
        else:
            result, records = _poisson_merge(set_dir, base_bgr, active, sil_a, log)

        tif_p = interm / "BR17_merged_poisson_2x.tif"
        png_p = interm / "BR17_merged_poisson_2x.png"
        jpg_p = interm / "BR17_merged_poisson_2x.jpg"
        hq_p = interm / "BR17_merged_poisson_2x_hq.jpg"

        tifffile.imwrite(
            tif_p,
            cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
            photometric="rgb",
            compression="zlib",
        )
        alpha = cv2.GaussianBlur(sil_full.astype(np.float32), (0, 0), sigmaX=1.5)
        alpha = np.clip(alpha, 0, 255).astype(np.uint8)
        rgba = np.dstack([cv2.cvtColor(result, cv2.COLOR_BGR2RGB), alpha])
        write_png_rgba(str(png_p), rgba)
        cv2.imwrite(str(hq_p), result, [cv2.IMWRITE_JPEG_QUALITY, 95])
        prev_h = int(H * 1200 / W)
        cv2.imwrite(
            str(jpg_p),
            cv2.resize(result, (1200, prev_h), interpolation=cv2.INTER_AREA),
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )

        notes = (
            f"poisson active={len(active)} dropped={dropped} "
            f"records={records}"
        )
        record_stage(
            manifest,
            "07b_merge_poisson",
            outputs=[str(tif_p), str(png_p), str(jpg_p), str(hq_p)],
            notes=notes,
        )
        save_manifest(set_dir, manifest)
        print(
            f"OK 07b_merge_poisson: active={len(active)} "
            f"records={[(r['name'], r['method']) for r in records]}"
        )
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 07b_merge_poisson: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force))
