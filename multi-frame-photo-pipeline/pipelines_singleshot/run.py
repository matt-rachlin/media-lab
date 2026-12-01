"""Single-photo pipeline orchestrator.

Usage:
    python -m pipelines_singleshot.run <input.jpg> <out_dir> [--no-segment]

Stages:
    01 inspect  → manifest with EXIF + dims
    02 orient   → EXIF transpose
    03 segment  → RMBG-2.0 alpha (or fallback)
    04 wb       → gray-world WB (disabled by default for pendant photography — see SH_color_science.md)
    05 tone     → black-point + sine S-curve
    06 color    → region-aware OKLCh saturation (subject +15%)
    07 enhance  → capped USM (amount 0.15)
    08 iqa      → per-axis IQA + TOPIQ-NR
    09 output   → JPEG/PNG/TIF bundle with sRGB ICC v4

Writes a `manifest.json` recording every stage's parameters and outputs.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Ensure workspace root on sys.path when run directly.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.singleshot import color, enhance, geometry, iqa, output, segment, tone

log = logging.getLogger("singleshot")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
)


def run(
    input_path: Path,
    out_dir: Path,
    *,
    apply_wb: bool = False,
    s_curve_strength: float = 0.10,
    sat_factor: float = 1.15,
    usm_amount: float = 0.15,
    usm_sigma: float = 1.0,
    skip_segment: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "input": str(input_path),
        "output_dir": str(out_dir),
        "stages": {},
        "timings_ms": {},
    }

    # Stage 01 — Inspect ------------------------------------------------
    t0 = time.time()
    meta = geometry.inspect_metadata(input_path)
    manifest["stages"]["01_inspect"] = meta
    manifest["timings_ms"]["01_inspect"] = round((time.time() - t0) * 1000, 1)
    log.info("01 inspect: %sx%s, orient=%d, %.1fMP", meta["width"], meta["height"],
             meta["exif_orientation"], meta["megapixels"])

    # Stage 02 — Orient (load via PIL + canonical EXIF transpose) -------
    # PIL.ImageOps.exif_transpose is the canonical way to bake EXIF
    # orientation into pixels. Using PIL throughout avoids the cv2/PIL
    # disagreement on edge-case iPhone JPEGs where stored pixels and the
    # EXIF tag may disagree.
    t0 = time.time()
    from PIL import Image as _PILImage, ImageOps as _PILImageOps
    with _PILImage.open(input_path) as _pil:
        _pil = _PILImageOps.exif_transpose(_pil)
        rgb = np.asarray(_pil.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    manifest["stages"]["02_orient"] = {
        "applied": meta["exif_orientation"] != 1,
        "from_orientation": meta["exif_orientation"],
        "loaded_via": "PIL.ImageOps.exif_transpose",
    }
    manifest["timings_ms"]["02_orient"] = round((time.time() - t0) * 1000, 1)

    # Stage 03 — Segment (RMBG-2.0; fallback to saturation Otsu) --------
    if skip_segment:
        alpha = None
        manifest["stages"]["03_segment"] = {"skipped": True}
        log.info("03 segment: skipped")
    else:
        t0 = time.time()
        alpha, src = segment.bg_remove_rmbg(bgr)
        # Light feather (σ=3 at 1x per SH_segmentation.md recommendation).
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=3.0)
        manifest["stages"]["03_segment"] = {
            "source": src,
            "coverage_pct": round(float((alpha > 127).sum()) / alpha.size * 100, 1),
        }
        manifest["timings_ms"]["03_segment"] = round((time.time() - t0) * 1000, 1)
        log.info("03 segment: source=%s coverage=%s%%", src,
                 manifest["stages"]["03_segment"]["coverage_pct"])
        # Save intermediate.
        cv2.imwrite(str(out_dir / "_intermediate_03_alpha.png"), alpha)

    # Stage 04 — White balance (off by default for pendant photography) -
    if apply_wb:
        t0 = time.time()
        bgr, gains = ___bgr_wb = (lambda: __import__("tools.singleshot.wb", fromlist=["white_balance_gray_world"]).white_balance_gray_world(bgr))()  # noqa
        manifest["stages"]["04_wb"] = {"applied": True, "method": "gray_world",
                                       "gains_bgr": [round(float(g), 4) for g in gains]}
        manifest["timings_ms"]["04_wb"] = round((time.time() - t0) * 1000, 1)
    else:
        manifest["stages"]["04_wb"] = {"applied": False,
                                       "note": "iPhone ISP AWB trusted (SH_color_science.md)"}

    # Stage 05 — Tone (black-point + S-curve) ---------------------------
    t0 = time.time()
    bgr_t = tone.black_point_p1(bgr, mask=(alpha if alpha is not None else None))
    bgr_t = tone.tone_curve_s(bgr_t, strength=s_curve_strength)
    manifest["stages"]["05_tone"] = {"black_point": "p1_in_mask",
                                     "s_curve_strength": s_curve_strength}
    manifest["timings_ms"]["05_tone"] = round((time.time() - t0) * 1000, 1)

    # Stage 06 — Region-aware saturation --------------------------------
    t0 = time.time()
    if alpha is not None:
        # Erode subject mask 5px (SH_color_science.md recommendation).
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        subject_mask = cv2.erode((alpha > 127).astype(np.uint8) * 255, kernel)
        bgr_t = color.saturation_oklch_regional(
            bgr_t, subject_mask, factor=sat_factor, ceiling=1.25
        )
        manifest["stages"]["06_color"] = {"region": "subject_eroded_5px",
                                          "factor": sat_factor, "ceiling": 1.25}
    else:
        bgr_t = color.saturation_oklch_global(bgr_t, factor=min(sat_factor, 1.10))
        manifest["stages"]["06_color"] = {"region": "global", "factor": min(sat_factor, 1.10)}
    manifest["timings_ms"]["06_color"] = round((time.time() - t0) * 1000, 1)

    # Stage 07 — Capped unsharp -----------------------------------------
    t0 = time.time()
    bgr_t = enhance.sharpen_unsharp(bgr_t, sigma=usm_sigma, amount=usm_amount)
    manifest["stages"]["07_enhance"] = {"usm_sigma": usm_sigma, "usm_amount": usm_amount}
    manifest["timings_ms"]["07_enhance"] = round((time.time() - t0) * 1000, 1)

    # Stage 08 — IQA ----------------------------------------------------
    t0 = time.time()
    subject_iqa_mask = ((alpha > 127).astype(np.uint8) * 255) if alpha is not None else None
    scores = iqa.iqa_per_axis(bgr_t, mask=subject_iqa_mask)
    gate_pass, reasons = iqa.iqa_gate(scores)
    manifest["stages"]["08_iqa"] = {"scores": scores, "gate_pass": gate_pass,
                                    "gate_reasons": reasons}
    manifest["timings_ms"]["08_iqa"] = round((time.time() - t0) * 1000, 1)
    log.info("08 iqa: pass=%s scores=%s", gate_pass, scores)

    # Stage 09 — Output bundle ------------------------------------------
    t0 = time.time()
    base = Path(input_path).stem
    paths = output.write_output_bundle(out_dir, base, bgr_t, alpha=alpha, profile="srgb")
    manifest["stages"]["09_output"] = {k: str(v) for k, v in paths.items()}
    manifest["timings_ms"]["09_output"] = round((time.time() - t0) * 1000, 1)
    log.info("09 output: wrote %d files", len(paths))

    # Side-by-side comparison for visual review -------------------------
    side_by_side = _make_side_by_side(input_path, paths["hq_jpg"], out_dir / "_compare.jpg")
    manifest["compare_image"] = str(side_by_side)

    # Final manifest
    manifest["timings_ms"]["total"] = sum(v for v in manifest["timings_ms"].values()
                                           if isinstance(v, (int, float)))
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def _make_side_by_side(orig_path: Path, processed_path: Path, out_path: Path) -> Path:
    """Concatenate a thumbnail of orig and processed side-by-side for visual review."""
    o = cv2.imread(str(orig_path))
    p = cv2.imread(str(processed_path))
    o = geometry.resize_longest_edge(o, 800)
    p = geometry.resize_longest_edge(p, 800)
    # Pad to same height.
    h = max(o.shape[0], p.shape[0])
    o = cv2.copyMakeBorder(o, 0, h - o.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    p = cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    sep = np.full((h, 8, 3), 40, dtype=np.uint8)
    cmp_img = np.hstack([o, sep, p])
    cv2.imwrite(str(out_path), cmp_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("out_dir")
    ap.add_argument("--no-segment", action="store_true",
                    help="Skip RMBG-2.0 (faster CI runs; no subject mask)")
    ap.add_argument("--apply-wb", action="store_true",
                    help="Apply gray-world WB (disabled by default — pendant photography fails)")
    ap.add_argument("--s-curve", type=float, default=0.10,
                    help="Sine S-curve strength (0..0.30; default 0.10)")
    ap.add_argument("--sat", type=float, default=1.15,
                    help="OKLCh saturation factor (default 1.15; absolute ceiling 1.25)")
    ap.add_argument("--usm-amount", type=float, default=0.15,
                    help="USM amount (default 0.15; banned-zone cap 0.30)")
    ap.add_argument("--usm-sigma", type=float, default=1.0)
    args = ap.parse_args()

    manifest = run(
        Path(args.input), Path(args.out_dir),
        apply_wb=args.apply_wb,
        s_curve_strength=args.s_curve,
        sat_factor=args.sat,
        usm_amount=args.usm_amount,
        usm_sigma=args.usm_sigma,
        skip_segment=args.no_segment,
    )
    print(json.dumps({"total_ms": manifest["timings_ms"]["total"],
                       "gate_pass": manifest["stages"]["08_iqa"]["gate_pass"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
