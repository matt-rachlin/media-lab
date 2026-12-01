# Multi-Frame Photo Pipeline

> 9-stage computer-vision pipeline: phase-correlation alignment, Mertens exposure fusion, OKLab color, ML background removal. Produces 2x-resolution composites from bracket exposures.

A multi-frame image-fusion pipeline that takes a bracket of N capture frames of a single subject (varying exposure, lighting, focus) and produces a single polished 2x-resolution composite. It combines mask-gated ECC affine alignment, sub-pixel phase-correlation refinement, multi-stack Mertens / median / sharpness-softmax fusion blended through a 6-level Laplacian pyramid, ML-driven background segmentation (RMBG-2.0 with BiRefNet fallback), and region-aware OKLCh color grading.

Originally built for high-volume macro photography of small translucent subjects (glass-art pendants) where a single exposure could not simultaneously capture body, surface detail, and color-shifting accent features. The architecture is fully generalizable to any multi-frame fusion workflow: HDR composites, focus-stacked macro, light-painted product shots, low-light noise reduction by averaging, anything where you capture a bracket and want one well-resolved frame out the other end.

The pipeline is opinionated. Many techniques were explored and explicitly rejected (CLAHE, AI super-resolution, `cv2.ximgproc.guidedFilter` for chromax, USM > 0.30, BORDER_REFLECT warp); the surviving defaults are the result of hundreds of A/B iterations on a curated reference set, captured in `AUDIT.md`-style internal notes (not shipped here).

## Pipeline stages

| Stage | Script | Purpose |
|---|---|---|
| 1. Inspect | `pipelines/01_inspect.py` | EXIF transpose, rotation, per-frame classification by background luma, feature enumeration. |
| 2. Bgremove | `pipelines/02_bgremove.py` | RMBG-2.0 per-frame alpha, silhouette construction, per-feature mask synthesis (Hough / SimpleBlobDetector / chroma-threshold / Hertzmann-Seitz GMM). |
| 3. Align | `pipelines/03_align.py` | Majority-vote reference selection, mask-gated ECC affine, multi-stage sub-pixel `phase_cross_correlation(upsample_factor=100)` refinement with an adaptive threshold ladder. |
| 3.5. Drift check | `pipelines/03_5_drift_check.py` | Conditional union-silhouette + per-frame TELEA background inpaint when median sub-pixel shift exceeds 1.5 px. |
| 4. Upscale | `pipelines/04_upscale.py` | 2x Lanczos4 upsample of all retained warped frames. |
| 5. Base composite | `pipelines/05_base_composite.py` | 3 stacks (sharp / opal / align) x 3 fusion methods (Mertens, median, sharpness-softmax) blended via 6-level Laplacian pyramid, plus chromax accent recovery and vignette. |
| 6. Per-feature layers | `pipelines/06_feature_layer.py` | One luma-matched Mertens-fused layer per enumerated feature, with optional rank-sliced sub-layers for angle-dependent features. |
| 6.5. Ghost check | `pipelines/06_5_ghost_check.py` | Canny edge-doubling detector that drops per-feature layers exhibiting alignment ghosting in thin dark regions. |
| 7. Layer merge | `pipelines/07_merge_layers.py` | Pattern A mask-weighted compositing of kept layers into the base. |
| 8. Final grade | `pipelines/08_final_grade.py` | Region-aware OKLCh saturation boost (+15% subject / +25% painted / +15% opal, +25% absolute ceiling) and sine-modulated S-curve on luma. |
| 9. Output | `pipelines/09_output.py` | Multi-format export: uncompressed TIF, RGBA PNG with silhouette alpha, Q95 HQ JPG, 1200 px Q92 preview, all tagged with sRGB v4 ICC. |

A single-shot variant (`pipelines_singleshot/run.py`) handles the degenerate N=1 case using the same color and grading primitives.

## Key techniques

- **Phase-correlation sub-pixel alignment.** scikit-image `phase_cross_correlation(upsample_factor=100)` against the median of the top-3 sharpest frames, gated by a Tenengrad-derived sharpness threshold ladder.
- **Mertens multi-exposure fusion** over a 6-level Laplacian pyramid, mixed with sharpness-softmax (tau=0.05) and median fusion.
- **OKLab perceptual color space** for region-aware saturation and chromax accent recovery; sine-modulated S-curve applied in luma only.
- **ML background removal** (RMBG-2.0 default, BiRefNet fallback, manual ROI tertiary). Silhouettes default to the alignment-reference frame to avoid `BORDER_REFLECT` edge leakage.
- **2x super-resolution composite** by drizzling N aligned frames at 2x via Lanczos4, then fusing. (Real super-res networks are deliberately banned: they hallucinate features.)
- **Ghost detection** via Canny edge-doubling ratio gates per-feature layers before they merge into the base.

## Tech stack

- Python 3.11+
- OpenCV (warp, ECC, Mertens, Hough, blob detection)
- scikit-image (`phase_cross_correlation`, segmentation primitives)
- NumPy / SciPy
- Pillow + tifffile (I/O with ICC v4 embedding)
- PyTorch (RMBG-2.0 / BiRefNet, optional)

## Layout

```
pipelines/             canonical stage scripts 01..09 plus 03.5 / 06.5 gates
pipelines_singleshot/  single-frame degenerate variant
tools/
  image/               color, fusion, masking, sharpening primitives
  models/              ML segmentation wrappers (RMBG, BiRefNet)
  pipeline/            run_set orchestrator and per-stage CLI glue
  shared/              I/O, ICC handling, manifest, logging, notifications
  singleshot/          single-shot color and grading primitives
  perf/                profiling helpers
  testing/             golden-snapshot and reference utilities
  video/               reels / short-form post-processing
tests/                 unit and integration tests
```

## Status

This is a published snapshot of an actively-iterated CV codebase. The internal `AUDIT.md` (not in this repo) tracks the full set of tuned knobs, completed and in-flight A/B experiments, and the rationale behind every banned technique; treat the published code as the source of truth for what works, and assume any technique not present in the defaults was either tried and rejected or never beat the incumbent in measurement.

The companion catalog UI, capture app, and knowledgebase tooling that wrap this pipeline live outside this repo.

## License

MIT
