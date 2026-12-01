# Single-Photo Workflow — Function Catalog

This is the master list of operations available to the single-photo post-processing pipeline. Each function has:

- **Sig**: Python signature (BGR uint8 unless noted)
- **Math test**: a mathematical / numerical assertion that verifies correctness
- **Visual test**: an output image the assistant must read with the Read tool and judge
- **Status**: ✅ implemented + tested  ·  🟡 stub  ·  ⬜ planned

Reuse rule: prefer functions in `tools.shared.*` and `tools.image.*` over reimplementing. New code lives in `tools.singleshot.*`. Banned techniques (see `docs/critical_learnings.md`) are off-limits — flagged below with ⛔.

## 1. Geometry & EXIF

| # | Function | Module | Sig | Math test | Visual | Status |
|---|---|---|---|---|---|---|
| G01 | `inspect_metadata(path)` | `tools.singleshot.geometry` | `(path) -> dict{w,h,exif_orientation,icc,camera,exif_datetime,megapixels}` | Round-trip read of a tiny synthetic JPEG with known fields returns exactly those fields | n/a (data) | ✅ |
| G02 | `exif_transpose_inplace(bgr, orientation)` | `tools.singleshot.geometry` | `(bgr_u8, int) -> bgr_u8` | All 8 EXIF orientations applied twice (forward then inverse) equal the identity | side-by-side: original vs transposed | ✅ |
| G03 | `rotate_n90(bgr, k)` | `tools.singleshot.geometry` | `(bgr_u8, int) -> bgr_u8` | k=4 returns identity; k=2 equals flipping both axes | rotated view | ✅ |
| G04 | `rotate_arbitrary(bgr, deg, bg=(0,0,0))` | `tools.singleshot.geometry` | `(bgr_u8, float, tuple) -> bgr_u8` | 0° is identity; 90° matches `rotate_n90(_,1)` to within 0.5 mean abs error | rotated view | ✅ |
| G05 | `resize_lanczos(bgr, dst_w, dst_h)` | `tools.singleshot.geometry` | `(bgr_u8, int, int) -> bgr_u8` | Resize+resize-back error mean < 4 (8-bit units) on a smooth gradient | side-by-side | ✅ |
| G06 | `resize_longest_edge(bgr, target_px)` | `tools.singleshot.geometry` | `(bgr_u8, int) -> bgr_u8` | Output longest edge == target_px; aspect ratio preserved to ±1 px | side-by-side | ✅ |
| G07 | `crop_rect(bgr, x, y, w, h)` | `tools.singleshot.geometry` | `(bgr_u8, *ints) -> bgr_u8` | Bounds-check on out-of-range; output shape == (h, w, 3) | cropped view | ✅ |
| G08 | `crop_from_mask(bgr, mask, pad_pct=0.05)` | `tools.singleshot.geometry` | `(bgr_u8, mask, float) -> bgr_u8` | Output bbox contains all mask pixels + pad pixels padding | cropped view | ✅ |

## 2. Color management & profile

| # | Function | Module | Sig | Math test | Visual | Status |
|---|---|---|---|---|---|---|
| C01 | `detect_color_profile(path)` | `tools.singleshot.color` | `(path) -> str` (srgb / display_p3 / adobergb / unknown) | Synthetic image with known profile returns matching label | n/a | ✅ |
| C02 | `srgb_to_linear(bgr_u8)` | `tools.shared.colorspaces` (reuse) | `(bgr_u8) -> bgr_f32` | Round-trip MAE < 1/255 | n/a | ✅ |
| C03 | `linear_to_srgb(bgr_f32)` | `tools.shared.colorspaces` (reuse) | `(bgr_f32) -> bgr_u8` | Round-trip MAE < 1/255 | n/a | ✅ |
| C04 | `bgr_to_oklch(bgr_f32)` | `tools.shared.colorspaces` (reuse) | float3 round-trip MAE < 1e-3 | n/a | ✅ |
| C05 | `chromatic_adapt_cat16(bgr, src_wp, dst_wp)` | `tools.singleshot.color` | `(bgr_u8, xy, xy) -> bgr_u8` | Setting src_wp == dst_wp is identity to within 0.5 8-bit unit | side-by-side | ⬜ |
| C06 | `convert_profile(bgr, src_profile, dst_profile)` | `tools.singleshot.color` | `(bgr_u8, ICC, ICC) -> bgr_u8` | sRGB→sRGB is identity; via PIL.ImageCms | side-by-side | ⬜ |

## 3. White balance

| # | Function | Module | Sig | Math test | Visual | Status |
|---|---|---|---|---|---|---|
| W01 | `white_balance_gray_world(bgr)` | `tools.singleshot.wb` | `(bgr_u8) -> bgr_u8, gains` | On a synthetic image with deliberate channel imbalance, gains drive channel means to within ±2/255 of each other | side-by-side | ✅ |
| W02 | `white_balance_max_rgb(bgr)` | `tools.singleshot.wb` | `(bgr_u8) -> bgr_u8, gains` | After application, the 99th percentile of each channel equals 255 ± 2 | side-by-side | ✅ |
| W03 | `white_balance_neutral_patch(bgr, patch_xy_wh)` | `tools.singleshot.wb` | `(bgr_u8, tuple) -> bgr_u8, gains` | Mean colour of patch after correction = (g,g,g) for some g ±1/255 | side-by-side | ✅ |
| W04 | `estimate_illuminant_gray_edge(bgr)` | `tools.singleshot.wb` | `(bgr_u8) -> xy` | Returns a chromaticity tuple summing reasonably (within Planckian locus bbox) | n/a | ⬜ |

## 4. Tone & exposure

| # | Function | Module | Sig | Math test | Visual | Status |
|---|---|---|---|---|---|---|
| T01 | `tone_curve_s(bgr, strength=0.10)` | `tools.singleshot.tone` | `(bgr_u8, float) -> bgr_u8` | strength=0 is identity; monotonic increasing on every input level | side-by-side | ✅ |
| T02 | ⛔ `tone_curve_filmic_aces` | n/a | INAPPROPRIATE for SDR-to-SDR art photography per research/findings/SH_tone_mapping.md (Reinhard washes highlights, Hable clips blacks, ACES rotates highlight hue) | — | ⛔ |
| T03 | `tone_curve_bezier(bgr, control_pts)` | `tools.singleshot.tone` | `(bgr_u8, list[tuple]) -> bgr_u8` | Linear control pts {(0,0),(1,1)} = identity | side-by-side | ⬜ |
| T04 | `black_point_p1(bgr, mask=None)` | `tools.singleshot.tone` | `(bgr_u8, mask?) -> bgr_u8` | After application, p1 of luma inside mask is ~ 0 (±2) | side-by-side | ✅ |
| T05 | `white_point_p99(bgr, mask=None)` | `tools.singleshot.tone` | `(bgr_u8, mask?) -> bgr_u8` | After application, p99 of luma inside mask is ~ 255 (±2) | side-by-side | ⬜ |
| T06 | `shadow_lift(bgr, strength=0.2, mask=None)` | `tools.singleshot.tone` | `(bgr_u8, float, mask?) -> bgr_u8` | strength=0 identity; never lifts a pixel above 60 luma per critical_learnings | side-by-side | ⬜ |
| T07 | `highlight_recover(bgr, strength=0.2, mask=None)` | `tools.singleshot.tone` | `(bgr_u8, float, mask?) -> bgr_u8` | strength=0 identity; never reduces a pixel below 195 luma | side-by-side | ⬜ |
| T08 | `dehaze_simple(bgr, strength=0.3)` | `tools.singleshot.tone` | `(bgr_u8, float) -> bgr_u8` | strength=0 identity; output local contrast histogram ≥ input | side-by-side | ⬜ |
| T09 | `expose_ev(bgr, ev)` | `tools.singleshot.tone` | `(bgr_u8, float) -> bgr_u8` | ev=0 identity; ev=1.0 ≈ 2× linear brightness | side-by-side | ✅ |

## 5. Saturation, vibrance, colour grading

| # | Function | Module | Sig | Math test | Visual | Status |
|---|---|---|---|---|---|---|
| S01 | `saturation_oklch_global(bgr, factor=1.15)` | `tools.shared.colorspaces` (reuse) | `(bgr_u8, float) -> bgr_u8` | factor=1.0 identity; mean chroma scales by ~factor (±5%) up to ceiling | side-by-side | ✅ |
| S02 | `saturation_oklch_regional(bgr, mask, factor, ceiling=1.25)` | `tools.singleshot.color` | `(bgr_u8, mask, float, float) -> bgr_u8` | Saturation only changes inside mask; absolute ceiling enforced | side-by-side | ✅ |
| S03 | `vibrance(bgr, strength=0.2)` | `tools.singleshot.color` | `(bgr_u8, float) -> bgr_u8` | Boosts low-saturation pixels more than already-saturated ones | side-by-side | ⬜ |
| S04 | `channel_curves(bgr, r_pts, g_pts, b_pts)` | `tools.singleshot.color` | `(bgr_u8, *) -> bgr_u8` | Identity pts on all channels = identity | side-by-side | ⬜ |
| S05 | `selective_color(bgr, hue_range, sat_delta)` | `tools.singleshot.color` | `(bgr_u8, ...) -> bgr_u8` | Pixels outside hue range unchanged | side-by-side | ⬜ |

## 6. Segmentation & alpha

| # | Function | Module | Sig | Math test | Visual | Status |
|---|---|---|---|---|---|---|
| M01 | `bg_remove_rmbg(bgr)` | `tools.singleshot.segment` | `(bgr_u8) -> alpha_u8` | Output alpha shape == input H×W; range [0,255]; non-trivial coverage (10–90%) | RGBA preview | 🟡 |
| M02 | `bg_remove_birefnet(bgr)` | `tools.singleshot.segment` | same | same | RGBA preview | ⬜ |
| M03 | `alpha_refine_feather(alpha, sigma)` | `tools.shared.masks` (reuse) | `(alpha_u8, float) -> alpha_u8` | sigma=0 identity; output remains in [0,255] | side-by-side | ✅ |
| M04 | `alpha_clean(alpha, dilate=9, sigma=2)` | `tools.shared.masks` (reuse) | `(alpha_u8, int, float) -> alpha_u8` | Output mask area ≥ input mask area (dilation) | side-by-side | ✅ |
| M05 | `composite_on_color(bgr, alpha, bg_color)` | `tools.singleshot.segment` | `(bgr_u8, alpha_u8, tuple) -> bgr_u8` | alpha=0 returns bg; alpha=255 returns input | composited view | ✅ |
| M06 | `composite_transparent(bgr, alpha)` | `tools.singleshot.segment` | `(bgr_u8, alpha_u8) -> bgra_u8` | Shape (H,W,4); alpha channel matches input alpha exactly | RGBA preview | ✅ |

## 7. Enhancement

| # | Function | Module | Sig | Math test | Visual | Status |
|---|---|---|---|---|---|---|
| E01 | `sharpen_unsharp(bgr, sigma=1.5, amount=0.25)` | `tools.singleshot.enhance` | `(bgr_u8, float, float) -> bgr_u8` | amount=0 identity; amount > 0 increases Tenengrad sharpness | side-by-side | ✅ |
| E02 | `sharpen_unsharp_capped(bgr, ...)` | `tools.singleshot.enhance` | as above with amount clamped to ≤ 0.30 per critical_learnings | amount=0.5 produces same output as amount=0.30 | side-by-side | ✅ |
| E03 | `denoise_bilateral(bgr, d=9, sigma_color=75, sigma_space=75)` | `tools.singleshot.enhance` | `(bgr_u8, ...) -> bgr_u8` | On a known noisy image, output PSNR > input PSNR vs clean reference | side-by-side | ✅ |
| E04 | `denoise_nlm(bgr, h=10)` | `tools.singleshot.enhance` | `(bgr_u8, float) -> bgr_u8` | Same PSNR test | side-by-side | ⬜ |
| E05 | `clarity_local(bgr, strength=0.15, levels=5)` | `tools.singleshot.enhance` | `(bgr_u8, float, int) -> bgr_u8` | strength=0 identity; uses local Laplacian pyramid (not local contrast equalization, NOT CLAHE) | side-by-side | ⬜ |
| E06 | `vignette_radial(bgr, inner=0.7, outer=1.4, strength=0.3)` | `tools.singleshot.enhance` | `(bgr_u8, float, float, float) -> bgr_u8` | strength=0 identity; center brightness unchanged | side-by-side | ✅ |
| E07 | `grain_anti_banding(bgr, strength=0.005)` | `tools.singleshot.enhance` | `(bgr_u8, float) -> bgr_u8` | output histogram smoother in shadows (entropy ↑) | side-by-side | ⬜ |
| E08 | ⛔ `clahe_local_contrast` | n/a | BANNED — DO NOT IMPLEMENT | — | — | ⛔ |
| E09 | ⛔ `ai_denoise` / `ai_super_res` / `ai_deblur` | n/a | BANNED — DO NOT IMPLEMENT | — | — | ⛔ |

## 8. Quality assessment

| # | Function | Module | Sig | Math test | Visual | Status |
|---|---|---|---|---|---|---|
| Q01 | `iqa_topiq_nr(bgr) -> float` | `tools.image.iqa_suite` (reuse) | wraps pyiqa | Score in [0,1] for typical photos | n/a | ✅ |
| Q02 | `iqa_liqe(bgr) -> float` | `tools.image.iqa_suite` (reuse) | wraps pyiqa | Score in known range for known sample | n/a | ✅ |
| Q03 | `iqa_musiq(bgr) -> float` | `tools.singleshot.iqa` | new pyiqa wrapper | Score in known range | n/a | ⬜ |
| Q04 | `iqa_per_axis(bgr) -> dict` | `tools.singleshot.iqa` | `{sharpness, exposure, color, noise, dynamic_range}` from existing primitives | Each subscore in [0,1]; flags out-of-range | n/a | ✅ |
| Q05 | `iqa_gate(scores, thresholds) -> (pass: bool, reasons: list)` | `tools.singleshot.iqa` | dict + dict | Returns False with reason if any below threshold | n/a | ✅ |

## 9. Output

| # | Function | Module | Sig | Math test | Visual | Status |
|---|---|---|---|---|---|---|
| O01 | `write_jpeg_q95(path, bgr)` | `tools.shared.io` (reuse `write_image_tagged`) | path + bgr | Round-trip MSE < 5 (Q95 is high-quality) | open written file | ✅ |
| O02 | `write_png_rgba(path, bgra)` | `tools.shared.io` (reuse) | path + bgra | Exact pixel round-trip | open written file | ✅ |
| O03 | `write_tif_archival(path, bgr)` | `tools.shared.io` (reuse) | path + bgr | Exact pixel round-trip | open written file | ✅ |
| O04 | `write_preview_jpeg(path, bgr, longest_edge=1200, quality=92)` | `tools.singleshot.output` | path + bgr + int + int | Output longest edge == target; JPEG Q=92 | open written file | ✅ |
| O05 | `write_webp_q90(path, bgr)` | `tools.singleshot.output` | path + bgr | File exists; PIL can re-open | open written file | ⬜ |
| O06 | `write_avif_q70(path, bgr)` | `tools.singleshot.output` | path + bgr | If pillow-avif-plugin installed | open written file | ⬜ |
| O07 | `write_output_bundle(path_base, bgr, *, alpha=None, profile='srgb')` | `tools.singleshot.output` | path + bgr + alpha + profile | Writes all configured formats | open each | ✅ |

## 10. Gamut, bit depth, ICC

| # | Function | Module | Sig | Math test | Visual | Status |
|---|---|---|---|---|---|---|
| P01 | `gamut_clip_srgb(bgr_f32_linear)` | `tools.singleshot.gamut` | `(bgr_f32) -> bgr_f32` | All output values in [0,1]; in-gamut input unchanged | n/a | ✅ |
| P02 | `gamut_clip_p3(bgr_f32_linear)` | `tools.singleshot.gamut` | same | same | n/a | ⬜ |
| P03 | `convert_16_to_8(bgr_u16)` | `tools.singleshot.gamut` | `(bgr_u16) -> bgr_u8` | Lossless when input is multiple of 257 | n/a | ✅ |
| P04 | `convert_8_to_16(bgr_u8)` | `tools.singleshot.gamut` | `(bgr_u8) -> bgr_u16` | Output == input * 257 exactly | n/a | ✅ |
| P05 | `dither_floyd_steinberg(bgr_f32_norm)` | `tools.singleshot.gamut` | `(bgr_f32) -> bgr_u8` | Mean of output ≈ mean of input ±0.5 | n/a | ⬜ |
| P06 | `icc_embed_srgb(path)` | `tools.shared.io.write_image_tagged` (reuse) | path → bytes | Exiftool reports `ProfileDescription` = sRGB v4 | — | ✅ |

## Pipeline stages (single-photo workflow)

| Stage | Script | Purpose |
|---|---|---|
| 01 | `pipelines_singleshot/01_inspect.py` | Read EXIF/ICC, write `manifest.json` for the photo |
| 02 | `pipelines_singleshot/02_orient.py` | Apply EXIF transpose; optional user rotation |
| 03 | `pipelines_singleshot/03_segment.py` | RMBG-2.0 → alpha; clean with feather |
| 04 | `pipelines_singleshot/04_white_balance.py` | Auto WB (gray-world default) |
| 05 | `pipelines_singleshot/05_tone.py` | Black point + S-curve + (optional) expose EV |
| 06 | `pipelines_singleshot/06_color.py` | Region-aware OKLCh saturation; subject vs bg |
| 07 | `pipelines_singleshot/07_enhance.py` | Capped unsharp; optional denoise |
| 08 | `pipelines_singleshot/08_iqa.py` | Per-axis IQA + TOPIQ-NR; gate, write report |
| 09 | `pipelines_singleshot/09_output.py` | JPEG Q95 + PNG-RGBA + preview JPEG; sRGB ICC v4 |

Pipeline runner: `pipelines_singleshot/run.py <input.jpg> <out_dir>` orchestrates all stages.

Manifest schema is mirrored from the multi-frame `manifest.json` (single-frame variant; see `pipelines_singleshot/manifest_schema.json`).

## Testing policy

- **Mathematical tests**: pytest unit tests in `tools/singleshot/tests/`. Each function has at least one numerical assertion (identity at neutral parameters, monotonicity where applicable, round-trip error bounds, mass conservation, range bounds).
- **Visual tests**: each stage produces a side-by-side or composited PNG into `tools/singleshot/tests/visual_outputs/`. The assistant runs the pipeline on a representative photo (default: a rotated `IMG_8585.jpeg` from `pieces/_demo/single_smoke/raw/`) and reads each output with the Read tool to assert it looks correct.
- **End-to-end test**: `pytest tools/singleshot/tests/test_e2e_run.py` runs the full pipeline on the demo photo and asserts all stage outputs exist and pass per-axis IQA gate.
- **Empirical validation**: every NEW technique adopted into a default flow MUST go through workspace experimentation policy. Catalog entries marked ⬜ are candidates; ✅ means implemented and tested but does NOT yet imply adoption.

## Banned techniques (do NOT implement)

(See `docs/critical_learnings.md` for full reasoning.)

- CLAHE / local contrast equalization
- AI denoise / AI super-resolution / AI deblur
- USM amount > 0.30
- OKLCh chroma boost > 25% on any region; absolute ceiling +25%
- `cv2.ximgproc.guidedFilter` on small-magnitude OKLab chroma values (NaN bug)
- Per-pixel argmax fusion (winner-take-all) — single-photo doesn't fuse anyway, but flag

Output of any candidate technique that overlaps a banned recipe must explicitly fail the test that asserts it stays within safe bounds.
