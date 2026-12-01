# multi-frame-photo-pipeline Pipelines

Canonical, dataset-agnostic pipeline scripts. Each takes ``--set-dir`` pointing
at a ``pieces/<piece>/<image-set>/`` directory, reads ``manifest.json`` for
parameters, writes outputs into stage subdirs, and updates the manifest with
completion records under ``stages.<stage_key>``.

All scripts:

* expect Python at ``/data/projects/mcam/.venv/bin/python`` (cv2, tifffile,
  torch, transformers, scipy);
* log to ``<set-dir>/logs/<stage>.log``;
* are idempotent — re-running a completed stage is a no-op without ``--force``;
* exit non-zero on failure with a traceback in the log.

## Stages

| # | Script | Purpose | Key inputs | Key outputs |
|---|---|---|---|---|
| 01 | `01_inspect.py` | Inventory + classify frames; write initial manifest | `raw/*.{jpeg,tif,...}` | `manifest.json`, `stats/inventory.json` |
| 02 | `02_bgremove.py` | RMBG-2.0 per frame, base silhouette, feature masks | `raw/`, `manifest.features` | `bgremoved_each/_alpha_only/`, `masks/silhouette.png`, `masks/<feature>.png` |
| 03 | `03_align.py` | Strict ECC + multi-stage sub-pixel refinement (UV excluded) | `raw/`, `bgremoved_each/`, `masks/silhouette.png` | `warped_strict/visible/`, `warped_refined/visible/`, `logs/align_*.json` |
| 03.5 | `03_5_drift_check.py` | Conditional union silhouette + per-frame bg inpaint | `align_refined.json` | `masks/silhouette_union.png` (if triggered), `logs/drift_decision.json` |
| 04 | `04_upscale.py` | 2x Lanczos refined-kept frames + masks | `warped_refined/visible/`, `masks/` | `warped_refined/upscaled_2x/`, `masks/*_2x.png` |
| 05 | `05_base_composite.py` | 3-stack hierarchical Mertens + chromax-opal + shadows + vignette | upscaled_2x, masks | `intermediates/BR9_base_2x.{tif,png,jpg,_hq.jpg}` |
| 06 | `06_feature_layer.py` | Per-feature Mertens layer; one per manifest feature | BR9 base, upscaled_2x, feature masks | `intermediates/layer_<feature>_2x.{tif,png,jpg,_hq.jpg}` |
| 06.5 | `06_5_ghost_check.py` | Detect doubled thin-line edges in each layer | BR9 base, layer tifs | `logs/ghost_check.json` |
| 07 | `07_merge_layers.py` | Auto-pick mask-weighted vs blur+Mertens merge | BR9 base, layer tifs, ghost decisions | `intermediates/BR17_merged_2x.{tif,png,jpg,_hq.jpg}` |
| 08 | `08_final_grade.py` | Region-aware OKLCh saturation + sine S-curve | BR17 merged | `intermediates/BR18_color_boost.{tif,png,jpg,_hq.jpg}` |
| 09 | `09_output.py` | Assemble final deliverables under `final/` | BR18, silhouette_2x | `final/<piece>_<set>_BR18.{tif,png,jpg,_hq.jpg}` |

## Running

Single stage:

```bash
/data/projects/mcam/.venv/bin/python -m pipelines.01_inspect \
    --set-dir pieces/muller/laid-back-doll/
```

(Or directly: `python pipelines/01_inspect.py --set-dir ...`.)

End-to-end via `tools/pipeline/run_set.py` (not part of this directory).

## Per-stage I/O contract

* Every stage reads at most `manifest.json`, `logs/*.json` from earlier stages,
  and files at well-known locations under `<set-dir>`.
* Every stage writes outputs under explicit subdirs and records them in
  `manifest['stages']['<key>'] = {completed_at, outputs, notes}`.
* The operational silhouette is whichever of `masks/silhouette.png` or
  `masks/silhouette_union.png` the manifest's `operational_silhouette` field
  points at after stage 03.5 (set there even when 03.5 is a no-op).
* Output naming everywhere: `BR<stage>_<descriptor>.{tif,png,jpg,_hq.jpg}` for
  intermediates; `<piece>_<set>_BR18.{tif,png,jpg,_hq.jpg}` for deliverables.

## Manifest

See `manifest_schema.json` for the full schema. Hand-edit `features` and
optional `mask_roi` entries before stage 02 if you want manual ROI masks
instead of Hough/chroma autoesgeneration. Tunables for stages 05 and 08 live
under `base_composite` and `final_grade` respectively.

## Empirical guarantees baked in

* CAT16 is NOT used anywhere (per audit Q2).
* UV frames are excluded from the alignment pool; colored_light and white_bg
  ARE included (audit Q1).
* No skip rule on stage 04 — every refined-kept frame is upscaled (audit Q3).
* All three BR9 stacks (sharp/opal/align) are independently fused (audit Q5).
* `03_align.py` includes the memory-safety patch — frames are re-read from
  disk during refinement, never cached as a list (audit Q7).
* The σ=2.0 low/high-freq split is preserved as the legacy default with a
  noted soft seam. TODO: replace with a Laplacian pyramid blend (audit Q8).

## Shared library imports

Stages import helpers from `tools.shared.{manifest, logging, color, io}`. Each
stage carries an in-file fallback so it can be loaded for static analysis
before `tools/shared/` exists; once that package lands, those fallbacks become
dead code paths.
