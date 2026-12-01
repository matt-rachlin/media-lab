# manifest.json — schema for an image-set

Every `pieces/<piece>/<set>/` has a `manifest.json` that tracks per-set
pipeline state: rotation, classification, features, per-stage completion,
and final-output paths.

Created by `python manifest.py init --piece <P> --set <S> --set-dir <PATH>`
or automatically by `run_set.py` on first run.

## Top-level fields

| Field | Type | Description |
|---|---|---|
| `piece` | string | Piece name (matches `pieces/<piece>/` dir) |
| `set` | string | Image-set name (matches `pieces/<piece>/<set>/` dir) |
| `version` | string | Schema version (`v1`) |
| `created` | string | UTC ISO-8601 timestamp |
| `rotation` | string\|int | `180`, `none`, `90cw`, `90ccw`, `exif`, or `0`/`90`/`180`/`270` |
| `classification` | object | Per-frame category (filled by 01_inspect) |
| `classification_counts` | object | `{dark_bg: 50, mid_bg: 12, colored_light: 2, uv: 18, white_bg: 0}` |
| `frames` | object | `{total, non_uv_for_alignment, strict_aligned, refined_kept}` |
| `features` | array | Per-feature plan (see below) |
| `stages` | object | Per-stage state (see below) |
| `settings` | object | Pipeline parameters (see below) |
| `outputs` | object | Final deliverable paths (relative to set_dir) |

## features[]

Each entry plans one per-feature detail layer:

```json
{
  "name": "opals",
  "mask": "masks/opal.png",
  "score": "chroma_p95 * exposure",
  "top_n": 8,
  "rank_slice": null,
  "ghost_check": "passed"
}
```

| Field | Description |
|---|---|
| `name` | feature name (used in output filenames; e.g. `opals`, `spider`) |
| `mask` | path to mask PNG, relative to set_dir |
| `score` | scoring formula or named scorer (`chroma_p95`, `sharp_x_chroma`, etc.) |
| `top_n` | top-N frames by score to fuse (default 8) |
| `rank_slice` | optional `{start, end}` rank-slice instead of top-N |
| `ghost_check` | `pending`, `passed`, `failed`, or `skipped` (set by 06_5_ghost_check) |

## stages{}

Canonical stage order:

```
01_inspect, 02_bgremove, 03_align, 03_5_drift_check,
04_upscale, 05_base_composite, 06_feature_layer, 06_5_ghost_check,
07_merge_layers, 08_final_grade, 09_output
```

Each value is:

```json
{
  "status": "pending|running|complete|failed|skipped",
  "started_at": "2026-05-22T17:00:00Z",
  "completed_at": "2026-05-22T17:01:30Z",
  "failed_at": "...",
  "outputs": ["path/to/output1", "..."],
  "error": "stderr summary if failed",
  "notes": "free-form"
}
```

## settings{}

```json
{
  "ecc_thresholds": {"trans_px": 10, "rot_deg": 0.5, "scale": 0.015, "cc": 0.50},
  "refinement_threshold_px": 1.0,
  "upscale_factor": 2,
  "vignette": {"center": 58, "edge": 22},
  "saturation": {"subject": 0.15, "painted": 0.25, "opal": 0.15},
  "s_curve": 0.10
}
```

These are the defaults from akm-muller-x. Override per set by hand-editing
the manifest before running the affected stage.

## outputs{}

```json
{
  "final_tif": "final/<piece>_<set>_BR18.tif",
  "final_png": "final/<piece>_<set>_BR18.png",
  "final_hq_jpg": "final/<piece>_<set>_BR18_hq.jpg",
  "preview_jpg": "final/<piece>_<set>_BR18.jpg"
}
```

Paths are relative to `set_dir`. 09_output writes these.

## exports{}

Derived shareable variants from the BR18 master, written by
`tools/pipeline/export.py`. Optional; populated only when the export tool is
run. Keys are preset names (e.g. `web-1920`, `print-13x19`,
`social-square-1080`, `client-zip`).

```json
{
  "web-1920": {
    "path": "exports/web-1920/<piece>_<set>_web-1920.jpg",
    "created_at": "2026-05-22T18:30:00Z",
    "hash": "sha256:<hex>",
    "description": "1920px long-edge JPG Q90 with sRGB ICC."
  }
}
```

Paths are relative to `set_dir`. Full preset catalog: see
`tools/pipeline/exports/`.

## subject_metadata{}

Optional descriptive metadata about the pendant subject. Used by
`tools/catalog/` to build human-facing indexes; **not** consumed by the
pipeline itself.

```json
{
  "artist": "Muller",
  "year": 2025,
  "style": "lampwork-borosilicate",
  "dimensions_mm": [42, 38, 18],
  "weight_g": 35.2,
  "provenance": "direct purchase from artist 2025-11",
  "tags": ["skull", "opal-eyes"]
}
```

## Validation

`manifest.validate(m)` returns a list of error strings (empty == OK).
Checks:

- `piece` and `set` present and non-empty
- `stages` is a dict; each `status` is in the allowed set
- `features` is a list of dicts each with a `name`

Called automatically by `manifest.save()`.
