# tools/pipeline — orchestrator

Coordinates the canonical pipeline scripts in `pipelines/` and manages
per-image-set state via `manifest.json`.

## Layout

```
tools/pipeline/
├── README.md             this file
├── __init__.py
├── manifest.py           library + CLI for manifest.json
├── manifest_schema.md    schema reference for manifest.json
├── run_set.py            run the full pipeline on one set
├── run_stage.py          run a single stage on one set
├── resume.py             resume from the next incomplete stage
└── status.py             one-screen status report
```

The pipeline stage scripts live in `pipelines/`:

```
01_inspect, 02_bgremove, 03_align, 03_5_drift_check,
04_upscale, 05_base_composite, 06_feature_layer, 06_5_ghost_check,
07_merge_layers, 08_final_grade, 09_output
```

Each stage script accepts `--set-dir <path>` and updates `manifest.json`
on success. The orchestrator invokes them via subprocess and captures
output to `<set_dir>/logs/`.

## Quick start

```bash
# Init a new image-set manifest (or rely on run_set to auto-init)
python tools/pipeline/manifest.py init \
    --piece muller-skull-foo \
    --set 2026-05-20-shoot-1 \
    --set-dir pieces/muller-skull-foo/2026-05-20-shoot-1/

# Run the full pipeline (skips already-complete stages)
python tools/pipeline/run_set.py muller-skull-foo/2026-05-20-shoot-1

# Show what would run, no execution
python tools/pipeline/run_set.py muller-skull-foo/2026-05-20-shoot-1 --dry-run

# Resume from the next incomplete stage
python tools/pipeline/resume.py muller-skull-foo/2026-05-20-shoot-1

# Re-run one stage
python tools/pipeline/run_stage.py muller-skull-foo/2026-05-20-shoot-1 05_base_composite

# Run a slice
python tools/pipeline/run_set.py muller-skull-foo/2026-05-20-shoot-1 \
    --from 03_align --to 04_upscale

# Force a rerun of everything (clobber complete stages)
python tools/pipeline/run_set.py muller-skull-foo/2026-05-20-shoot-1 --force

# Status snapshot
python tools/pipeline/status.py muller-skull-foo/2026-05-20-shoot-1
```

## Set argument

The first positional arg accepts either:

- a shorthand `<piece>/<set>` (resolved against `pieces/`), or
- a relative/absolute path to a set directory.

## Logging

Each `run_set.py` invocation writes `logs/run_<UTC-timestamp>.log` under
the set dir. Each `run_stage.py` invocation writes
`logs/<stage>_<UTC-timestamp>.log`. Stdout+stderr from every subprocess
are streamed both to the console and the log.

## Manifest

See `manifest_schema.md`. Library API:

```python
from tools.pipeline import manifest
m = manifest.load(set_dir)
manifest.mark_stage_complete(set_dir, "05_base_composite",
                             outputs=["intermediates/base_BR9.tif"])
```

`manifest.save()` validates the manifest schema and writes atomically.
`manifest.STAGES` is the canonical ordered stage list.

## Per-feature handling (06_feature_layer)

`06_feature_layer` is invoked once per entry in `manifest.features[]`,
with `--feature <name>` appended. The feature's plan (mask, score,
top_n) lives in the manifest; the stage script reads it.

## Failure semantics

If any stage subprocess exits non-zero, `run_set.py` marks that stage
`failed`, prints the resume command, and exits with the subprocess's
return code. No further stages run.

## Notes

- `tools/pipeline/` does NOT import from `pipelines/`. All stage scripts
  are invoked as subprocesses so they can crash independently and we can
  capture their output.
- `PYTHONPATH` is set to include the workspace root so stage scripts can
  `from tools.shared import ...` freely.
- Manifest is JSON, schema-validated on every save.
