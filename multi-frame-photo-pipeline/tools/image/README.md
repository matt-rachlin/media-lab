# image tools

CLI utilities for inspecting and analyzing single frames or stacks of frames in the multi-frame-photo-pipeline workflow.

All tools accept a path and print to stdout by default. Pass `--json` for machine-readable output.

| tool                | purpose                                                              |
|---------------------|----------------------------------------------------------------------|
| `inspect_frame.py`  | EXIF + dims + luma + sharpness + chroma + bucket classification (named `_frame` to avoid stdlib `inspect` shadow) |
| `color_analysis.py` | OKLab/OKLCh region report: chroma percentiles, mean L/a/b, hue hist, CCT |
| `sharpness.py`      | Tenengrad + Forstner; ranks a directory top-N by sharpness          |
| `drift_check.py`    | Median sub-pixel ECC shift across a warped stack (Stage 3.5)        |
| `ghost_detect.py`   | High-freq energy ratio in thin-feature zones (carved-line ghosting) |
| `compare_grid.py`   | Side-by-side grid (full subject + 100%-zoom region crops)           |
| `mask_viz.py`       | Overlay mask on frame at chosen color/opacity                       |
| `region_segment.py` | Hertzmann-Seitz GMM (k=5) or chroma-threshold region segmentation   |
| `iqa_suite.py`      | Wrap pyiqa (NIQE, BRISQUE, MUSIQ, ...)                              |
| `metrics_cli.py`    | Generic metric runner: tenengrad / chroma_p95 / opal_score / ...    |

Shared library is at `../shared/` (colorspaces, metrics, io, masks, manifest).
