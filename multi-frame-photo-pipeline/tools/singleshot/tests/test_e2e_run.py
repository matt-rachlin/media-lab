"""End-to-end smoke test for the single-photo pipeline.

Runs `pipelines_singleshot.run.run` on the workspace demo JPEG and asserts:
  - all 6 output files exist
  - the side-by-side compare image exists
  - the IQA gate produces a verdict (pass OR fail)
  - the manifest records every stage

This is the regression gate for the singleshot workflow. Visual review of the
outputs is documented in `tools/singleshot/tests/visual_outputs/` (the
assistant reads them with the Read tool, not the test suite).
"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
DEMO_JPEG = (
    ROOT / "pieces" / "_demo" / "muller-laid-back-doll-mini" / "raw" / "IMG_8360.jpeg"
)


@pytest.mark.skipif(not DEMO_JPEG.exists(), reason="demo JPEG missing")
def test_pipeline_end_to_end(tmp_path):
    from pipelines_singleshot import run as pipeline

    manifest = pipeline.run(DEMO_JPEG, tmp_path, skip_segment=True)

    # Outputs
    for key in ("tif", "png", "hq_jpg", "jpg_2048", "jpg_1200", "jpg_1080sq"):
        stage_value = manifest["stages"]["09_output"].get(key)
        assert stage_value, f"missing output {key} in manifest"
        assert Path(stage_value).exists(), f"file {stage_value} not on disk"
        assert Path(stage_value).stat().st_size > 0, f"empty file {stage_value}"

    # Compare image exists
    assert Path(manifest["compare_image"]).exists()

    # Every stage represented
    for stage in (
        "01_inspect", "02_orient", "03_segment", "04_wb",
        "05_tone", "06_color", "07_enhance", "08_iqa", "09_output",
    ):
        assert stage in manifest["stages"], f"missing stage {stage}"

    # IQA has scores and a verdict
    iqa = manifest["stages"]["08_iqa"]
    for axis in ("sharpness", "exposure", "colour", "noise", "dynamic_range"):
        assert axis in iqa["scores"]
        assert 0.0 <= iqa["scores"][axis] <= 1.0
    assert isinstance(iqa["gate_pass"], bool)
    assert isinstance(iqa["gate_reasons"], list)
