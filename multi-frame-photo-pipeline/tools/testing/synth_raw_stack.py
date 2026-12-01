#!/usr/bin/env python3
"""Synthesize a tiny raw-frame stack for cabinet E2E and developer smokes.

The cabinet raw-set importer (`apps/cabinet/backend/app/importers/raw_set.py`)
moves a directory of whitelisted image files into the canonical per-set tree
under `pieces/<piece>/<set>/raw/`. For end-to-end tests we need a source
directory that:

  - Lives OUTSIDE the workspace (the importer rejects in-workspace sources
    on purpose — see spec §9.2 B).
  - Contains a handful of small JPEGs the importer's whitelist accepts
    (`.jpeg` / `.jpg` are among the 12 whitelisted extensions per PR-3).
  - Is deterministic enough that repeated runs land identical bytes (so
    Playwright snapshot diffs stay quiet).

This helper exists so PR-10's E2E + the operator's offline smoke share a
single small generator. It deliberately produces TINY (256x256) random JPEGs:
no IQA gates apply at intake; the importer only counts frames + records the
manifest stub.

Usage:

    python tools/testing/synth_raw_stack.py --out /tmp/cabinet_e2e_raw --count 5

Or from Python:

    from tools.testing.synth_raw_stack import synth_stack
    out = synth_stack(Path("/tmp/cabinet_e2e_raw"), count=5)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def synth_stack(
    out_dir: Path,
    *,
    count: int = 5,
    size: int = 256,
    seed: int = 20260523,
) -> list[Path]:
    """Produce `count` deterministic JPEGs under `out_dir`.

    Args:
        out_dir: target directory; created if missing; existing files of the
            same name are overwritten so re-runs are idempotent.
        count: number of frames to emit (default 5 = the PR-10 task brief).
        size: square edge length in pixels (default 256; "tiny" per brief).
        seed: numpy RNG seed; identical for byte-identical output.

    Returns:
        List of absolute paths in emission order.
    """
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths: list[Path] = []
    for i in range(count):
        # 8-bit RGB random noise. Importer ignores content; cabinet's intake
        # only reads file extension + counts. A noise image is fine and
        # keeps file size tiny (~10 KB at 256x256 Q85).
        arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        out = out_dir / f"IMG_{i:04d}.jpg"
        img.save(out, format="JPEG", quality=85)
        paths.append(out.resolve())
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output directory (created if missing; MUST live outside the multi-frame-photo-pipeline workspace)",
    )
    parser.add_argument("--count", type=int, default=5, help="number of frames (default 5)")
    parser.add_argument("--size", type=int, default=256, help="square edge in px (default 256)")
    parser.add_argument("--seed", type=int, default=20260523, help="RNG seed for repeatability")
    args = parser.parse_args(argv)
    paths = synth_stack(args.out, count=args.count, size=args.size, seed=args.seed)
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
