#!/usr/bin/env python3
"""Wrap pyiqa for no-reference image-quality scores.

Default metrics: NIQE, BRISQUE. MUSIQ added if torch + the musiq weights are
available (downloads on first use). Heavy models like CLIP-IQA can be enabled
with --metric clipiqa.

CLI:
  python iqa_suite.py <image> [--metrics niqe brisque musiq] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def _load_pyiqa():
    try:
        import pyiqa  # type: ignore
        import torch  # type: ignore
    except ImportError as e:
        print(f"error: pyiqa/torch not installed ({e}). install with `pip install pyiqa torch`",
              file=sys.stderr)
        sys.exit(2)
    return pyiqa, torch


def score(image_path: Path, metric_names: list[str]) -> dict:
    pyiqa, torch = _load_pyiqa()
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # pyiqa expects 0..1 float CHW tensor with batch dim
    t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = t.to(device)
    out: dict = {"image": str(image_path), "device": device}
    for name in metric_names:
        try:
            metric = pyiqa.create_metric(name, device=device, as_loss=False)
            v = float(metric(t).item())
            out[name] = round(v, 4)
        except Exception as e:
            out[name] = None
            out[f"{name}_error"] = str(e)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--metrics", nargs="+", default=["niqe", "brisque"],
                    help="pyiqa metric names (e.g. niqe brisque musiq clipiqa)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    p = Path(args.image)
    if not p.exists():
        print(f"error: not found: {p}", file=sys.stderr)
        return 1

    result = score(p, args.metrics)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"image: {p}  device: {result['device']}")
        for m in args.metrics:
            v = result.get(m)
            if v is None:
                err = result.get(f"{m}_error", "unknown")
                print(f"  {m}: ERROR {err}")
            else:
                print(f"  {m}: {v:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
