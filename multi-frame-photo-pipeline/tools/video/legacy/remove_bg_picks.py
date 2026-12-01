#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch",
#   "torchvision",
#   "transformers",
#   "pillow",
#   "numpy",
#   "tifffile",
#   "kornia",
#   "timm",
# ]
# ///
"""Batch RMBG-2.0 on every image in ~/GLASS/picks/.

Output: <name>-transparent.tif next to each original (16-bit RGBA TIFF,
deflate compressed). Source 16-bit color depth preserved.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

PICKS = Path.home() / "GLASS" / "picks"
EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

os.environ.setdefault(
    "HF_HOME", str(Path(os.environ.get("TMPDIR", "/tmp")) / "hf-cache")
)

inputs = sorted(p for p in PICKS.iterdir()
                if p.is_file() and p.suffix.lower() in EXTS
                and "-transparent" not in p.stem)
if not inputs:
    print(f"no images in {PICKS}", file=sys.stderr)
    sys.exit(1)

print(f"found {len(inputs)} input(s):")
for p in inputs:
    print(f"  {p.name}")

print(f"\nloading briaai/RMBG-2.0 (cache: {os.environ['HF_HOME']})…")
model = AutoModelForImageSegmentation.from_pretrained(
    "briaai/RMBG-2.0", trust_remote_code=True
)
torch.set_float32_matmul_precision("high")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}")
model.to(device).eval()

IMAGE_SIZE = (1024, 1024)
transform_image = transforms.Compose(
    [
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def load_rgb(path: Path) -> tuple[np.ndarray, str]:
    """Load an image as RGB. Return (uint16_or_uint8 array, source_dtype_name)."""
    if path.suffix.lower() in (".tif", ".tiff"):
        arr = tifffile.imread(path)
        if arr.ndim != 3:
            raise RuntimeError(f"{path}: expected 3-channel TIFF, got shape {arr.shape}")
        if arr.shape[2] >= 3:
            return arr[..., :3], str(arr.dtype)
        raise RuntimeError(f"{path}: unsupported channel count {arr.shape[2]}")
    # PNG/JPEG via PIL → RGB uint8
    pil = Image.open(path).convert("RGB")
    return np.asarray(pil), "uint8"


def process_one(src: Path) -> None:
    dst = src.with_name(f"{src.stem}-transparent.tif")
    if dst.exists():
        print(f"  [skip exists] {dst.name}")
        return
    print(f"\n=== {src.name} → {dst.name} ===")
    rgb, src_dtype = load_rgb(src)
    print(f"  loaded: shape={rgb.shape} dtype={src_dtype} "
          f"range=[{rgb.min()}, {rgb.max()}]")

    # 8-bit copy for the mask predictor
    if rgb.dtype == np.uint16:
        rgb8 = (rgb.astype(np.float32) / 65535.0 * 255).astype(np.uint8)
    elif rgb.dtype == np.uint8:
        rgb8 = rgb
    else:
        rgb8 = np.clip(rgb, 0, 255).astype(np.uint8)
    pil8 = Image.fromarray(rgb8, mode="RGB")
    x = transform_image(pil8).unsqueeze(0).to(device)

    print("  running RMBG-2.0…")
    with torch.no_grad():
        preds = model(x)[-1].sigmoid().cpu()
    mask_small = transforms.ToPILImage()(preds[0].squeeze())
    mask = mask_small.resize((rgb.shape[1], rgb.shape[0]), Image.LANCZOS)
    mask_arr = np.asarray(mask, dtype=np.float32) / 255.0
    print(f"  mask coverage: {(mask_arr > 0.5).mean()*100:.1f}% (>0.5), "
          f"mean={mask_arr.mean()*100:.1f}%")

    if rgb.dtype == np.uint16:
        alpha = (mask_arr * 65535.0 + 0.5).astype(np.uint16)
        rgba = np.dstack([rgb, alpha]).astype(np.uint16)
    else:
        alpha = (mask_arr * 255.0 + 0.5).astype(np.uint8)
        rgba = np.dstack([rgb, alpha])

    print(f"  writing {dst.name} ({rgba.shape} {rgba.dtype})")
    tifffile.imwrite(
        dst,
        rgba,
        photometric="rgb",
        extrasamples=("unassalpha",),  # straight (non-premultiplied) alpha
        compression="zlib",
    )
    print(f"  wrote {dst}  ({rgba.shape[1]}×{rgba.shape[0]} RGBA, {rgba.dtype})")


for src in inputs:
    try:
        process_one(src)
    except Exception as e:
        print(f"  FAILED {src.name}: {e}", file=sys.stderr)

print("\ndone")
