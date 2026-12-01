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
"""Background removal for /path/to/legacy-data/s1_hdr_spdmef.tif via briaai/RMBG-2.0.

Preserves the source's 16-bit color depth — output is a 16-bit RGBA TIFF.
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

SRC = Path.home() / "GLASS" / "s1_hdr_spdmef.tif"
DST = Path.home() / "GLASS" / "lyons-certo-lime.tif"

os.environ.setdefault(
    "HF_HOME", str(Path(os.environ.get("TMPDIR", "/tmp")) / "hf-cache")
)

print(f"loading briaai/RMBG-2.0 (cache: {os.environ['HF_HOME']})…")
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

print(f"reading {SRC}")
src16 = tifffile.imread(SRC)
if src16.ndim != 3 or src16.shape[2] != 3:
    print(f"ERROR: expected (H,W,3), got {src16.shape}", file=sys.stderr)
    sys.exit(1)
print(f"  source: {src16.shape} {src16.dtype} range=[{src16.min()}, {src16.max()}]")

# Build an 8-bit PIL view ONLY for the mask predictor. The 16-bit data is
# preserved for the final composite.
if src16.dtype == np.uint16:
    src8 = (src16.astype(np.float32) / 65535.0 * 255).astype(np.uint8)
elif src16.dtype == np.uint8:
    src8 = src16
else:
    src8 = np.clip(src16, 0, 255).astype(np.uint8)
pil8 = Image.fromarray(src8, mode="RGB")
x = transform_image(pil8).unsqueeze(0).to(device)

print("running RMBG-2.0…")
with torch.no_grad():
    preds = model(x)[-1].sigmoid().cpu()
mask_small = transforms.ToPILImage()(preds[0].squeeze())
mask = mask_small.resize((src16.shape[1], src16.shape[0]), Image.LANCZOS)
mask_arr = np.asarray(mask, dtype=np.float32) / 255.0
print(f"  mask: {mask_arr.shape} range=[{mask_arr.min():.3f}, {mask_arr.max():.3f}]")

if src16.dtype == np.uint16:
    alpha16 = (mask_arr * 65535.0 + 0.5).astype(np.uint16)
    rgba = np.dstack([src16, alpha16]).astype(np.uint16)
else:
    alpha8 = (mask_arr * 255.0 + 0.5).astype(np.uint8)
    rgba = np.dstack([src16, alpha8])

print(f"writing {DST}  ({rgba.shape} {rgba.dtype})")
tifffile.imwrite(
    DST,
    rgba,
    photometric="rgb",
    extrasamples=("unassalpha",),  # straight (non-premultiplied) alpha
    compression="zlib",
)
print(f"wrote {DST}  ({rgba.shape[1]}×{rgba.shape[0]} RGBA, {rgba.dtype})")
