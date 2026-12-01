#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch",
#   "torchvision",
#   "transformers",
#   "pillow",
#   "numpy",
#   "kornia",
#   "timm",
# ]
# ///
"""Strip the background from b.png using briaai/RMBG-2.0 → b_nobg.png."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

SRC = Path.home() / "Pictures" / "b.png"
DST = Path(__file__).resolve().parent / "b_nobg.png"

os.environ.setdefault("HF_HOME", str(Path(os.environ.get("TMPDIR", "/tmp")) / "hf-cache"))

print(f"loading briaai/RMBG-2.0 (cache: {os.environ['HF_HOME']})…")
model = AutoModelForImageSegmentation.from_pretrained(
    "briaai/RMBG-2.0", trust_remote_code=True
)
torch.set_float32_matmul_precision("high")
device = "cpu"   # GPU is busy with other workloads on this box; CPU is fine for one image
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
image = Image.open(SRC).convert("RGB")
x = transform_image(image).unsqueeze(0).to(device)

with torch.no_grad():
    preds = model(x)[-1].sigmoid().cpu()
mask = transforms.ToPILImage()(preds[0].squeeze()).resize(image.size, Image.LANCZOS)

image.putalpha(mask)
image.save(DST)
print(f"wrote {DST}  ({image.size[0]}×{image.size[1]} RGBA)")
