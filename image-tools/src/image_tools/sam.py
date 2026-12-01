from pathlib import Path

import numpy as np
import torch
from PIL import Image

_model_cache: dict[str, tuple] = {}


def load_model(
    model_name: str = "facebook/sam3",
    device: str | None = None,
) -> tuple:
    """Load the SAM 3 model and processor, caching for reuse across batch calls."""
    from transformers import Sam3Model, Sam3Processor

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    if model_name not in _model_cache:
        processor = Sam3Processor.from_pretrained(model_name)
        model = Sam3Model.from_pretrained(model_name)
        model.to(dev)
        model.eval()
        _model_cache[model_name] = (model, processor, dev)

    return _model_cache[model_name]


def segment_image(
    img: Image.Image,
    prompt: str,
    model,
    processor,
    device: torch.device,
    threshold: float = 0.5,
    mask_threshold: float = 0.5,
) -> list[Image.Image]:
    """Segment objects matching the text prompt, returning RGBA cutout images sorted by score."""
    input_rgb = img.convert("RGB")

    inputs = processor(images=input_rgb, text=prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=inputs.get("original_sizes").tolist(),
    )[0]

    masks = results["masks"]
    scores = results["scores"]

    if len(masks) == 0:
        return []

    # Sort by score descending
    order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)

    rgba_base = img.convert("RGBA")
    img_array = np.array(rgba_base)

    cutouts = []
    for idx in order:
        mask = masks[idx].cpu().numpy().astype(bool)
        alpha = (mask * 255).astype(np.uint8)
        cutout = img_array.copy()
        cutout[:, :, 3] = alpha
        cutouts.append(Image.fromarray(cutout, mode="RGBA"))

    return cutouts


def default_output_path(input_path: Path, index: int) -> Path:
    """Generate output path for a segment: {stem}_sam_{index}.png"""
    return input_path.with_stem(f"{input_path.stem}_sam_{index}").with_suffix(".png")
