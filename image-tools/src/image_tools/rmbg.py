from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

_model_cache: dict[str, AutoModelForImageSegmentation] = {}


def load_model(
    model_name: str = "briaai/RMBG-2.0",
    device: str | None = None,
) -> tuple[AutoModelForImageSegmentation, torch.device]:
    """Load the segmentation model, caching it for reuse across batch calls."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    if model_name not in _model_cache:
        model = AutoModelForImageSegmentation.from_pretrained(
            model_name, trust_remote_code=True
        )
        model.to(dev)
        model.eval()
        _model_cache[model_name] = model

    return _model_cache[model_name], dev


def remove_background(
    img: Image.Image,
    model: AutoModelForImageSegmentation | None = None,
    device: torch.device | None = None,
) -> Image.Image:
    """Remove the background from an image, returning an RGBA image with transparent background."""
    if model is None or device is None:
        model, device = load_model()

    orig_size = img.size
    input_rgb = img.convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    input_tensor = transform(input_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        preds = model(input_tensor)[-1].sigmoid().cpu()

    mask = preds[0].squeeze()
    mask_pil = transforms.ToPILImage()(mask)
    mask_resized = mask_pil.resize(orig_size, Image.BILINEAR)

    # Composite: original RGB + predicted alpha mask
    result = img.convert("RGBA")
    mask_array = np.array(mask_resized)
    alpha = (mask_array * 255).astype(np.uint8) if mask_array.max() <= 1.0 else mask_array
    result.putalpha(Image.fromarray(alpha, mode="L"))

    return result


def default_output_path(input_path: Path) -> Path:
    """Always output as .png (alpha channel requires it)."""
    return input_path.with_stem(input_path.stem + "_rmbg").with_suffix(".png")
