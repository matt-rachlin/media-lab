from pathlib import Path

from PIL import Image, ImageColor


def pad_image(
    img: Image.Image,
    left: int = 0,
    top: int = 0,
    right: int = 0,
    bottom: int = 0,
    color: str = "black",
) -> Image.Image:
    """Add padding to each edge of an image."""
    new_w = img.width + left + right
    new_h = img.height + top + bottom
    fill = ImageColor.getrgb(color)
    padded = Image.new(img.mode, (new_w, new_h), fill)
    padded.paste(img, (left, top))
    return padded


def default_output_path(input_path: Path, suffix: str = "_padded") -> Path:
    return input_path.with_stem(input_path.stem + suffix)
