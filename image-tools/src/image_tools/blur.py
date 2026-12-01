from pathlib import Path

from PIL import Image, ImageFilter


def blur_gaussian(img: Image.Image, radius: float = 2.0) -> Image.Image:
    """Apply gaussian blur."""
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def blur_box(img: Image.Image, radius: int = 2) -> Image.Image:
    """Apply box blur."""
    return img.filter(ImageFilter.BoxBlur(radius=radius))


BLUR_MODES = {
    "gaussian": blur_gaussian,
    "box": blur_box,
}


def default_output_path(input_path: Path, suffix: str = "_blurred") -> Path:
    return input_path.with_stem(input_path.stem + suffix)
