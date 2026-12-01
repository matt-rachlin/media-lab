from pathlib import Path

from PIL import Image, ImageFilter


def sharpen_image(
    img: Image.Image,
    radius: float = 2.0,
    percent: int = 150,
    threshold: int = 3,
) -> Image.Image:
    """Sharpen image using unsharp mask."""
    return img.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))


def default_output_path(input_path: Path, suffix: str = "_sharpened") -> Path:
    return input_path.with_stem(input_path.stem + suffix)
