from pathlib import Path

from PIL import Image


def flip_image(img: Image.Image, horizontal: bool = False, vertical: bool = False) -> Image.Image:
    """Flip image horizontally and/or vertically."""
    result = img
    if horizontal:
        result = result.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if vertical:
        result = result.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return result


def default_output_path(input_path: Path, suffix: str = "_flipped") -> Path:
    return input_path.with_stem(input_path.stem + suffix)
