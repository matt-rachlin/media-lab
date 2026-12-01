from pathlib import Path

from PIL import Image, ImageEnhance


def adjust_image(
    img: Image.Image,
    brightness: float | None = None,
    contrast: float | None = None,
    saturation: float | None = None,
) -> Image.Image:
    """Adjust brightness, contrast, and/or saturation.

    Values are multipliers: 1.0 = no change, <1.0 = decrease, >1.0 = increase.
    """
    result = img
    if brightness is not None:
        result = ImageEnhance.Brightness(result).enhance(brightness)
    if contrast is not None:
        result = ImageEnhance.Contrast(result).enhance(contrast)
    if saturation is not None:
        result = ImageEnhance.Color(result).enhance(saturation)
    return result


def default_output_path(input_path: Path, suffix: str = "_adjusted") -> Path:
    return input_path.with_stem(input_path.stem + suffix)
