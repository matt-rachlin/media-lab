from pathlib import Path

from PIL import Image


def strip_metadata(img: Image.Image) -> Image.Image:
    """Return a copy of the image with all metadata (EXIF, etc.) removed."""
    clean = Image.new(img.mode, img.size)
    clean.putdata(list(img.get_flattened_data()))
    return clean


def default_output_path(input_path: Path, suffix: str = "_stripped") -> Path:
    return input_path.with_stem(input_path.stem + suffix)
