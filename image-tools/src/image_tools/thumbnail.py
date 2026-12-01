from pathlib import Path

from PIL import Image


def make_thumbnail(img: Image.Image, max_width: int, max_height: int) -> Image.Image:
    """Resize image to fit within bounding box, preserving aspect ratio.

    Unlike resize, this never upscales — only shrinks if needed.
    """
    result = img.copy()
    result.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
    return result


def parse_size(size_str: str) -> tuple[int, int]:
    """Parse a WxH size string like '200x200' into (width, height)."""
    parts = size_str.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid size format: {size_str!r}. Use WxH (e.g. 200x200).")
    return int(parts[0]), int(parts[1])


def default_output_path(input_path: Path, suffix: str = "_thumb") -> Path:
    return input_path.with_stem(input_path.stem + suffix)
