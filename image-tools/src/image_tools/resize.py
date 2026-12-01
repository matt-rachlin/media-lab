from io import BytesIO
from pathlib import Path

from PIL import Image


def resize_by_dimensions(
    img: Image.Image,
    width: int | None = None,
    height: int | None = None,
) -> Image.Image:
    """Resize image to exact dimensions. If only one is given, scale proportionally."""
    orig_w, orig_h = img.size
    if width and height:
        new_size = (width, height)
    elif width:
        ratio = width / orig_w
        new_size = (width, round(orig_h * ratio))
    elif height:
        ratio = height / orig_h
        new_size = (round(orig_w * ratio), height)
    else:
        return img
    return img.resize(new_size, Image.Resampling.LANCZOS)


def resize_by_scale(img: Image.Image, scale: float) -> Image.Image:
    """Resize image by a scale factor."""
    new_size = (round(img.width * scale), round(img.height * scale))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def resize_to_max_size(
    img: Image.Image,
    max_bytes: int,
    fmt: str = "JPEG",
    initial_quality: int = 85,
) -> tuple[Image.Image, int]:
    """Resize image to fit under max_bytes. Returns (image, quality_used).

    First tries lowering quality. If that's not enough, scales dimensions down.
    """
    quality = initial_quality
    current = img.copy()

    while quality >= 10:
        buf = BytesIO()
        save_kwargs: dict = {"format": fmt}
        if fmt in ("JPEG", "WEBP"):
            save_kwargs["quality"] = quality
        current.save(buf, **save_kwargs)
        if buf.tell() <= max_bytes:
            return current, quality
        quality -= 5

    # Quality alone wasn't enough — scale down iteratively
    scale = 0.9
    while scale > 0.1:
        current = resize_by_scale(img, scale)
        buf = BytesIO()
        save_kwargs = {"format": fmt}
        if fmt in ("JPEG", "WEBP"):
            save_kwargs["quality"] = 10
        current.save(buf, **save_kwargs)
        if buf.tell() <= max_bytes:
            return current, 10
        scale -= 0.1

    return current, 10


def parse_size_string(size_str: str) -> int:
    """Parse a human-readable size string like '1M', '500K', '2.5M' into bytes."""
    size_str = size_str.strip().upper()
    multipliers = {"B": 1, "K": 1024, "KB": 1024, "M": 1024**2, "MB": 1024**2}
    for suffix, mult in sorted(multipliers.items(), key=lambda x: -len(x[0])):
        if size_str.endswith(suffix):
            num = size_str[: -len(suffix)]
            return int(float(num) * mult)
    return int(size_str)


def default_output_path(input_path: Path, suffix: str = "_resized") -> Path:
    """Generate default output path by adding suffix before extension."""
    return input_path.with_stem(input_path.stem + suffix)
