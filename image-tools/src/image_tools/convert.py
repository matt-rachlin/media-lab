from pathlib import Path

from PIL import Image

# Map common user-facing format names to Pillow format strings
FORMAT_ALIASES: dict[str, str] = {
    "jpg": "JPEG",
    "jpeg": "JPEG",
    "png": "PNG",
    "webp": "WEBP",
    "bmp": "BMP",
    "tiff": "TIFF",
    "tif": "TIFF",
    "gif": "GIF",
}

# Formats that support a quality parameter
QUALITY_FORMATS = {"JPEG", "WEBP"}

# File extensions for each Pillow format
FORMAT_EXTENSIONS: dict[str, str] = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "BMP": ".bmp",
    "TIFF": ".tiff",
    "GIF": ".gif",
}


def resolve_format(fmt: str) -> str:
    """Resolve a user-facing format name to a Pillow format string."""
    key = fmt.lower().strip(".")
    if key in FORMAT_ALIASES:
        return FORMAT_ALIASES[key]
    raise ValueError(f"Unsupported format: {fmt!r}. Supported: {', '.join(sorted(FORMAT_ALIASES))}")


def convert_image(
    img: Image.Image,
    target_format: str,
    quality: int = 85,
) -> tuple[Image.Image, dict]:
    """Prepare image for saving in the target format. Returns (image, save_kwargs)."""
    pillow_fmt = resolve_format(target_format)
    save_kwargs: dict = {"format": pillow_fmt}

    # JPEG doesn't support alpha — convert RGBA to RGB
    if pillow_fmt == "JPEG" and img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGB")

    if pillow_fmt in QUALITY_FORMATS:
        save_kwargs["quality"] = quality

    return img, save_kwargs


def default_output_path(input_path: Path, target_format: str) -> Path:
    """Generate output path with the new extension."""
    pillow_fmt = resolve_format(target_format)
    ext = FORMAT_EXTENSIONS[pillow_fmt]
    return input_path.with_suffix(ext)
