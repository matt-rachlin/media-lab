from pathlib import Path

from PIL import Image
from PIL.ExifTags import TAGS


def get_image_info(path: Path) -> dict:
    """Gather metadata about an image file."""
    img = Image.open(path)
    stat = path.stat()

    result = {
        "path": str(path),
        "format": img.format,
        "mode": img.mode,
        "width": img.width,
        "height": img.height,
        "file_size": stat.st_size,
    }

    exif = img.getexif()
    if exif:
        exif_data = {}
        for tag_id, value in exif.items():
            tag_name = TAGS.get(tag_id, tag_id)
            exif_data[tag_name] = str(value)
        result["exif"] = exif_data

    return result


def format_file_size(size_bytes: int) -> str:
    """Format bytes as human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}" if unit != "B" else f"{size_bytes} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"
