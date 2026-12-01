from pathlib import Path

from PIL import Image


def crop_image(
    img: Image.Image,
    left: int = 0,
    top: int = 0,
    right: int = 0,
    bottom: int = 0,
) -> Image.Image:
    """Crop an image by removing pixels from each edge."""
    w, h = img.size
    box = (left, top, w - right, h - bottom)
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(
            f"Crop region is empty: offsets ({left}, {top}, {right}, {bottom}) "
            f"exceed image size {w}x{h}"
        )
    return img.crop(box)


def default_output_path(input_path: Path, suffix: str = "_cropped") -> Path:
    return input_path.with_stem(input_path.stem + suffix)
