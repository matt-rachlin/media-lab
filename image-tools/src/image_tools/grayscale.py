from pathlib import Path

from PIL import Image, ImageOps


def to_grayscale(img: Image.Image) -> Image.Image:
    """Convert image to grayscale."""
    return ImageOps.grayscale(img)


def to_sepia(img: Image.Image) -> Image.Image:
    """Convert image to sepia tone."""
    gray = ImageOps.grayscale(img)
    sepia = Image.merge(
        "RGB",
        (
            gray.point(lambda p: min(255, int(p * 1.2))),
            gray.point(lambda p: int(p * 1.0)),
            gray.point(lambda p: int(p * 0.8)),
        ),
    )
    return sepia


def to_inverted(img: Image.Image) -> Image.Image:
    """Invert image colors."""
    if img.mode == "RGBA":
        r, g, b, a = img.split()
        rgb = Image.merge("RGB", (r, g, b))
        inverted = ImageOps.invert(rgb)
        ri, gi, bi = inverted.split()
        return Image.merge("RGBA", (ri, gi, bi, a))
    return ImageOps.invert(img.convert("RGB"))


MODES = {
    "grayscale": to_grayscale,
    "sepia": to_sepia,
    "invert": to_inverted,
}


def default_output_path(input_path: Path, mode: str, suffix: str | None = None) -> Path:
    s = suffix or f"_{mode}"
    return input_path.with_stem(input_path.stem + s)
