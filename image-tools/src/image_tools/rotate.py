from pathlib import Path

from PIL import Image


def rotate_image(
    img: Image.Image,
    angle: float,
    expand: bool = True,
    background: str = "black",
) -> Image.Image:
    """Rotate image by given degrees counter-clockwise.

    For 90/180/270, uses lossless transpose. For arbitrary angles, uses affine rotation.
    """
    # Use fast lossless transpose for right-angle rotations
    transpose_map = {
        90: Image.Transpose.ROTATE_90,
        180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_270,
    }
    int_angle = int(angle) if angle == int(angle) else None
    if int_angle in transpose_map:
        return img.transpose(transpose_map[int_angle])

    from PIL import ImageColor

    fill = ImageColor.getrgb(background)
    return img.rotate(angle, expand=expand, fillcolor=fill, resample=Image.Resampling.BICUBIC)


def default_output_path(input_path: Path, suffix: str = "_rotated") -> Path:
    return input_path.with_stem(input_path.stem + suffix)
