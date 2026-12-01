"""Generate synthetic test fixture images for golden testing."""

import shutil
from pathlib import Path

import piexif
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from image_tools.cli import app

FIXTURES_DIR = Path(__file__).parent / "fixtures"
GOLDEN_DIR = FIXTURES_DIR / "golden"


def create_input_rgb() -> Path:
    """Create a 100x80 RGB PNG with four colored quadrants and a 1px black border.

    Layout (coordinates inclusive):
      - 1px black border on all edges (row 0, row 79, col 0, col 99)
      - Top-left red:     (1,1)  - (49,39)
      - Top-right green:  (50,1) - (98,39)
      - Bottom-left blue: (1,40) - (49,78)
      - Bottom-right white:(50,40)-(98,78)

    Embeds EXIF data: Orientation=1, Model="TestCamera".
    """
    img = Image.new("RGB", (100, 80), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Top-left: red
    draw.rectangle([1, 1, 49, 39], fill=(255, 0, 0))
    # Top-right: green
    draw.rectangle([50, 1, 98, 39], fill=(0, 255, 0))
    # Bottom-left: blue
    draw.rectangle([1, 40, 49, 78], fill=(0, 0, 255))
    # Bottom-right: white
    draw.rectangle([50, 40, 98, 78], fill=(255, 255, 255))

    # Embed EXIF data
    exif_dict = {
        "0th": {
            piexif.ImageIFD.Orientation: 1,
            piexif.ImageIFD.Model: "TestCamera",
        },
    }
    exif_bytes = piexif.dump(exif_dict)

    path = FIXTURES_DIR / "input.png"
    img.save(path, exif=exif_bytes)
    return path


def create_input_rgba() -> Path:
    """Create a 100x80 RGBA PNG with four colored quadrants and diagonal alpha gradient.

    Same quadrant layout as the RGB version but in RGBA mode.
    Alpha channel has a diagonal gradient: top-left corner alpha=0,
    bottom-right corner alpha=255.
    """
    img = Image.new("RGBA", (100, 80), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Draw quadrants with full opacity first (alpha will be overwritten)
    # Top-left: red
    draw.rectangle([1, 1, 49, 39], fill=(255, 0, 0, 255))
    # Top-right: green
    draw.rectangle([50, 1, 98, 39], fill=(0, 255, 0, 255))
    # Bottom-left: blue
    draw.rectangle([1, 40, 49, 78], fill=(0, 0, 255, 255))
    # Bottom-right: white
    draw.rectangle([50, 40, 98, 78], fill=(255, 255, 255, 255))

    # Apply semi-transparent diagonal alpha gradient
    # top-left (0,0) -> alpha=0, bottom-right (99,79) -> alpha=255
    pixels = img.load()
    max_dist = 99 + 79  # maximum Manhattan distance from top-left
    for y in range(80):
        for x in range(100):
            r, g, b, _a = pixels[x, y]
            alpha = int((x + y) / max_dist * 255)
            pixels[x, y] = (r, g, b, alpha)

    path = FIXTURES_DIR / "input_rgba.png"
    img.save(path)
    return path


runner = CliRunner()


def run_golden(args: list[str], input_src: Path, output_name: str, work_dir: Path):
    """Run a CLI command and copy the output to the golden directory."""
    # Copy input to work dir
    input_copy = work_dir / input_src.name
    shutil.copy2(input_src, input_copy)

    # Replace {input} placeholder with actual path
    resolved_args = [str(input_copy) if a == "{input}" else a for a in args]

    result = runner.invoke(app, resolved_args)
    if result.exit_code != 0:
        raise RuntimeError(
            f"Command failed (exit {result.exit_code}): {' '.join(resolved_args)}\n{result.stdout}"
        )

    # Find the output file (the new file in work_dir that isn't the input)
    output_flag_indices = [i for i, a in enumerate(resolved_args) if a in ("-o", "--output")]
    if output_flag_indices:
        output_file = Path(resolved_args[output_flag_indices[0] + 1])
    else:
        candidates = [f for f in work_dir.iterdir() if f.is_file() and f != input_copy]
        if len(candidates) != 1:
            raise RuntimeError(f"Expected 1 output file, found {len(candidates)}: {candidates}")
        output_file = candidates[0]

    golden_path = GOLDEN_DIR / output_name
    shutil.copy2(output_file, golden_path)
    print(f"  {output_name}")


def generate_all_goldens(rgb_input: Path, rgba_input: Path):
    """Generate all golden reference images."""
    import tempfile

    commands = [
        # resize
        (["resize", "{input}", "--width", "50"], rgb_input, "resize_w50.png"),
        (["resize", "{input}", "--height", "40"], rgb_input, "resize_h40.png"),
        (["resize", "{input}", "--scale", "0.5"], rgb_input, "resize_s50.png"),
        (["resize", "{input}", "--width", "50", "--height", "40"], rgb_input, "resize_w50_h40.png"),
        # convert
        (["convert", "{input}", "--to", "jpg"], rgb_input, "convert.jpg"),
        (["convert", "{input}", "--to", "webp"], rgb_input, "convert.webp"),
        (["convert", "{input}", "--to", "bmp"], rgb_input, "convert.bmp"),
        (["convert", "{input}", "--to", "jpg"], rgba_input, "convert_rgba.jpg"),
        # crop
        (["crop", "{input}", "--left", "10"], rgb_input, "crop_left.png"),
        (["crop", "{input}", "--top", "10", "--bottom", "10"], rgb_input, "crop_tb.png"),
        (
            [
                "crop",
                "{input}",
                "--left",
                "5",
                "--top",
                "5",
                "--right",
                "5",
                "--bottom",
                "5",
            ],
            rgb_input,
            "crop_all.png",
        ),
        # pad
        (["pad", "{input}", "--right", "20", "--color", "red"], rgb_input, "pad_right.png"),
        (
            [
                "pad",
                "{input}",
                "--left",
                "10",
                "--top",
                "10",
                "--right",
                "10",
                "--bottom",
                "10",
                "--color",
                "#00ff00",
            ],
            rgb_input,
            "pad_all.png",
        ),
        # rotate
        (["rotate", "{input}", "--angle", "90"], rgb_input, "rotate_90.png"),
        (["rotate", "{input}", "--angle", "180"], rgb_input, "rotate_180.png"),
        (["rotate", "{input}", "--angle", "270"], rgb_input, "rotate_270.png"),
        (["rotate", "{input}", "--angle", "45", "--expand"], rgb_input, "rotate_45.png"),
        # flip
        (["flip", "{input}", "--horizontal"], rgb_input, "flip_h.png"),
        (["flip", "{input}", "--vertical"], rgb_input, "flip_v.png"),
        (["flip", "{input}", "--horizontal", "--vertical"], rgb_input, "flip_hv.png"),
        # sharpen
        (["sharpen", "{input}"], rgb_input, "sharpen_default.png"),
        (
            ["sharpen", "{input}", "--radius", "5", "--percent", "200"],
            rgb_input,
            "sharpen_custom.png",
        ),
        # blur
        (["blur", "{input}"], rgb_input, "blur_gaussian.png"),
        (["blur", "{input}", "--mode", "box"], rgb_input, "blur_box.png"),
        (["blur", "{input}", "--radius", "5"], rgb_input, "blur_r5.png"),
        # brightness
        (["brightness", "{input}", "--brightness", "1.5"], rgb_input, "bright_up.png"),
        (["brightness", "{input}", "--contrast", "0.5"], rgb_input, "contrast_down.png"),
        (["brightness", "{input}", "--saturation", "2.0"], rgb_input, "sat_up.png"),
        (
            [
                "brightness",
                "{input}",
                "--brightness",
                "1.2",
                "--contrast",
                "0.8",
                "--saturation",
                "1.5",
            ],
            rgb_input,
            "bright_combo.png",
        ),
        # grayscale
        (["grayscale", "{input}"], rgb_input, "gray.png"),
        (["grayscale", "{input}", "--mode", "sepia"], rgb_input, "sepia.png"),
        (["grayscale", "{input}", "--mode", "invert"], rgb_input, "invert.png"),
        (["grayscale", "{input}", "--mode", "invert"], rgba_input, "invert_rgba.png"),
        # strip
        (["strip", "{input}"], rgb_input, "strip.png"),
        # thumbnail
        (["thumbnail", "{input}", "--size", "50x50"], rgb_input, "thumb_50.png"),
        (["thumbnail", "{input}", "--size", "200x200"], rgb_input, "thumb_noup.png"),
    ]

    for args, input_src, output_name in commands:
        with tempfile.TemporaryDirectory() as tmp:
            run_golden(args, input_src, output_name, Path(tmp))

    # Special case: resize --max-size needs a JPEG input
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        jpg_input = tmp_path / "input.jpg"
        Image.open(rgb_input).save(jpg_input, format="JPEG", quality=95)
        result = runner.invoke(app, ["resize", str(jpg_input), "--max-size", "5K"])
        if result.exit_code != 0:
            raise RuntimeError(f"resize --max-size failed: {result.stdout}")
        out = tmp_path / "input_resized.jpg"
        shutil.copy2(out, GOLDEN_DIR / "resize_maxsize.jpg")
        print("  resize_maxsize.jpg")

    # Special case: rmbg (requires model download, marked with rmbg marker in tests)
    for input_src, output_name in [(rgb_input, "rmbg.png"), (rgba_input, "rmbg_rgba.png")]:
        with tempfile.TemporaryDirectory() as tmp:
            run_golden(["rmbg", "{input}"], input_src, output_name, Path(tmp))

    # Special case: sam (requires model download, marked with sam marker in tests)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        input_copy = tmp_path / rgb_input.name
        shutil.copy2(rgb_input, input_copy)
        result = runner.invoke(app, ["sam", str(input_copy), "--prompt", "object"])
        if result.exit_code != 0:
            raise RuntimeError(f"sam failed: {result.stdout}")
        # Copy all sam output files
        for sam_file in sorted(tmp_path.glob("*_sam_*.png")):
            dest = GOLDEN_DIR / sam_file.name.replace("input_", "")
            shutil.copy2(sam_file, dest)
            print(f"  {dest.name}")

    # Special case: convert from JPEG back to PNG
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        jpg_input = tmp_path / "input.jpg"
        Image.open(rgb_input).save(jpg_input, format="JPEG", quality=95)
        result = runner.invoke(app, ["convert", str(jpg_input), "--to", "png"])
        if result.exit_code != 0:
            raise RuntimeError(f"convert --to png failed: {result.stdout}")
        out = tmp_path / "input.png"
        shutil.copy2(out, GOLDEN_DIR / "convert_from_jpg.png")
        print("  convert_from_jpg.png")


if __name__ == "__main__":
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    print("Creating input images...")
    rgb_path = create_input_rgb()
    rgba_path = create_input_rgba()
    print(f"  {rgb_path}")
    print(f"  {rgba_path}")

    print("\nGenerating golden references...")
    generate_all_goldens(rgb_path, rgba_path)

    total = len(list(GOLDEN_DIR.iterdir()))
    print(f"\nDone. {total} golden files in {GOLDEN_DIR}")
