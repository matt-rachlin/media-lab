# Golden Image Tests Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add CLI-level golden image tests that compare every command's output pixel-for-pixel against committed reference images.

**Architecture:** A fixture generator script creates two synthetic input images and runs every CLI command variant to produce ~32 golden reference files. A test file runs those same commands and compares outputs against the goldens using `PIL.ImageChops.difference()`. Shared fixtures and the comparison helper live in `conftest.py`.

**Tech Stack:** Python 3.13, pytest, Pillow (PIL), typer.testing.CliRunner

---

### Task 1: Create conftest.py with shared fixtures and comparison helper

**Files:**
- Create: `tests/conftest.py`

**Step 1: Write conftest.py**

```python
from pathlib import Path

import pytest
from PIL import Image, ImageChops


FIXTURES_DIR = Path(__file__).parent / "fixtures"
GOLDEN_DIR = FIXTURES_DIR / "golden"


@pytest.fixture
def fixtures_dir():
    return FIXTURES_DIR


@pytest.fixture
def golden_dir():
    return GOLDEN_DIR


@pytest.fixture
def input_image():
    return FIXTURES_DIR / "input.png"


@pytest.fixture
def input_rgba():
    return FIXTURES_DIR / "input_rgba.png"


def assert_images_equal(output_path: Path, golden_path: Path):
    """Pixel-perfect comparison of two image files."""
    assert golden_path.exists(), f"Golden file missing: {golden_path}. Run: uv run python tests/generate_fixtures.py"
    output = Image.open(output_path)
    golden = Image.open(golden_path)
    assert output.size == golden.size, f"Size mismatch: {output.size} vs {golden.size}"
    assert output.mode == golden.mode, f"Mode mismatch: {output.mode} vs {golden.mode}"
    diff = ImageChops.difference(output, golden)
    bbox = diff.getbbox()
    assert bbox is None, f"Pixel difference at bounding box {bbox}"
```

**Step 2: Verify existing tests still pass**

Run: `uv run pytest tests/ -x -q`
Expected: All existing tests pass (conftest.py doesn't interfere).

**Step 3: Commit**

```bash
git add tests/conftest.py
git commit -m "Add conftest.py with golden test fixtures and comparison helper"
```

---

### Task 2: Create the fixture generator script — input image creation

**Files:**
- Create: `tests/generate_fixtures.py`

**Step 1: Write the input image generation portion of generate_fixtures.py**

This creates two synthetic test images:
- `input.png`: 100x80 RGB, four colored quadrants, 1px black border, EXIF data
- `input_rgba.png`: same layout but RGBA with diagonal alpha gradient

```python
"""Generate golden test fixtures for image-tools.

Run: uv run python tests/generate_fixtures.py

Creates tests/fixtures/input.png, tests/fixtures/input_rgba.png,
and all golden reference images under tests/fixtures/golden/.
"""

import shutil
import struct
from pathlib import Path

from PIL import Image, ImageDraw
from typer.testing import CliRunner

from image_tools.cli import app

FIXTURES_DIR = Path(__file__).parent / "fixtures"
GOLDEN_DIR = FIXTURES_DIR / "golden"

runner = CliRunner()


def create_input_rgb() -> Path:
    """Create a 100x80 RGB test image with four colored quadrants and 1px black border."""
    img = Image.new("RGB", (100, 80), color="black")
    draw = ImageDraw.Draw(img)

    # Four quadrants (inside the 1px border):
    # Top-left: red (1,1) to (49,39)
    draw.rectangle([1, 1, 49, 39], fill="red")
    # Top-right: green (50,1) to (98,39)
    draw.rectangle([50, 1, 98, 39], fill="green")
    # Bottom-left: blue (1,40) to (49,78)
    draw.rectangle([1, 40, 49, 78], fill="blue")
    # Bottom-right: white (50,40) to (98,78)
    draw.rectangle([50, 40, 98, 78], fill="white")

    # Add EXIF data: orientation=1, camera model="TestCamera"
    import piexif

    exif_dict = {
        "0th": {
            piexif.ImageIFD.Orientation: 1,
            piexif.ImageIFD.Model: "TestCamera",
        }
    }
    exif_bytes = piexif.dump(exif_dict)

    path = FIXTURES_DIR / "input.png"
    img.save(path, exif=exif_bytes)
    return path


def create_input_rgba() -> Path:
    """Create a 100x80 RGBA test image — same quadrants, diagonal alpha gradient."""
    img = Image.new("RGBA", (100, 80), color=(0, 0, 0, 255))
    draw = ImageDraw.Draw(img)

    # Same quadrant layout but with full alpha
    draw.rectangle([1, 1, 49, 39], fill=(255, 0, 0, 255))
    draw.rectangle([50, 1, 98, 39], fill=(0, 255, 0, 255))
    draw.rectangle([1, 40, 49, 78], fill=(0, 0, 255, 255))
    draw.rectangle([50, 40, 98, 78], fill=(255, 255, 255, 255))

    # Diagonal alpha gradient: top-left=0, bottom-right=255
    alpha = img.split()[3]
    for y in range(80):
        for x in range(100):
            a = int(255 * (x + y) / (99 + 79))
            alpha.putpixel((x, y), a)
    img.putalpha(alpha)

    path = FIXTURES_DIR / "input_rgba.png"
    img.save(path)
    return path
```

**Step 2: Test the script runs without errors (input images only)**

Add a temporary `if __name__` block at the bottom and run:

```python
if __name__ == "__main__":
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    print("Creating input images...")
    rgb_path = create_input_rgb()
    rgba_path = create_input_rgba()
    print(f"  {rgb_path}")
    print(f"  {rgba_path}")
    print("Done. (Golden generation not yet implemented)")
```

Run: `uv run python tests/generate_fixtures.py`
Expected: Two files created under `tests/fixtures/`, no errors. Verify with `uv run python -c "from PIL import Image; img = Image.open('tests/fixtures/input.png'); print(img.size, img.mode)"` → `(100, 80) RGB`.

Note: if `piexif` is not available, install it: `uv add --dev piexif`. If piexif proves problematic, fall back to writing raw EXIF bytes manually — the key requirement is that `Image.open(path).getexif()` returns non-empty data.

**Step 3: Commit**

```bash
git add tests/generate_fixtures.py
git commit -m "Add fixture generator script with input image creation"
```

---

### Task 3: Add golden generation for all commands to the fixture generator

**Files:**
- Modify: `tests/generate_fixtures.py`

**Step 1: Add the golden generation functions**

Append these functions after the input image creators. Each uses `CliRunner` to run a CLI command, then copies the output to the golden directory.

```python
def run_golden(args: list[str], input_src: Path, output_name: str, work_dir: Path):
    """Run a CLI command and copy the output to the golden directory.

    Args:
        args: CLI args (command + flags), with "{input}" as placeholder for input path.
        input_src: Path to the source input image.
        output_name: Filename for the golden output.
        work_dir: Temporary working directory for CLI operations.
    """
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

    # Find the output file — it's the file in work_dir that isn't the input
    # For commands with -o, the output path is explicit
    output_flag_indices = [i for i, a in enumerate(resolved_args) if a in ("-o", "--output")]
    if output_flag_indices:
        output_file = Path(resolved_args[output_flag_indices[0] + 1])
    else:
        # Find the new file(s) in work_dir
        candidates = [
            f for f in work_dir.iterdir()
            if f.is_file() and f != input_copy
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected 1 output file, found {len(candidates)}: {candidates}"
            )
        output_file = candidates[0]

    golden_path = GOLDEN_DIR / output_name
    shutil.copy2(output_file, golden_path)
    print(f"  {output_name}")


def generate_all_goldens(rgb_input: Path, rgba_input: Path):
    """Generate all golden reference images."""
    import tempfile

    commands = [
        # resize variants
        (["resize", "{input}", "--width", "50"], rgb_input, "resize_w50.png"),
        (["resize", "{input}", "--height", "40"], rgb_input, "resize_h40.png"),
        (["resize", "{input}", "--scale", "0.5"], rgb_input, "resize_s50.png"),
        (["resize", "{input}", "--width", "50", "--height", "40"], rgb_input, "resize_w50_h40.png"),
        # max-size: input needs to be JPEG for this to work meaningfully
        # handled separately below

        # convert variants
        (["convert", "{input}", "--to", "jpg"], rgb_input, "convert.jpg"),
        (["convert", "{input}", "--to", "webp"], rgb_input, "convert.webp"),
        (["convert", "{input}", "--to", "bmp"], rgb_input, "convert.bmp"),
        (["convert", "{input}", "--to", "jpg"], rgba_input, "convert_rgba.jpg"),

        # crop variants
        (["crop", "{input}", "--left", "10"], rgb_input, "crop_left.png"),
        (["crop", "{input}", "--top", "10", "--bottom", "10"], rgb_input, "crop_tb.png"),
        (["crop", "{input}", "--left", "5", "--top", "5", "--right", "5", "--bottom", "5"], rgb_input, "crop_all.png"),

        # pad variants
        (["pad", "{input}", "--right", "20", "--color", "red"], rgb_input, "pad_right.png"),
        (["pad", "{input}", "--left", "10", "--top", "10", "--right", "10", "--bottom", "10", "--color", "#00ff00"], rgb_input, "pad_all.png"),

        # rotate variants
        (["rotate", "{input}", "--angle", "90"], rgb_input, "rotate_90.png"),
        (["rotate", "{input}", "--angle", "180"], rgb_input, "rotate_180.png"),
        (["rotate", "{input}", "--angle", "270"], rgb_input, "rotate_270.png"),
        (["rotate", "{input}", "--angle", "45", "--expand"], rgb_input, "rotate_45.png"),

        # flip variants
        (["flip", "{input}", "--horizontal"], rgb_input, "flip_h.png"),
        (["flip", "{input}", "--vertical"], rgb_input, "flip_v.png"),
        (["flip", "{input}", "--horizontal", "--vertical"], rgb_input, "flip_hv.png"),

        # sharpen variants
        (["sharpen", "{input}"], rgb_input, "sharpen_default.png"),
        (["sharpen", "{input}", "--radius", "5", "--percent", "200"], rgb_input, "sharpen_custom.png"),

        # blur variants
        (["blur", "{input}"], rgb_input, "blur_gaussian.png"),
        (["blur", "{input}", "--mode", "box"], rgb_input, "blur_box.png"),
        (["blur", "{input}", "--radius", "5"], rgb_input, "blur_r5.png"),

        # brightness variants
        (["brightness", "{input}", "--brightness", "1.5"], rgb_input, "bright_up.png"),
        (["brightness", "{input}", "--contrast", "0.5"], rgb_input, "contrast_down.png"),
        (["brightness", "{input}", "--saturation", "2.0"], rgb_input, "sat_up.png"),
        (["brightness", "{input}", "--brightness", "1.2", "--contrast", "0.8", "--saturation", "1.5"], rgb_input, "bright_combo.png"),

        # grayscale variants
        (["grayscale", "{input}"], rgb_input, "gray.png"),
        (["grayscale", "{input}", "--mode", "sepia"], rgb_input, "sepia.png"),
        (["grayscale", "{input}", "--mode", "invert"], rgb_input, "invert.png"),
        (["grayscale", "{input}", "--mode", "invert"], rgba_input, "invert_rgba.png"),

        # strip
        (["strip", "{input}"], rgb_input, "strip.png"),

        # thumbnail variants
        (["thumbnail", "{input}", "--size", "50x50"], rgb_input, "thumb_50.png"),
        (["thumbnail", "{input}", "--size", "200x200"], rgb_input, "thumb_noup.png"),
    ]

    for args, input_src, output_name in commands:
        with tempfile.TemporaryDirectory() as tmp:
            run_golden(args, input_src, output_name, Path(tmp))

    # Special case: resize --max-size needs a JPEG input
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # Create a JPEG version of the RGB input
        jpg_input = tmp_path / "input.jpg"
        Image.open(rgb_input).save(jpg_input, format="JPEG", quality=95)
        # Run max-size resize
        result = runner.invoke(app, ["resize", str(jpg_input), "--max-size", "5K"])
        if result.exit_code != 0:
            raise RuntimeError(f"resize --max-size failed: {result.stdout}")
        out = tmp_path / "input_resized.jpg"
        shutil.copy2(out, GOLDEN_DIR / "resize_maxsize.jpg")
        print("  resize_maxsize.jpg")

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
```

**Step 2: Update the `__main__` block**

```python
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
```

**Step 3: Run the generator and verify output**

Run: `uv run python tests/generate_fixtures.py`
Expected: Prints all golden filenames, ends with "Done. ~32 golden files in tests/fixtures/golden".

Verify: `ls tests/fixtures/golden/ | wc -l` → should be ~32 files.

**Step 4: Commit the generator and fixtures**

```bash
git add tests/generate_fixtures.py tests/fixtures/
git commit -m "Add golden fixture generation for all CLI commands"
```

---

### Task 4: Write golden tests — resize, convert, crop, pad

**Files:**
- Create: `tests/test_golden.py`

**Step 1: Write the first batch of golden test classes**

```python
"""Golden image tests — pixel-perfect comparison against reference outputs.

Run: uv run pytest tests/test_golden.py -v

If goldens are missing, regenerate with: uv run python tests/generate_fixtures.py
"""

import shutil
from pathlib import Path

from PIL import Image
from typer.testing import CliRunner

from image_tools.cli import app

from conftest import GOLDEN_DIR, assert_images_equal

runner = CliRunner()


def _setup(tmp_path: Path, input_image: Path) -> Path:
    """Copy an input image to tmp_path and return the copy's path."""
    dest = tmp_path / input_image.name
    shutil.copy2(input_image, dest)
    return dest


class TestGoldenResize:
    def test_width(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["resize", str(src), "--width", "50"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_resized.png", GOLDEN_DIR / "resize_w50.png")

    def test_height(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["resize", str(src), "--height", "40"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_resized.png", GOLDEN_DIR / "resize_h40.png")

    def test_scale(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["resize", str(src), "--scale", "0.5"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_resized.png", GOLDEN_DIR / "resize_s50.png")

    def test_width_and_height(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["resize", str(src), "--width", "50", "--height", "40"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_resized.png", GOLDEN_DIR / "resize_w50_h40.png")

    def test_max_size(self, tmp_path, input_image):
        src = tmp_path / "input.jpg"
        Image.open(input_image).save(src, format="JPEG", quality=95)
        result = runner.invoke(app, ["resize", str(src), "--max-size", "5K"])
        assert result.exit_code == 0
        out = tmp_path / "input_resized.jpg"
        assert out.exists()
        assert out.stat().st_size <= 5 * 1024
        assert_images_equal(out, GOLDEN_DIR / "resize_maxsize.jpg")


class TestGoldenConvert:
    def test_to_jpg(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["convert", str(src), "--to", "jpg"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input.jpg", GOLDEN_DIR / "convert.jpg")

    def test_to_webp(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["convert", str(src), "--to", "webp"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input.webp", GOLDEN_DIR / "convert.webp")

    def test_to_bmp(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["convert", str(src), "--to", "bmp"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input.bmp", GOLDEN_DIR / "convert.bmp")

    def test_from_jpg_to_png(self, tmp_path, input_image):
        src = tmp_path / "input.jpg"
        Image.open(input_image).save(src, format="JPEG", quality=95)
        result = runner.invoke(app, ["convert", str(src), "--to", "png"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input.png", GOLDEN_DIR / "convert_from_jpg.png")

    def test_rgba_to_jpg(self, tmp_path, input_rgba):
        src = _setup(tmp_path, input_rgba)
        result = runner.invoke(app, ["convert", str(src), "--to", "jpg"])
        assert result.exit_code == 0
        out = tmp_path / "input_rgba.jpg"
        assert out.exists()
        assert Image.open(out).mode == "RGB"
        assert_images_equal(out, GOLDEN_DIR / "convert_rgba.jpg")


class TestGoldenCrop:
    def test_left(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["crop", str(src), "--left", "10"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_cropped.png", GOLDEN_DIR / "crop_left.png")

    def test_top_bottom(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["crop", str(src), "--top", "10", "--bottom", "10"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_cropped.png", GOLDEN_DIR / "crop_tb.png")

    def test_all_edges(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(
            app,
            ["crop", str(src), "--left", "5", "--top", "5", "--right", "5", "--bottom", "5"],
        )
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_cropped.png", GOLDEN_DIR / "crop_all.png")


class TestGoldenPad:
    def test_right_red(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["pad", str(src), "--right", "20", "--color", "red"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_padded.png", GOLDEN_DIR / "pad_right.png")

    def test_all_green(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(
            app,
            [
                "pad", str(src),
                "--left", "10", "--top", "10", "--right", "10", "--bottom", "10",
                "--color", "#00ff00",
            ],
        )
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_padded.png", GOLDEN_DIR / "pad_all.png")
```

**Step 2: Run these tests**

Run: `uv run pytest tests/test_golden.py::TestGoldenResize tests/test_golden.py::TestGoldenConvert tests/test_golden.py::TestGoldenCrop tests/test_golden.py::TestGoldenPad -v`
Expected: All pass.

**Step 3: Commit**

```bash
git add tests/test_golden.py
git commit -m "Add golden tests for resize, convert, crop, pad"
```

---

### Task 5: Write golden tests — rotate, flip, sharpen, blur

**Files:**
- Modify: `tests/test_golden.py`

**Step 1: Append the next batch of test classes to test_golden.py**

```python
class TestGoldenRotate:
    def test_90(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["rotate", str(src), "--angle", "90"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_rotated.png", GOLDEN_DIR / "rotate_90.png")

    def test_180(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["rotate", str(src), "--angle", "180"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_rotated.png", GOLDEN_DIR / "rotate_180.png")

    def test_270(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["rotate", str(src), "--angle", "270"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_rotated.png", GOLDEN_DIR / "rotate_270.png")

    def test_45_expand(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["rotate", str(src), "--angle", "45", "--expand"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_rotated.png", GOLDEN_DIR / "rotate_45.png")


class TestGoldenFlip:
    def test_horizontal(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["flip", str(src), "--horizontal"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_flipped.png", GOLDEN_DIR / "flip_h.png")

    def test_vertical(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["flip", str(src), "--vertical"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_flipped.png", GOLDEN_DIR / "flip_v.png")

    def test_both(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["flip", str(src), "--horizontal", "--vertical"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_flipped.png", GOLDEN_DIR / "flip_hv.png")


class TestGoldenSharpen:
    def test_default(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["sharpen", str(src)])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_sharpened.png", GOLDEN_DIR / "sharpen_default.png")

    def test_custom(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["sharpen", str(src), "--radius", "5", "--percent", "200"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_sharpened.png", GOLDEN_DIR / "sharpen_custom.png")


class TestGoldenBlur:
    def test_gaussian(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["blur", str(src)])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_blurred.png", GOLDEN_DIR / "blur_gaussian.png")

    def test_box(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["blur", str(src), "--mode", "box"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_blurred.png", GOLDEN_DIR / "blur_box.png")

    def test_large_radius(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["blur", str(src), "--radius", "5"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_blurred.png", GOLDEN_DIR / "blur_r5.png")
```

**Step 2: Run**

Run: `uv run pytest tests/test_golden.py::TestGoldenRotate tests/test_golden.py::TestGoldenFlip tests/test_golden.py::TestGoldenSharpen tests/test_golden.py::TestGoldenBlur -v`
Expected: All pass.

**Step 3: Commit**

```bash
git add tests/test_golden.py
git commit -m "Add golden tests for rotate, flip, sharpen, blur"
```

---

### Task 6: Write golden tests — brightness, grayscale, strip, thumbnail

**Files:**
- Modify: `tests/test_golden.py`

**Step 1: Append final image-comparison test classes**

```python
class TestGoldenBrightness:
    def test_brightness_up(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["brightness", str(src), "--brightness", "1.5"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_adjusted.png", GOLDEN_DIR / "bright_up.png")

    def test_contrast_down(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["brightness", str(src), "--contrast", "0.5"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_adjusted.png", GOLDEN_DIR / "contrast_down.png")

    def test_saturation_up(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["brightness", str(src), "--saturation", "2.0"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_adjusted.png", GOLDEN_DIR / "sat_up.png")

    def test_combo(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(
            app,
            ["brightness", str(src), "--brightness", "1.2", "--contrast", "0.8", "--saturation", "1.5"],
        )
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_adjusted.png", GOLDEN_DIR / "bright_combo.png")


class TestGoldenGrayscale:
    def test_grayscale(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["grayscale", str(src)])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_grayscale.png", GOLDEN_DIR / "gray.png")

    def test_sepia(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["grayscale", str(src), "--mode", "sepia"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_sepia.png", GOLDEN_DIR / "sepia.png")

    def test_invert(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["grayscale", str(src), "--mode", "invert"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_invert.png", GOLDEN_DIR / "invert.png")

    def test_invert_rgba(self, tmp_path, input_rgba):
        src = _setup(tmp_path, input_rgba)
        result = runner.invoke(app, ["grayscale", str(src), "--mode", "invert"])
        assert result.exit_code == 0
        out = tmp_path / "input_rgba_invert.png"
        assert out.exists()
        assert Image.open(out).mode == "RGBA"
        assert_images_equal(out, GOLDEN_DIR / "invert_rgba.png")


class TestGoldenStrip:
    def test_strip(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["strip", str(src)])
        assert result.exit_code == 0
        out = tmp_path / "input_stripped.png"
        assert_images_equal(out, GOLDEN_DIR / "strip.png")
        # Also verify EXIF was actually removed
        assert not Image.open(out).getexif()


class TestGoldenThumbnail:
    def test_shrink(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["thumbnail", str(src), "--size", "50x50"])
        assert result.exit_code == 0
        assert_images_equal(tmp_path / "input_thumb.png", GOLDEN_DIR / "thumb_50.png")

    def test_no_upscale(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["thumbnail", str(src), "--size", "200x200"])
        assert result.exit_code == 0
        out = tmp_path / "input_thumb.png"
        # Should be same size as input (100x80) since 200x200 > input size
        assert Image.open(out).size == (100, 80)
        assert_images_equal(out, GOLDEN_DIR / "thumb_noup.png")
```

**Step 2: Run**

Run: `uv run pytest tests/test_golden.py::TestGoldenBrightness tests/test_golden.py::TestGoldenGrayscale tests/test_golden.py::TestGoldenStrip tests/test_golden.py::TestGoldenThumbnail -v`
Expected: All pass.

**Step 3: Commit**

```bash
git add tests/test_golden.py
git commit -m "Add golden tests for brightness, grayscale, strip, thumbnail"
```

---

### Task 7: Write golden tests — info and batch

**Files:**
- Modify: `tests/test_golden.py`

**Step 1: Append info and batch test classes**

These don't compare images — info checks stdout, batch checks each output matches existing goldens.

```python
class TestGoldenInfo:
    def test_basic(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["info", str(src)])
        assert result.exit_code == 0
        assert "100x80" in result.stdout
        assert "PNG" in result.stdout
        assert "RGB" in result.stdout

    def test_exif(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["info", str(src), "--exif"])
        assert result.exit_code == 0
        assert "TestCamera" in result.stdout
        assert "Orientation" in result.stdout


class TestGoldenBatch:
    def test_batch_resize(self, tmp_path, input_image):
        # Create 3 copies of the input
        for i in range(3):
            shutil.copy2(input_image, tmp_path / f"img{i}.png")
        pattern = str(tmp_path / "*.png")
        result = runner.invoke(app, ["batch", pattern, "resize", "--width", "50"])
        assert result.exit_code == 0
        assert "3/3" in result.stdout
        # Each output should match the resize_w50 golden
        for i in range(3):
            assert_images_equal(tmp_path / f"img{i}_resized.png", GOLDEN_DIR / "resize_w50.png")
```

**Step 2: Run**

Run: `uv run pytest tests/test_golden.py::TestGoldenInfo tests/test_golden.py::TestGoldenBatch -v`
Expected: All pass.

**Step 3: Commit**

```bash
git add tests/test_golden.py
git commit -m "Add golden tests for info and batch commands"
```

---

### Task 8: Run full test suite and verify

**Files:**
- No changes

**Step 1: Run all tests**

Run: `uv run pytest tests/ -v`
Expected: All tests pass — both the existing unit/CLI tests and the new golden tests.

**Step 2: Run linting**

Run: `uv run ruff check tests/test_golden.py tests/conftest.py tests/generate_fixtures.py && uv run ruff format --check tests/test_golden.py tests/conftest.py tests/generate_fixtures.py`
Expected: No issues. If there are formatting issues, fix with `uv run ruff format tests/test_golden.py tests/conftest.py tests/generate_fixtures.py`.

**Step 3: Final commit (if lint fixes needed)**

```bash
git add tests/
git commit -m "Fix linting in golden test files"
```
