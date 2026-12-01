"""Golden image comparison tests for all CLI commands.

Each test copies an input image to tmp_path, runs a CLI command, and compares
the output pixel-for-pixel against a golden reference image.
"""

import shutil
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from image_tools.cli import app
from tests.conftest import GOLDEN_DIR, assert_images_equal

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
        out = tmp_path / "input_resized.png"
        assert_images_equal(out, GOLDEN_DIR / "resize_w50.png")

    def test_height(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["resize", str(src), "--height", "40"])
        assert result.exit_code == 0
        out = tmp_path / "input_resized.png"
        assert_images_equal(out, GOLDEN_DIR / "resize_h40.png")

    def test_scale(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["resize", str(src), "--scale", "0.5"])
        assert result.exit_code == 0
        out = tmp_path / "input_resized.png"
        assert_images_equal(out, GOLDEN_DIR / "resize_s50.png")

    def test_width_and_height(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["resize", str(src), "--width", "50", "--height", "40"])
        assert result.exit_code == 0
        out = tmp_path / "input_resized.png"
        assert_images_equal(out, GOLDEN_DIR / "resize_w50_h40.png")

    def test_max_size(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        # Create a JPEG from the input
        jpg_src = tmp_path / "input.jpg"
        Image.open(src).save(jpg_src, format="JPEG", quality=95)
        result = runner.invoke(app, ["resize", str(jpg_src), "--max-size", "5K"])
        assert result.exit_code == 0
        out = tmp_path / "input_resized.jpg"
        assert out.stat().st_size <= 5 * 1024
        assert_images_equal(out, GOLDEN_DIR / "resize_maxsize.jpg")


class TestGoldenConvert:
    def test_to_jpg(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["convert", str(src), "--to", "jpg"])
        assert result.exit_code == 0
        out = tmp_path / "input.jpg"
        assert_images_equal(out, GOLDEN_DIR / "convert.jpg")

    def test_to_webp(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["convert", str(src), "--to", "webp"])
        assert result.exit_code == 0
        out = tmp_path / "input.webp"
        assert_images_equal(out, GOLDEN_DIR / "convert.webp")

    def test_to_bmp(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["convert", str(src), "--to", "bmp"])
        assert result.exit_code == 0
        out = tmp_path / "input.bmp"
        assert_images_equal(out, GOLDEN_DIR / "convert.bmp")

    def test_from_jpg_to_png(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        # Create a JPEG from the input, then remove the PNG to avoid overwrite conflict
        jpg_src = tmp_path / "input.jpg"
        Image.open(src).save(jpg_src, format="JPEG", quality=95)
        src.unlink()
        result = runner.invoke(app, ["convert", str(jpg_src), "--to", "png"])
        assert result.exit_code == 0
        out = tmp_path / "input.png"
        assert_images_equal(out, GOLDEN_DIR / "convert_from_jpg.png")

    def test_rgba_to_jpg(self, tmp_path, input_rgba):
        src = _setup(tmp_path, input_rgba)
        result = runner.invoke(app, ["convert", str(src), "--to", "jpg"])
        assert result.exit_code == 0
        out = tmp_path / "input_rgba.jpg"
        assert Image.open(out).mode == "RGB"
        assert_images_equal(out, GOLDEN_DIR / "convert_rgba.jpg")


class TestGoldenCrop:
    def test_left(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["crop", str(src), "--left", "10"])
        assert result.exit_code == 0
        out = tmp_path / "input_cropped.png"
        assert_images_equal(out, GOLDEN_DIR / "crop_left.png")

    def test_top_bottom(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["crop", str(src), "--top", "10", "--bottom", "10"])
        assert result.exit_code == 0
        out = tmp_path / "input_cropped.png"
        assert_images_equal(out, GOLDEN_DIR / "crop_tb.png")

    def test_all_edges(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(
            app,
            ["crop", str(src), "--left", "5", "--top", "5", "--right", "5", "--bottom", "5"],
        )
        assert result.exit_code == 0
        out = tmp_path / "input_cropped.png"
        assert_images_equal(out, GOLDEN_DIR / "crop_all.png")


class TestGoldenPad:
    def test_right_red(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["pad", str(src), "--right", "20", "--color", "red"])
        assert result.exit_code == 0
        out = tmp_path / "input_padded.png"
        assert_images_equal(out, GOLDEN_DIR / "pad_right.png")

    def test_all_green(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(
            app,
            [
                "pad",
                str(src),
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
        )
        assert result.exit_code == 0
        out = tmp_path / "input_padded.png"
        assert_images_equal(out, GOLDEN_DIR / "pad_all.png")


class TestGoldenRotate:
    def test_90(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["rotate", str(src), "--angle", "90"])
        assert result.exit_code == 0
        out = tmp_path / "input_rotated.png"
        assert_images_equal(out, GOLDEN_DIR / "rotate_90.png")

    def test_180(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["rotate", str(src), "--angle", "180"])
        assert result.exit_code == 0
        out = tmp_path / "input_rotated.png"
        assert_images_equal(out, GOLDEN_DIR / "rotate_180.png")

    def test_270(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["rotate", str(src), "--angle", "270"])
        assert result.exit_code == 0
        out = tmp_path / "input_rotated.png"
        assert_images_equal(out, GOLDEN_DIR / "rotate_270.png")

    def test_45_expand(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["rotate", str(src), "--angle", "45", "--expand"])
        assert result.exit_code == 0
        out = tmp_path / "input_rotated.png"
        assert_images_equal(out, GOLDEN_DIR / "rotate_45.png")


class TestGoldenFlip:
    def test_horizontal(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["flip", str(src), "--horizontal"])
        assert result.exit_code == 0
        out = tmp_path / "input_flipped.png"
        assert_images_equal(out, GOLDEN_DIR / "flip_h.png")

    def test_vertical(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["flip", str(src), "--vertical"])
        assert result.exit_code == 0
        out = tmp_path / "input_flipped.png"
        assert_images_equal(out, GOLDEN_DIR / "flip_v.png")

    def test_both(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["flip", str(src), "--horizontal", "--vertical"])
        assert result.exit_code == 0
        out = tmp_path / "input_flipped.png"
        assert_images_equal(out, GOLDEN_DIR / "flip_hv.png")


class TestGoldenSharpen:
    def test_default(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["sharpen", str(src)])
        assert result.exit_code == 0
        out = tmp_path / "input_sharpened.png"
        assert_images_equal(out, GOLDEN_DIR / "sharpen_default.png")

    def test_custom(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["sharpen", str(src), "--radius", "5", "--percent", "200"])
        assert result.exit_code == 0
        out = tmp_path / "input_sharpened.png"
        assert_images_equal(out, GOLDEN_DIR / "sharpen_custom.png")


class TestGoldenBlur:
    def test_gaussian(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["blur", str(src)])
        assert result.exit_code == 0
        out = tmp_path / "input_blurred.png"
        assert_images_equal(out, GOLDEN_DIR / "blur_gaussian.png")

    def test_box(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["blur", str(src), "--mode", "box"])
        assert result.exit_code == 0
        out = tmp_path / "input_blurred.png"
        assert_images_equal(out, GOLDEN_DIR / "blur_box.png")

    def test_large_radius(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["blur", str(src), "--radius", "5"])
        assert result.exit_code == 0
        out = tmp_path / "input_blurred.png"
        assert_images_equal(out, GOLDEN_DIR / "blur_r5.png")


class TestGoldenBrightness:
    def test_brightness_up(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["brightness", str(src), "--brightness", "1.5"])
        assert result.exit_code == 0
        out = tmp_path / "input_adjusted.png"
        assert_images_equal(out, GOLDEN_DIR / "bright_up.png")

    def test_contrast_down(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["brightness", str(src), "--contrast", "0.5"])
        assert result.exit_code == 0
        out = tmp_path / "input_adjusted.png"
        assert_images_equal(out, GOLDEN_DIR / "contrast_down.png")

    def test_saturation_up(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["brightness", str(src), "--saturation", "2.0"])
        assert result.exit_code == 0
        out = tmp_path / "input_adjusted.png"
        assert_images_equal(out, GOLDEN_DIR / "sat_up.png")

    def test_combo(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(
            app,
            [
                "brightness",
                str(src),
                "--brightness",
                "1.2",
                "--contrast",
                "0.8",
                "--saturation",
                "1.5",
            ],
        )
        assert result.exit_code == 0
        out = tmp_path / "input_adjusted.png"
        assert_images_equal(out, GOLDEN_DIR / "bright_combo.png")


class TestGoldenGrayscale:
    def test_grayscale(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["grayscale", str(src)])
        assert result.exit_code == 0
        out = tmp_path / "input_grayscale.png"
        assert_images_equal(out, GOLDEN_DIR / "gray.png")

    def test_sepia(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["grayscale", str(src), "--mode", "sepia"])
        assert result.exit_code == 0
        out = tmp_path / "input_sepia.png"
        assert_images_equal(out, GOLDEN_DIR / "sepia.png")

    def test_invert(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["grayscale", str(src), "--mode", "invert"])
        assert result.exit_code == 0
        out = tmp_path / "input_invert.png"
        assert_images_equal(out, GOLDEN_DIR / "invert.png")

    def test_invert_rgba(self, tmp_path, input_rgba):
        src = _setup(tmp_path, input_rgba)
        result = runner.invoke(app, ["grayscale", str(src), "--mode", "invert"])
        assert result.exit_code == 0
        out = tmp_path / "input_rgba_invert.png"
        assert Image.open(out).mode == "RGBA"
        assert_images_equal(out, GOLDEN_DIR / "invert_rgba.png")


class TestGoldenStrip:
    def test_strip(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["strip", str(src)])
        assert result.exit_code == 0
        out = tmp_path / "input_stripped.png"
        assert_images_equal(out, GOLDEN_DIR / "strip.png")
        assert not Image.open(out).getexif()


class TestGoldenThumbnail:
    def test_shrink(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["thumbnail", str(src), "--size", "50x50"])
        assert result.exit_code == 0
        out = tmp_path / "input_thumb.png"
        assert_images_equal(out, GOLDEN_DIR / "thumb_50.png")

    def test_no_upscale(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["thumbnail", str(src), "--size", "200x200"])
        assert result.exit_code == 0
        out = tmp_path / "input_thumb.png"
        assert Image.open(out).size == (100, 80)
        assert_images_equal(out, GOLDEN_DIR / "thumb_noup.png")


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


@pytest.mark.rmbg
class TestGoldenRmbg:
    def test_rmbg(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["rmbg", str(src)])
        assert result.exit_code == 0
        out = tmp_path / "input_rmbg.png"
        assert out.exists()
        assert Image.open(out).mode == "RGBA"
        assert_images_equal(out, GOLDEN_DIR / "rmbg.png")

    def test_rmbg_rgba(self, tmp_path, input_rgba):
        src = _setup(tmp_path, input_rgba)
        result = runner.invoke(app, ["rmbg", str(src)])
        assert result.exit_code == 0
        out = tmp_path / "input_rgba_rmbg.png"
        assert out.exists()
        assert Image.open(out).mode == "RGBA"
        assert_images_equal(out, GOLDEN_DIR / "rmbg_rgba.png")


@pytest.mark.sam
class TestGoldenSam:
    def test_sam(self, tmp_path, input_image):
        src = _setup(tmp_path, input_image)
        result = runner.invoke(app, ["sam", str(src), "--prompt", "object"])
        assert result.exit_code == 0
        out = tmp_path / "input_sam_0.png"
        assert out.exists()
        assert Image.open(out).mode == "RGBA"
        assert_images_equal(out, GOLDEN_DIR / "sam_0.png")


class TestGoldenBatch:
    def test_batch_resize(self, tmp_path, input_image):
        # Copy input 3 times as img0.png, img1.png, img2.png
        for i in range(3):
            shutil.copy2(input_image, tmp_path / f"img{i}.png")
        pattern = str(tmp_path / "*.png")
        result = runner.invoke(app, ["batch", pattern, "resize", "--width", "50"])
        assert result.exit_code == 0
        assert "3/3" in result.stdout
        for i in range(3):
            out = tmp_path / f"img{i}_resized.png"
            assert_images_equal(out, GOLDEN_DIR / "resize_w50.png")
