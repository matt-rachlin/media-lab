from pathlib import Path
from unittest.mock import patch

from PIL import Image
from typer.testing import CliRunner

from image_tools.cli import app

runner = CliRunner()


def _create_test_image(path: Path, width=200, height=100, fmt="PNG"):
    img = Image.new("RGB", (width, height), color="red")
    img.save(path, format=fmt)


class TestResize:
    def test_resize_by_width(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["resize", str(src), "--width", "100"])
        assert result.exit_code == 0
        out = tmp_path / "input_resized.png"
        assert out.exists()
        assert Image.open(out).size == (100, 50)

    def test_resize_by_scale(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["resize", str(src), "--scale", "0.5"])
        assert result.exit_code == 0
        out = tmp_path / "input_resized.png"
        assert Image.open(out).size == (100, 50)

    def test_resize_custom_output(self, tmp_path):
        src = tmp_path / "input.png"
        out = tmp_path / "out.png"
        _create_test_image(src)
        result = runner.invoke(app, ["resize", str(src), "-w", "50", "-o", str(out)])
        assert result.exit_code == 0
        assert out.exists()

    def test_resize_no_mode_error(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["resize", str(src)])
        assert result.exit_code == 1

    def test_resize_conflicting_modes_error(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["resize", str(src), "-w", "100", "-s", "0.5"])
        assert result.exit_code == 1

    def test_resize_max_size(self, tmp_path):
        src = tmp_path / "input.jpg"
        _create_test_image(src, width=500, height=500, fmt="JPEG")
        result = runner.invoke(app, ["resize", str(src), "--max-size", "5K"])
        assert result.exit_code == 0
        out = tmp_path / "input_resized.jpg"
        assert out.exists()
        assert out.stat().st_size <= 5 * 1024


class TestConvert:
    def test_png_to_jpg(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["convert", str(src), "--to", "jpg"])
        assert result.exit_code == 0
        out = tmp_path / "input.jpg"
        assert out.exists()

    def test_convert_custom_output(self, tmp_path):
        src = tmp_path / "input.png"
        out = tmp_path / "output.webp"
        _create_test_image(src)
        result = runner.invoke(app, ["convert", str(src), "--to", "webp", "-o", str(out)])
        assert result.exit_code == 0
        assert out.exists()

    def test_convert_unsupported_format(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["convert", str(src), "--to", "xyz"])
        assert result.exit_code == 1

    def test_convert_no_overwrite_existing(self, tmp_path):
        src = tmp_path / "input.png"
        existing = tmp_path / "input.jpg"
        _create_test_image(src)
        existing.write_bytes(b"existing")
        result = runner.invoke(app, ["convert", str(src), "--to", "jpg"])
        assert result.exit_code == 1

    def test_convert_overwrite_flag(self, tmp_path):
        src = tmp_path / "input.png"
        existing = tmp_path / "input.jpg"
        _create_test_image(src)
        existing.write_bytes(b"existing")
        result = runner.invoke(app, ["convert", str(src), "--to", "jpg", "--overwrite"])
        assert result.exit_code == 0


class TestCrop:
    def test_crop_left(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["crop", str(src), "--left", "50"])
        assert result.exit_code == 0
        out = tmp_path / "input_cropped.png"
        assert out.exists()
        assert Image.open(out).size == (150, 100)

    def test_crop_all_sides(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        args = ["crop", str(src), "--left", "10", "--top", "10", "--right", "10", "--bottom", "10"]
        result = runner.invoke(app, args)
        assert result.exit_code == 0
        assert Image.open(tmp_path / "input_cropped.png").size == (180, 80)

    def test_crop_no_args_error(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["crop", str(src)])
        assert result.exit_code == 1

    def test_crop_exceeds_size_error(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src, width=100, height=100)
        result = runner.invoke(app, ["crop", str(src), "--left", "60", "--right", "60"])
        assert result.exit_code == 1

    def test_crop_custom_output(self, tmp_path):
        src = tmp_path / "input.png"
        out = tmp_path / "cropped.png"
        _create_test_image(src)
        result = runner.invoke(app, ["crop", str(src), "--left", "10", "-o", str(out)])
        assert result.exit_code == 0
        assert out.exists()


class TestPad:
    def test_pad_left(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["pad", str(src), "--left", "20"])
        assert result.exit_code == 0
        out = tmp_path / "input_padded.png"
        assert out.exists()
        assert Image.open(out).size == (220, 100)

    def test_pad_all_sides(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(
            app, ["pad", str(src), "--left", "10", "--top", "20", "--right", "30", "--bottom", "40"]
        )
        assert result.exit_code == 0
        assert Image.open(tmp_path / "input_padded.png").size == (240, 160)

    def test_pad_with_color(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["pad", str(src), "--left", "10", "--color", "blue"])
        assert result.exit_code == 0

    def test_pad_no_args_error(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["pad", str(src)])
        assert result.exit_code == 1

    def test_pad_custom_output(self, tmp_path):
        src = tmp_path / "input.png"
        out = tmp_path / "padded.png"
        _create_test_image(src)
        result = runner.invoke(app, ["pad", str(src), "--top", "10", "-o", str(out)])
        assert result.exit_code == 0
        assert out.exists()


class TestRotate:
    def test_rotate_90(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["rotate", str(src), "--angle", "90"])
        assert result.exit_code == 0
        out = tmp_path / "input_rotated.png"
        assert out.exists()
        assert Image.open(out).size == (100, 200)

    def test_rotate_arbitrary(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src, width=100, height=100)
        result = runner.invoke(app, ["rotate", str(src), "-a", "45"])
        assert result.exit_code == 0
        assert (tmp_path / "input_rotated.png").exists()

    def test_rotate_custom_output(self, tmp_path):
        src = tmp_path / "input.png"
        out = tmp_path / "rotated.png"
        _create_test_image(src)
        result = runner.invoke(app, ["rotate", str(src), "-a", "180", "-o", str(out)])
        assert result.exit_code == 0
        assert out.exists()


class TestFlip:
    def test_flip_horizontal(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["flip", str(src), "--horizontal"])
        assert result.exit_code == 0
        assert (tmp_path / "input_flipped.png").exists()

    def test_flip_vertical(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["flip", str(src), "--vertical"])
        assert result.exit_code == 0

    def test_flip_no_direction_error(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["flip", str(src)])
        assert result.exit_code == 1


class TestStrip:
    def test_strip_metadata(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["strip", str(src)])
        assert result.exit_code == 0
        assert (tmp_path / "input_stripped.png").exists()

    def test_strip_custom_output(self, tmp_path):
        src = tmp_path / "input.png"
        out = tmp_path / "clean.png"
        _create_test_image(src)
        result = runner.invoke(app, ["strip", str(src), "-o", str(out)])
        assert result.exit_code == 0
        assert out.exists()


class TestThumbnail:
    def test_thumbnail(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src, width=400, height=200)
        result = runner.invoke(app, ["thumbnail", str(src), "--size", "100x100"])
        assert result.exit_code == 0
        out = tmp_path / "input_thumb.png"
        assert out.exists()
        thumb = Image.open(out)
        assert thumb.size[0] <= 100
        assert thumb.size[1] <= 100

    def test_thumbnail_invalid_size(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["thumbnail", str(src), "--size", "invalid"])
        assert result.exit_code == 1


class TestInfo:
    def test_info_basic(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["info", str(src)])
        assert result.exit_code == 0
        assert "200x100" in result.stdout
        assert "PNG" in result.stdout

    def test_info_with_exif_flag(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["info", str(src), "--exif"])
        assert result.exit_code == 0


class TestSharpen:
    def test_sharpen(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["sharpen", str(src)])
        assert result.exit_code == 0
        assert (tmp_path / "input_sharpened.png").exists()

    def test_sharpen_custom_params(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["sharpen", str(src), "-r", "5", "-p", "200"])
        assert result.exit_code == 0


class TestBrightness:
    def test_brightness(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["brightness", str(src), "--brightness", "1.5"])
        assert result.exit_code == 0
        assert (tmp_path / "input_adjusted.png").exists()

    def test_contrast(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["brightness", str(src), "--contrast", "0.8"])
        assert result.exit_code == 0

    def test_multiple_adjustments(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(
            app,
            ["brightness", str(src), "-b", "1.2", "-c", "0.9", "-s", "1.5"],
        )
        assert result.exit_code == 0

    def test_no_args_error(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["brightness", str(src)])
        assert result.exit_code == 1


class TestGrayscale:
    def test_grayscale(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["grayscale", str(src)])
        assert result.exit_code == 0
        assert (tmp_path / "input_grayscale.png").exists()

    def test_sepia(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["grayscale", str(src), "--mode", "sepia"])
        assert result.exit_code == 0
        assert (tmp_path / "input_sepia.png").exists()

    def test_invert(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["grayscale", str(src), "--mode", "invert"])
        assert result.exit_code == 0

    def test_unknown_mode(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["grayscale", str(src), "--mode", "nope"])
        assert result.exit_code == 1


class TestBlur:
    def test_gaussian(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["blur", str(src)])
        assert result.exit_code == 0
        assert (tmp_path / "input_blurred.png").exists()

    def test_box(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["blur", str(src), "--mode", "box", "-r", "5"])
        assert result.exit_code == 0

    def test_unknown_mode(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        result = runner.invoke(app, ["blur", str(src), "--mode", "unknown"])
        assert result.exit_code == 1


class TestRmbg:
    @staticmethod
    def _mock_remove_bg(img, model=None, device=None):
        """Return an RGBA version of the input (no real model)."""
        return img.convert("RGBA")

    def test_rmbg_creates_output(self, tmp_path):
        src = tmp_path / "input.jpg"
        _create_test_image(src, fmt="JPEG")
        with (
            patch("image_tools.rmbg.load_model") as mock_load,
            patch("image_tools.rmbg.remove_background", side_effect=self._mock_remove_bg),
        ):
            mock_load.return_value = (None, None)
            result = runner.invoke(app, ["rmbg", str(src)])
        assert result.exit_code == 0
        out = tmp_path / "input_rmbg.png"
        assert out.exists()
        assert Image.open(out).mode == "RGBA"

    def test_rmbg_custom_output(self, tmp_path):
        src = tmp_path / "input.png"
        out = tmp_path / "nobg.png"
        _create_test_image(src)
        with (
            patch("image_tools.rmbg.load_model") as mock_load,
            patch("image_tools.rmbg.remove_background", side_effect=self._mock_remove_bg),
        ):
            mock_load.return_value = (None, None)
            result = runner.invoke(app, ["rmbg", str(src), "-o", str(out)])
        assert result.exit_code == 0
        assert out.exists()

    def test_rmbg_overwrite_protection(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        with (
            patch("image_tools.rmbg.load_model") as mock_load,
            patch("image_tools.rmbg.remove_background", side_effect=self._mock_remove_bg),
        ):
            mock_load.return_value = (None, None)
            result = runner.invoke(app, ["rmbg", str(src), "-o", str(src)])
        assert result.exit_code == 1

    def test_rmbg_overwrite_flag(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        with (
            patch("image_tools.rmbg.load_model") as mock_load,
            patch("image_tools.rmbg.remove_background", side_effect=self._mock_remove_bg),
        ):
            mock_load.return_value = (None, None)
            result = runner.invoke(app, ["rmbg", str(src), "-o", str(src), "--overwrite"])
        assert result.exit_code == 0


class TestSam:
    @staticmethod
    def _mock_segment(img, prompt, model, processor, device, threshold=0.5):
        """Return two RGBA cutouts (no real model)."""
        rgba = img.convert("RGBA")
        return [rgba, rgba]

    def test_sam_creates_outputs(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        with (
            patch("image_tools.sam.load_model") as mock_load,
            patch("image_tools.sam.segment_image", side_effect=self._mock_segment),
        ):
            mock_load.return_value = (None, None, None)
            result = runner.invoke(app, ["sam", str(src), "--prompt", "cat"])
        assert result.exit_code == 0
        assert (tmp_path / "input_sam_0.png").exists()
        assert (tmp_path / "input_sam_1.png").exists()
        assert Image.open(tmp_path / "input_sam_0.png").mode == "RGBA"

    def test_sam_custom_output_dir(self, tmp_path):
        src = tmp_path / "input.png"
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        _create_test_image(src)
        with (
            patch("image_tools.sam.load_model") as mock_load,
            patch("image_tools.sam.segment_image", side_effect=self._mock_segment),
        ):
            mock_load.return_value = (None, None, None)
            result = runner.invoke(app, ["sam", str(src), "-p", "dog", "-o", str(out_dir)])
        assert result.exit_code == 0
        assert (out_dir / "input_sam_0.png").exists()

    def test_sam_no_results(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        with (
            patch("image_tools.sam.load_model") as mock_load,
            patch("image_tools.sam.segment_image", return_value=[]),
        ):
            mock_load.return_value = (None, None, None)
            result = runner.invoke(app, ["sam", str(src), "-p", "unicorn"])
        assert result.exit_code == 0
        assert "No objects found" in result.stdout

    def test_sam_overwrite_protection(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        existing = tmp_path / "input_sam_0.png"
        existing.write_bytes(b"existing")
        with (
            patch("image_tools.sam.load_model") as mock_load,
            patch("image_tools.sam.segment_image", side_effect=self._mock_segment),
        ):
            mock_load.return_value = (None, None, None)
            result = runner.invoke(app, ["sam", str(src), "-p", "cat"])
        assert result.exit_code == 1

    def test_sam_overwrite_flag(self, tmp_path):
        src = tmp_path / "input.png"
        _create_test_image(src)
        existing = tmp_path / "input_sam_0.png"
        existing.write_bytes(b"existing")
        with (
            patch("image_tools.sam.load_model") as mock_load,
            patch("image_tools.sam.segment_image", side_effect=self._mock_segment),
        ):
            mock_load.return_value = (None, None, None)
            result = runner.invoke(app, ["sam", str(src), "-p", "cat", "--overwrite"])
        assert result.exit_code == 0


class TestBatch:
    def test_batch_resize(self, tmp_path):
        for i in range(3):
            _create_test_image(tmp_path / f"img{i}.png")
        pattern = str(tmp_path / "*.png")
        result = runner.invoke(app, ["batch", pattern, "resize", "--width", "50"])
        assert result.exit_code == 0
        assert "3/3" in result.stdout

    def test_batch_no_matches(self, tmp_path):
        pattern = str(tmp_path / "*.xyz")
        result = runner.invoke(app, ["batch", pattern, "resize", "-w", "50"])
        assert result.exit_code == 1

    def test_batch_no_subcommand(self, tmp_path):
        _create_test_image(tmp_path / "img.png")
        pattern = str(tmp_path / "*.png")
        result = runner.invoke(app, ["batch", pattern])
        assert result.exit_code == 1
