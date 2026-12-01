import pytest
from PIL import Image

from image_tools.convert import convert_image, resolve_format


class TestResolveFormat:
    def test_jpg(self):
        assert resolve_format("jpg") == "JPEG"

    def test_jpeg(self):
        assert resolve_format("jpeg") == "JPEG"

    def test_png(self):
        assert resolve_format("png") == "PNG"

    def test_webp(self):
        assert resolve_format("webp") == "WEBP"

    def test_case_insensitive(self):
        assert resolve_format("JPG") == "JPEG"
        assert resolve_format("Png") == "PNG"

    def test_with_dot_prefix(self):
        assert resolve_format(".jpg") == "JPEG"

    def test_unsupported(self):
        with pytest.raises(ValueError, match="Unsupported format"):
            resolve_format("xyz")


class TestConvertImage:
    def test_rgb_to_jpeg(self):
        img = Image.new("RGB", (100, 100), color="red")
        result, kwargs = convert_image(img, "jpg")
        assert kwargs["format"] == "JPEG"
        assert "quality" in kwargs
        assert result.mode == "RGB"

    def test_rgba_to_jpeg_strips_alpha(self):
        img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
        result, kwargs = convert_image(img, "jpg")
        assert result.mode == "RGB"

    def test_to_png_no_quality(self):
        img = Image.new("RGB", (100, 100), color="blue")
        _result, kwargs = convert_image(img, "png")
        assert kwargs["format"] == "PNG"
        assert "quality" not in kwargs

    def test_custom_quality(self):
        img = Image.new("RGB", (100, 100))
        _result, kwargs = convert_image(img, "webp", quality=50)
        assert kwargs["quality"] == 50
