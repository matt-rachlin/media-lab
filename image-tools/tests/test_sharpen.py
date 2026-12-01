from PIL import Image

from image_tools.sharpen import sharpen_image


def _make_image(width=100, height=100):
    return Image.new("RGB", (width, height), color="red")


class TestSharpenImage:
    def test_default_sharpen(self):
        result = sharpen_image(_make_image())
        assert result.size == (100, 100)

    def test_custom_params(self):
        result = sharpen_image(_make_image(), radius=5.0, percent=200, threshold=5)
        assert result.size == (100, 100)
