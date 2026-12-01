from PIL import Image

from image_tools.blur import blur_box, blur_gaussian


def _make_image(width=100, height=100):
    return Image.new("RGB", (width, height), color="red")


class TestBlurGaussian:
    def test_default(self):
        result = blur_gaussian(_make_image())
        assert result.size == (100, 100)

    def test_large_radius(self):
        result = blur_gaussian(_make_image(), radius=10.0)
        assert result.size == (100, 100)


class TestBlurBox:
    def test_default(self):
        result = blur_box(_make_image())
        assert result.size == (100, 100)

    def test_large_radius(self):
        result = blur_box(_make_image(), radius=10)
        assert result.size == (100, 100)
