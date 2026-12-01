from PIL import Image

from image_tools.rotate import rotate_image


def _make_image(width=200, height=100):
    return Image.new("RGB", (width, height), color="red")


class TestRotateImage:
    def test_rotate_90(self):
        result = rotate_image(_make_image(), 90)
        assert result.size == (100, 200)

    def test_rotate_180(self):
        result = rotate_image(_make_image(), 180)
        assert result.size == (200, 100)

    def test_rotate_270(self):
        result = rotate_image(_make_image(), 270)
        assert result.size == (100, 200)

    def test_rotate_arbitrary_expand(self):
        result = rotate_image(_make_image(100, 100), 45, expand=True)
        # Expanded canvas should be larger than original
        assert result.size[0] > 100
        assert result.size[1] > 100

    def test_rotate_arbitrary_no_expand(self):
        result = rotate_image(_make_image(100, 100), 45, expand=False)
        assert result.size == (100, 100)
