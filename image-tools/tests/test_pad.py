from PIL import Image

from image_tools.pad import pad_image


def _make_image(width=100, height=100):
    return Image.new("RGB", (width, height), color="red")


class TestPadImage:
    def test_pad_left(self):
        result = pad_image(_make_image(), left=20)
        assert result.size == (120, 100)

    def test_pad_top(self):
        result = pad_image(_make_image(), top=20)
        assert result.size == (100, 120)

    def test_pad_right(self):
        result = pad_image(_make_image(), right=20)
        assert result.size == (120, 100)

    def test_pad_bottom(self):
        result = pad_image(_make_image(), bottom=20)
        assert result.size == (100, 120)

    def test_pad_all_sides(self):
        result = pad_image(_make_image(), left=10, top=20, right=30, bottom=40)
        assert result.size == (140, 160)

    def test_pad_color(self):
        result = pad_image(_make_image(10, 10), left=5, color="blue")
        # Top-left corner should be the padding color
        assert result.getpixel((0, 0)) == (0, 0, 255)
        # Original content starts at offset
        assert result.getpixel((5, 0)) == (255, 0, 0)

    def test_pad_hex_color(self):
        result = pad_image(_make_image(10, 10), left=5, color="#00ff00")
        assert result.getpixel((0, 0)) == (0, 255, 0)

    def test_no_pad(self):
        result = pad_image(_make_image())
        assert result.size == (100, 100)
