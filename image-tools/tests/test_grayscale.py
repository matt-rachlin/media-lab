from PIL import Image

from image_tools.grayscale import to_grayscale, to_inverted, to_sepia


def _make_image(width=100, height=100):
    return Image.new("RGB", (width, height), color="red")


class TestGrayscale:
    def test_to_grayscale(self):
        result = to_grayscale(_make_image())
        assert result.mode == "L"
        assert result.size == (100, 100)

    def test_to_sepia(self):
        result = to_sepia(_make_image())
        assert result.mode == "RGB"
        assert result.size == (100, 100)
        # Sepia should have R > G > B for a red input
        r, g, b = result.getpixel((50, 50))
        assert r >= g >= b

    def test_to_inverted(self):
        result = to_inverted(_make_image())
        assert result.mode == "RGB"
        # Red (255,0,0) inverted should be (0,255,255)
        assert result.getpixel((50, 50)) == (0, 255, 255)

    def test_invert_rgba(self):
        img = Image.new("RGBA", (10, 10), color=(255, 0, 0, 128))
        result = to_inverted(img)
        assert result.mode == "RGBA"
        r, g, b, a = result.getpixel((5, 5))
        assert (r, g, b) == (0, 255, 255)
        assert a == 128  # Alpha preserved
