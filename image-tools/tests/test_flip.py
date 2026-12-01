from PIL import Image

from image_tools.flip import flip_image


def _make_gradient():
    """Create an image with a known pixel pattern for flip verification."""
    img = Image.new("RGB", (10, 10), color="black")
    img.putpixel((0, 0), (255, 0, 0))  # red top-left
    return img


class TestFlipImage:
    def test_flip_horizontal(self):
        img = _make_gradient()
        result = flip_image(img, horizontal=True)
        # Red pixel should move to top-right
        assert result.getpixel((9, 0)) == (255, 0, 0)
        assert result.getpixel((0, 0)) == (0, 0, 0)

    def test_flip_vertical(self):
        img = _make_gradient()
        result = flip_image(img, vertical=True)
        # Red pixel should move to bottom-left
        assert result.getpixel((0, 9)) == (255, 0, 0)
        assert result.getpixel((0, 0)) == (0, 0, 0)

    def test_flip_both(self):
        img = _make_gradient()
        result = flip_image(img, horizontal=True, vertical=True)
        # Red pixel should move to bottom-right
        assert result.getpixel((9, 9)) == (255, 0, 0)
        assert result.getpixel((0, 0)) == (0, 0, 0)

    def test_flip_neither(self):
        img = _make_gradient()
        result = flip_image(img)
        assert result.getpixel((0, 0)) == (255, 0, 0)
