from PIL import Image

from image_tools.brightness import adjust_image


def _make_image(width=100, height=100):
    return Image.new("RGB", (width, height), color=(128, 128, 128))


class TestAdjustImage:
    def test_increase_brightness(self):
        img = _make_image()
        result = adjust_image(img, brightness=2.0)
        # Brighter pixel values
        assert result.getpixel((50, 50))[0] > 128

    def test_decrease_brightness(self):
        img = _make_image()
        result = adjust_image(img, brightness=0.5)
        assert result.getpixel((50, 50))[0] < 128

    def test_contrast(self):
        result = adjust_image(_make_image(), contrast=1.5)
        assert result.size == (100, 100)

    def test_saturation(self):
        result = adjust_image(_make_image(), saturation=0.0)
        assert result.size == (100, 100)

    def test_multiple_adjustments(self):
        result = adjust_image(_make_image(), brightness=1.2, contrast=0.8, saturation=1.5)
        assert result.size == (100, 100)

    def test_no_adjustment(self):
        img = _make_image()
        result = adjust_image(img)
        assert result.getpixel((50, 50)) == (128, 128, 128)
