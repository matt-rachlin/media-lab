import pytest
from PIL import Image

from image_tools.crop import crop_image


def _make_image(width=200, height=100):
    return Image.new("RGB", (width, height), color="red")


class TestCropImage:
    def test_crop_left(self):
        result = crop_image(_make_image(), left=50)
        assert result.size == (150, 100)

    def test_crop_top(self):
        result = crop_image(_make_image(), top=30)
        assert result.size == (200, 70)

    def test_crop_right(self):
        result = crop_image(_make_image(), right=50)
        assert result.size == (150, 100)

    def test_crop_bottom(self):
        result = crop_image(_make_image(), bottom=30)
        assert result.size == (200, 70)

    def test_crop_all_sides(self):
        result = crop_image(_make_image(), left=10, top=10, right=10, bottom=10)
        assert result.size == (180, 80)

    def test_crop_exceeds_width(self):
        with pytest.raises(ValueError, match="empty"):
            crop_image(_make_image(100, 100), left=60, right=60)

    def test_crop_exceeds_height(self):
        with pytest.raises(ValueError, match="empty"):
            crop_image(_make_image(100, 100), top=60, bottom=60)

    def test_no_crop(self):
        result = crop_image(_make_image())
        assert result.size == (200, 100)
