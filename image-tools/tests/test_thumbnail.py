import pytest
from PIL import Image

from image_tools.thumbnail import make_thumbnail, parse_size


def _make_image(width=400, height=200):
    return Image.new("RGB", (width, height), color="red")


class TestMakeThumbnail:
    def test_shrinks_to_fit(self):
        result = make_thumbnail(_make_image(), 100, 100)
        assert result.size[0] <= 100
        assert result.size[1] <= 100

    def test_preserves_aspect_ratio(self):
        result = make_thumbnail(_make_image(400, 200), 100, 100)
        assert result.size == (100, 50)

    def test_no_upscale(self):
        result = make_thumbnail(_make_image(50, 50), 200, 200)
        assert result.size == (50, 50)

    def test_already_fits(self):
        result = make_thumbnail(_make_image(100, 50), 200, 200)
        assert result.size == (100, 50)


class TestParseSize:
    def test_valid(self):
        assert parse_size("200x200") == (200, 200)

    def test_case_insensitive(self):
        assert parse_size("100X50") == (100, 50)

    def test_invalid_format(self):
        with pytest.raises(ValueError, match="Invalid size format"):
            parse_size("200")

    def test_invalid_no_separator(self):
        with pytest.raises(ValueError, match="Invalid size format"):
            parse_size("abc")
