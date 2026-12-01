from PIL import Image

from image_tools.resize import (
    parse_size_string,
    resize_by_dimensions,
    resize_by_scale,
    resize_to_max_size,
)


def _make_image(width=100, height=100):
    return Image.new("RGB", (width, height), color="red")


class TestResizeByDimensions:
    def test_both_dimensions(self):
        img = _make_image(200, 100)
        result = resize_by_dimensions(img, width=100, height=50)
        assert result.size == (100, 50)

    def test_width_only(self):
        img = _make_image(200, 100)
        result = resize_by_dimensions(img, width=100)
        assert result.size == (100, 50)

    def test_height_only(self):
        img = _make_image(200, 100)
        result = resize_by_dimensions(img, height=50)
        assert result.size == (100, 50)

    def test_no_dimensions(self):
        img = _make_image(200, 100)
        result = resize_by_dimensions(img)
        assert result.size == (200, 100)


class TestResizeByScale:
    def test_scale_down(self):
        img = _make_image(200, 100)
        result = resize_by_scale(img, 0.5)
        assert result.size == (100, 50)

    def test_scale_up(self):
        img = _make_image(100, 100)
        result = resize_by_scale(img, 2.0)
        assert result.size == (200, 200)


class TestResizeToMaxSize:
    def test_fits_under_limit(self):
        img = _make_image(50, 50)
        result, quality = resize_to_max_size(img, max_bytes=1024 * 1024)
        assert result.size[0] <= 50
        assert result.size[1] <= 50

    def test_reduces_for_small_limit(self):
        img = _make_image(1000, 1000)
        result, _quality = resize_to_max_size(img, max_bytes=5000)
        assert result.size[0] < 1000 or result.size[1] < 1000


class TestParseSizeString:
    def test_megabytes(self):
        assert parse_size_string("1M") == 1024 * 1024

    def test_kilobytes(self):
        assert parse_size_string("500K") == 500 * 1024

    def test_bytes(self):
        assert parse_size_string("1024B") == 1024

    def test_plain_number(self):
        assert parse_size_string("2048") == 2048

    def test_decimal(self):
        assert parse_size_string("1.5M") == int(1.5 * 1024 * 1024)

    def test_mb_suffix(self):
        assert parse_size_string("2MB") == 2 * 1024 * 1024
