from PIL import Image

from image_tools.info import format_file_size, get_image_info


class TestGetImageInfo:
    def test_basic_info(self, tmp_path):
        path = tmp_path / "test.png"
        img = Image.new("RGB", (100, 50), color="red")
        img.save(path)

        result = get_image_info(path)
        assert result["width"] == 100
        assert result["height"] == 50
        assert result["format"] == "PNG"
        assert result["mode"] == "RGB"
        assert result["file_size"] > 0

    def test_jpeg_info(self, tmp_path):
        path = tmp_path / "test.jpg"
        img = Image.new("RGB", (200, 100))
        img.save(path, format="JPEG")

        result = get_image_info(path)
        assert result["format"] == "JPEG"


class TestFormatFileSize:
    def test_bytes(self):
        assert format_file_size(512) == "512 B"

    def test_kilobytes(self):
        assert format_file_size(2048) == "2.0 KB"

    def test_megabytes(self):
        assert format_file_size(1024 * 1024 * 3) == "3.0 MB"
