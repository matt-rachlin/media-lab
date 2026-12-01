from PIL import Image

from image_tools.strip import strip_metadata


class TestStripMetadata:
    def test_strips_exif(self):
        img = Image.new("RGB", (10, 10), color="red")
        # Add fake EXIF data
        from PIL.ExifTags import Base

        exif = img.getexif()
        exif[Base.Make] = "TestCamera"
        img.info["exif"] = exif.tobytes()

        result = strip_metadata(img)
        assert not result.getexif()

    def test_preserves_pixels(self):
        img = Image.new("RGB", (10, 10), color="blue")
        result = strip_metadata(img)
        assert result.size == (10, 10)
        assert result.getpixel((5, 5)) == (0, 0, 255)

    def test_preserves_mode(self):
        img = Image.new("RGBA", (10, 10), color=(255, 0, 0, 128))
        result = strip_metadata(img)
        assert result.mode == "RGBA"
