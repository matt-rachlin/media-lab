from pathlib import Path
from unittest.mock import MagicMock

import torch
from PIL import Image

from image_tools.rmbg import default_output_path, remove_background


def _mock_model():
    """Create a mock model that returns a sigmoid-ready mask tensor."""
    model = MagicMock()
    # Model returns list of tensors; last one is used. Shape: (1, 1, 1024, 1024)
    mask = torch.ones(1, 1, 1024, 1024) * 0.9
    # sigmoid() of a high value ≈ 1.0; we pre-sigmoid so use logit
    raw = torch.logit(mask)
    model.return_value = [raw]
    return model


class TestRemoveBackground:
    def test_output_is_rgba(self):
        img = Image.new("RGB", (100, 80), "red")
        model = _mock_model()
        device = torch.device("cpu")
        result = remove_background(img, model=model, device=device)
        assert result.mode == "RGBA"

    def test_preserves_dimensions(self):
        img = Image.new("RGB", (200, 150), "blue")
        model = _mock_model()
        device = torch.device("cpu")
        result = remove_background(img, model=model, device=device)
        assert result.size == (200, 150)

    def test_has_alpha_channel(self):
        img = Image.new("RGB", (50, 50), "green")
        model = _mock_model()
        device = torch.device("cpu")
        result = remove_background(img, model=model, device=device)
        assert result.split()[-1] is not None  # alpha channel exists

    def test_rgba_input(self):
        img = Image.new("RGBA", (100, 80), (255, 0, 0, 128))
        model = _mock_model()
        device = torch.device("cpu")
        result = remove_background(img, model=model, device=device)
        assert result.mode == "RGBA"
        assert result.size == (100, 80)

    def test_l_mode_input(self):
        img = Image.new("L", (100, 80), 128)
        model = _mock_model()
        device = torch.device("cpu")
        result = remove_background(img, model=model, device=device)
        assert result.mode == "RGBA"


class TestDefaultOutputPath:
    def test_jpg_to_png(self):
        result = default_output_path(Path("photo.jpg"))
        assert result == Path("photo_rmbg.png")

    def test_png_stays_png(self):
        result = default_output_path(Path("image.png"))
        assert result == Path("image_rmbg.png")

    def test_webp_to_png(self):
        result = default_output_path(Path("pic.webp"))
        assert result == Path("pic_rmbg.png")

    def test_nested_path(self):
        result = default_output_path(Path("/some/dir/photo.jpeg"))
        assert result == Path("/some/dir/photo_rmbg.png")
