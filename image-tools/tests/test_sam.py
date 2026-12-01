from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch
from PIL import Image

from image_tools.sam import default_output_path, segment_image


def _make_fake_results(masks, scores):
    """Build a results dict matching processor.post_process_instance_segmentation output."""
    return [{"masks": masks, "scores": scores}]


class TestSegmentImage:
    def test_returns_rgba_images(self):
        img = Image.new("RGB", (100, 80), color="red")
        mask = torch.ones(80, 100, dtype=torch.bool)
        fake_results = _make_fake_results([mask], [0.9])

        model = MagicMock()
        processor = MagicMock()
        processor.return_value = MagicMock()
        processor.return_value.to = MagicMock(return_value=processor.return_value)
        processor.return_value.get = MagicMock(return_value=torch.tensor([[80, 100]]))
        processor.post_process_instance_segmentation.return_value = fake_results

        results = segment_image(img, "object", model, processor, torch.device("cpu"))

        assert len(results) == 1
        assert results[0].mode == "RGBA"
        assert results[0].size == (100, 80)

    def test_preserves_dimensions(self):
        img = Image.new("RGB", (200, 150), color="blue")
        mask = torch.ones(150, 200, dtype=torch.bool)
        fake_results = _make_fake_results([mask], [0.8])

        model = MagicMock()
        processor = MagicMock()
        processor.return_value = MagicMock()
        processor.return_value.to = MagicMock(return_value=processor.return_value)
        processor.return_value.get = MagicMock(return_value=torch.tensor([[150, 200]]))
        processor.post_process_instance_segmentation.return_value = fake_results

        results = segment_image(img, "thing", model, processor, torch.device("cpu"))

        assert results[0].size == (200, 150)

    def test_multiple_masks_sorted_by_score(self):
        img = Image.new("RGB", (100, 80), color="green")
        mask1 = torch.ones(80, 100, dtype=torch.bool)
        mask2 = torch.zeros(80, 100, dtype=torch.bool)
        mask2[:40, :50] = True
        fake_results = _make_fake_results([mask1, mask2], [0.6, 0.9])

        model = MagicMock()
        processor = MagicMock()
        processor.return_value = MagicMock()
        processor.return_value.to = MagicMock(return_value=processor.return_value)
        processor.return_value.get = MagicMock(return_value=torch.tensor([[80, 100]]))
        processor.post_process_instance_segmentation.return_value = fake_results

        results = segment_image(img, "thing", model, processor, torch.device("cpu"))

        assert len(results) == 2
        # First result should be from the higher-scoring mask (0.9)
        alpha0 = np.array(results[0])[:, :, 3]
        alpha1 = np.array(results[1])[:, :, 3]
        # mask2 (score 0.9) is partial — fewer fully-opaque pixels
        assert alpha0.sum() < alpha1.sum()

    def test_empty_masks_returns_empty(self):
        img = Image.new("RGB", (100, 80), color="red")
        fake_results = _make_fake_results([], [])

        model = MagicMock()
        processor = MagicMock()
        processor.return_value = MagicMock()
        processor.return_value.to = MagicMock(return_value=processor.return_value)
        processor.return_value.get = MagicMock(return_value=torch.tensor([[80, 100]]))
        processor.post_process_instance_segmentation.return_value = fake_results

        results = segment_image(img, "nothing", model, processor, torch.device("cpu"))

        assert results == []

    def test_mask_applied_as_alpha(self):
        img = Image.new("RGB", (10, 10), color=(255, 0, 0))
        mask = torch.zeros(10, 10, dtype=torch.bool)
        mask[2:8, 2:8] = True
        fake_results = _make_fake_results([mask], [0.95])

        model = MagicMock()
        processor = MagicMock()
        processor.return_value = MagicMock()
        processor.return_value.to = MagicMock(return_value=processor.return_value)
        processor.return_value.get = MagicMock(return_value=torch.tensor([[10, 10]]))
        processor.post_process_instance_segmentation.return_value = fake_results

        results = segment_image(img, "box", model, processor, torch.device("cpu"))
        alpha = np.array(results[0])[:, :, 3]

        # Masked region should be opaque
        assert np.all(alpha[2:8, 2:8] == 255)
        # Outside mask should be transparent
        assert alpha[0, 0] == 0
        assert alpha[9, 9] == 0


class TestDefaultOutputPath:
    def test_basic(self):
        p = Path("/some/dir/photo.jpg")
        assert default_output_path(p, 0) == Path("/some/dir/photo_sam_0.png")

    def test_index(self):
        p = Path("image.png")
        assert default_output_path(p, 3) == Path("image_sam_3.png")

    def test_always_png(self):
        p = Path("photo.webp")
        result = default_output_path(p, 1)
        assert result.suffix == ".png"
