from pathlib import Path

import pytest
from PIL import Image, ImageChops

FIXTURES_DIR = Path(__file__).parent / "fixtures"
GOLDEN_DIR = FIXTURES_DIR / "golden"


@pytest.fixture
def fixtures_dir():
    return FIXTURES_DIR


@pytest.fixture
def golden_dir():
    return GOLDEN_DIR


@pytest.fixture
def input_image():
    return FIXTURES_DIR / "input.png"


@pytest.fixture
def input_rgba():
    return FIXTURES_DIR / "input_rgba.png"


def assert_images_equal(output_path: Path, golden_path: Path):
    """Pixel-perfect comparison of two image files."""
    assert golden_path.exists(), (
        f"Golden file missing: {golden_path}. Run: uv run python tests/generate_fixtures.py"
    )
    output = Image.open(output_path)
    golden = Image.open(golden_path)
    assert output.size == golden.size, f"Size mismatch: {output.size} vs {golden.size}"
    assert output.mode == golden.mode, f"Mode mismatch: {output.mode} vs {golden.mode}"
    diff = ImageChops.difference(output, golden)
    bbox = diff.getbbox()
    assert bbox is None, f"Pixel difference at bounding box {bbox}"
