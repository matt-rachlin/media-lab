"""Tests for ICC profile embedding in tools.shared.io tagged writers.

Covers PNG / JPG / TIF dispatch via write_image_tagged plus the per-format
helpers. Skips gracefully if PIL or the bundled profile is unavailable.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

PIL = pytest.importorskip("PIL.Image", reason="PIL required for ICC roundtrip")
from PIL import Image  # noqa: E402

from tools.shared.io import (  # noqa: E402
    TIFF_TAG_ICCPROFILE,
    write_image_tagged,
    write_jpg_with_icc,
    write_png_with_icc,
    write_tif_with_icc,
)


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROFILE = WORKSPACE_ROOT / "data" / "icc" / "sRGB_v4_ICC_preference.icc"


@pytest.fixture(scope="module")
def profile_path() -> Path:
    if not DEFAULT_PROFILE.exists():
        pytest.skip(
            f"ICC profile not present at {DEFAULT_PROFILE}; run data/icc/fetch.sh"
        )
    return DEFAULT_PROFILE


@pytest.fixture(scope="module")
def profile_bytes(profile_path: Path) -> bytes:
    return profile_path.read_bytes()


@pytest.fixture
def synthetic_rgb() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(16, 24, 3), dtype=np.uint8)


@pytest.fixture
def synthetic_rgba(synthetic_rgb: np.ndarray) -> np.ndarray:
    alpha = np.full(synthetic_rgb.shape[:2] + (1,), 200, dtype=np.uint8)
    return np.concatenate([synthetic_rgb, alpha], axis=2)


def test_write_png_with_icc_embeds_profile(
    tmp_path: Path,
    synthetic_rgb: np.ndarray,
    profile_path: Path,
    profile_bytes: bytes,
) -> None:
    out = tmp_path / "rgb.png"
    write_png_with_icc(out, synthetic_rgb, profile_path)
    assert out.exists() and out.stat().st_size > 0

    with Image.open(out) as img:
        embedded = img.info.get("icc_profile")
    assert embedded, "PNG: expected icc_profile in img.info"
    assert len(embedded) == len(profile_bytes)
    assert embedded == profile_bytes


def test_write_png_with_icc_rgba(
    tmp_path: Path,
    synthetic_rgba: np.ndarray,
    profile_path: Path,
    profile_bytes: bytes,
) -> None:
    out = tmp_path / "rgba.png"
    write_png_with_icc(out, synthetic_rgba, profile_path)
    with Image.open(out) as img:
        assert img.mode == "RGBA"
        embedded = img.info.get("icc_profile")
    assert embedded == profile_bytes


def test_write_jpg_with_icc_embeds_profile(
    tmp_path: Path,
    synthetic_rgb: np.ndarray,
    profile_path: Path,
    profile_bytes: bytes,
) -> None:
    out = tmp_path / "rgb.jpg"
    write_jpg_with_icc(out, synthetic_rgb, profile_path, quality=92)
    assert out.exists() and out.stat().st_size > 0

    with Image.open(out) as img:
        embedded = img.info.get("icc_profile")
    assert embedded, "JPG: expected icc_profile in img.info"
    assert embedded == profile_bytes


def _read_tiff_tag(path: Path, tag_id: int) -> bytes | None:
    """Minimal TIFF tag reader: returns the bytes of `tag_id` if present.

    Supports little-endian classic TIFF (the only flavor tifffile writes by
    default). Returns None if the tag is not found.
    """
    raw = path.read_bytes()
    if raw[:2] not in (b"II", b"MM"):
        return None
    endian = "<" if raw[:2] == b"II" else ">"
    magic = struct.unpack(endian + "H", raw[2:4])[0]
    if magic != 42:
        return None  # not classic TIFF (BigTIFF unsupported here)
    ifd_off = struct.unpack(endian + "I", raw[4:8])[0]
    n = struct.unpack(endian + "H", raw[ifd_off : ifd_off + 2])[0]
    entry = ifd_off + 2
    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
    for _ in range(n):
        tid, ttype, count = struct.unpack(endian + "HHI", raw[entry : entry + 8])
        value_or_off = raw[entry + 8 : entry + 12]
        size = type_sizes.get(ttype, 1) * count
        if tid == tag_id:
            if size <= 4:
                return value_or_off[:size]
            off = struct.unpack(endian + "I", value_or_off)[0]
            return raw[off : off + size]
        entry += 12
    return None


def test_write_tif_with_icc_embeds_profile(
    tmp_path: Path,
    synthetic_rgb: np.ndarray,
    profile_path: Path,
    profile_bytes: bytes,
) -> None:
    out = tmp_path / "rgb.tif"
    write_tif_with_icc(out, synthetic_rgb, profile_path)
    assert out.exists() and out.stat().st_size > 0

    embedded = _read_tiff_tag(out, TIFF_TAG_ICCPROFILE)
    assert embedded is not None, "TIF: tag 34675 (ICCProfile) missing"
    assert len(embedded) == len(profile_bytes)
    assert embedded == profile_bytes


def test_write_image_tagged_dispatch(
    tmp_path: Path,
    synthetic_rgb: np.ndarray,
    profile_path: Path,
    profile_bytes: bytes,
) -> None:
    """Dispatcher picks the right writer by extension."""
    targets = {
        "out.png": "png",
        "out.jpg": "jpg",
        "out.jpeg": "jpg",
        "out.tif": "tif",
        "out.tiff": "tif",
    }
    for name, kind in targets.items():
        out = tmp_path / name
        write_image_tagged(out, synthetic_rgb, profile_path)
        assert out.exists() and out.stat().st_size > 0

        if kind in ("png", "jpg"):
            with Image.open(out) as img:
                embedded = img.info.get("icc_profile")
        else:
            embedded = _read_tiff_tag(out, TIFF_TAG_ICCPROFILE)
        assert embedded == profile_bytes, f"{name}: ICC bytes mismatch"


def test_write_image_tagged_rejects_unknown_extension(
    tmp_path: Path,
    synthetic_rgb: np.ndarray,
    profile_path: Path,
) -> None:
    with pytest.raises(ValueError, match="unsupported extension"):
        write_image_tagged(tmp_path / "out.bmp", synthetic_rgb, profile_path)
