"""Mathematical tests for tools.singleshot.geometry — see CATALOG.md §1."""
from __future__ import annotations

import numpy as np
import pytest

from tools.singleshot import geometry as g


def _grad_image(w: int = 64, h: int = 48) -> np.ndarray:
    """A predictable BGR uint8 gradient. Different per channel."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    b = (xx / max(w - 1, 1)) * 255
    grn = (yy / max(h - 1, 1)) * 255
    r = ((xx + yy) / max(w + h - 2, 1)) * 255
    return np.dstack([b, grn, r]).clip(0, 255).astype(np.uint8)


# --- G02: exif_transpose ----------------------------------------------------


@pytest.mark.parametrize("orient", [1, 2, 3, 4, 5, 6, 7, 8])
def test_exif_transpose_double_inverse_is_identity(orient):
    """Applying orientation twice equals identity (every orientation is its own inverse)."""
    img = _grad_image()
    once = g.exif_transpose_inplace(img, orient)
    # Inverse: forward then backward via the 8-orientation inverse table
    inv_map = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 8, 7: 7, 8: 6}
    twice = g.exif_transpose_inplace(once, inv_map[orient])
    assert twice.shape == img.shape
    assert np.array_equal(twice, img), (
        f"orient={orient} round-trip diverged at "
        f"{np.argwhere(twice != img)[:3]}"
    )


# --- G03: rotate_n90 -------------------------------------------------------


def test_rotate_n90_k4_identity():
    img = _grad_image()
    out = g.rotate_n90(img, 4)
    assert np.array_equal(out, img)


def test_rotate_n90_k2_equals_double_flip():
    img = _grad_image()
    flipped = img[::-1, ::-1].copy()
    assert np.array_equal(g.rotate_n90(img, 2), flipped)


# --- G04: rotate_arbitrary -------------------------------------------------


def test_rotate_arbitrary_zero_is_identity():
    img = _grad_image()
    assert np.array_equal(g.rotate_arbitrary(img, 0.0), img)


def test_rotate_arbitrary_90_matches_rotate_n90():
    img = _grad_image()
    a = g.rotate_arbitrary(img, 90.0)
    b = g.rotate_n90(img, 1)
    assert a.shape == b.shape
    # Lanczos-interpolated rotation differs slightly from exact-pixel rot90 due to
    # sub-pixel sampling at the half-pixel canvas centre. 8 MAE is a reasonable
    # bound on a smooth gradient.
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()
    assert diff < 8.0, f"mean abs diff {diff} > 8.0"


# --- G05: resize_lanczos ---------------------------------------------------


def test_resize_lanczos_round_trip_on_gradient():
    img = _grad_image(128, 96)
    half = g.resize_lanczos(img, 64, 48)
    assert half.shape == (48, 64, 3)
    restored = g.resize_lanczos(half, 128, 96)
    err = np.abs(restored.astype(np.int16) - img.astype(np.int16)).mean()
    # Smooth gradient should survive Lanczos round-trip with low error.
    assert err < 4.0, f"round-trip MAE {err} >= 4"


def test_resize_lanczos_rejects_zero_dims():
    img = _grad_image()
    with pytest.raises(ValueError):
        g.resize_lanczos(img, 0, 10)


# --- G06: resize_longest_edge ---------------------------------------------


def test_resize_longest_edge_exact():
    img = _grad_image(120, 90)  # 4:3
    out = g.resize_longest_edge(img, 60)
    h, w = out.shape[:2]
    assert max(h, w) == 60
    # Aspect ratio preserved to ±1 px.
    expected_h = round(90 * (60 / 120))
    assert abs(h - expected_h) <= 1


def test_resize_longest_edge_already_correct():
    img = _grad_image(100, 60)
    out = g.resize_longest_edge(img, 100)
    assert out.shape == img.shape


# --- G07: crop_rect -------------------------------------------------------


def test_crop_rect_basic_shape():
    img = _grad_image(50, 40)
    out = g.crop_rect(img, 5, 4, 20, 10)
    assert out.shape == (10, 20, 3)


def test_crop_rect_clips_out_of_bounds():
    img = _grad_image(50, 40)
    out = g.crop_rect(img, -10, -10, 30, 20)
    assert out.shape == (10, 20, 3)


def test_crop_rect_empty_raises():
    img = _grad_image(50, 40)
    with pytest.raises(ValueError):
        g.crop_rect(img, 100, 100, 5, 5)


# --- G08: crop_from_mask --------------------------------------------------


def test_crop_from_mask_contains_subject():
    img = _grad_image(100, 80)
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[20:60, 30:70] = 255
    out = g.crop_from_mask(img, mask, pad_pct=0.0)
    assert out.shape == (40, 40, 3)


def test_crop_from_mask_empty_returns_original():
    img = _grad_image()
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    out = g.crop_from_mask(img, mask, pad_pct=0.0)
    assert np.array_equal(out, img)


# --- G01: inspect_metadata (tested via a tmp JPEG) ------------------------


def test_inspect_metadata_round_trip(tmp_path):
    """Save a tiny JPEG, then read its metadata and check dims."""
    import cv2

    img = _grad_image(48, 32)
    p = tmp_path / "tiny.jpg"
    cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    meta = g.inspect_metadata(p)
    assert meta["width"] == 48
    assert meta["height"] == 32
    assert meta["exif_orientation"] == 1
    assert meta["bytes"] > 0
