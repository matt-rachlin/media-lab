"""Mathematical tests for tools.singleshot.{color,tone,wb,enhance,gamut,iqa}."""
from __future__ import annotations

import numpy as np
import pytest

from tools.singleshot import color as c
from tools.singleshot import enhance as e
from tools.singleshot import gamut
from tools.singleshot import iqa
from tools.singleshot import segment as seg
from tools.singleshot import tone as t
from tools.singleshot import wb


def _grad(w=64, h=48, channels_diff=True) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if channels_diff:
        b = (xx / max(w - 1, 1)) * 200 + 20
        grn = (yy / max(h - 1, 1)) * 200 + 30
        r = ((xx + yy) / max(w + h - 2, 1)) * 200 + 40
    else:
        b = grn = r = (xx + yy) / max(w + h - 2, 1) * 255
    return np.dstack([b, grn, r]).clip(0, 255).astype(np.uint8)


# --- T01: S-curve ---------------------------------------------------------


def test_s_curve_zero_identity():
    img = _grad()
    assert np.array_equal(t.tone_curve_s(img, strength=0.0), img)


def test_s_curve_monotone_on_ramp():
    # On a luma ramp 0..255, the curve must remain monotone non-decreasing.
    ramp = np.broadcast_to(np.arange(256, dtype=np.uint8).reshape(1, 256), (1, 256)).copy()
    bgr = np.dstack([ramp, ramp, ramp])
    out = t.tone_curve_s(bgr, strength=0.10)
    y = out[0, :, 0].astype(np.int16)
    assert (np.diff(y) >= 0).all(), "S-curve not monotone"


def test_s_curve_rejects_over_cap():
    img = _grad()
    with pytest.raises(ValueError):
        t.tone_curve_s(img, strength=0.5)  # banned-zone


# --- T04: black-point -----------------------------------------------------


def test_black_point_p1_pulls_dark_pixels_down():
    img = _grad()
    luma_before = float(np.percentile(
        np.dot(img[..., :3].astype(np.float32), [0.114, 0.587, 0.299]), 1.0
    ))
    out = t.black_point_p1(img)
    luma_after = float(np.percentile(
        np.dot(out[..., :3].astype(np.float32), [0.114, 0.587, 0.299]), 1.0
    ))
    assert luma_after <= luma_before + 1.0


# --- T09: expose_ev -------------------------------------------------------


def test_expose_ev_zero_identity():
    img = _grad()
    assert np.array_equal(t.expose_ev(img, 0.0), img)


def test_expose_ev_positive_brightens_negative_darkens():
    img = _grad()
    bright = t.expose_ev(img, 0.5)
    dark = t.expose_ev(img, -0.5)
    assert bright.mean() > img.mean()
    assert dark.mean() < img.mean()


# --- W01: gray-world ------------------------------------------------------


def test_gray_world_balances_means():
    img = _grad()
    out, gains = wb.white_balance_gray_world(img)
    means = out.reshape(-1, 3).mean(axis=0)
    spread = float(means.max() - means.min())
    assert spread < 3.0, f"gray-world means spread {spread} >= 3"
    assert (gains > 0).all()


# --- W02: max-RGB ---------------------------------------------------------


def test_max_rgb_pushes_p99_to_255():
    img = _grad()
    out, gains = wb.white_balance_max_rgb(img, percentile=99.0)
    p99 = np.percentile(out.reshape(-1, 3), 99, axis=0)
    assert (np.abs(p99 - 255.0) <= 5).all(), f"p99 channels after correction: {p99}"


# --- W03: neutral-patch ---------------------------------------------------


def test_neutral_patch_makes_patch_neutral():
    img = _grad(128, 96)
    # Use a small patch in the middle.
    px, py, pw, ph = 40, 30, 16, 16
    out, _ = wb.white_balance_neutral_patch(img, (px, py, pw, ph))
    patch = out[py : py + ph, px : px + pw]
    means = patch.reshape(-1, 3).mean(axis=0)
    spread = float(means.max() - means.min())
    assert spread <= 2.0, f"patch not neutral, spread={spread}"


# --- S01/S02: OKLCh sat ---------------------------------------------------


def test_oklch_global_identity():
    img = _grad()
    out = c.saturation_oklch_global(img, factor=1.0)
    assert np.array_equal(out, img)


def test_oklch_global_caps_at_125():
    img = _grad()
    out_capped = c.saturation_oklch_global(img, factor=1.40)
    out_at_cap = c.saturation_oklch_global(img, factor=1.25)
    # We don't know float-roundtrip preserves exactly; allow 1 LSB.
    diff = np.abs(out_capped.astype(np.int16) - out_at_cap.astype(np.int16)).max()
    assert diff <= 1, f"factor>1.25 not clamped (diff={diff})"


def test_oklch_regional_only_inside_mask():
    img = _grad()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[:h // 2] = 255  # top half = subject
    out = c.saturation_oklch_regional(img, mask, factor=1.25, ceiling=1.25)
    # Bottom half (outside mask) must be unchanged.
    bot_in = img[h // 2 :]
    bot_out = out[h // 2 :]
    assert np.array_equal(bot_in, bot_out), "regional saturation affected pixels outside mask"


# --- E01/E02: USM ---------------------------------------------------------


def test_usm_zero_amount_identity():
    img = _grad()
    out = e.sharpen_unsharp(img, sigma=1.5, amount=0.0)
    assert np.array_equal(out, img)


def test_usm_amount_clamped_at_30pct():
    img = _grad()
    a = e.sharpen_unsharp(img, sigma=1.5, amount=0.30)
    b = e.sharpen_unsharp(img, sigma=1.5, amount=0.99)  # banned-zone
    assert np.array_equal(a, b), "USM amount > 0.30 was not clamped"


def test_usm_increases_tenengrad_on_blurry():
    """Apply USM to a blurry image, Tenengrad sharpness must rise."""
    from tools.shared.metrics import tenengrad

    img = _grad(256, 192)
    import cv2

    blurry = cv2.GaussianBlur(img, (0, 0), sigmaX=2.0)
    t0 = tenengrad(blurry)
    t1 = tenengrad(e.sharpen_unsharp(blurry, sigma=1.5, amount=0.25))
    assert t1 > t0, f"USM did not increase sharpness ({t0} -> {t1})"


# --- E06: vignette --------------------------------------------------------


def test_vignette_zero_identity():
    img = _grad()
    assert np.array_equal(e.vignette_radial(img, strength=0.0), img)


def test_vignette_center_unchanged():
    img = np.full((100, 100, 3), 200, dtype=np.uint8)
    out = e.vignette_radial(img, inner=0.10, outer=0.90, strength=0.5)
    # Center pixel should be near unchanged.
    assert int(out[50, 50, 0]) >= 199


# --- M05/M06: composite ---------------------------------------------------


def test_composite_on_color_alpha_zero_returns_bg():
    img = _grad()
    alpha = np.zeros(img.shape[:2], dtype=np.uint8)
    out = seg.composite_on_color(img, alpha, bg_color=(0, 0, 0))
    assert out.sum() == 0


def test_composite_on_color_alpha_255_returns_fg():
    img = _grad()
    alpha = np.full(img.shape[:2], 255, dtype=np.uint8)
    out = seg.composite_on_color(img, alpha, bg_color=(128, 128, 128))
    assert np.array_equal(out, img)


def test_composite_transparent_shape():
    img = _grad(50, 30)
    alpha = np.full((30, 50), 128, dtype=np.uint8)
    bgra = seg.composite_transparent(img, alpha)
    assert bgra.shape == (30, 50, 4)
    assert np.array_equal(bgra[..., 3], alpha)


# --- P03/P04: 8↔16 conversions --------------------------------------------


def test_8_to_16_lossless_roundtrip():
    img = _grad()
    big = gamut.convert_8_to_16(img)
    back = gamut.convert_16_to_8(big)
    assert np.array_equal(back, img), "8↔16 round-trip failed"


def test_gamut_clip_srgb_in_range_identity():
    img_f = np.random.RandomState(0).rand(8, 8, 3).astype(np.float32)
    out = gamut.gamut_clip_srgb(img_f)
    assert np.array_equal(out, img_f)


def test_gamut_clip_srgb_clips_out_of_range():
    img_f = np.array([[[1.2, -0.3, 0.5]]], dtype=np.float32)
    out = gamut.gamut_clip_srgb(img_f)
    assert (out >= 0).all() and (out <= 1).all()


# --- Q04/Q05: IQA gate ----------------------------------------------------


def test_iqa_per_axis_returns_all_axes():
    img = _grad(256, 192)
    scores = iqa.iqa_per_axis(img)
    for key in ("sharpness", "exposure", "colour", "noise", "dynamic_range"):
        assert key in scores, f"missing axis {key}"
        assert 0.0 <= scores[key] <= 1.0


def test_iqa_gate_fails_with_reason():
    scores = {"sharpness": 0.0, "exposure": 1.0, "colour": 1.0, "noise": 1.0, "dynamic_range": 1.0}
    passed, reasons = iqa.iqa_gate(scores)
    assert not passed
    assert any("sharpness" in r for r in reasons)


def test_iqa_gate_passes_on_good_scores():
    scores = {"sharpness": 0.8, "exposure": 0.8, "colour": 0.8, "noise": 0.8, "dynamic_range": 0.8}
    passed, reasons = iqa.iqa_gate(scores)
    assert passed
    assert reasons == []
