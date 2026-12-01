#!/usr/bin/env python3
"""Stage 05: base composite (BR9) — 3-stack hierarchical fusion at 2x.

Inputs:
  warped_refined/upscaled_2x/<stem>.tif    2x frames.
  masks/silhouette_2x.png                  Operational silhouette (2x).
  masks/opal_2x.png                        Opal mask (optional; for chromax).
  masks/<feature>_2x.png                   Other feature masks (informational).
  logs/align_refined.json                  Per-frame tile_corr metric.
  manifest.json                            Tunables under 'base_composite'.

Outputs:
  intermediates/BR9_base_2x.tif             Hierarchical base composite.
  intermediates/BR9_base_2x.png             RGBA.
  intermediates/BR9_base_2x.jpg             1200-wide preview.
  intermediates/BR9_base_2x_hq.jpg          Full-res Q95 JPG.
  logs/05_base_composite.log

Pipeline (identical structure to 54_br9_hierarchical.py):
  LEVEL 1 — 3 stacks: sharp / opal / align (ranked).
  LEVEL 2 — per-stack fusion: median (sharp), softmax τ=0.05 (sharp),
            det-merge (align).
  LEVEL 3 — mix: low-freq from median, high-freq from det-align.
            sigma_mix=2.0 has a known soft seam; TODO Laplacian pyramid.
  LEVEL 4 — chromax-opal blend (50% in opal mask).
            optional shadow lifts (face-only — auto-detect via face cascade
            or manifest 'shadow_lifts.regions').
            optional vignette (parameterized).
            light USM + gentle saturation + S-curve (legacy polish).

All ops are tiled (TILE=2048, PAD=128).
"""
from __future__ import annotations

import argparse
import gc
import json
import struct
import sys
import time
import traceback
import zlib
from pathlib import Path

import cv2
import numpy as np
import tifffile

try:
    from tools.shared.notify import notify_long_task_complete
except Exception:  # noqa: BLE001
    def notify_long_task_complete(task, duration_sec, outcome="ok", extra=None):
        return None

try:
    from tools.shared.manifest import load_manifest, save_manifest, record_stage
    from tools.shared.logging import open_stage_log
    from tools.shared.color import bgr_to_oklab, oklab_to_bgr
    from tools.shared.io import write_png_rgba
    from tools.shared.lap_pyramid import blend_laplacian
    from tools.shared.fusion import sigma_clip_fuse, yuv_fuse, specular_max_projection
    from tools.shared.canvas import intersect_validity_masks
except Exception:
    def load_manifest(set_dir): return json.loads((Path(set_dir) / "manifest.json").read_text())
    def save_manifest(set_dir, m): (Path(set_dir) / "manifest.json").write_text(json.dumps(m, indent=2, default=str))
    def record_stage(m, s, outputs, notes=""):
        m.setdefault("stages", {})[s] = {"completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                          "outputs": [str(o) for o in outputs], "notes": notes}
    def open_stage_log(set_dir, stage):
        d = Path(set_dir) / "logs"; d.mkdir(parents=True, exist_ok=True)
        return open(d / f"{stage}.log", "w")

    def _srgb_to_lin(x):
        return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

    def _lin_to_srgb(x):
        x = np.clip(x, 0, 1)
        return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1 / 2.4)) - 0.055)

    def bgr_to_oklab(bgr01):
        srgb = bgr01[..., ::-1]
        lin = _srgb_to_lin(srgb)
        l = 0.4122214708 * lin[..., 0] + 0.5363325363 * lin[..., 1] + 0.0514459929 * lin[..., 2]
        m_ = 0.2119034982 * lin[..., 0] + 0.6806995451 * lin[..., 1] + 0.1073969566 * lin[..., 2]
        s = 0.0883024619 * lin[..., 0] + 0.2817188376 * lin[..., 1] + 0.6299787005 * lin[..., 2]
        l_, m__, s_ = np.cbrt(l), np.cbrt(m_), np.cbrt(s)
        L = 0.2104542553 * l_ + 0.7936177850 * m__ - 0.0040720468 * s_
        a = 1.9779984951 * l_ - 2.4285922050 * m__ + 0.4505937099 * s_
        b = 0.0259040371 * l_ + 0.7827717662 * m__ - 0.8086757660 * s_
        return np.stack([L, a, b], axis=-1)

    def oklab_to_bgr(lab):
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
        m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
        s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
        r = 4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_
        g = -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_
        b_ = -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_
        rgb = np.stack([_lin_to_srgb(r), _lin_to_srgb(g), _lin_to_srgb(b_)], axis=-1)
        return rgb[..., ::-1]

    def write_png_rgba(path, rgba_u8):
        h, w = rgba_u8.shape[:2]
        sig = b'\x89PNG\r\n\x1a\n'
        ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)
        be = np.ascontiguousarray(rgba_u8, dtype='u1').tobytes()
        bpr = w * 4
        filtered = bytearray()
        for y in range(h):
            filtered.append(0)
            filtered.extend(be[y * bpr:(y + 1) * bpr])
        idat = zlib.compress(bytes(filtered), 6)

        def _ck(t, d):
            crc = zlib.crc32(t + d)
            return struct.pack('>I', len(d)) + t + d + struct.pack('>I', crc)
        with open(path, 'wb') as f:
            f.write(sig)
            f.write(_ck(b'IHDR', ihdr))
            f.write(_ck(b'IDAT', idat))
            f.write(_ck(b'IEND', b''))

    # Local fallback shims so the script can be exercised in environments
    # without the new shared modules.
    def blend_laplacian(a, b, mask, levels=6):
        raise RuntimeError("tools.shared.lap_pyramid not importable")

    def sigma_clip_fuse(stack, sigma=2.0, max_iter=3):
        raise RuntimeError("tools.shared.fusion not importable")

    def yuv_fuse(stack):
        raise RuntimeError("tools.shared.fusion not importable")

    def specular_max_projection(stack, luma_threshold=200):
        raise RuntimeError("tools.shared.fusion not importable")

    def intersect_validity_masks(masks):
        masks = list(masks)
        if not masks:
            raise ValueError("empty")
        out = masks[0].copy()
        for m in masks[1:]:
            out = np.minimum(out, m)
        return (out > 127).astype(np.uint8) * 255


TILE_H = 2048
TILE_W = 2048


def _meter_frames(set_dir: Path, kept_names: list, sil_1x, opal_1x, align_data, log):
    warped_r = set_dir / "warped_refined" / "visible"
    upscaled = set_dir / "warped_refined" / "upscaled_2x"
    out = []
    for name in kept_names:
        p_2x = upscaled / f"{name}.tif"
        p_1x = warped_r / f"{name}.tif"
        if not p_2x.exists() or not p_1x.exists():
            continue
        bgr = cv2.cvtColor(tifffile.imread(p_1x), cv2.COLOR_RGB2BGR)
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        ten = float(np.sqrt(sx * sx + sy * sy)[sil_1x].mean())
        opal_c = 0.0
        if opal_1x is not None and opal_1x.any():
            ok = bgr_to_oklab(bgr.astype(np.float32) / 255.0).astype(np.float32)
            c = np.sqrt(ok[..., 1] ** 2 + ok[..., 2] ** 2)
            opal_c = float(c[opal_1x].mean())
        tile_corr = align_data.get(name, {}).get("tile_corr_full", 0)
        # K1.2: pick up the per-frame validity mask if it exists (from the new
        # BORDER_CONSTANT warp path in 03_align.py). Downstream fusion can
        # intersect them so we never average zero-fill.
        valid_p = warped_r / f"{name}.mask.png"
        out.append({"name": name, "path_2x": str(p_2x), "ten": ten,
                    "opal_c": opal_c, "tile_corr": tile_corr,
                    "valid_mask_1x": str(valid_p) if valid_p.exists() else None})
    log.write(f"  metered {len(out)} frames "
              f"(with validity masks: {sum(1 for f in out if f['valid_mask_1x'])})\n")
    return out


def _fuse_sharp_stack(paths, H, W, log):
    """Median + sharpness-softmax (τ=0.05) over a stack, tiled."""
    N = len(paths)
    median = np.zeros((H, W, 3), dtype=np.float32)
    softmax = np.zeros((H, W, 3), dtype=np.float32)
    ty_n = (H + TILE_H - 1) // TILE_H
    tx_n = (W + TILE_W - 1) // TILE_W
    log.write(f"  sharp fuse: {ty_n}x{tx_n} tiles, N={N}\n")
    for ty in range(ty_n):
        for tx in range(tx_n):
            y0, y1 = ty * TILE_H, min((ty + 1) * TILE_H, H)
            x0, x1 = tx * TILE_W, min((tx + 1) * TILE_W, W)
            stk = np.empty((N, y1 - y0, x1 - x0, 3), dtype=np.float32)
            shp = np.empty((N, y1 - y0, x1 - x0), dtype=np.float32)
            for i, p in enumerate(paths):
                full = cv2.cvtColor(tifffile.imread(p), cv2.COLOR_RGB2BGR)
                tile = full[y0:y1, x0:x1].astype(np.float32)
                stk[i] = tile
                g = cv2.cvtColor(tile.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
                shp[i] = cv2.GaussianBlur(np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3)),
                                          (0, 0), sigmaX=2.0)
                del full
            median[y0:y1, x0:x1] = np.median(stk, axis=0)
            sp_max = shp.max(axis=0, keepdims=True) + 1e-6
            sp_norm = shp / sp_max
            w = np.exp(sp_norm / 0.05)
            w /= w.sum(axis=0, keepdims=True) + 1e-6
            for i in range(N):
                softmax[y0:y1, x0:x1] += w[i, ..., None] * stk[i]
            del stk, shp
        gc.collect()
    return (np.clip(median, 0, 255).astype(np.uint8),
            np.clip(softmax, 0, 255).astype(np.uint8))


def _fuse_align_stack(paths, H, W, log):
    """Per-pixel detail merge (sharpness-softmax τ=0.05) — the 'detail' source."""
    N = len(paths)
    out = np.zeros((H, W, 3), dtype=np.uint8)
    ty_n = (H + TILE_H - 1) // TILE_H
    tx_n = (W + TILE_W - 1) // TILE_W
    log.write(f"  align fuse: {ty_n}x{tx_n} tiles, N={N}\n")
    for ty in range(ty_n):
        for tx in range(tx_n):
            y0, y1 = ty * TILE_H, min((ty + 1) * TILE_H, H)
            x0, x1 = tx * TILE_W, min((tx + 1) * TILE_W, W)
            stk = np.empty((N, y1 - y0, x1 - x0, 3), dtype=np.uint8)
            shp = np.empty((N, y1 - y0, x1 - x0), dtype=np.float32)
            for i, p in enumerate(paths):
                full = cv2.cvtColor(tifffile.imread(p), cv2.COLOR_RGB2BGR)
                stk[i] = full[y0:y1, x0:x1]
                g = cv2.cvtColor(stk[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
                shp[i] = cv2.GaussianBlur(np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3)),
                                          (0, 0), sigmaX=3.0)
                del full
            sp_max = shp.max(axis=0, keepdims=True) + 1e-6
            sp_norm = shp / sp_max
            w = np.exp(sp_norm / 0.05)
            w /= w.sum(axis=0, keepdims=True) + 1e-6
            blend = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
            for i in range(N):
                blend += w[i, ..., None] * stk[i].astype(np.float32)
            out[y0:y1, x0:x1] = np.clip(blend, 0, 255).astype(np.uint8)
            del stk, shp
        gc.collect()
    return out


def _mix_low_high(median_u8, det_u8, H, W, sigma_mix):
    """Legacy mix (σ-Gaussian split). Soft seam known.

    Low-freq from median, high-freq from det. Retained as `--mix-method sigma2`
    for A/B comparison; K1.4 introduced `_mix_laplacian` as the canonical
    replacement.
    """
    out = np.empty((H, W, 3), dtype=np.uint8)
    ty_n = (H + TILE_H - 1) // TILE_H
    tx_n = (W + TILE_W - 1) // TILE_W
    for ty in range(ty_n):
        for tx in range(tx_n):
            y0, y1 = ty * TILE_H, min((ty + 1) * TILE_H, H)
            x0, x1 = tx * TILE_W, min((tx + 1) * TILE_W, W)
            m_tile = median_u8[y0:y1, x0:x1]
            d_tile = det_u8[y0:y1, x0:x1]
            m_blur = cv2.GaussianBlur(m_tile, (0, 0), sigmaX=sigma_mix).astype(np.float32)
            d_blur = cv2.GaussianBlur(d_tile, (0, 0), sigmaX=sigma_mix).astype(np.float32)
            d_detail = d_tile.astype(np.float32) - d_blur
            out[y0:y1, x0:x1] = np.clip(m_blur + d_detail, 0, 255).astype(np.uint8)
    return out


def _mix_laplacian(median_u8, det_u8, levels=6, log=None):
    """K1.4: Burt-Adelson Laplacian-pyramid mix. Replaces the σ=2 seam.

    The blend mask is a smooth radial gradient: 1 (use median = low freq) at
    the center, falling to 0 (use det = high freq) toward the periphery, with
    pyramid level providing the actual frequency-band weighting per the
    Burt-Adelson construction. Practically, what we want is: keep median's
    low-freq color/exposure, keep det's high-freq edges. Implementing as
    pyramid blend with a constant mask of 1.0 on the low levels and 0.0 on the
    high levels does that cleanly.

    We approximate by blending in image space with a frequency-domain mask:
    construct the blend by pasting median's lower Laplacian levels with det's
    upper levels.
    """
    from tools.shared.lap_pyramid import laplacian_pyramid, reconstruct_from_laplacian
    a = median_u8.astype(np.float32) / 255.0
    b = det_u8.astype(np.float32) / 255.0
    lp_med = laplacian_pyramid(a, levels)
    lp_det = laplacian_pyramid(b, levels)
    # Take median's lowest-frequency residual + median's coarse Laplacians
    # (low freq), then use det's finer Laplacians (high freq). The crossover
    # is at level `levels // 2`.
    crossover = max(1, levels // 2)
    mixed_pyr = []
    for i, (lm, ld) in enumerate(zip(lp_med, lp_det)):
        if i < crossover:
            mixed_pyr.append(ld)  # high-frequency detail levels
        else:
            mixed_pyr.append(lm)  # low-frequency color/exposure levels
    out = reconstruct_from_laplacian(mixed_pyr)
    if log is not None:
        log.write(f"  laplacian mix: levels={levels} crossover={crossover}\n")
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def _fuse_sigmaclip_stack(paths, H, W, sigma=2.0, log=None):
    """Per-pixel sigma-clipped mean over the full stack, tiled."""
    N = len(paths)
    out = np.zeros((H, W, 3), dtype=np.uint8)
    ty_n = (H + TILE_H - 1) // TILE_H
    tx_n = (W + TILE_W - 1) // TILE_W
    if log is not None:
        log.write(f"  sigmaclip fuse: {ty_n}x{tx_n} tiles, N={N}, sigma={sigma}\n")
    for ty in range(ty_n):
        for tx in range(tx_n):
            y0, y1 = ty * TILE_H, min((ty + 1) * TILE_H, H)
            x0, x1 = tx * TILE_W, min((tx + 1) * TILE_W, W)
            stk = np.empty((N, y1 - y0, x1 - x0, 3), dtype=np.uint8)
            for i, p in enumerate(paths):
                full = cv2.cvtColor(tifffile.imread(p), cv2.COLOR_RGB2BGR)
                stk[i] = full[y0:y1, x0:x1]
                del full
            out[y0:y1, x0:x1] = sigma_clip_fuse(stk, sigma=sigma)
            del stk
        gc.collect()
    return out


def _fuse_yuv_stack(paths, H, W, log=None):
    """YUV-space fusion: sharpness-softmax on Y, Mertens-style on UV. Tiled."""
    N = len(paths)
    out = np.zeros((H, W, 3), dtype=np.uint8)
    ty_n = (H + TILE_H - 1) // TILE_H
    tx_n = (W + TILE_W - 1) // TILE_W
    if log is not None:
        log.write(f"  yuv fuse: {ty_n}x{tx_n} tiles, N={N}\n")
    for ty in range(ty_n):
        for tx in range(tx_n):
            y0, y1 = ty * TILE_H, min((ty + 1) * TILE_H, H)
            x0, x1 = tx * TILE_W, min((tx + 1) * TILE_W, W)
            stk = np.empty((N, y1 - y0, x1 - x0, 3), dtype=np.uint8)
            for i, p in enumerate(paths):
                full = cv2.cvtColor(tifffile.imread(p), cv2.COLOR_RGB2BGR)
                stk[i] = full[y0:y1, x0:x1]
                del full
            out[y0:y1, x0:x1] = yuv_fuse(stk)
            del stk
        gc.collect()
    return out


def _chromax_opal(by_opal_paths_2x, set_dir, opal_full, H, W, log):
    """Top-K=3 chroma blend over the opal region, computed at 1x and resized."""
    warped_r = set_dir / "warped_refined" / "visible"
    paths_1x = [warped_r / Path(p).name for p in by_opal_paths_2x[:8]]
    stack_1x = np.stack(
        [cv2.cvtColor(tifffile.imread(p), cv2.COLOR_RGB2BGR) for p in paths_1x if p.exists()],
        axis=0,
    )
    if stack_1x.size == 0:
        return None, None
    H1, W1 = stack_1x.shape[1:3]
    opal_1x = cv2.imread(str(set_dir / "masks" / "opal.png"), cv2.IMREAD_GRAYSCALE)
    if opal_1x is None:
        log.write("  chromax: no 1x opal mask — skipping\n")
        return None, None
    opal_1x_bool = opal_1x > 100
    opal_rows = np.where(opal_1x_bool.sum(axis=1) > 0)[0]
    if len(opal_rows) == 0:
        return None, None
    y0o = max(0, int(opal_rows.min()) - 32)
    y1o = min(H1, int(opal_rows.max()) + 32)

    N_op = len(stack_1x)
    ca_1x = np.zeros((H1, W1), dtype=np.float32)
    cb_1x = np.zeros((H1, W1), dtype=np.float32)
    STRIP_1X = 256
    for s in range(((y1o - y0o) + STRIP_1X - 1) // STRIP_1X):
        yy0 = y0o + s * STRIP_1X
        yy1 = min(y0o + (s + 1) * STRIP_1X, y1o)
        sh = yy1 - yy0
        L_a = np.empty((N_op, sh, W1), dtype=np.float32)
        a_a = np.empty((N_op, sh, W1), dtype=np.float32)
        b_a = np.empty((N_op, sh, W1), dtype=np.float32)
        for i in range(N_op):
            ok = bgr_to_oklab(stack_1x[i, yy0:yy1].astype(np.float32) / 255.0).astype(np.float32)
            L_a[i] = ok[..., 0]; a_a[i] = ok[..., 1]; b_a[i] = ok[..., 2]
        exp_w = np.exp(-0.5 * ((L_a - 0.5) ** 2) / (0.20 ** 2)).astype(np.float32)
        C_arr = np.sqrt(a_a ** 2 + b_a ** 2).astype(np.float32)
        chroma_score = C_arr * (exp_w + 0.1)
        sorted_scores = -np.sort(-chroma_score, axis=0)
        thr = sorted_scores[min(2, N_op - 1)]
        topk_mask = chroma_score >= thr[None]
        w_chroma = chroma_score * topk_mask.astype(np.float32)
        w_chroma /= (w_chroma.sum(axis=0, keepdims=True) + 1e-6)
        ca_1x[yy0:yy1] = (a_a * w_chroma).sum(axis=0)
        cb_1x[yy0:yy1] = (b_a * w_chroma).sum(axis=0)
    del stack_1x
    gc.collect()
    ca = cv2.resize(ca_1x, (W, H), interpolation=cv2.INTER_LANCZOS4)
    cb = cv2.resize(cb_1x, (W, H), interpolation=cv2.INTER_LANCZOS4)
    ca = cv2.GaussianBlur(ca, (0, 0), sigmaX=8.0)
    cb = cv2.GaussianBlur(cb, (0, 0), sigmaX=8.0)
    return ca, cb


def _apply_chromax(result, opal_full, ca, cb, H, W, log):
    opal_soft = cv2.GaussianBlur(opal_full.astype(np.float32) / 255.0, (0, 0), sigmaX=10.0)
    opal_soft = np.clip(opal_soft, 0, 1) * 0.5
    out = np.empty_like(result)
    ty_n = (H + TILE_H - 1) // TILE_H
    tx_n = (W + TILE_W - 1) // TILE_W
    for ty in range(ty_n):
        for tx in range(tx_n):
            y0, y1 = ty * TILE_H, min((ty + 1) * TILE_H, H)
            x0, x1 = tx * TILE_W, min((tx + 1) * TILE_W, W)
            tile = result[y0:y1, x0:x1]
            ok = bgr_to_oklab(tile.astype(np.float32) / 255.0).astype(np.float32)
            L_, a_, b_ = ok[..., 0], ok[..., 1], ok[..., 2]
            m_ = opal_soft[y0:y1, x0:x1, None]
            a_n = m_[..., 0] * ca[y0:y1, x0:x1] + (1 - m_[..., 0]) * a_
            b_n = m_[..., 0] * cb[y0:y1, x0:x1] + (1 - m_[..., 0]) * b_
            new_ok = np.stack([L_, a_n, b_n], axis=-1).astype(np.float32)
            out[y0:y1, x0:x1] = np.clip(oklab_to_bgr(new_ok) * 255.0, 0, 255).astype(np.uint8)
    return out


def _detect_face_box(sil_full, log):
    """Auto face detection on a grayscale silhouette-mean stand-in.
    Returns (cx, cy, half_w, half_h) in 2x coordinates, or None."""
    # NOTE: caller passes a uint8 RGB-ish image — we synthesize a face-finder
    # input from the silhouette here. A real face cascade needs the actual
    # content. Caller may supply an explicit face_box in manifest.
    try:
        # Use a haarcascade if available.
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            return None
        # Build a stand-in face image: silhouette gradient where bright = body.
        gray = sil_full.astype(np.uint8)
        small = cv2.resize(gray, (512, int(gray.shape[0] * 512 / gray.shape[1])),
                           cv2.INTER_AREA)
        faces = cascade.detectMultiScale(small, 1.2, 4)
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        sx = sil_full.shape[1] / small.shape[1]
        sy = sil_full.shape[0] / small.shape[0]
        return (int((x + w / 2) * sx), int((y + h / 2) * sy),
                int(w * sx / 2), int(h * sy / 2))
    except Exception as e:
        log.write(f"  face detect failed: {e}\n")
        return None


def _shadow_lifts(result, sil_full, opal_full, sil, face_box, regions, log):
    """Apply legacy shadow lifts (eye-socket ring + submalar) — face-only."""
    H, W = sil.shape
    sil_a = sil_full.astype(np.float32) / 255.0
    masks = []
    if "eye_socket_ring" in regions and opal_full is not None:
        opal_bin = (opal_full > 100).astype(np.uint8)
        ring_inner = cv2.dilate(opal_bin, np.ones((201, 201), np.uint8))
        ring_outer = cv2.dilate(opal_bin, np.ones((401, 401), np.uint8))
        ring = (ring_outer.astype(bool)) & (~ring_inner.astype(bool))
        ring_soft = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), sigmaX=50.0)
        ring_soft = np.clip(ring_soft, 0, 1) * sil_a
        masks.append(("eye_socket_ring", ring_soft))
        log.write(f"  shadow.eye_ring coverage(>0.3)={(ring_soft > 0.3).mean()*100:.2f}%\n")
    if "submalar" in regions:
        if face_box is not None:
            cy, half_h = face_box[1], face_box[3]
            y_low = max(0, int(cy + half_h * 0.10))
            y_high = min(H, int(cy + half_h * 0.55))
        else:
            ys, _ = np.where(sil)
            if len(ys) == 0:
                return result
            y_low = int(ys.max() - (ys.max() - ys.min()) * 0.35)
            y_high = int(ys.max() - (ys.max() - ys.min()) * 0.15)
        submalar = np.zeros(sil.shape, dtype=np.uint8)
        submalar[y_low:y_high, :] = 255
        submalar = submalar.astype(bool) & sil
        sm_soft = cv2.GaussianBlur(submalar.astype(np.float32), (0, 0), sigmaX=80.0)
        sm_soft = np.clip(sm_soft, 0, 1) * sil_a
        masks.append(("submalar", sm_soft))
        log.write(f"  shadow.submalar coverage(>0.3)={(sm_soft > 0.3).mean()*100:.2f}%\n")
    if not masks:
        return result
    shadow_mask = np.zeros(sil.shape, dtype=np.float32)
    for _, m in masks:
        shadow_mask = np.maximum(shadow_mask, m)
    g_now = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY).astype(np.float32)
    subj_mean = float(g_now[sil].mean())
    darkness = np.clip((subj_mean - g_now) / 50.0, 0, 1.0) * sil_a
    y_lift = shadow_mask * 30 * darkness
    y_target = g_now + y_lift
    ratio = np.clip(y_target / np.maximum(g_now, 1e-3), 1.0, 2.0)
    return np.clip(result.astype(np.float32) * ratio[..., None], 0, 255).astype(np.uint8)


def _polish(result, sil, sil_a, vignette_params, log):
    H, W = sil.shape
    # S-curve (subtle, subject only)
    ycc = cv2.cvtColor(result, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y = ycc[..., 0] / 255.0
    delta = 0.08 * np.sin(np.pi * y) * (2 * y - 1) * 0.5
    y_new = np.clip(y + delta, 0, 1)
    ycc[..., 0] = np.where(sil, y_new * 255.0, ycc[..., 0])
    result = cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)

    # +8% sat (subject only)
    ty_n = (H + TILE_H - 1) // TILE_H
    tx_n = (W + TILE_W - 1) // TILE_W
    boosted = np.empty_like(result)
    for ty in range(ty_n):
        for tx in range(tx_n):
            y0, y1 = ty * TILE_H, min((ty + 1) * TILE_H, H)
            x0, x1 = tx * TILE_W, min((tx + 1) * TILE_W, W)
            tile = result[y0:y1, x0:x1]
            ok = bgr_to_oklab(tile.astype(np.float32) / 255.0).astype(np.float32)
            L_, a_, b_ = ok[..., 0], ok[..., 1], ok[..., 2]
            C = np.sqrt(a_ * a_ + b_ * b_)
            h = np.arctan2(b_, a_)
            mask = sil[y0:y1, x0:x1].astype(np.float32)
            C_new = C * (1 + 0.08 * mask)
            a_new = C_new * np.cos(h); b_new = C_new * np.sin(h)
            new_ok = np.stack([L_, a_new, b_new], axis=-1).astype(np.float32)
            boosted[y0:y1, x0:x1] = np.clip(oklab_to_bgr(new_ok) * 255.0, 0, 255).astype(np.uint8)
    result = boosted

    # Light USM
    blur = cv2.GaussianBlur(result, (0, 0), sigmaX=1.5)
    detail = result.astype(np.float32) - blur.astype(np.float32)
    weight = sil_a * 0.18
    result = np.clip(result.astype(np.float32) + weight[..., None] * detail, 0, 255).astype(np.uint8)

    if vignette_params.get("enabled", True):
        cy_v, cx_v = H // 2, W // 2
        yy_g, xx_g = np.mgrid[0:H, 0:W]
        dist = np.sqrt((xx_g - cx_v) ** 2 + (yy_g - cy_v) ** 2)
        max_dist = np.sqrt(cx_v ** 2 + cy_v ** 2)
        t = np.clip(dist / max_dist, 0, 1)
        bg_near = float(vignette_params.get("bg_near", 50))
        bg_far = float(vignette_params.get("bg_far", 30))
        bg = np.zeros((H, W, 3), dtype=np.float32)
        for c in range(3):
            bg[..., c] = bg_near * (1 - t) + bg_far * t
        result = (result.astype(np.float32) * sil_a[..., None]
                  + bg * (1 - sil_a[..., None]))
        result = np.clip(result, 0, 255).astype(np.uint8)
    return result


def main(set_dir, force=False, mix_method="laplacian", fusion_method="hierarchical",
         specular_max_opal=False, lap_levels=6):
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "05_base_composite")
    _start_mono = time.monotonic()
    try:
        manifest = load_manifest(set_dir)
        if not force and manifest.get("stages", {}).get("05_base_composite"):
            log.write("05_base_composite already completed\n")
            print("05_base_composite already completed; pass --force to re-run", file=sys.stderr)
            return 0

        # Schema places tunables under settings.base_composite; tolerate legacy
        # top-level placement too.
        bc = (
            manifest.get("settings", {}).get("base_composite")
            or manifest.get("base_composite", {})
        )
        sigma_mix = float(bc.get("sigma_mix", 2.0))
        shadow_cfg = bc.get("shadow_lifts", {})
        vignette = bc.get("vignette", {"enabled": True, "bg_near": 50, "bg_far": 30})
        do_chromax = bool(bc.get("chromax_opal", True))
        log.write(f"  mix_method={mix_method} fusion_method={fusion_method} "
                  f"specular_max_opal={specular_max_opal}\n")

        masks_dir = set_dir / "masks"
        sil_full = cv2.imread(str(masks_dir / "silhouette_2x.png"), cv2.IMREAD_GRAYSCALE)
        sil_a = sil_full.astype(np.float32) / 255.0
        sil = sil_full > 127
        H, W = sil.shape
        log.write(f"  working at {H}x{W}, sigma_mix={sigma_mix}\n")

        opal_full = cv2.imread(str(masks_dir / "opal_2x.png"), cv2.IMREAD_GRAYSCALE)
        opal_1x = cv2.imread(str(masks_dir / "opal.png"), cv2.IMREAD_GRAYSCALE)
        opal_1x_bool = (opal_1x > 100) if opal_1x is not None else None
        sil_1x = cv2.imread(str(masks_dir / (manifest.get("operational_silhouette", "silhouette.png"))),
                            cv2.IMREAD_GRAYSCALE) > 127

        # Build metrics + stacks.
        refined = json.loads((set_dir / "logs" / "align_refined.json").read_text())
        align_data = {r["name"]: r for r in refined["refined"]}
        kept = refined["kept"]
        fm = _meter_frames(set_dir, kept, sil_1x, opal_1x_bool, align_data, log)
        if not fm:
            raise RuntimeError("no frames available for fusion")

        by_sharp = sorted(fm, key=lambda f: -f["ten"])
        by_opal = sorted(fm, key=lambda f: -f["opal_c"])
        by_align = sorted(fm, key=lambda f: -f["tile_corr"])
        log.write(f"  sharp top5: {[f['name'] for f in by_sharp[:5]]}\n")
        log.write(f"  opal  top5: {[f['name'] for f in by_opal[:5]]}\n")
        log.write(f"  align top5: {[f['name'] for f in by_align[:5]]}\n")

        # Independent fusion of all 3 stacks (per audit Q5 — not merged).
        sharp_paths = [f["path_2x"] for f in by_sharp[:30]]
        align_paths = [f["path_2x"] for f in by_align[:30]]

        if fusion_method == "hierarchical":
            median_u8, _softmax_u8 = _fuse_sharp_stack(sharp_paths, H, W, log)
            det_u8 = _fuse_align_stack(align_paths, H, W, log)
            del _softmax_u8
        elif fusion_method == "sigmaclip":
            log.write("  fusion_method=sigmaclip — replacing median path\n")
            median_u8 = _fuse_sigmaclip_stack(sharp_paths, H, W, log=log)
            det_u8 = _fuse_align_stack(align_paths, H, W, log)
        elif fusion_method == "yuv":
            log.write("  fusion_method=yuv — replacing median path\n")
            median_u8 = _fuse_yuv_stack(sharp_paths, H, W, log=log)
            det_u8 = _fuse_align_stack(align_paths, H, W, log)
        else:
            raise ValueError(f"unknown fusion_method: {fusion_method}")

        # K1.4: Laplacian-pyramid mix replaces the σ=2 Gaussian split as canonical.
        if mix_method == "laplacian":
            try:
                mix = _mix_laplacian(median_u8, det_u8, levels=lap_levels, log=log)
            except Exception as e:
                log.write(f"  laplacian mix failed ({e}); falling back to σ={sigma_mix}\n")
                mix = _mix_low_high(median_u8, det_u8, H, W, sigma_mix)
        elif mix_method == "sigma2":
            mix = _mix_low_high(median_u8, det_u8, H, W, sigma_mix)
        else:
            raise ValueError(f"unknown mix_method: {mix_method}")
        del median_u8, det_u8
        gc.collect()

        # Chromax-opal
        if do_chromax and opal_full is not None and opal_1x_bool is not None and opal_1x_bool.any():
            ca, cb = _chromax_opal([f["path_2x"] for f in by_opal], set_dir, opal_full, H, W, log)
            if ca is not None:
                mix = _apply_chromax(mix, opal_full, ca, cb, H, W, log)
                log.write("  chromax-opal applied\n")
            else:
                log.write("  chromax-opal skipped (no usable stack)\n")
        else:
            log.write("  chromax-opal disabled or no opal mask\n")

        # K1.8: optional specular max-projection inside the opal region.
        # Recovers iridescent peaks that median/Mertens averaged away. Falls
        # back to the current pixel elsewhere.
        if specular_max_opal and opal_full is not None:
            try:
                opal_paths_2x = [f["path_2x"] for f in by_opal[:12]]
                stk = np.stack(
                    [cv2.cvtColor(tifffile.imread(p), cv2.COLOR_RGB2BGR)
                     for p in opal_paths_2x if Path(p).exists()],
                    axis=0,
                )
                spec = specular_max_projection(stk, luma_threshold=200)
                opal_soft = cv2.GaussianBlur(opal_full.astype(np.float32) / 255.0,
                                              (0, 0), sigmaX=10.0)
                opal_soft = np.clip(opal_soft, 0, 1)[..., None]
                mix = np.clip(mix.astype(np.float32) * (1 - opal_soft)
                              + spec.astype(np.float32) * opal_soft, 0, 255).astype(np.uint8)
                log.write("  specular max-projection applied inside opal mask\n")
                del stk, spec
                gc.collect()
            except Exception as e:
                log.write(f"  specular max-projection failed: {e}\n")

        # Shadow lifts (face-only)
        if shadow_cfg.get("enabled"):
            face_box = shadow_cfg.get("face_box")
            if face_box is None and shadow_cfg.get("auto_face_detect"):
                face_box = _detect_face_box(sil_full, log)
            regions = shadow_cfg.get("regions", ["eye_socket_ring", "submalar"])
            mix = _shadow_lifts(mix, sil_full, opal_full, sil, face_box, regions, log)

        mix = _polish(mix, sil, sil_a, vignette, log)

        # Save
        out_dir = set_dir / "intermediates"
        out_dir.mkdir(parents=True, exist_ok=True)
        tif_p = out_dir / "BR9_base_2x.tif"
        png_p = out_dir / "BR9_base_2x.png"
        jpg_p = out_dir / "BR9_base_2x.jpg"
        hq_p = out_dir / "BR9_base_2x_hq.jpg"
        tifffile.imwrite(tif_p, cv2.cvtColor(mix, cv2.COLOR_BGR2RGB),
                         photometric="rgb", compression="zlib")
        alpha = cv2.GaussianBlur(sil_full.astype(np.float32), (0, 0), sigmaX=1.5)
        alpha = np.clip(alpha, 0, 255).astype(np.uint8)
        rgba = np.dstack([cv2.cvtColor(mix, cv2.COLOR_BGR2RGB), alpha])
        write_png_rgba(str(png_p), rgba)
        cv2.imwrite(str(hq_p), mix, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(jpg_p), cv2.resize(mix, (1200, int(H * 1200 / W)), cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])

        record_stage(manifest, "05_base_composite",
                     outputs=[str(tif_p), str(png_p), str(jpg_p), str(hq_p)],
                     notes=f"sigma_mix={sigma_mix} shadows={shadow_cfg.get('enabled', False)}")
        save_manifest(set_dir, manifest)
        print(f"OK 05_base_composite: -> {tif_p}")
        notify_long_task_complete(
            task=f"05_base_composite {set_dir.parent.name}/{set_dir.name}",
            duration_sec=time.monotonic() - _start_mono,
            outcome="ok",
            extra=f"out={tif_p.name}",
        )
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 05_base_composite: {e}", file=sys.stderr)
        notify_long_task_complete(
            task=f"05_base_composite {set_dir.parent.name}/{set_dir.name}",
            duration_sec=time.monotonic() - _start_mono,
            outcome="fail",
            extra=str(e)[:120],
        )
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--mix-method", choices=["laplacian", "sigma2"], default="laplacian",
                    help="K1.4: how to blend median + detail layers. "
                         "'laplacian' is canonical; 'sigma2' is the legacy fallback.")
    ap.add_argument("--fusion-method",
                    choices=["hierarchical", "sigmaclip", "yuv"],
                    default="hierarchical",
                    help="K1.6/K1.7: replace median fusion. 'hierarchical' = canonical "
                         "(median+softmax); 'sigmaclip' = K1.6; 'yuv' = K1.7.")
    ap.add_argument("--specular-max-opal", action="store_true",
                    help="K1.8: add specular max-projection inside opal mask.")
    ap.add_argument("--lap-levels", type=int, default=6,
                    help="K1.4: Laplacian pyramid depth (default 6).")
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force,
                  mix_method=args.mix_method, fusion_method=args.fusion_method,
                  specular_max_opal=args.specular_max_opal,
                  lap_levels=args.lap_levels))
