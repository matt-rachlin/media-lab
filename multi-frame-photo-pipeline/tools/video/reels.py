"""High-level reel patterns built on core primitives.

Each function is self-contained and returns the output path.
All accept RGB uint8 images. Designed for IG Reel (1080x1920) by default
but accept arbitrary dimensions.
"""
from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np

from .core import (
    Compositor,
    VideoBuilder,
    fit_to_width,
    load_rgb,
    load_rgba,
    smoothstep,
)

# ---------------------------------------------------------------------------
# A/B dissolve reel (from legacy/ab_dissolve_reel.py)
# ---------------------------------------------------------------------------

def dissolve_reel(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    output: Path | str,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    bg_a: tuple[int, int, int] = (255, 220, 60),   # yellow RGB
    bg_b: tuple[int, int, int] = (0, 0, 0),         # black RGB
    hold_a: float = 2.0,
    dissolve_to_b_bg: float = 2.0,
    overlap: float = 1.0,           # how much A->B overlaps the bg dissolve
    hold_b: float = 2.0,
    fade_out: float = 2.0,
) -> Path:
    """Yellow -> A on yellow -> bg fades to black + A fades out, B fades in -> hold B -> fade to black.

    `frame_a` may be RGB or RGBA (alpha preserved). `frame_b` is RGB.
    """
    t_yel_end = hold_a
    t_d1_end = t_yel_end + dissolve_to_b_bg
    t_d2_start = t_yel_end + (dissolve_to_b_bg - overlap)
    t_d2_end = t_d2_start + dissolve_to_b_bg * 0.5 + overlap
    t_hold_end = t_d2_end + hold_b
    t_out_end = t_hold_end + fade_out
    total = t_out_end
    n = int(round(total * fps))

    a_layer = fit_to_width(frame_a, width)
    b_layer = fit_to_width(frame_b, width)
    bg_a_arr = np.array(bg_a, dtype=np.float32)
    bg_b_arr = np.array(bg_b, dtype=np.float32)

    with VideoBuilder(width, height, fps=fps).open(Path(output)) as vb:
        for i in range(n):
            t = i / fps
            d1 = smoothstep((t - t_yel_end) / max(t_d1_end - t_yel_end, 1e-6))
            d2 = smoothstep((t - t_d2_start) / max(t_d2_end - t_d2_start, 1e-6))
            bg_u = float(d1)
            a_alpha = float(d1) * float(1.0 - d2)
            b_alpha = float(d2)
            if t >= t_hold_end:
                b_alpha = float(1.0 - smoothstep((t - t_hold_end) / max(fade_out, 1e-6)))
                a_alpha = 0.0
            color = bg_a_arr * (1.0 - bg_u) + bg_b_arr * bg_u
            frame = np.broadcast_to(color.astype(np.uint8), (height, width, 3)).copy()
            if b_alpha > 0:
                Compositor.center_paste(frame, b_layer, b_alpha)
            if a_alpha > 0:
                Compositor.center_paste(frame, a_layer, a_alpha)
            vb.add_frame(frame)
        return vb.finalize()


# ---------------------------------------------------------------------------
# UV/visible flicker reel (from legacy/lyons_certo_uv_reel.py + akm_muller_uv_gif.py)
# ---------------------------------------------------------------------------

def _gen_flickers(
    t_start: float,
    t_end: float,
    rate0: float,
    rate1: float,
    rng: np.random.Generator,
    fps: int,
    gap_frac: float = 0.55,
) -> list[tuple[float, float]]:
    """Log-linear ramping flicker events between t_start and t_end."""
    events: list[tuple[float, float]] = []
    span = max(t_end - t_start, 1e-6)
    log_ratio = float(np.log(rate1 / rate0))
    min_frame = 1.0 / fps
    t = t_start
    while t < t_end:
        p = (t - t_start) / span
        rate = rate0 * float(np.exp(p * log_ratio))
        cycle = 1.0 / rate
        gap = rng.exponential(max(min_frame * 0.5, cycle * gap_frac))
        t += gap
        if t >= t_end:
            break
        dur = max(min_frame, rng.exponential(max(min_frame * 0.5, cycle * (1.0 - gap_frac))))
        end = min(t + dur, t_end)
        events.append((t, end))
        t = end
    return events


def _event_lookup(events: list[tuple[float, float]]):
    starts = [s for s, _ in events]
    ends = [e for _, e in events]

    def in_event(t: float) -> bool:
        i = bisect_right(starts, t) - 1
        return 0 <= i < len(events) and ends[i] > t

    return in_event


def uv_visible_reel(
    visible: np.ndarray,
    uv: np.ndarray,
    output: Path | str,
    mask: np.ndarray | None = None,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    duration: float = 6.0,
    bg_visible: tuple[int, int, int] = (0, 0, 0),
    bg_uv: tuple[int, int, int] = (44, 14, 78),
    rate_low: float = 0.6,
    rate_high: float = 32.0,
    ramp_up: float = 2.0,
    uv_hold: float = 1.0,
    ramp_down: float = 2.0,
    visible_hold: float = 1.0,
    seed: int = 11,
) -> Path:
    """Flicker between visible and UV at log-linear varying rate. Both inputs same shape.

    Phases: ramp_up flicker -> uv_hold -> ramp_down flicker -> visible_hold.
    If `mask` is provided (float [0,1] H,W), composites pendant over bg colours.
    Otherwise blends full frames.
    """
    t_ramp_up_end = ramp_up
    t_uv_hold_end = t_ramp_up_end + uv_hold
    t_ramp_dn_end = t_uv_hold_end + ramp_down
    t_total = t_ramp_dn_end + visible_hold
    total = duration if duration > 0 else t_total
    n = int(round(total * fps))

    rng = np.random.default_rng(seed)
    flickers_up = _gen_flickers(0.0, t_ramp_up_end, rate_low, rate_high, rng, fps)
    flickers_dn = _gen_flickers(t_uv_hold_end, t_ramp_dn_end, rate_high, rate_low, rng, fps)
    in_up = _event_lookup(flickers_up)
    in_dn = _event_lookup(flickers_dn)

    bg_vis = np.array(bg_visible, dtype=np.float32)
    bg_uv_a = np.array(bg_uv, dtype=np.float32)

    def composite(layer: np.ndarray, bg: np.ndarray) -> np.ndarray:
        if mask is None:
            return layer
        h, w = layer.shape[:2]
        out = np.broadcast_to(bg.astype(np.float32), (h, w, 3)).copy()
        m = mask[:, :, None]
        return np.clip(layer.astype(np.float32) * m + out * (1.0 - m), 0, 255).astype(np.uint8)

    canvas_vis = composite(visible, bg_vis)
    canvas_uv = composite(uv, bg_uv_a)

    canvas_vis = fit_to_width(canvas_vis, width)
    canvas_uv = fit_to_width(canvas_uv, width)

    with VideoBuilder(width, height, fps=fps).open(Path(output)) as vb:
        for i in range(n):
            t = i / fps
            if t < t_ramp_up_end:
                u = 1.0 if in_up(t) else 0.0
            elif t < t_uv_hold_end:
                u = 1.0
            elif t < t_ramp_dn_end:
                u = 1.0 if in_dn(t) else 0.0
            else:
                u = 0.0
            if u >= 1.0:
                layer = canvas_uv
            elif u <= 0.0:
                layer = canvas_vis
            else:
                layer = cv2.addWeighted(canvas_uv, u, canvas_vis, 1.0 - u, 0.0)
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            Compositor.center_paste(frame, layer, 1.0)
            vb.add_frame(frame)
        return vb.finalize()


# ---------------------------------------------------------------------------
# Ken Burns pan/zoom over a still (from coyle_crunk_reel.py viewport logic)
# ---------------------------------------------------------------------------

def pan_zoom_reel(
    image: np.ndarray,
    output: Path | str,
    waypoints: list[tuple[float, float, float, float]],
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
) -> Path:
    """Render Ken Burns animation through `waypoints`.

    Each waypoint is (cx, cy, vp_w, duration_to_here) in source-image pixels.
    The first waypoint's duration_to_here is the initial hold (use 0 for none).
    Viewport aspect ratio = height/width; eased with smoothstep between waypoints.
    """
    sh, sw = image.shape[:2]
    aspect = height / width

    # Build keyframe timeline.
    times = []
    cum = 0.0
    for cx, cy, vp_w, dur in waypoints:
        cum += dur
        times.append((cum, cx, cy, vp_w))
    total = times[-1][0]
    n = int(round(total * fps))

    def interp_at(t: float) -> tuple[float, float, float]:
        for i in range(1, len(times)):
            t1, cx1, cy1, vw1 = times[i]
            if t <= t1:
                t0, cx0, cy0, vw0 = times[i - 1]
                u = smoothstep((t - t0) / max(t1 - t0, 1e-6))
                # log-linear interp for vp_w (natural for zoom)
                vp_w = vw0 * (vw1 / vw0) ** float(u)
                return cx0 + (cx1 - cx0) * float(u), cy0 + (cy1 - cy0) * float(u), vp_w
        _, cx, cy, vp = times[-1]
        return cx, cy, vp

    def render_viewport(cx: float, cy: float, vp_w: float) -> np.ndarray:
        vp_h = vp_w * aspect
        x1 = cx - vp_w / 2.0
        y1 = cy - vp_h / 2.0
        x2 = x1 + vp_w
        y2 = y1 + vp_h
        out = np.zeros((height, width, 3), dtype=np.uint8)
        ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        ix2, iy2 = min(sw, int(np.ceil(x2))), min(sh, int(np.ceil(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            return out
        crop = image[iy1:iy2, ix1:ix2]
        scale = width / vp_w
        ox1 = int(round((ix1 - x1) * scale))
        oy1 = int(round((iy1 - y1) * scale))
        ox2 = int(round((ix2 - x1) * scale))
        oy2 = int(round((iy2 - y1) * scale))
        tw, th = ox2 - ox1, oy2 - oy1
        if tw <= 0 or th <= 0:
            return out
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4
        resized = cv2.resize(crop, (tw, th), interpolation=interp)
        cx1, cy1 = max(0, ox1), max(0, oy1)
        cx2, cy2 = min(width, ox2), min(height, oy2)
        if cx2 <= cx1 or cy2 <= cy1:
            return out
        sx1, sy1 = cx1 - ox1, cy1 - oy1
        sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)
        out[cy1:cy2, cx1:cx2] = resized[sy1:sy2, sx1:sx2]
        return out

    with VideoBuilder(width, height, fps=fps).open(Path(output)) as vb:
        for i in range(n):
            t = i / fps
            cx, cy, vp_w = interp_at(t)
            vb.add_frame(render_viewport(cx, cy, vp_w))
        return vb.finalize()


# ---------------------------------------------------------------------------
# Comparison grid: side-by-side panels with labels
# ---------------------------------------------------------------------------

def comparison_grid_reel(
    images: list[np.ndarray],
    output: Path | str,
    labels: list[str] | None = None,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    duration: float = 5.0,
    layout: str = "auto",   # "auto", "1x2", "2x2", "1xN"
    bg: tuple[int, int, int] = (0, 0, 0),
    label_height: int = 80,
) -> Path:
    """Render a static side-by-side comparison as a short reel (mp4).

    For dynamic comparisons (sweeping reveal), use the wipe primitive in core.Compositor.
    """
    n_imgs = len(images)
    if n_imgs == 0:
        raise ValueError("need at least 1 image")
    if layout == "auto":
        if n_imgs == 1:
            layout = "1xN"
        elif n_imgs == 2:
            layout = "1x2"
        elif n_imgs <= 4:
            layout = "2x2"
        else:
            layout = "1xN"

    if layout == "1x2":
        rows, cols = 1, 2
    elif layout == "2x2":
        rows, cols = 2, 2
    else:
        rows, cols = 1, n_imgs

    cell_w = width // cols
    cell_h = (height - label_height * rows) // rows

    canvas = np.full((height, width, 3), bg, dtype=np.uint8)
    for idx, img in enumerate(images[: rows * cols]):
        r, c = divmod(idx, cols)
        y0 = r * (cell_h + label_height) + label_height
        x0 = c * cell_w
        # Fit-by-bbox preserving aspect.
        ih, iw = img.shape[:2]
        scale = min(cell_w / iw, cell_h / ih)
        nw, nh = int(iw * scale), int(ih * scale)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = x0 + (cell_w - nw) // 2
        oy = y0 + (cell_h - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = resized
        if labels and idx < len(labels):
            cv2.putText(
                canvas, labels[idx], (x0 + 20, y0 - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (240, 240, 240), 2, cv2.LINE_AA,
            )

    n_frames = int(round(duration * fps))
    with VideoBuilder(width, height, fps=fps).open(Path(output)) as vb:
        for _ in range(n_frames):
            vb.add_frame(canvas)
        return vb.finalize()


# Convenience: paths in / path out (matches legacy script signatures)
def dissolve_reel_from_paths(a_path: Path | str, b_path: Path | str, output: Path | str, **kw) -> Path:
    a = load_rgba(a_path)
    b = load_rgb(b_path)
    return dissolve_reel(a, b, output, **kw)


def uv_visible_reel_from_paths(
    visible_path: Path | str,
    uv_path: Path | str,
    output: Path | str,
    mask_path: Path | str | None = None,
    **kw,
) -> Path:
    vis = load_rgb(visible_path)
    uv = load_rgb(uv_path)
    mask = None
    if mask_path is not None:
        mask_arr = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_arr is None:
            raise FileNotFoundError(mask_path)
        mask = mask_arr.astype(np.float32) / 255.0
    return uv_visible_reel(vis, uv, output, mask=mask, **kw)
