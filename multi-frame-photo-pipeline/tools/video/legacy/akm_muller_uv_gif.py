#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""AKM-Muller skull pendant under UV — looping 1080×1080 GIF for Instagram.

Timeline (6 s, loops seamlessly):
  0.0 – 2.0  flicker rate ramps up (low → high)
  2.0 – 3.0  hold UV
  3.0 – 5.0  flicker rate ramps down (high → low)
  5.0 – 6.0  hold regular

Background is pure black when the regular image shows and a dim
blacklight-on-black-wall violet when the UV image shows. The skull
silhouette is masked with a soft, distance-transform feather so the
controlled bg replaces the original lighting gradient.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
REG_PATH = Path.home() / "GLASS" / "picks" / "akm-muller.tif"
UV_PATH = Path.home() / "GLASS" / "picks" / "akm-muller-uv.tif"
MASK_PATH = PROJECT_DIR / "akm-muller-mask.png"
OUTPUT = PROJECT_DIR / "akm-muller-uv.gif"

FPS = 25                # GIF delays are in centiseconds; 25 → 4cs/frame
FRAME_SIZE = 1080       # Instagram post: 1:1 square

# Source-image pendant geometry (measured)
SKULL_CX, SKULL_CY = 1481.0, 1824.0
SKULL_W, SKULL_H = 1824.0, 2232.0
# Square viewport: pendant fills ~85% of the frame height
VP_SIZE = SKULL_H / 0.85

# Backgrounds (BGR)
BG_BLACK = np.array([0, 0, 0], dtype=np.float32)
BG_PURPLE = np.array([78, 14, 44], dtype=np.float32)   # ≈ RGB(44, 14, 78)

# Phase durations (s)
T_RAMP_UP_END   = 2.0
T_UV_HOLD_END   = 3.0
T_RAMP_DOWN_END = 5.0
T_REG_HOLD_END  = 6.0
TOTAL_D = T_REG_HOLD_END
TOTAL_FRAMES = int(round(TOTAL_D * FPS))

# Flicker rate range (events / second)
RATE_LOW  = 0.6
RATE_HIGH = 32.0
GAP_FRAC  = 0.55     # share of each cycle off (regular)


def load_bgr(path: Path) -> np.ndarray:
    pil = Image.open(path).convert("RGB")
    return np.ascontiguousarray(np.array(pil)[:, :, ::-1])


def gen_flickers(t_start: float, t_end: float, rate0: float, rate1: float,
                 rng: np.random.Generator) -> list[tuple[float, float]]:
    """Random (on, off) intervals. Rate ramps log-linearly rate0 → rate1
    across [t_start, t_end). Inter-event gaps and on-durations are sampled
    from exponentials scaled by the instantaneous cycle length."""
    events: list[tuple[float, float]] = []
    span = t_end - t_start
    log_ratio = float(np.log(rate1 / rate0))
    min_frame = 1.0 / FPS
    t = t_start
    while t < t_end:
        p = (t - t_start) / span
        rate = rate0 * float(np.exp(p * log_ratio))
        cycle = 1.0 / rate
        mean_gap = max(min_frame * 0.5, cycle * GAP_FRAC)
        gap = rng.exponential(mean_gap)
        t += gap
        if t >= t_end:
            break
        mean_dur = max(min_frame * 0.5, cycle * (1.0 - GAP_FRAC))
        dur = max(min_frame, rng.exponential(mean_dur))
        end = min(t + dur, t_end)
        events.append((t, end))
        t = end
    return events


def make_event_lookup(events: list[tuple[float, float]]):
    starts = [s for s, _ in events]
    ends = [e for _, e in events]

    def in_flicker(t: float) -> bool:
        i = bisect_right(starts, t) - 1
        return 0 <= i < len(events) and ends[i] > t

    return in_flicker


def make_canvas(layer: np.ndarray, mask: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Composite the source `layer` onto a flat `bg` colour using `mask`."""
    h, w = layer.shape[:2]
    out = np.broadcast_to(bg.astype(np.float32), (h, w, 3)).copy()
    m = mask[:, :, None]
    out = layer.astype(np.float32) * m + out * (1.0 - m)
    return np.clip(out, 0, 255).astype(np.uint8)


def crop_to_square(canvas: np.ndarray, cx: float, cy: float, vp: float) -> np.ndarray:
    """Centre a `vp×vp` window at (cx, cy), resize to FRAME_SIZE×FRAME_SIZE."""
    sh, sw = canvas.shape[:2]
    x1 = cx - vp / 2.0
    y1 = cy - vp / 2.0
    x2 = x1 + vp
    y2 = y1 + vp

    out = np.zeros((FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)
    ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    ix2, iy2 = min(sw, int(np.ceil(x2))), min(sh, int(np.ceil(y2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return out

    crop = canvas[iy1:iy2, ix1:ix2]
    scale = FRAME_SIZE / vp
    ox1 = int(round((ix1 - x1) * scale))
    oy1 = int(round((iy1 - y1) * scale))
    ox2 = int(round((ix2 - x1) * scale))
    oy2 = int(round((iy2 - y1) * scale))
    tw, th = ox2 - ox1, oy2 - oy1
    if tw <= 0 or th <= 0:
        return out
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    crop_r = cv2.resize(crop, (tw, th), interpolation=interp)
    cx1 = max(0, ox1); cy1 = max(0, oy1)
    cx2 = min(FRAME_SIZE, ox2); cy2 = min(FRAME_SIZE, oy2)
    if cx2 <= cx1 or cy2 <= cy1:
        return out
    sx1, sy1 = cx1 - ox1, cy1 - oy1
    sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)
    out[cy1:cy2, cx1:cx2] = crop_r[sy1:sy2, sx1:sx2]
    return out


def main() -> int:
    for p in (REG_PATH, UV_PATH, MASK_PATH):
        if not p.exists():
            print(f"missing: {p}", file=sys.stderr)
            return 1
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH", file=sys.stderr)
        return 1

    print("loading source images…")
    reg = load_bgr(REG_PATH)
    uv = load_bgr(UV_PATH)
    mask = (np.array(Image.open(MASK_PATH).convert("L"))).astype(np.float32) / 255.0
    if reg.shape[:2] != mask.shape or uv.shape[:2] != mask.shape:
        print("source/mask shape mismatch", file=sys.stderr)
        return 1
    print(f"source = {reg.shape[1]}×{reg.shape[0]}, viewport = {VP_SIZE:.0f}px²")

    print("compositing reference canvases…")
    canvas_reg = make_canvas(reg, mask, BG_BLACK)
    canvas_uv  = make_canvas(uv,  mask, BG_PURPLE)

    rng = np.random.default_rng(11)
    flickers_up = gen_flickers(0.0, T_RAMP_UP_END, RATE_LOW, RATE_HIGH, rng)
    flickers_dn = gen_flickers(T_UV_HOLD_END, T_RAMP_DOWN_END, RATE_HIGH, RATE_LOW, rng)
    in_up = make_event_lookup(flickers_up)
    in_dn = make_event_lookup(flickers_dn)
    print(f"ramp-up flickers: {len(flickers_up)}    ramp-down flickers: {len(flickers_dn)}")
    print(f"rendering {TOTAL_FRAMES} frames @ {FPS}fps ({TOTAL_D:.1f}s)")

    with tempfile.TemporaryDirectory(prefix="akm-frames-", dir="/tmp/claude") as tmpdir:
        tmp = Path(tmpdir)
        for i in range(TOTAL_FRAMES):
            t = i / FPS
            if t < T_RAMP_UP_END:
                u = 1.0 if in_up(t) else 0.0
            elif t < T_UV_HOLD_END:
                u = 1.0
            elif t < T_RAMP_DOWN_END:
                u = 1.0 if in_dn(t) else 0.0
            else:
                u = 0.0

            if u >= 1.0:
                canvas = canvas_uv
            elif u <= 0.0:
                canvas = canvas_reg
            else:
                canvas = cv2.addWeighted(canvas_uv, u, canvas_reg, 1.0 - u, 0.0)

            frame = crop_to_square(canvas, SKULL_CX, SKULL_CY, VP_SIZE)
            cv2.imwrite(str(tmp / f"f{i:04d}.png"), frame)
            if i % 25 == 0:
                print(f"  frame {i:>3}/{TOTAL_FRAMES}  t={t:4.2f}s  u={u:.2f}")

        print("encoding GIF (two-pass palette)…")
        palette = tmp / "palette.png"
        # 1) Build optimal 256-colour palette from the frames
        rc1 = subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(FPS),
             "-i", str(tmp / "f%04d.png"),
             "-vf", "palettegen=stats_mode=full:max_colors=256",
             str(palette)],
            stderr=subprocess.DEVNULL,
        ).returncode
        if rc1:
            print("palettegen failed", file=sys.stderr)
            return rc1
        # 2) Apply palette with dithering, set loop=0 (infinite)
        rc2 = subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(FPS),
             "-i", str(tmp / "f%04d.png"),
             "-i", str(palette),
             "-filter_complex", "paletteuse=dither=sierra2_4a",
             "-loop", "0",
             str(OUTPUT)],
            stderr=subprocess.DEVNULL,
        ).returncode
        if rc2:
            print("paletteuse failed", file=sys.stderr)
            return rc2

    sz = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"wrote {OUTPUT}  ({sz:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
