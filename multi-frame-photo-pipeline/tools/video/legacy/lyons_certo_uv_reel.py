#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Lyons-Certo lime pendant under UV — Instagram Reel.

Opens zoomed into the white pith hub at the centre of the lime slice.
Slowly zooms out while randomly flickering between the normal-light photo
and the UV-light photo; flickers begin slow & sparse, accelerating until
they look continuous as the zoom ends. After a 1 s rapid-flicker hold the
flicker locks on the UV image for 1.5 s, dissolves to the normal image,
holds 3 s, and fades to black.

The pendant is composited onto a controlled background: black during the
normal-light state, a dim blacklight-violet during the UV state."""

from __future__ import annotations

import shutil
import subprocess
import sys
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REG_PATH = Path.home() / "GLASS" / "picks" / "lyons-certo.tif"
UV_PATH = Path.home() / "GLASS" / "picks" / "lyons-certo-uv.tif"
OUTPUT = Path(__file__).resolve().parent / "lyons-certo-uv.mp4"

FPS = 30
VIDEO_W, VIDEO_H = 1080, 1920
ASPECT = VIDEO_H / VIDEO_W   # 16/9

# Pendant geometry in source-image pixels (measured from the input).
HUB_CX, HUB_CY = 1574.0, 1984.0      # centroid of the white pith hub
PENDANT_R = 740.0                    # outer rim radius of the pendant
INNER_R = 85.0                       # inscribed white-hub radius

VP_W_START = 90.0                                  # vp height = 160, fits inside r=85 white disc
VP_W_END = (2.0 * PENDANT_R) / 0.92                # pendant ~= 92% of video width at the end

# Backgrounds (BGR). The UV bg is a dim violet — what a black wall would look
# like under a real blacklight: barely there, slightly cool-purple.
BG_BLACK = np.array([0, 0, 0], dtype=np.float32)
BG_PURPLE = np.array([78, 14, 44], dtype=np.float32)   # BGR ⇄ RGB(44, 14, 78)

# Timeline (cumulative seconds)
T_ZOOM_END       = 10.0   # zoom complete, flicker still going
T_RAPID_HOLD_END = 11.0   # 1 s of rapid flicker on the held frame
T_UV_HOLD_END    = 12.5   # 1.5 s lock on UV image
T_DISSOLVE_END   = 13.5   # 1.0 s UV→regular dissolve
T_REG_HOLD_END   = 16.5   # 3.0 s hold on regular
T_FADE_END       = 18.0   # 1.5 s fade to black

TOTAL_D = T_FADE_END
TOTAL_FRAMES = int(round(TOTAL_D * FPS))

FLICKER_END = T_RAPID_HOLD_END       # flicker events occur in [0, FLICKER_END)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def load_bgr(path: Path) -> np.ndarray:
    pil = Image.open(path).convert("RGB")
    return np.ascontiguousarray(np.array(pil)[:, :, ::-1])


def build_pendant_mask(h: int, w: int, cx: float, cy: float, r: float) -> np.ndarray:
    """Soft circular mask: 1 inside pendant, 0 outside, with a small feather."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    feather = 4.0
    return np.clip((r - dist) / feather, 0.0, 1.0).astype(np.float32)


def gen_flickers(t_total: float, rng: np.random.Generator) -> list[tuple[float, float]]:
    """Random (on, off) intervals during which the UV image is shown.

    The instantaneous event rate ramps log-linearly from RATE_START events/s
    at t=0 to RATE_END events/s at t=t_total. Each gap and each on-duration
    is sampled from an exponential distribution scaled by that rate, so the
    early phase has occasional sparse flashes and the end becomes a near-
    continuous strobe (well above flicker-fusion). The exponential
    distribution still gives clusters of fast flickers in the slow phase
    and the odd longer pause in the fast phase."""
    RATE_START = 0.5    # events / second at t=0
    RATE_END   = 32.0   # events / second at t=t_total
    GAP_FRAC   = 0.6    # share of each cycle spent off (regular image)
    DUR_FRAC   = 1.0 - GAP_FRAC

    events: list[tuple[float, float]] = []
    t = 0.0
    min_frame = 1.0 / FPS
    log_ratio = np.log(RATE_END / RATE_START)
    while t < t_total:
        p = min(1.0, t / t_total)
        rate = RATE_START * np.exp(p * log_ratio)   # log-linear ramp
        cycle = 1.0 / rate
        mean_gap = max(min_frame * 0.5, cycle * GAP_FRAC)
        gap = rng.exponential(mean_gap)
        t += gap
        if t >= t_total:
            break
        mean_dur = max(min_frame * 0.5, cycle * DUR_FRAC)
        dur = max(min_frame, rng.exponential(mean_dur))
        end = min(t + dur, t_total)
        events.append((t, end))
        t = end
    return events


def make_event_lookup(events: list[tuple[float, float]]):
    """Return a function(t) → bool that's True when t is inside an event."""
    starts = [s for s, _ in events]
    ends = [e for _, e in events]

    def in_flicker(t: float) -> bool:
        i = bisect_right(starts, t) - 1
        return 0 <= i < len(events) and ends[i] > t

    return in_flicker


def viewport_at(t: float) -> tuple[float, float, float]:
    """Camera (cx, cy, vp_width) at time t — only zoom varies."""
    if t >= T_ZOOM_END:
        return HUB_CX, HUB_CY, VP_W_END
    p = t / T_ZOOM_END
    eased = smoothstep(p)
    # Geometric (log-linear) zoom feels natural for a wide zoom range.
    vp_w = VP_W_START * (VP_W_END / VP_W_START) ** eased
    return HUB_CX, HUB_CY, vp_w


def render_layer(
    layer: np.ndarray,
    mask: np.ndarray,
    bg: np.ndarray,
    cx: float,
    cy: float,
    vp_w: float,
) -> np.ndarray:
    """Crop a 9:16 viewport, scale to 1080×1920, composite on `bg`."""
    sh, sw = layer.shape[:2]
    vp_h = vp_w * ASPECT
    x1 = cx - vp_w / 2.0
    y1 = cy - vp_h / 2.0
    x2 = x1 + vp_w
    y2 = y1 + vp_h

    out = np.empty((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
    out[:] = bg.astype(np.uint8)

    ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    ix2, iy2 = min(sw, int(np.ceil(x2))), min(sh, int(np.ceil(y2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return out

    img_crop = layer[iy1:iy2, ix1:ix2]
    mask_crop = mask[iy1:iy2, ix1:ix2]
    scale = VIDEO_W / vp_w
    ox1 = int(round((ix1 - x1) * scale))
    oy1 = int(round((iy1 - y1) * scale))
    ox2 = int(round((ix2 - x1) * scale))
    oy2 = int(round((iy2 - y1) * scale))
    tw, th = ox2 - ox1, oy2 - oy1
    if tw <= 0 or th <= 0:
        return out
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    img_r = cv2.resize(img_crop, (tw, th), interpolation=interp)
    mask_r = cv2.resize(mask_crop, (tw, th), interpolation=interp)

    cx1 = max(0, ox1); cy1 = max(0, oy1)
    cx2 = min(VIDEO_W, ox2); cy2 = min(VIDEO_H, oy2)
    if cx2 <= cx1 or cy2 <= cy1:
        return out
    sx1, sy1 = cx1 - ox1, cy1 - oy1
    sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)
    region = out[cy1:cy2, cx1:cx2].astype(np.float32)
    layer_px = img_r[sy1:sy2, sx1:sx2].astype(np.float32)
    m = mask_r[sy1:sy2, sx1:sx2][:, :, None]
    blended = layer_px * m + region * (1.0 - m)
    out[cy1:cy2, cx1:cx2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def main() -> int:
    for p in (REG_PATH, UV_PATH):
        if not p.exists():
            print(f"missing: {p}", file=sys.stderr)
            return 1
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH", file=sys.stderr)
        return 1

    print("loading source images…")
    reg = load_bgr(REG_PATH)
    uv = load_bgr(UV_PATH)
    if reg.shape != uv.shape:
        print(f"shape mismatch: {reg.shape} vs {uv.shape}", file=sys.stderr)
        return 1
    h, w = reg.shape[:2]
    print(f"source = {w}×{h}")

    print("building pendant mask…")
    mask = build_pendant_mask(h, w, HUB_CX, HUB_CY, PENDANT_R)

    rng = np.random.default_rng(2026)
    events = gen_flickers(FLICKER_END, rng)
    in_flicker = make_event_lookup(events)
    print(f"generated {len(events)} flicker events in [0, {FLICKER_END}s)")

    print(f"rendering {TOTAL_FRAMES} frames ({TOTAL_D:.1f}s @ {FPS}fps)")
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{VIDEO_W}x{VIDEO_H}",
        "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "medium", "-crf", "18",
        "-movflags", "+faststart",
        str(OUTPUT),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    for i in range(TOTAL_FRAMES):
        t = i / FPS
        cx, cy, vp_w = viewport_at(t)

        # u ∈ [0,1]: 0 = regular image / black bg, 1 = UV image / violet bg.
        if t < FLICKER_END:
            u = 1.0 if in_flicker(t) else 0.0
        elif t < T_UV_HOLD_END:
            u = 1.0
        elif t < T_DISSOLVE_END:
            u = 1.0 - smoothstep((t - T_UV_HOLD_END) / (T_DISSOLVE_END - T_UV_HOLD_END))
        else:
            u = 0.0

        if u >= 1.0:
            layer = uv
            bg = BG_PURPLE
        elif u <= 0.0:
            layer = reg
            bg = BG_BLACK
        else:
            layer = cv2.addWeighted(uv, u, reg, 1.0 - u, 0.0)
            bg = BG_BLACK * (1.0 - u) + BG_PURPLE * u

        frame = render_layer(layer, mask, bg, cx, cy, vp_w)

        if t >= T_REG_HOLD_END:
            f = min(1.0, (t - T_REG_HOLD_END) / (T_FADE_END - T_REG_HOLD_END))
            frame = (frame.astype(np.float32) * (1.0 - f)).astype(np.uint8)

        proc.stdin.write(frame.tobytes())
        if i % 60 == 0:
            print(f"  frame {i:>4}/{TOTAL_FRAMES}  t={t:5.2f}s  u={u:.2f}  vp_w={vp_w:7.1f}")

    proc.stdin.close()
    rc = proc.wait()
    if rc:
        print(f"ffmpeg exited {rc}", file=sys.stderr)
        return rc
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
