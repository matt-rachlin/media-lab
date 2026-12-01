#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Render an Instagram-Reel video that pans around a square photo."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SOURCE = Path.home() / "Pictures" / "coyle-crunk-slice-.png"
OUTPUT = Path(__file__).resolve().parent / "coyle-crunk-reel.mp4"

FONT_PATH = "/usr/share/fonts/rsms-inter-fonts/Inter-ExtraLight.ttf"
TITLE = "Coyle x Crunklestein"

FPS = 30
VIDEO_W, VIDEO_H = 1080, 1920          # IG Reel, 9:16
ASPECT = VIDEO_H / VIDEO_W             # 16/9

# Phase durations (seconds)
D_TIGHT_HOLD = 1.0   # hold on 500% zoomed bottom-left
D_ZOOM_OUT   = 1.5   # pull back to original starting view
D_BL_BR      = 2.0   # left  -> right along bottom edge
D_BR_TR      = 2.0   # bottom -> top along right edge
D_TR_TL      = 2.0   # right -> left along top edge (zoom-out begins)
D_ARC        = 2.0   # top-left -> centre, arc, zoom-out completes
D_HOLD       = 2.0   # hold full image
D_FADE       = 1.0   # dissolve image to black
D_BLACK      = 0.5   # black hold
D_TEXT_IN    = 1.0   # dissolve title in
D_TEXT_HOLD  = 1.0   # hold title
D_TEXT_OUT   = 1.0   # dissolve title to black

T_TIGHT_END  = D_TIGHT_HOLD
T_ZOOM_END   = T_TIGHT_END + D_ZOOM_OUT
T_BLBR_END   = T_ZOOM_END + D_BL_BR
T_BRTR_END   = T_BLBR_END + D_BR_TR
T_TRTL_END   = T_BRTR_END + D_TR_TL
T_ARC_END    = T_TRTL_END + D_ARC
T_HOLD_END   = T_ARC_END + D_HOLD
T_FADE_END   = T_HOLD_END + D_FADE
T_BLACK_END  = T_FADE_END + D_BLACK
T_TIN_END    = T_BLACK_END + D_TEXT_IN
T_THOLD_END  = T_TIN_END + D_TEXT_HOLD
T_TOUT_END   = T_THOLD_END + D_TEXT_OUT
TOTAL_D      = T_TOUT_END

TOTAL_FRAMES = int(round(TOTAL_D * FPS))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def load_square(path: Path) -> np.ndarray:
    pil = Image.open(path).convert("RGB")
    arr = np.array(pil)[:, :, ::-1]  # to BGR for OpenCV
    h, w = arr.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    return np.ascontiguousarray(arr[y0:y0 + s, x0:x0 + s])


def render_frame(img: np.ndarray, cx: float, cy: float, vp_w: float) -> np.ndarray:
    S = img.shape[0]
    vp_h = vp_w * ASPECT
    x1 = cx - vp_w / 2.0
    y1 = cy - vp_h / 2.0
    x2 = x1 + vp_w
    y2 = y1 + vp_h

    out = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)

    ix1 = max(0, int(np.floor(x1)))
    iy1 = max(0, int(np.floor(y1)))
    ix2 = min(S, int(np.ceil(x2)))
    iy2 = min(S, int(np.ceil(y2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return out

    crop = img[iy1:iy2, ix1:ix2]
    scale = VIDEO_W / vp_w
    ox1 = int(round((ix1 - x1) * scale))
    oy1 = int(round((iy1 - y1) * scale))
    ox2 = int(round((ix2 - x1) * scale))
    oy2 = int(round((iy2 - y1) * scale))

    target_w = ox2 - ox1
    target_h = oy2 - oy1
    if target_w <= 0 or target_h <= 0:
        return out

    # INTER_AREA for downscale, INTER_LANCZOS4 for upscale
    if target_w < (ix2 - ix1):
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_LANCZOS4
    resized = cv2.resize(crop, (target_w, target_h), interpolation=interp)

    cx1 = max(0, ox1)
    cy1 = max(0, oy1)
    cx2 = min(VIDEO_W, ox2)
    cy2 = min(VIDEO_H, oy2)
    if cx2 <= cx1 or cy2 <= cy1:
        return out

    sx1 = cx1 - ox1
    sy1 = cy1 - oy1
    sx2 = sx1 + (cx2 - cx1)
    sy2 = sy1 + (cy2 - cy1)
    out[cy1:cy2, cx1:cx2] = resized[sy1:sy2, sx1:sx2]
    return out


def bl_anchored_state(vp_w: float, S: float) -> tuple[float, float]:
    """Return (cx, cy) for a viewport of given width whose bottom-left corner
    sits at the image's bottom-left corner (anchor for the opening pull-back)."""
    return vp_w / 2.0, S - (vp_w * ASPECT) / 2.0


def camera_at(t: float, S: float) -> tuple[float, float, float]:
    vp_zoom = 0.5 * S                     # original "start" viewport
    vp_tight = 0.1 * S                    # 500% closer (5x more zoom)
    vp_full = S                           # full image width fills video width

    # Bottom-left-anchored states (tight start and original-start)
    tight_cx, tight_cy = bl_anchored_state(vp_tight, S)
    start_cx, start_cy = bl_anchored_state(vp_zoom, S)

    half_w = vp_zoom / 2.0
    half_h = (vp_zoom * ASPECT) / 2.0
    bl = (half_w,      S - half_h)
    br = (S - half_w,  S - half_h)
    tr = (S - half_w,  half_h)
    tl = (half_w,      half_h)
    cn = (S / 2.0,     S / 2.0)

    # 1. Hold tight on the bottom-left
    if t < T_TIGHT_END:
        return tight_cx, tight_cy, vp_tight

    # 2. Pull back from 500% to the original starting view, BL anchored
    if t < T_ZOOM_END:
        u = smoothstep((t - T_TIGHT_END) / D_ZOOM_OUT)
        vp_w = lerp(vp_tight, vp_zoom, u)
        cx, cy = bl_anchored_state(vp_w, S)
        return cx, cy, vp_w

    # 3. BL -> BR
    if t < T_BLBR_END:
        u = smoothstep((t - T_ZOOM_END) / D_BL_BR)
        return lerp(bl[0], br[0], u), lerp(bl[1], br[1], u), vp_zoom

    # 4. BR -> TR
    if t < T_BRTR_END:
        u = smoothstep((t - T_BLBR_END) / D_BR_TR)
        return lerp(br[0], tr[0], u), lerp(br[1], tr[1], u), vp_zoom

    # 5. TR -> TL (zoom-out starts, reaches half by end)
    if t < T_TRTL_END:
        u = smoothstep((t - T_BRTR_END) / D_TR_TL)
        return (
            lerp(tr[0], tl[0], u),
            lerp(tr[1], tl[1], u),
            lerp(vp_zoom, vp_full, u * 0.5),
        )

    # 6. arc TL -> centre, zoom-out completes
    if t < T_ARC_END:
        u = smoothstep((t - T_TRTL_END) / D_ARC)
        ctrl = (0.18 * S, 0.70 * S)
        omu = 1.0 - u
        cx = omu * omu * tl[0] + 2 * omu * u * ctrl[0] + u * u * cn[0]
        cy = omu * omu * tl[1] + 2 * omu * u * ctrl[1] + u * u * cn[1]
        return cx, cy, lerp(vp_zoom, vp_full, 0.5 + 0.5 * u)

    # 7+. hold (fade applied outside)
    return cn[0], cn[1], vp_full


def make_title_layer() -> np.ndarray:
    """Render the title as a (H, W, 4) RGBA layer with white text on transparent.
    Uppercase with wide letter-spacing for a gallery-title feel."""
    layer = Image.new("RGBA", (VIDEO_W, VIDEO_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    text_upper = TITLE.upper()
    chars = list(text_upper)

    # Pick a size that fits the video width with our tracking.
    # We measure with the chosen font and add per-character extra spacing.
    target_width = int(VIDEO_W * 0.78)
    tracking_ratio = 0.35  # extra spacing as a fraction of font size

    size = 10
    while size < 200:
        font = ImageFont.truetype(FONT_PATH, size)
        widths = [draw.textlength(c, font=font) for c in chars]
        tracking = size * tracking_ratio
        total = sum(widths) + tracking * max(0, len(chars) - 1)
        if total > target_width:
            size -= 1
            font = ImageFont.truetype(FONT_PATH, size)
            widths = [draw.textlength(c, font=font) for c in chars]
            tracking = size * tracking_ratio
            total = sum(widths) + tracking * max(0, len(chars) - 1)
            break
        size += 1

    # Vertical centring via the font's ascent/descent metrics
    ascent, descent = font.getmetrics()
    text_h = ascent + descent
    y = (VIDEO_H - text_h) // 2 - int(descent * 0.5)

    x = (VIDEO_W - total) // 2
    for i, c in enumerate(chars):
        draw.text((x, y), c, fill=(255, 255, 255, 255), font=font)
        x += int(widths[i] + tracking)

    rgba = np.array(layer)  # H,W,4 RGBA
    return rgba


def composite_text(black_bgr: np.ndarray, title_rgba: np.ndarray, alpha: float) -> np.ndarray:
    """Alpha-blend the white title (RGBA) over a black BGR frame at given alpha 0..1."""
    if alpha <= 0.0:
        return black_bgr
    a = (title_rgba[:, :, 3].astype(np.float32) / 255.0) * alpha
    a = a[:, :, None]
    # title is white, so RGB plane is just the same intensity everywhere alpha>0
    text_bgr = title_rgba[:, :, [2, 1, 0]].astype(np.float32)
    out = black_bgr.astype(np.float32) * (1.0 - a) + text_bgr * a
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> int:
    if not SOURCE.exists():
        print(f"missing source: {SOURCE}", file=sys.stderr)
        return 1
    if not Path(FONT_PATH).exists():
        print(f"missing font: {FONT_PATH}", file=sys.stderr)
        return 1

    img = load_square(SOURCE)
    S = img.shape[0]
    title_layer = make_title_layer()
    print(f"source cropped to {S}x{S}; rendering {TOTAL_FRAMES} frames at {FPS}fps")

    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{VIDEO_W}x{VIDEO_H}",
            "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "medium",
            "-crf", "18",
            "-movflags", "+faststart",
            str(OUTPUT),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None
        writer_write = lambda f: proc.stdin.write(f.tobytes())  # noqa: E731
        finalize = lambda: (proc.stdin.close(), proc.wait())     # noqa: E731
    else:
        vw = cv2.VideoWriter(
            str(OUTPUT),
            cv2.VideoWriter_fourcc(*"mp4v"),
            FPS,
            (VIDEO_W, VIDEO_H),
        )
        writer_write = vw.write
        finalize = lambda: (vw.release(), 0)  # noqa: E731

    black = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)

    for i in range(TOTAL_FRAMES):
        t = i / FPS

        if t < T_FADE_END:
            cx, cy, vp_w = camera_at(t, S)
            frame = render_frame(img, cx, cy, vp_w)
            if t >= T_HOLD_END:
                f = min(1.0, (t - T_HOLD_END) / D_FADE)
                frame = (frame.astype(np.float32) * (1.0 - f)).astype(np.uint8)
        elif t < T_BLACK_END:
            frame = black
        elif t < T_TIN_END:
            a = (t - T_BLACK_END) / D_TEXT_IN
            frame = composite_text(black, title_layer, smoothstep(a))
        elif t < T_THOLD_END:
            frame = composite_text(black, title_layer, 1.0)
        elif t < T_TOUT_END:
            a = 1.0 - (t - T_THOLD_END) / D_TEXT_OUT
            frame = composite_text(black, title_layer, smoothstep(max(0.0, a)))
        else:
            frame = black

        writer_write(frame)

    rc = finalize()
    rc = rc[1] if isinstance(rc, tuple) else rc
    if rc:
        print(f"encoder exited {rc}", file=sys.stderr)
        return rc

    print(f"wrote {OUTPUT}  ({TOTAL_D:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
