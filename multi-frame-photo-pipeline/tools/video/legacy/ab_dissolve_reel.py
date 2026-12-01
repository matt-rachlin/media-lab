#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Reel: yellow → a.png on yellow → bg fade to black → a.png dissolves
revealing b.png → b.png dissolves to black."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

A_PATH = Path.home() / "Pictures" / "a.png"
B_PATH = Path.home() / "Pictures" / "b.png"
OUTPUT = Path(__file__).resolve().parent / "ab-dissolve-reel.mp4"

FPS = 30
VIDEO_W, VIDEO_H = 1080, 1920          # IG Reel, 9:16

# Timeline (two dissolves overlap):
#   0–2 s   hold yellow
#   2–4 s   dissolve to a.png on black bg     (yellow→black + a fades in)
#   3–5 s   dissolve a → b                    (starts halfway through above)
#   5–7 s   hold b on black
#   7–9 s   b dissolves to black
T_YEL_END    = 2.0   # yellow hold ends
T_D1_START   = 2.0   # yellow -> a-on-black starts
T_D1_END     = 4.0   # yellow -> a-on-black ends
T_D2_START   = 3.0   # a -> b starts (halfway through D1)
T_D2_END     = 5.0   # a -> b ends
T_B_HOLD_END = 7.0   # b on black hold ends
T_B_OUT_END  = 9.0   # b dissolves to black ends
TOTAL_D = T_B_OUT_END
TOTAL_FRAMES = int(round(TOTAL_D * FPS))


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def lerp_color(c0: np.ndarray, c1: np.ndarray, u: float) -> np.ndarray:
    return (c0.astype(np.float32) * (1 - u) + c1.astype(np.float32) * u)


def load_bgr(path: Path) -> np.ndarray:
    pil = Image.open(path).convert("RGB")
    return np.array(pil)[:, :, ::-1].copy()  # to BGR


def load_bgra(path: Path) -> np.ndarray:
    """Load image preserving alpha. Returns (H,W,4) BGRA uint8."""
    pil = Image.open(path).convert("RGBA")
    rgba = np.array(pil)
    return np.dstack([rgba[:, :, 2], rgba[:, :, 1], rgba[:, :, 0], rgba[:, :, 3]]).copy()


def fit_to_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    new_h = int(round(h * width / w))
    return cv2.resize(img, (width, new_h), interpolation=cv2.INTER_AREA)


def sample_yellow_from_alpha(bgra: np.ndarray) -> np.ndarray:
    """Average BGR of the transparent (background) pixels — that's the yellow
    field that lives behind the cutout."""
    flat = bgra.reshape(-1, 4)
    bg = flat[flat[:, 3] < 8]               # near-zero alpha = original background
    if len(bg) < 1000:                      # fallback if mask is unreliable
        bg = flat
    return bg[:, :3].mean(axis=0)


def sample_black(img_bgr: np.ndarray) -> np.ndarray:
    """Average colour of b.png's bottom-left corner."""
    h, w = img_bgr.shape[:2]
    patch = img_bgr[int(h * 0.85):h - 20, 20:int(w * 0.15)]
    return patch.reshape(-1, 3).mean(axis=0)


def center_paste(canvas: np.ndarray, layer: np.ndarray, alpha: float) -> np.ndarray:
    """Blend `layer` centred onto `canvas` at given alpha (0..1).

    `layer` may be BGR (H,W,3) or BGRA (H,W,4). For BGRA, the per-pixel alpha
    is multiplied by the global `alpha` so transparent regions stay transparent
    no matter how the global dissolve progresses."""
    if alpha <= 0.0:
        return canvas
    H, W = canvas.shape[:2]
    h, w = layer.shape[:2]
    y0 = (H - h) // 2
    x0 = (W - w) // 2
    y1, x1 = y0 + h, x0 + w
    cy0, cx0 = max(0, y0), max(0, x0)
    cy1, cx1 = min(H, y1), min(W, x1)
    sy0, sx0 = cy0 - y0, cx0 - x0
    sy1, sx1 = sy0 + (cy1 - cy0), sx0 + (cx1 - cx0)
    region = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    src = layer[sy0:sy1, sx0:sx1]

    if src.shape[2] == 4:
        bgr = src[:, :, :3].astype(np.float32)
        a = (src[:, :, 3:4].astype(np.float32) / 255.0) * alpha
    else:
        bgr = src.astype(np.float32)
        a = np.full((src.shape[0], src.shape[1], 1), alpha, dtype=np.float32)

    blended = region * (1.0 - a) + bgr * a
    canvas[cy0:cy1, cx0:cx1] = np.clip(blended, 0, 255).astype(np.uint8)
    return canvas


def main() -> int:
    for p in (A_PATH, B_PATH):
        if not p.exists():
            print(f"missing: {p}", file=sys.stderr)
            return 1

    a_full = load_bgra(A_PATH)           # keep alpha — a.png is a cutout
    b_full = load_bgr(B_PATH)

    yellow_bgr = sample_yellow_from_alpha(a_full).astype(np.float32)
    black_bgr = sample_black(b_full).astype(np.float32)
    print(f"yellow (BGR) = {yellow_bgr.round(1)}, black (BGR) = {black_bgr.round(1)}")

    a_layer = fit_to_width(a_full, VIDEO_W)
    b_layer = fit_to_width(b_full, VIDEO_W)
    print(f"a fitted to {a_layer.shape[1]}x{a_layer.shape[0]}, "
          f"b fitted to {b_layer.shape[1]}x{b_layer.shape[0]}")
    print(f"rendering {TOTAL_FRAMES} frames at {FPS}fps ({TOTAL_D:.1f}s)")

    # Pre-build the two solid backgrounds; reuse via interpolation
    yellow_bg = np.broadcast_to(yellow_bgr, (VIDEO_H, VIDEO_W, 3)).astype(np.uint8).copy()
    black_bg = np.broadcast_to(black_bgr, (VIDEO_H, VIDEO_W, 3)).astype(np.uint8).copy()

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
        write = lambda f: proc.stdin.write(f.tobytes())  # noqa: E731
        finalize = lambda: (proc.stdin.close(), proc.wait())  # noqa: E731
    else:
        vw = cv2.VideoWriter(
            str(OUTPUT),
            cv2.VideoWriter_fourcc(*"mp4v"),
            FPS,
            (VIDEO_W, VIDEO_H),
        )
        write = vw.write
        finalize = lambda: (vw.release(), 0)  # noqa: E731

    for i in range(TOTAL_FRAMES):
        t = i / FPS

        # D1: yellow -> a-on-black (drives both background and a fade-in)
        d1 = smoothstep((t - T_D1_START) / (T_D1_END - T_D1_START))
        # D2: a -> b (overlaps the second half of D1)
        d2 = smoothstep((t - T_D2_START) / (T_D2_END - T_D2_START))

        bg_u = d1                                        # 0 -> 1 during 2..4s
        a_in = d1                                        # a fades in 2..4s
        a_out = 1.0 - d2                                 # a fades out 3..5s
        a_alpha = a_in * a_out                           # combined
        b_alpha = d2

        if t >= T_B_HOLD_END:                             # b dissolves to black
            b_alpha = 1.0 - smoothstep((t - T_B_HOLD_END) / (T_B_OUT_END - T_B_HOLD_END))
            a_alpha = 0.0

        if bg_u == 0.0:
            frame = yellow_bg.copy()
        elif bg_u == 1.0:
            frame = black_bg.copy()
        else:
            colour = lerp_color(yellow_bgr, black_bgr, bg_u)
            frame = np.broadcast_to(colour, (VIDEO_H, VIDEO_W, 3)).astype(np.uint8).copy()

        if b_alpha > 0.0:
            center_paste(frame, b_layer, b_alpha)
        if a_alpha > 0.0:
            center_paste(frame, a_layer, a_alpha)

        write(frame)

    rc = finalize()
    rc = rc[1] if isinstance(rc, tuple) else rc
    if rc:
        print(f"encoder exited {rc}", file=sys.stderr)
        return rc

    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
