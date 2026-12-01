#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Snake game with the AKM-Muller skull as the snake's head — Instagram Reel.

Vertical 1080×1920. A skull-headed snake glides around a grid eating
apples; the head rotates to face the direction of travel and the body
chains out behind. A short chomp tone fires on each apple."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
SKULL_PATH = Path.home() / "GLASS" / "picks" / "transparent" / "akm-muller.png"
OUTPUT = PROJECT_DIR / "snake-skull.mp4"

W, H = 1080, 1920
FPS = 60
DURATION = 11.0
TOTAL_FRAMES = int(round(DURATION * FPS))

CELL = 60
GW = W // CELL                       # 18 cells wide
SCORE_BAND_H = 240
GRID_OY = SCORE_BAND_H
GH = (H - SCORE_BAND_H) // CELL      # 28 cells tall

HEAD_SIZE = 240                      # rendered skull diameter
BODY_R = 33                          # body circle radius (slight overlap)

# Keep the head's bounding box fully inside the play frame and below the
# score band. With CELL=60 and a 240-px head, that means staying at least
# two cells in from every edge.
SAFE_MIN_X = 2
SAFE_MAX_X = GW - 3                  # inclusive
SAFE_MIN_Y = 2
SAFE_MAX_Y = GH - 3                  # inclusive

TICK_RATE = 9.0                      # cells / second
INIT_LENGTH = 4

# Apple plan — path indices where the snake will eat each apple.
APPLE_INDICES = [9, 21, 34, 47, 60, 73, 86]
# +1 per apple, starting from 703 so the final tally is 710.
SCORE_START = 703

COLOR_FG     = (240, 240, 240)
COLOR_SNAKE  = (90, 220, 110)        # BGR — green
COLOR_OUTLINE = (40, 130, 60)
COLOR_APPLE  = (48, 48, 230)         # BGR — red
COLOR_APPLE_HL = (220, 220, 250)
COLOR_NET    = (60, 60, 60)

SAMPLE_RATE = 44100


def cell_to_px(cx: float, cy: float) -> tuple[float, float]:
    return (cx * CELL + CELL / 2, GRID_OY + cy * CELL + CELL / 2)


def gen_path(start: tuple[int, int], n_steps: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Random non-self-intersecting walk on the grid; biased to stay in a direction."""
    DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    cur = list(start)
    path = [tuple(cur)]
    visited = {tuple(cur)}
    cur_dir = (1, 0)
    straight_run = 0

    for _ in range(n_steps):
        if straight_run < 5 and rng.random() < 0.78:
            choices = [cur_dir]
        else:
            if cur_dir[0] != 0:
                choices = [(0, 1), (0, -1)]
            else:
                choices = [(1, 0), (-1, 0)]
            rng.shuffle(choices)
            choices.append(cur_dir)

        moved = False
        for d in choices:
            nx, ny = cur[0] + d[0], cur[1] + d[1]
            if SAFE_MIN_X <= nx <= SAFE_MAX_X and SAFE_MIN_Y <= ny <= SAFE_MAX_Y and (nx, ny) not in visited:
                straight_run = straight_run + 1 if d == cur_dir else 0
                cur = [nx, ny]
                cur_dir = d
                path.append(tuple(cur))
                visited.add(tuple(cur))
                moved = True
                break

        if not moved:
            # Fallback: any valid step.
            for d in DIRS:
                nx, ny = cur[0] + d[0], cur[1] + d[1]
                if SAFE_MIN_X <= nx <= SAFE_MAX_X and SAFE_MIN_Y <= ny <= SAFE_MAX_Y and (nx, ny) not in visited:
                    straight_run = 0
                    cur = [nx, ny]
                    cur_dir = d
                    path.append(tuple(cur))
                    visited.add(tuple(cur))
                    moved = True
                    break
            if not moved:
                break

    return path


def lerp(a: float, b: float, f: float) -> float:
    return a + (b - a) * f


def pos_at_tick(path: list[tuple[int, int]], t: float) -> tuple[float, float]:
    if t <= 0:
        return (float(path[0][0]), float(path[0][1]))
    i = int(t)
    if i >= len(path) - 1:
        return (float(path[-1][0]), float(path[-1][1]))
    f = t - i
    p1, p2 = path[i], path[i + 1]
    return (lerp(p1[0], p2[0], f), lerp(p1[1], p2[1], f))


def dir_at_tick(path: list[tuple[int, int]], t: float) -> tuple[int, int]:
    i = max(0, min(len(path) - 2, int(t)))
    p1, p2 = path[i], path[i + 1]
    return (p2[0] - p1[0], p2[1] - p1[1])


def rotate_sprite(bgr: np.ndarray, alpha: np.ndarray, angle_deg: float):
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    r_bgr = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    r_alpha = cv2.warpAffine(alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
    return r_bgr, r_alpha


def load_skull(size: int):
    img = Image.open(SKULL_PATH).convert("RGBA")
    img = img.resize((size, size), Image.LANCZOS)
    arr = np.array(img)
    bgr = arr[:, :, [2, 1, 0]].astype(np.float32)
    a = arr[:, :, 3].astype(np.float32) / 255.0
    return bgr, a


def synth_chomp() -> np.ndarray:
    n = int(SAMPLE_RATE * 0.13)
    t = np.arange(n) / SAMPLE_RATE
    freq = 540 + 320 * np.exp(-t * 18)
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    sq = np.sign(np.sin(phase))
    env = np.exp(-t * 14)
    attack = max(1, int(SAMPLE_RATE * 0.003))
    env[:attack] *= np.linspace(0.0, 1.0, attack)
    return (sq * env * 0.75).astype(np.float32)


def draw_body_segment(frame: np.ndarray, cx_px: float, cy_px: float) -> None:
    cv2.circle(frame, (int(cx_px), int(cy_px)), BODY_R, COLOR_SNAKE, -1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (int(cx_px), int(cy_px)), BODY_R, COLOR_OUTLINE, 2, lineType=cv2.LINE_AA)


def draw_apple(frame: np.ndarray, cx_px: float, cy_px: float) -> None:
    r = CELL // 2 - 6
    cv2.circle(frame, (int(cx_px), int(cy_px)), r, COLOR_APPLE, -1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (int(cx_px - r * 0.32), int(cy_px - r * 0.32)),
               max(2, r // 5), COLOR_APPLE_HL, -1, lineType=cv2.LINE_AA)


def composite_sprite(frame: np.ndarray, bgr: np.ndarray, alpha: np.ndarray,
                     cx_px: float, cy_px: float) -> None:
    h, w = bgr.shape[:2]
    x = int(cx_px - w / 2)
    y = int(cy_px - h / 2)
    x1, y1 = max(0, x), max(0, y)
    x2 = min(W, x + w)
    y2 = min(H, y + h)
    if x2 <= x1 or y2 <= y1:
        return
    sx1, sy1 = x1 - x, y1 - y
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)
    sprite = bgr[sy1:sy2, sx1:sx2]
    a = alpha[sy1:sy2, sx1:sx2, None]
    region = frame[y1:y2, x1:x2].astype(np.float32)
    blended = sprite * a + region * (1.0 - a)
    frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)


def render_audio(events: list[float], duration: float) -> np.ndarray:
    total_samples = int(duration * SAMPLE_RATE) + SAMPLE_RATE
    audio = np.zeros(total_samples, dtype=np.float32)
    chomp = synth_chomp()
    for t in events:
        start = int(t * SAMPLE_RATE)
        end = min(start + len(chomp), total_samples)
        audio[start:end] += chomp[: end - start]
    audio = audio[: int((duration + 0.5) * SAMPLE_RATE)]
    audio = np.clip(audio * 0.7, -0.95, 0.95)
    return (audio * 32767).astype(np.int16)


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())


def main() -> int:
    if not SKULL_PATH.exists():
        print(f"missing skull image: {SKULL_PATH}", file=sys.stderr)
        return 1
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH", file=sys.stderr)
        return 1

    print("generating snake path…")
    rng = np.random.default_rng(9)
    needed = int(DURATION * TICK_RATE) + 5
    path = gen_path((4, 20), needed + 10, rng)
    print(f"  path length: {len(path)} cells (need ≥{needed})")
    if len(path) < needed:
        print("  WARNING: path too short — snake will halt early", file=sys.stderr)

    apple_indices = [i for i in APPLE_INDICES if i < len(path)]
    print(f"  apples at ticks: {apple_indices}")

    print("loading skull sprite…")
    head_bgr, head_alpha = load_skull(HEAD_SIZE)
    # Skull is upright in the source (dome up). Rotate so dome leads.
    head_variants = {
        (0, -1): (head_bgr, head_alpha),
        (1, 0): rotate_sprite(head_bgr, head_alpha, -90),
        (0, 1): rotate_sprite(head_bgr, head_alpha, 180),
        (-1, 0): rotate_sprite(head_bgr, head_alpha, 90),
    }

    chomp_times = [idx / TICK_RATE for idx in apple_indices]
    print(f"  chomp times: {[f'{t:.2f}' for t in chomp_times]}")

    print("rendering audio…")
    audio = render_audio(chomp_times, DURATION)

    with tempfile.TemporaryDirectory(prefix="snake-", dir="/tmp/claude") as tmpdir:
        tmp = Path(tmpdir)
        wav_path = tmp / "audio.wav"
        write_wav(wav_path, audio)

        print(f"rendering {TOTAL_FRAMES} frames @ {FPS}fps ({DURATION:.1f}s)…")
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
            "-r", str(FPS), "-i", "-",
            "-i", str(wav_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "medium", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(OUTPUT),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None

        for fi in range(TOTAL_FRAMES):
            t = fi / FPS
            tick_t = t * TICK_RATE
            tick_int = int(tick_t)

            apples_eaten = sum(1 for idx in apple_indices if idx <= tick_int)
            length = INIT_LENGTH + apples_eaten
            score = SCORE_START + apples_eaten

            visible_apple = None
            for idx, cell in zip(apple_indices, [path[i] for i in apple_indices]):
                if idx > tick_int:
                    visible_apple = cell
                    break

            frame = np.zeros((H, W, 3), dtype=np.uint8)

            # Score band separator
            cv2.line(frame, (0, SCORE_BAND_H - 4), (W, SCORE_BAND_H - 4),
                     COLOR_NET, 2, lineType=cv2.LINE_AA)

            # Score
            txt = str(score)
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(txt, font, 4.5, 14)
            cv2.putText(frame, txt,
                        (W // 2 - tw // 2, SCORE_BAND_H - 50),
                        font, 4.5, COLOR_FG, 14, cv2.LINE_AA)

            # Apple
            if visible_apple is not None:
                ax, ay = cell_to_px(visible_apple[0], visible_apple[1])
                draw_apple(frame, ax, ay)

            # Body — tail-most first so neck draws on top
            for k in range(length - 1, 0, -1):
                seg_t = tick_t - k
                if seg_t < 0:
                    continue
                cx, cy = pos_at_tick(path, seg_t)
                px, py = cell_to_px(cx, cy)
                draw_body_segment(frame, px, py)

            # Head
            cx, cy = pos_at_tick(path, tick_t)
            hx, hy = cell_to_px(cx, cy)
            d = dir_at_tick(path, tick_t)
            sprite_bgr, sprite_alpha = head_variants.get(d, head_variants[(1, 0)])
            composite_sprite(frame, sprite_bgr, sprite_alpha, hx, hy)

            proc.stdin.write(frame.tobytes())
            if fi % 60 == 0:
                print(f"  frame {fi:>4}/{TOTAL_FRAMES}  t={t:5.2f}s  tick={tick_t:5.2f}  score={apples_eaten}  len={length}")

        proc.stdin.close()
        rc = proc.wait()
        if rc:
            print(f"ffmpeg exited {rc}", file=sys.stderr)
            return rc

    sz = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"wrote {OUTPUT}  ({sz:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
