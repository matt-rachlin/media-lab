#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Vertical Pong with the AKM-Muller skull as the ball — Instagram Reel.

Paddles sit at top and bottom of the 1080×1920 frame; they slide
left↔right. Ball bounces off the side walls. Bottom player starts
at 419, top player at 69; the bottom player scores around t ≈ 7 s,
ticking to 420 – 69."""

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
BALL_PATH = Path.home() / "GLASS" / "picks" / "transparent" / "akm-muller.png"
OUTPUT = PROJECT_DIR / "pong-skull.mp4"

W, H = 1080, 1920          # IG Reel portrait
FPS = 60
DURATION = 10.0
TOTAL_FRAMES = int(round(DURATION * FPS))

# Paddles are horizontal bars; they move along x.
PADDLE_W = 230
PADDLE_H = 26
PADDLE_Y_TOP = 110                       # top edge of TOP paddle
PADDLE_Y_BOT = H - 110 - PADDLE_H        # top edge of BOTTOM paddle
TOP_PADDLE_CY = PADDLE_Y_TOP + PADDLE_H / 2
BOT_PADDLE_CY = PADDLE_Y_BOT + PADDLE_H / 2

BALL_SIZE = 210
BALL_RADIUS = BALL_SIZE / 2

PADDLE_SPEED_TOP = 640.0
PADDLE_SPEED_BOT = 660.0
BALL_SPEED_INIT = 920.0
BALL_SPEED_MULT = 1.025
PADDLE_ENGLISH = 0.95     # max angle (rad from vertical) imparted by hitting edge
PADDLE_AIM_WOBBLE = 48.0  # px sin-wobble in paddle aim → keeps hits off-centre

SCORE_BOT_START = 419     # bottom player (winner)
SCORE_BOT_END = 420
SCORE_TOP = 69            # top player (loser)

SAMPLE_RATE = 44100
MISS_AFTER_BOT_HITS = 2   # top paddle deliberately misses after this many bottom hits

COLOR_FG = (240, 240, 240)


def load_ball() -> tuple[np.ndarray, np.ndarray]:
    img = Image.open(BALL_PATH).convert("RGBA")
    img = img.resize((BALL_SIZE, BALL_SIZE), Image.LANCZOS)
    arr = np.array(img)
    bgr = arr[:, :, [2, 1, 0]].astype(np.float32)
    a = arr[:, :, 3].astype(np.float32) / 255.0
    return bgr, a


def synth_bounce(freq: float, duration: float, decay: float = 28.0) -> np.ndarray:
    n = int(SAMPLE_RATE * duration)
    t = np.arange(n) / SAMPLE_RATE
    sq = np.sign(np.sin(2.0 * np.pi * freq * t))
    env = np.exp(-t * decay)
    attack_n = max(1, int(SAMPLE_RATE * 0.003))
    env[:attack_n] *= np.linspace(0.0, 1.0, attack_n)
    return (sq * env).astype(np.float32)


def synth_score() -> np.ndarray:
    n = int(SAMPLE_RATE * 0.55)
    t = np.arange(n) / SAMPLE_RATE
    sq = np.sign(np.sin(2.0 * np.pi * 130.0 * t))
    env = np.exp(-t * 4.0)
    return (sq * env * 0.9).astype(np.float32)


def simulate():
    rng = np.random.default_rng(3)

    bx, by = W / 2.0, H / 2.0
    speed = BALL_SPEED_INIT
    # Serve angle measured from vertical; serve toward TOP paddle first.
    init_angle = rng.uniform(0.30, 0.50) * rng.choice([-1.0, 1.0])
    bvx = speed * np.sin(init_angle)
    bvy = -speed * np.cos(init_angle)         # negative = upward

    top_px = W / 2.0
    bot_px = W / 2.0

    dt = 1.0 / FPS
    states: list[dict] = []
    sounds: list[tuple[float, str]] = []

    score_bot = SCORE_BOT_START
    score_top = SCORE_TOP
    scored = False
    miss_armed = False
    bot_hits = 0

    for i in range(TOTAL_FRAMES):
        t = i * dt

        # Paddle aim targets — track ball when it's heading your way + a small wobble.
        t_wob = PADDLE_AIM_WOBBLE * float(np.sin(t * 1.7 + 0.3))
        b_wob = PADDLE_AIM_WOBBLE * float(np.sin(t * 2.1 + 1.1))
        top_target = (bx + t_wob) if bvy < 0 else W / 2.0
        bot_target = (bx + b_wob) if bvy > 0 else W / 2.0
        if miss_armed and not scored and bvy < 0:
            # Top paddle bails to the opposite side, so the skull blows past.
            top_target = (PADDLE_W / 2) if bx > W / 2 else (W - PADDLE_W / 2)
        if scored:
            top_target, bot_target = top_px, bot_px

        max_t = PADDLE_SPEED_TOP * dt
        max_b = PADDLE_SPEED_BOT * dt
        top_px += float(np.clip(top_target - top_px, -max_t, max_t))
        bot_px += float(np.clip(bot_target - bot_px, -max_b, max_b))
        top_px = float(np.clip(top_px, PADDLE_W / 2, W - PADDLE_W / 2))
        bot_px = float(np.clip(bot_px, PADDLE_W / 2, W - PADDLE_W / 2))

        # Move the ball.
        bx += bvx * dt
        by += bvy * dt

        # Left / right wall bounces.
        if bx < BALL_RADIUS:
            bx = BALL_RADIUS
            bvx = -bvx
            if not scored:
                sounds.append((t, "wall"))
        elif bx > W - BALL_RADIUS:
            bx = W - BALL_RADIUS
            bvx = -bvx
            if not scored:
                sounds.append((t, "wall"))

        # Top paddle hit — skipped once the miss is armed.
        if (not scored and not miss_armed and bvy < 0
                and by - BALL_RADIUS <= PADDLE_Y_TOP + PADDLE_H):
            if abs(bx - top_px) <= PADDLE_W / 2 + BALL_RADIUS:
                by = PADDLE_Y_TOP + PADDLE_H + BALL_RADIUS
                offset = float(np.clip((bx - top_px) / (PADDLE_W / 2), -0.85, 0.85))
                speed *= BALL_SPEED_MULT
                angle = offset * PADDLE_ENGLISH
                bvx = speed * np.sin(angle)
                bvy = speed * np.cos(angle)        # positive = downward
                sounds.append((t, "paddle"))

        # Bottom paddle hit.
        if (not scored and bvy > 0
                and by + BALL_RADIUS >= PADDLE_Y_BOT):
            if abs(bx - bot_px) <= PADDLE_W / 2 + BALL_RADIUS:
                by = PADDLE_Y_BOT - BALL_RADIUS
                offset = float(np.clip((bx - bot_px) / (PADDLE_W / 2), -0.85, 0.85))
                speed *= BALL_SPEED_MULT
                angle = offset * PADDLE_ENGLISH
                bvx = speed * np.sin(angle)
                bvy = -speed * np.cos(angle)       # negative = upward
                sounds.append((t, "paddle"))
                bot_hits += 1
                if bot_hits >= MISS_AFTER_BOT_HITS:
                    miss_armed = True

        # Score check — ball passed the top back wall.
        if not scored and by < -BALL_RADIUS:
            scored = True
            score_bot = SCORE_BOT_END
            sounds.append((t, "score"))

        states.append({
            "bx": bx, "by": by,
            "top_px": top_px, "bot_px": bot_px,
            "sb": score_bot, "st": score_top,
            "visible": by > -BALL_SIZE * 1.5,
        })

    return states, sounds


def render_frame(state: dict, ball_bgr: np.ndarray, ball_alpha: np.ndarray) -> np.ndarray:
    frame = np.zeros((H, W, 3), dtype=np.uint8)

    # Dashed centre net (horizontal now).
    for x in range(20, W - 20, 36):
        cv2.rectangle(frame, (x, H // 2 - 6), (x + 20, H // 2 + 6), COLOR_FG, -1)

    # Top paddle.
    tx = int(state["top_px"])
    cv2.rectangle(frame,
                  (tx - PADDLE_W // 2, PADDLE_Y_TOP),
                  (tx + PADDLE_W // 2, PADDLE_Y_TOP + PADDLE_H),
                  COLOR_FG, -1)
    # Bottom paddle.
    bx_p = int(state["bot_px"])
    cv2.rectangle(frame,
                  (bx_p - PADDLE_W // 2, PADDLE_Y_BOT),
                  (bx_p + PADDLE_W // 2, PADDLE_Y_BOT + PADDLE_H),
                  COLOR_FG, -1)

    # Score numbers — top score in upper half, bottom score in lower half.
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 3.6
    thick = 9
    txt = str(state["st"])
    (tw, th), _ = cv2.getTextSize(txt, font, scale, thick)
    cv2.putText(frame, txt, (W // 2 - tw // 2, H // 4 + th // 2),
                font, scale, COLOR_FG, thick, cv2.LINE_AA)
    txt = str(state["sb"])
    (tw, th), _ = cv2.getTextSize(txt, font, scale, thick)
    cv2.putText(frame, txt, (W // 2 - tw // 2, 3 * H // 4 + th // 2),
                font, scale, COLOR_FG, thick, cv2.LINE_AA)

    # Skull ball with alpha.
    if state["visible"]:
        x = int(state["bx"] - BALL_SIZE / 2)
        y = int(state["by"] - BALL_SIZE / 2)
        x1, y1 = max(0, x), max(0, y)
        x2 = min(W, x + BALL_SIZE)
        y2 = min(H, y + BALL_SIZE)
        if x2 > x1 and y2 > y1:
            sx1, sy1 = x1 - x, y1 - y
            sx2 = sx1 + (x2 - x1)
            sy2 = sy1 + (y2 - y1)
            sprite = ball_bgr[sy1:sy2, sx1:sx2]
            alpha = ball_alpha[sy1:sy2, sx1:sx2, None]
            region = frame[y1:y2, x1:x2].astype(np.float32)
            blended = sprite * alpha + region * (1.0 - alpha)
            frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

    return frame


def render_audio(sounds: list[tuple[float, str]], duration: float) -> np.ndarray:
    total_samples = int(duration * SAMPLE_RATE) + SAMPLE_RATE
    audio = np.zeros(total_samples, dtype=np.float32)
    paddle_snd = synth_bounce(480.0, 0.08)
    wall_snd = synth_bounce(240.0, 0.09)
    score_snd = synth_score()
    for t, kind in sounds:
        start = int(t * SAMPLE_RATE)
        s = paddle_snd if kind == "paddle" else (wall_snd if kind == "wall" else score_snd)
        end = min(start + len(s), total_samples)
        audio[start:end] += s[: end - start]
    audio = audio[: int((duration + 0.5) * SAMPLE_RATE)]
    audio = np.clip(audio * 0.65, -0.95, 0.95)
    return (audio * 32767).astype(np.int16)


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())


def main() -> int:
    if not BALL_PATH.exists():
        print(f"missing ball image: {BALL_PATH}", file=sys.stderr)
        return 1
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH", file=sys.stderr)
        return 1

    print("loading skull sprite…")
    ball_bgr, ball_alpha = load_ball()

    print("simulating game…")
    states, sounds = simulate()
    paddle_hits = sum(1 for _, k in sounds if k == "paddle")
    wall_hits = sum(1 for _, k in sounds if k == "wall")
    scores = [t for t, k in sounds if k == "score"]
    print(f"  paddle hits: {paddle_hits}    wall hits: {wall_hits}    scores: {len(scores)}")
    if scores:
        print(f"  score at t = {scores[0]:.2f}s")
    else:
        print("  WARNING: no score event in this run", file=sys.stderr)

    print("rendering audio…")
    audio = render_audio(sounds, DURATION)

    with tempfile.TemporaryDirectory(prefix="pong-", dir="/tmp/claude") as tmpdir:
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
        for i, state in enumerate(states):
            frame = render_frame(state, ball_bgr, ball_alpha)
            proc.stdin.write(frame.tobytes())
            if i % 60 == 0:
                print(f"  frame {i:>4}/{TOTAL_FRAMES}  t={i / FPS:5.2f}s  by={state['by']:7.1f}  sb={state['sb']}")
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
