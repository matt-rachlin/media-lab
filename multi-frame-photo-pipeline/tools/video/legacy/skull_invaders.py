#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Space-Invaders-inspired arcade scene with the AKM-Muller skull as the
player ship — Instagram Reel.

Three rows of pixel-style alien creatures march above; the skull at the
bottom slides side-to-side and fires laser shots upward, picking them
off one by one. Original alien art, original chiptune sound effects."""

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
OUTPUT = PROJECT_DIR / "skull-invaders.mp4"

W, H = 1080, 1920
FPS = 60
DURATION = 12.0
TOTAL_FRAMES = int(round(DURATION * FPS))

# --- Layout ---------------------------------------------------------------
SCORE_BAND_H = 200
PLAYER_Y = 1730                # screen y of player's "ground" line
PLAYER_SIZE = 230              # skull diameter
SKULL_BOTTOM_FRAC = 0.355      # visible-bottom offset for the skull sprite

# Alien grid
ALIEN_COLS = 6
ALIEN_ROWS = 3
ALIEN_W = 100
ALIEN_H = 80
ALIEN_SPACING_X = 140
ALIEN_SPACING_Y = 150
ALIEN_GRID_TOTAL_W = (ALIEN_COLS - 1) * ALIEN_SPACING_X
ALIEN_GRID_X0 = (W - ALIEN_GRID_TOTAL_W) // 2    # centre the grid
ALIEN_GRID_Y0 = SCORE_BAND_H + 220               # top row y

# Bullet
BULLET_W, BULLET_H = 10, 32
BULLET_SPEED = 1500           # px/s upward
BULLET_COLOR = (250, 240, 80) # cyan-ish yellow

# Marching
MARCH_AMP_X = 60              # group sways ±MARCH_AMP_X
MARCH_PERIOD = 4.0
DESCENT_PER_SEC = 14

# Colors (BGR)
BG_COLOR     = (12, 8, 5)
BG_BAND      = (28, 20, 10)
STAR_COLOR_A = (200, 200, 240)
STAR_COLOR_B = (240, 220, 180)
SCORE_FG     = (240, 240, 240)
NET_LINE     = (45, 45, 55)

ALIEN_PALETTE = [
    (250, 130, 90),    # row 0  — orange-ish
    (160, 240, 90),    # row 1  — green
    (220, 100, 230),   # row 2  — magenta
]

# Per-alien design selection by row (0..2)
ROW_TYPES = [0, 1, 2]

SAMPLE_RATE = 44100


# -------------------------------------------------------------------------
# Sprite helpers
# -------------------------------------------------------------------------

def load_skull(size: int):
    img = Image.open(SKULL_PATH).convert("RGBA")
    img = img.resize((size, size), Image.LANCZOS)
    arr = np.array(img)
    bgr = arr[:, :, [2, 1, 0]].astype(np.float32)
    a = arr[:, :, 3].astype(np.float32) / 255.0
    return bgr, a


def composite_sprite(frame, bgr, alpha, cx, cy):
    h, w = bgr.shape[:2]
    x = int(cx - w / 2)
    y = int(cy - h / 2)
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


def draw_background(frame: np.ndarray, stars: list[tuple[int, int, int, int]], t: float) -> None:
    frame[:] = BG_COLOR
    # Subtle horizontal band at very top (score gutter)
    cv2.rectangle(frame, (0, 0), (W, SCORE_BAND_H), BG_BAND, -1)
    # Stars (deterministic, twinkle by phase)
    for x, y, br_base, twinkle_phase in stars:
        # Twinkle
        br = br_base + int(50 * np.sin(t * 1.7 + twinkle_phase))
        br = max(60, min(255, br))
        col = (br, br, br) if (x + y) & 1 else (br, int(br * 0.85), int(br * 0.7))
        cv2.circle(frame, (x, y), 2, col, -1)


def draw_alien(frame: np.ndarray, kind: int, cx: int, cy: int, color: tuple,
               wave_phase: float) -> None:
    """Pixel-style aliens drawn with rectangles & circles — three variants."""
    base = color
    edge = tuple(int(c * 0.55) for c in color)
    eye_white = (240, 240, 240)
    eye_dark = (20, 20, 20)
    half_w = ALIEN_W // 2
    half_h = ALIEN_H // 2
    legs_up = int(wave_phase) % 2 == 0
    leg_offset = 0 if legs_up else 6

    if kind == 0:
        # "Crab" — wide body, two raised arms, two eyes
        cv2.rectangle(frame, (cx - half_w, cy - 12), (cx + half_w, cy + 20), base, -1)
        # Forehead
        cv2.rectangle(frame, (cx - half_w + 16, cy - 30), (cx + half_w - 16, cy - 12), base, -1)
        # Antennae
        cv2.rectangle(frame, (cx - 36, cy - 40), (cx - 22, cy - 30), base, -1)
        cv2.rectangle(frame, (cx + 22, cy - 40), (cx + 36, cy - 30), base, -1)
        # Eyes
        cv2.rectangle(frame, (cx - 26, cy - 14), (cx - 12, cy + 0), eye_white, -1)
        cv2.rectangle(frame, (cx + 12, cy - 14), (cx + 26, cy + 0), eye_white, -1)
        cv2.rectangle(frame, (cx - 22, cy - 10), (cx - 16, cy - 4), eye_dark, -1)
        cv2.rectangle(frame, (cx + 16, cy - 10), (cx + 22, cy - 4), eye_dark, -1)
        # Legs
        leg_specs = [(-36, 32), (-12, 32), (12, 32), (36, 32)]
        for lx, lh in leg_specs:
            ly = cy + 20 + leg_offset + (0 if (lx < 0) ^ legs_up else 6)
            cv2.rectangle(frame, (cx + lx - 6, cy + 20),
                          (cx + lx + 6, ly + lh - leg_offset), base, -1)

    elif kind == 1:
        # "Octopus" — rounded top, dangling tentacles
        cv2.ellipse(frame, (cx, cy - 4), (half_w - 4, 28), 0, 180, 360, base, -1)
        cv2.rectangle(frame, (cx - half_w + 4, cy - 4), (cx + half_w - 4, cy + 18), base, -1)
        # Eyes
        cv2.circle(frame, (cx - 20, cy - 4), 10, eye_white, -1)
        cv2.circle(frame, (cx + 20, cy - 4), 10, eye_white, -1)
        cv2.circle(frame, (cx - 20, cy - 4), 5, eye_dark, -1)
        cv2.circle(frame, (cx + 20, cy - 4), 5, eye_dark, -1)
        # Tentacles
        for i, tx in enumerate([-36, -12, 12, 36]):
            wave = int(6 * np.sin(wave_phase + i * 0.8))
            cv2.rectangle(frame, (cx + tx - 7, cy + 18),
                          (cx + tx + 7, cy + 18 + 24 + wave), base, -1)
            # Curl at end
            cv2.circle(frame, (cx + tx, cy + 18 + 24 + wave), 7, base, -1)

    else:
        # "Squid" — diamond body, prongs above, fins below
        pts = np.array([(cx, cy - 32), (cx + half_w - 10, cy),
                        (cx, cy + 18), (cx - half_w + 10, cy)], dtype=np.int32)
        cv2.fillPoly(frame, [pts], base)
        # Top prongs
        cv2.rectangle(frame, (cx - 22, cy - 44), (cx - 10, cy - 30), base, -1)
        cv2.rectangle(frame, (cx + 10, cy - 44), (cx + 22, cy - 30), base, -1)
        # Eyes
        cv2.circle(frame, (cx - 12, cy - 4), 7, eye_white, -1)
        cv2.circle(frame, (cx + 12, cy - 4), 7, eye_white, -1)
        cv2.circle(frame, (cx - 12, cy - 4), 3, eye_dark, -1)
        cv2.circle(frame, (cx + 12, cy - 4), 3, eye_dark, -1)
        # Side fins
        fy = cy + 14 + (3 if legs_up else -3)
        cv2.rectangle(frame, (cx - half_w + 4, fy), (cx - 20, fy + 14), base, -1)
        cv2.rectangle(frame, (cx + 20, fy), (cx + half_w - 4, fy + 14), base, -1)


def draw_bullet(frame: np.ndarray, cx: float, cy: float) -> None:
    x1, y1 = int(cx - BULLET_W / 2), int(cy - BULLET_H / 2)
    x2, y2 = x1 + BULLET_W, y1 + BULLET_H
    cv2.rectangle(frame, (x1, y1), (x2, y2), BULLET_COLOR, -1)
    # Soft trail above (fading)
    for k in range(1, 4):
        ty1 = y1 + k * 14
        ty2 = ty1 + BULLET_H - k * 6
        fade = max(0, 1 - k * 0.32)
        col = tuple(int(c * fade) for c in BULLET_COLOR)
        cv2.rectangle(frame, (x1, ty1), (x2, ty2), col, -1)


def draw_explosion(frame: np.ndarray, cx: int, cy: int, age: float) -> None:
    if age < 0 or age > 0.45:
        return
    p = age / 0.45
    radius = int(70 * (0.3 + p * 0.9))
    alpha = max(0.0, 1.0 - p)
    base_col = (60, 230, 250)
    col = tuple(int(c * alpha) for c in base_col)
    for ang_i in range(10):
        ang = ang_i * (2 * np.pi / 10)
        x1 = cx + int(radius * 0.35 * np.cos(ang))
        y1 = cy + int(radius * 0.35 * np.sin(ang))
        x2 = cx + int(radius * np.cos(ang))
        y2 = cy + int(radius * np.sin(ang))
        cv2.line(frame, (x1, y1), (x2, y2), col, 5, cv2.LINE_AA)
    # Central flash
    cv2.circle(frame, (cx, cy), max(2, int(radius * 0.25)),
               tuple(int(c * alpha * 0.8) for c in (255, 255, 255)), -1)


# -------------------------------------------------------------------------
# Audio synthesis
# -------------------------------------------------------------------------

def synth_sweep(f0, f1, duration, decay=8.0, wave="square", amp=1.0):
    n = int(SAMPLE_RATE * duration)
    t = np.arange(n) / SAMPLE_RATE
    freq = f0 + (f1 - f0) * (t / duration)
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    if wave == "square":
        s = np.sign(np.sin(phase))
    else:
        s = np.sin(phase)
    env = np.exp(-t * decay)
    attack = max(1, int(SAMPLE_RATE * 0.003))
    env[:attack] *= np.linspace(0.0, 1.0, attack)
    return (s * env * amp).astype(np.float32)


def synth_noise_burst(duration, decay=12.0, low_cut=2000, amp=1.0):
    n = int(SAMPLE_RATE * duration)
    rng = np.random.default_rng(int(low_cut + duration * 100))
    s = rng.uniform(-1, 1, n).astype(np.float32)
    # Simple lowpass via cumulative smoothing
    alpha = 0.25
    out = np.empty_like(s)
    out[0] = s[0]
    for i in range(1, n):
        out[i] = out[i - 1] * (1 - alpha) + s[i] * alpha
    t = np.arange(n) / SAMPLE_RATE
    env = np.exp(-t * decay)
    return (out * env * amp).astype(np.float32)


LASER_SND = synth_sweep(1400, 220, 0.10, decay=18, amp=0.7)
EXPL_SND  = synth_noise_burst(0.18, decay=14, amp=0.85)
MARCH_LOW  = synth_sweep(110, 70, 0.08, decay=22, amp=0.45)
MARCH_HIGH = synth_sweep(150, 95, 0.08, decay=22, amp=0.45)


def render_audio(events, duration):
    total_samples = int(duration * SAMPLE_RATE) + SAMPLE_RATE
    audio = np.zeros(total_samples, dtype=np.float32)
    for t, snd in events:
        start = int(t * SAMPLE_RATE)
        end = min(start + len(snd), total_samples)
        audio[start:end] += snd[: end - start]
    audio = audio[: int((duration + 0.5) * SAMPLE_RATE)]
    audio = np.clip(audio * 0.6, -0.95, 0.95)
    return (audio * 32767).astype(np.int16)


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())


# -------------------------------------------------------------------------
# Game scripting
# -------------------------------------------------------------------------

# Scripted shots: each (fire_time, target_row, target_col).
SHOTS = [
    (1.10,  0, 2),
    (2.10,  0, 3),
    (3.10,  1, 1),
    (4.10,  0, 4),
    (5.10,  1, 4),
    (6.10,  2, 0),
    (7.10,  2, 2),
    (8.10,  0, 0),
    (9.10,  1, 0),
    (10.10, 2, 4),
    (11.05, 0, 5),
]


def alien_base_cell(row: int, col: int) -> tuple[int, int]:
    return (ALIEN_GRID_X0 + col * ALIEN_SPACING_X,
            ALIEN_GRID_Y0 + row * ALIEN_SPACING_Y)


def alien_screen_pos(row: int, col: int, t: float) -> tuple[int, int]:
    bx, by = alien_base_cell(row, col)
    sx = bx + MARCH_AMP_X * float(np.sin(t * 2 * np.pi / MARCH_PERIOD))
    sy = by + DESCENT_PER_SEC * t
    return int(sx), int(sy)


def compute_hits():
    """For each shot, compute the bullet's hit time and the player's
    required x at fire time so the bullet ends up over the alien at impact."""
    hits = []
    for fire_t, row, col in SHOTS:
        # Iterate: alien y moves slowly, so fire from where the alien WILL be.
        t_guess = fire_t + 0.4
        for _ in range(6):
            ax, ay = alien_screen_pos(row, col, t_guess)
            travel_dist = (PLAYER_Y - PLAYER_SIZE * SKULL_BOTTOM_FRAC) - ay
            if travel_dist <= 0:
                break
            t_guess = fire_t + travel_dist / BULLET_SPEED
        hit_t = t_guess
        ax_at_hit, _ = alien_screen_pos(row, col, hit_t)
        # Player needs to be roughly under ax_at_hit at fire_t.
        ax_at_fire, _ = alien_screen_pos(row, col, fire_t)
        # Aim point: mid-way (compensates for alien sway during travel).
        player_target_x = int((ax_at_fire + ax_at_hit) / 2)
        hits.append({
            "fire_t": fire_t,
            "hit_t": hit_t,
            "row": row,
            "col": col,
            "player_target_x": player_target_x,
        })
    return hits


def player_x_at(t: float, hits: list) -> float:
    """Smooth-step movement between the player_target_x of each shot."""
    if not hits:
        return W / 2
    # Build a list of (time, x) waypoints.
    waypoints = [(0.0, W / 2)]
    for h in hits:
        waypoints.append((h["fire_t"], h["player_target_x"]))
    waypoints.append((DURATION + 1, hits[-1]["player_target_x"]))
    # Find segment containing t.
    for i in range(len(waypoints) - 1):
        t0, x0 = waypoints[i]
        t1, x1 = waypoints[i + 1]
        if t0 <= t <= t1:
            p = (t - t0) / max(1e-6, (t1 - t0))
            ps = p * p * (3 - 2 * p)
            return x0 + (x1 - x0) * ps
    return waypoints[-1][1]


# -------------------------------------------------------------------------
# Sound event scheduling
# -------------------------------------------------------------------------

def gather_audio_events(hits):
    events = []
    for h in hits:
        events.append((h["fire_t"], LASER_SND))
        events.append((h["hit_t"], EXPL_SND))
    # Marching tick: alternating low/high every 0.35s
    march_step = 0.35
    t = 0.15
    i = 0
    while t < DURATION:
        events.append((t, MARCH_LOW if i % 2 == 0 else MARCH_HIGH))
        t += march_step
        i += 1
    return events


# -------------------------------------------------------------------------
# Rendering
# -------------------------------------------------------------------------

def stars_table(n: int = 110):
    rng = np.random.default_rng(2026)
    out = []
    for _ in range(n):
        x = int(rng.integers(0, W))
        y = int(rng.integers(SCORE_BAND_H + 20, H - 200))
        br = int(rng.integers(120, 240))
        phase = float(rng.uniform(0, 2 * np.pi))
        out.append((x, y, br, phase))
    return out


def render() -> None:
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH", file=sys.stderr)
        sys.exit(1)
    if not SKULL_PATH.exists():
        print(f"missing skull image: {SKULL_PATH}", file=sys.stderr)
        sys.exit(1)

    print("loading skull sprite…")
    skull_bgr, skull_alpha = load_skull(PLAYER_SIZE)

    hits = compute_hits()
    for h in hits:
        print(f"  shot fire={h['fire_t']:5.2f}s  hit={h['hit_t']:5.2f}s  "
              f"row={h['row']} col={h['col']}  px_target_x={h['player_target_x']}")

    print("scheduling audio…")
    events = gather_audio_events(hits)
    audio = render_audio(events, DURATION)

    stars = stars_table()

    with tempfile.TemporaryDirectory(prefix="invaders-", dir="/tmp/claude") as tmpdir:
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
            frame = np.zeros((H, W, 3), dtype=np.uint8)
            draw_background(frame, stars, t)

            # Aliens that have been hit at or before t are dead; show
            # an explosion for 0.45s after the hit.
            dead_idx = set()
            explosions = []
            for hi, h in enumerate(hits):
                if h["hit_t"] <= t:
                    dead_idx.add((h["row"], h["col"]))
                    age = t - h["hit_t"]
                    if age <= 0.45:
                        sx, sy = alien_screen_pos(h["row"], h["col"], h["hit_t"])
                        explosions.append((sx, sy, age))

            # Marching wave_phase: ticks every 0.35s.
            wave_phase = (t / 0.35) % 4

            for row in range(ALIEN_ROWS):
                for col in range(ALIEN_COLS):
                    if (row, col) in dead_idx:
                        continue
                    sx, sy = alien_screen_pos(row, col, t)
                    draw_alien(frame, ROW_TYPES[row], sx, sy,
                               ALIEN_PALETTE[row], wave_phase + row * 0.4)

            # Active bullets: between fire_t and hit_t.
            for h in hits:
                if h["fire_t"] <= t < h["hit_t"]:
                    progress = (t - h["fire_t"]) / max(1e-6, (h["hit_t"] - h["fire_t"]))
                    start_y = PLAYER_Y - PLAYER_SIZE * SKULL_BOTTOM_FRAC - 10
                    end_x, end_y = alien_screen_pos(h["row"], h["col"], h["hit_t"])
                    start_x = h["player_target_x"]
                    bx = start_x + (end_x - start_x) * progress
                    by = start_y + (end_y - start_y) * progress
                    draw_bullet(frame, bx, by)

            # Explosions
            for sx, sy, age in explosions:
                draw_explosion(frame, sx, sy, age)

            # Player (skull) — flashes briefly when firing.
            px = player_x_at(t, hits)
            # Brief horizontal recoil when firing
            recoil = 0.0
            for h in hits:
                age = t - h["fire_t"]
                if 0 <= age < 0.07:
                    recoil += 6 * (1 - age / 0.07)
            composite_sprite(frame, skull_bgr, skull_alpha,
                             px, PLAYER_Y - PLAYER_SIZE * SKULL_BOTTOM_FRAC + recoil)

            # Score band — count of kills
            kills = sum(1 for h in hits if h["hit_t"] <= t)
            score_txt = f"{kills:02d}"
            (tw, th), _ = cv2.getTextSize(score_txt, cv2.FONT_HERSHEY_SIMPLEX, 3.6, 9)
            cv2.putText(frame, score_txt, (W // 2 - tw // 2, SCORE_BAND_H - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 3.6, SCORE_FG, 9, cv2.LINE_AA)
            cv2.line(frame, (0, SCORE_BAND_H - 4), (W, SCORE_BAND_H - 4),
                     NET_LINE, 2, cv2.LINE_AA)

            proc.stdin.write(frame.tobytes())
            if fi % 60 == 0:
                print(f"  frame {fi:>4}/{TOTAL_FRAMES}  t={t:5.2f}s  px={px:6.1f}  kills={kills}")

        proc.stdin.close()
        rc = proc.wait()
        if rc:
            print(f"ffmpeg exited {rc}", file=sys.stderr)
            sys.exit(rc)

    sz = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"wrote {OUTPUT}  ({sz:.1f} MB)")


if __name__ == "__main__":
    render()
