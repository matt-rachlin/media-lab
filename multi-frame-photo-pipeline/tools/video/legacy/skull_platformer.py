#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Mario-inspired side-scrolling platformer with the AKM-Muller skull
as the player — Instagram Reel.

Sequence: skull runs right, jumps on an enemy, runs further, jumps and
hits a stone block; a mushroom power-up emerges and starts drifting
left; the skull turns around, catches it, and grows 1.5×.

All sprites and sounds are original — chiptune-style synth, no
Nintendo IP."""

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
OUTPUT = PROJECT_DIR / "skull-platformer.mp4"

W, H = 1080, 1920
FPS = 60
DURATION = 11.5
TOTAL_FRAMES = int(round(DURATION * FPS))

GROUND_Y = 1520           # screen-y of the ground surface (sprites stand here)
SKY_TOP    = (210, 130, 70)    # BGR — deep sky-blue
SKY_BOTTOM = (245, 195, 130)   # lighter band
GRASS      = (60, 180, 90)
DIRT_LIGHT = (60, 110, 160)
DIRT_DARK  = (40, 80, 120)
DIRT_LINE  = (20, 50, 80)
CLOUD      = (255, 255, 255)

SKULL_SIZE = 220
SKULL_BIG = int(SKULL_SIZE * 1.5)
# Fraction of sprite height below the center occupied by visible skull —
# the source PNG has ~14% transparent padding at the bottom.
SKULL_BOTTOM_FRAC = 0.355

# World coordinates (in source pixels, scrolling horizontally)
SKULL_START_X = 360
ENEMY_X = 1180
BOX_X = 2120
BOX_SIZE = 160
BOX_TOP_Y    = GROUND_Y - 480       # top of box (floats in air)
BOX_BOTTOM_Y = BOX_TOP_Y + BOX_SIZE
MUSH_W, MUSH_H = 130, 130

RUN_SPEED = 380
MUSH_SPEED = 220
JUMP_HEIGHT_ENEMY = 240
JUMP_HEIGHT_BOX = 360

# Timeline (cumulative seconds)
T_IDLE_END        = 0.6
T_RUN1_END        = T_IDLE_END + (ENEMY_X - 90 - SKULL_START_X) / RUN_SPEED   # arrives just before enemy
T_JUMP_ENEMY_DUR  = 0.75
T_JUMP_ENEMY_END  = T_RUN1_END + T_JUMP_ENEMY_DUR
T_RUN2_END        = T_JUMP_ENEMY_END + (BOX_X - 100 - (ENEMY_X + 220)) / RUN_SPEED
T_JUMP_BOX_DUR    = 0.80
T_JUMP_BOX_END    = T_RUN2_END + T_JUMP_BOX_DUR
T_PAUSE_END       = T_JUMP_BOX_END + 1.20   # stare at mushroom emerging
T_CHASE_DUR       = None                    # filled in by simulate()
T_CHASE_END       = None
T_END             = DURATION

# Mushroom emerges at top of box at the moment of the box hit
T_BOX_HIT         = T_RUN2_END + T_JUMP_BOX_DUR / 2  # apex of jump
MUSH_EMERGE_DUR   = 0.45                              # slides up from box
T_MUSH_FREE       = T_BOX_HIT + MUSH_EMERGE_DUR       # mushroom now drifting left

SAMPLE_RATE = 44100


# ---------- sprite helpers ----------------------------------------------------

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


def draw_sky_and_ground(frame: np.ndarray, camera_x: float) -> None:
    # Sky gradient
    sky = np.zeros((GROUND_Y, W, 3), dtype=np.float32)
    for y in range(GROUND_Y):
        f = y / GROUND_Y
        c = np.array(SKY_TOP) * (1 - f) + np.array(SKY_BOTTOM) * f
        sky[y, :] = c
    frame[:GROUND_Y] = sky.astype(np.uint8)

    # Drifting clouds — positions in world coords (parallax 0.5)
    clouds = [(300, 280, 130), (900, 200, 100), (1500, 320, 150),
              (2050, 240, 110), (2600, 290, 140), (3200, 220, 100)]
    parallax = 0.45
    for cx_w, cy, r in clouds:
        sx = int(cx_w - camera_x * parallax)
        if -r < sx < W + r:
            cv2.ellipse(frame, (sx, cy), (r, int(r * 0.55)), 0, 0, 360, CLOUD, -1, cv2.LINE_AA)
            cv2.ellipse(frame, (sx - r // 2, cy + 10), (int(r * 0.6), int(r * 0.4)),
                        0, 0, 360, CLOUD, -1, cv2.LINE_AA)
            cv2.ellipse(frame, (sx + r // 2, cy + 5), (int(r * 0.55), int(r * 0.35)),
                        0, 0, 360, CLOUD, -1, cv2.LINE_AA)

    # Grass strip
    cv2.rectangle(frame, (0, GROUND_Y), (W, GROUND_Y + 24), GRASS, -1)
    # Dirt
    cv2.rectangle(frame, (0, GROUND_Y + 24), (W, H), DIRT_LIGHT, -1)
    # Subtle dirt texture: tile lines, offset by camera
    tile = 96
    offset = int(camera_x) % tile
    for i in range(-1, W // tile + 2):
        x = i * tile - offset
        cv2.line(frame, (x, GROUND_Y + 24), (x, H), DIRT_DARK, 2)
    for j in range(1, (H - GROUND_Y) // tile + 1):
        y = GROUND_Y + 24 + j * tile
        cv2.line(frame, (0, y), (W, y), DIRT_DARK, 2)


def draw_enemy(frame: np.ndarray, sx: float, sy_top: float, size: int,
               walk_phase: float = 0.0, squished: bool = False) -> None:
    """A brown rounded enemy with two eyes — sits on the ground."""
    if squished:
        # Flat patty
        cv2.ellipse(frame, (int(sx), int(sy_top + size - 14)),
                    (int(size * 0.5), 18), 0, 0, 360, (35, 70, 110), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (int(sx), int(sy_top + size - 14)),
                    (int(size * 0.5), 18), 0, 0, 360, (15, 35, 60), 3, cv2.LINE_AA)
        return

    cx = int(sx)
    body_top = int(sy_top + size * 0.08)
    body_bottom = int(sy_top + size)
    body_w = int(size * 0.45)
    # Body — rounded rectangle made of an ellipse + rectangle
    cv2.ellipse(frame, (cx, body_top + body_w), (body_w, body_w),
                0, 180, 360, (45, 80, 120), -1, cv2.LINE_AA)
    cv2.rectangle(frame, (cx - body_w, body_top + body_w),
                  (cx + body_w, body_bottom), (45, 80, 120), -1)
    # Outline
    cv2.ellipse(frame, (cx, body_top + body_w), (body_w, body_w),
                0, 180, 360, (25, 45, 75), 3, cv2.LINE_AA)
    cv2.line(frame, (cx - body_w, body_top + body_w),
             (cx - body_w, body_bottom), (25, 45, 75), 3)
    cv2.line(frame, (cx + body_w, body_top + body_w),
             (cx + body_w, body_bottom), (25, 45, 75), 3)

    # Eyes
    eye_y = body_top + body_w - int(size * 0.05)
    eye_off = int(size * 0.16)
    eye_r = int(size * 0.10)
    cv2.circle(frame, (cx - eye_off, eye_y), eye_r, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx + eye_off, eye_y), eye_r, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx - eye_off, eye_y), eye_r, (25, 45, 75), 2, cv2.LINE_AA)
    cv2.circle(frame, (cx + eye_off, eye_y), eye_r, (25, 45, 75), 2, cv2.LINE_AA)
    cv2.circle(frame, (cx - eye_off + int(eye_r * 0.3), eye_y),
               eye_r // 2, (30, 30, 30), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx + eye_off + int(eye_r * 0.3), eye_y),
               eye_r // 2, (30, 30, 30), -1, cv2.LINE_AA)

    # Two stubby feet, alternating with walk_phase
    foot_w = int(size * 0.18)
    foot_h = int(size * 0.10)
    bob = int(6 * np.sin(walk_phase * 2 * np.pi))
    cv2.ellipse(frame, (cx - int(size * 0.22), body_bottom + bob),
                (foot_w, foot_h), 0, 0, 360, (20, 40, 70), -1, cv2.LINE_AA)
    cv2.ellipse(frame, (cx + int(size * 0.22), body_bottom - bob),
                (foot_w, foot_h), 0, 0, 360, (20, 40, 70), -1, cv2.LINE_AA)


def draw_box(frame: np.ndarray, sx: float, sy_top: float, size: int,
             hit_flash: float = 0.0, empty: bool = False) -> None:
    """A stone block with a star symbol — turns dim when empty."""
    cx = int(sx)
    base_col = (90, 130, 180) if not empty else (80, 100, 120)
    if hit_flash > 0:
        # brief brighten on hit
        boost = int(80 * hit_flash)
        base_col = tuple(min(255, c + boost) for c in base_col)
    edge_col = (40, 60, 90)

    x1 = int(cx - size / 2)
    y1 = int(sy_top)
    x2 = x1 + size
    y2 = y1 + size

    cv2.rectangle(frame, (x1, y1), (x2, y2), base_col, -1)
    # Bevel highlights
    cv2.line(frame, (x1, y1), (x2, y1), (200, 220, 240), 6)
    cv2.line(frame, (x1, y1), (x1, y2), (200, 220, 240), 6)
    cv2.line(frame, (x1, y2), (x2, y2), edge_col, 6)
    cv2.line(frame, (x2, y1), (x2, y2), edge_col, 6)

    # Rivet dots in the corners
    for dx, dy in [(18, 18), (size - 18, 18), (18, size - 18), (size - 18, size - 18)]:
        cv2.circle(frame, (x1 + dx, y1 + dy), 6, edge_col, -1, cv2.LINE_AA)

    if not empty:
        # Star symbol in the centre
        cy_c = (y1 + y2) // 2
        cx_c = (x1 + x2) // 2
        r = size // 3
        pts = []
        for i in range(10):
            ang = -np.pi / 2 + i * np.pi / 5
            rr = r if i % 2 == 0 else r * 0.42
            pts.append((cx_c + int(rr * np.cos(ang)), cy_c + int(rr * np.sin(ang))))
        cv2.fillPoly(frame, [np.array(pts, dtype=np.int32)], (60, 220, 250), cv2.LINE_AA)
        cv2.polylines(frame, [np.array(pts, dtype=np.int32)], True, edge_col, 3, cv2.LINE_AA)


def draw_mushroom(frame: np.ndarray, sx: float, sy_bottom: float, w: int, h: int,
                  emerge: float = 1.0) -> None:
    """Red mushroom with white spots. `emerge` ∈ [0,1] controls visible portion
    (0 = hidden, 1 = fully out)."""
    if emerge <= 0:
        return
    cx = int(sx)
    full_top = int(sy_bottom - h)
    visible_top = int(sy_bottom - h * emerge)

    # Clip top: anything above visible_top is hidden behind the box.
    overlay = frame.copy()

    # Stem
    stem_w = int(w * 0.45)
    stem_h = int(h * 0.40)
    stem_top = int(sy_bottom - stem_h)
    cv2.rectangle(overlay, (cx - stem_w // 2, stem_top),
                  (cx + stem_w // 2, int(sy_bottom)),
                  (220, 230, 235), -1)
    cv2.rectangle(overlay, (cx - stem_w // 2, stem_top),
                  (cx + stem_w // 2, int(sy_bottom)),
                  (110, 130, 150), 3)
    # Cap (semicircle)
    cap_cy = stem_top
    cap_rx = int(w * 0.55)
    cap_ry = int(h * 0.55)
    cv2.ellipse(overlay, (cx, cap_cy), (cap_rx, cap_ry),
                0, 180, 360, (40, 40, 220), -1, cv2.LINE_AA)
    cv2.ellipse(overlay, (cx, cap_cy), (cap_rx, cap_ry),
                0, 180, 360, (20, 20, 110), 4, cv2.LINE_AA)
    # White spots on cap
    spot_specs = [(-0.30, -0.45, 0.18), (0.20, -0.65, 0.14), (0.45, -0.30, 0.12),
                  (-0.55, -0.20, 0.10), (0.00, -0.25, 0.12)]
    for ox, oy, rr in spot_specs:
        sx_ = cx + int(cap_rx * ox)
        sy_ = cap_cy + int(cap_ry * oy)
        cv2.circle(overlay, (sx_, sy_), int(cap_rx * rr), (240, 240, 240), -1, cv2.LINE_AA)

    # Only show pixels at/below visible_top
    if visible_top > full_top:
        # Mask the overlay above visible_top back to original frame
        overlay[:visible_top] = frame[:visible_top]

    frame[:] = overlay


# ---------- sound synthesis ---------------------------------------------------

def synth_tone(freq: float, duration: float, wave: str = "square",
               decay: float = 12.0, amp: float = 1.0) -> np.ndarray:
    n = int(SAMPLE_RATE * duration)
    t = np.arange(n) / SAMPLE_RATE
    if wave == "square":
        s = np.sign(np.sin(2 * np.pi * freq * t))
    elif wave == "triangle":
        period = 1.0 / freq
        s = 2 * np.abs(2 * (t / period - np.floor(t / period + 0.5))) - 1
    else:
        s = np.sin(2 * np.pi * freq * t)
    env = np.exp(-t * decay)
    attack = max(1, int(SAMPLE_RATE * 0.003))
    env[:attack] *= np.linspace(0.0, 1.0, attack)
    return (s * env * amp).astype(np.float32)


def synth_sweep(f0: float, f1: float, duration: float, wave: str = "square",
                decay: float = 5.0, amp: float = 1.0) -> np.ndarray:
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


def synth_arpeggio(notes: list[float], dur_each: float, wave: str = "square",
                   decay: float = 7.0) -> np.ndarray:
    parts = [synth_tone(f, dur_each, wave=wave, decay=decay) for f in notes]
    return np.concatenate(parts)


JUMP_SND     = synth_sweep(280, 720, 0.22, decay=6.0, amp=0.7)
STOMP_SND    = np.concatenate([
                  synth_sweep(220, 60, 0.10, decay=15, amp=0.9),
                  synth_tone(45, 0.06, decay=22, amp=0.7),
               ])
BOX_HIT_SND  = synth_tone(1100, 0.07, wave="triangle", decay=24, amp=0.9)
APPEAR_SND   = synth_arpeggio([392, 494, 587, 784], 0.07, decay=8.0)
COLLECT_SND  = synth_arpeggio([523, 659, 784, 1047, 1319, 1568], 0.08, decay=6.5)
STEP_SND     = synth_tone(160, 0.025, decay=80, amp=0.45)


def render_audio(events: list[tuple[float, np.ndarray]], duration: float) -> np.ndarray:
    total_samples = int(duration * SAMPLE_RATE) + SAMPLE_RATE
    audio = np.zeros(total_samples, dtype=np.float32)
    for t, snd in events:
        start = int(t * SAMPLE_RATE)
        end = min(start + len(snd), total_samples)
        audio[start:end] += snd[: end - start]
    audio = audio[: int((duration + 0.5) * SAMPLE_RATE)]
    audio = np.clip(audio * 0.65, -0.95, 0.95)
    return (audio * 32767).astype(np.int16)


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())


# ---------- simulation / animation -------------------------------------------

def parabola(p: float) -> float:
    """0→1 → 0→1→0 parabolic arc (returns 0..1 with peak 1 at p=0.5)."""
    p = max(0.0, min(1.0, p))
    return 4 * p * (1 - p)


def smoothstep(p: float) -> float:
    p = max(0.0, min(1.0, p))
    return p * p * (3 - 2 * p)


def simulate():
    """Returns a callable state(t) → dict with skull, enemy, box, mushroom, camera."""
    # Where the skull is after each fixed phase
    skull_x_after_idle  = SKULL_START_X
    skull_x_jump_start  = ENEMY_X - 90
    skull_x_after_enemy = ENEMY_X + 220
    skull_x_box_start   = BOX_X - 100
    skull_x_after_box   = BOX_X - 50

    # Mushroom catch — compute when skull (running left at RUN_SPEED) intercepts.
    # Mushroom is free at T_MUSH_FREE, position BOX_X, moving left at MUSH_SPEED.
    # Skull starts left at T_PAUSE_END from skull_x_after_box.
    # Equation: skull_x_after_box - RUN_SPEED * (t - T_PAUSE_END)
    #         = BOX_X - MUSH_SPEED * (t - T_MUSH_FREE)
    a = skull_x_after_box - BOX_X + MUSH_SPEED * T_MUSH_FREE - RUN_SPEED * T_PAUSE_END
    catch_t = a / (MUSH_SPEED - RUN_SPEED)
    catch_x = BOX_X - MUSH_SPEED * (catch_t - T_MUSH_FREE)

    def state(t: float) -> dict:
        # ----- skull motion ------------------------------------------------
        if t < T_IDLE_END:
            sx = SKULL_START_X
            sy = GROUND_Y
            facing = +1
            anim = "idle"
        elif t < T_RUN1_END:
            p = (t - T_IDLE_END) / (T_RUN1_END - T_IDLE_END)
            sx = SKULL_START_X + (skull_x_jump_start - SKULL_START_X) * p
            sy = GROUND_Y
            facing = +1
            anim = "run"
        elif t < T_JUMP_ENEMY_END:
            p = (t - T_RUN1_END) / T_JUMP_ENEMY_DUR
            sx = skull_x_jump_start + (skull_x_after_enemy - skull_x_jump_start) * p
            sy = GROUND_Y - JUMP_HEIGHT_ENEMY * parabola(p)
            facing = +1
            anim = "jump"
        elif t < T_RUN2_END:
            p = (t - T_JUMP_ENEMY_END) / (T_RUN2_END - T_JUMP_ENEMY_END)
            sx = skull_x_after_enemy + (skull_x_box_start - skull_x_after_enemy) * p
            sy = GROUND_Y
            facing = +1
            anim = "run"
        elif t < T_JUMP_BOX_END:
            p = (t - T_RUN2_END) / T_JUMP_BOX_DUR
            sx = skull_x_box_start + (skull_x_after_box - skull_x_box_start) * p
            sy = GROUND_Y - JUMP_HEIGHT_BOX * parabola(p)
            facing = +1
            anim = "jump"
        elif t < T_PAUSE_END:
            sx = skull_x_after_box
            sy = GROUND_Y
            facing = -1            # turned around, looking at the mushroom
            anim = "idle"
        elif t < catch_t:
            elapsed = t - T_PAUSE_END
            sx = skull_x_after_box - RUN_SPEED * elapsed
            sy = GROUND_Y
            facing = -1
            anim = "run"
        else:
            sx = catch_x
            sy = GROUND_Y
            facing = -1
            anim = "idle_big"

        # ----- enemy state -------------------------------------------------
        # Squished after the apex of the enemy jump (t_stomp).
        t_stomp = T_RUN1_END + T_JUMP_ENEMY_DUR * 0.5
        enemy = {"x": ENEMY_X, "alive": t < t_stomp,
                 "walk_phase": (t * 2.5) % 1.0}

        # ----- box state ---------------------------------------------------
        t_box_hit = T_BOX_HIT
        # box bounce: a small vertical jolt after hit
        if t < t_box_hit:
            box_y_top = BOX_TOP_Y
            box_empty = False
            box_flash = 0.0
        else:
            elapsed = t - t_box_hit
            box_y_top = BOX_TOP_Y - int(15 * np.exp(-elapsed * 12) * np.sin(elapsed * 35))
            box_empty = True
            box_flash = max(0.0, 1.0 - elapsed * 5)
        box = {"x": BOX_X, "y_top": box_y_top, "empty": box_empty, "flash": box_flash}

        # ----- mushroom state ---------------------------------------------
        if t < t_box_hit:
            mush_visible = False
            mush_x = BOX_X
            mush_y_bot = BOX_TOP_Y + BOX_SIZE
            mush_emerge = 0.0
        elif t < T_MUSH_FREE:
            # Sliding up out of the box
            mush_x = BOX_X
            p = (t - t_box_hit) / MUSH_EMERGE_DUR
            mush_y_bot = BOX_TOP_Y + BOX_SIZE - int(MUSH_H * smoothstep(p))
            mush_emerge = smoothstep(p)
            mush_visible = True
        elif t < catch_t:
            # Mushroom on top of the box (slightly above ground? no — top of box).
            # It exits left along the box top until it falls off the edge,
            # then plummets to ground level. To keep it simple, after some
            # short distance it falls; once on ground, it travels left at
            # MUSH_SPEED until caught.
            elapsed = t - T_MUSH_FREE
            mush_x = BOX_X - MUSH_SPEED * elapsed
            # Falling: from the box top to ground level over ~0.4 s.
            fall_t = 0.5
            box_top_world_y = BOX_TOP_Y      # box's top edge in screen-y
            mush_y_bot = box_top_world_y - int((GROUND_Y - box_top_world_y) * 0)  # start at box top
            if elapsed < fall_t:
                # Slide left along the box top; start falling near end.
                pass
            else:
                f = min(1.0, (elapsed - fall_t) / 0.45)
                mush_y_bot = int(box_top_world_y + (GROUND_Y - box_top_world_y) * f)
            mush_emerge = 1.0
            mush_visible = True
        else:
            mush_x = catch_x
            mush_y_bot = GROUND_Y
            mush_emerge = 1.0
            mush_visible = False     # consumed

        mushroom = {"x": mush_x, "y_bot": mush_y_bot, "emerge": mush_emerge,
                    "visible": mush_visible}

        # ----- camera ------------------------------------------------------
        # Camera follows the skull, keeping it at screen x = W*0.4 when moving right
        # and a bit right of centre when going left.
        target_screen_x = int(W * 0.42)
        cam_x = sx - target_screen_x
        cam_x = max(0, cam_x)
        max_world = BOX_X + 500   # cap so we don't scroll into empty space
        cam_x = min(cam_x, max_world - W)
        if cam_x < 0:
            cam_x = 0

        return {
            "t": t,
            "skull": {"x": sx, "y": sy, "facing": facing, "anim": anim,
                      "big": t >= catch_t},
            "enemy": enemy,
            "box": box,
            "mushroom": mushroom,
            "camera_x": cam_x,
            "catch_t": catch_t,
            "t_stomp": t_stomp,
            "t_box_hit": t_box_hit,
        }

    return state


# ---------- audio event scheduling -------------------------------------------

def gather_audio_events(state_fn):
    events: list[tuple[float, np.ndarray]] = []

    # Probe to fill in catch_t / t_stomp / t_box_hit
    s0 = state_fn(0.0)
    catch_t = s0["catch_t"]
    t_stomp = s0["t_stomp"]
    t_box_hit = s0["t_box_hit"]

    # Foot steps while running, both directions.
    step_dt = 0.18
    def add_steps(t0, t1):
        t = t0
        while t < t1:
            events.append((t, STEP_SND))
            t += step_dt

    add_steps(T_IDLE_END + 0.05, T_RUN1_END)
    add_steps(T_JUMP_ENEMY_END + 0.05, T_RUN2_END)
    add_steps(T_PAUSE_END + 0.05, catch_t)

    # Jumps
    events.append((T_RUN1_END, JUMP_SND))
    events.append((T_RUN2_END, JUMP_SND))

    # Stomp on enemy
    events.append((t_stomp, STOMP_SND))

    # Box hit
    events.append((t_box_hit, BOX_HIT_SND))

    # Power-up emerging tone (right after the box hit)
    events.append((t_box_hit + 0.05, APPEAR_SND))

    # Collect
    events.append((catch_t, COLLECT_SND))

    return events


# ---------- rendering --------------------------------------------------------

def render(state_fn) -> None:
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH", file=sys.stderr)
        sys.exit(1)

    print("loading skull sprites…")
    skull_small_bgr, skull_small_alpha = load_skull(SKULL_SIZE)
    skull_big_bgr,   skull_big_alpha   = load_skull(SKULL_BIG)

    # Pre-flip for facing left (the skull is roughly symmetric but flip anyway).
    skull_small_left = (cv2.flip(skull_small_bgr, 1), cv2.flip(skull_small_alpha, 1))
    skull_big_left   = (cv2.flip(skull_big_bgr, 1),   cv2.flip(skull_big_alpha, 1))

    print("scheduling audio…")
    events = gather_audio_events(state_fn)
    audio = render_audio(events, DURATION)

    with tempfile.TemporaryDirectory(prefix="platformer-", dir="/tmp/claude") as tmpdir:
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
            s = state_fn(t)
            cam = s["camera_x"]

            frame = np.zeros((H, W, 3), dtype=np.uint8)
            draw_sky_and_ground(frame, cam)

            # Box
            bx = s["box"]
            bx_sx = bx["x"] - cam
            if -BOX_SIZE < bx_sx < W + BOX_SIZE:
                draw_box(frame, bx_sx, bx["y_top"], BOX_SIZE,
                         hit_flash=bx["flash"], empty=bx["empty"])

            # Mushroom (drawn before skull so skull can overlap)
            mu = s["mushroom"]
            if mu["visible"]:
                mu_sx = mu["x"] - cam
                if -MUSH_W < mu_sx < W + MUSH_W:
                    draw_mushroom(frame, mu_sx, mu["y_bot"], MUSH_W, MUSH_H,
                                  emerge=mu["emerge"])

            # Enemy
            en = s["enemy"]
            en_sx = en["x"] - cam
            if -200 < en_sx < W + 200:
                en_size = 140
                en_y_top = GROUND_Y - en_size
                draw_enemy(frame, en_sx, en_y_top, en_size,
                           walk_phase=en["walk_phase"], squished=not en["alive"])

            # Skull
            sk = s["skull"]
            big = sk["big"]
            size = SKULL_BIG if big else SKULL_SIZE
            sk_sx = sk["x"] - cam
            # Place visible skull bottom at sk["y"] (=GROUND_Y when grounded).
            sk_sy = sk["y"] - size * SKULL_BOTTOM_FRAC
            # Bobbing when running
            if sk["anim"] == "run":
                bob = -6 * abs(np.sin(t * 9))
                sk_sy += bob
            if sk["facing"] >= 0:
                if big:
                    sb, sa = skull_big_bgr, skull_big_alpha
                else:
                    sb, sa = skull_small_bgr, skull_small_alpha
            else:
                if big:
                    sb, sa = skull_big_left
                else:
                    sb, sa = skull_small_left
            composite_sprite(frame, sb, sa, sk_sx, sk_sy)

            proc.stdin.write(frame.tobytes())
            if fi % 60 == 0:
                print(f"  frame {fi:>4}/{TOTAL_FRAMES}  t={t:5.2f}s  "
                      f"anim={sk['anim']:<8} sx={sk_sx:6.0f}  cam={cam:6.0f}")

        proc.stdin.close()
        rc = proc.wait()
        if rc:
            print(f"ffmpeg exited {rc}", file=sys.stderr)
            sys.exit(rc)

    sz = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"wrote {OUTPUT}  ({sz:.1f} MB)")


def main() -> int:
    if not SKULL_PATH.exists():
        print(f"missing skull image: {SKULL_PATH}", file=sys.stderr)
        return 1
    print("timeline:")
    print(f"  idle:        0.00 → {T_IDLE_END:.2f}")
    print(f"  run #1:      {T_IDLE_END:.2f} → {T_RUN1_END:.2f}")
    print(f"  enemy jump:  {T_RUN1_END:.2f} → {T_JUMP_ENEMY_END:.2f}")
    print(f"  run #2:      {T_JUMP_ENEMY_END:.2f} → {T_RUN2_END:.2f}")
    print(f"  box jump:    {T_RUN2_END:.2f} → {T_JUMP_BOX_END:.2f}")
    print(f"  pause:       {T_JUMP_BOX_END:.2f} → {T_PAUSE_END:.2f}")
    state_fn = simulate()
    s0 = state_fn(0.0)
    print(f"  chase:       {T_PAUSE_END:.2f} → {s0['catch_t']:.2f}")
    print(f"  idle big:    {s0['catch_t']:.2f} → {DURATION:.2f}")
    render(state_fn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
