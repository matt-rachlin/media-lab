#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Alien-transmission reel.

Video:
  0–2 s     yellow, no image
  2–4 s     a.png flickers on/off in random bursts, overall fade-in;
            after 3 s the flicker randomly picks a or b (bg=yellow / bg=black);
            ends with a on yellow at full opacity
  4–6 s     a → b dissolve, yellow → black dissolve
  6–8 s     hold b on black
  8–10 s    b dissolves to black
  10–12 s   silent black

Audio: filtered noise + crackles ('static'); inharmonic bell-like voices with
vibrato + slow sweeps ('alien harmonics'). Static dominates 0–4 s, both cross-
fade 4–6 s, harmonics own 6–8 s, master fade to silence 8–12 s.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

A_PATH = Path.home() / "Pictures" / "a.png"
B_PATH = Path(__file__).resolve().parent / "b_nobg.png"   # RMBG-2.0 cutout
OUTPUT = Path(__file__).resolve().parent / "alien-transmission-reel.mp4"
TMPDIR = Path(os.environ.get("TMPDIR", "/tmp"))
AUDIO_TMP = TMPDIR / "alien-audio.wav"

FPS = 30
VIDEO_W, VIDEO_H = 1080, 1920
SR = 48000

# Timeline (seconds)
T_OPEN_END        = 3.0   # zoom-in finishes (yellow fills screen / static peaks)
T_FLICK_START     = 3.0   # flicker begins the moment yellow fills the frame
T_SWITCH          = 6.0   # halfway through the 6 s flicker phase
T_FLICK_END       = 9.0
T_DISSOLVE_END    = 11.0
T_HOLD_END        = 13.0
T_FADE_END        = 15.0
T_SILENT_BLACK_END = 17.0  # 2 s silent black after audio fade
T_QUOTE_IN_END    = 18.5   # quote fades in over 1.5 s
T_QUOTE_HOLD_END  = 21.5   # quote held for 3 s
T_QUOTE_OUT_END   = 23.0   # quote fades to black over 1.5 s
TOTAL_D           = 24.0   # final 1 s black pause to here
TOTAL_FRAMES      = int(round(TOTAL_D * FPS))

# Closing-quote styling
QUOTE_FONT   = "/usr/share/fonts/rsms-inter-fonts/Inter-Light.ttf"
QUOTE_SIZE   = 54
QUOTE_BGR    = (227, 237, 242)            # warm off-white (BGR)
QUOTE_LINES  = (
    "If you wish to make an apple pie",
    "from scratch, you must first",
    "invent the universe.",
)
NAME_FONT    = "/usr/share/fonts/jetbrains-mono-fonts/JetBrainsMono-ThinItalic.otf"
NAME_SIZE    = 36
NAME_BGR     = (119, 183, 212)            # muted amber / pale gold (BGR)
NAME_TEXT    = "— Carl Sagan"
QUOTE_LINE_GAP = 76                       # px between quote baselines
QUOTE_NAME_GAP = 90                       # px between quote block and attribution

# Sub-flicker (image ↔ inverted-image strobe inside a main "on" segment)
SUBFLICK_PROB        = 0.55
SUBFLICK_FRAME_FLIP  = 0.85

# Opening scene canvas (matches 9:16 video aspect)
SCENE_W, SCENE_H = 1800, 3200
SUN_CENTER       = (SCENE_W // 2, SCENE_H // 2)
SUN_RADIUS       = 220       # solid yellow disc
SUN_CORONA       = 260       # soft glow extends this far past SUN_RADIUS
ZOOM_END_W       = 120       # viewport width when fully inside the sun
ZOOM_EASE_POWER  = 2.4       # >1 = slow start, dramatic plunge at the end


SEED = 7


# ---------------- utilities ----------------

def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def smoothstep_scalar(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def load_bgra(path: Path) -> np.ndarray:
    pil = Image.open(path).convert("RGBA")
    rgba = np.array(pil)
    return np.dstack([rgba[:, :, 2], rgba[:, :, 1], rgba[:, :, 0], rgba[:, :, 3]]).copy()


def load_bgr(path: Path) -> np.ndarray:
    pil = Image.open(path).convert("RGB")
    return np.array(pil)[:, :, ::-1].copy()


def fit_to_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    new_h = int(round(h * width / w))
    return cv2.resize(img, (width, new_h), interpolation=cv2.INTER_AREA)


def sample_yellow(bgra: np.ndarray) -> np.ndarray:
    flat = bgra.reshape(-1, 4)
    bg = flat[flat[:, 3] < 8]
    if len(bg) < 1000:
        bg = flat
    return bg[:, :3].mean(axis=0).astype(np.float32)


def sample_black(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    patch = img_bgr[int(h * 0.85):h - 20, 20:int(w * 0.15)]
    return patch.reshape(-1, 3).mean(axis=0).astype(np.float32)


def center_paste(canvas: np.ndarray, layer: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0.0:
        return canvas
    H, W = canvas.shape[:2]
    h, w = layer.shape[:2]
    y0, x0 = (H - h) // 2, (W - w) // 2
    region = canvas[y0:y0 + h, x0:x0 + w].astype(np.float32)
    if layer.shape[2] == 4:
        src = layer[:, :, :3].astype(np.float32)
        a = (layer[:, :, 3:4].astype(np.float32) / 255.0) * alpha
    else:
        src = layer.astype(np.float32)
        a = np.full((h, w, 1), alpha, dtype=np.float32)
    canvas[y0:y0 + h, x0:x0 + w] = np.clip(region * (1 - a) + src * a, 0, 255).astype(np.uint8)
    return canvas


# ---------------- flicker schedule ----------------

def generate_flicker_events(rng: np.random.Generator) -> list[tuple[float, float, str]]:
    """Build (start, end, choice) intervals where an image is visible.

    Before T_SWITCH only 'a' is chosen; after, 'a' or 'b' randomly. The schedule
    ends with an 'a' segment running up to T_FLICK_END so we land on a-yellow."""
    events: list[tuple[float, float, str]] = []
    cursor = T_FLICK_START
    while cursor < T_FLICK_END - 0.05:
        off_dur = rng.uniform(0.02, 0.10)
        on_dur = rng.uniform(0.04, 0.20)
        on_start = cursor + off_dur
        on_end = on_start + on_dur
        if on_start >= T_FLICK_END:
            break
        choice = "a" if on_start < T_SWITCH else rng.choice(["a", "b"])
        events.append((on_start, min(on_end, T_FLICK_END), str(choice)))
        cursor = on_end

    # Force final landing: an 'a' segment finishing at T_FLICK_END
    final_dur = rng.uniform(0.18, 0.30)
    final_start = T_FLICK_END - final_dur
    events = [(s, min(e, final_start), c) for (s, e, c) in events if s < final_start - 0.01]
    events.append((final_start, T_FLICK_END, "a"))
    return events


def flicker_state(t: float, events: list[tuple[float, float, str]]) -> tuple[bool, str, str]:
    """Return (is_visible_now, current_choice_if_on, last_choice_for_bg)."""
    last = "a"
    cur_on = False
    cur_choice = "a"
    for s, e, c in events:
        if s <= t:
            last = c
        if s <= t < e:
            cur_on = True
            cur_choice = c
    return cur_on, cur_choice, last


def generate_subflicker_bursts(
    events: list[tuple[float, float, str]],
    rng: np.random.Generator,
) -> list[tuple[float, float]]:
    """For each main 'on' interval, maybe carve out a burst window in which the
    rendered image rapidly strobes between normal and inverted."""
    bursts: list[tuple[float, float]] = []
    for start, end, _ in events:
        dur = end - start
        if dur < 0.10:                              # need room for a meaningful burst
            continue
        if rng.random() >= SUBFLICK_PROB:
            continue
        burst_start = float(rng.uniform(start, start + dur * 0.5))
        burst_end_max = end
        burst_end_min = min(burst_start + 0.04, burst_end_max)
        if burst_end_max <= burst_end_min:
            continue
        burst_end = float(rng.uniform(burst_end_min, burst_end_max))
        bursts.append((burst_start, burst_end))
    return bursts


def precompute_inversion_table(
    bursts: list[tuple[float, float]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame arrays: (in_burst, show_inverted)."""
    in_burst = np.zeros(TOTAL_FRAMES, dtype=bool)
    inv = np.zeros(TOTAL_FRAMES, dtype=bool)
    for s, e in bursts:
        sf = max(0, int(np.floor(s * FPS)))
        ef = min(TOTAL_FRAMES, int(np.ceil(e * FPS)))
        in_burst[sf:ef] = True
    state = False
    for i in range(TOTAL_FRAMES):
        if in_burst[i]:
            if rng.random() < SUBFLICK_FRAME_FLIP:
                state = not state
            inv[i] = state
        else:
            state = False
    return in_burst, inv


def invert_layer(layer: np.ndarray) -> np.ndarray:
    """Return a colour-inverted copy. For BGRA, alpha is preserved."""
    out = layer.copy()
    if out.shape[2] == 4:
        out[:, :, :3] = 255 - out[:, :, :3]
    else:
        out = 255 - out
    return out


# ---------------- opening scene (sun + stars + planets) ----------------

def build_sun_scene(yellow_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Render a starfield with a few planets and a glowing sun in the centre.
    The sun's interior is exactly `yellow_bgr` so when the camera arrives there
    the frame matches the yellow-hold colour seamlessly."""
    H, W = SCENE_H, SCENE_W
    img = np.zeros((H, W, 3), dtype=np.float32)
    cx, cy = SUN_CENTER

    # White stars sprinkled across the black space. Mix of tiny faint pinpricks
    # and a smaller set of brighter ones with a 4-point cross for sparkle.
    n_stars = 900
    for _ in range(n_stars):
        x = int(rng.integers(0, W))
        y = int(rng.integers(0, H))
        # Keep the sun's halo region clear so it stays a clean glow
        if (x - cx) ** 2 + (y - cy) ** 2 < (SUN_RADIUS + SUN_CORONA - 30) ** 2:
            continue
        b = float(rng.uniform(140, 255))
        img[y, x] = np.maximum(img[y, x], (b, b, b))
        # ~20% of stars get a small cross-shaped halo, ~6% get a 2-pixel core
        roll = rng.random()
        if roll < 0.20:
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H:
                    img[ny, nx] = np.maximum(img[ny, nx], (b * 0.55, b * 0.55, b * 0.55))
        if roll < 0.06 and x + 1 < W and y + 1 < H:
            img[y, x + 1] = img[y + 1, x] = img[y + 1, x + 1] = (b, b, b)

    # Planets — pre-defined positions and tints; shaded via gradient lighting
    planet_specs = [
        # (dx,    dy,    radius, BGR colour,             light_dir_x)
        (-560,   620,   34,   (180,  90,  60),    +1.0),   # rusty
        ( 720,  -880,   46,   ( 70, 110, 200),    -1.0),   # blue
        (-460, -1140,   18,   (170, 200, 230),    +1.0),   # tiny pale moon
    ]
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    for dx, dy, r, color, ldir in planet_specs:
        px, py = cx + dx, cy + dy
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        mask = d < r
        if not mask.any():
            continue
        # Shading: bright on lit side, dark on opposite side
        shade = 0.35 + 0.65 * np.clip(
            (ldir * (xx - px) / r + 0.4), 0.0, 1.2,
        )
        # Soft edge falloff
        edge = np.clip(1.0 - (d - (r - 2)) / 2.0, 0.0, 1.0)
        weight = mask.astype(np.float32) * edge
        for ci, cv in enumerate(color):
            img[:, :, ci] = img[:, :, ci] * (1 - weight) + cv * shade * weight

    # Sun: solid yellow disc + soft corona out to SUN_CORONA radius
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inner = d < SUN_RADIUS
    img[inner] = yellow_bgr
    # corona (from R to R+CORONA)
    corona_max = SUN_RADIUS + SUN_CORONA
    corona = (d >= SUN_RADIUS) & (d < corona_max)
    if corona.any():
        falloff = ((corona_max - d[corona]) / SUN_CORONA) ** 2.5
        for ci in range(3):
            base = img[corona, ci]
            img[corona, ci] = base * (1 - falloff) + yellow_bgr[ci] * falloff

    return np.clip(img, 0, 255).astype(np.uint8)


def render_scene_viewport(scene: np.ndarray, cx: float, cy: float, vp_w: float) -> np.ndarray:
    """Crop a 9:16 viewport of width vp_w from `scene` (centred at (cx,cy)) and
    scale to the output video resolution."""
    H, W = scene.shape[:2]
    vp_h = vp_w * (VIDEO_H / VIDEO_W)
    x1 = cx - vp_w / 2.0
    y1 = cy - vp_h / 2.0
    x2 = x1 + vp_w
    y2 = y1 + vp_h

    out = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)

    ix1 = max(0, int(np.floor(x1)))
    iy1 = max(0, int(np.floor(y1)))
    ix2 = min(W, int(np.ceil(x2)))
    iy2 = min(H, int(np.ceil(y2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return out
    crop = scene[iy1:iy2, ix1:ix2]
    scale = VIDEO_W / vp_w
    ox1 = int(round((ix1 - x1) * scale))
    oy1 = int(round((iy1 - y1) * scale))
    ox2 = int(round((ix2 - x1) * scale))
    oy2 = int(round((iy2 - y1) * scale))
    tw, th = ox2 - ox1, oy2 - oy1
    if tw <= 0 or th <= 0:
        return out
    interp = cv2.INTER_AREA if tw < (ix2 - ix1) else cv2.INTER_LANCZOS4
    resized = cv2.resize(crop, (tw, th), interpolation=interp)
    cx1, cy1 = max(0, ox1), max(0, oy1)
    cx2, cy2 = min(VIDEO_W, ox2), min(VIDEO_H, oy2)
    sx1, sy1 = cx1 - ox1, cy1 - oy1
    sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)
    out[cy1:cy2, cx1:cx2] = resized[sy1:sy2, sx1:sx2]
    return out


def opening_viewport(t: float) -> tuple[float, float, float]:
    """Ease-in zoom (quadratic+). The scene reads as steady early on, then the
    camera plunges into the sun in the final ~0.5 s. Viewport only enters the
    sun's solid yellow interior in the last frames before T_OPEN_END."""
    progress = max(0.0, min(1.0, t / T_OPEN_END)) ** ZOOM_EASE_POWER
    vp_w = SCENE_W + (ZOOM_END_W - SCENE_W) * progress
    return float(SUN_CENTER[0]), float(SUN_CENTER[1]), vp_w


# ---------------- closing text ----------------

def build_quote_layer() -> np.ndarray:
    """Render the closing Sagan quote into a single full-frame BGRA layer:
    Inter Light (gallery sans) for the quote in warm off-white, JetBrains Mono
    Thin Italic (sci-fi mono italic) for the attribution in muted amber."""
    rgba = Image.new("RGBA", (VIDEO_W, VIDEO_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    quote_font = ImageFont.truetype(QUOTE_FONT, QUOTE_SIZE)
    name_font = ImageFont.truetype(NAME_FONT, NAME_SIZE)

    # Vertical layout: stack the quote lines, gap, attribution; centre block
    q_ascent, q_descent = quote_font.getmetrics()
    q_line_h = q_ascent + q_descent
    n_ascent, n_descent = name_font.getmetrics()
    n_line_h = n_ascent + n_descent

    quote_block_h = QUOTE_LINE_GAP * (len(QUOTE_LINES) - 1) + q_line_h
    total_h = quote_block_h + QUOTE_NAME_GAP + n_line_h
    y = (VIDEO_H - total_h) // 2

    # PIL takes RGB; convert BGR → RGB on the fly
    quote_rgb = (QUOTE_BGR[2], QUOTE_BGR[1], QUOTE_BGR[0], 255)
    name_rgb = (NAME_BGR[2], NAME_BGR[1], NAME_BGR[0], 255)

    # Quote lines
    for i, line in enumerate(QUOTE_LINES):
        text_w = int(draw.textlength(line, font=quote_font))
        x = (VIDEO_W - text_w) // 2
        baseline_y = y + i * QUOTE_LINE_GAP
        # PIL anchors text by its top-left; offset by ascent so baseline lands cleanly
        draw.text((x, baseline_y - int(q_ascent * 0.15)), line, fill=quote_rgb, font=quote_font)

    # Attribution
    name_w = int(draw.textlength(NAME_TEXT, font=name_font))
    x = (VIDEO_W - name_w) // 2
    name_y = y + quote_block_h + QUOTE_NAME_GAP
    draw.text((x, name_y - int(n_ascent * 0.15)), NAME_TEXT, fill=name_rgb, font=name_font)

    rgba_np = np.array(rgba)
    return np.dstack(
        [rgba_np[:, :, 2], rgba_np[:, :, 1], rgba_np[:, :, 0], rgba_np[:, :, 3]]
    ).copy()


def composite_full_bgra(canvas: np.ndarray, layer: np.ndarray, alpha: float) -> np.ndarray:
    """Alpha-blend a full-frame BGRA layer at given global alpha onto a BGR canvas."""
    if alpha <= 0.0:
        return canvas
    a = (layer[:, :, 3:4].astype(np.float32) / 255.0) * alpha
    bgr = layer[:, :, :3].astype(np.float32)
    out = canvas.astype(np.float32) * (1.0 - a) + bgr * a
    return np.clip(out, 0, 255).astype(np.uint8)


def quote_alpha(t: float) -> float:
    """Global alpha for the closing Sagan quote layer."""
    if t < T_SILENT_BLACK_END:
        return 0.0
    if t < T_QUOTE_IN_END:
        return smoothstep_scalar((t - T_SILENT_BLACK_END) / (T_QUOTE_IN_END - T_SILENT_BLACK_END))
    if t < T_QUOTE_HOLD_END:
        return 1.0
    if t < T_QUOTE_OUT_END:
        return 1.0 - smoothstep_scalar((t - T_QUOTE_HOLD_END) / (T_QUOTE_OUT_END - T_QUOTE_HOLD_END))
    return 0.0


# ---------------- audio synthesis ----------------

def lowpass_ma(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    kernel = np.ones(k, dtype=np.float32) / k
    return np.convolve(x, kernel, mode="same").astype(np.float32)


def _ahr_env(n_samp: int, attack_samp: int, release_samp: int) -> np.ndarray:
    """Linear attack-hold-release envelope of length n_samp."""
    env = np.ones(n_samp, dtype=np.float32)
    a = min(attack_samp, n_samp // 2)
    r = min(release_samp, n_samp // 2)
    if a > 0:
        env[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32)
    if r > 0:
        env[-r:] *= np.linspace(1.0, 0.0, r, dtype=np.float32)
    return env


def generate_audio(
    rng: np.random.Generator,
    events: list[tuple[float, float, str]],
    sub_bursts: list[tuple[float, float]],
) -> np.ndarray:
    """Fresh audio design.

    Layers:
      1. Static (broadband noise + crackles) — dominant at the start, fades out.
      2. a-flicker tones — dissonant tone, gated on/off by each a-event.
      3. b-flicker tones — clean harmonic tone, gated on/off by each b-event.
      4. Inversion-glitch bursts — sharp digital-noise sound, one per sub-burst.
      5. Final signal — six-voice harmonic drone with detuned beating,
         oscillating middle voice, slow amplitude LFOs. Emerges through the
         dissolve and is the only thing playing during the b-on-black hold.
    """
    n = int(SR * TOTAL_D)
    t = np.arange(n, dtype=np.float64) / SR

    # ============= 1. STATIC =============
    noise = rng.standard_normal(n).astype(np.float32) * 0.55
    noise = lowpass_ma(noise, 3)
    for _ in range(int(15 * TOTAL_D)):
        p = int(rng.integers(0, n - 600))
        L = int(rng.integers(20, 200))
        env = np.exp(-np.linspace(0, 5, L)).astype(np.float32)
        crk = rng.standard_normal(L).astype(np.float32) * float(rng.uniform(0.4, 1.0)) * env
        noise[p:p + L] += crk
    static = np.clip(noise, -1.0, 1.0)

    # ============= 2. & 3. FLICKER TONES =============
    # Each on-segment of length D fires a tone whose envelope is shaped to that
    # segment: 5 ms linear attack at segment start, hold, 12 ms release at end.
    # The tone is on for exactly as long as the image is on — sound = flicker.
    A_TONE_FS = [466.16, 415.30, 554.37, 622.25]    # B♭4, G♯4, C♯5, D♯5 — dissonant
    B_TONE_FS = [659.25, 880.00, 1108.73, 1318.51]  # E5, A5, C♯6, E6 — A-major harmonic

    flicker_a = np.zeros(n, dtype=np.float32)
    flicker_b = np.zeros(n, dtype=np.float32)
    attack_samp = int(0.005 * SR)
    release_samp = int(0.012 * SR)

    for s_t, e_t, ch in events:
        s = int(s_t * SR); e = min(int(e_t * SR), n)
        n_samp = e - s
        if n_samp < 30:
            continue
        local = np.arange(n_samp, dtype=np.float64) / SR
        env = _ahr_env(n_samp, attack_samp, release_samp)
        if ch == "a":
            f = float(rng.choice(A_TONE_FS))
            # Dissonant FM character — slight modulator at fast rate
            mod = 0.35 * np.sin(2 * np.pi * 19.0 * local)
            tone = np.sin(2 * np.pi * f * local + mod)
            flicker_a[s:e] += (tone * env * 0.18).astype(np.float32)
        else:
            f = float(rng.choice(B_TONE_FS))
            # Clean tone — small 2nd-harmonic for warmth
            tone = np.sin(2 * np.pi * f * local) + 0.20 * np.sin(2 * np.pi * 2 * f * local)
            flicker_b[s:e] += (tone * env * 0.18).astype(np.float32)

    # ============= 4. INVERSION GLITCH BURSTS =============
    # One unique digital-noise sound per sub-burst. Sample-and-hold lo-fi noise,
    # 1-bit clipped, plus a high-frequency ring-modulated component.
    inv_glitch = np.zeros(n, dtype=np.float32)
    for s_t, e_t in sub_bursts:
        s = int(s_t * SR); e = min(int(e_t * SR), n)
        n_samp = e - s
        if n_samp < 30:
            continue
        burst = rng.standard_normal(n_samp).astype(np.float32) * 0.6
        hold = int(rng.choice([6, 10, 14, 20]))
        burst = np.repeat(burst[::hold], hold)[:n_samp]
        burst = np.sign(burst) * 0.7                        # 1-bit crush
        local = np.arange(n_samp, dtype=np.float64) / SR
        pitch = float(rng.uniform(2000, 3600))
        ring_mod_f = float(rng.uniform(60, 280))
        ring = np.sin(2 * np.pi * pitch * local) * np.sin(2 * np.pi * ring_mod_f * local) * 0.55
        env = _ahr_env(n_samp, int(0.003 * SR), int(0.008 * SR))
        inv_glitch[s:e] += ((burst + ring) * env * 0.36).astype(np.float32)

    # ============= 5. FINAL HARMONIC OSCILLATING SIGNAL =============
    # Six voices in A-rooted just intonation, with one detuned beating pair,
    # one oscillating middle voice, and slow per-voice amplitude LFOs.
    A1 = 55.0     # sub
    A2 = 110.0    # base
    E4 = 329.63   # fifth above the octave
    A4 = 440.0
    A4_DET = 440.30   # +0.3 Hz beat
    E5 = 659.25   # crown
    MID_LO, MID_HI = 164.81, 220.00   # E3 ↔ A3 oscillation

    # — Sub (A1) gentle vibrato
    sub_vib = 1.0 + 0.002 * np.sin(2 * np.pi * 0.33 * t)
    sub_phase = 2 * np.pi * np.cumsum(A1 * sub_vib) / SR
    sub = np.sin(sub_phase) * 0.16

    # — Low (A2) with 2nd-harmonic overtone
    low_vib = 1.0 + 0.003 * np.sin(2 * np.pi * 0.41 * t)
    low_phase = 2 * np.pi * np.cumsum(A2 * low_vib) / SR
    low = (np.sin(low_phase) + 0.22 * np.sin(2 * low_phase)) * 0.26

    # — Middle (oscillating E3 ↔ A3) — primary "movement" voice
    mid_lfo = 0.5 - 0.5 * np.cos(2 * np.pi * 0.19 * t)
    mid_inst = MID_LO + (MID_HI - MID_LO) * mid_lfo
    mid_phase = 2 * np.pi * np.cumsum(mid_inst) / SR
    mid = (np.sin(mid_phase) + 0.15 * np.sin(2 * mid_phase)) * 0.24

    # — Upper E4
    e4_phase = 2 * np.pi * E4 * t
    upper_e = np.sin(e4_phase) * 0.16

    # — A4 detuned pair (slow audible beating at ~0.3 Hz)
    upper_a1 = np.sin(2 * np.pi * A4 * t) * 0.13
    upper_a2 = np.sin(2 * np.pi * A4_DET * t) * 0.13

    # — Crown E5 with vibrato
    crown_vib = 1.0 + 0.0035 * np.sin(2 * np.pi * 0.27 * t)
    crown_phase = 2 * np.pi * np.cumsum(E5 * crown_vib) / SR
    crown = np.sin(crown_phase) * 0.11

    # Slow per-voice amplitude LFOs at distinct rates so the chord "breathes"
    lfo_a = (0.80 + 0.20 * np.sin(2 * np.pi * 0.083 * t + 1.1)).astype(np.float32)
    lfo_b = (0.78 + 0.22 * np.sin(2 * np.pi * 0.061 * t + 2.4)).astype(np.float32)
    lfo_c = (0.82 + 0.18 * np.sin(2 * np.pi * 0.117 * t + 4.0)).astype(np.float32)

    final = (
        sub * lfo_a
        + low * lfo_a
        + mid * lfo_b
        + upper_e * lfo_c
        + (upper_a1 + upper_a2) * lfo_b
        + crown * lfo_c
    ).astype(np.float32)

    # ============= ENVELOPES =============
    # Static: silence → 1 by T_OPEN_END, full to T_FLICK_END, fades by T_DISSOLVE_END
    static_w = np.where(
        t < T_OPEN_END, smoothstep(t / T_OPEN_END),
        np.where(t < T_FLICK_END, 1.0,
        np.where(t < T_DISSOLVE_END,
                 1.0 - smoothstep((t - T_FLICK_END) / (T_DISSOLVE_END - T_FLICK_END)),
                 0.0))
    ).astype(np.float32)

    # Flicker / glitch sounds: full during flicker, fade with the static
    flicker_w = np.where(
        t < T_FLICK_END, 1.0,
        np.where(t < T_DISSOLVE_END,
                 1.0 - smoothstep((t - T_FLICK_END) / (T_DISSOLVE_END - T_FLICK_END)),
                 0.0)
    ).astype(np.float32)

    # Final signal: faint underbed during flicker → rises to full during dissolve
    # → holds through to master fade. By the hold phase it's all that's playing.
    final_w = np.where(
        t < T_FLICK_START, 0.0,
        np.where(t < T_FLICK_END,
                 0.18 * smoothstep((t - T_FLICK_START) / (T_FLICK_END - T_FLICK_START)),
        np.where(t < T_DISSOLVE_END,
                 0.18 + 0.82 * smoothstep((t - T_FLICK_END) / (T_DISSOLVE_END - T_FLICK_END)),
                 1.0))
    ).astype(np.float32)

    master = np.where(
        t < T_HOLD_END, 1.0,
        np.where(t < T_FADE_END,
                 1.0 - smoothstep((t - T_HOLD_END) / (T_FADE_END - T_HOLD_END)),
                 0.0)
    ).astype(np.float32)

    static_w *= master
    flicker_w *= master
    final_w *= master

    # ============= MIX =============
    mix = (
        static * static_w * 0.55
        + flicker_a * flicker_w
        + flicker_b * flicker_w
        + inv_glitch * flicker_w
        + final * final_w
    )

    # Soft-clip to keep transients tidy without crushing the quiet tails
    mix = np.tanh(mix * 0.92).astype(np.float32) * 0.92
    return mix


def write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


# ---------------- main ----------------

def main() -> int:
    if not A_PATH.exists() or not B_PATH.exists():
        print(f"missing image(s): {A_PATH} / {B_PATH}", file=sys.stderr)
        return 1
    if not shutil.which("ffmpeg"):
        print("ffmpeg is required", file=sys.stderr)
        return 1

    rng_video = np.random.default_rng(SEED)
    rng_audio = np.random.default_rng(SEED + 1)

    a_full = load_bgra(A_PATH)
    b_full = load_bgra(B_PATH)                           # cutout (RMBG-2.0)
    # Sample b's original black background from the source file, not the cutout
    b_bg_source = load_bgr(Path.home() / "Pictures" / "b.png")
    yellow = sample_yellow(a_full)
    black = sample_black(b_bg_source)
    print(f"yellow={yellow.round(1)}  black={black.round(1)}")

    a_layer = fit_to_width(a_full, VIDEO_W)
    b_layer = fit_to_width(b_full, VIDEO_W)
    a_inv = invert_layer(a_layer)
    b_inv = invert_layer(b_layer)

    events = generate_flicker_events(rng_video)
    print(f"flicker schedule ({len(events)} segments):")
    for s, e, c in events:
        print(f"  {s:5.3f}–{e:5.3f}  [{c}]")

    bursts = generate_subflicker_bursts(events, rng_video)
    print(f"sub-flicker bursts ({len(bursts)}):")
    for s, e in bursts:
        print(f"  {s:5.3f}–{e:5.3f}")
    in_burst, inverted = precompute_inversion_table(bursts, rng_video)

    print("building opening sun-scene…")
    sun_scene = build_sun_scene(yellow, np.random.default_rng(SEED + 2))
    print("building closing quote layer…")
    quote_layer = build_quote_layer()
    black_frame = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)

    print("synthesising audio…")
    write_wav(AUDIO_TMP, generate_audio(rng_audio, events, bursts))
    print(f"  wrote {AUDIO_TMP}")

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{VIDEO_W}x{VIDEO_H}", "-r", str(FPS),
        "-i", "-",
        "-i", str(AUDIO_TMP),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "medium", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        str(OUTPUT),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    print(f"rendering {TOTAL_FRAMES} frames…")
    for i in range(TOTAL_FRAMES):
        t = i / FPS

        bg_color = yellow
        a_alpha = 0.0
        b_alpha = 0.0
        use_inv = False

        # --- 0. opening: zoom in on the sun ---
        if t < T_OPEN_END:
            cx, cy, vp_w = opening_viewport(t)
            frame = render_scene_viewport(sun_scene, cx, cy, vp_w)
            proc.stdin.write(frame.tobytes())
            continue

        # --- 5. closing: black + Sagan quote fade ---
        if t >= T_SILENT_BLACK_END:
            frame = black_frame.copy()
            qa = quote_alpha(t)
            if qa > 0.0:
                frame = composite_full_bgra(frame, quote_layer, qa)
            proc.stdin.write(frame.tobytes())
            continue

        # --- 1–4. main pipeline (flicker → dissolve → hold → fade → silent black)
        if t < T_FLICK_END:
            env = smoothstep_scalar((t - T_FLICK_START) / (T_FLICK_END - T_FLICK_START))
            is_on, cur, last = flicker_state(t, events)
            bg_color = yellow if last == "a" else black
            use_inv = bool(in_burst[i] and inverted[i])
            if is_on:
                if cur == "a":
                    a_alpha = env
                else:
                    b_alpha = env

        elif t < T_DISSOLVE_END:
            u = smoothstep_scalar((t - T_FLICK_END) / (T_DISSOLVE_END - T_FLICK_END))
            bg_color = yellow * (1 - u) + black * u
            a_alpha = 1.0 - u
            b_alpha = u

        elif t < T_HOLD_END:
            bg_color = black
            b_alpha = 1.0

        elif t < T_FADE_END:
            u = smoothstep_scalar((t - T_HOLD_END) / (T_FADE_END - T_HOLD_END))
            bg_color = black
            b_alpha = 1.0 - u

        else:
            bg_color = black

        frame = np.broadcast_to(
            bg_color.astype(np.uint8), (VIDEO_H, VIDEO_W, 3)
        ).copy()
        if b_alpha > 0:
            center_paste(frame, b_inv if use_inv else b_layer, b_alpha)
        if a_alpha > 0:
            center_paste(frame, a_inv if use_inv else a_layer, a_alpha)

        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc:
        print(f"ffmpeg exited {rc}", file=sys.stderr)
        return rc

    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
