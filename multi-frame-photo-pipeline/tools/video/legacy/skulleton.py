#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
# ]
# ///
"""SKULLETON flicker video.

Base layer toggles between color.png and uv.png at random intervals.
Inverted overlays flicker on top at random intervals.  When an inverted is on,
33% chance the left half is alpha-masked (so the base shows through there),
33% right half, 34% no mask.  All timings random.
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent / "SKULLETON"
COLOR_FILE = SRC_DIR / "color.png"
UV_FILE = SRC_DIR / "uv.png"
COLOR_INV_FILE = SRC_DIR / "color-inverted.png"
UV_INV_FILE = SRC_DIR / "uv-inverted.png"

OUT = Path(__file__).resolve().parent / "skulleton.mp4"

# Output canvas — Instagram reel format.
W, H = 1080, 1920
FPS = 30
DURATION = 15.0

# Timing ranges (seconds).
BASE_MIN, BASE_MAX = 0.35, 2.2          # how long color or uv is held
DIFFUSE_DUR = 1.2                        # very-slow crossfade between color and uv
FLICK_GAP_MIN, FLICK_GAP_MAX = 0.01, 0.035  # gap between inverted flickers (within a cluster)
FLICK_ON_MIN, FLICK_ON_MAX = 0.015, 0.04    # length of each inverted flicker
# Flickers come in bursts.  CLUSTER_ON = burst length, CLUSTER_OFF = quiet gap.
CLUSTER_ON_MIN, CLUSTER_ON_MAX = 0.15, 1.2
CLUSTER_OFF_MIN, CLUSTER_OFF_MAX = 0.35, 2.0
MASK_LEFT_PROB = 0.40
MASK_RIGHT_PROB = 0.40                       # remainder → no mask
# Gradient mask: alpha ramps from 0 at the far edge to 1 a little past the
# centre line.  The "little past" amount is a fraction of half the width.
MASK_OVERSHOOT_FRAC = 0.18                   # 0 = stops exactly at centre

# Audio
SR = 44100
HUM_FUND_HZ = 73.0                           # uv hum fundamental
EERIE_CENTER_HZ = 380.0                      # continuous tone centre
EERIE_VIBRATO_HZ = 0.31
EERIE_VIBRATO_DEPTH = 18.0
EERIE_DRIFT_HZ = 0.07
EERIE_DRIFT_DEPTH = 40.0
CLICK_LEN_S = 0.020
MASTER_GAIN = 0.28                           # master volume — just a little audible
SEED = 20260522


def load_bgr_on_black(path: Path, w: int, h: int) -> np.ndarray:
    """Load PNG (with optional alpha), composite on black, fit-by-height and
    crop the left/right evenly to (w, h).  If the scaled height is off by a
    pixel, trim/pad from the top so the bottom alignment stays put."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32) * a
        img = rgb.astype(np.uint8)
    else:
        img = img[:, :, :3]
    sh, sw = img.shape[:2]
    scale = h / sh
    new_h = h
    new_w = int(round(sw * scale))
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    # Crop or pad horizontally to width w, evenly from both sides.
    if new_w >= w:
        margin = new_w - w
        left = margin // 2
        img = img[:, left:left + w]
    else:
        pad = w - new_w
        l = pad // 2
        canvas = np.zeros((new_h, w, 3), dtype=np.uint8)
        canvas[:, l:l + new_w] = img
        img = canvas
    # Vertical sanity — should be exact, but trim/pad from the top if not.
    if img.shape[0] > h:
        img = img[img.shape[0] - h:]
    elif img.shape[0] < h:
        extra = h - img.shape[0]
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[extra:] = img
        img = canvas
    return img


def build_base_schedule(rng: np.random.Generator) -> list[tuple[float, float, str]]:
    """List of (start, end, mode) covering [0, DURATION].  Starts with 'color'."""
    schedule = []
    t = 0.0
    mode = "color"
    while t < DURATION:
        dur = float(rng.uniform(BASE_MIN, BASE_MAX))
        schedule.append((t, min(DURATION, t + dur), mode))
        t += dur
        mode = "uv" if mode == "color" else "color"
    return schedule


def build_flicker_schedule(rng: np.random.Generator) -> tuple[list[tuple[float, float, str]], int]:
    """List of (start, end, mask) where mask ∈ {'left','right','none'}.
    Flickers only fire inside random burst windows; quiet gaps between bursts.
    Returns (flickers, n_clusters).
    """
    flickers: list[tuple[float, float, str]] = []
    t = 0.0
    # Start with a quiet gap so the opening isn't immediately flickering.
    t += float(rng.uniform(CLUSTER_OFF_MIN, CLUSTER_OFF_MAX))
    n_clusters = 0
    while t < DURATION:
        cluster_end = min(DURATION, t + float(rng.uniform(CLUSTER_ON_MIN, CLUSTER_ON_MAX)))
        n_clusters += 1
        # Fire flickers inside this cluster window.
        while t < cluster_end:
            on = float(rng.uniform(FLICK_ON_MIN, FLICK_ON_MAX))
            r = rng.random()
            if r < MASK_LEFT_PROB:
                mask = "left"
            elif r < MASK_LEFT_PROB + MASK_RIGHT_PROB:
                mask = "right"
            else:
                mask = "none"
            flickers.append((t, min(cluster_end, t + on), mask))
            t += on + float(rng.uniform(FLICK_GAP_MIN, FLICK_GAP_MAX))
        # Quiet gap until next cluster.
        t += float(rng.uniform(CLUSTER_OFF_MIN, CLUSTER_OFF_MAX))
    return flickers, n_clusters


def mode_at(schedule: list[tuple[float, float, str]], t: float) -> str:
    for s, e, m in schedule:
        if s <= t < e:
            return m
    return schedule[-1][2] if schedule else "color"


def synth_audio(flickers: list[tuple[float, float, str]],
                alpha_seq: np.ndarray,
                total_frames: int,
                fps: int,
                duration: float,
                seed: int) -> tuple[np.ndarray, int]:
    """Three-layer audio: (1) continuous eerie modulated tone, (2) low hum
    whose amplitude tracks uv-presence (1 - alpha), (3) percussive clicks at
    the start of every inverted-flicker."""
    n = int(round(duration * SR))
    t = np.arange(n, dtype=np.float64) / SR

    # --- Layer 1: continuous eerie tone -----------------------------------
    drift = EERIE_DRIFT_DEPTH * np.sin(2 * np.pi * EERIE_DRIFT_HZ * t)
    vib = EERIE_VIBRATO_DEPTH * np.sin(2 * np.pi * EERIE_VIBRATO_HZ * t)
    freq_a = EERIE_CENTER_HZ + vib + drift
    freq_b = EERIE_CENTER_HZ * 1.0067 + vib + drift
    phase_a = 2 * np.pi * np.cumsum(freq_a) / SR
    phase_b = 2 * np.pi * np.cumsum(freq_b) / SR
    eerie = 0.5 * (np.sin(phase_a) + np.sin(phase_b))
    trem = 0.55 + 0.45 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.27 * t + 0.4))
    eerie *= trem
    eerie *= 0.025

    # --- Layer 2: uv-presence hum -----------------------------------------
    frames_t = np.arange(total_frames) / fps
    alpha_at_sample = np.interp(t, frames_t, alpha_seq)
    uv_pres = np.clip(1.0 - alpha_at_sample, 0.0, 1.0) ** 1.3
    f = HUM_FUND_HZ
    hum = (
        np.sin(2 * np.pi * f * t)
        + 0.85 * np.sin(2 * np.pi * (f + 1.7) * t)
        + 0.40 * np.sin(2 * np.pi * (f * 0.5) * t)
        + 0.35 * np.sin(2 * np.pi * (f * 2) * t)
        + 0.18 * np.sin(2 * np.pi * (f * 3) * t)
    )
    # Subtle slow rumble modulation on top.
    rumble = 0.7 + 0.3 * np.sin(2 * np.pi * 0.19 * t + 0.3)
    hum *= rumble * uv_pres * 0.13

    # --- Layer 3: flicker clicks ------------------------------------------
    # Softer, wood-block-like ticks: low-mid tone with a quick attack ramp
    # (no hard transient) and gentler exponential decay, plus a touch of
    # low-passed noise for texture.
    clicks = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(seed + 1)
    click_len = int(CLICK_LEN_S * SR)
    attack_len = max(2, int(0.002 * SR))
    base_env = np.empty(click_len, dtype=np.float64)
    base_env[:attack_len] = np.linspace(0.0, 1.0, attack_len)
    base_env[attack_len:] = np.exp(-np.linspace(0.0, 5.5, click_len - attack_len))
    smooth_k = np.ones(7) / 7.0  # gentle low-pass on noise
    for s, _e, _mask in flickers:
        i = int(round(s * SR))
        if i >= n:
            continue
        end = min(n, i + click_len)
        ln = end - i
        env = base_env[:ln]
        f_click = float(rng.uniform(280.0, 620.0))
        tone = np.sin(2 * np.pi * f_click * np.arange(ln) / SR)
        noise = rng.uniform(-1.0, 1.0, ln)
        if ln >= len(smooth_k):
            noise = np.convolve(noise, smooth_k, mode="same")
        click = (0.85 * tone + 0.18 * noise) * env
        amp = float(rng.uniform(0.04, 0.09))
        clicks[i:end] += click * amp

    audio = (eerie + hum + clicks) * MASTER_GAIN
    peak = float(np.max(np.abs(audio)))
    if peak > 0.98:
        audio *= 0.98 / peak
    return audio.astype(np.float32), SR


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    a16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(a16.tobytes())


def build_alpha_sequence(schedule: list[tuple[float, float, str]],
                          total_frames: int, fps: int, diffuse_dur: float) -> np.ndarray:
    """Per-frame alpha in [0,1] where 1=color, 0=uv.  Starts as the step
    function defined by `schedule`, then convolved with a Hann window of
    length ≈ diffuse_dur seconds to produce smooth crossfades."""
    target = np.zeros(total_frames, dtype=np.float32)
    for s, e, m in schedule:
        i0 = max(0, int(round(s * fps)))
        i1 = min(total_frames, int(round(e * fps)))
        target[i0:i1] = 1.0 if m == "color" else 0.0
    k_len = max(3, int(round(diffuse_dur * fps)) | 1)  # odd length
    kernel = np.hanning(k_len).astype(np.float32)
    kernel /= kernel.sum()
    pad = k_len // 2
    padded = np.pad(target, pad, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def flicker_at(flickers: list[tuple[float, float, str]], t: float) -> str | None:
    for s, e, m in flickers:
        if s <= t < e:
            return m
    return None


def main() -> int:
    rng = np.random.default_rng(SEED)
    print("loading images...")
    color = load_bgr_on_black(COLOR_FILE, W, H)
    uv = load_bgr_on_black(UV_FILE, W, H)
    cinv = load_bgr_on_black(COLOR_INV_FILE, W, H)
    uinv = load_bgr_on_black(UV_INV_FILE, W, H)

    base = build_base_schedule(rng)
    flickers, n_clusters = build_flicker_schedule(rng)
    print(f"  base segments: {len(base)}  "
          f"clusters: {n_clusters}  inverted flickers: {len(flickers)}")
    n_left = sum(1 for *_, m in flickers if m == "left")
    n_right = sum(1 for *_, m in flickers if m == "right")
    n_none = sum(1 for *_, m in flickers if m == "none")
    print(f"  masks  left={n_left}  right={n_right}  none={n_none}")

    # Mask arrays.  Where mask==1 the inverted is fully visible; where mask==0
    # the base shows through (inverted fully alpha-masked).  Each L/R mask is a
    # linear ramp from 0 at the far edge to 1 a little past the centre.
    half = W // 2
    ramp_end = half + int(round(half * MASK_OVERSHOOT_FRAC))
    xs = np.arange(W, dtype=np.float32)
    left_1d = np.clip(xs / ramp_end, 0.0, 1.0)              # 0 at x=0
    right_1d = np.clip((W - 1 - xs) / ramp_end, 0.0, 1.0)   # 0 at x=W-1
    mask_left = np.broadcast_to(left_1d[None, :, None], (H, W, 1)).astype(np.float32)
    mask_right = np.broadcast_to(right_1d[None, :, None], (H, W, 1)).astype(np.float32)
    mask_full = np.ones((H, W, 1), dtype=np.float32)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "fast", "-crf", "20",
        "-movflags", "+faststart",
        str(OUT),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    total = int(round(DURATION * FPS))
    print(f"rendering {total} frames @ {FPS} fps  "
          f"(diffuse {DIFFUSE_DUR:.2f}s)...")
    color_f = color.astype(np.float32)
    uv_f = uv.astype(np.float32)
    cinv_f = cinv.astype(np.float32)
    uinv_f = uinv.astype(np.float32)
    alpha_seq = build_alpha_sequence(base, total, FPS, DIFFUSE_DUR)
    for fi in range(total):
        t = fi / FPS
        a = float(alpha_seq[fi])
        base_img = color_f * a + uv_f * (1.0 - a)
        flick = flicker_at(flickers, t)
        if flick is None:
            frame = base_img
        else:
            # Match the inverted to the current diffuse blend, so during a
            # crossfade the flicker also crossfades from color-inv to uv-inv.
            inv = cinv_f * a + uinv_f * (1.0 - a)
            if flick == "left":
                m = mask_left
            elif flick == "right":
                m = mask_right
            else:
                m = mask_full
            frame = inv * m + base_img * (1.0 - m)
        proc.stdin.write(np.clip(frame, 0, 255).astype(np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()

    # ---- audio ----
    print("synthesising audio...")
    audio, sr = synth_audio(flickers, alpha_seq, total, FPS, DURATION, SEED)
    wav_path = OUT.with_suffix(".wav")
    write_wav(wav_path, audio, sr)
    silent = OUT.with_name(OUT.stem + ".silent.mp4")
    OUT.replace(silent)
    print(f"muxing audio into {OUT.name}...")
    subprocess.run(
        ["ffmpeg", "-y",
         "-i", str(silent), "-i", str(wav_path),
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-shortest", str(OUT)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    silent.unlink()
    wav_path.unlink()

    sz = OUT.stat().st_size / (1024 * 1024)
    print(f"wrote {OUT}  ({sz:.1f} MB, {DURATION:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
