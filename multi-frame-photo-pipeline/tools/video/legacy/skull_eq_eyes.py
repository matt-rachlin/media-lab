#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Skull on a black background with a graphic-equalizer bar display
rendered inside each eye socket — bars bounce in sync with the audio.

The eye mask is keyed off solid-green #31ff00 painted into the source
PNG.  The audio is composed of pure tones, octave stacks, and slow
sweeps tuned to pleasant intervals (A2 / A3 / A4 / A5 / E4 / E5 …), so
it has a soothing harmonic character without ever forming a melody, and
each section makes the EQ bars look distinctly different."""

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
SKULL_PATH = Path.home() / "GLASS" / "pictures" / "akm-muller-green-eyes.png"
EYE_KEY_BGR = np.array([0, 255, 49], dtype=np.int16)
OUTPUT = PROJECT_DIR / "skull-eq-eyes.mp4"

W, H = 1080, 1920
FPS = 60
DURATION = 11.0
TOTAL_FRAMES = int(round(DURATION * FPS))

SR = 44100
FFT_SIZE = 2048             # bigger FFT for nicer low-end resolution
HOP = 256                   # 172 Hz analysis rate

# Bar configuration
N_BARS = 12
BAR_FREQ_LO = 80.0
BAR_FREQ_HI = 9000.0

# Bar dynamics
ATTACK = 0.35               # how quickly bars rise (0..1; lower=snappier)
RELEASE = 0.62              # how slowly bars fall (close to 1 = slow)
PEAK_DECAY = 0.988          # peak-hold decay per frame
BAR_MAX_FRAC = 0.75         # bar at full magnitude reaches 75 % of eye height

# Display
BG_COLOR = (0, 0, 0)
SKULL_DISPLAY_W = 1040
BAR_BORDER = 1


# -------------------------------------------------------------------------
# Audio
# -------------------------------------------------------------------------

def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def make_audio() -> np.ndarray:
    """Pleasant, non-melodic composition packed with fast EQ-visible events:
    quick sweeps, chord stabs, percussive pulses, ping-pongs, harmonic
    stacks.  All tones are sines on consonant intervals (A2/E/A/E/A …)
    so the harmony stays soothing."""
    n = int(DURATION * SR)
    t_global = np.arange(n) / SR
    out = np.zeros(n, dtype=np.float32)

    def sine(freq, start, end, amp, attack=0.05, release=0.15, vibrato_hz=0.0, vibrato_depth=0.0):
        i0 = int(start * SR); i1 = int(end * SR)
        if i1 <= i0:
            return
        seg_t = np.arange(i1 - i0) / SR
        f_inst = freq + (vibrato_depth * np.sin(2 * np.pi * vibrato_hz * seg_t) if vibrato_hz else 0.0)
        phase = 2 * np.pi * np.cumsum(np.broadcast_to(f_inst, seg_t.shape)) / SR
        env = np.ones_like(seg_t)
        a_n = int(attack * SR); r_n = int(release * SR)
        if a_n > 0:
            env[:a_n] *= smoothstep(np.arange(a_n) / a_n)
        if r_n > 0:
            env[-r_n:] *= smoothstep(1.0 - np.arange(r_n) / r_n)
        out[i0:i1] += amp * np.sin(phase) * env

    def sweep(f0, f1, start, end, amp, log=True, env_shape="hann"):
        i0 = int(start * SR); i1 = int(end * SR)
        if i1 <= i0:
            return
        seg_t = np.arange(i1 - i0) / SR
        p = seg_t / max(seg_t[-1], 1e-6)
        freq = (f0 * (f1 / f0) ** p) if log else (f0 + (f1 - f0) * p)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        if env_shape == "hann":
            env = np.sin(np.pi * p)
        elif env_shape == "exp":
            env = np.exp(-p * 4.0)
        else:
            env = np.ones_like(p)
        out[i0:i1] += amp * np.sin(phase) * env

    def stab(freqs, start, dur, amp, decay=12.0):
        """Percussive chord stab: pluck-like decay on every partial."""
        i0 = int(start * SR); i1 = int((start + dur) * SR)
        seg_t = np.arange(i1 - i0) / SR
        env = np.exp(-seg_t * decay)
        for f in freqs:
            out[i0:i1] += amp * np.sin(2 * np.pi * f * seg_t) * env

    # ------------------------- always-on bass drone -------------------------
    # A2 root drone (slight detune wobble); fades in and out so it doesn't
    # dominate the EQ at the edges.
    sine(110.0, 0.0, DURATION, 0.18, attack=0.6, release=1.0,
         vibrato_hz=0.6, vibrato_depth=1.2)

    # ------------------------- 0.0–1.6  intro race-up -----------------------
    sweep(70.0, 4800.0, 0.10, 0.70, amp=0.32, log=True)       # FAST race up
    stab([330, 440, 660, 880, 1320],     0.75, 0.55, amp=0.16, decay=8.0)
    sweep(5200.0, 90.0, 1.05, 1.55, amp=0.28, log=True)       # FAST race down

    # ------------------------- 1.6–3.4  rhythmic popcorn --------------------
    # Pulses at different bands, each hits independently so individual EQ
    # bars pop in rhythm.  Rates are slightly different so the pattern is
    # constantly shifting (non-periodic, but feels pulsing).
    popcorn = [
        (165.0, 3.7, 0.00),    # E3-ish low
        (330.0, 4.3, 0.12),    # E4
        (660.0, 5.1, 0.24),    # E5
        (880.0, 5.9, 0.36),    # A5
        (1760.0, 6.7, 0.07),   # A6
        (2640.0, 7.3, 0.21),
    ]
    for f, rate, off in popcorn:
        i0 = int(1.7 * SR); i1 = int(3.5 * SR)
        seg_t = np.arange(i1 - i0) / SR
        pulse = np.maximum(0.0, np.sin(2 * np.pi * rate * (seg_t + off))) ** 6
        out[i0:i1] += 0.12 * np.sin(2 * np.pi * f * seg_t) * pulse

    # ------------------------- 3.4–4.6  triplet zipper-ups -------------------
    # Three quick rising sweeps in succession — bars race up, race up, race up.
    sweep(150.0, 3200.0, 3.45, 3.85, amp=0.22, log=True)
    sweep(150.0, 3600.0, 3.85, 4.20, amp=0.22, log=True)
    sweep(150.0, 4200.0, 4.20, 4.60, amp=0.22, log=True)

    # Soft impact stab at the top of the third sweep — full chord bloom.
    stab([220, 330, 440, 660, 880, 1320, 1760], 4.55, 1.2, amp=0.10, decay=4.0)

    # ------------------------- 4.6–6.0  octave hopper ------------------------
    # Single tone jumping between consonant octaves & fifths every 110 ms;
    # one EQ bar lights up at a time, in seemingly random order.
    hop_freqs = [220, 1320, 440, 660, 1760, 880, 330, 2640, 220, 1100, 660, 440, 1760, 220]
    hop_dt = 0.10
    for i, f in enumerate(hop_freqs):
        t0 = 4.65 + i * hop_dt
        sine(f, t0, t0 + hop_dt * 0.9, 0.18, attack=0.008, release=0.06)

    # ------------------------- 6.0–7.6  ping-pong sweeps ---------------------
    # Two parallel sweeps moving in opposite directions — bars sweep both ways.
    sweep(200.0, 3000.0, 6.05, 6.85, amp=0.18, log=True)
    sweep(3000.0, 200.0, 6.05, 6.85, amp=0.18, log=True)
    sweep(150.0, 4400.0, 6.85, 7.55, amp=0.18, log=True)
    sweep(4400.0, 150.0, 6.85, 7.55, amp=0.18, log=True)

    # ------------------------- 7.6–9.0  tremolo stack ------------------------
    # All octaves at once with a fast 8 Hz tremolo — every bar flutters.
    tremolo_rate = 8.0
    for f in [110, 220, 440, 880, 1760, 3520]:
        i0 = int(7.55 * SR); i1 = int(9.0 * SR)
        seg_t = np.arange(i1 - i0) / SR
        trem = 0.5 + 0.5 * np.sin(2 * np.pi * tremolo_rate * seg_t)
        env = np.sin(np.pi * seg_t / (seg_t[-1] if seg_t[-1] > 0 else 1.0))
        out[i0:i1] += 0.07 * np.sin(2 * np.pi * f * seg_t) * trem * env

    # ------------------------- 9.0–10.5  whooshing finale --------------------
    # Two more rapid ping-pongs, then a slow big sweep to bring it home.
    sweep(120.0, 5500.0, 9.05, 9.45, amp=0.22, log=True)
    sweep(5500.0, 120.0, 9.45, 9.85, amp=0.22, log=True)
    sweep(220.0, 4400.0, 9.85, 10.85, amp=0.22, log=True)

    # Final big consonant bloom — every bar lights up at the very end.
    stab([110, 220, 330, 440, 660, 880, 1320, 1760, 2640, 3520],
         10.55, 0.45, amp=0.08, decay=5.0)

    # Anti-click fades + soft normalisation.
    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out *= 0.82 / peak
    fade = int(0.05 * SR)
    out[:fade]  *= np.linspace(0, 1, fade)
    out[-fade:] *= np.linspace(1, 0, fade)
    return out.astype(np.float32)


# -------------------------------------------------------------------------
# Spectrogram → bar magnitudes per frame
# -------------------------------------------------------------------------

def compute_spectrogram(audio: np.ndarray) -> np.ndarray:
    n_frames = max(0, (len(audio) - FFT_SIZE) // HOP + 1)
    spec = np.zeros((FFT_SIZE // 2 + 1, n_frames), dtype=np.float32)
    window = np.hanning(FFT_SIZE).astype(np.float32)
    for i in range(n_frames):
        seg = audio[i * HOP:i * HOP + FFT_SIZE]
        spec[:, i] = np.abs(np.fft.rfft(seg * window))
    return spec


def build_bar_bins():
    """Per-bar (lo_bin, hi_bin) ranges over the rfft output."""
    centres = np.logspace(np.log10(BAR_FREQ_LO), np.log10(BAR_FREQ_HI), N_BARS)
    edges = np.sqrt(centres[:-1] * centres[1:])
    edges = np.concatenate([[BAR_FREQ_LO * 0.7], edges, [BAR_FREQ_HI * 1.4]])
    bin_per_hz = (FFT_SIZE / 2) / (SR / 2)
    ranges = []
    for i in range(N_BARS):
        lo = int(edges[i] * bin_per_hz)
        hi = max(lo + 1, int(edges[i + 1] * bin_per_hz))
        hi = min(hi, FFT_SIZE // 2)
        ranges.append((lo, hi))
    return ranges, centres


def magnitudes_for_frame(spec: np.ndarray, audio_t: float, bin_ranges) -> np.ndarray:
    idx = int(audio_t * SR / HOP)
    idx = max(0, min(spec.shape[1] - 1, idx))
    col = spec[:, idx]
    mags = np.zeros(N_BARS, dtype=np.float32)
    for i, (lo, hi) in enumerate(bin_ranges):
        mags[i] = float(col[lo:hi].max()) if hi > lo else 0.0
    # Log compression for readable dynamic range.
    mags = np.log1p(mags * 70.0) / 5.5
    return np.clip(mags, 0.0, 1.0)


# -------------------------------------------------------------------------
# Skull + eye mask via #31ff00 key
# -------------------------------------------------------------------------

def load_skull_and_eyes():
    pil = Image.open(SKULL_PATH).convert("RGBA")
    src = np.array(pil)
    bgr = src[:, :, [2, 1, 0]].astype(np.uint8)
    alpha = src[:, :, 3]

    diff = np.abs(bgr.astype(np.int16) - EYE_KEY_BGR)
    key = ((diff[:, :, 0] < 40) & (diff[:, :, 1] < 40) & (diff[:, :, 2] < 60)
           & (alpha > 64)).astype(np.uint8) * 255
    key = cv2.dilate(key, np.ones((3, 3), np.uint8), iterations=2)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(key, 8)
    cands = []
    for lab in range(1, n_labels):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area >= 1000:
            cands.append((lab, area))
    cands.sort(key=lambda c: -c[1])
    if len(cands) < 2:
        raise RuntimeError(f"only found {len(cands)} green eye blobs")
    eye_labels = [cands[0][0], cands[1][0]]

    clean_mask = np.zeros_like(key)
    eyes = []
    for lab in eye_labels:
        clean_mask[labels == lab] = 255
        x, y, w, h, _ = stats[lab]
        cx, cy = centroids[lab]
        eyes.append({"bbox": (int(x), int(y), int(w), int(h)),
                     "center": (int(cx), int(cy))})
    eyes.sort(key=lambda e: e["center"][0])
    return bgr, alpha, clean_mask, eyes


def resize_skull(bgr, alpha, mask, eyes, target_w):
    sh, sw = bgr.shape[:2]
    scale = target_w / sw
    new_w = target_w
    new_h = int(sh * scale)
    bgr_r = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    alpha_r = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_AREA)
    mask_r = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    eyes_r = []
    for e in eyes:
        x, y, w, h = e["bbox"]
        cx, cy = e["center"]
        eyes_r.append({"bbox": (int(x * scale), int(y * scale),
                                int(w * scale), int(h * scale)),
                       "center": (int(cx * scale), int(cy * scale))})
    return bgr_r, alpha_r, mask_r, eyes_r


# -------------------------------------------------------------------------
# EQ bar rendering
# -------------------------------------------------------------------------

def build_bar_gradient(height: int) -> np.ndarray:
    """Returns (height, 3) BGR gradient: green at bottom → yellow → red at top."""
    p = np.linspace(1.0, 0.0, height)              # 1 at top, 0 at bottom
    g = np.where(p < 0.5, 255, ((1 - p) * 2 * 255)).astype(np.uint8)
    r = np.where(p < 0.5, (p * 2 * 255), 255).astype(np.uint8)
    b = np.zeros(height, dtype=np.uint8)
    return np.stack([b, g, r], axis=-1)            # (height, 3)


def draw_eq(eq_img: np.ndarray, mags: np.ndarray, peaks: np.ndarray,
            gradient_full: np.ndarray) -> None:
    """Paint bars + peak holds into a fresh BGR canvas."""
    h, w = eq_img.shape[:2]
    eq_img[:] = (8, 8, 8)
    n = len(mags)
    bar_slot = w / n
    bar_w = max(2, int(bar_slot * 0.75))
    bar_gap = max(0, int((bar_slot - bar_w) / 2))

    max_h = max(1, int(h * BAR_MAX_FRAC))
    for i in range(n):
        x = int(i * bar_slot) + bar_gap
        x2 = x + bar_w
        bar_h = max(1, int(mags[i] * max_h))
        # Gradient column for this bar — clipped to its height; broadcast over width.
        col = gradient_full[h - bar_h:, :]              # (bar_h, 3)
        eq_img[h - bar_h:, x:x2] = col[:, None, :]      # (bar_h, 1, 3) → (bar_h, bar_w, 3)
        # Peak-hold tick
        peak_h = int(peaks[i] * max_h)
        if peak_h > bar_h + 2:
            py = max(0, h - peak_h)
            eq_img[py:py + 3, x:x2] = (240, 240, 250)


# -------------------------------------------------------------------------
# Frame composition
# -------------------------------------------------------------------------

def render_frame(t, audio_spec, skull_bgr, skull_alpha, eye_mask, eyes,
                 skull_pos, bin_ranges, smoothed, peaks, gradient_cache):
    frame = np.full((H, W, 3), BG_COLOR, dtype=np.uint8)

    # Composite skull (alpha)
    sx, sy = skull_pos
    sh, sw = skull_bgr.shape[:2]
    fx1, fy1 = max(0, sx), max(0, sy)
    fx2, fy2 = min(W, sx + sw), min(H, sy + sh)
    if fx2 > fx1 and fy2 > fy1:
        cx1, cy1 = fx1 - sx, fy1 - sy
        cx2 = cx1 + (fx2 - fx1); cy2 = cy1 + (fy2 - fy1)
        sp = skull_bgr[cy1:cy2, cx1:cx2].astype(np.float32)
        a = skull_alpha[cy1:cy2, cx1:cx2, None].astype(np.float32) / 255.0
        reg = frame[fy1:fy2, fx1:fx2].astype(np.float32)
        frame[fy1:fy2, fx1:fx2] = np.clip(sp * a + reg * (1 - a), 0, 255).astype(np.uint8)

    # Per-frame bar magnitudes (smoothed)
    raw = magnitudes_for_frame(audio_spec, t, bin_ranges)
    rising = raw > smoothed
    smoothed[rising]  = smoothed[rising]  * ATTACK  + raw[rising]  * (1 - ATTACK)
    smoothed[~rising] = smoothed[~rising] * RELEASE + raw[~rising] * (1 - RELEASE)
    np.maximum(peaks * PEAK_DECAY, smoothed, out=peaks)

    # Paint EQ into each eye
    for e in eyes:
        ex, ey, ew, eh = e["bbox"]
        gx1, gy1 = ex + sx, ey + sy
        gx2, gy2 = gx1 + ew, gy1 + eh
        cx1f, cy1f = max(0, gx1), max(0, gy1)
        cx2f, cy2f = min(W, gx2), min(H, gy2)
        if cx2f <= cx1f or cy2f <= cy1f:
            continue

        # Cache the gradient column for this eye height — avoids per-frame rebuild.
        if eh not in gradient_cache:
            gradient_cache[eh] = build_bar_gradient(eh)
        gradient = gradient_cache[eh]

        eq_img = np.empty((eh, ew, 3), dtype=np.uint8)
        draw_eq(eq_img, smoothed, peaks, gradient)

        sub_mask = eye_mask[ey:ey + eh, ex:ex + ew] > 128
        ox1 = cx1f - gx1; oy1 = cy1f - gy1
        ox2 = ox1 + (cx2f - cx1f); oy2 = oy1 + (cy2f - cy1f)
        region = frame[cy1f:cy2f, cx1f:cx2f]
        m = sub_mask[oy1:oy2, ox1:ox2]
        if m.any():
            region[m] = eq_img[oy1:oy2, ox1:ox2][m]

    return frame


# -------------------------------------------------------------------------
# WAV writer
# -------------------------------------------------------------------------

def write_wav(path: Path, audio: np.ndarray) -> None:
    a16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(a16.tobytes())


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main() -> int:
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH", file=sys.stderr); return 1
    if not SKULL_PATH.exists():
        print(f"missing skull: {SKULL_PATH}", file=sys.stderr); return 1

    print("loading + masking skull…")
    bgr_src, alpha_src, mask_src, eyes_src = load_skull_and_eyes()
    print(f"  source skull: {bgr_src.shape[1]}x{bgr_src.shape[0]}")
    for i, e in enumerate(eyes_src):
        print(f"  eye {i}: bbox={e['bbox']}  center={e['center']}")

    bgr, alpha, mask, eyes = resize_skull(bgr_src, alpha_src, mask_src, eyes_src,
                                          SKULL_DISPLAY_W)
    sh, sw = bgr.shape[:2]
    skull_x = (W - sw) // 2
    skull_y = (H - sh) // 2
    print(f"  display skull: {sw}x{sh}  pos=({skull_x},{skull_y})")
    for i, e in enumerate(eyes):
        print(f"  display eye {i}: bbox={e['bbox']}  center={e['center']}")

    print("generating audio…")
    audio = make_audio()
    print(f"  length {len(audio) / SR:.2f}s  peak {float(np.max(np.abs(audio))):.3f}")

    print("computing spectrogram…")
    spec = compute_spectrogram(audio)
    bin_ranges, centres = build_bar_bins()
    print(f"  bar centres (Hz): {', '.join(f'{c:.0f}' for c in centres)}")

    smoothed = np.zeros(N_BARS, dtype=np.float32)
    peaks    = np.zeros(N_BARS, dtype=np.float32)
    gradient_cache: dict[int, np.ndarray] = {}

    with tempfile.TemporaryDirectory(prefix="speceq-", dir="/tmp/claude") as tmpdir:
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
            frame = render_frame(t, spec, bgr, alpha, mask, eyes,
                                 (skull_x, skull_y), bin_ranges,
                                 smoothed, peaks, gradient_cache)
            proc.stdin.write(frame.tobytes())
            if fi % 60 == 0:
                print(f"  frame {fi:>4}/{TOTAL_FRAMES}  t={t:5.2f}s")
        proc.stdin.close()
        rc = proc.wait()
        if rc:
            print(f"ffmpeg exited {rc}", file=sys.stderr); return rc

    sz = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"wrote {OUTPUT}  ({sz:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
