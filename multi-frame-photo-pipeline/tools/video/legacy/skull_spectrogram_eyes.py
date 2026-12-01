#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Skull on a black background with a live spectrogram of the audio
rendered inside each eye socket.

The audio is synthesised from scratch (chirps, FM, harmonic stacks,
bass drone, arpeggio) with each section chosen so it leaves an obvious
visual signature on the spectrogram — the viewer can hear a chirp and
literally see the diagonal line sweep through the eye."""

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
# The eye sockets in this image have been painted solid #31ff00 (BGR 0,255,49).
EYE_KEY_BGR = np.array([0, 255, 49], dtype=np.int16)
OUTPUT = PROJECT_DIR / "skull-spectrogram-eyes.mp4"

W, H = 1080, 1920
FPS = 60
DURATION = 10.0
TOTAL_FRAMES = int(round(DURATION * FPS))

SR = 44100
FFT_SIZE = 1024
HOP = 128                  # 87.5 % overlap → smooth scrolling

DISPLAY_FREQ_LO = 60.0     # Hz at the bottom of the eye display
DISPLAY_FREQ_HI = 6000.0   # Hz at the top of the eye display
LOOKBACK_SEC = 1.6         # how much past audio is visible in the eye

BG_COLOR = (0, 0, 0)
SKULL_DISPLAY_W = 1040     # rendered skull width


# -------------------------------------------------------------------------
# Audio synthesis — designed for clear spectrogram signatures
# -------------------------------------------------------------------------

def audio_segment(t_start, t_end, freq_fn, amp=1.0, env=None) -> np.ndarray:
    """Render one segment.  freq_fn(local_t) → instantaneous freq (Hz).
    env(local_t) → amplitude envelope ∈ [0,1].  Returns a stream of length
    n = (t_end-t_start)*SR placed in a zero array of total audio length."""
    n_total = int(DURATION * SR)
    out = np.zeros(n_total, dtype=np.float32)
    i0 = int(t_start * SR)
    i1 = int(t_end * SR)
    if i1 <= i0:
        return out
    local_t = (np.arange(i1 - i0) / SR)
    freq = freq_fn(local_t)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    sig = np.sin(phase)
    if env is None:
        # Default hann-shaped envelope
        seg_len = i1 - i0
        e = np.sin(np.pi * np.arange(seg_len) / seg_len)
    else:
        e = env(local_t)
    out[i0:i1] = sig * e * amp
    return out


def make_audio() -> np.ndarray:
    """Compose the 10 s audio.  Sections layered to keep things lively."""
    n_total = int(DURATION * SR)
    out = np.zeros(n_total, dtype=np.float32)

    # Bass drone — slow detuning 70 → 110 Hz, gentle vibrato.
    t = np.arange(n_total) / SR
    bass_base = 70 + 40 * (t / DURATION)                   # 70→110
    bass_freq = bass_base + 3 * np.sin(2 * np.pi * 0.7 * t)
    bass_phase = 2 * np.pi * np.cumsum(bass_freq) / SR
    bass_env = np.minimum(np.clip(t / 1.0, 0, 1),
                          np.clip((DURATION - 0.3 - t) / 1.0, 0, 1))
    out += 0.28 * np.sin(bass_phase) * bass_env

    # Rising chirp 120 → 2000 Hz (a clear up-diagonal).
    out += audio_segment(
        0.8, 2.6,
        freq_fn=lambda lt: 120.0 + (2000.0 - 120.0) * (lt / 1.8),
        amp=0.32,
    )

    # Descending chirp 5000 → 600 Hz (down-diagonal).
    out += audio_segment(
        2.4, 4.0,
        freq_fn=lambda lt: 5000.0 + (600.0 - 5000.0) * (lt / 1.6),
        amp=0.28,
    )

    # Harmonic stack — fundamental 280 Hz × 5 partials (5 horizontal lines).
    for h in range(1, 6):
        out += audio_segment(
            4.0, 5.6,
            freq_fn=lambda lt, h=h: np.full_like(lt, 280.0 * h),
            amp=0.10 * (1.0 / (0.6 + h * 0.3)),     # quieter higher partials
        )

    # FM-modulated tone — carrier 800 Hz, mod 4 Hz, depth 320 Hz (wavy line).
    out += audio_segment(
        5.5, 7.4,
        freq_fn=lambda lt: 800.0 + 320.0 * np.sin(2 * np.pi * 4.0 * lt),
        amp=0.28,
    )

    # Three parallel rising chirps (parallel diagonals).
    for base_off in (0, 350, 700):
        out += audio_segment(
            7.0, 8.6,
            freq_fn=lambda lt, b=base_off: (180.0 + b) + (2200.0 - 180.0) * (lt / 1.6),
            amp=0.16,
        )

    # Final arpeggio — six pure tones at staircase pitches (stair-step shape).
    notes = [330.0, 415.0, 523.0, 659.0, 830.0, 1175.0]
    for i, f in enumerate(notes):
        t0 = 8.6 + i * 0.18
        t1 = t0 + 0.36
        out += audio_segment(
            t0, t1,
            freq_fn=lambda lt, ff=f: np.full_like(lt, ff),
            env=lambda lt: np.exp(-lt * 6.0),       # plucky decay
            amp=0.35,
        )

    # Soft anti-click fades and normalise.
    fade_n = int(0.04 * SR)
    out[:fade_n]  *= np.linspace(0, 1, fade_n)
    out[-fade_n:] *= np.linspace(1, 0, fade_n)
    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out *= 0.85 / peak
    return out.astype(np.float32)


# -------------------------------------------------------------------------
# Spectrogram precomputation + colour-mapped frames
# -------------------------------------------------------------------------

def compute_spectrogram(audio: np.ndarray) -> np.ndarray:
    n_frames = max(0, (len(audio) - FFT_SIZE) // HOP + 1)
    spec = np.zeros((FFT_SIZE // 2 + 1, n_frames), dtype=np.float32)
    window = np.hanning(FFT_SIZE).astype(np.float32)
    for i in range(n_frames):
        seg = audio[i * HOP:i * HOP + FFT_SIZE]
        spec[:, i] = np.abs(np.fft.rfft(seg * window))
    return spec


def build_log_freq_lookup() -> np.ndarray:
    """Returns an array such that lookup[y] is the linear FFT bin index
    corresponding to display-row y (y=0 is top = high freq)."""
    n_rows = 256                                       # interpolate later
    freqs = np.logspace(np.log10(DISPLAY_FREQ_HI), np.log10(DISPLAY_FREQ_LO), n_rows)
    bin_per_hz = (FFT_SIZE / 2) / (SR / 2)
    bins = (freqs * bin_per_hz).astype(np.int32)
    return np.clip(bins, 0, FFT_SIZE // 2)


def get_spec_window(spec: np.ndarray, t: float, lookback_frames: int) -> np.ndarray:
    """Return a (freq_bins, lookback_frames) slice ending at frame nearest t."""
    cur = int(t * SR / HOP)
    out = np.zeros((spec.shape[0], lookback_frames), dtype=np.float32)
    src_start = max(0, cur - lookback_frames)
    src_end = min(spec.shape[1], cur)
    dst_start = lookback_frames - (src_end - src_start)
    if src_end > src_start:
        out[:, dst_start:] = spec[:, src_start:src_end]
    return out


def colormap_inferno(spec_norm: np.ndarray) -> np.ndarray:
    """Apply OpenCV's inferno colour map to a [0,1] float array."""
    a = (np.clip(spec_norm, 0, 1) * 255).astype(np.uint8)
    return cv2.applyColorMap(a, cv2.COLORMAP_INFERNO)


# -------------------------------------------------------------------------
# Skull + eye-mask preparation
# -------------------------------------------------------------------------

def load_skull_and_eyes():
    """The eye sockets in this image are painted solid #31ff00 — match
    that exact colour and take its connected components as the eye mask."""
    pil = Image.open(SKULL_PATH).convert("RGBA")
    src = np.array(pil)                         # H x W x 4 (RGBA)
    bgr = src[:, :, [2, 1, 0]].astype(np.uint8)
    alpha = src[:, :, 3]

    diff = np.abs(bgr.astype(np.int16) - EYE_KEY_BGR)
    key = ((diff[:, :, 0] < 40) & (diff[:, :, 1] < 40) & (diff[:, :, 2] < 60)
           & (alpha > 64)).astype(np.uint8) * 255

    # Tiny dilate to swallow anti-aliased edge pixels so no green specks bleed
    # through the spectrogram replacement.
    key = cv2.dilate(key, np.ones((3, 3), np.uint8), iterations=2)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(key, 8)
    candidates = []
    for lab in range(1, n_labels):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area >= 1000:
            candidates.append((lab, area))
    candidates.sort(key=lambda c: -c[1])
    if len(candidates) < 2:
        raise RuntimeError(f"only found {len(candidates)} green eye blobs")
    eye_labels = [candidates[0][0], candidates[1][0]]

    clean_mask = np.zeros_like(key)
    eyes = []
    for lab in eye_labels:
        clean_mask[labels == lab] = 255
        x, y, w, h, _ = stats[lab]
        cx, cy = centroids[lab]
        eyes.append({"bbox": (int(x), int(y), int(w), int(h)),
                     "center": (int(cx), int(cy))})
    eyes.sort(key=lambda e: e["center"][0])    # left eye first
    return bgr, alpha, clean_mask, eyes


def resize_with_mask_and_eyes(bgr, alpha, mask, eyes, target_w):
    src_h, src_w = bgr.shape[:2]
    scale = target_w / src_w
    new_w = target_w
    new_h = int(src_h * scale)
    bgr_r = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    alpha_r = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_AREA)
    mask_r = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    eyes_r = []
    for e in eyes:
        x, y, w, h = e["bbox"]
        cx, cy = e["center"]
        eyes_r.append({
            "bbox": (int(x * scale), int(y * scale),
                     int(w * scale), int(h * scale)),
            "center": (int(cx * scale), int(cy * scale)),
        })
    return bgr_r, alpha_r, mask_r, eyes_r


# -------------------------------------------------------------------------
# Frame rendering
# -------------------------------------------------------------------------

def render_frame(t: float,
                 skull_bgr: np.ndarray, skull_alpha: np.ndarray,
                 eye_mask: np.ndarray, eyes: list,
                 skull_pos: tuple,
                 spec: np.ndarray, log_bins: np.ndarray,
                 lookback_frames: int) -> np.ndarray:
    frame = np.full((H, W, 3), BG_COLOR, dtype=np.uint8)

    sx, sy = skull_pos
    sh, sw = skull_bgr.shape[:2]
    fx1, fy1 = max(0, sx), max(0, sy)
    fx2, fy2 = min(W, sx + sw), min(H, sy + sh)
    if fx2 > fx1 and fy2 > fy1:
        cx1, cy1 = fx1 - sx, fy1 - sy
        cx2 = cx1 + (fx2 - fx1)
        cy2 = cy1 + (fy2 - fy1)
        sp = skull_bgr[cy1:cy2, cx1:cx2].astype(np.float32)
        a = skull_alpha[cy1:cy2, cx1:cx2, None].astype(np.float32) / 255.0
        reg = frame[fy1:fy2, fx1:fx2].astype(np.float32)
        frame[fy1:fy2, fx1:fx2] = np.clip(sp * a + reg * (1 - a), 0, 255).astype(np.uint8)

    # Spectrogram slice for current time.
    sw_spec = get_spec_window(spec, t, lookback_frames)
    sw_log = sw_spec[log_bins, :]               # remap to log frequencies
    s_norm = np.log1p(sw_log * 60) / 6.0        # dynamic-range compress
    spec_colored = colormap_inferno(s_norm)

    # Paint each eye region using the eye mask.
    for e in eyes:
        ex, ey, ew, eh = e["bbox"]
        gx1, gy1 = ex + sx, ey + sy
        gx2, gy2 = gx1 + ew, gy1 + eh
        # Clip to frame
        cx1f, cy1f = max(0, gx1), max(0, gy1)
        cx2f, cy2f = min(W, gx2), min(H, gy2)
        if cx2f <= cx1f or cy2f <= cy1f:
            continue
        # Resize the spectrogram to the eye bbox size.
        patch = cv2.resize(spec_colored, (ew, eh), interpolation=cv2.INTER_LINEAR)
        # Eye-region pixel mask, in source-skull coords.
        sub_mask = eye_mask[ey:ey + eh, ex:ex + ew] > 128

        # Crop to in-frame portion
        ox1 = cx1f - gx1
        oy1 = cy1f - gy1
        ox2 = ox1 + (cx2f - cx1f)
        oy2 = oy1 + (cy2f - cy1f)
        region = frame[cy1f:cy2f, cx1f:cx2f]
        m = sub_mask[oy1:oy2, ox1:ox2]
        if m.any():
            region[m] = patch[oy1:oy2, ox1:ox2][m]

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

    print("loading + analysing skull…")
    bgr_src, alpha_src, mask_src, eyes_src = load_skull_and_eyes()
    print(f"  source skull: {bgr_src.shape[1]}x{bgr_src.shape[0]}")
    for i, e in enumerate(eyes_src):
        print(f"  eye {i}: bbox={e['bbox']}  center={e['center']}")

    bgr, alpha, mask, eyes = resize_with_mask_and_eyes(
        bgr_src, alpha_src, mask_src, eyes_src, SKULL_DISPLAY_W)
    sh, sw = bgr.shape[:2]
    skull_x = (W - sw) // 2
    skull_y = (H - sh) // 2
    print(f"  display skull: {sw}x{sh}  pos=({skull_x},{skull_y})")
    for i, e in enumerate(eyes):
        print(f"  eye {i}: bbox={e['bbox']}  center={e['center']}")

    print("generating audio…")
    audio = make_audio()
    print(f"  audio length: {len(audio) / SR:.2f}s  peak={float(np.max(np.abs(audio))):.3f}")

    print("computing spectrogram…")
    spec = compute_spectrogram(audio)
    print(f"  spec shape: {spec.shape}")
    log_bins = build_log_freq_lookup()
    lookback_frames = int(LOOKBACK_SEC * SR / HOP)

    with tempfile.TemporaryDirectory(prefix="speceye-", dir="/tmp/claude") as tmpdir:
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
            frame = render_frame(t, bgr, alpha, mask, eyes,
                                 (skull_x, skull_y), spec, log_bins, lookback_frames)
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
