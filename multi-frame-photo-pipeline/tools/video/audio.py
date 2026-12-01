"""Audio helpers for video synchronization.

WAV-only (Python stdlib `wave` module). For mp3/m4a, decode to wav via ffmpeg first.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def load_audio(path: Path | str) -> tuple[np.ndarray, int]:
    """Load a WAV file. Returns (samples float32 in [-1,1], sample_rate)."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        sw = wf.getsampwidth()
        ch = wf.getnchannels()
        raw = wf.readframes(n)
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"unsupported sample width: {sw}")
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, sr


def save_audio(path: Path | str, samples: np.ndarray, sample_rate: int = 44100) -> Path:
    """Save mono float32 [-1,1] samples as 16-bit WAV."""
    out = Path(path)
    arr = np.clip(samples, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out


def envelope(audio: np.ndarray, hop_size: int = 512) -> np.ndarray:
    """RMS envelope over fixed hops. Returns 1-D float32."""
    n_hops = len(audio) // hop_size
    out = np.empty(n_hops, dtype=np.float32)
    for i in range(n_hops):
        seg = audio[i * hop_size:(i + 1) * hop_size]
        out[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    return out


def envelope_at_fps(audio: np.ndarray, sample_rate: int, fps: int) -> np.ndarray:
    """Per-video-frame RMS envelope. Returns one value per video frame."""
    hop = max(1, sample_rate // fps)
    return envelope(audio, hop_size=hop)


def spectrogram(
    audio: np.ndarray,
    fft_size: int = 2048,
    hop_size: int = 256,
    sample_rate: int = 44100,
) -> tuple[np.ndarray, np.ndarray]:
    """STFT magnitude spectrogram via FFT.

    Returns (spec [n_freq, n_frames], freqs [n_freq] Hz). Hann-windowed.
    """
    window = np.hanning(fft_size).astype(np.float32)
    n_frames = max(0, (len(audio) - fft_size) // hop_size + 1)
    spec = np.zeros((fft_size // 2 + 1, n_frames), dtype=np.float32)
    for i in range(n_frames):
        seg = audio[i * hop_size:i * hop_size + fft_size]
        if len(seg) < fft_size:
            break
        windowed = seg * window
        f = np.fft.rfft(windowed)
        spec[:, i] = np.abs(f).astype(np.float32)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate).astype(np.float32)
    return spec, freqs


def log_bands(
    spec: np.ndarray,
    freqs: np.ndarray,
    n_bands: int,
    f_lo: float = 80.0,
    f_hi: float = 9000.0,
) -> np.ndarray:
    """Reduce a magnitude spectrogram to N log-spaced energy bands per frame.

    Returns (n_bands, n_frames) float32 normalised per-frame.
    """
    edges = np.geomspace(f_lo, f_hi, n_bands + 1)
    n_frames = spec.shape[1]
    bands = np.zeros((n_bands, n_frames), dtype=np.float32)
    for b in range(n_bands):
        lo, hi = edges[b], edges[b + 1]
        sel = (freqs >= lo) & (freqs < hi)
        if not sel.any():
            continue
        bands[b] = spec[sel].mean(axis=0)
    # log-compress + normalise
    bands = np.log1p(bands * 64)
    m = bands.max()
    if m > 0:
        bands = bands / m
    return bands


def sync_to_video(audio_path: Path | str, video_duration: float) -> tuple[np.ndarray, int]:
    """Load audio and trim/pad with silence to match video duration."""
    samples, sr = load_audio(audio_path)
    target = int(video_duration * sr)
    if len(samples) > target:
        samples = samples[:target]
    elif len(samples) < target:
        samples = np.concatenate([samples, np.zeros(target - len(samples), dtype=np.float32)])
    return samples, sr
