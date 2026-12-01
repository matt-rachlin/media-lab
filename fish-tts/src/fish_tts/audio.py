from __future__ import annotations

import logging

import numpy as np
import sounddevice as sd

log = logging.getLogger(__name__)


def find_device(match: str) -> int | None:
    devices = sd.query_devices()
    # Prefer devices with stereo output and non-zero output latency (real playback devices).
    candidates = []
    for i, dev in enumerate(devices):
        if match.lower() in dev["name"].lower() and dev["max_output_channels"] > 0:
            candidates.append((i, dev))
    if not candidates:
        return None
    # Sort: prefer stereo (>1 channel) and non-zero output latency
    candidates.sort(
        key=lambda x: (
            x[1]["max_output_channels"] > 1,
            x[1].get("default_low_output_latency", 0) > 0,
        ),
        reverse=True,
    )
    return candidates[0][0]


def _resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Simple linear interpolation resample (e.g. 44100 -> 48000)."""
    if src_rate == dst_rate:
        return audio
    ratio = dst_rate / src_rate
    n_samples = int(len(audio) * ratio)
    indices = np.arange(n_samples) / ratio
    return np.interp(indices, np.arange(len(audio)), audio).astype(audio.dtype)


class AudioPlayer:
    def __init__(self, device_match: str, sample_rate: int):
        self.device_match = device_match
        self.sample_rate = sample_rate
        self._device_index: int | None = None
        self._device_rate: int = sample_rate
        self._resolve_device()

    def _resolve_device(self) -> None:
        self._device_index = find_device(self.device_match)
        if self._device_index is None:
            log.warning("Audio device matching '%s' not found", self.device_match)
        else:
            devices = sd.query_devices()
            dev = devices[self._device_index]
            self._device_rate = int(dev.get("default_samplerate", self.sample_rate))
            log.info(
                "Using audio device: %s (index %d, %dHz)",
                dev["name"],
                self._device_index,
                self._device_rate,
            )

    def play(self, audio: np.ndarray) -> None:
        if self._device_index is None:
            self._resolve_device()
        if self._device_index is None:
            raise RuntimeError(f"No audio device matching '{self.device_match}' found")
        try:
            resampled = _resample(audio, self.sample_rate, self._device_rate)
            sd.play(resampled, samplerate=self._device_rate, device=self._device_index)
            sd.wait()
        except sd.PortAudioError:
            log.warning("Playback failed, re-resolving device")
            self._resolve_device()
            raise
