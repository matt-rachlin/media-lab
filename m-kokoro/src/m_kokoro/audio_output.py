from __future__ import annotations

import collections
import threading

import numpy as np
import sounddevice as sd


class AudioOutput:
    def __init__(
        self,
        sample_rate: int = 24000,
        channels: int = 1,
        block_size: int = 2400,
        device: str = "",
    ):
        self._sample_rate = sample_rate
        self._channels = channels
        self._block_size = block_size
        self._device = device or None
        self._chunks: collections.deque[np.ndarray] = collections.deque()
        self._chunk_offset: int = 0
        self._lock = threading.Lock()
        self._stream: sd.OutputStream | None = None

    def start(self) -> None:
        self._stream = sd.OutputStream(
            samplerate=self._sample_rate,
            channels=self._channels,
            dtype="float32",
            blocksize=self._block_size,
            device=self._device,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def push_chunk(self, chunk: np.ndarray) -> None:
        with self._lock:
            self._chunks.append(chunk.ravel().copy())

    def clear(self) -> None:
        with self._lock:
            self._chunks = collections.deque()
            self._chunk_offset = 0

    def buffered_samples(self) -> int:
        with self._lock:
            total = sum(len(c) for c in self._chunks)
            return total - self._chunk_offset

    def is_idle(self) -> bool:
        return self.buffered_samples() == 0

    def _callback(
        self,
        outdata: np.ndarray,
        frames: int,
        time_info: object,
        status: object,
    ) -> None:
        with self._lock:
            written = 0
            while written < frames and self._chunks:
                chunk = self._chunks[0]
                available = len(chunk) - self._chunk_offset
                need = frames - written
                take = min(available, need)
                outdata[written : written + take, 0] = chunk[
                    self._chunk_offset : self._chunk_offset + take
                ]
                self._chunk_offset += take
                written += take
                if self._chunk_offset >= len(chunk):
                    self._chunks.popleft()
                    self._chunk_offset = 0
            if written < frames:
                outdata[written:, :] = 0.0
