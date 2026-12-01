---
doc_id: 2026-03-01-fish-tts-implementation
title: fish-tts Implementation Plan
zone: code
kind: plan
status: active
owner: m
created: '2026-03-01'
last_updated: '2026-03-01'
last_verified: '2026-07-09'
tags:
- code
- plan
- fish-tts
- plans
---
# fish-tts Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a Unix socket TTS daemon that uses Fish Audio S1 Mini for text-to-speech, routing audio to AirPods via sounddevice.

**Architecture:** Single asyncio process. Loads fish-speech model on client connect, accepts newline-delimited phrases, runs inference, plays each phrase via sounddevice to AirPods, unloads model on disconnect.

**Tech Stack:** Python 3.13, fish-speech (git), sounddevice, asyncio, tomllib, torch/torchaudio

---

### Task 1: Set Up Dependencies and Project Config

**Files:**
- Modify: `pyproject.toml`
- Modify: `justfile`

**Step 1: Update pyproject.toml**

Replace the contents of `pyproject.toml` with:

```toml
[project]
name = "fish-tts"
version = "0.1.0"
description = "Local TTS daemon using Fish Audio S1 Mini with Unix socket interface"
requires-python = ">=3.12"
dependencies = [
    "fish-speech[cu126] @ git+https://github.com/fishaudio/fish-speech.git",
    "sounddevice>=0.5",
]

[project.scripts]
"fish-tts" = "fish_tts.cli:app"

[dependency-groups]
dev = [
    "pytest>=8",
    "ruff>=0.11",
]

[tool.ruff]
target-version = "py312"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "N", "UP", "B", "SIM"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

Notes:
- Dropped to `>=3.12` since fish-speech requires `>=3.10` and we want compatibility.
- `fish-speech[cu126]` brings torch, torchaudio, transformers, hydra, etc.
- Removed typer/rich — this is a daemon, not a CLI app (we keep a minimal CLI for start/stop only).

**Step 2: Update justfile**

Replace `justfile` with:

```just
default:
    @just --list

# Set up the project
setup:
    uv sync

# Start the daemon
run *args:
    uv run fish-tts {{args}}

# Run tests
test *args:
    uv run pytest {{args}}

# Lint and format
check:
    uv run ruff check .
    uv run ruff format --check .

# Auto-fix lint issues and format
fix:
    uv run ruff check --fix .
    uv run ruff format .
```

**Step 3: Run uv sync to install dependencies**

Run: `cd ~/workspaces/dev/projects/fish-tts && uv sync`
Expected: Dependencies install including fish-speech, torch, sounddevice.

**Step 4: Commit**

```bash
git add pyproject.toml justfile uv.lock
git commit -m "chore: configure dependencies (fish-speech, sounddevice)"
```

---

### Task 2: Config Module

**Files:**
- Create: `src/fish_tts/config.py`
- Test: `tests/test_config.py`

**Step 1: Write the failing test**

Create `tests/test_config.py`:

```python
import tomllib
from pathlib import Path

from fish_tts.config import Config, load_config


def test_load_config_from_string(tmp_path: Path):
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        """\
[server]
socket_path = "/run/user/1000/fish-tts.sock"

[model]
checkpoint_path = "/home/user/models/openaudio-s1-mini"
compile = true
half = true

[voice]
reference_audio = "/home/user/ref.wav"
reference_transcript = "Hello there."

[audio]
device_match = "AirPods"
sample_rate = 44100
"""
    )
    config = load_config(config_file)
    assert config.server.socket_path == Path("/run/user/1000/fish-tts.sock")
    assert config.model.checkpoint_path == Path("/home/user/models/openaudio-s1-mini")
    assert config.model.compile is True
    assert config.model.half is True
    assert config.voice.reference_audio == Path("/home/user/ref.wav")
    assert config.voice.reference_transcript == "Hello there."
    assert config.audio.device_match == "AirPods"
    assert config.audio.sample_rate == 44100


def test_load_config_defaults(tmp_path: Path):
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        """\
[model]
checkpoint_path = "/home/user/models/openaudio-s1-mini"
"""
    )
    config = load_config(config_file)
    assert config.server.socket_path == Path("/run/user/1000/fish-tts.sock")
    assert config.model.compile is True
    assert config.model.half is True
    assert config.voice.reference_audio is None
    assert config.audio.device_match == "AirPods"
    assert config.audio.sample_rate == 44100


def test_config_expands_tilde(tmp_path: Path):
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        """\
[model]
checkpoint_path = "~/models/openaudio-s1-mini"
"""
    )
    config = load_config(config_file)
    assert "~" not in str(config.model.checkpoint_path)
    assert config.model.checkpoint_path.is_absolute()
```

**Step 2: Run test to verify it fails**

Run: `cd ~/workspaces/dev/projects/fish-tts && uv run pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError` or `ImportError`

**Step 3: Write the implementation**

Create `src/fish_tts/config.py`:

```python
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ServerConfig:
    socket_path: Path = field(default_factory=lambda: Path("/run/user/1000/fish-tts.sock"))


@dataclass
class ModelConfig:
    checkpoint_path: Path = field(default_factory=lambda: Path("checkpoints/openaudio-s1-mini"))
    compile: bool = True
    half: bool = True


@dataclass
class VoiceConfig:
    reference_audio: Path | None = None
    reference_transcript: str = ""


@dataclass
class AudioConfig:
    device_match: str = "AirPods"
    sample_rate: int = 44100


@dataclass
class Config:
    server: ServerConfig = field(default_factory=ServerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)


def _expand_path(p: str) -> Path:
    return Path(os.path.expanduser(p))


def load_config(path: Path) -> Config:
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    server_raw = raw.get("server", {})
    model_raw = raw.get("model", {})
    voice_raw = raw.get("voice", {})
    audio_raw = raw.get("audio", {})

    server = ServerConfig()
    if "socket_path" in server_raw:
        server.socket_path = _expand_path(server_raw["socket_path"])

    model = ModelConfig()
    if "checkpoint_path" in model_raw:
        model.checkpoint_path = _expand_path(model_raw["checkpoint_path"])
    if "compile" in model_raw:
        model.compile = model_raw["compile"]
    if "half" in model_raw:
        model.half = model_raw["half"]

    voice = VoiceConfig()
    if "reference_audio" in voice_raw:
        voice.reference_audio = _expand_path(voice_raw["reference_audio"])
    if "reference_transcript" in voice_raw:
        voice.reference_transcript = voice_raw["reference_transcript"]

    audio = AudioConfig()
    if "device_match" in audio_raw:
        audio.device_match = audio_raw["device_match"]
    if "sample_rate" in audio_raw:
        audio.sample_rate = audio_raw["sample_rate"]

    return Config(server=server, model=model, voice=voice, audio=audio)
```

**Step 4: Run test to verify it passes**

Run: `cd ~/workspaces/dev/projects/fish-tts && uv run pytest tests/test_config.py -v`
Expected: All 3 tests PASS

**Step 5: Commit**

```bash
git add src/fish_tts/config.py tests/test_config.py
git commit -m "feat: add config module with TOML loading"
```

---

### Task 3: Audio Module

**Files:**
- Create: `src/fish_tts/audio.py`
- Test: `tests/test_audio.py`

**Step 1: Write the failing test**

Create `tests/test_audio.py`:

```python
import numpy as np
from unittest.mock import patch, MagicMock

from fish_tts.audio import find_device, AudioPlayer


def test_find_device_matches_substring():
    fake_devices = [
        {"name": "Nommo Chroma Analog Stereo", "max_output_channels": 2},
        {"name": "AirPods Pro", "max_output_channels": 2},
        {"name": "Arctis Pro Wireless", "max_output_channels": 2},
    ]
    with patch("fish_tts.audio.sd.query_devices", return_value=fake_devices):
        idx = find_device("AirPods")
        assert idx == 1


def test_find_device_returns_none_when_not_found():
    fake_devices = [
        {"name": "Nommo Chroma Analog Stereo", "max_output_channels": 2},
    ]
    with patch("fish_tts.audio.sd.query_devices", return_value=fake_devices):
        idx = find_device("AirPods")
        assert idx is None


def test_find_device_skips_input_only():
    fake_devices = [
        {"name": "AirPods Pro Input", "max_output_channels": 0},
        {"name": "AirPods Pro", "max_output_channels": 2},
    ]
    with patch("fish_tts.audio.sd.query_devices", return_value=fake_devices):
        idx = find_device("AirPods")
        assert idx == 1


def test_audio_player_play_calls_sounddevice():
    audio = np.zeros(44100, dtype=np.float32)
    with patch("fish_tts.audio.sd") as mock_sd:
        mock_sd.query_devices.return_value = [
            {"name": "AirPods Pro", "max_output_channels": 2},
        ]
        player = AudioPlayer(device_match="AirPods", sample_rate=44100)
        player.play(audio)
        mock_sd.play.assert_called_once()
        mock_sd.wait.assert_called_once()
        call_args = mock_sd.play.call_args
        np.testing.assert_array_equal(call_args[0][0], audio)
        assert call_args[1]["samplerate"] == 44100
        assert call_args[1]["device"] == 0
```

**Step 2: Run test to verify it fails**

Run: `cd ~/workspaces/dev/projects/fish-tts && uv run pytest tests/test_audio.py -v`
Expected: FAIL with `ImportError`

**Step 3: Write the implementation**

Create `src/fish_tts/audio.py`:

```python
from __future__ import annotations

import logging

import numpy as np
import sounddevice as sd

log = logging.getLogger(__name__)


def find_device(match: str) -> int | None:
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if match.lower() in dev["name"].lower() and dev["max_output_channels"] > 0:
            return i
    return None


class AudioPlayer:
    def __init__(self, device_match: str, sample_rate: int):
        self.device_match = device_match
        self.sample_rate = sample_rate
        self._device_index: int | None = None
        self._resolve_device()

    def _resolve_device(self) -> None:
        self._device_index = find_device(self.device_match)
        if self._device_index is None:
            log.warning("Audio device matching '%s' not found", self.device_match)
        else:
            dev = sd.query_devices(self._device_index)
            log.info("Using audio device: %s (index %d)", dev["name"], self._device_index)

    def play(self, audio: np.ndarray) -> None:
        if self._device_index is None:
            self._resolve_device()
        if self._device_index is None:
            raise RuntimeError(f"No audio device matching '{self.device_match}' found")
        try:
            sd.play(audio, samplerate=self.sample_rate, device=self._device_index)
            sd.wait()
        except sd.PortAudioError:
            log.warning("Playback failed, re-resolving device")
            self._resolve_device()
            raise
```

**Step 4: Run test to verify it passes**

Run: `cd ~/workspaces/dev/projects/fish-tts && uv run pytest tests/test_audio.py -v`
Expected: All 4 tests PASS

**Step 5: Commit**

```bash
git add src/fish_tts/audio.py tests/test_audio.py
git commit -m "feat: add audio module with device matching and playback"
```

---

### Task 4: Inference Module

**Files:**
- Create: `src/fish_tts/inference.py`
- Test: `tests/test_inference.py`

This module wraps the fish-speech library. Since importing fish-speech requires GPU and large dependencies, we'll mock it heavily in tests and verify the integration logic.

**Step 1: Write the failing test**

Create `tests/test_inference.py`:

```python
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch, MagicMock

from fish_tts.inference import TTSEngine


@dataclass
class FakeResult:
    code: str
    audio: tuple | None = None
    error: Exception | None = None


@patch("fish_tts.inference.load_decoder_model")
@patch("fish_tts.inference.launch_thread_safe_queue")
def test_engine_load_unload(mock_launch, mock_load_decoder):
    mock_launch.return_value = MagicMock()
    mock_load_decoder.return_value = MagicMock()

    engine = TTSEngine(
        checkpoint_path=Path("/fake/model"),
        compile=False,
        half=True,
    )
    engine.load()
    mock_launch.assert_called_once()
    mock_load_decoder.assert_called_once()
    assert engine.is_loaded

    engine.unload()
    assert not engine.is_loaded


@patch("fish_tts.inference.load_decoder_model")
@patch("fish_tts.inference.launch_thread_safe_queue")
@patch("fish_tts.inference.TTSInferenceEngine")
def test_engine_synthesize(mock_engine_cls, mock_launch, mock_load_decoder):
    mock_launch.return_value = MagicMock()
    mock_load_decoder.return_value = MagicMock()

    fake_audio = np.zeros(44100, dtype=np.float32)
    mock_engine = MagicMock()
    mock_engine.inference.return_value = [FakeResult(code="final", audio=(44100, fake_audio))]
    mock_engine_cls.return_value = mock_engine

    engine = TTSEngine(
        checkpoint_path=Path("/fake/model"),
        compile=False,
        half=True,
    )
    engine.load()
    sr, audio = engine.synthesize("Hello world")
    assert sr == 44100
    np.testing.assert_array_equal(audio, fake_audio)


@patch("fish_tts.inference.load_decoder_model")
@patch("fish_tts.inference.launch_thread_safe_queue")
@patch("fish_tts.inference.TTSInferenceEngine")
def test_engine_synthesize_with_reference(mock_engine_cls, mock_launch, mock_load_decoder):
    mock_launch.return_value = MagicMock()
    mock_load_decoder.return_value = MagicMock()

    fake_audio = np.zeros(44100, dtype=np.float32)
    mock_engine = MagicMock()
    mock_engine.inference.return_value = [FakeResult(code="final", audio=(44100, fake_audio))]
    mock_engine_cls.return_value = mock_engine

    engine = TTSEngine(
        checkpoint_path=Path("/fake/model"),
        compile=False,
        half=True,
    )
    engine.load()
    sr, audio = engine.synthesize("Hello", reference_audio=b"fake_wav_bytes", reference_text="Hi")
    assert sr == 44100

    # Verify the request passed to the engine had references
    call_args = mock_engine.inference.call_args[0][0]
    assert len(call_args.references) == 1


def test_engine_synthesize_raises_when_not_loaded():
    engine = TTSEngine(
        checkpoint_path=Path("/fake/model"),
        compile=False,
        half=True,
    )
    try:
        engine.synthesize("Hello")
        assert False, "Should have raised"
    except RuntimeError as e:
        assert "not loaded" in str(e).lower()
```

**Step 2: Run test to verify it fails**

Run: `cd ~/workspaces/dev/projects/fish-tts && uv run pytest tests/test_inference.py -v`
Expected: FAIL with `ImportError`

**Step 3: Write the implementation**

Create `src/fish_tts/inference.py`:

```python
from __future__ import annotations

import gc
import logging
from pathlib import Path

import numpy as np
import torch

from fish_speech.inference_engine import TTSInferenceEngine
from fish_speech.models.dac.inference import load_model as load_decoder_model
from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest

log = logging.getLogger(__name__)


class TTSEngine:
    def __init__(self, checkpoint_path: Path, compile: bool, half: bool):
        self.checkpoint_path = checkpoint_path
        self.compile = compile
        self.precision = torch.half if half else torch.bfloat16
        self._llama_queue = None
        self._decoder_model = None
        self._engine: TTSInferenceEngine | None = None

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        log.info("Loading model from %s", self.checkpoint_path)
        self._llama_queue = launch_thread_safe_queue(
            checkpoint_path=str(self.checkpoint_path),
            device="cuda",
            precision=self.precision,
            compile=self.compile,
        )
        self._decoder_model = load_decoder_model(
            config_name="modded_dac_vq",
            checkpoint_path=str(self.checkpoint_path / "codec.pth"),
            device="cuda",
        )
        self._engine = TTSInferenceEngine(
            llama_queue=self._llama_queue,
            decoder_model=self._decoder_model,
            precision=self.precision,
            compile=self.compile,
        )
        log.info("Model loaded")

    def unload(self) -> None:
        if not self.is_loaded:
            return
        log.info("Unloading model")
        if self._llama_queue is not None:
            self._llama_queue.put(None)
        self._engine = None
        self._decoder_model = None
        self._llama_queue = None
        torch.cuda.empty_cache()
        gc.collect()
        log.info("Model unloaded")

    def synthesize(
        self,
        text: str,
        reference_audio: bytes | None = None,
        reference_text: str | None = None,
    ) -> tuple[int, np.ndarray]:
        if not self.is_loaded:
            raise RuntimeError("Model not loaded — call load() first")

        references = []
        if reference_audio is not None and reference_text is not None:
            references.append(
                ServeReferenceAudio(audio=reference_audio, text=reference_text)
            )

        request = ServeTTSRequest(
            text=text,
            references=references,
            max_new_tokens=1024,
            chunk_length=200,
            top_p=0.8,
            repetition_penalty=1.1,
            temperature=0.8,
        )

        for result in self._engine.inference(request):
            if result.code == "final":
                return result.audio
            if result.code == "error":
                raise result.error

        raise RuntimeError("Inference produced no output")
```

**Step 4: Run test to verify it passes**

Run: `cd ~/workspaces/dev/projects/fish-tts && uv run pytest tests/test_inference.py -v`
Expected: All 4 tests PASS

**Step 5: Commit**

```bash
git add src/fish_tts/inference.py tests/test_inference.py
git commit -m "feat: add inference module wrapping fish-speech engine"
```

---

### Task 5: Unix Socket Server

**Files:**
- Create: `src/fish_tts/server.py`
- Test: `tests/test_server.py`

**Step 1: Write the failing test**

Create `tests/test_server.py`:

```python
import asyncio
import socket
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from fish_tts.server import FishTTSServer


@pytest.fixture
def socket_path(tmp_path: Path) -> Path:
    return tmp_path / "test.sock"


@pytest.fixture
def fake_engine():
    engine = MagicMock()
    engine.is_loaded = False
    engine.load = MagicMock(side_effect=lambda: setattr(engine, "is_loaded", True))
    engine.unload = MagicMock(side_effect=lambda: setattr(engine, "is_loaded", False))
    engine.synthesize.return_value = (44100, np.zeros(44100, dtype=np.float32))
    return engine


@pytest.fixture
def fake_player():
    return MagicMock()


@pytest.mark.asyncio
async def test_server_ready_on_connect(socket_path, fake_engine, fake_player):
    server = FishTTSServer(socket_path, fake_engine, fake_player)
    task = asyncio.create_task(server.start())
    await asyncio.sleep(0.1)

    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    line = await asyncio.wait_for(reader.readline(), timeout=2)
    assert line == b"READY\n"
    fake_engine.load.assert_called_once()

    writer.close()
    await writer.wait_closed()
    await asyncio.sleep(0.1)
    fake_engine.unload.assert_called_once()

    server.stop()
    await task


@pytest.mark.asyncio
async def test_server_processes_phrase(socket_path, fake_engine, fake_player):
    server = FishTTSServer(socket_path, fake_engine, fake_player)
    task = asyncio.create_task(server.start())
    await asyncio.sleep(0.1)

    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    await reader.readline()  # READY

    writer.write(b"Hello world\n")
    await writer.drain()
    line = await asyncio.wait_for(reader.readline(), timeout=5)
    assert line == b"OK\n"
    fake_engine.synthesize.assert_called_once_with("Hello world")
    fake_player.play.assert_called_once()

    writer.close()
    await writer.wait_closed()
    server.stop()
    await task


@pytest.mark.asyncio
async def test_server_rejects_second_client(socket_path, fake_engine, fake_player):
    server = FishTTSServer(socket_path, fake_engine, fake_player)
    task = asyncio.create_task(server.start())
    await asyncio.sleep(0.1)

    reader1, writer1 = await asyncio.open_unix_connection(str(socket_path))
    await reader1.readline()  # READY

    reader2, writer2 = await asyncio.open_unix_connection(str(socket_path))
    line = await asyncio.wait_for(reader2.readline(), timeout=2)
    assert line == b"BUSY\n"

    # Second connection should be closed by server
    data = await reader2.read(1)
    assert data == b""  # EOF

    writer1.close()
    await writer1.wait_closed()
    writer2.close()
    await writer2.wait_closed()
    server.stop()
    await task


@pytest.mark.asyncio
async def test_server_skips_empty_lines(socket_path, fake_engine, fake_player):
    server = FishTTSServer(socket_path, fake_engine, fake_player)
    task = asyncio.create_task(server.start())
    await asyncio.sleep(0.1)

    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    await reader.readline()  # READY

    writer.write(b"\n\n")
    await writer.drain()

    writer.write(b"Hello\n")
    await writer.drain()
    line = await asyncio.wait_for(reader.readline(), timeout=5)
    assert line == b"OK\n"
    fake_engine.synthesize.assert_called_once_with("Hello")

    writer.close()
    await writer.wait_closed()
    server.stop()
    await task


@pytest.mark.asyncio
async def test_server_sends_error_on_inference_failure(socket_path, fake_engine, fake_player):
    fake_engine.synthesize.side_effect = RuntimeError("CUDA OOM")
    server = FishTTSServer(socket_path, fake_engine, fake_player)
    task = asyncio.create_task(server.start())
    await asyncio.sleep(0.1)

    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    await reader.readline()  # READY

    writer.write(b"Hello\n")
    await writer.drain()
    line = await asyncio.wait_for(reader.readline(), timeout=5)
    assert line.startswith(b"ERR: ")

    writer.close()
    await writer.wait_closed()
    server.stop()
    await task
```

Note: Requires `pytest-asyncio`. Add it to dev dependencies.

**Step 2: Add pytest-asyncio to dev deps**

In `pyproject.toml`, update the dev dependency group:

```toml
[dependency-groups]
dev = [
    "pytest>=8",
    "pytest-asyncio>=0.25",
    "ruff>=0.11",
]
```

Run: `cd ~/workspaces/dev/projects/fish-tts && uv sync`

**Step 3: Run test to verify it fails**

Run: `cd ~/workspaces/dev/projects/fish-tts && uv run pytest tests/test_server.py -v`
Expected: FAIL with `ImportError`

**Step 4: Write the implementation**

Create `src/fish_tts/server.py`:

```python
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

log = logging.getLogger(__name__)


class FishTTSServer:
    def __init__(self, socket_path: Path, engine, player):
        self.socket_path = socket_path
        self.engine = engine
        self.player = player
        self._server: asyncio.AbstractServer | None = None
        self._active_client: bool = False
        self._should_stop = asyncio.Event()

    async def start(self) -> None:
        # Remove stale socket
        self.socket_path.unlink(missing_ok=True)
        self._server = await asyncio.start_unix_server(
            self._handle_client, path=str(self.socket_path)
        )
        log.info("Listening on %s", self.socket_path)
        async with self._server:
            await self._should_stop.wait()

    def stop(self) -> None:
        self._should_stop.set()
        if self._server is not None:
            self._server.close()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        if self._active_client:
            writer.write(b"BUSY\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()
            return

        self._active_client = True
        try:
            self.engine.load()
            writer.write(b"READY\n")
            await writer.drain()

            while True:
                line = await reader.readline()
                if not line:
                    break  # client disconnected
                text = line.decode("utf-8").strip()
                if not text:
                    continue
                try:
                    sr, audio = self.engine.synthesize(text)
                    await asyncio.get_event_loop().run_in_executor(
                        None, self.player.play, audio
                    )
                    writer.write(b"OK\n")
                    await writer.drain()
                except Exception as e:
                    log.exception("Error processing phrase")
                    writer.write(f"ERR: {e}\n".encode("utf-8"))
                    await writer.drain()
        finally:
            self.engine.unload()
            self._active_client = False
            writer.close()
            await writer.wait_closed()
```

**Step 5: Run test to verify it passes**

Run: `cd ~/workspaces/dev/projects/fish-tts && uv run pytest tests/test_server.py -v`
Expected: All 5 tests PASS

**Step 6: Commit**

```bash
git add src/fish_tts/server.py tests/test_server.py pyproject.toml
git commit -m "feat: add asyncio Unix socket server with client management"
```

---

### Task 6: CLI Entry Point and __main__

**Files:**
- Modify: `src/fish_tts/cli.py`
- Create: `src/fish_tts/__main__.py`
- Modify: `tests/test_cli.py`

**Step 1: Write the failing test**

Replace `tests/test_cli.py` with:

```python
from pathlib import Path
from unittest.mock import patch, MagicMock

from fish_tts.cli import app
from typer.testing import CliRunner

runner = CliRunner()


@patch("fish_tts.cli.FishTTSServer")
@patch("fish_tts.cli.AudioPlayer")
@patch("fish_tts.cli.TTSEngine")
@patch("fish_tts.cli.load_config")
def test_serve_starts_server(mock_load_config, mock_engine_cls, mock_player_cls, mock_server_cls):
    mock_config = MagicMock()
    mock_config.server.socket_path = Path("/tmp/test.sock")
    mock_config.model.checkpoint_path = Path("/fake/model")
    mock_config.model.compile = False
    mock_config.model.half = True
    mock_config.voice.reference_audio = None
    mock_config.audio.device_match = "AirPods"
    mock_config.audio.sample_rate = 44100
    mock_load_config.return_value = mock_config

    mock_server = MagicMock()
    mock_server.start = MagicMock(return_value=asyncio.coroutine(lambda: None)())
    mock_server_cls.return_value = mock_server

    # The serve command calls asyncio.run which we need to mock
    with patch("fish_tts.cli.asyncio") as mock_asyncio:
        result = runner.invoke(app, ["serve", "--config", "/tmp/config.toml"])
        assert result.exit_code == 0
        mock_load_config.assert_called_once()
        mock_engine_cls.assert_called_once()
        mock_player_cls.assert_called_once()
        mock_server_cls.assert_called_once()


import asyncio
```

**Step 2: Run test to verify it fails**

Run: `cd ~/workspaces/dev/projects/fish-tts && uv run pytest tests/test_cli.py -v`
Expected: FAIL

**Step 3: Write the implementation**

Replace `src/fish_tts/cli.py` with:

```python
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import typer

from fish_tts.audio import AudioPlayer
from fish_tts.config import load_config
from fish_tts.inference import TTSEngine
from fish_tts.server import FishTTSServer

app = typer.Typer(add_completion=False)

DEFAULT_CONFIG = Path("~/.config/fish-tts/config.toml").expanduser()


@app.command()
def serve(
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c", help="Config file path"),
) -> None:
    """Start the fish-tts daemon."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(config)

    engine = TTSEngine(
        checkpoint_path=cfg.model.checkpoint_path,
        compile=cfg.model.compile,
        half=cfg.model.half,
    )

    # Pre-load voice reference if configured
    if cfg.voice.reference_audio is not None:
        ref_bytes = cfg.voice.reference_audio.read_bytes()
        original_synthesize = engine.synthesize

        def synthesize_with_ref(text: str) -> tuple:
            return original_synthesize(
                text,
                reference_audio=ref_bytes,
                reference_text=cfg.voice.reference_transcript,
            )

        engine.synthesize = synthesize_with_ref  # type: ignore[assignment]

    player = AudioPlayer(
        device_match=cfg.audio.device_match,
        sample_rate=cfg.audio.sample_rate,
    )
    server = FishTTSServer(cfg.server.socket_path, engine, player)
    asyncio.run(server.start())


if __name__ == "__main__":
    app()
```

Create `src/fish_tts/__main__.py`:

```python
from fish_tts.cli import app

app()
```

**Step 4: Run test to verify it passes**

Run: `cd ~/workspaces/dev/projects/fish-tts && uv run pytest tests/test_cli.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/fish_tts/cli.py src/fish_tts/__main__.py tests/test_cli.py
git commit -m "feat: add CLI entry point with serve command"
```

---

### Task 7: Remove Scaffold Boilerplate and Run All Tests

**Files:**
- Delete: any unused template files
- Run: full test suite + lint

**Step 1: Run full test suite**

Run: `cd ~/workspaces/dev/projects/fish-tts && uv run pytest -v`
Expected: All tests PASS

**Step 2: Run linter**

Run: `cd ~/workspaces/dev/projects/fish-tts && just check`
Expected: No lint errors (fix any that appear with `just fix`)

**Step 3: Commit any fixes**

```bash
git add -A
git commit -m "chore: clean up scaffold boilerplate, fix lint"
```

---

### Task 8: Download Model and Integration Test

This task requires GPU access and the model weights.

**Step 1: Accept the model license on HuggingFace**

Visit https://huggingface.co/fishaudio/s1-mini and accept the CC-BY-NC-SA-4.0 license. Then:

```bash
huggingface-cli login  # if not already logged in
```

**Step 2: Download the model**

```bash
huggingface-cli download fishaudio/openaudio-s1-mini --local-dir ~/models/openaudio-s1-mini
```

Expected: Checkpoint files downloaded to `~/models/openaudio-s1-mini/` (model.pth, codec.pth, config.json, tokenizer.tiktoken, special_tokens.json)

**Step 3: Create a test config**

Create `~/.config/fish-tts/config.toml`:

```toml
[model]
checkpoint_path = "~/models/openaudio-s1-mini"
compile = false
half = true

[audio]
device_match = "AirPods"
```

**Step 4: Manual smoke test**

```bash
cd ~/workspaces/dev/projects/fish-tts
uv run fish-tts serve &

# In another terminal:
echo "Hello, this is a test of the fish TTS system." | socat - UNIX-CONNECT:/run/user/1000/fish-tts.sock
```

Expected: Hear "Hello, this is a test of the fish TTS system." through AirPods. Socket should print `READY` then `OK`.

**Step 5: Commit config and any fixes**

```bash
git add -A
git commit -m "chore: add integration test notes and any fixes from smoke test"
```
