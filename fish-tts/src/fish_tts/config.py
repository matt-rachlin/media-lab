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
