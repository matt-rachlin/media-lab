from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


def _default_socket_path() -> Path:
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    return Path(runtime_dir) / "m-kokoro.sock"


@dataclass
class Config:
    # daemon
    socket_path: Path = field(default_factory=_default_socket_path)
    log_level: str = "info"

    # inference
    voice: str = "af_heart"
    lang_code: str = "a"
    speed: float = 1.0

    # audio
    audio_device: str = ""
    sample_rate: int = 24000
    block_size: int = 2400


_SECTION_FIELDS = {
    "daemon": {"socket_path", "log_level"},
    "inference": {"voice", "lang_code", "speed"},
    "audio": {"device", "sample_rate", "block_size"},
}

_AUDIO_REMAP = {"device": "audio_device"}


def load_config(
    config_path: Path | None = None,
    overrides: dict | None = None,
) -> Config:
    cfg = Config()

    if config_path and config_path.is_file():
        with open(config_path, "rb") as f:
            data = tomllib.load(f)

        for section, _fields in _SECTION_FIELDS.items():
            section_data = data.get(section, {})
            for key, value in section_data.items():
                attr = _AUDIO_REMAP.get(key, key)
                if attr in {f.name for f in cfg.__dataclass_fields__.values()}:
                    if attr == "socket_path":
                        value = Path(value)
                    setattr(cfg, attr, value)

    env_socket = os.environ.get("M_KOKORO_SOCKET")
    if env_socket:
        cfg.socket_path = Path(env_socket)

    if overrides:
        for key, value in overrides.items():
            if key == "socket_path":
                value = Path(value)
            if hasattr(cfg, key):
                setattr(cfg, key, value)

    return cfg
