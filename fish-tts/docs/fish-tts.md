---
doc_id: fish-tts
title: fish-tts
zone: code
kind: guide
status: active
owner: m
created: '2026-03-01'
last_updated: '2026-03-01'
last_verified: '2026-07-09'
tags:
- code
- guide
- fish-tts
---
# fish-tts

A local TTS daemon that synthesizes speech using the Fish Audio S1 Mini model and plays it through a specific audio device. Other programs connect over a Unix socket, send text phrases, and fish-tts speaks them one at a time.

## How It Works

fish-tts is a single-process asyncio daemon. When a client connects to its Unix socket, the daemon loads the S1 Mini model into GPU memory (~5GB VRAM, ~7 seconds). The client then sends newline-delimited text phrases. For each phrase, the daemon:

1. Runs inference through the fish-speech engine to generate audio
2. Resamples the audio to match the output device's sample rate
3. Plays the audio through the configured device (e.g., AirPods)
4. Responds with `OK`

When the client disconnects, the model unloads from VRAM. Only one client can connect at a time — additional connections receive `BUSY` and are closed.

## Components

| File | Purpose |
|------|---------|
| `cli.py` | Typer CLI with a single `serve` command |
| `config.py` | Loads TOML config into dataclasses |
| `server.py` | asyncio Unix socket server, manages client lifecycle |
| `inference.py` | Wraps fish-speech: model loading, synthesis, unloading |
| `audio.py` | Finds output devices by name, resamples audio, plays via sounddevice |

**Inference** uses fish-speech's `TTSInferenceEngine` with a thread-safe LLaMA queue and DAC decoder. Blocking operations (model load, synthesis, playback) run in a thread executor so the asyncio event loop stays responsive.

**Audio routing** searches PipeWire/PulseAudio devices by name substring match, preferring stereo output devices over capture/monitor devices. Audio is resampled from the model's native 44100Hz to the device's sample rate using linear interpolation.

**Voice cloning** is supported via a reference audio file and transcript in the config. When configured, every synthesis call includes the reference for voice matching.

## Protocol

The wire protocol is newline-delimited UTF-8 over a Unix socket:

```
Client connects
  <- READY                    # model loaded, ready for input
  -> Hello world.\n           # client sends a phrase
  <- OK                       # phrase synthesized and played
  -> Another phrase.\n
  <- OK
  -> (disconnect)             # model unloads
```

Error and busy responses:

```
  <- ERR: CUDA out of memory  # synthesis failed
  <- BUSY                     # another client is already connected
```

## Configuration

Config file: `~/.config/fish-tts/config.toml`

```toml
[model]
checkpoint_path = "~/models/my-models/openaudio-s1-mini"
compile = false    # torch.compile for faster inference (slower startup)
half = true        # FP16 precision (recommended for 12GB VRAM)

[audio]
device_match = "AirPods"    # substring match against device names
sample_rate = 44100         # model's native output rate

[server]
socket_path = "/run/user/1000/fish-tts.sock"

[voice]
reference_audio = "~/voice/reference.wav"        # optional: voice cloning
reference_transcript = "Text spoken in the clip"  # required with reference_audio
```

All sections and fields are optional with sensible defaults.

## Setup

Requirements:
- Python 3.12+
- NVIDIA GPU with CUDA support (~5GB VRAM)
- `portaudio-devel` system package

```bash
# Install
git clone git@github.com:matt-rachlin/fish-tts.git
cd fish-tts
uv sync

# Download the model (requires HuggingFace access)
huggingface-cli download fishaudio/openaudio-s1-mini --local-dir ~/models/openaudio-s1-mini

# Create config
mkdir -p ~/.config/fish-tts
cat > ~/.config/fish-tts/config.toml << 'EOF'
[model]
checkpoint_path = "~/models/openaudio-s1-mini"
half = true

[audio]
device_match = "AirPods"
EOF
```

## Usage

Start the daemon:

```bash
fish-tts serve
# or with a custom config
fish-tts serve --config /path/to/config.toml
```

Connect and send text (Python):

```python
import socket

sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect("/run/user/1000/fish-tts.sock")

# Wait for model to load
assert sock.recv(4096).strip() == b"READY"

# Send phrases
sock.sendall(b"Hello, this is a test.\n")
assert sock.recv(4096).strip() == b"OK"

sock.sendall(b"Another sentence to speak.\n")
assert sock.recv(4096).strip() == b"OK"

sock.close()  # model unloads
```

Connect with socat:

```bash
socat - UNIX-CONNECT:/run/user/1000/fish-tts.sock
# Wait for "READY", then type phrases and press enter
```

## Tech Stack

- **Model:** Fish Audio S1 Mini (0.5B params, dual_ar architecture)
- **Inference:** fish-speech Python library (PyTorch, CUDA)
- **Audio:** sounddevice + PortAudio (PipeWire/PulseAudio)
- **Server:** asyncio Unix socket
- **CLI:** Typer
- **Config:** TOML (stdlib tomllib)
- **Build:** Hatchling, uv
