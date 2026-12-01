# fish-tts

A local text-to-speech daemon built on Fish Audio's S1 Mini model. It listens on a Unix socket, loads the model when a client connects, speaks what it is sent through a chosen audio device, and unloads when the client leaves.

One process, one client at a time. It needs an NVIDIA GPU; the project notes record about 5 GB of VRAM at half precision on the card it was developed on.

## Install

Python 3.12 or later, uv, and the PortAudio development package from your distribution.

```bash
git clone https://github.com/matt-rachlin/media-lab
cd media-lab/fish-tts
just setup
```

Download the S1 Mini checkpoint separately and point the config at it.

## Configure

`~/.config/fish-tts/config.toml`:

```toml
[server]
socket_path = "/run/user/1000/fish-tts.sock"

[model]
checkpoint_path = "~/models/openaudio-s1-mini"
compile = false
half = true

[audio]
device_match = "Speakers"     # substring of the output device's name
sample_rate = 44100

[voice]
reference_audio = "~/path/to/reference.wav"
reference_transcript = "Text spoken in the reference audio"
```

## Run

```bash
just run serve
```

The protocol is newline-delimited UTF-8 text over the socket. The daemon answers `READY`, `OK`, `ERR: <message>` or `BUSY`.

## Layout

| File | What it does |
|---|---|
| `src/fish_tts/cli.py` | The `serve` command |
| `src/fish_tts/server.py` | The asyncio socket server |
| `src/fish_tts/inference.py` | The wrapper around fish-speech |
| `src/fish_tts/audio.py` | Device selection, resampling and playback |
| `src/fish_tts/config.py` | Configuration |

`.project-root` is a marker file fish-speech needs at the repository root.

## Licences

This repository's code is MIT. See [LICENSE](LICENSE). It depends on [fish-speech](https://github.com/fishaudio/fish-speech) and the S1 Mini weights, which have their own licences; read them before any use beyond personal experiment. Cloning a voice needs the consent of the person whose voice it is.
