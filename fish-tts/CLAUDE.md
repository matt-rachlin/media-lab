---
doc_id: fish-tts-claude
title: fish-tts
zone: code
kind: claude
status: active
owner: m
created: '2026-03-01'
last_updated: '2026-06-17'
last_verified: '2026-06-17'
tags: [code, claude, fish-tts]
---
# fish-tts

Local TTS daemon using Fish Audio S1 Mini (0.5B). Single-process asyncio, single client at a time, Unix socket. ~5 GB VRAM on the 3080 Ti at FP16; model loads on connect (~7 s), unloads on disconnect.

## Quick start

```bash
just setup           # install deps
just run serve       # start daemon
just test
just check / fix     # lint + format
```

## Protocol

Newline-delimited UTF-8 over `/run/user/1000/fish-tts.sock`: `READY` / `OK` / `ERR: <msg>` / `BUSY`.

## Config

`~/.config/fish-tts/config.toml`:

```toml
[server]
socket_path = "/run/user/1000/fish-tts.sock"

[model]
checkpoint_path = "~/models/my-models/openaudio-s1-mini"
compile = false
half = true

[audio]
device_match = "AirPods"
sample_rate = 44100

[voice]
reference_audio = "~/path/to/reference.wav"
reference_transcript = "Text spoken in the reference audio"
```

## Layout

`src/fish_tts/`: `cli.py` (Typer serve), `config.py`, `server.py` (asyncio socket), `inference.py` (fish-speech wrapper), `audio.py` (device match + resample + playback).

## Deps

`fish-speech[cu126]` (git), `sounddevice`, `typer`. System: `portaudio-devel`.

## Gotchas

- `torchaudio` 2.10 dropped `list_audio_backends()` — patched in `inference.py`.
- fish-speech requires a `.project-root` marker (pyrootutils) at repo root.
- Audio device selection prefers stereo output devices; capture/monitor matches are deprioritized.
- Model outputs 44100 Hz — auto-resampled if the device sample rate differs.
