---
doc_id: 2026-03-01-fish-tts-design
title: fish-tts Design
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
# fish-tts Design

Local TTS daemon using Fish Audio S1 Mini with Unix socket interface.

## Overview

A single-process Python daemon that accepts text phrases over a Unix socket and speaks them through AirPods using the Fish Audio S1 Mini model (0.5B params, ~5GB VRAM).

## Architecture

```
Client ──(Unix socket, \n-delimited text)──▶ fish-tts daemon
                                                │
                                     ┌──────────┴──────────┐
                                     │  fish-speech lib     │
                                     │  (direct inference)  │
                                     └──────────┬──────────┘
                                                │ WAV bytes
                                     ┌──────────┴──────────┐
                                     │  sounddevice         │
                                     │  → AirPods sink      │
                                     └─────────────────────┘
```

- Single daemon process, no inner HTTP server
- Uses fish-speech Python modules directly for inference
- Audio playback via sounddevice, routed to AirPods by device name match
- Single client at a time (rejects additional connections with BUSY)

## Protocol

**Socket:** `/run/user/1000/fish-tts.sock`

**Client → Server:**
- UTF-8 newline-delimited text, one phrase per line
- Empty lines ignored
- Close connection when done

**Server → Client:**
- `READY\n` — model loaded, ready for phrases
- `OK\n` — phrase playback complete
- `ERR: <message>\n` — error during inference or playback
- `BUSY\n` — another client is connected (then closes)

## Model Lifecycle

- Model loads into VRAM when a client connects
- Model stays loaded between phrases (no per-phrase reload)
- Model unloads and VRAM is freed when client disconnects
- torch.compile enabled for inference speedup (first phrase is slow due to compilation)

## Voice Cloning

- Reference audio file + transcript configured globally in config file
- Passed to fish-speech inference as reference for voice cloning
- No per-client or per-phrase voice switching

## Audio Routing

- Uses sounddevice library for playback
- Finds AirPods by substring match against PipeWire device descriptions
- Re-queries devices on playback error (handles AirPods reconnection)
- Audio always goes to AirPods regardless of system default output

## Configuration

File: `~/.config/fish-tts/config.toml`

```toml
[server]
socket_path = "/run/user/1000/fish-tts.sock"

[model]
checkpoint_path = "~/models/openaudio-s1-mini"
compile = true
half = true

[voice]
reference_audio = "~/models/fish-tts/reference.wav"
reference_transcript = "The transcript of the reference audio."

[audio]
device_match = "AirPods"
sample_rate = 44100
```

## Project Structure

```
src/fish_tts/
├── __init__.py
├── __main__.py       # entry point
├── server.py         # asyncio Unix socket server
├── inference.py      # fish-speech model loading/inference
├── audio.py          # sounddevice playback + AirPods routing
└── config.py         # TOML config loading
```

## Dependencies

- fish-speech (from git) — model inference
- sounddevice — audio playback via PipeWire
- torch, torchaudio — via fish-speech
- tomllib (stdlib 3.11+) — config parsing

## Constraints

- RTX 3080 Ti, 12GB VRAM, CUDA 12.8, PyTorch cu126
- S1-mini uses ~5GB VRAM — plenty of headroom
- Model is gated on HuggingFace (CC-BY-NC-SA-4.0, non-commercial)
- 3-6s latency on first phrase due to torch.compile warmup
- S1-mini outputs at 44.1kHz

## Out of Scope (for now)

- systemd service unit
- Multiple simultaneous clients
- Per-phrase voice selection
- Streaming audio (play chunks as they generate)
- CLI client tool
