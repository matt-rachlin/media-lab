---
doc_id: m-kokoro-claude
title: m-kokoro
zone: code
kind: claude
status: active
owner: m
created: '2026-03-04'
last_updated: '2026-03-04'
last_verified: '2026-07-09'
tags:
- code
- claude
- m-kokoro
---
# m-kokoro

Lightweight TTS daemon using Kokoro-82M with Unix socket server and CLI client.

## Stack
- Python 3.12+ (uv, ruff, hatchling), kokoro, PyTorch (cu126), sounddevice, Typer
- systemd user service (Type=notify via sdnotify)

## Commands
- `just setup` — install deps + PyTorch cu126
- `just dev *args` — run daemon (`m-kokorod`)
- `just run *args` — run CLI client (`kokoroctl`)
- `just test` — run pytest
- `just lint` / `just fix` — ruff linting
- `just install` — install systemd service
- `just enable` — enable and start service

## Architecture
- `src/m_kokoro/daemon.py` — systemd-notify daemon entry point
- `src/m_kokoro/server.py` — Unix socket server accepting TTS requests
- `src/m_kokoro/speech_pipeline.py` — Kokoro-82M inference pipeline
- `src/m_kokoro/sentence_detector.py` — splits text into sentences for streaming
- `src/m_kokoro/audio_output.py` — sounddevice audio playback
- `src/m_kokoro/protocol.py` — client/server message protocol
- `src/m_kokoro/cli.py` — Typer CLI client (`kokoroctl`)
- `src/m_kokoro/config.py` — configuration
- `systemd/m-kokoro.service` — systemd user unit
