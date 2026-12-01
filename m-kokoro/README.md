# m-kokoro

A small text-to-speech daemon built on Kokoro-82M. A background service holds the model and plays speech through your audio device; a command-line client sends it text over a Unix socket.

## Install

Python 3.12 or later and uv.

```bash
git clone https://github.com/matt-rachlin/media-lab
cd media-lab/m-kokoro
just setup        # dependencies, with CUDA 12.6 PyTorch
```

## Use

```bash
just dev                      # run the daemon in the foreground
uv run kokoroctl speak "Hello from Kokoro."
uv run kokoroctl stop
uv run kokoroctl status
uv run kokoroctl devices      # list audio output devices
```

To run it as a systemd user service:

```bash
just install      # copies systemd/m-kokoro.service to ~/.config/systemd/user
just enable
```

The unit file expects the checkout at `~/workspaces/dev/projects/m-kokoro`. Edit its `ExecStart` line if yours is elsewhere.

## Layout

| File | What it does |
|---|---|
| `src/m_kokoro/daemon.py` | The service entry point, with systemd readiness notification |
| `src/m_kokoro/server.py` | The Unix socket server |
| `src/m_kokoro/speech_pipeline.py` | Kokoro inference |
| `src/m_kokoro/sentence_detector.py` | Splits text into sentences so speech starts sooner |
| `src/m_kokoro/audio_output.py` | Playback |
| `src/m_kokoro/protocol.py` | The client and server messages |
| `src/m_kokoro/cli.py` | `kokoroctl` |

## Licences

This repository's code is MIT. See [LICENSE](LICENSE). Kokoro-82M and its voices have their own licence.
