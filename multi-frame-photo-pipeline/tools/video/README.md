# tools/video — multi-frame-photo-pipeline video toolkit

A small, composable Python toolkit for building short videos (Instagram Reels, GIFs,
comparison animations) from glass-pendant photography.

The toolkit refactors the patterns from the legacy script collection in `legacy/`
into reusable modules. The legacy scripts remain as a reference catalog — many of
them are one-off productions kept for posterity and direct re-use.

## Modules

| Module | Purpose |
|---|---|
| `core.py` | `VideoBuilder` (ffmpeg writer), `FrameSource` (frame iterators), `Compositor` (blend / dissolve / wipe / overlay), helpers (`load_rgb`, `load_rgba`, `fit_to_width`, `smoothstep`) |
| `reels.py` | High-level reel patterns: `dissolve_reel`, `uv_visible_reel`, `pan_zoom_reel`, `comparison_grid_reel` |
| `effects.py` | Frame effects: `FallingBlocks`, `eq_pulse`, `platformer_overlay`, `InvaderSwarm`, `PileAnimation`, `Pong` |
| `audio.py` | WAV load/save, `envelope`, `spectrogram`, `log_bands`, `sync_to_video` |
| `palette.py` | Palette extraction: `extract_palette` (k-means), `classify_buckets` (HSV rules), `render_palette_strip` |
| `bgremove.py` | RMBG-2.0 wrapper (`remove_bg`, `remove_bg_batch`, `composite_on_bg`) |
| `cli.py` | `python -m tools.video.cli dissolve / uv-visible / palette / bg-remove / pan-zoom` |
| `legacy/` | Original one-off scripts (preserved for reference and direct invocation) |

## Conventions

- All public functions accept and return `numpy` arrays in **RGB uint8** (H, W, 3) or RGBA (H, W, 4).
- Video writes go through `core.VideoBuilder` (ffmpeg, libx264, yuv420p, CRF 18, faststart).
- ffmpeg discovery: prefers system `ffmpeg`, falls back to `imageio-ffmpeg` if installed.
- Audio is mono float32 in `[-1, 1]`.

## Quick examples

```python
from tools.video.core import load_rgb, load_rgba
from tools.video.reels import dissolve_reel

a = load_rgba("a.png")
b = load_rgb("b.png")
dissolve_reel(a, b, "out.mp4", width=1080, height=1920)
```

```python
from tools.video.core import VideoBuilder, Compositor, FrameSource

with VideoBuilder(1080, 1080, fps=30).open("out.mp4") as vb:
    for frame in FrameSource.from_dir("frames/", "*.png"):
        vb.add_frame(frame)
```

```bash
python -m tools.video.cli dissolve --a a.png --b b.png --out out.mp4
python -m tools.video.cli uv-visible --visible v.tif --uv uv.tif --mask m.png --out reel.mp4
python -m tools.video.cli palette --src image.png --out palette.png --k 10
```

## Legacy script -> toolkit mapping

| Legacy script | Replaced by |
|---|---|
| `legacy/ab_dissolve_reel.py` | `reels.dissolve_reel` |
| `legacy/akm_muller_uv_gif.py` | `reels.uv_visible_reel` (GIF output via ffmpeg palettegen on PNG dump — call from script) |
| `legacy/lyons_certo_uv_reel.py` | `reels.uv_visible_reel` + `reels.pan_zoom_reel` |
| `legacy/alien_transmission_reel.py` | (kept in legacy/) flicker + bell audio is a one-off |
| `legacy/coyle_crunk_reel.py` | `reels.pan_zoom_reel` (title overlay TBD — see MIGRATION_NOTES) |
| `legacy/skulleton.py` | `reels.uv_visible_reel` (base flicker) + `effects.*` for inverted overlays |
| `legacy/skull_blocks.py` | `effects.FallingBlocks` |
| `legacy/skull_invaders.py` | `effects.InvaderSwarm` |
| `legacy/skull_pile.py` | `effects.PileAnimation` |
| `legacy/skull_platformer.py` | `effects.platformer_background` + `effects.platformer_overlay` |
| `legacy/skull_eq_eyes.py` | `effects.eq_pulse` / `effects.eq_pulse_in_mask` + `audio.spectrogram` / `audio.log_bands` |
| `legacy/skull_spectrogram_eyes.py` | `audio.spectrogram` + per-eye render (custom) |
| `legacy/pong_skull.py` | `effects.Pong` |
| `legacy/skull_drunken_sailor.py` | (kept in legacy/) rhythm-peg sequencing is one-off |
| `legacy/snake_skull.py` | (kept in legacy/) snake game state machine — not yet generalised |
| `legacy/skull_palette.py` | `palette.classify_buckets` + `palette.palettise_buckets` |
| `legacy/guitar_tab.py` | (kept in legacy/) Karplus-Strong synth — not in toolkit scope |
| `legacy/remove_bg_b.py` / `_glass.py` / `_picks.py` | `bgremove.remove_bg` (+ `composite_on_bg`) |

See `MIGRATION_NOTES.md` for per-script details.
