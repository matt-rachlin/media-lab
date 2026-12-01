# tools/video/legacy — original one-off scripts

Captured from `/data/projects/py-videos/`. Patterns have been refactored into the
toolkit modules one level up (`tools/video/`). These scripts are kept for direct
re-use and as concrete reference implementations.

All scripts use `uv run` shebangs with inline PEP 723 dependencies.

## Reels / sequences

| Script | Purpose | Key deps |
|---|---|---|
| `ab_dissolve_reel.py` | IG reel (1080x1920): yellow -> a.png -> dissolve to b.png -> fade to black. | cv2, numpy, PIL, ffmpeg |
| `alien_transmission_reel.py` | "Alien transmission" reel: flicker a/b on yellow then black, static + inharmonic bell audio. | cv2, numpy, PIL, ffmpeg |
| `coyle_crunk_reel.py` | IG reel that pans around a square photo with title overlay ("Coyle x Crunklestein"). | cv2, numpy, PIL, ffmpeg |
| `lyons_certo_uv_reel.py` | Lyons-Certo lime pendant: zoom out while flickering between normal and UV photos. | cv2, numpy, PIL, ffmpeg |
| `pong_skull.py` | Vertical Pong with AKM-Muller skull as ball; score ticks to 420-69. | cv2, numpy, PIL, ffmpeg, wave |
| `skulleton.py` | Flicker between color/uv base layers with random inverted overlays + half-masks. | cv2, numpy, ffmpeg, wave |
| `skull_blocks.py` | Tetris-inspired falling blocks; skull as 2x2 piece, chiptune audio. | cv2, numpy, PIL, ffmpeg, wave |
| `skull_drunken_sailor.py` | Rhythm-peg video: skull bounces off tilted blocks, each hit plays a note of "Drunken Sailor". | cv2, numpy, PIL, ffmpeg, wave |
| `skull_eq_eyes.py` | Skull with graphic-equalizer bars rendered inside eye sockets, harmonic audio. | cv2, numpy, PIL, ffmpeg, wave |
| `skull_invaders.py` | Space Invaders scene; skull as player ship picking off aliens. | cv2, numpy, PIL, ffmpeg, wave |
| `skull_pile.py` | 2D rigid-body physics sim: tiny skulls rain and pile up (gravity, friction, rotation). | cv2, numpy, PIL, ffmpeg, wave |
| `skull_platformer.py` | Mario-style platformer with skull player, mushroom power-up, chiptune audio. | cv2, numpy, ffmpeg, wave |
| `skull_spectrogram_eyes.py` | Skull with live audio spectrogram rendered inside each eye socket. | cv2, numpy, PIL, ffmpeg, wave |
| `snake_skull.py` | Snake game reel; skull is the head, body chains behind, chomp tone per apple. | cv2, numpy, PIL, ffmpeg, wave |

## GIF / animation

| Script | Purpose | Key deps |
|---|---|---|
| `akm_muller_uv_gif.py` | Looping 1080x1080 IG GIF: AKM-Muller skull pendant flicker between regular and UV with controlled backgrounds. | cv2, numpy, PIL, ffmpeg |

## Background removal

| Script | Purpose | Key deps |
|---|---|---|
| `remove_bg_b.py` | RMBG-2.0 on `~/Pictures/b.png` -> `b_nobg.png`. | torch, transformers, PIL, kornia, timm |
| `remove_bg_glass.py` | RMBG-2.0 on `~/GLASS/s1_hdr_spdmef.tif`, preserves 16-bit color (RGBA TIFF). | torch, transformers, PIL, tifffile, kornia |
| `remove_bg_picks.py` | Batch RMBG-2.0 over `~/GLASS/picks/`, writes 16-bit RGBA TIFFs alongside each source. | torch, transformers, PIL, tifffile, kornia |

## Asset extraction

| Script | Purpose | Key deps |
|---|---|---|
| `skull_palette.py` | Quantize every pixel into one of 10 named HSV color buckets, replace with bucket-mean color. | cv2, numpy |
| `guitar_tab.py` | Tiny guitar-tab synthesiser; Karplus-Strong plucked-string WAV from 6-line tab text. | numpy, wave |
