# MIGRATION_NOTES.md

Per-script status. "Covered" means the pattern is now expressible via the toolkit.
"Legacy-only" means the script remains the canonical implementation — usually because
it's a one-off production (custom audio composition, scripted choreography, very specific
asset layout) where extraction into general utilities would add more code than it saves.

## reels.py covers

| Legacy | Now |
|---|---|
| `ab_dissolve_reel.py` | `reels.dissolve_reel(frame_a_rgba, frame_b_rgb, output, ...)` — covers the yellow -> A -> bg-fade -> B -> hold -> fade sequence with phase durations as kwargs. Defaults match the legacy timeline. |
| `akm_muller_uv_gif.py` | `reels.uv_visible_reel(visible, uv, output, mask=..., ramp_up=2, uv_hold=1, ramp_down=2, visible_hold=1)`. Mp4 output by default; for GIF, render frames then call ffmpeg palettegen+paletteuse (see legacy script for the two-pass invocation). |
| `lyons_certo_uv_reel.py` | Two-step: `reels.pan_zoom_reel` for the zoom + `reels.uv_visible_reel` for the flicker. Combining them into a single helper would re-introduce script-specific timing — kept separate. |
| `coyle_crunk_reel.py` | `reels.pan_zoom_reel(image, output, waypoints=[(cx, cy, vp_w, dur), ...])`. The title-overlay phase (text dissolve in/hold/out) is NOT yet generalised — see TODO below. |

## effects.py covers

| Legacy | Now |
|---|---|
| `skull_blocks.py` | `effects.FallingBlocks` (grid, palette, place/clear_row/render). Audio + scripted piece sequence stay in caller. |
| `skull_invaders.py` | `effects.InvaderSwarm` (grid, march, kill, render). Bullets/scoring/sound effects stay in caller. |
| `skull_pile.py` | `effects.PileAnimation` (spawn/step/render with simplified pairwise collisions). Rotation lookup table is not copied — sprite is rotated per-frame instead (slightly slower but simpler). |
| `skull_platformer.py` | `effects.platformer_background` + `effects.platformer_overlay`. Full game choreography (enemy AI, mushroom, level scrolling) stays in caller. |
| `skull_eq_eyes.py` | `effects.eq_pulse` / `effects.eq_pulse_in_mask` + `audio.spectrogram` + `audio.log_bands`. Audio composition stays in caller. |
| `pong_skull.py` | `effects.Pong` (step/render). AI tracking is built in; scripted scoring sequence stays in caller. |

## audio.py covers

| Legacy | Now |
|---|---|
| `skull_eq_eyes.py` audio analysis | `audio.spectrogram`, `audio.log_bands`, `audio.envelope_at_fps`. |
| `skull_spectrogram_eyes.py` audio analysis | `audio.spectrogram` (same). Per-eye rendering itself is custom — caller draws into the mask region. |
| Audio loading across legacy scripts | `audio.load_audio` / `audio.save_audio` / `audio.sync_to_video`. |

## palette.py covers

| Legacy | Now |
|---|---|
| `skull_palette.py` | `palette.classify_buckets(rgb)` + `palette.palettise_buckets`. Force-white set is now an optional argument instead of hardcoded. |
| (new) | `palette.extract_palette(rgb, k=8)` — k-means dominant colours (was not in legacy). |
| (new) | `palette.render_palette_strip(colors)`. |

## bgremove.py covers

| Legacy | Now |
|---|---|
| `remove_bg_b.py` | `bgremove.remove_bg(rgb)` |
| `remove_bg_glass.py` | `bgremove.remove_bg(rgb)` — 16-bit preservation is NOT covered (toolkit returns uint8); use the legacy script directly for 16-bit TIFFs. |
| `remove_bg_picks.py` | Caller iterates + `bgremove.remove_bg_batch(frames)` (model loaded once). |

The wrapper prefers `mfpp_apps.mcam.bgremove.load_model` if importable; otherwise loads RMBG-2.0 directly via transformers (mirrors the legacy scripts). This keeps imports lazy.

## Legacy-only (kept as-is, no refactor planned)

| Legacy | Why kept |
|---|---|
| `alien_transmission_reel.py` | Flicker pattern is covered, but the static-noise + inharmonic-bell audio composition is bespoke. |
| `skulleton.py` | Audio (continuous tone + hum + clicks) and the half-mask inverted-overlay logic are very specific; the underlying flicker maps to `reels.uv_visible_reel` if you peel off the overlay layer. |
| `skull_drunken_sailor.py` | A rhythm-peg sequencer is a category of its own; one production is not enough to design a general API around. |
| `snake_skull.py` | Snake game state machine; would need a generic 2D game-state abstraction. Not worth it yet. |
| `guitar_tab.py` | Karplus-Strong synthesizer for guitar tab — out of scope for a video toolkit. |

## TODOs

- **Text overlays** (`coyle_crunk_reel.py` title sequence). PIL/Inter font drawing with dissolve-in/hold/dissolve-out is the missing primitive. Tentative location: `core.Compositor.draw_text` or a new `tools/video/text.py`.
- **16-bit TIFF preservation in bgremove.py** — currently the toolkit returns uint8 RGBA. Add an opt-in path that mirrors `legacy/remove_bg_glass.py` (uint16 + tifffile output) once a video pipeline actually needs it (most reels are uint8).
- **GIF output** — `VideoBuilder` only emits mp4. For GIF, add a `VideoBuilder.finalize_gif()` that runs the two-pass `palettegen` / `paletteuse` chain (legacy reference: `akm_muller_uv_gif.py`).
- **Generalised game-loop scaffold** — `Pong`/`InvaderSwarm`/`FallingBlocks` each have step+render. A small `effects.GameLoop` base class would unify them and let `pile_animation` share scaffolding too. Not done yet — three samples is the minimum for a sane abstraction.
- **`mfpp_apps.mcam.bgremove` import** — declared as the preferred backend, but the import path is provisional. Update once mcam exposes a stable `load_model` / `predict_mask` API.
