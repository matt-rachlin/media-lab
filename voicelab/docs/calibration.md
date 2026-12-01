# Detector calibration

Measured 2026-08-12 on an i9-12900K, CPU only, with
`MIT/ast-finetuned-audioset-10-10-0.4593` (BSD-3-Clause).

## Controls

| clip | source | licence | `laugh` peak |
|---|---|---|---|
| clean human laughter | Commons `Bursting out laughing.ogg` | public domain | **0.402** |
| synthetic speech, no gesture | `espeak-ng`, 16 kHz mono | n/a | **0.002** |

A ~200x separation, which is what makes `DEFAULT_THRESHOLD = 0.30` a
defensible starting point. It is a starting point, not a validated
operating threshold - see below.

## Why `compare` is the real gate

Three findings from calibration argue against trusting absolute scores:

1. **Cross-gesture confusion is real.** The clean laughter clip scored
   `sneeze` at **0.879** - higher than `laugh`. Explosive onsets look alike
   to AudioSet, so `sneeze`, `cough`, `gasp` and `laugh` bleed into each
   other. An absolute threshold on the wrong class will read as a firing
   gesture.
2. **Scores are content-dependent.** A crowd recording
   (`72844 lonemonk approx-800-laughter-and-clapter-1.wav`, CC BY 3.0) that
   genuinely contains laughter peaked at only 0.102, because it is dominated
   by applause - correctly reported as `Applause` at 0.78. Real events can
   score low when mixed.
3. **Thresholds will drift per voice and per TTS model**, and nothing in the
   published literature calibrates them for synthetic speech.

So the trustworthy test is differential: synthesise the same line with and
without the tag, hold voice and detector constant, and look at the delta.
`voicelab compare` does this. Use absolute `check` only after calibrating
against known-good and known-bad examples *for the specific voice*.

## Windowing

AST expects 10.24 s inputs. Short windows are zero-padded, which dilutes the
signal, but tiling the window to fill the buffer measured *worse* than
zero-padding (0.050 vs 0.080 on the same 1.6 s window), so zero-padding is
what the detector uses. Position resolution therefore trades against per
window signal strength; 1.6 s windows at 0.4 s hop is the current compromise.

## Contaminant classes

`CONTAMINANT_CLASSES` (Applause, Crowd, Cheering, Music, Silence) exist to
catch clips that are not clean single-speaker speech. A "laugh" that is
really an audience is not a gesture the TTS produced, and such a clip should
be dropped from any training corpus rather than counted as a success.
