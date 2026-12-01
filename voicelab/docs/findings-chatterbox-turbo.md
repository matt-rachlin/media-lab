# Finding: Chatterbox-Turbo gesture tags, 2026-08-12

> **Superseded in part.** The "2 of 9" verdict below is too harsh: an ASR
> pass later showed `[laugh]`, `[shush]`, `[groan]` and `[clear throat]` all
> produced audible events the AudioSet classifier could not see. See
> [`findings-cosyvoice2.md`](findings-cosyvoice2.md). The throughput numbers
> and the `exaggeration` no-op finding stand.

First real measurement of the question everything else was gated on.

## Setup

- `ResembleAI/chatterbox-turbo` via `chatterbox-tts` 0.1.7, PyTorch fp32, CPU
  (i9-12900K). Default voice, **no reference clip** - cloning was deliberately
  held out so the only variable is the tag.
- Carrier: *"Well, that is certainly something. {tag} I really did not expect
  it at all."*
- 9 gestures x 2 seeds, plus one untagged control per seed. Detector as in
  `calibration.md`.

## Throughput

**RTF 1.30-1.76, mean ~1.45** - about 1.5 s of compute per second of audio, so
a 4-5 s notification costs ~7 s. Unoptimised fp32 PyTorch; the MIT ONNX q8
build is untested and should be materially faster.

## Result

| gesture | tagged | control | delta | fired |
|---|---|---|---|---|
| gasp | 0.625 | 0.091 | **+0.533** | yes |
| sigh | 0.230 | 0.014 | **+0.217** | yes |
| laugh | 0.039 | 0.002 | +0.036 | no |
| sniff | 0.051 | 0.036 | +0.015 | no |
| groan | 0.017 | 0.004 | +0.014 | no |
| clear_throat | 0.032 | 0.024 | +0.009 | no |
| chuckle | 0.005 | 0.002 | +0.003 | no |
| cough | 0.003 | 0.000 | +0.002 | no |
| shush | 0.000 | 0.000 | +0.000 | no |

**2 of 9 fired** at delta >= 0.15.

## The important part: tags are not differentiated

Per-clip top detection, seed 0:

| tag | top detected |
|---|---|
| `[chuckle]` | gasp 0.48 |
| `[cough]` | sigh 0.57 |
| `[laugh]` | gasp 0.54 |
| `[sniff]` | gasp 0.52 |
| `[sigh]` | gasp 0.51 |
| `[shush]` | gasp 0.25 |
| `[clear throat]` | nothing (0.01) |
| control | gasp 0.10 |

Nearly every tag raises the *same* breath-like event rather than its own
class. So the tags do something - the delta over control is real and
consistent - but on this carrier they appear to insert a generic inhale
rather than a distinct gesture. `[clear throat]` did nothing at all.

## Confounds ruled out

- **`exaggeration` is a no-op in Turbo.** Generated at 0.0 / 0.5 / 1.0 with a
  fixed seed: the output files are **byte-identical** (md5 match). The
  parameter exists in the signature but does not affect Turbo's output, so
  "gestures were suppressed by a zero setting" is not the explanation.

## Confounds NOT ruled out

- **n=2 seeds.** Small. Directions were consistent, but magnitudes are noisy.
- **Detector confusion is plausible.** AudioSet's burst-shaped classes bleed
  into each other (see `calibration.md`), and short synthetic paralinguistics
  may not resemble the natural recordings AST was trained on. A classifier
  that says "gasp" may be mislabelling a real laugh.
- **One carrier sentence.** Tag behaviour may depend on surrounding context,
  punctuation, or position.
- **No human listening yet.** This is ultimately an auditory question and the
  samples have been sent for a listen. Human judgement overrides the
  classifier here.

## Not exercised

- ONNX q8 inference path (throughput number is fp32 PyTorch only).
- Voice cloning (`audio_prompt_path`) - held out by design.
- The audio-LLM judge tier, for placement and character-consistency calls.
- The 10 emotion/style tokens (`[angry]`, `[whispering]`, ...) - only the 9
  gesture tags were tested.
