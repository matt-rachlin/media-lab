# CosyVoice2 prose direction (`inference_instruct2`)

2026-08-12. CosyVoice's actual differentiator: a free-form natural-language
instruction that composes with a reference clip, so delivery can be directed
*and* a voice cloned in one call. Qwen3-TTS cannot do both at once;
Chatterbox has no equivalent at all.

Gesture detection is the wrong instrument for this - "sound excited" is a
prosody change, not a discrete event - so the measurement is acoustic. A
neutral instruction is the baseline, so the code path is identical and only
the wording varies. 7 instructions x 2 seeds, English, 24 kHz.

## Result

| instruction | duration | median F0 | F0 spread | level | reading |
|---|---|---|---|---|---|
| neutral | — | 156.7 Hz | 46.1 | — | baseline |
| **weary** | **+32.4%** | **-12.0%** | **22.6** | -0.0 dB | **works** |
| **slow** | **+18.4%** | +6.4% | 37.1 | -1.2 dB | **works** |
| whisper | -11.5% | -9.9% | 21.7 | -1.1 dB | partial |
| excited | -12.3% | -1.2% | 46.7 | -0.4 dB | mostly fails |
| angry | +10.7% | -12.7% | 24.9 | **-2.2 dB** | **backwards** |
| laughing | -1.2% | -2.8% | 39.5 | -0.2 dB | no effect |

## What this says

**Prose direction works in one direction only: downward.**

- **Low-arousal instructions work well.** "Weary" produced textbook tired
  delivery - a third longer, 12% lower in pitch, and prosody flattened from
  46 Hz of F0 spread to 23. "Slow" lengthened by 18%. These are real,
  consistent, and audible.
- **High-arousal instructions fail, and "angry" fails backwards.** Excited
  should raise pitch and level; it moved neither. Angry should be louder and
  higher; it came out **2.2 dB quieter and 12.7% lower in pitch** - the
  opposite of the instruction.
- **The common failure mode is flattening.** F0 spread drops for weary,
  whisper *and* angry alike. The model's general response to being directed
  is to reduce prosodic variation, which happens to be right for tired and
  wrong for furious.
- **It does not produce gestures.** "Laugh while you say this, amused and
  giggling" yielded no laugh annotation on either seed, and barely moved any
  acoustic measure. Prose direction and gesture tags are orthogonal
  capabilities; instruct cannot substitute for `<laughter>`.

## Why this matters for the persona pipeline

The original plan wanted a corpus with wide emotional range so the student
would inherit that range. On this evidence CosyVoice can supply the
low-arousal half of that range convincingly and cannot supply the
high-arousal half at all. A corpus generated this way would be
systematically skewed toward flat, tired, slow delivery - and since
single-speaker fine-tuning inherits the corpus's prosodic distribution, the
resulting voice would be permanently subdued.

That is a more serious problem for the persona plan than the gesture
unreliability, because it is a *bias* rather than *noise*: filtering removes
noise, but cannot add range the teacher never produced.

## Caveats

n=2 seeds. English only, with a Chinese-accented reference clip - the model
is Chinese-first and the high-arousal failures may be language-specific.
Acoustic proxies are not perception: a human should confirm that "angry"
really does sound wrong rather than merely measuring low. Untested:
`<strong>` emphasis, dialect instructions (the documented strength),
Fun-CosyVoice3, and combining instruct with an English reference.
