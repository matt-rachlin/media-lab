# Emotion tokens make Chatterbox's gestures work

2026-08-12. Prompted by the question of whether a gesture fires more
reliably when the surrounding emotional context matches it - a `[laugh]` in a
flat, neutral sentence being off-distribution relative to real training data,
where laughs occur in amused speech.

**It does, and the effect is large.** Chatterbox-Turbo, rp=1.0, 11 seeds,
laugh annotated by the validated Whisper detector:

| prompt | fires |
|---|---|
| `[laugh]` | **2/11 (18%)** |
| `[happy] [laugh]` | **8/11 (73%)** |

A 4x improvement, from unusable to workable, by prefixing one token.

## Secondary findings, 3 seeds each

| variant | hits |
|---|---|
| `[happy] [laugh]` | 3/3 |
| `[angry] [laugh]` | 2/3 |
| `[laugh]` in amusing text ("Oh that is absolutely ridiculous...") | 2/3 |
| `[happy]` alone, no gesture tag | 1/3 |
| `[laugh]` in neutral text | 1/3 |

Two things this suggests, both tentative at n=3:

- **It is not purely congruence.** `[angry] [laugh]` also beat the bare
  gesture. Any emotion token seems to help, which points at the emotion token
  putting the model into a paralinguistic mode rather than at emotional
  agreement per se. The gesture token then selects which sound.
- **Content congruence helps too, independently.** Moving the same bare
  `[laugh]` into an amusing sentence lifted it from 1/3 to 2/3, with no
  emotion token at all.
- **`[happy]` alone produced a laugh once**, with no gesture tag - so the
  emotion tokens can trigger gestures by themselves.

## Why this was missed

The 10 emotion/style tokens (`[happy]`, `[angry]`, `[dramatic]`,
`[sarcastic]`, `[whispering]`, `[crying]`, `[fear]`, `[surprised]`,
`[narration]`, `[advertisement]`) are present in `added_tokens.json` but
**undocumented** - Resemble's own support answer lists only the nine gesture
tags. Every earlier experiment here tested gestures in isolation because the
documented surface implied they stood alone.

## Consequences

- **Chatterbox-Turbo becomes usable.** 73% with a one-token prefix, against
  the ~33% that made a corpus pipeline look untenable. Generate 1.5x and
  filter, rather than 3x.
- **The corpus recipe changes**: gesture tags should always be paired with an
  emotion token, and ideally placed in content that fits.
- **Untested and now worth testing**: the same trick on CosyVoice2 - its
  `inference_instruct2` prose direction ("amused, delighted") combined with
  `[laughter]`, which is the direct analogue and was never tried together.
  Note that instruct's measured weakness is high-arousal states, so an
  "amused" instruction may not deliver what "happy" does for Chatterbox.

## Caveats

n=11 for the headline pair, n=3 for the secondary variants - enough to
establish the direction, not the exact rate. One carrier sentence, one
gesture (`laugh`); whether `[happy]` helps `[cough]` or `[gasp]`, which never
fired at all, is unknown and there is no reason to assume it does. Detector
is the Whisper annotation tier, validated against one human-confirmed clip.

## It does not transfer to CosyVoice - it backfires

Tested the direct analogue: `inference_instruct2` with an amused instruction
("Speak in an amused, delighted, laughing tone") combined with `[laughter]`.
6 seeds, same carrier, neutral instruction as baseline.

| case | per-seed | hits |
|---|---|---|
| `[laughter]` + neutral instruct | `L...LL` | **3/6** |
| `[laughter]` + amused instruct | `....L.` | **1/6** |
| `<laughter>` span + amused instruct | `L.....` | 1/6 |
| amused instruct alone | `......` | 0/6 |

The amused instruction **suppressed** the gesture, 3/6 down to 1/6 - the
opposite of what `[happy]` does for Chatterbox.

This is mechanistically consistent with the acoustic measurements in
`findings-cosyvoice-instruct.md`: CosyVoice's general response to any
instruction is to **flatten prosody** (F0 spread dropped for weary, whisper
*and* angry alike). A laugh needs prosodic energy, so flattening works
against it. The instruction and the gesture are competing for the same
prosodic budget.

So the two models want opposite handling:

- **Chatterbox**: pair every gesture tag with an emotion token. 18% -> 73%.
- **CosyVoice**: keep the instruction neutral when you want a gesture. Prose
  direction and gesture tags do not compose; use one or the other.

Incidental: `[laughter]` under `inference_instruct2` with a neutral
instruction scored 3/6, against 1/3 previously measured through
`inference_cross_lingual`. Suggestive that the instruct2 path is the better
one even when the instruction says nothing, but the two rates are within
noise of each other at this sample size - not a claim, a thing to check.
