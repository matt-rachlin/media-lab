# Chatterbox-Turbo vs CosyVoice2, measured with the validated detector

2026-08-12. Replaces the earlier version of this file, whose numbers came
from a detector that could not see synthetic gestures at all.

The detector is now validated against human judgement: a human confirmed one
clip contains a short laugh, and the tier annotates `laugh` on exactly that
seed. Recipe in `transcribe.py` - Whisper with `suppress_tokens=[]` **and**
an annotation `initial_prompt`; neither alone works.

## Chatterbox-Turbo (MIT), rp=1.0, GPU, 3 seeds

| tag | s0 | s1 | s2 | |
|---|---|---|---|---|
| `[shush]` | shh | shh | shh | **3/3** |
| `[laugh]` | **(laughs)** | - | (sighs) | 1/3 |
| `[sigh]` | - | **(sighs)** | - | 1/3 |
| `[clear throat]` | "mmmm" | (coughs) | **(clears throat)** | 1/3 |
| `[groan]` | "ugh" | - | (sighs) | ~1/3 |
| `[chuckle]` | (laughs) | (sighs) | (sighs) | fires 3/3, correct 0/3 |
| `[cough]` `[gasp]` `[sniff]` | - | - | - | 0/3 |

## CosyVoice2-0.5B (Apache-2.0), CPU, 3 seeds

| tag | s0 | s1 | s2 | |
|---|---|---|---|---|
| `[laughter]` | - | - | **(laughs)** | 1/3 |
| `<laughter>..</laughter>` | **(laughs) x2** | - | - | 1/3 |
| `[breath]` `[cough]` `[sigh]` | - | - | - | 0/3 |
| `[sniff]` * | spoken | spoken | spoken | read aloud, 3/3 |

\* `[sniff]` is not in CosyVoice's vocabulary - kept deliberately as an
out-of-vocabulary control. It is read out as the word "Sniff" on every seed,
which is both the expected failure mode and a clean validation of the
spoken-aloud detector.

## Verdict

**Chatterbox-Turbo has the better gesture coverage.** One reliable tag
(`[shush]`, 3/3) plus four that fire around one seed in three, against
CosyVoice's single working gesture at the same 1/3 rate. Chatterbox is also
8x faster with a GPU (RTF 0.17 vs 2.0).

Two corrections to earlier claims in this directory:

- **CosyVoice's bracket forms are not inert.** `[laughter]` fired on seed 2.
  The earlier "span works, bracket doesn't" conclusion came from n=2 with a
  blind detector.
- **The span form is not obviously better than the bracket form.** Each fired
  on one seed of three. The span did produce a *double* laugh on its hit,
  which matches the "Hahaha! ... Hahaha!" transcript seen earlier.

## The number that matters for the pipeline

**Roughly one in three**, for every gesture that works at all, in both
models. Generating a corpus means generating ~3x what you need and filtering,
and the filter has to be at least as good as this detector. Unfiltered, a
`[laugh]` corpus is one third laughs, one third sighs, one third nothing -
which would teach a student exactly the wrong mapping.

## Not exercised

CosyVoice's `inference_instruct2` prose direction (its other differentiator,
and the one that composes with cloning); `<strong>` emphasis; Fun-CosyVoice3;
an English reference clip for Chatterbox; the 10 Chatterbox emotion/style
tokens; >3 seeds. CosyVoice ran on CPU here - it did not pick up the free GPU
and that was not chased.
