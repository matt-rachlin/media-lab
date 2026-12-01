# Diagnosis: why weren't Chatterbox-Turbo's tags firing?

2026-08-12. Prompted by the reasonable objection that a fresh, unmodified
model failing its own advertised tags points at the caller, not the model.

## Conclusion

**The implementation is not the problem.** Every mechanical hypothesis was
tested and eliminated. The model responds strongly and measurably to each
tag; what it produces is simply not identifiable by any detector available
here. That last step needs a human ear.

## Hypotheses tested and eliminated

### 1. Tags not tokenised as special tokens — ELIMINATED

The obvious failure mode: `[laugh]` tokenised as `[`, `laugh`, `]` would be
inert. It is not.

```
tokenizer len: 50276          # 50257 GPT-2 + 19 added tags
[laugh]   -> [50275]          # single token
[shush]   -> [50269]
[groan]   -> [50271]
[chuckle] -> [50274]
[cough]   -> [50270]
```

In context the sentence tokenises as
`['Well', ',', ' that', ..., ' ', '[laugh]', ' I', ' really', ...]` - the tag
survives as one token in the right position.

### 2. Text normalisation eating the brackets — ELIMINATED

`punc_norm()` output is byte-identical to its input for our carrier
sentence. Brackets survive.

### 3. Gesture tokens stripped as out-of-vocabulary — ELIMINATED

`generate()` contains `speech_tokens = speech_tokens[speech_tokens < 6561]`,
which looked like a plausible silent killer. Instrumenting the raw output of
`t3.inference_turbo` shows **zero tokens stripped** in every condition; max
token id observed was 6486.

### 4. `exaggeration` / `cfg_weight` misconfigured — ELIMINATED, and confirmed

The library says so itself:

```python
if cfg_weight > 0.0 or exaggeration > 0.0 or min_p > 0.0:
    logger.warning("CFG, min_p and exaggeration are not supported by Turbo version and will be ignored.")
```

This confirms the earlier byte-identical finding: these parameters genuinely
do nothing in Turbo. Not a misuse on our side.

### 5. Missing reference clip — ELIMINATED (and it makes things worse)

Every official example passes `audio_prompt_path`; the first runs did not.
Re-ran 9 gestures x 3 seeds **with** a 13.7 s reference: **0/9 performed**,
versus 2/9 (shush, groan) without one. Conditioning on a Chinese-accented
reference appears to push the model further off-distribution for English
gestures, not closer.

Note: the reference must be **longer than 5 seconds** or generation asserts.

### 6. `repetition_penalty` suppressing repetitive gestures — PARTIAL SUPPORT

A laugh is intrinsically repetitive, so a penalty on repeated tokens should
work against it. Measured insertion length for `[laugh]` at fixed seed:

| repetition_penalty | inserted audio |
|---|---|
| 1.0 (off) | **+1.0 s** |
| 1.2 (library default) | +0.6 s |

Directionally consistent with the hypothesis, and worth carrying forward as a
setting, but it did not make the gesture recognisable to any detector.

## What the model actually does with a tag

Far from ignoring it. Raw speech-token counts, fixed seed, no reference:

| condition | speech tokens |
|---|---|
| control | 94 |
| `[laugh]` | **132** (+38, ~1.5 s) |
| `[cough]` | 116 (+22) |
| `[shush]` | 110 (+16) |

The tag changes generation substantially. It is not being dropped anywhere in
the pipeline.

## Why isolating the gesture failed

Attempted to subtract the control from the tagged waveform and analyse only
the inserted segment. **Divergence begins at 0.11 s** - essentially clip
start - so the tag alters the entire generation path rather than splicing a
segment into a shared prefix. Naive alignment extracts the wrong region;
isolating the gesture would need DTW alignment.

## Throughput, incidentally

Freeing the GPU (a muse-glimmer-30B llama.cpp server was holding 10.3 GB)
gives **RTF 0.17** against 1.45 on CPU - 8.5x, comfortably realtime.

## What remains

Only listening. Three detectors - AudioSet, and Whisper in three
implementations - all fail to identify ~1 s of demonstrably-generated audio.
Either the gesture is poor, or it is fine and the detectors cannot see it.
Nothing mechanical distinguishes those.
