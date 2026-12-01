# Chatterbox-Turbo gesture tags, measured properly

2026-08-12. Supersedes every earlier per-model number in this directory.

Two things had to be fixed before any of this could be measured, and both
were mine, not the model's:

1. **`repetition_penalty=1.2`** (the library default) suppresses gestures. A
   laugh is intrinsically repetitive, so a penalty on repeated tokens fights
   it. At `rp=1.0` the insertion for `[laugh]` grows from +0.6 s to +1.0 s,
   and a human confirmed that clip contains a short laugh.
2. **Whisper suppresses non-speech tokens by default.** It will name gestures
   directly, but only with `suppress_tokens=[]` **and** an `initial_prompt`
   priming it to annotate non-speech. Neither alone does anything; together
   they turn the same clip into
   "...certainly something. **(laughs)** I really did not expect it at all."
   while the untagged control stays clean.

The detector is validated against human judgement on that clip: the tier now
annotates `laugh` on exactly the seed a human confirmed.

## Result: 9 tags x 3 seeds, rp=1.0, GPU, no reference clip

| tag | seed 0 | seed 1 | seed 2 | reading |
|---|---|---|---|---|
| `[shush]` | "shh" | "shh" | "shh" | **reliable, 3/3** |
| `[laugh]` | **(laughs)** | - | (sighs) | fires 1/3 |
| `[sigh]` | - | **(sighs)** | - | fires 1/3 |
| `[clear throat]` | "mmmm" | (coughs) | **(clears throat)** | fires 1/3 |
| `[groan]` | "ugh" | - | (sighs) | fires ~1/3 |
| `[chuckle]` | (laughs) | (sighs) | (sighs) | **always fires, never correctly** |
| `[cough]` | - | - | - | never |
| `[gasp]` | - | - | - | never |
| `[sniff]` | - | - | - | never |

## What this actually says

- **The tags are not broken and they are not reliable.** Most produce a
  paralinguistic event on roughly one seed in three.
- **`[shush]` is the only tag that works every time.** It is also the
  simplest sound to make.
- **`[chuckle]` is the interesting failure**: it fires on all three seeds and
  produces the *wrong* gesture every time - a laugh once, a sigh twice. The
  model reliably understands that something paralinguistic is wanted and
  unreliably picks which.
- **`[cough]`, `[gasp]`, `[sniff]` never fired at all** across three seeds.
- Whisper's "(sighs)" is the model's default fallback gesture; it turns up
  under `[laugh]`, `[chuckle]` and `[groan]`.

This matches the community's "a little bit hit or miss" reports, and puts a
number on it: **roughly one in three, plus one tag that always works and
three that never do.**

## Consequences for the pipeline

If a corpus is ever generated from this model, **every sample must be
filtered** - generating N clips with `[laugh]` yields roughly N/3 laughs, a
few sighs, and some silence. Training on the unfiltered set would teach a
student that `[laugh]` means "sigh, or nothing". The 0.1 % noise tolerance
reported for TTS training makes that fatal rather than merely lossy.

The harness now does that filtering, and it agrees with a human on the one
clip we have ground truth for.

## Settings that matter

```python
model.generate(text, repetition_penalty=1.0)   # NOT the 1.2 default
```

- `exaggeration`, `cfg_weight`, `min_p` are inert in Turbo - the library says
  so itself and logs a warning if you pass them.
- A reference clip made results **worse** (0/9 with a 13.7 s Chinese-accented
  reference, versus 2/9 without). Reference must be >5 s or generation
  asserts.
- GPU is worth it: **RTF 0.17** versus 1.45 on CPU.

## Not exercised

An English reference clip (the one tested was Chinese-accented, which may
explain the regression); the 10 emotion/style tokens; the ONNX path; more
than 3 seeds; CosyVoice2 re-measured with this detector.
