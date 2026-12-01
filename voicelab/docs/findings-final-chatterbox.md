# Chatterbox-Turbo: the settled picture

2026-08-12. Two experiments closed the remaining unknowns. Supersedes the
optimistic reading in `findings-emotion-congruence.md`.

## 1. `[happy]` is congruence, not a general primer

Tested across all 9 gestures, 6 seeds, bare vs `[happy]`-prefixed:

| gesture | bare | +`[happy]` | |
|---|---|---|---|
| laugh | 2/6 | **5/6** | +3 |
| sigh | 1/6 | **3/6** | +2 |
| clear_throat | 3/6 | 3/6 | 0 |
| cough | 1/6 | 1/6 | 0 |
| chuckle | 0/6 | 0/6 | 0 |
| gasp | 0/6 | 0/6 | 0 |
| sniff | 0/6 | 0/6 | 0 |
| groan | 3/6 | 1/6 | **-2** |
| shush | **6/6** | 4/6 | **-2** |
| **total** | **16/54** | **17/54** | **+1** |

**Net effect across all gestures is zero.** The prefix helps laugh and sigh
and actively hurts groan and shush - a happy voice does not groan or shush.
The earlier "any emotion token helps, it puts the model in a paralinguistic
mode" reading came from n=3 and was noise. Congruence is real and
*directional*: pair each gesture with an emotion that fits it, or leave it
bare.

## 2. Gestures survive cloning

The earlier 0/9 cloning result used a Chinese-accented reference. Re-run with
a 12.8 s **English** reference in the model's own voice:

| case | cloned | no reference |
|---|---|---|
| `[laugh]` | 1/6 | 2/6 |
| `[happy] [laugh]` | **4/6** | 5/6 |
| `[shush]` | **6/6** | 6/6 |
| `[happy] [shush]` | 6/6 | 4/6 |

Unchanged within noise. **Cloning and gestures compose.** The accent
mismatch was doing all the damage.

## Usable tag set

| tag | best config | rate |
|---|---|---|
| `[shush]` | bare | **6/6 (100%)** |
| `[laugh]` | `[happy] [laugh]` | **5/6 (83%)** |
| `[clear throat]` | bare | 3/6 (50%) |
| `[groan]` | bare | 3/6 (50%) |
| `[sigh]` | `[happy] [sigh]` | 3/6 (50%) |
| `[cough]` | either | 1/6 (17%) |
| `[chuckle]` `[gasp]` `[sniff]` | — | **0/6, dead** |

Five usable gestures, one of them perfectly reliable. Three tags never fired
under any condition tested.

## Settings

```python
model.generate(text, audio_prompt_path=ref_en, repetition_penalty=1.0)
```

- `repetition_penalty=1.0`, **not** the 1.2 default - 1.2 suppresses gestures.
- Reference must be **English** and **>5 s** or it hurts / asserts.
- `exaggeration`, `cfg_weight`, `min_p` are inert; the library warns.
- All output is Perth-watermarked.
- GPU RTF 0.17, CPU RTF 1.45.

## What this unblocks

Cloning + gestures composing means the **cached-reference design works** and
the fine-tune pipeline is not required for a working expressive persona. The
persona can be a designed voice held as a precomputed reference, with
gestures available at the rates above.

## Still not exercised

The ONNX CPU path; whether a *congruent* emotion (rather than `[happy]`)
rescues `[groan]`/`[shush]`/`[cough]`; the remaining 8 emotion tokens; a
distinct human English reference rather than a self-reference; more than one
carrier sentence.
