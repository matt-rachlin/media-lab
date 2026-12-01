# Chatterbox-Turbo: the emotion x gesture matrix

2026-08-12. 9 gesture tags x 11 conditions (10 emotion tokens + bare) x 5
seeds = 500 clips, GPU, `repetition_penalty=1.0`, no reference clip.
Detector is the validated Whisper annotation tier.

Carrier: *"Well, that is certainly something. {tags}I really did not expect
it at all."*

## Hits out of 5 seeds

```
gesture        none happy angry  fear surpr whisp adver drama narra cryin sarca
-------------------------------------------------------------------------------
laugh             2     5     4     2     3     0     4     2     4     1     5
chuckle           0     0     0     0     0     0     0     0     0     0     0
sigh              1     2     2     1     3     1     2     3     1     2     2
gasp              0     0     0     0     0     0     1     0     0     0     0
cough             0     1     2     0     1     1     0     1     1     0     1
groan             2     0     1     1     1     0     2     0     2     0     1
sniff             0     0     1     0     0     0     0     0     1     1     0
clear_throat      2     2     3     3     2     5     2     2     4     4     3
shush             5     4     5     5     5     5     5     5     5     5     5
```

## Best pairing per gesture

| gesture | pairing | rate | bare |
|---|---|---|---|
| `[shush]` | bare (robust to nearly everything) | **5/5** | 5/5 |
| `[laugh]` | `[happy]` or `[sarcastic]` | **5/5** | 2/5 |
| `[clear throat]` | `[whispering]` | **5/5** | 2/5 |
| `[sigh]` | `[surprised]` or `[dramatic]` | 3/5 | 1/5 |
| `[cough]` | `[angry]` | 2/5 | 0/5 |
| `[groan]` | bare, `[advertisement]`, `[narration]` | 2/5 | 2/5 |
| `[gasp]` | `[advertisement]` | 1/5 | 0/5 |
| `[sniff]` | `[angry]`, `[narration]`, `[crying]` | 1/5 | 0/5 |
| `[chuckle]` | **nothing works** | **0/5** | 0/5 |

## What the matrix says that reasoning would not have

- **`[whispering]` enables `[clear throat]`** (2/5 -> 5/5). This is not
  semantic congruence in any obvious sense, and would never have been
  guessed. It is the single strongest argument for having swept the matrix
  rather than picking "sensible" pairings.
- **`[sarcastic]` matches `[happy]` for laugh** (both 5/5), and `[angry]`
  reaches 4/5. What helps looks like arousal/valence *adjacency* rather than
  literal congruence.
- **`[whispering]` is bimodal**: 0/5 for laugh, 5/5 for clear_throat. There
  is no globally safe emotion default - the pairing must be per gesture.
- **`[chuckle]` is dead, not unreliable.** 0/5 across all eleven conditions,
  55 generations. Treat it as a non-functional token.
- **`[shush]` is robust**, 5/5 under ten of eleven conditions. Only `[happy]`
  degrades it (4/5).
- **`[groan]` is emotion-proof**: bare is as good as the best emotion, and
  `[happy]`/`[dramatic]`/`[crying]` actively zero it.

## Confidence

n=5 per cell. A 5/5 means "no failures in five", not 100%. The three 5/5
cells and the `[sigh]` candidates warrant confirmation at higher n before
they go into a service contract. Single carrier sentence; placement and
context effects are unmeasured.

## Practical prompt table (provisional)

```
laugh          -> "[happy] [laugh] "        or "[sarcastic] [laugh] "
clear throat   -> "[whispering] [clear throat] "
shush          -> "[shush] "
sigh           -> "[surprised] [sigh] "     or "[dramatic] [sigh] "
cough          -> "[angry] [cough] "         (weak, 40%)
groan          -> "[groan] "                 (weak, 40%)
gasp, sniff    -> unreliable, ~20%
chuckle        -> DO NOT EMIT; map to "[happy] [laugh] "
```

Always with `repetition_penalty=1.0`.
