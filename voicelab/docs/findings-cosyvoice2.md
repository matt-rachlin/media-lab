# Finding: CosyVoice2 gesture tags, and a correction to the Chatterbox result

2026-08-12. Same harness, same carrier sentence, same 2 seeds.

## Setup

- `FunAudioLLM/CosyVoice2-0.5B` (Apache-2.0) via `QwenAudio/CosyVoice`
  (the `FunAudioLLM/CosyVoice` repo now redirects there). torch 2.3.1+cpu.
- CosyVoice2 has no default voice, so the repo's own
  `asset/zero_shot_prompt.wav` is the fixed reference for every clip,
  control included. Its accent is irrelevant to whether a gesture fires.
- Tags via `inference_cross_lingual`. Text normalisation leaves tags intact
  (verified in the synthesis log).

## Throughput

**RTF 1.90-2.12, mean ~2.0** on CPU, versus Chatterbox-Turbo's ~1.45. Both
unoptimised fp32 PyTorch.

## Classifier result: 0/6 fired

| gesture | tagged | control | delta | consistent |
|---|---|---|---|---|
| laugh-span | 0.161 | 0.003 | +0.158 | no |
| sigh | 0.138 | 0.013 | +0.125 | no |
| sniff | 0.020 | 0.010 | +0.010 | yes |
| laugh | 0.004 | 0.003 | +0.001 | no |
| breath | 0.003 | 0.001 | +0.001 | yes |
| cough | 0.001 | 0.000 | +0.000 | yes |

But tagged clips ran 1-2 s **longer** than control, so something was being
inserted that the classifier could not see. Transcribing with Whisper
(base.en) explained what.

## What ASR revealed

| tag | Whisper transcript |
|---|---|
| `<laughter>..</laughter>` | "...something. **Ha ha ha ha.** I really did not expect it" |
| `[sniff]` | "...something. **Sniff,** I really did not expect it" |
| `[laughter]`, `[cough]`, `[breath]`, `[sigh]` | unchanged from control |

Two things fall out:

1. **The span form works; the bracket form does not.** `<laughter>` produced
   an audible laugh that the classifier scored only 0.161. This is
   CosyVoice's distinguishing feature and it is the thing that fired.
2. **Unknown tags are spoken aloud.** `[sniff]` is not in CosyVoice's
   vocabulary - I took it from Chatterbox's list - and the model read the
   word out. That is a rig error on my part, but a useful one: it shows the
   failure mode for an out-of-vocabulary tag, which matters if a gateway ever
   forwards tags to a model that does not know them.

## Correction to `findings-chatterbox-turbo.md`

Running the same ASR pass over the Chatterbox samples shows the earlier
"2 of 9 fired" was **too harsh**:

| tag | Whisper heard | classifier said |
|---|---|---|
| `[laugh]` | **"Heh,"** | 0.069, not fired |
| `[shush]` | **"Shh."** | marked unsupported, 0.000 |
| `[groan]` | **"Uh,"** | 0.017, not fired |
| `[clear throat]` | **"Koon,"** | 0.032, not fired |

So Chatterbox produced audible paralinguistic events for at least four more
tags than the detector credited.

## The real lesson: the detector is the weak link

AST is trained on natural AudioSet recordings. A brief synthetic "heh" or
"shh" is out of that distribution, so **absolute AudioSet scores understate
synthetic gestures**. The differential design protected against threshold
drift but not against this - if the classifier cannot see the event at all,
no amount of controlling helps.

ASR turns out to be a strong complementary detector precisely because these
models render gestures as pronounceable tokens ("Heh", "Shh", "Ha ha ha").
It catches what the classifier misses, and it catches the spoken-tag failure
mode, which the classifier cannot detect even in principle.

### Implied change to the harness

Three tiers rather than one:

1. **ASR delta** - transcribe tagged and control, diff the text. Extra tokens
   mean an event was inserted; the tag's own words appearing mean it was
   spoken rather than performed. Cheap, and it caught everything here.
2. **AudioSet classifier** - for events ASR will not render as text, and for
   contamination checks.
3. **Audio LLM** - placement, character consistency, and "is this a good
   laugh" judgements neither of the above can make.

None of this is settled by machine. The samples have gone for a listen.

## Not exercised

- Fun-CosyVoice3-0.5B (newer, also Apache-2.0).
- `<strong>..</strong>` emphasis span.
- `inference_instruct2` free-form prose direction, which composes with
  cloning and is CosyVoice's other differentiator.
- The remaining CosyVoice vocabulary: `[quick_breath]`, `[lipsmack]`,
  `[clucking]`, `[accent]`, `[hissing]`, `[vocalized-noise]`, `[mn]`.
