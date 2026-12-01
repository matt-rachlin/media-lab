# Service design notes (captured 2026-08-12, not yet built)

Recorded so the shape does not get lost while the measurement work
continues. Nothing here is implemented.

## The insight

Chatterbox's tag surface is undocumented, partly broken, and requires
per-gesture emotion pairing to work at all. **No agent should have to know
that table.** The service owns it, and exposes something humane instead.

## Three input modes

1. **Plain text.** The service infers where a gesture belongs and which
   emotion must accompany it, then builds the Chatterbox prompt.
   `"Ha, that went badly"` -> `"[happy] [laugh] that went badly"`.
2. **Our own tags, not Chatterbox's.** The caller writes `<laugh>` or
   `{{laugh}}`; the service translates to whatever emotion+gesture pair
   actually works, at the right position. This is the important one: it
   decouples the agent-facing vocabulary from Chatterbox's quirks, so when
   the model changes or a tag stops working, callers do not.
3. **Explicit direction.** The caller asks for a delivery in words and the
   inference step picks tags to match.

## Why this needs an LLM step

Placement is the hard part - a laugh belongs after the funny clause, not at
the start of the sentence - and it needs to read the text's intent. That is
LLM work, not regex work.

## Open question: which model does the inference

Two options, deliberately unresolved:

- **Ollama cloud models.** No local resources, good quality, but every TTS
  call becomes a network round trip and leaves the box.
- **A small local model resident in RAM.** Keeps everything local and the
  latency low, but must be small enough to sit alongside the TTS without
  causing load/unload churn - which is exactly the residency thrash the
  service exists to avoid.

The deciding factor is whether a small model (Qwen3 0.6B-4B class) can place
gestures reliably. If it can, local wins on every axis. That is a testable
question and should be tested rather than assumed - build the prompt, run it
against both, compare placements.

Note the interaction with residency: a resident inference model plus a
resident TTS model both compete with ollama for the same VRAM, which argues
for CPU for at least one of them.

## Design constraint that falls out of the measurements

The service must encode, per gesture: whether it works at all, which emotion
token it needs, and its measured hit rate. `[chuckle]`, `[gasp]` and
`[sniff]` never fired under any tested condition - the service should map
them to a working neighbour or refuse, never emit them and hope.

Since even the best gesture short of `[shush]` is ~83%, a caller asking for a
laugh may not get one. Either the service retries until the detector confirms
a hit (it has the detector already), or the contract is explicitly
best-effort. Retry-until-confirmed is the honest option and is affordable at
GPU RTF 0.17.
