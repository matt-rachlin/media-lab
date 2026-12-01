# voicelab

Does the gesture tag actually fire, and where?

Expressive text-to-speech models accept tags such as `[laugh]`, `(sighs)` or `<laughter>…</laughter>`. Whether a tag produces the sound it names is a separate question from whether the model accepts it. voicelab is a small evaluation harness for answering that with measurements.

## How it measures

| Step | Module | What it does |
|---|---|---|
| Parse the tags | `tags.py` | Reads three dialects (bracket, parenthetical and span) and records each tag's position as a fraction of the spoken text |
| Detect by classifier | `detect.py` | Scores gestures with an AudioSet-trained audio classifier (`MIT/ast-finetuned-audioset-10-10-0.4593`) and recovers where in the clip they occur |
| Decide by difference | `evaluate.py` | Compares the same sentence synthesised with and without the tag, because an absolute classifier score drifts by voice and model |
| Run a batch | `experiment.py` | Applies the differential test across a directory of samples named by gesture and seed |
| Detect by transcription | `transcribe.py` | Uses Whisper to name gestures directly. The classifier is under-sensitive to synthetic gestures; see `docs/diagnosis-chatterbox-tags.md` |

The transcription route was checked against a clip a person confirmed contains a laugh. It needs two Whisper settings together, both described in `transcribe.py`.

## Install

Python 3.12. The environment uses CPU PyTorch by default.

```bash
git clone https://github.com/matt-rachlin/media-lab
cd media-lab/voicelab
uv sync
uv run voicelab --help
```

The first run of the classifier downloads its weights (`just warm`).

## Commands

| Command | What it does |
|---|---|
| `voicelab tags "<text>"` | Show the tags parsed from a line of input text |
| `voicelab check "<text>" clip.wav` | Check whether each tagged gesture is present in the audio |
| `voicelab compare tagged.wav untagged.wav -g laugh` | The differential test for one or more gestures |
| `voicelab experiment <dir>` | The differential test over a directory of samples |
| `voicelab asr <dir>` | Transcription-based detection over a directory |
| `voicelab scan clip.wav` | List the strongest gestures the classifier hears in a clip |

`experiment` and `asr` expect files named `control_s{seed}.wav`, `{gesture}_s{seed}.wav` and `{gesture}-{variant}_s{seed}.wav`.

voicelab evaluates audio. It does not generate it: bring clips from whichever model you are testing.

## Findings

`docs/` holds the dated write-ups from running this against Chatterbox-Turbo and CosyVoice2, including the diagnosis that led to the transcription route and a head-to-head comparison. Start with `docs/findings-head-to-head.md`. The numbers are small-sample results (a few seeds per tag) from specific model versions and settings, stated in each file.

## Development

```bash
just check    # ruff, format check, mypy, pytest
```

## Licence

MIT. See [LICENSE](LICENSE). The models voicelab downloads and the models it evaluates carry their own licences.
