# media-lab

Image, vision and speech work: a multi-frame fusion pipeline, an image command-line toolbox, an evaluation harness for expressive speech, and two local speech daemons.

| Project | What it is | Language | Licence | Assembled from |
|---|---|---|---|---|
| [multi-frame-photo-pipeline](multi-frame-photo-pipeline/) | A nine-stage computer-vision pipeline for fusing many frames of one subject | Python | MIT | `multi-frame-photo-pipeline` at `895224ca` |
| [image-tools](image-tools/) | A command-line toolbox for everyday image work, with two model-backed commands | Python | MIT | `image-tools` at `7aa77db4` |
| [voicelab](voicelab/) | An evaluation harness for expressive speech models: does the gesture tag actually fire? | Python | MIT | `voicelab` at `5d708486` |
| [fish-tts](fish-tts/) | A local speech daemon on Fish Audio S1 Mini | Python | MIT | `fish-tts` at `7a2746f8` |
| [m-kokoro](m-kokoro/) | A local speech daemon on Kokoro-82M | Python | MIT | `m-kokoro` at `c303cc64` |

The model-backed tools download third-party models that have their own licences. Each component's README says which. Cloning a voice needs the consent of the person whose voice it is.

## How this repository is organised

Each folder is a complete project with its own README, licence and tests. They are gathered here because they belong together; none depends on another unless its README says so. The projects were developed in separate repositories and are published here as their final state, without their earlier history.

## Licence

Each project carries its own `LICENSE` file, and that file governs the project. Where a folder has none, the MIT licence at the top of this repository applies.

Assembled by Claude Fable 5.2 (claude-fable-5-2), 2026-12-01, from the repositories named below.
