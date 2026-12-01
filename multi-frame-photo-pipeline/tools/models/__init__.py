"""Model cache inventory + lock + verify + prune.

Submodules:
  list     — survey known cache locations (HF hub, Ollama, etc.)
  lock     — pin revisions/digests to data/models/manifest.json
  check    — verify locked models exist and match recorded pin
  prune    — remove models not in the lock file (with confirmation)

Pipeline cross-reference: ``tools.pipeline.version`` already snapshots
model identifiers into ``manifest.pipeline_version`` per set. The lock
here adds the byte-level pin (revision/digest) that reproducibility needs.
"""
