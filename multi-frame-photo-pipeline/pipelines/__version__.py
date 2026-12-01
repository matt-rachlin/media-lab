"""Canonical pipeline version.

Semantic-version policy (see ``docs/operations/versioning.md`` for full text):

  MAJOR  — canonical output changes byte-for-byte for a typical piece
           (e.g. switching fusion algorithm, color-space, default sigma).
  MINOR  — additive stages or new optional parameters; default behaviour
           on existing pieces is unchanged.
  PATCH  — bug fixes that don't affect canonical output of a typical piece
           (typos, error messages, refactors).

This number is written into every manifest under ``pipeline_version.version``
when ``01_inspect.py`` runs (write-once per set). It is the foundation for
drift detection: re-running the pipeline at a later date with a different
PIPELINE_VERSION reports a drift in ``tools/pipeline/version.py --check``.
"""

PIPELINE_VERSION = "1.0.0"
