#!/usr/bin/env python3
"""Export driver (SCAFFOLD).

The implementation is intentionally absent: the export presets / variants
flow is being redesigned. This stub exists so the CLI entry-point, the
``tools/pipeline/exports/`` package, and the manifest ``exports`` block are
all preserved for the next implementation pass.

See ``scratch/preview_implementations/exports_v1/`` for the previous
prototype and ``docs/exports_design.md`` for design status.
"""
from __future__ import annotations

import argparse
import sys

_MESSAGE = (
    "Exports not yet implemented. See `scratch/preview_implementations/exports_v1/` "
    "for reference and `docs/exports_design.md` for design status."
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("piece_set", nargs="?", help="<piece>/<set> (unused; scaffold only)")
    ap.add_argument("--preset", nargs="*", help="(unused; scaffold only)")
    ap.add_argument("--list-presets", action="store_true", help="(unused; scaffold only)")
    ap.parse_args(argv)
    print(_MESSAGE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
