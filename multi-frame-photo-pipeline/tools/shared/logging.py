"""Pipeline-stage logging helpers.

Pipeline scripts call `open_stage_log(set_dir, stage_name)` to get a writable
text-file handle under `<set_dir>/logs/<stage_name>.log`. Each stage owns
its log; appended to on resume.
"""
from __future__ import annotations

from pathlib import Path
from typing import IO


def open_stage_log(set_dir, stage_name: str, mode: str = "w") -> IO[str]:
    """Open `<set_dir>/logs/<stage_name>.log` for writing.

    Parameters
    ----------
    set_dir : str | Path
        Image-set root (e.g. `pieces/<piece>/<set>/`).
    stage_name : str
        Stage identifier (e.g. `"05_base_composite"`).
    mode : str
        Open mode — `"w"` (default) truncates; `"a"` appends.
    """
    log_dir = Path(set_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return open(log_dir / f"{stage_name}.log", mode)
