"""Import every stage module under `pipelines/` to catch syntax / import errors.

Marked `fast`. Skips modules whose heavy dependencies (torch, transformers, etc.)
are not installed — the goal is to catch a syntax error or a wrong relative
import, not to assert the full env is set up.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _pipeline_files(pipelines_dir: Path) -> list[Path]:
    files = []
    for p in sorted(pipelines_dir.glob("[0-9]*.py")):
        if p.name == "__init__.py":
            continue
        files.append(p)
    return files


@pytest.mark.fast
def test_pipelines_dir_has_stages(pipelines_dir: Path) -> None:
    files = _pipeline_files(pipelines_dir)
    assert len(files) >= 9, f"expected >= 9 pipeline stages, found {len(files)}"


@pytest.mark.fast
def test_pipeline_modules_import(pipelines_dir: Path, workspace_root: Path) -> None:
    """Compile-check each stage file. Import errors for heavy deps are tolerated."""
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))

    failures: list[str] = []
    for p in _pipeline_files(pipelines_dir):
        spec = importlib.util.spec_from_file_location(f"_stage_{p.stem}", p)
        if spec is None or spec.loader is None:
            failures.append(f"{p.name}: could not build spec")
            continue
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
        except ModuleNotFoundError as e:
            # Heavy deps missing in this env — tolerate.
            allow = {"cv2", "numpy", "tifffile", "torch", "transformers", "scipy",
                     "PIL", "Pillow", "piexif"}
            if any(name in str(e) for name in allow):
                continue
            failures.append(f"{p.name}: {e}")
        except SyntaxError as e:
            failures.append(f"{p.name}: SyntaxError: {e}")
        except Exception as e:  # pragma: no cover - catches everything else
            # Other exceptions at import-time (e.g. top-level side effects) are still a problem.
            failures.append(f"{p.name}: {type(e).__name__}: {e}")
    assert not failures, "pipeline import failures:\n  " + "\n  ".join(failures)
