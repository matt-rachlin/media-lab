# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

CLI tools for manipulating images. Built with Typer + Rich + Pillow, managed with uv.

## Commands

```bash
just setup          # install dependencies (uv sync)
just run <args>     # run the CLI: uv run image-tools <args>
just test           # run all tests
just test tests/test_foo.py          # run one test file
just test -k test_name               # run tests matching name
just lint           # check linting and formatting
just fix            # auto-fix lint issues and format
```

## Subcommands

| Command | Description | Key Options |
|---------|-------------|-------------|
| `resize` | Resize by dimensions, scale, or target file size | `--width`, `--height`, `--scale`, `--max-size` |
| `convert` | Convert between image formats | `--to`, `--quality` |
| `crop` | Remove pixels from edges | `--left`, `--top`, `--right`, `--bottom` |
| `pad` | Add pixels to edges | `--left`, `--top`, `--right`, `--bottom`, `--color` |
| `rotate` | Rotate by angle (lossless for 90/180/270) | `--angle`, `--expand/--no-expand`, `--background` |
| `flip` | Mirror horizontally/vertically | `--horizontal`, `--vertical` |
| `sharpen` | Unsharp mask sharpening | `--radius`, `--percent`, `--threshold` |
| `blur` | Gaussian or box blur | `--radius`, `--mode` |
| `brightness` | Adjust brightness/contrast/saturation | `--brightness`, `--contrast`, `--saturation` |
| `grayscale` | Convert to grayscale, sepia, or invert | `--mode` |
| `strip` | Remove EXIF/metadata | |
| `thumbnail` | Shrink to fit bounding box (never upscales) | `--size WxH` |
| `info` | Print image metadata | `--exif` |
| `rmbg` | Remove background using AI (RMBG-2.0) | `--output`, `--overwrite` |
| `sam` | Segment objects by text prompt (SAM 3) | `--prompt`, `--output`, `--threshold`, `--overwrite` |
| `batch` | Apply any command to multiple files | glob pattern + subcommand args |

All output-producing commands share `--output`/`-o` and `--overwrite`. Default output adds a suffix (e.g. `_resized`, `_cropped`) to the input filename. Exception: `sam` outputs multiple files (`_sam_0.png`, `_sam_1.png`, ...) so its `--output` takes a **directory**.

AI commands (`rmbg`, `sam`) use lazy imports in `cli.py` to avoid torch import overhead on other commands. SAM 3 (`facebook/sam3`) is a gated model — users must `huggingface-cli login` and accept the license first.

## Architecture

- **Entry point:** `src/image_tools/cli.py` — Typer app, each operation is a subcommand
- **Processing modules:** `src/image_tools/<command>.py` — one module per command (e.g. `resize.py`, `blur.py`)
- **Tests:**
  - `tests/test_<command>.py` — unit tests for processing functions
  - `tests/test_cli.py` — CLI integration tests (exit codes, file creation, error handling)
  - `tests/test_golden.py` — golden image tests (pixel-perfect comparison against reference outputs)
- **Test fixtures:**
  - `tests/conftest.py` — shared fixtures (`input_image`, `input_rgba`, `golden_dir`) and `assert_images_equal()`
  - `tests/fixtures/` — synthetic input images and golden reference outputs
  - `tests/generate_fixtures.py` — regenerates all fixtures: `uv run python tests/generate_fixtures.py`
- CLI commands handle I/O and user feedback; processing modules contain the image logic

## Conventions

- Python 3.13+, ruff for linting/formatting (line length 100)
- Ruff rules: E, F, I, N, UP, B, SIM
- Each new tool: add `src/image_tools/<name>.py`, wire subcommand in `cli.py`, add `tests/test_<name>.py` + CLI tests in `test_cli.py` + golden tests in `test_golden.py`
- Processing functions take `PIL.Image.Image` and return `PIL.Image.Image`
- Each module provides a `default_output_path()` function for its suffix convention
- After changing image processing behavior, regenerate golden fixtures and commit the updated files
- AI commands use `_model_cache` dict at module level for model reuse across batch calls
- AI command tests in `test_cli.py` mock `load_model` + processing function (no model download)
- Golden tests for AI commands use pytest markers (`@pytest.mark.rmbg`, `@pytest.mark.sam`) — skipped by default
- Run all tests except AI golden tests: `just test -m "not rmbg and not sam"`
