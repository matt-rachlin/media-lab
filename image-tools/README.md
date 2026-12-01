# image-tools

A command-line toolbox for everyday image work: resize, convert, crop, pad, rotate, flip, sharpen, blur, adjust, strip metadata and make thumbnails, plus two model-backed commands for background removal and text-prompted segmentation.

Built with Typer, Rich and Pillow, and managed with uv. Python 3.13 or later.

## Install

```bash
git clone https://github.com/matt-rachlin/media-lab
cd media-lab/image-tools
uv sync
uv run image-tools --help
```

## Commands

| Command | What it does | Key options |
|---|---|---|
| `resize` | Resize by dimensions, scale or target file size | `--width`, `--height`, `--scale`, `--max-size` |
| `convert` | Convert between image formats | `--to`, `--quality` |
| `crop` | Remove pixels from edges | `--left`, `--top`, `--right`, `--bottom` |
| `pad` | Add pixels to edges | `--left`, `--top`, `--right`, `--bottom`, `--color` |
| `rotate` | Rotate by an angle, lossless for 90, 180 and 270 | `--angle`, `--expand/--no-expand`, `--background` |
| `flip` | Mirror horizontally or vertically | `--horizontal`, `--vertical` |
| `sharpen` | Unsharp-mask sharpening | `--radius`, `--percent`, `--threshold` |
| `blur` | Gaussian or box blur | `--radius`, `--mode` |
| `brightness` | Adjust brightness, contrast and saturation | `--brightness`, `--contrast`, `--saturation` |
| `grayscale` | Grayscale, sepia or invert | `--mode` |
| `strip` | Remove EXIF and other metadata | |
| `thumbnail` | Shrink to fit a box, never upscaling | `--size WxH` |
| `info` | Print image metadata | `--exif` |
| `rmbg` | Remove the background with RMBG-2.0 | `--output`, `--overwrite` |
| `sam` | Segment objects by text prompt with SAM 3 | `--prompt`, `--output`, `--threshold`, `--overwrite` |
| `batch` | Apply any command to many files | a glob pattern, then the subcommand's arguments |

Every command that writes a file takes `--output`/`-o` and `--overwrite`. Without `--output`, the result is written beside the input with a suffix such as `_resized` or `_cropped`.

```bash
uv run image-tools resize photo.jpg --width 1600
uv run image-tools convert photo.png --to webp --quality 85
uv run image-tools strip photo.jpg
uv run image-tools batch "shots/*.jpg" thumbnail --size 400x400
```

## The model-backed commands

`rmbg` and `sam` download model weights from Hugging Face on first use and need PyTorch. They are imported lazily, so the other commands start fast and work without a GPU.

- `rmbg` uses `briaai/RMBG-2.0`. Read that model's licence before using its output commercially.
- `sam` uses `facebook/sam3`, a gated model: accept its terms on Hugging Face and sign in with the Hugging Face CLI first.

This repository's MIT licence covers the code here, not those models.

## Development

```bash
just setup     # uv sync
just test      # pytest
just lint      # ruff check and ruff format --check
```

Processing functions take a `PIL.Image.Image` and return one; the CLI layer handles files and messages. Tests include unit tests per command, CLI tests, and golden-image tests that compare pixel for pixel against reference outputs in `tests/fixtures/`. The golden tests for the two model-backed commands are behind the `rmbg` and `sam` pytest markers and are skipped by default:

```bash
just test -m "not rmbg and not sam"
```

## Licence

MIT. See [LICENSE](LICENSE).
