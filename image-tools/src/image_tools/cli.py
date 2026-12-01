import glob as globmod
from pathlib import Path
from typing import Annotated

import typer
from PIL import Image
from rich.console import Console
from rich.table import Table

from image_tools.blur import BLUR_MODES
from image_tools.blur import default_output_path as blur_output_path
from image_tools.brightness import adjust_image
from image_tools.brightness import default_output_path as brightness_output_path
from image_tools.convert import (
    convert_image,
    resolve_format,
)
from image_tools.convert import (
    default_output_path as convert_output_path,
)
from image_tools.crop import crop_image
from image_tools.crop import default_output_path as crop_output_path
from image_tools.flip import default_output_path as flip_output_path
from image_tools.flip import flip_image
from image_tools.grayscale import MODES as GRAYSCALE_MODES
from image_tools.grayscale import default_output_path as grayscale_output_path
from image_tools.info import format_file_size, get_image_info
from image_tools.pad import default_output_path as pad_output_path
from image_tools.pad import pad_image
from image_tools.resize import (
    default_output_path as resize_output_path,
)
from image_tools.resize import (
    parse_size_string,
    resize_by_dimensions,
    resize_by_scale,
    resize_to_max_size,
)
from image_tools.rotate import default_output_path as rotate_output_path
from image_tools.rotate import rotate_image
from image_tools.sharpen import default_output_path as sharpen_output_path
from image_tools.sharpen import sharpen_image
from image_tools.strip import default_output_path as strip_output_path
from image_tools.strip import strip_metadata
from image_tools.thumbnail import default_output_path as thumb_output_path
from image_tools.thumbnail import make_thumbnail, parse_size

app = typer.Typer(help="CLI tools for manipulating images.")
console = Console()


@app.command()
def resize(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    width: Annotated[
        int | None, typer.Option("--width", "-w", help="Target width in pixels.")
    ] = None,
    height: Annotated[
        int | None, typer.Option("--height", "-h", help="Target height in pixels.")
    ] = None,
    scale: Annotated[
        float | None, typer.Option("--scale", "-s", help="Scale factor (e.g. 0.5).")
    ] = None,
    max_size: Annotated[
        str | None,
        typer.Option("--max-size", help="Target file size (e.g. 1M, 500K)."),
    ] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    quality: Annotated[
        int, typer.Option("--quality", "-q", help="JPEG/WebP quality (1-100).")
    ] = 85,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting the input file.")
    ] = False,
):
    """Resize an image by dimensions, scale factor, or target file size."""
    modes = sum(1 for x in [width or height, scale, max_size] if x)
    if modes == 0:
        console.print("[red]Error:[/] Specify --width/--height, --scale, or --max-size.")
        raise typer.Exit(1)
    if modes > 1:
        console.print(
            "[red]Error:[/] --width/--height, --scale, and --max-size are mutually exclusive."
        )
        raise typer.Exit(1)

    img = Image.open(input_path)
    orig_size = img.size

    if scale is not None:
        result = resize_by_scale(img, scale)
    elif max_size is not None:
        max_bytes = parse_size_string(max_size)
        fmt = Image.registered_extensions().get(input_path.suffix.lower(), "JPEG")
        result, quality = resize_to_max_size(img, max_bytes, fmt=fmt, initial_quality=quality)
    else:
        result = resize_by_dimensions(img, width, height)

    out = output or resize_output_path(input_path)
    if out == input_path and not overwrite:
        console.print("[red]Error:[/] Output would overwrite input. Use --overwrite or --output.")
        raise typer.Exit(1)

    save_kwargs: dict = {}
    if out.suffix.lower() in (".jpg", ".jpeg", ".webp"):
        save_kwargs["quality"] = quality
    result.save(out, **save_kwargs)

    w0, h0 = orig_size
    w1, h1 = result.size
    console.print(f"[green]Resized:[/] {w0}x{h0} → {w1}x{h1}")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def convert(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    to: Annotated[
        str,
        typer.Option("--to", "-t", help="Target format (jpg, png, webp, bmp, tiff, gif)."),
    ],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    quality: Annotated[
        int, typer.Option("--quality", "-q", help="JPEG/WebP quality (1-100).")
    ] = 85,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting existing files.")
    ] = False,
):
    """Convert an image to a different format."""
    try:
        resolve_format(to)
    except ValueError as e:
        console.print(f"[red]Error:[/] {e}")
        raise typer.Exit(1) from e

    img = Image.open(input_path)
    result, save_kwargs = convert_image(img, to, quality=quality)

    out = output or convert_output_path(input_path, to)
    if out.exists() and not overwrite:
        console.print(f"[red]Error:[/] {out} already exists. Use --overwrite or --output.")
        raise typer.Exit(1)

    result.save(out, **save_kwargs)
    console.print(f"[green]Converted:[/] {input_path.suffix} → {out.suffix}")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def crop(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    left: Annotated[int, typer.Option("--left", help="Pixels to remove from left edge.")] = 0,
    top: Annotated[int, typer.Option("--top", help="Pixels to remove from top edge.")] = 0,
    right: Annotated[int, typer.Option("--right", help="Pixels to remove from right edge.")] = 0,
    bottom: Annotated[int, typer.Option("--bottom", help="Pixels to remove from bottom edge.")] = 0,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting the input file.")
    ] = False,
):
    """Crop an image by removing pixels from each edge."""
    if left == 0 and top == 0 and right == 0 and bottom == 0:
        console.print("[red]Error:[/] Specify at least one of --left, --top, --right, --bottom.")
        raise typer.Exit(1)

    img = Image.open(input_path)
    orig_size = img.size

    try:
        result = crop_image(img, left=left, top=top, right=right, bottom=bottom)
    except ValueError as e:
        console.print(f"[red]Error:[/] {e}")
        raise typer.Exit(1) from e

    out = output or crop_output_path(input_path)
    if out == input_path and not overwrite:
        console.print("[red]Error:[/] Output would overwrite input. Use --overwrite or --output.")
        raise typer.Exit(1)

    result.save(out)

    w0, h0 = orig_size
    w1, h1 = result.size
    console.print(f"[green]Cropped:[/] {w0}x{h0} → {w1}x{h1}")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def pad(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    left: Annotated[int, typer.Option("--left", help="Pixels to add to left edge.")] = 0,
    top: Annotated[int, typer.Option("--top", help="Pixels to add to top edge.")] = 0,
    right: Annotated[int, typer.Option("--right", help="Pixels to add to right edge.")] = 0,
    bottom: Annotated[int, typer.Option("--bottom", help="Pixels to add to bottom edge.")] = 0,
    color: Annotated[
        str,
        typer.Option("--color", "-c", help="Fill color (name or hex, e.g. black, #ff0000)."),
    ] = "black",
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting the input file.")
    ] = False,
):
    """Add padding to each edge of an image."""
    if left == 0 and top == 0 and right == 0 and bottom == 0:
        console.print("[red]Error:[/] Specify at least one of --left, --top, --right, --bottom.")
        raise typer.Exit(1)

    img = Image.open(input_path)
    orig_size = img.size
    result = pad_image(img, left=left, top=top, right=right, bottom=bottom, color=color)

    out = output or pad_output_path(input_path)
    if out == input_path and not overwrite:
        console.print("[red]Error:[/] Output would overwrite input. Use --overwrite or --output.")
        raise typer.Exit(1)

    result.save(out)

    w0, h0 = orig_size
    w1, h1 = result.size
    console.print(f"[green]Padded:[/] {w0}x{h0} → {w1}x{h1}")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def rotate(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    angle: Annotated[float, typer.Option("--angle", "-a", help="Rotation angle in degrees (CCW).")],
    expand: Annotated[
        bool,
        typer.Option(
            "--expand/--no-expand",
            help="Expand canvas to fit rotated image.",
        ),
    ] = True,
    background: Annotated[
        str,
        typer.Option("--background", "-b", help="Background fill color for angles not 90/180/270."),
    ] = "black",
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting the input file.")
    ] = False,
):
    """Rotate an image by a given angle."""
    img = Image.open(input_path)
    result = rotate_image(img, angle, expand=expand, background=background)

    out = output or rotate_output_path(input_path)
    if out == input_path and not overwrite:
        console.print("[red]Error:[/] Output would overwrite input. Use --overwrite or --output.")
        raise typer.Exit(1)

    result.save(out)

    console.print(f"[green]Rotated:[/] {angle}°")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def flip(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    horizontal: Annotated[
        bool, typer.Option("--horizontal", "-h", help="Flip horizontally.")
    ] = False,
    vertical: Annotated[bool, typer.Option("--vertical", "-v", help="Flip vertically.")] = False,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting the input file.")
    ] = False,
):
    """Flip (mirror) an image horizontally or vertically."""
    if not horizontal and not vertical:
        console.print("[red]Error:[/] Specify --horizontal and/or --vertical.")
        raise typer.Exit(1)

    img = Image.open(input_path)
    result = flip_image(img, horizontal=horizontal, vertical=vertical)

    out = output or flip_output_path(input_path)
    if out == input_path and not overwrite:
        console.print("[red]Error:[/] Output would overwrite input. Use --overwrite or --output.")
        raise typer.Exit(1)

    result.save(out)

    direction = []
    if horizontal:
        direction.append("horizontal")
    if vertical:
        direction.append("vertical")
    console.print(f"[green]Flipped:[/] {' + '.join(direction)}")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def strip(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting the input file.")
    ] = False,
):
    """Remove EXIF and other metadata from an image."""
    img = Image.open(input_path)
    result = strip_metadata(img)

    out = output or strip_output_path(input_path)
    if out == input_path and not overwrite:
        console.print("[red]Error:[/] Output would overwrite input. Use --overwrite or --output.")
        raise typer.Exit(1)

    result.save(out)

    console.print("[green]Stripped metadata.[/]")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def thumbnail(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    size: Annotated[
        str, typer.Option("--size", "-s", help="Max bounding box as WxH (e.g. 200x200).")
    ],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting the input file.")
    ] = False,
):
    """Generate a thumbnail that fits within a bounding box."""
    try:
        max_w, max_h = parse_size(size)
    except ValueError as e:
        console.print(f"[red]Error:[/] {e}")
        raise typer.Exit(1) from e

    img = Image.open(input_path)
    orig_size = img.size
    result = make_thumbnail(img, max_w, max_h)

    out = output or thumb_output_path(input_path)
    if out == input_path and not overwrite:
        console.print("[red]Error:[/] Output would overwrite input. Use --overwrite or --output.")
        raise typer.Exit(1)

    result.save(out)

    w0, h0 = orig_size
    w1, h1 = result.size
    console.print(f"[green]Thumbnail:[/] {w0}x{h0} → {w1}x{h1}")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def sharpen(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    radius: Annotated[
        float, typer.Option("--radius", "-r", help="Blur radius for unsharp mask.")
    ] = 2.0,
    percent: Annotated[
        int, typer.Option("--percent", "-p", help="Sharpening strength (0-500).")
    ] = 150,
    threshold: Annotated[
        int, typer.Option("--threshold", help="Minimum brightness diff to sharpen.")
    ] = 3,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting the input file.")
    ] = False,
):
    """Sharpen an image using unsharp mask."""
    img = Image.open(input_path)
    result = sharpen_image(img, radius=radius, percent=percent, threshold=threshold)

    out = output or sharpen_output_path(input_path)
    if out == input_path and not overwrite:
        console.print("[red]Error:[/] Output would overwrite input. Use --overwrite or --output.")
        raise typer.Exit(1)

    result.save(out)

    console.print(f"[green]Sharpened:[/] radius={radius}, percent={percent}")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def brightness(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    bright: Annotated[
        float | None,
        typer.Option("--brightness", "-b", help="Brightness multiplier (1.0 = unchanged)."),
    ] = None,
    contrast: Annotated[
        float | None,
        typer.Option("--contrast", "-c", help="Contrast multiplier (1.0 = unchanged)."),
    ] = None,
    saturation: Annotated[
        float | None,
        typer.Option("--saturation", "-s", help="Saturation multiplier (1.0 = unchanged)."),
    ] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting the input file.")
    ] = False,
):
    """Adjust brightness, contrast, and/or saturation."""
    if bright is None and contrast is None and saturation is None:
        console.print(
            "[red]Error:[/] Specify at least one of --brightness, --contrast, --saturation."
        )
        raise typer.Exit(1)

    img = Image.open(input_path)
    result = adjust_image(img, brightness=bright, contrast=contrast, saturation=saturation)

    out = output or brightness_output_path(input_path)
    if out == input_path and not overwrite:
        console.print("[red]Error:[/] Output would overwrite input. Use --overwrite or --output.")
        raise typer.Exit(1)

    result.save(out)

    adjustments = []
    if bright is not None:
        adjustments.append(f"brightness={bright}")
    if contrast is not None:
        adjustments.append(f"contrast={contrast}")
    if saturation is not None:
        adjustments.append(f"saturation={saturation}")
    console.print(f"[green]Adjusted:[/] {', '.join(adjustments)}")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def grayscale(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    mode: Annotated[
        str,
        typer.Option("--mode", "-m", help="Color mode: grayscale, sepia, or invert."),
    ] = "grayscale",
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting the input file.")
    ] = False,
):
    """Convert image to grayscale, sepia, or inverted colors."""
    if mode not in GRAYSCALE_MODES:
        console.print(
            f"[red]Error:[/] Unknown mode {mode!r}. Choose from: {', '.join(GRAYSCALE_MODES)}."
        )
        raise typer.Exit(1)

    img = Image.open(input_path)
    result = GRAYSCALE_MODES[mode](img)

    out = output or grayscale_output_path(input_path, mode)
    if out == input_path and not overwrite:
        console.print("[red]Error:[/] Output would overwrite input. Use --overwrite or --output.")
        raise typer.Exit(1)

    result.save(out)

    console.print(f"[green]Applied:[/] {mode}")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def blur(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    radius: Annotated[float, typer.Option("--radius", "-r", help="Blur radius.")] = 2.0,
    mode: Annotated[
        str,
        typer.Option("--mode", "-m", help="Blur type: gaussian or box."),
    ] = "gaussian",
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting the input file.")
    ] = False,
):
    """Apply blur to an image."""
    if mode not in BLUR_MODES:
        console.print(
            f"[red]Error:[/] Unknown mode {mode!r}. Choose from: {', '.join(BLUR_MODES)}."
        )
        raise typer.Exit(1)

    img = Image.open(input_path)
    blur_fn = BLUR_MODES[mode]
    result = blur_fn(img, radius=radius)

    out = output or blur_output_path(input_path)
    if out == input_path and not overwrite:
        console.print("[red]Error:[/] Output would overwrite input. Use --overwrite or --output.")
        raise typer.Exit(1)

    result.save(out)

    console.print(f"[green]Blurred:[/] {mode}, radius={radius}")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def info(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    exif: Annotated[bool, typer.Option("--exif", help="Include EXIF metadata.")] = False,
):
    """Print image metadata."""
    data = get_image_info(input_path)

    console.print(f"[bold]{data['path']}[/]")
    console.print(f"  Format:     {data['format']}")
    console.print(f"  Mode:       {data['mode']}")
    console.print(f"  Dimensions: {data['width']}x{data['height']}")
    console.print(f"  File size:  {format_file_size(data['file_size'])}")

    if exif and "exif" in data:
        console.print()
        table = Table(title="EXIF Data")
        table.add_column("Tag", style="cyan")
        table.add_column("Value")
        for tag, value in sorted(data["exif"].items()):
            table.add_row(str(tag), str(value))
        console.print(table)
    elif exif:
        console.print("  [dim]No EXIF data found.[/]")


@app.command()
def rmbg(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting the input file.")
    ] = False,
):
    """Remove image background using AI (RMBG-2.0 model)."""
    from image_tools.rmbg import default_output_path as rmbg_output_path
    from image_tools.rmbg import load_model, remove_background

    img = Image.open(input_path)

    out = output or rmbg_output_path(input_path)
    if out == input_path and not overwrite:
        console.print("[red]Error:[/] Output would overwrite input. Use --overwrite or --output.")
        raise typer.Exit(1)

    with console.status("Loading model..."):
        model, device = load_model()

    with console.status("Removing background..."):
        result = remove_background(img, model=model, device=device)

    result.save(out, format="PNG")

    console.print("[green]Background removed.[/]")
    console.print(f"[green]Saved:[/] {out}")


@app.command()
def sam(
    input_path: Annotated[Path, typer.Argument(help="Path to the input image.")],
    prompt: Annotated[str, typer.Option("--prompt", "-p", help="Text describing what to segment.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output directory (defaults to input file's parent)."),
    ] = None,
    threshold: Annotated[
        float, typer.Option("--threshold", "-t", help="Confidence threshold (0-1).")
    ] = 0.5,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Allow overwriting existing output files.")
    ] = False,
):
    """Segment objects from an image using SAM 3 (text prompt)."""
    from image_tools.sam import default_output_path as sam_output_path
    from image_tools.sam import load_model, segment_image

    img = Image.open(input_path)

    out_dir = output or input_path.parent
    if not out_dir.is_dir():
        console.print(f"[red]Error:[/] Output directory does not exist: {out_dir}")
        raise typer.Exit(1)

    with console.status("Loading SAM 3 model..."):
        model, processor, device = load_model()

    with console.status(f"Segmenting '{prompt}'..."):
        results = segment_image(img, prompt, model, processor, device, threshold=threshold)

    if not results:
        console.print(f"[yellow]No objects found for prompt:[/] {prompt!r}")
        raise typer.Exit(0)

    saved = []
    for i, cutout in enumerate(results):
        out_path = out_dir / sam_output_path(input_path, i).name
        if out_path.exists() and not overwrite:
            console.print(f"[red]Error:[/] {out_path} already exists. Use --overwrite or --output.")
            raise typer.Exit(1)
        cutout.save(out_path, format="PNG")
        saved.append(out_path)

    console.print(f"[green]Segmented:[/] {len(saved)} object(s) for prompt {prompt!r}")
    for path in saved:
        console.print(f"[green]Saved:[/] {path}")


@app.command(context_settings={"allow_extra_args": True, "allow_interspersed_args": False})
def batch(
    ctx: typer.Context,
    pattern: Annotated[str, typer.Argument(help="Glob pattern for input files (e.g. '*.jpg').")],
):
    """Apply a command to multiple files.

    Usage: image-tools batch '*.jpg' resize --width 800
    """
    if not ctx.args:
        console.print("[red]Error:[/] Specify a subcommand after the pattern.")
        console.print("  Example: image-tools batch '*.jpg' resize --width 800")
        raise typer.Exit(1)

    files = sorted(globmod.glob(pattern, recursive=True))
    if not files:
        console.print(f"[yellow]No files matched:[/] {pattern}")
        raise typer.Exit(1)

    subcmd = ctx.args[0]
    sub_args = ctx.args[1:]
    failed = 0

    for filepath in files:
        console.print(f"\n[bold]→ {filepath}[/]")
        try:
            result = ctx.parent.invoke(app, [subcmd, filepath, *sub_args], standalone_mode=False)
            if isinstance(result, int) and result != 0:
                failed += 1
        except SystemExit as e:
            if e.code != 0:
                failed += 1
        except Exception as e:
            console.print(f"  [red]Error:[/] {e}")
            failed += 1

    total = len(files)
    ok = total - failed
    console.print(f"\n[bold]Batch complete:[/] {ok}/{total} succeeded")
    if failed:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
