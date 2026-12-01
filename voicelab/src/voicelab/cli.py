"""Command line surface for the evaluation harness."""

from __future__ import annotations

import math
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from voicelab.detect import GestureDetector, load_audio
from voicelab.evaluate import DEFAULT_THRESHOLD, compare, evaluate_clip
from voicelab.tags import parse

app = typer.Typer(add_completion=False, help="Does the gesture tag actually fire?")
console = Console()


def _fmt(value: float) -> str:
    return "  n/a" if math.isnan(value) else f"{value:5.3f}"


@app.command("tags")
def show_tags(text: str) -> None:
    """Parse TEXT and show the gesture tags found, with positions."""
    parsed = parse(text)
    console.print(f"[dim]spoken:[/dim] {parsed.spoken}")
    if not parsed.tags:
        console.print("[yellow]no gesture tags found[/yellow]")
        return
    table = Table("gesture", "surface", "position")
    for tag in parsed.tags:
        table.add_row(tag.gesture, tag.surface, f"{tag.position:.2f}")
    console.print(table)


@app.command("check")
def check(
    text: str = typer.Argument(..., help="The tagged text that was synthesised"),
    audio: Path = typer.Argument(..., exists=True, help="The resulting audio file"),
    threshold: float = typer.Option(
        DEFAULT_THRESHOLD, help="Absolute score to call a gesture present"
    ),
) -> None:
    """Check whether the tags in TEXT show up in AUDIO."""
    report = evaluate_clip(text, str(audio), threshold=threshold)
    console.print(f"[dim]spoken:[/dim] {report.spoken}\n")

    if not report.verdicts:
        console.print("[yellow]no gesture tags in this text - nothing to check[/yellow]")
    else:
        table = Table("gesture", "fired", "score", "want@", "got@", "placed")
        for v in report.verdicts:
            if not v.supported:
                table.add_row(v.tag.gesture, "[dim]unsupported[/dim]", "-", "-", "-", "-")
                continue
            table.add_row(
                v.tag.gesture,
                "[green]yes[/green]" if v.fired else "[red]no[/red]",
                _fmt(v.score),
                f"{v.expected_position:.2f}",
                _fmt(v.actual_position),
                "[green]ok[/green]" if v.positioned_well else "[yellow]off[/yellow]",
            )
        console.print(table)

    if report.unexpected:
        console.print("\n[yellow]gestures detected that no tag asked for:[/yellow]")
        for det in report.unexpected:
            console.print(f"  {det.gesture} {det.peak_score:.3f} @ {det.peak_position:.2f}")


@app.command("compare")
def compare_cmd(
    tagged: Path = typer.Argument(..., exists=True, help="Audio synthesised WITH the tag"),
    untagged: Path = typer.Argument(..., exists=True, help="Same line synthesised WITHOUT it"),
    gesture: list[str] = typer.Option(..., "--gesture", "-g", help="Gesture(s) to compare"),
    min_delta: float = typer.Option(0.15, help="Score increase required to call the tag effective"),
) -> None:
    """Differential test: did adding the tag change the audio?

    This is the trustworthy gate. Absolute scores drift per voice and model;
    the delta between tagged and untagged does not.
    """
    verdicts = compare(str(tagged), str(untagged), list(gesture))
    table = Table("gesture", "tagged", "untagged", "delta", "effective")
    for v in verdicts:
        table.add_row(
            v.gesture,
            _fmt(v.tagged_score),
            _fmt(v.untagged_score),
            f"{v.delta:+.3f}",
            "[green]yes[/green]" if v.effective(min_delta) else "[red]no[/red]",
        )
    console.print(table)


@app.command("experiment")
def experiment_cmd(
    directory: Path = typer.Argument(..., exists=True, help="Directory of generated samples"),
    min_delta: float = typer.Option(
        0.15, help="Mean score increase required to call a tag effective"
    ),
) -> None:
    """Batch differential test over control_s*.wav / {gesture}_s*.wav samples.

    Reports, per gesture, how much the tag moved its own detector score
    relative to the untagged control at the same seed.
    """
    from voicelab.experiment import run

    results = run(directory)
    if not results:
        console.print("[yellow]no gesture samples found[/yellow]")
        return

    table = Table(
        "gesture", "scored as", "seeds", "tagged", "control", "delta", "consistent", "fired"
    )
    for r in sorted(results, key=lambda x: x.mean_delta, reverse=True):
        table.add_row(
            r.gesture,
            r.scored_as if r.scored_as != r.gesture else "",
            str(r.seeds),
            f"{r.mean_tagged:5.3f}",
            f"{r.mean_control:5.3f}",
            f"{r.mean_delta:+.3f}",
            "yes" if r.consistent else "[yellow]no[/yellow]",
            "[green]yes[/green]" if r.fired(min_delta) else "[red]no[/red]",
        )
    console.print(table)
    fired = sum(1 for r in results if r.fired(min_delta))
    console.print(f"\n[bold]{fired}/{len(results)}[/bold] gestures fired at delta >= {min_delta}")


@app.command("asr")
def asr_cmd(
    directory: Path = typer.Argument(..., exists=True, help="Directory of generated samples"),
    show_text: bool = typer.Option(False, "--text", help="Print full transcripts"),
) -> None:
    """ASR-delta test: diff each tagged transcript against its control.

    Catches two things the AudioSet classifier cannot - synthetic gestures it
    is not sensitive to ("Heh", "Shh"), and the model reading the tag out loud
    instead of performing it.
    """
    from voicelab.experiment import run_asr

    results = run_asr(directory)
    if not results:
        console.print("[yellow]no gesture samples found[/yellow]")
        return

    colour = {
        "annotated": "[green]annotated[/green]",
        "performed": "[green]performed[/green]",
        "changed": "[yellow]changed[/yellow]",
        "wrong": "[yellow]wrong gesture[/yellow]",
        "spoken": "[red]SPOKEN ALOUD[/red]",
        "none": "[red]none[/red]",
    }
    table = Table("gesture", "verdict", "per-seed", "added text")
    for r in results:
        table.add_row(
            r.gesture, colour[r.verdict], ",".join(r.verdicts), r.added_text or "[dim]-[/dim]"
        )
    console.print(table)

    good = sum(1 for r in results if r.reliable)
    console.print(f"\n[bold]{good}/{len(results)}[/bold] annotated by Whisper")

    if show_text:
        for r in results:
            console.print(f"\n[bold]{r.gesture}[/bold]")
            for i, d in enumerate(r.deltas):
                console.print(f"  s{i} control: {d.control_text}")
                console.print(f"  s{i} tagged : {d.tagged_text}")


@app.command("scan")
def scan(
    audio: Path = typer.Argument(..., exists=True, help="Audio file to scan"),
    top: int = typer.Option(8, help="How many gestures to list"),
) -> None:
    """Score AUDIO for every gesture we can detect, strongest first."""
    detections = GestureDetector().detect(load_audio(str(audio)))
    ranked = sorted(detections.values(), key=lambda d: d.peak_score, reverse=True)
    table = Table("gesture", "peak", "position")
    for det in ranked[:top]:
        table.add_row(det.gesture, f"{det.peak_score:5.3f}", f"{det.peak_position:.2f}")
    console.print(table)


if __name__ == "__main__":  # pragma: no cover
    app()
