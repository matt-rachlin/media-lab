#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
# ]
# ///
"""Tiny guitar-tab synthesiser.

Paste a 6-line tab into TAB_TEXT, set BPM and CHARS_PER_BEAT, and the script
writes a WAV.  Plucked-string tones via Karplus-Strong.

Tab format (top line = high e, bottom = low E):

    e|---5--7--8-----|
    B|---5--7--8-----|
    G|---5--7--7-----|
    D|---------------|
    A|---------------|
    E|---------------|

Each character column is one tick of CHARS_PER_BEAT per beat.  Multi-digit
frets (`10`, `12`, …) are read together.  '-' = nothing.  '|' = bar line.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

OUTPUT_WAV = Path(__file__).resolve().parent / "guitar_tab.wav"

SR = 44100
BPM = 110
CHARS_PER_BEAT = 4              # how many tab columns make one beat
NOTE_TAIL_SEC = 1.4              # how long a single note rings before fading
PLUCK_BRIGHTNESS = 0.55          # 0 = mellow, 1 = bright

# Standard tuning, low E → high e
TUNING_OPEN_HZ = [82.41, 110.00, 146.83, 196.00, 246.94, 329.63]

# ---------------------------------------------------------------------------
# Paste your tab between the triple quotes.  The included one is a
# trivial original A-minor-pentatonic noodle just to confirm the
# synthesiser is working — replace it with whatever tab you have.
# ---------------------------------------------------------------------------
TAB_TEXT = r"""
e|------------------5-8-5---------|
B|--------------5-8-------8-5-----|
G|----------5-7---------------7-5-|
D|------5-7-----------------------|
A|--5-7---------------------------|
E|-8------------------------------|
"""


# ---------------------------------------------------------------------------
# Karplus-Strong plucked-string synthesis
# ---------------------------------------------------------------------------

def karplus_strong(freq: float, dur: float, sr: int = SR,
                   decay: float = 0.9965, brightness: float = PLUCK_BRIGHTNESS,
                   rng: np.random.Generator | None = None) -> np.ndarray:
    """Returns a plucked-string tone at `freq` Hz lasting `dur` seconds."""
    n = max(0, int(dur * sr))
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    p = max(2, int(round(sr / freq)))
    rng = rng or np.random.default_rng()
    buf = rng.uniform(-1.0, 1.0, p).astype(np.float32)
    # Pre-filter the initial noise to control attack brightness.
    smoothings = int(round((1.0 - brightness) * 6))
    for _ in range(smoothings):
        buf = 0.5 * (buf + np.roll(buf, 1))
    out = np.empty(n, dtype=np.float32)
    idx = 0
    cur = float(buf[0])
    for i in range(n):
        out[i] = cur
        nxt = float(buf[(idx + 1) % p])
        new = decay * 0.5 * (cur + nxt)
        buf[idx] = new
        idx = (idx + 1) % p
        cur = float(buf[idx])
    # Apply tiny attack envelope so the pluck doesn't click.
    attack = min(int(sr * 0.004), n)
    if attack:
        out[:attack] *= np.linspace(0.0, 1.0, attack)
    return out


def fret_to_freq(string_idx: int, fret: int) -> float:
    return TUNING_OPEN_HZ[string_idx] * (2 ** (fret / 12.0))


# ---------------------------------------------------------------------------
# Tab parsing
# ---------------------------------------------------------------------------

def parse_tab(tab_text: str) -> list[tuple[int, int, int]]:
    """Returns a list of (column, string_idx, fret).
    string_idx: 0 = low E, 5 = high e."""
    raw_lines = [ln.rstrip() for ln in tab_text.splitlines() if "|" in ln]
    if len(raw_lines) < 6:
        raise ValueError(f"expected ≥6 tab lines, got {len(raw_lines)}")
    # Take the first six lines that look like tab lines.
    raw_lines = raw_lines[:6]
    # Strip everything before the first "|" — that's the string label.
    bodies = []
    for line in raw_lines:
        i = line.index("|")
        bodies.append(line[i + 1:])
    # Pad to same length.
    width = max(len(b) for b in bodies)
    bodies = [b.ljust(width) for b in bodies]
    # The first line in the tab text is the highest pitch (high e)
    # → string_idx 5. The last line is low E → string_idx 0.
    events: list[tuple[int, int, int]] = []
    for top_idx, body in enumerate(bodies):
        s_idx = 5 - top_idx                 # 5 (high e) at top, 0 (low E) at bottom
        col = 0
        while col < len(body):
            ch = body[col]
            if ch.isdigit():
                # Read 1–2 digit fret.
                if col + 1 < len(body) and body[col + 1].isdigit():
                    fret = int(body[col:col + 2])
                    events.append((col, s_idx, fret))
                    col += 2
                    continue
                else:
                    fret = int(ch)
                    events.append((col, s_idx, fret))
            col += 1
    return events


def render(events: list[tuple[int, int, int]],
           bpm: float = BPM,
           chars_per_beat: int = CHARS_PER_BEAT,
           tail: float = NOTE_TAIL_SEC,
           sr: int = SR) -> np.ndarray:
    sec_per_char = 60.0 / bpm / chars_per_beat
    if not events:
        return np.zeros(int(sr * 0.2), dtype=np.float32)
    last_col = max(e[0] for e in events)
    total = (last_col + 1) * sec_per_char + tail
    audio = np.zeros(int(total * sr) + sr, dtype=np.float32)
    rng = np.random.default_rng(7)
    for col, s_idx, fret in events:
        freq = fret_to_freq(s_idx, fret)
        note = karplus_strong(freq, tail, sr=sr, rng=rng)
        start = int(col * sec_per_char * sr)
        end = min(start + len(note), len(audio))
        # Vary amplitude per string a bit so highs aren't piercing.
        amp = 0.85 - 0.06 * (5 - s_idx)
        audio[start:end] += amp * note[: end - start]
    # Normalise to ~0.85 to keep headroom.
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio *= 0.85 / peak
    return audio


def write_wav(path: Path, audio: np.ndarray, sr: int = SR) -> None:
    a16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(a16.tobytes())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    events = parse_tab(TAB_TEXT)
    print(f"parsed {len(events)} note events  "
          f"@ {BPM} bpm, {CHARS_PER_BEAT} cols/beat")
    audio = render(events)
    write_wav(OUTPUT_WAV, audio)
    sz = OUTPUT_WAV.stat().st_size / 1024
    print(f"wrote {OUTPUT_WAV}  ({sz:.0f} KB, {len(audio)/SR:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
