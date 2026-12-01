#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Tetris-inspired falling-blocks scene with the AKM-Muller skull as the
2×2 square piece — Instagram Reel.

Pieces drop into a 10×18 well, lock at scripted positions, occasional
full rows flash and clear, score ticks upward. The square piece is
rendered with the skull sprite. Final score: 59 009.
Original colors and original chiptune sounds — no copyrighted assets."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
SKULL_PATH = Path.home() / "GLASS" / "picks" / "transparent" / "akm-muller.png"
OUTPUT = PROJECT_DIR / "skull-blocks.mp4"

W, H = 1080, 1920
FPS = 60
DURATION = 13.0
TOTAL_FRAMES = int(round(DURATION * FPS))

# ---- Playfield -----------------------------------------------------------
GRID_W = 10
GRID_H = 18
CELL = 88
GRID_PX_W = GRID_W * CELL                       # 880
GRID_PX_H = GRID_H * CELL                       # 1584
GRID_OX = (W - GRID_PX_W) // 2                  # 100
SCORE_BAND_H = 200
GRID_OY = SCORE_BAND_H + 40                     # 240

BG_COLOR     = (24, 18, 10)
GRID_BG      = (38, 30, 22)
GRID_LINE    = (60, 55, 50)
BORDER       = (210, 210, 215)
SCORE_FG     = (240, 240, 240)
FLASH_COLOR  = (250, 250, 250)

# ---- Piece definitions (rotation 0, anchored at top-left of bbox) -------
PIECE_CELLS = {
    "I": [(0, 0), (0, 1), (0, 2), (0, 3)],     # vertical 1×4
    "I_H": [(0, 0), (1, 0), (2, 0), (3, 0)],    # horizontal 4×1
    "O": [(0, 0), (1, 0), (0, 1), (1, 1)],     # 2×2 (skull)
    "T": [(0, 0), (1, 0), (2, 0), (1, 1)],
    "T_R": [(0, 0), (0, 1), (1, 1), (0, 2)],
    "S": [(1, 0), (2, 0), (0, 1), (1, 1)],
    "Z": [(0, 0), (1, 0), (1, 1), (2, 1)],
    "L": [(0, 0), (0, 1), (0, 2), (1, 2)],
    "L_R": [(0, 0), (1, 0), (2, 0), (0, 1)],
    "J": [(1, 0), (1, 1), (1, 2), (0, 2)],
    "J_R": [(0, 0), (0, 1), (1, 1), (2, 1)],
}

PIECE_COLOR = {
    "I":   (220, 200, 100),   # cyan
    "I_H": (220, 200, 100),
    "O":   (80, 235, 235),    # yellow (rendered with skull)
    "T":   (210, 90, 200),    # purple
    "T_R": (210, 90, 200),
    "S":   (100, 220, 100),   # green
    "Z":   (90, 100, 235),    # red
    "L":   (60, 160, 240),    # orange
    "L_R": (60, 160, 240),
    "J":   (235, 140, 80),    # blue
    "J_R": (235, 140, 80),
}

SAMPLE_RATE = 44100

# Visible skull bottom-fraction offset (alpha padding inside the sprite)
SKULL_BOTTOM_FRAC = 0.355


# ---- Sound synthesis -----------------------------------------------------

def synth_tone(freq, duration, wave="square", decay=12.0, amp=1.0):
    n = int(SAMPLE_RATE * duration)
    t = np.arange(n) / SAMPLE_RATE
    if wave == "square":
        s = np.sign(np.sin(2 * np.pi * freq * t))
    elif wave == "triangle":
        period = 1.0 / freq
        s = 2 * np.abs(2 * (t / period - np.floor(t / period + 0.5))) - 1
    else:
        s = np.sin(2 * np.pi * freq * t)
    env = np.exp(-t * decay)
    attack = max(1, int(SAMPLE_RATE * 0.003))
    env[:attack] *= np.linspace(0.0, 1.0, attack)
    return (s * env * amp).astype(np.float32)


def synth_arpeggio(notes, dur_each, wave="square", decay=8.0):
    return np.concatenate([synth_tone(f, dur_each, wave=wave, decay=decay) for f in notes])


LOCK_SND   = synth_tone(160, 0.07, decay=22, amp=0.6)
LINE_SND   = synth_arpeggio([784, 659, 523, 392], 0.06, decay=8)
TETRIS_SND = synth_arpeggio([392, 523, 659, 784, 1047, 1319, 1568], 0.08, decay=5.5)
FANFARE_SND = synth_arpeggio([523, 659, 784, 1047, 784, 1047, 1319, 1568, 2093], 0.10, decay=4.5)


def render_audio(events, duration):
    total_samples = int(duration * SAMPLE_RATE) + SAMPLE_RATE
    audio = np.zeros(total_samples, dtype=np.float32)
    for t, snd in events:
        start = int(t * SAMPLE_RATE)
        end = min(start + len(snd), total_samples)
        audio[start:end] += snd[: end - start]
    audio = audio[: int((duration + 0.5) * SAMPLE_RATE)]
    audio = np.clip(audio * 0.6, -0.95, 0.95)
    return (audio * 32767).astype(np.int16)


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())


# ---- Sprite helpers ------------------------------------------------------

def load_skull(size: int):
    img = Image.open(SKULL_PATH).convert("RGBA")
    img = img.resize((size, size), Image.LANCZOS)
    arr = np.array(img)
    bgr = arr[:, :, [2, 1, 0]].astype(np.float32)
    a = arr[:, :, 3].astype(np.float32) / 255.0
    return bgr, a


def composite_sprite(frame, bgr, alpha, cx, cy):
    h, w = bgr.shape[:2]
    x = int(cx - w / 2)
    y = int(cy - h / 2)
    x1, y1 = max(0, x), max(0, y)
    x2 = min(W, x + w)
    y2 = min(H, y + h)
    if x2 <= x1 or y2 <= y1:
        return
    sx1, sy1 = x1 - x, y1 - y
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)
    sprite = bgr[sy1:sy2, sx1:sx2]
    a = alpha[sy1:sy2, sx1:sx2, None]
    region = frame[y1:y2, x1:x2].astype(np.float32)
    blended = sprite * a + region * (1.0 - a)
    frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)


def draw_cell(frame: np.ndarray, col: int, row: int, color: tuple) -> None:
    x = GRID_OX + col * CELL
    y = GRID_OY + row * CELL
    cv2.rectangle(frame, (x + 2, y + 2), (x + CELL - 2, y + CELL - 2), color, -1)
    # Bevel
    light = tuple(min(255, int(c * 1.35)) for c in color)
    dark  = tuple(int(c * 0.55) for c in color)
    cv2.line(frame, (x + 2, y + 2), (x + CELL - 2, y + 2), light, 4)
    cv2.line(frame, (x + 2, y + 2), (x + 2, y + CELL - 2), light, 4)
    cv2.line(frame, (x + 2, y + CELL - 2), (x + CELL - 2, y + CELL - 2), dark, 4)
    cv2.line(frame, (x + CELL - 2, y + 2), (x + CELL - 2, y + CELL - 2), dark, 4)


# ---- Scripted level ------------------------------------------------------

# Initial stack — pre-filled bottom rows with gaps, "mid-game" feel.
# Codes: piece-type ids; we look up colour from PIECE_COLOR.
def initial_stack():
    s = [[None] * GRID_W for _ in range(GRID_H)]
    # bottom row (17): gap at cols 4 and 9
    row17 = ["S", "Z", "L", "T", None, "J", "I_H", "I_H", "Z", None]
    # row 16: gap at cols 2 and 7
    row16 = ["T", "L", None, "S", "J", "Z", "I_H", None, "S", "T"]
    # row 15: lots of gaps
    row15 = ["L", None, None, "Z", None, "S", "T", None, None, "J"]
    for col, c in enumerate(row17): s[17][col] = c
    for col, c in enumerate(row16): s[16][col] = c
    for col, c in enumerate(row15): s[15][col] = c
    return s


# Drop events. Each event:
# - spawn_t / lock_t: piece visible falling between these
# - piece: piece-type key
# - col: bbox top-left column at lock
# - row: bbox top-left row at lock (where it comes to rest)
# - clear_rows: rows to remove right after lock
# - score_after: score value after this event
EVENTS = [
    # 1
    {"spawn_t": 0.5, "lock_t": 1.0, "piece": "O", "col": 4, "row": 13,
     "clear_rows": [], "score_after": 100},
    # 2 — finishes off row 17 (col 4 gap covered by... we'll place J vertical)
    {"spawn_t": 1.3, "lock_t": 1.9, "piece": "I", "col": 4, "row": 13,
     "clear_rows": [], "score_after": 200},
    # 3 — clears row 17 by filling col 9
    {"spawn_t": 2.2, "lock_t": 2.8, "piece": "I", "col": 9, "row": 14,
     "clear_rows": [17], "score_after": 500},
    # 4 — drops a Z
    {"spawn_t": 3.1, "lock_t": 3.7, "piece": "Z", "col": 7, "row": 16,
     "clear_rows": [], "score_after": 600},
    # 5 — skull lands and clears row 17 (now)
    {"spawn_t": 4.0, "lock_t": 4.6, "piece": "O", "col": 1, "row": 16,
     "clear_rows": [17], "score_after": 1000},
    # 6 — L piece, no clear
    {"spawn_t": 4.9, "lock_t": 5.5, "piece": "L", "col": 5, "row": 15,
     "clear_rows": [], "score_after": 1100},
    # 7 — TETRIS: long I vertical fills the well, clears 4 rows
    {"spawn_t": 5.8, "lock_t": 6.4, "piece": "I", "col": 0, "row": 14,
     "clear_rows": [14, 15, 16, 17], "score_after": 13500},
    # 8 — skull again
    {"spawn_t": 6.7, "lock_t": 7.3, "piece": "O", "col": 0, "row": 16,
     "clear_rows": [], "score_after": 13700},
    # 9 — S piece
    {"spawn_t": 7.6, "lock_t": 8.2, "piece": "S", "col": 5, "row": 16,
     "clear_rows": [], "score_after": 13900},
    # 10 — TETRIS again
    {"spawn_t": 8.5, "lock_t": 9.1, "piece": "I", "col": 8, "row": 14,
     "clear_rows": [14, 15, 16, 17], "score_after": 38900},
    # 11 — final skull TETRIS+combo bonus
    {"spawn_t": 9.4, "lock_t": 10.0, "piece": "O", "col": 4, "row": 16,
     "clear_rows": [], "score_after": 59009},
]

GAME_OVER_T = 11.0   # FINAL score lands at lock #11 (10.0); the rest is a hold


# ---- Stack-state precomputation -----------------------------------------

def compute_stack_states():
    """Returns a list of (event_idx_or_-1, stack_snapshot) pairs that the
    renderer indexes at each frame."""
    s = initial_stack()
    snapshots = [(-1, [row[:] for row in s])]   # pre-event state
    for i, ev in enumerate(EVENTS):
        # Place the piece into stack at (ev['col'], ev['row'])
        cells = PIECE_CELLS[ev["piece"]]
        for dx, dy in cells:
            r, c = ev["row"] + dy, ev["col"] + dx
            if 0 <= r < GRID_H and 0 <= c < GRID_W:
                s[r][c] = ev["piece"]
        # Clear scripted rows then shift everything above down.
        rows_to_clear = sorted(set(ev["clear_rows"]), reverse=False)
        if rows_to_clear:
            for r in rows_to_clear:
                s[r] = [None] * GRID_W
            # Cleanly shift everything down. Filter out cleared rows then
            # pad on top.
            kept = [row for r, row in enumerate(s) if r not in rows_to_clear or not all(c is None for c in row)]
            # Actually simpler: just remove the cleared rows and prepend
            # the same number of empty rows.
            new_s = [row[:] for r, row in enumerate(s) if r not in rows_to_clear]
            while len(new_s) < GRID_H:
                new_s.insert(0, [None] * GRID_W)
            s = new_s
        snapshots.append((i, [row[:] for row in s]))
    return snapshots


# ---- Audio events --------------------------------------------------------

def gather_audio_events():
    events = []
    for i, ev in enumerate(EVENTS):
        events.append((ev["lock_t"], LOCK_SND))
        if ev["clear_rows"]:
            snd = TETRIS_SND if len(ev["clear_rows"]) >= 4 else LINE_SND
            events.append((ev["lock_t"] + 0.05, snd))
    events.append((EVENTS[-1]["lock_t"] + 0.30, FANFARE_SND))
    return events


# ---- Rendering ----------------------------------------------------------

def render():
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH", file=sys.stderr); sys.exit(1)
    if not SKULL_PATH.exists():
        print(f"missing: {SKULL_PATH}", file=sys.stderr); sys.exit(1)

    print("loading skull sprite…")
    skull_size = CELL * 2 + 8        # spans 2 cells plus a touch
    skull_bgr, skull_alpha = load_skull(skull_size)

    snapshots = compute_stack_states()
    print(f"events: {len(EVENTS)}")
    for i, ev in enumerate(EVENTS):
        print(f"  ev{i+1:2}  lock_t={ev['lock_t']:5.2f}  piece={ev['piece']:3}  "
              f"clear={ev['clear_rows']}  score={ev['score_after']}")

    audio_events = gather_audio_events()
    audio = render_audio(audio_events, DURATION)

    with tempfile.TemporaryDirectory(prefix="blocks-", dir="/tmp/claude") as tmpdir:
        tmp = Path(tmpdir)
        wav_path = tmp / "audio.wav"
        write_wav(wav_path, audio)

        print(f"rendering {TOTAL_FRAMES} frames @ {FPS}fps ({DURATION:.1f}s)…")
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
            "-r", str(FPS), "-i", "-",
            "-i", str(wav_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "medium", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(OUTPUT),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None

        for fi in range(TOTAL_FRAMES):
            t = fi / FPS
            frame = np.zeros((H, W, 3), dtype=np.uint8)
            frame[:] = BG_COLOR

            # Score band
            score = 0
            for ev in EVENTS:
                if t >= ev["lock_t"]:
                    score = ev["score_after"]
            score_txt = f"{score:06d}"
            (tw, th), _ = cv2.getTextSize(score_txt, cv2.FONT_HERSHEY_SIMPLEX, 3.0, 8)
            cv2.putText(frame, score_txt,
                        (W // 2 - tw // 2, SCORE_BAND_H - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 3.0, SCORE_FG, 8, cv2.LINE_AA)

            # Grid background panel
            cv2.rectangle(frame,
                          (GRID_OX - 8, GRID_OY - 8),
                          (GRID_OX + GRID_PX_W + 8, GRID_OY + GRID_PX_H + 8),
                          BORDER, -1)
            cv2.rectangle(frame,
                          (GRID_OX, GRID_OY),
                          (GRID_OX + GRID_PX_W, GRID_OY + GRID_PX_H),
                          GRID_BG, -1)
            # Faint grid lines
            for c in range(1, GRID_W):
                x = GRID_OX + c * CELL
                cv2.line(frame, (x, GRID_OY), (x, GRID_OY + GRID_PX_H), GRID_LINE, 1)
            for r in range(1, GRID_H):
                y = GRID_OY + r * CELL
                cv2.line(frame, (GRID_OX, y), (GRID_OX + GRID_PX_W, y), GRID_LINE, 1)

            # Find current stack snapshot: the latest one whose lock_t <= t
            snap_idx = 0
            for i, ev in enumerate(EVENTS):
                if t >= ev["lock_t"]:
                    snap_idx = i + 1   # snapshot AFTER this event
            stack = snapshots[snap_idx][1]

            # Line-clear flash overlay: if t is within 0.25 s after a clear,
            # paint the cleared rows white (pre-shift, on the previous
            # snapshot) — use the stack from BEFORE the event for the flash.
            flashing_rows = None
            for ev in EVENTS:
                if ev["clear_rows"] and ev["lock_t"] <= t < ev["lock_t"] + 0.25:
                    flashing_rows = ev["clear_rows"]
                    # use previous snapshot (the one with cells still in place)
                    pre_idx = snap_idx - 1
                    if pre_idx >= 0:
                        # Use pre-clear stack: snapshot[pre_idx] is BEFORE this ev
                        # snapshot[snap_idx] is AFTER. We want the one with rows
                        # still populated, which is the pre-clear stack of THIS
                        # event = snapshots[snap_idx - 1] if it exists.
                        stack = snapshots[snap_idx - 1][1]
                    break

            # Draw the locked stack
            for r in range(GRID_H):
                for c in range(GRID_W):
                    piece = stack[r][c]
                    if piece is None:
                        continue
                    if flashing_rows and r in flashing_rows:
                        draw_cell(frame, c, r, FLASH_COLOR)
                    elif piece == "O":
                        # the O cells in the locked stack are drawn as
                        # cells (so a row clear can flash them); but we
                        # want the full skull for un-cleared O blocks.
                        draw_cell(frame, c, r, PIECE_COLOR["O"])
                    else:
                        draw_cell(frame, c, r, PIECE_COLOR[piece])

            # Overlay skull sprites on any 2×2 locked O block in the stack.
            # Scan the stack for top-left cells of O blocks.
            if not flashing_rows:
                seen = set()
                for r in range(GRID_H - 1):
                    for c in range(GRID_W - 1):
                        if (r, c) in seen:
                            continue
                        if (stack[r][c] == "O" and stack[r][c + 1] == "O"
                                and stack[r + 1][c] == "O" and stack[r + 1][c + 1] == "O"):
                            cx = GRID_OX + c * CELL + CELL
                            cy = GRID_OY + r * CELL + CELL
                            composite_sprite(frame, skull_bgr, skull_alpha, cx, cy)
                            for dr in range(2):
                                for dc in range(2):
                                    seen.add((r + dr, c + dc))

            # Currently-falling piece (if any)
            for ev in EVENTS:
                if ev["spawn_t"] <= t < ev["lock_t"]:
                    p = (t - ev["spawn_t"]) / (ev["lock_t"] - ev["spawn_t"])
                    # Smooth-step a bit so it eases into the lock
                    p = p * p * (3 - 2 * p)
                    spawn_row = -4
                    cur_row = spawn_row + (ev["row"] - spawn_row) * p
                    cells = PIECE_CELLS[ev["piece"]]
                    if ev["piece"] == "O":
                        # Draw skull sprite for falling O piece
                        cx = GRID_OX + ev["col"] * CELL + CELL
                        cy = GRID_OY + cur_row * CELL + CELL
                        composite_sprite(frame, skull_bgr, skull_alpha, cx, cy)
                    else:
                        for dx, dy in cells:
                            rr = int(round(cur_row + dy))
                            cc = ev["col"] + dx
                            if -3 <= rr < GRID_H and 0 <= cc < GRID_W:
                                # Allow drawing slightly above the grid
                                if rr < 0:
                                    continue
                                draw_cell(frame, cc, rr, PIECE_COLOR[ev["piece"]])
                    break

            proc.stdin.write(frame.tobytes())
            if fi % 60 == 0:
                print(f"  frame {fi:>4}/{TOTAL_FRAMES}  t={t:5.2f}s  score={score}")

        proc.stdin.close()
        rc = proc.wait()
        if rc:
            print(f"ffmpeg exited {rc}", file=sys.stderr); sys.exit(rc)

    sz = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"wrote {OUTPUT}  ({sz:.1f} MB)")


if __name__ == "__main__":
    render()
