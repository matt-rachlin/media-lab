#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Rhythm-peg video: a skull falls under gravity, ricocheting off tilted
blocks; each block hit triggers one note of the traditional public-domain
sea-shanty melody "What Shall We Do with the Drunken Sailor".

Workflow (standard for this genre of video):
  1. Score the melody as a list of (pitch, duration) note events.
  2. Lay out a target zig-zag path of bounce positions in world space.
  3. Inverse-solve, segment by segment, for the launch velocity needed
     to fly from one bounce position to the next in exactly the right
     time under gravity.  That gives the velocity *after* every bounce.
  4. The block at each bounce is rendered perpendicular to the bisector
     of (incoming velocity, outgoing velocity), so it visually looks
     like a reflective surface.
  5. Camera follows the skull vertically; pre-computed trajectory is
     deterministic, so motion + audio stay perfectly in sync.

Collision radius for the skull is derived from the alpha mask of the
source PNG along its long axis (the brief mentioned a circle drawn to
encompass the skull, overlapping the short axis a touch)."""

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
SKULL_PATH = Path.home() / "GLASS" / "processed" / "akm-muller-x" / "v1" / "final_best" / "BR18_color_boost.png"
OUTPUT = PROJECT_DIR / "skull-drunken-sailor.mp4"

W, H = 1080, 1920
FPS = 60

# ---------- Melody (D Dorian — public-domain folk shanty) ----------------
# Note names → frequencies (Hz). Plain pythagorean / equal-tempered.
NOTE_HZ = {
    "A3": 220.00, "B3": 246.94, "C4": 261.63, "D4": 293.66, "E4": 329.63,
    "F4": 349.23, "G4": 392.00, "A4": 440.00, "B4": 493.88, "C5": 523.25,
    "D5": 587.33, "E5": 659.25, "F5": 698.46, "G5": 783.99, "A5": 880.00,
}

# Each entry is one struck note.  Time spacing comes from NOTE_INTERVAL.
# Verse phrase (10 notes) sung three times, then a closing turn-around.
VERSE = ["D4", "D4", "D4", "D4", "D4", "F4", "A4", "A4", "G4", "F4"]
CLOSING = ["A4", "A4", "G4", "F4", "E4", "D4"]
NOTE_SEQUENCE = VERSE + VERSE + VERSE + CLOSING        # 36 notes

NOTE_INTERVAL = 0.40   # seconds between bounces (≈ 150 bpm 8th-note feel)
NOTE_SUSTAIN = 0.55    # seconds per note tail (short, plucky)
INTRO_SECONDS = 0.6    # silence + fall in before first bounce
OUTRO_SECONDS = 1.6    # let skull fall off after last bounce

# ---------- World physics ----------
GRAVITY = 1500.0       # px/s²  (world space; not the same as the camera)

# ---------- Geometry: where each bounce lives (world coords) -------------
# y grows downward; skull starts above y=0.
BOUNCE_DY = 230.0      # world-y between successive bounces
ZIGZAG_AMP = 240.0     # horizontal swing from centre
CENTER_X = W // 2
START_Y_WORLD = -120

# ---------- Visual / sprite ----------
SKULL_DISPLAY_W = 280  # rendered skull pixel width
COLLISION_R_FRAC = 0.46  # collision-circle radius as fraction of bbox long-axis
BLOCK_LEN = 260
BLOCK_THICK = 22
BLOCK_FILL = (215, 225, 240)
BLOCK_EDGE = (60, 70, 90)
GLOW_COLOR  = (140, 200, 255)

SR = 44100


# -------------------------------------------------------------------------
# Skull sprite preparation (alpha-bbox crop)
# -------------------------------------------------------------------------

def load_skull_sprite():
    pil = Image.open(SKULL_PATH).convert("RGBA")
    arr = np.array(pil)
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 24)
    x_lo, x_hi = int(xs.min()), int(xs.max())
    y_lo, y_hi = int(ys.min()), int(ys.max())
    cropped = arr[y_lo:y_hi + 1, x_lo:x_hi + 1]
    cw, ch = cropped.shape[1], cropped.shape[0]

    # Resize so width is SKULL_DISPLAY_W (preserve aspect).
    scale = SKULL_DISPLAY_W / cw
    nw = SKULL_DISPLAY_W
    nh = int(round(ch * scale))
    resized = cv2.resize(cropped, (nw, nh), interpolation=cv2.INTER_AREA)
    bgr = resized[:, :, [2, 1, 0]].astype(np.uint8)
    a   = resized[:, :, 3].astype(np.float32) / 255.0

    # Collision radius from the *long* axis of the bbox (height), so the
    # circle overlaps the short axis a little — matches the brief.
    long_axis = max(nw, nh)
    coll_r = long_axis * COLLISION_R_FRAC
    print(f"  sprite {nw}×{nh} px  collision r={coll_r:.1f} px")
    return bgr, a, coll_r, (nw, nh)


# -------------------------------------------------------------------------
# Layout: bounce positions, segment velocities, block angles
# -------------------------------------------------------------------------

def build_layout():
    n = len(NOTE_SEQUENCE)
    # positions[0] is the skull's start. positions[i] for i in 1..n is bounce i.
    # One extra position[n+1] for after the last bounce so the skull keeps moving.
    positions = np.zeros((n + 2, 2), dtype=np.float64)
    positions[0] = (CENTER_X, START_Y_WORLD)
    for i in range(1, n + 1):
        side = 1.0 if (i % 2 == 1) else -1.0
        positions[i] = (CENTER_X + side * ZIGZAG_AMP,
                        positions[i - 1, 1] + BOUNCE_DY)
    # Final phantom position so we can solve for v_post after last bounce too.
    last_side = 1.0 if ((n + 1) % 2 == 1) else -1.0
    positions[n + 1] = (CENTER_X + last_side * ZIGZAG_AMP * 0.5,
                        positions[n, 1] + BOUNCE_DY + 400.0)

    dt = NOTE_INTERVAL
    g = np.array([0.0, GRAVITY])

    # v_post[i] for i in 0..n  = the velocity that, applied at positions[i]
    # under gravity, lands the skull at positions[i+1] exactly dt later.
    v_post = np.zeros((n + 1, 2), dtype=np.float64)
    for i in range(n + 1):
        v_post[i] = (positions[i + 1] - positions[i] - 0.5 * g * dt * dt) / dt

    # v_pre[i] for i in 1..n = velocity arriving at bounce i (before bounce).
    v_pre = np.zeros((n + 1, 2), dtype=np.float64)
    for i in range(1, n + 1):
        v_pre[i] = v_post[i - 1] + g * dt

    # Block tilt angle from reflection: normal ∝ (v_pre − v_post); the block
    # itself is the *tangent line* perpendicular to that normal.
    block_angles_deg = np.zeros(n + 1, dtype=np.float64)  # 1..n meaningful
    for i in range(1, n + 1):
        diff = v_pre[i] - v_post[i]
        if np.linalg.norm(diff) < 1e-6:
            block_angles_deg[i] = 0.0
            continue
        n_hat = diff / np.linalg.norm(diff)
        # Tangent perpendicular to n_hat (rotate 90° CCW).
        tan = np.array([-n_hat[1], n_hat[0]])
        block_angles_deg[i] = float(np.degrees(np.arctan2(tan[1], tan[0])))

    return positions, v_post, v_pre, block_angles_deg


# -------------------------------------------------------------------------
# Trajectory: position + rotation per video frame
# -------------------------------------------------------------------------

def integrate_trajectory(positions, v_post, total_seconds):
    n_bounces = len(NOTE_SEQUENCE)
    dt = NOTE_INTERVAL
    g = np.array([0.0, GRAVITY])

    n_frames = int(round(total_seconds * FPS))
    pos_at_frame = np.zeros((n_frames, 2), dtype=np.float64)
    angle_at_frame = np.zeros(n_frames, dtype=np.float64)
    # Visual skull rotation: spin proportional to current horizontal speed.
    # We'll integrate ω over time so spin direction flips when skull reverses.
    cur_theta = 0.0
    prev_t = 0.0

    for f in range(n_frames):
        t_global = f / FPS - INTRO_SECONDS    # negative during intro
        if t_global < 0:
            # Intro: skull just sits high above start position, falling lightly
            # into the first bounce.  Linear visual ease-in.
            ease = (t_global + INTRO_SECONDS) / INTRO_SECONDS    # 0..1
            ease = max(0.0, min(1.0, ease))
            ix, iy = positions[0]
            # Slow descent from a bit above start point.
            pos_at_frame[f] = (ix, iy - 200.0 * (1.0 - ease))
            cur_omega = 0.0
        else:
            seg = int(t_global / dt)
            local_t = t_global - seg * dt
            if seg > n_bounces:
                seg = n_bounces                    # after-last-bounce segment
                local_t = t_global - n_bounces * dt
            p_start = positions[seg]
            v = v_post[seg]
            p = p_start + v * local_t + 0.5 * g * local_t * local_t
            pos_at_frame[f] = p
            # spin rate roughly proportional to horizontal speed
            cur_omega = (v[0] + g[0] * local_t) * 0.0035

        # Integrate visual angle (degrees)
        cur_t = f / FPS
        cur_theta += np.degrees(cur_omega) * (cur_t - prev_t)
        angle_at_frame[f] = cur_theta
        prev_t = cur_t

    return pos_at_frame, angle_at_frame


# -------------------------------------------------------------------------
# Audio — bell-like attack with exponential decay
# -------------------------------------------------------------------------

def synth_note(freq: float, dur: float = NOTE_SUSTAIN, sr: int = SR) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n) / sr
    env = np.exp(-t * 5.0)
    sig = (np.sin(2 * np.pi * freq * t)
           + 0.35 * np.sin(2 * np.pi * 2 * freq * t)
           + 0.18 * np.sin(2 * np.pi * 3 * freq * t))
    attack = max(1, int(sr * 0.004))
    env[:attack] *= np.linspace(0.0, 1.0, attack)
    return (sig * env * 0.55).astype(np.float32)


def build_audio_track(total_seconds: float) -> np.ndarray:
    track = np.zeros(int((total_seconds + 0.5) * SR), dtype=np.float32)
    for i, note in enumerate(NOTE_SEQUENCE):
        freq = NOTE_HZ[note]
        # Bounce i happens at t = INTRO_SECONDS + i * NOTE_INTERVAL  (i: 1-based)
        t_hit = INTRO_SECONDS + (i + 1) * NOTE_INTERVAL - NOTE_INTERVAL
        # ↑ bounce 1 plays at INTRO + 1*dt − dt = INTRO + 0*dt → at first bounce time
        # Actually: bounce 1 happens at t = INTRO + 1*dt, bounce 2 at INTRO + 2*dt, …
        # but i is 0-based, so:
        t_hit = INTRO_SECONDS + (i + 1) * NOTE_INTERVAL
        snd = synth_note(freq)
        si = int(t_hit * SR)
        se = min(si + len(snd), len(track))
        track[si:se] += snd[: se - si]
    # Normalise.
    peak = float(np.max(np.abs(track)))
    if peak > 0:
        track *= 0.82 / peak
    fade = int(0.05 * SR)
    track[:fade]  *= np.linspace(0, 1, fade)
    track[-fade:] *= np.linspace(1, 0, fade)
    return track


# -------------------------------------------------------------------------
# Rendering helpers
# -------------------------------------------------------------------------

def rotate_sprite(bgr: np.ndarray, alpha: np.ndarray, angle_deg: float):
    h, w = bgr.shape[:2]
    side = int(np.ceil(np.hypot(w, h))) + 4
    if side % 2:
        side += 1
    canvas_bgr = np.zeros((side, side, 3), dtype=np.uint8)
    canvas_a   = np.zeros((side, side), dtype=np.float32)
    ox = (side - w) // 2; oy = (side - h) // 2
    canvas_bgr[oy:oy + h, ox:ox + w] = bgr
    canvas_a  [oy:oy + h, ox:ox + w] = alpha
    M = cv2.getRotationMatrix2D((side / 2, side / 2), angle_deg, 1.0)
    rb = cv2.warpAffine(canvas_bgr, M, (side, side), borderValue=(0, 0, 0))
    ra = cv2.warpAffine(canvas_a,   M, (side, side), borderValue=0.0)
    return rb, ra


def composite(frame: np.ndarray, bgr: np.ndarray, alpha: np.ndarray,
              cx: float, cy: float) -> None:
    h, w = bgr.shape[:2]
    x = int(round(cx - w / 2))
    y = int(round(cy - h / 2))
    fx1, fy1 = max(0, x), max(0, y)
    fx2 = min(W, x + w); fy2 = min(H, y + h)
    if fx2 <= fx1 or fy2 <= fy1:
        return
    sx1, sy1 = fx1 - x, fy1 - y
    sx2 = sx1 + (fx2 - fx1); sy2 = sy1 + (fy2 - fy1)
    sp = bgr[sy1:sy2, sx1:sx2].astype(np.float32)
    a = alpha[sy1:sy2, sx1:sx2, None]
    reg = frame[fy1:fy2, fx1:fx2].astype(np.float32)
    frame[fy1:fy2, fx1:fx2] = np.clip(sp * a + reg * (1 - a), 0, 255).astype(np.uint8)


def draw_block(frame: np.ndarray, cx: int, cy: int, angle_deg: float,
               glow: float = 0.0) -> None:
    """Tilted rectangular block centred at (cx, cy)."""
    cos_a = float(np.cos(np.radians(angle_deg)))
    sin_a = float(np.sin(np.radians(angle_deg)))
    hw = BLOCK_LEN / 2; hh = BLOCK_THICK / 2
    corners = np.array([[-hw, -hh], [ hw, -hh], [ hw, hh], [-hw, hh]], dtype=np.float64)
    rot = corners @ np.array([[cos_a, sin_a], [-sin_a, cos_a]])
    rot += (cx, cy)
    pts = rot.astype(np.int32)

    if glow > 0:
        # Halo when the block is currently being struck.
        halo_pts = (corners * (1.0 + 0.7 * glow)) @ np.array([[cos_a, sin_a], [-sin_a, cos_a]])
        halo_pts += (cx, cy)
        halo_color = tuple(int(c * glow) for c in GLOW_COLOR)
        cv2.fillPoly(frame, [halo_pts.astype(np.int32)], halo_color, cv2.LINE_AA)

    cv2.fillPoly(frame, [pts], BLOCK_FILL, cv2.LINE_AA)
    cv2.polylines(frame, [pts], True, BLOCK_EDGE, 3, cv2.LINE_AA)


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main() -> int:
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH", file=sys.stderr); return 1
    if not SKULL_PATH.exists():
        print(f"missing skull: {SKULL_PATH}", file=sys.stderr); return 1

    print("preparing assets…")
    bgr, alpha, coll_r, (sw, sh) = load_skull_sprite()

    print("solving layout…")
    positions, v_post, v_pre, block_angles_deg = build_layout()
    n_bounces = len(NOTE_SEQUENCE)
    print(f"  {n_bounces} bounces, layout y-range:  "
          f"{positions[:, 1].min():.0f} → {positions[:, 1].max():.0f}")

    total_seconds = INTRO_SECONDS + n_bounces * NOTE_INTERVAL + OUTRO_SECONDS
    n_frames = int(round(total_seconds * FPS))
    print(f"  total {total_seconds:.2f} s  ({n_frames} frames)")

    print("integrating trajectory…")
    pos_at_frame, angle_at_frame = integrate_trajectory(
        positions, v_post, total_seconds)

    # Camera follows skull y; keep skull at ~38 % from top of screen.
    cam_target_screen_y = int(H * 0.38)

    # Times of each bounce (for the block-glow flash).
    bounce_times = [INTRO_SECONDS + (i + 1) * NOTE_INTERVAL for i in range(n_bounces)]

    print("synthesising audio…")
    audio = build_audio_track(total_seconds)

    with tempfile.TemporaryDirectory(prefix="sailor-", dir="/tmp/claude") as tmpdir:
        tmp = Path(tmpdir)
        wav_path = tmp / "audio.wav"
        video_path = tmp / "video.mp4"

        a16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
            wf.writeframes(a16.tobytes())

        print(f"rendering {n_frames} frames @ {FPS} fps…")
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
            "-r", str(FPS), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "medium", "-crf", "19",
            "-movflags", "+faststart",
            str(video_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None

        for fi in range(n_frames):
            t_now = fi / FPS

            skull_world = pos_at_frame[fi]
            cam_y = skull_world[1] - cam_target_screen_y
            skull_screen_y = skull_world[1] - cam_y       # ≡ cam_target_screen_y

            frame = np.zeros((H, W, 3), dtype=np.uint8)

            # Subtle vertical guide stripe down the centre (just for depth).
            cv2.line(frame, (CENTER_X, 0), (CENTER_X, H), (18, 18, 24), 2)

            # Blocks: only draw those visible (with glow if recently hit).
            for i in range(1, n_bounces + 1):
                bx, by = positions[i]
                sy = by - cam_y
                if sy < -200 or sy > H + 200:
                    continue
                dt_since_hit = t_now - bounce_times[i - 1]
                glow = 0.0
                if 0 <= dt_since_hit < 0.25:
                    glow = 1.0 - dt_since_hit / 0.25
                draw_block(frame, int(bx), int(sy), block_angles_deg[i], glow=glow)

            # Skull (rotated).
            rb, ra = rotate_sprite(bgr, alpha, -angle_at_frame[fi])
            composite(frame, rb, ra, skull_world[0], skull_screen_y)

            proc.stdin.write(frame.tobytes())
            if fi % 60 == 0:
                print(f"  frame {fi:>4}/{n_frames}  t={t_now:5.2f}s")

        proc.stdin.close()
        rc = proc.wait()
        if rc:
            print(f"ffmpeg video failed ({rc})", file=sys.stderr); return rc

        rc = subprocess.run([
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-i", str(wav_path),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            str(OUTPUT),
        ], stderr=subprocess.DEVNULL).returncode
        if rc:
            print(f"ffmpeg mux failed ({rc})", file=sys.stderr); return rc

    sz = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"wrote {OUTPUT}  ({sz:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
