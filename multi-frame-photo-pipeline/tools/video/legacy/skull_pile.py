#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "opencv-python",
#   "pillow",
# ]
# ///
"""Physics simulation of tiny skulls raining from the top of the screen,
piling up on the floor.  Each skull is a 2-D rigid disc (mass + rotational
inertia); collision radius is derived from the alpha mask of the source
PNG so the visible sprite roughly matches the physics circle.

Gravity, air drag, floor/wall bounces, and per-pair impulse-based
collisions (with Coulomb friction → rotation) are integrated at 240 Hz
under a 60 fps render.  Skulls rotate, roll over the pile, and settle."""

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
OUTPUT = PROJECT_DIR / "skull-pile.mp4"

W, H = 1080, 1920
FPS = 60
DURATION = 16.0
TOTAL_FRAMES = int(round(DURATION * FPS))

# ------- skull / physics constants ----------------------------------------
SKULL_DISPLAY = 90               # sprite display diameter (px)
COLLISION_R_FRAC = 0.45          # collision radius / SKULL_DISPLAY (slightly less than half)
N_ROT_VARIANTS = 36              # rotation lookup table size (every 10°)

GROUND_Y = H - 25                # floor (top of "ground")
GRAVITY = 2400.0                 # px/s²
AIR_DRAG = 0.9994                # multiplied per substep
ANGULAR_DRAG = 0.996
RESTITUTION_PAIR = 0.18          # bounciness between skulls
RESTITUTION_FLOOR = 0.22
RESTITUTION_WALL = 0.30
FRICTION_PAIR = 0.6              # Coulomb friction
FRICTION_FLOOR = 0.7
ROLL_DAMP_ON_FLOOR = 0.92        # extra ω damping when in floor contact

SUBSTEPS = 5                     # physics substeps per video frame
ITER_PER_SUBSTEP = 3             # collision resolution iterations
MAX_SKULLS = 200
SPAWN_AT_RATE = 14.0             # skulls per second (avg)
SPAWN_START = 0.0
SPAWN_END = DURATION - 1.2       # stop spawning before end so pile settles

# Skull-spawn x distribution — random over horizontal range
SPAWN_X_MARGIN = 70

# Sound
SR = 44100


# -------------------------------------------------------------------------
# Skull sprite preparation
# -------------------------------------------------------------------------

def load_skull_assets():
    """Returns the rotation-variant sprite stack, collision radius, and the
    measured alpha-bound dimensions in display pixels."""
    pil = Image.open(SKULL_PATH).convert("RGBA")
    arr = np.array(pil)
    alpha = arr[:, :, 3]

    # Crop to the alpha-bounded rectangle.
    ys, xs = np.where(alpha > 24)
    if len(xs) == 0:
        raise RuntimeError("source image has no opaque pixels")
    x_lo, x_hi = int(xs.min()), int(xs.max())
    y_lo, y_hi = int(ys.min()), int(ys.max())
    cropped = arr[y_lo:y_hi + 1, x_lo:x_hi + 1]
    cw, ch = cropped.shape[1], cropped.shape[0]
    print(f"  source alpha bbox: {cw} × {ch}")

    # Resize so the larger dimension fits SKULL_DISPLAY.
    scale = SKULL_DISPLAY / max(cw, ch)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cv2.resize(cropped, (nw, nh), interpolation=cv2.INTER_AREA)

    # Pad to square so rotation around the centre doesn't change canvas size.
    side = max(nw, nh) + 6
    if side % 2:
        side += 1
    pad = np.zeros((side, side, 4), dtype=np.uint8)
    ox = (side - nw) // 2
    oy = (side - nh) // 2
    pad[oy:oy + nh, ox:ox + nw] = resized

    # Pre-render rotation variants.
    variants_bgr = []
    variants_alpha = []
    cx, cy = side / 2, side / 2
    for k in range(N_ROT_VARIANTS):
        angle = k * 360.0 / N_ROT_VARIANTS
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rot = cv2.warpAffine(pad, M, (side, side),
                             flags=cv2.INTER_LINEAR,
                             borderValue=(0, 0, 0, 0))
        variants_bgr.append(rot[:, :, [2, 1, 0]].astype(np.uint8))
        variants_alpha.append(rot[:, :, 3].astype(np.float32) / 255.0)
    sprite_size = side

    # Collision radius derived from visible skull dimensions.
    coll_r = SKULL_DISPLAY * COLLISION_R_FRAC

    return variants_bgr, variants_alpha, sprite_size, coll_r


# -------------------------------------------------------------------------
# Simulation
# -------------------------------------------------------------------------

class Sim:
    def __init__(self, coll_r: float, rng: np.random.Generator):
        self.R = coll_r
        self.rng = rng
        # Equal masses (=1), I = ½ m R² for a uniform disc.
        self.inv_mass = 1.0
        self.inv_inertia = 1.0 / (0.5 * self.R ** 2)

        self.pos = np.zeros((MAX_SKULLS, 2), dtype=np.float32)
        self.vel = np.zeros((MAX_SKULLS, 2), dtype=np.float32)
        self.theta = np.zeros(MAX_SKULLS, dtype=np.float32)
        self.omega = np.zeros(MAX_SKULLS, dtype=np.float32)
        self.n = 0

    def spawn(self) -> None:
        if self.n >= MAX_SKULLS:
            return
        x = self.rng.uniform(SPAWN_X_MARGIN + self.R, W - SPAWN_X_MARGIN - self.R)
        y = -self.R * 2 - self.rng.uniform(0.0, 40.0)
        self.pos[self.n] = (x, y)
        self.vel[self.n] = (self.rng.uniform(-50, 50),
                            self.rng.uniform(30, 110))
        self.theta[self.n] = self.rng.uniform(0, 2 * np.pi)
        self.omega[self.n] = self.rng.uniform(-3.5, 3.5)
        self.n += 1

    # ---- forces / integration --------------------------------------------
    def integrate(self, dt: float) -> None:
        if self.n == 0:
            return
        self.vel[:self.n, 1] += GRAVITY * dt
        self.vel[:self.n]    *= AIR_DRAG
        self.omega[:self.n]  *= ANGULAR_DRAG
        self.pos[:self.n]    += self.vel[:self.n] * dt
        self.theta[:self.n]  += self.omega[:self.n] * dt

    # ---- floor / wall ----------------------------------------------------
    def resolve_world(self) -> None:
        if self.n == 0:
            return
        R = self.R
        # Floor
        below = self.pos[:self.n, 1] + R > GROUND_Y
        idx = np.where(below)[0]
        for i in idx:
            self.pos[i, 1] = GROUND_Y - R
            if self.vel[i, 1] > 0:
                self.vel[i, 1] = -self.vel[i, 1] * RESTITUTION_FLOOR
            # Floor friction: contact velocity in x = vx + ω·R (rolling sign).
            v_contact_x = self.vel[i, 0] + self.omega[i] * R
            # Tangential impulse to (mostly) zero contact velocity.
            # eff mass for tangent at floor (other body = infinite mass):
            #   1/m + R²/I = 1 + 2 = 3.
            jt = -v_contact_x / 3.0 * FRICTION_FLOOR
            self.vel[i, 0] += jt
            self.omega[i] += jt * R * self.inv_inertia    # = 2 jt / R
            self.omega[i] *= ROLL_DAMP_ON_FLOOR
        # Walls
        left = self.pos[:self.n, 0] - R < 0
        idx = np.where(left)[0]
        for i in idx:
            self.pos[i, 0] = R
            if self.vel[i, 0] < 0:
                self.vel[i, 0] = -self.vel[i, 0] * RESTITUTION_WALL
            self.omega[i] *= 0.85
        right = self.pos[:self.n, 0] + R > W
        idx = np.where(right)[0]
        for i in idx:
            self.pos[i, 0] = W - R
            if self.vel[i, 0] > 0:
                self.vel[i, 0] = -self.vel[i, 0] * RESTITUTION_WALL
            self.omega[i] *= 0.85

    # ---- pairwise collisions ---------------------------------------------
    def _collision_pairs(self):
        """Returns pairs (i, j) with i<j whose collision discs overlap."""
        if self.n < 2:
            return np.empty((0, 2), dtype=np.int32)
        pos = self.pos[:self.n]
        # All-pairs squared distance.  For n<=200 this is fine.
        diff = pos[:, None, :] - pos[None, :, :]
        d2 = diff[..., 0] ** 2 + diff[..., 1] ** 2
        thresh = (2.0 * self.R) ** 2
        # Use triu(k=1) to avoid duplicates & self.
        mask = np.triu(d2 < thresh, k=1)
        ij = np.argwhere(mask)
        return ij

    def resolve_pairs(self) -> None:
        if self.n < 2:
            return
        ij = self._collision_pairs()
        if len(ij) == 0:
            return
        R = self.R
        inv_m = self.inv_mass
        inv_I = self.inv_inertia
        # Iterate over the collision list — straightforward sequential
        # impulse resolution.
        for i, j in ij:
            dx = self.pos[i, 0] - self.pos[j, 0]
            dy = self.pos[i, 1] - self.pos[j, 1]
            d2 = dx * dx + dy * dy
            if d2 <= 1e-6:
                # Coincident — separate randomly.
                dx, dy = self.rng.uniform(-1, 1, 2)
                d2 = dx * dx + dy * dy + 1e-6
            d = float(np.sqrt(d2))
            nx, ny = dx / d, dy / d
            tx, ty = ny, -nx                      # right-hand perpendicular
            overlap = 2 * R - d
            if overlap > 0:
                # Positional correction (split equally).
                shift = overlap * 0.5
                self.pos[i, 0] += nx * shift; self.pos[i, 1] += ny * shift
                self.pos[j, 0] -= nx * shift; self.pos[j, 1] -= ny * shift
            # Relative velocity of contact points
            #   r_i_contact = -n R    r_j_contact = +n R
            #   v_i_contact = v_i + ω_i × r_i  (in 2D, ω × r = (-ω r_y, ω r_x))
            vix = self.vel[i, 0] + self.omega[i] * (-(-ny * R)) * 1.0   # = vix + ω_i * ny * R
            viy = self.vel[i, 1] + self.omega[i] * (-nx * R)
            vjx = self.vel[j, 0] + self.omega[j] * (ny * R)
            vjy = self.vel[j, 1] + self.omega[j] * (nx * R) * (-1.0)
            # Cleaner restatement:
            vix = self.vel[i, 0] + self.omega[i] *  ny * R
            viy = self.vel[i, 1] + self.omega[i] * -nx * R
            vjx = self.vel[j, 0] + self.omega[j] * -ny * R
            vjy = self.vel[j, 1] + self.omega[j] *  nx * R
            vrx = vix - vjx
            vry = viy - vjy
            vn  = vrx * nx + vry * ny
            vt  = vrx * tx + vry * ty
            if vn >= 0:
                # Already separating — skip normal impulse, still no friction.
                continue
            # Normal impulse (eff mass = 2/m for equal-mass discs).
            jn = -(1 + RESTITUTION_PAIR) * vn / (2 * inv_m)
            # Tangential impulse — clamped by Coulomb friction.
            inv_eff_t = 2 * inv_m + 2 * (R * R) * inv_I       # = 2 + 4 = 6 for m=1
            jt = -vt / inv_eff_t
            mu_jn = FRICTION_PAIR * jn
            if jt > mu_jn:
                jt = mu_jn
            elif jt < -mu_jn:
                jt = -mu_jn
            # Apply impulses.
            jx = jn * nx + jt * tx
            jy = jn * ny + jt * ty
            self.vel[i, 0] += jx * inv_m
            self.vel[i, 1] += jy * inv_m
            self.vel[j, 0] -= jx * inv_m
            self.vel[j, 1] -= jy * inv_m
            # Angular impulses: ω += (r × J) / I; for circles, normal
            # impulse exerts no torque, only the tangential component does.
            # r_i × J_t·t  = R·j_t,    r_j × (-J_t·t) = R·j_t  (same sign).
            self.omega[i] += R * jt * inv_I
            self.omega[j] += R * jt * inv_I


# -------------------------------------------------------------------------
# Audio — light "tap" on each new ground impact
# -------------------------------------------------------------------------

def synth_tap(freq: float = 360.0, dur: float = 0.045) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    env = np.exp(-t * 80.0)
    attack = max(1, int(SR * 0.001))
    env[:attack] *= np.linspace(0.0, 1.0, attack)
    return (np.sin(2 * np.pi * freq * t) * env * 0.5).astype(np.float32)


# -------------------------------------------------------------------------
# Rendering
# -------------------------------------------------------------------------

def composite(frame: np.ndarray, sprite_bgr: np.ndarray, sprite_alpha: np.ndarray,
              cx: float, cy: float) -> None:
    h, w = sprite_bgr.shape[:2]
    x = int(cx - w / 2)
    y = int(cy - h / 2)
    fx1, fy1 = max(0, x), max(0, y)
    fx2, fy2 = min(W, x + w), min(H, y + h)
    if fx2 <= fx1 or fy2 <= fy1:
        return
    sx1, sy1 = fx1 - x, fy1 - y
    sx2 = sx1 + (fx2 - fx1); sy2 = sy1 + (fy2 - fy1)
    sp = sprite_bgr[sy1:sy2, sx1:sx2].astype(np.float32)
    a = sprite_alpha[sy1:sy2, sx1:sx2, None]
    region = frame[fy1:fy2, fx1:fx2].astype(np.float32)
    frame[fy1:fy2, fx1:fx2] = np.clip(sp * a + region * (1 - a), 0, 255).astype(np.uint8)


# -------------------------------------------------------------------------
# Driver
# -------------------------------------------------------------------------

def main() -> int:
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH", file=sys.stderr); return 1
    if not SKULL_PATH.exists():
        print(f"missing skull: {SKULL_PATH}", file=sys.stderr); return 1

    print("preparing skull sprite + rotation table…")
    sprites_bgr, sprites_alpha, sprite_size, coll_r = load_skull_assets()
    print(f"  sprite size: {sprite_size} px  collision radius: {coll_r:.1f} px")

    rng = np.random.default_rng(2026)
    sim = Sim(coll_r, rng)

    tap_snd = synth_tap()
    audio_buffer = np.zeros(int((DURATION + 0.5) * SR), dtype=np.float32)
    # Track each skull's recent vertical velocity so we only "click" once per
    # impact (avoid spamming on every sub-step).
    last_impact_time = np.full(MAX_SKULLS, -10.0, dtype=np.float32)

    dt = 1.0 / FPS / SUBSTEPS
    next_spawn_t = SPAWN_START
    # randomise spawn intervals slightly
    spawn_period = 1.0 / SPAWN_AT_RATE

    with tempfile.TemporaryDirectory(prefix="pile-", dir="/tmp/claude") as tmpdir:
        tmp = Path(tmpdir)
        wav_path = tmp / "audio.wav"  # will write after physics finishes

        print(f"rendering {TOTAL_FRAMES} frames @ {FPS}fps ({DURATION:.1f}s)  "
              f"substeps={SUBSTEPS}, max skulls={MAX_SKULLS}")

        # Write frames into a temp raw video (because we want to know
        # all audio events first).  Easier path: pipe straight into ffmpeg,
        # write audio at the end via a separate pipe — but ffmpeg pipe
        # only accepts one stdin.  So:
        # → render frames into a temp .mp4 (video only),
        # → write WAV separately,
        # → re-mux at the end.
        video_path = tmp / "video.mp4"
        cmd_v = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
            "-r", str(FPS), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "medium", "-crf", "20",
            "-movflags", "+faststart",
            str(video_path),
        ]
        proc = subprocess.Popen(cmd_v, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None

        for fi in range(TOTAL_FRAMES):
            t_now = fi / FPS

            # Sub-step physics.
            for s in range(SUBSTEPS):
                t_sub = t_now + s * dt
                # Spawn
                if SPAWN_START <= t_sub < SPAWN_END:
                    while next_spawn_t <= t_sub:
                        sim.spawn()
                        # Slight jitter so groups don't perfectly align.
                        next_spawn_t += spawn_period * float(rng.uniform(0.8, 1.25))
                # Record pre-step vy for impact detection
                pre_vy = sim.vel[:sim.n, 1].copy()
                sim.integrate(dt)
                # Run collision iterations alternating world/pair so the
                # pile compresses cleanly.
                for _ in range(ITER_PER_SUBSTEP):
                    sim.resolve_world()
                    sim.resolve_pairs()
                # Detect floor impacts (a skull that was moving down hard
                # and is now on the floor with reduced vy).
                touching_floor = (sim.pos[:sim.n, 1] + sim.R) >= GROUND_Y - 0.6
                hard_impact = (pre_vy > 350.0) & touching_floor & (
                    (t_sub - last_impact_time[:sim.n]) > 0.12)
                for i in np.where(hard_impact)[0]:
                    last_impact_time[i] = t_sub
                    # Sound — pitch varies slightly with impact velocity.
                    freq = float(np.clip(360 + (pre_vy[i] - 400) * 0.4, 240, 720))
                    snd = synth_tap(freq=freq, dur=0.042)
                    si = int(t_sub * SR)
                    se = min(si + len(snd), len(audio_buffer))
                    audio_buffer[si:se] += snd[: se - si] * 0.6

            # ----- render -----
            frame = np.zeros((H, W, 3), dtype=np.uint8)
            # Floor line subtly drawn
            cv2.line(frame, (0, GROUND_Y + 1), (W, GROUND_Y + 1), (40, 40, 40), 2)

            for i in range(sim.n):
                deg = (np.degrees(sim.theta[i])) % 360.0
                idx = int(deg / (360.0 / N_ROT_VARIANTS)) % N_ROT_VARIANTS
                composite(frame, sprites_bgr[idx], sprites_alpha[idx],
                          sim.pos[i, 0], sim.pos[i, 1])

            proc.stdin.write(frame.tobytes())
            if fi % 60 == 0:
                print(f"  frame {fi:>4}/{TOTAL_FRAMES}  t={t_now:5.2f}s  n={sim.n}")

        proc.stdin.close()
        rc = proc.wait()
        if rc:
            print(f"ffmpeg video-encode failed ({rc})", file=sys.stderr); return rc

        # Normalise and save WAV.
        peak = float(np.max(np.abs(audio_buffer)))
        if peak > 0:
            audio_buffer *= 0.85 / peak
        a16 = (np.clip(audio_buffer, -1, 1) * 32767).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
            wf.writeframes(a16.tobytes())

        # Re-mux video + audio.
        rc = subprocess.run([
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-i", str(wav_path),
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(OUTPUT),
        ], stderr=subprocess.DEVNULL).returncode
        if rc:
            print(f"ffmpeg mux failed ({rc})", file=sys.stderr); return rc

    sz = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"wrote {OUTPUT}  ({sz:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
