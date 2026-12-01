"""Frame effects toolkit refactored from skull_* legacy scripts.

Each effect operates on a single RGB uint8 frame (or initialises a stateful
animator that emits frames). Game/physics simulations are state classes
(falling_blocks, invader_swarm, pile_animation, pong) — call .step(dt)
then .render(frame) to advance and draw.

The legacy scripts hardwired the skull sprite, audio, scores, and layouts;
this refactor exposes parameters (sprite, palette, grid size, timing) so
the same code can drive different reels.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Falling blocks (tetris-style) — from skull_blocks.py
# ---------------------------------------------------------------------------

PIECE_CELLS = {
    "I":   [(0, 0), (0, 1), (0, 2), (0, 3)],
    "I_H": [(0, 0), (1, 0), (2, 0), (3, 0)],
    "O":   [(0, 0), (1, 0), (0, 1), (1, 1)],
    "T":   [(0, 0), (1, 0), (2, 0), (1, 1)],
    "S":   [(1, 0), (2, 0), (0, 1), (1, 1)],
    "Z":   [(0, 0), (1, 0), (1, 1), (2, 1)],
    "L":   [(0, 0), (0, 1), (0, 2), (1, 2)],
    "J":   [(1, 0), (1, 1), (1, 2), (0, 2)],
}


@dataclass
class FallingBlocks:
    """Tetris-inspired falling-blocks animator."""
    grid_w: int = 10
    grid_h: int = 18
    cell_size: int = 88
    origin_xy: tuple[int, int] = (100, 240)
    bg_color: tuple[int, int, int] = (10, 18, 24)
    grid_bg: tuple[int, int, int] = (22, 30, 38)
    grid_line: tuple[int, int, int] = (50, 55, 60)
    border: tuple[int, int, int] = (215, 210, 210)
    palette: dict[str, tuple[int, int, int]] = field(default_factory=lambda: {
        "I": (100, 200, 220), "O": (235, 235, 80), "T": (200, 90, 210),
        "S": (100, 220, 100), "Z": (235, 100, 90), "L": (240, 160, 60),
        "J": (80, 140, 235),
    })
    # state
    grid: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.grid = np.zeros((self.grid_h, self.grid_w), dtype=np.int8)
        self._piece_at: dict[tuple[int, int], str] = {}

    def place(self, kind: str, col: int, row: int) -> None:
        for dx, dy in PIECE_CELLS[kind]:
            cx, cy = col + dx, row + dy
            if 0 <= cx < self.grid_w and 0 <= cy < self.grid_h:
                self.grid[cy, cx] = 1
                self._piece_at[(cy, cx)] = kind

    def clear_row(self, row: int) -> None:
        self.grid[1:row + 1] = self.grid[0:row]
        self.grid[0] = 0
        # rebuild piece_at after row shift (approximate)
        self._piece_at = {(y, x): k for (y, x), k in self._piece_at.items() if y != row}

    def render(self, frame: np.ndarray, falling: tuple[str, float, float] | None = None,
               sprite_rgba: np.ndarray | None = None) -> np.ndarray:
        """Draw playfield + optionally a falling piece into `frame`. Returns frame."""
        ox, oy = self.origin_xy
        gw_px = self.grid_w * self.cell_size
        gh_px = self.grid_h * self.cell_size
        cv2.rectangle(frame, (ox, oy), (ox + gw_px, oy + gh_px), self.grid_bg, -1)
        # grid lines
        for c in range(self.grid_w + 1):
            x = ox + c * self.cell_size
            cv2.line(frame, (x, oy), (x, oy + gh_px), self.grid_line, 1)
        for r in range(self.grid_h + 1):
            y = oy + r * self.cell_size
            cv2.line(frame, (ox, y), (ox + gw_px, y), self.grid_line, 1)
        cv2.rectangle(frame, (ox, oy), (ox + gw_px, oy + gh_px), self.border, 3)
        # locked blocks
        for (y, x), kind in self._piece_at.items():
            col = self.palette.get(kind, (200, 200, 200))
            px = ox + x * self.cell_size
            py = oy + y * self.cell_size
            cv2.rectangle(frame, (px + 2, py + 2),
                          (px + self.cell_size - 2, py + self.cell_size - 2), col, -1)
        # falling piece
        if falling is not None:
            kind, fx, fy = falling
            col = self.palette.get(kind, (200, 200, 200))
            for dx, dy in PIECE_CELLS[kind]:
                px = ox + int((fx + dx) * self.cell_size)
                py = oy + int((fy + dy) * self.cell_size)
                cv2.rectangle(frame, (px + 2, py + 2),
                              (px + self.cell_size - 2, py + self.cell_size - 2), col, -1)
                if kind == "O" and sprite_rgba is not None and dx == 0 and dy == 0:
                    sz = self.cell_size * 2 - 4
                    sp = cv2.resize(sprite_rgba, (sz, sz), interpolation=cv2.INTER_AREA)
                    from .core import Compositor
                    Compositor.overlay_rgba(frame, sp, px + 2, py + 2)
        return frame


# ---------------------------------------------------------------------------
# EQ-pulse bars (from skull_eq_eyes.py)
# ---------------------------------------------------------------------------

def eq_pulse(
    frame: np.ndarray,
    bar_values: np.ndarray,
    bbox: tuple[int, int, int, int],
    n_bars: int | None = None,
    bar_color: tuple[int, int, int] = (40, 240, 80),
    border: int = 1,
) -> np.ndarray:
    """Draw a graphic-equalizer column of bars inside `bbox = (x, y, w, h)`.

    `bar_values` is a 1-D array of bar magnitudes in [0, 1].
    """
    x, y, w, h = bbox
    n = n_bars or len(bar_values)
    bar_w = max(1, w // n)
    for i in range(n):
        v = float(np.clip(bar_values[i], 0.0, 1.0))
        bh = int(v * h)
        bx = x + i * bar_w + border
        by = y + (h - bh)
        cv2.rectangle(frame, (bx, by), (bx + bar_w - 2 * border, y + h), bar_color, -1)
    return frame


def eq_pulse_in_mask(
    frame: np.ndarray,
    bar_values: np.ndarray,
    mask: np.ndarray,
    bar_color: tuple[int, int, int] = (40, 240, 80),
) -> np.ndarray:
    """Draw EQ bars confined to the white region of `mask` (H,W uint8)."""
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return frame
    x, y = int(xs.min()), int(ys.min())
    w = int(xs.max() - x + 1)
    h = int(ys.max() - y + 1)
    overlay = frame.copy()
    eq_pulse(overlay, bar_values, (x, y, w, h), bar_color=bar_color)
    m = (mask > 127)[:, :, None]
    return np.where(m, overlay, frame)


# ---------------------------------------------------------------------------
# Platformer overlay (from skull_platformer.py)
# ---------------------------------------------------------------------------

def platformer_background(
    width: int,
    height: int,
    ground_y: int = 1520,
    sky_top: tuple[int, int, int] = (70, 130, 210),
    sky_bottom: tuple[int, int, int] = (130, 195, 245),
    grass: tuple[int, int, int] = (90, 180, 60),
    dirt: tuple[int, int, int] = (160, 110, 60),
) -> np.ndarray:
    """Render a Mario-style sky/grass/dirt background. Returns RGB frame."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # sky gradient
    for y in range(ground_y):
        t = y / max(ground_y - 1, 1)
        col = [int((1 - t) * a + t * b) for a, b in zip(sky_top, sky_bottom)]
        frame[y, :] = col
    # grass
    grass_h = 36
    frame[ground_y:ground_y + grass_h, :] = grass
    # dirt
    frame[ground_y + grass_h:, :] = dirt
    return frame


def platformer_overlay(
    frame: np.ndarray,
    sprite_rgba: np.ndarray,
    x: int,
    y: int,
    size: int = 230,
) -> np.ndarray:
    """Composite a player sprite (skull) at (x, y) onto the platformer frame."""
    sp = cv2.resize(sprite_rgba, (size, size), interpolation=cv2.INTER_AREA)
    from .core import Compositor
    return Compositor.overlay_rgba(frame, sp, x, y)


# ---------------------------------------------------------------------------
# Invader swarm (from skull_invaders.py)
# ---------------------------------------------------------------------------

@dataclass
class InvaderSwarm:
    rows: int = 3
    cols: int = 6
    spacing: tuple[int, int] = (140, 150)
    origin_xy: tuple[int, int] = (180, 420)
    palette: tuple = ((250, 130, 90), (160, 240, 90), (220, 100, 230))
    march_amp_x: float = 60.0
    march_period: float = 4.0
    descent_per_sec: float = 14.0
    # state
    alive: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.alive = np.ones((self.rows, self.cols), dtype=bool)

    def kill(self, row: int, col: int) -> None:
        if 0 <= row < self.rows and 0 <= col < self.cols:
            self.alive[row, col] = False

    def render(self, frame: np.ndarray, t: float) -> np.ndarray:
        ox, oy = self.origin_xy
        sx, sy = self.spacing
        dx = self.march_amp_x * float(np.sin(2 * np.pi * t / self.march_period))
        dy = self.descent_per_sec * t
        for r in range(self.rows):
            for c in range(self.cols):
                if not self.alive[r, c]:
                    continue
                cx = ox + c * sx + int(dx)
                cy = oy + r * sy + int(dy)
                col = self.palette[r % len(self.palette)]
                cv2.rectangle(frame, (cx - 40, cy - 30), (cx + 40, cy + 30), col, -1)
                cv2.rectangle(frame, (cx - 50, cy - 15), (cx - 30, cy + 5), col, -1)
                cv2.rectangle(frame, (cx + 30, cy - 15), (cx + 50, cy + 5), col, -1)
        return frame


# ---------------------------------------------------------------------------
# Pile animation (from skull_pile.py) — simplified 2D rigid disc simulator
# ---------------------------------------------------------------------------

@dataclass
class PileAnimation:
    width: int
    height: int
    radius: float = 45.0
    gravity: float = 2400.0
    restitution: float = 0.22
    friction: float = 0.7
    floor_y: int | None = None
    skulls: list = field(default_factory=list)   # (x, y, vx, vy, angle, omega)

    def spawn(self, n: int, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng()
        for _ in range(n):
            x = float(rng.uniform(self.radius, self.width - self.radius))
            y = -self.radius
            vx = float(rng.uniform(-50, 50))
            vy = float(rng.uniform(0, 50))
            self.skulls.append([x, y, vx, vy, float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(-2, 2))])

    def step(self, dt: float, substeps: int = 5) -> None:
        floor = self.floor_y if self.floor_y is not None else self.height - 25
        h = dt / substeps
        for _ in range(substeps):
            for s in self.skulls:
                s[3] += self.gravity * h
                s[0] += s[2] * h
                s[1] += s[3] * h
                s[4] += s[5] * h
                # floor
                if s[1] + self.radius > floor:
                    s[1] = floor - self.radius
                    s[3] = -s[3] * self.restitution
                    s[2] *= 1.0 - self.friction * 0.1
                    s[5] *= 0.96
                # walls
                if s[0] - self.radius < 0:
                    s[0] = self.radius
                    s[2] = -s[2] * 0.3
                if s[0] + self.radius > self.width:
                    s[0] = self.width - self.radius
                    s[2] = -s[2] * 0.3
            # pairwise (O(n^2) — fine for n < 200)
            n = len(self.skulls)
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = self.skulls[i], self.skulls[j]
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    d = (dx * dx + dy * dy) ** 0.5
                    if d < 1e-6:
                        continue
                    overlap = 2 * self.radius - d
                    if overlap > 0:
                        nx, ny = dx / d, dy / d
                        a[0] -= nx * overlap * 0.5
                        a[1] -= ny * overlap * 0.5
                        b[0] += nx * overlap * 0.5
                        b[1] += ny * overlap * 0.5
                        rvx = b[2] - a[2]
                        rvy = b[3] - a[3]
                        vn = rvx * nx + rvy * ny
                        if vn < 0:
                            impulse = -(1 + self.restitution) * vn / 2
                            a[2] -= impulse * nx
                            a[3] -= impulse * ny
                            b[2] += impulse * nx
                            b[3] += impulse * ny

    def render(self, frame: np.ndarray, sprite_rgba: np.ndarray) -> np.ndarray:
        from .core import Compositor
        d = int(self.radius * 2)
        for x, y, *_rest, angle, _omega in (s[:6] for s in self.skulls):
            # rotate sprite once per angle bucket — cheap
            sp = cv2.resize(sprite_rgba, (d, d), interpolation=cv2.INTER_AREA)
            M = cv2.getRotationMatrix2D((d / 2, d / 2), float(np.degrees(angle)), 1.0)
            rot = cv2.warpAffine(sp, M, (d, d), flags=cv2.INTER_AREA, borderValue=(0, 0, 0, 0))
            Compositor.overlay_rgba(frame, rot, int(x) - d // 2, int(y) - d // 2)
        return frame


# ---------------------------------------------------------------------------
# Pong (from pong_skull.py) — vertical pong, skull is the ball
# ---------------------------------------------------------------------------

@dataclass
class Pong:
    width: int = 1080
    height: int = 1920
    paddle_w: int = 220
    paddle_h: int = 24
    ball_r: int = 60
    paddle_top_y: int = 280
    paddle_bot_y: int = 1620
    score_top: int = 0
    score_bot: int = 0
    ball_x: float = 540.0
    ball_y: float = 960.0
    ball_vx: float = 0.0
    ball_vy: float = 0.0
    paddle_top_x: float = 430.0
    paddle_bot_x: float = 430.0
    fg: tuple[int, int, int] = (240, 240, 240)

    def reset(self, vx: float = 280.0, vy: float = 560.0) -> None:
        self.ball_x = self.width / 2
        self.ball_y = self.height / 2
        self.ball_vx = vx
        self.ball_vy = vy

    def step(self, dt: float, ai_speed: float = 480.0) -> str | None:
        """Advance one frame. Returns 'top_score', 'bot_score' or None."""
        self.ball_x += self.ball_vx * dt
        self.ball_y += self.ball_vy * dt
        # walls
        if self.ball_x < self.ball_r:
            self.ball_x = self.ball_r
            self.ball_vx = -self.ball_vx
        if self.ball_x > self.width - self.ball_r:
            self.ball_x = self.width - self.ball_r
            self.ball_vx = -self.ball_vx
        # paddle collisions
        if (self.ball_y - self.ball_r < self.paddle_top_y + self.paddle_h
                and self.paddle_top_x <= self.ball_x <= self.paddle_top_x + self.paddle_w
                and self.ball_vy < 0):
            self.ball_vy = -self.ball_vy
        if (self.ball_y + self.ball_r > self.paddle_bot_y
                and self.paddle_bot_x <= self.ball_x <= self.paddle_bot_x + self.paddle_w
                and self.ball_vy > 0):
            self.ball_vy = -self.ball_vy
        # AI paddles track the ball
        for which in ("top", "bot"):
            target = self.ball_x - self.paddle_w / 2
            cur = self.paddle_top_x if which == "top" else self.paddle_bot_x
            d = max(-ai_speed * dt, min(ai_speed * dt, target - cur))
            if which == "top":
                self.paddle_top_x = max(0, min(self.width - self.paddle_w, cur + d))
            else:
                self.paddle_bot_x = max(0, min(self.width - self.paddle_w, cur + d))
        # scoring
        if self.ball_y < -self.ball_r * 2:
            self.score_bot += 1
            self.reset(vx=self.ball_vx, vy=abs(self.ball_vy))
            return "bot_score"
        if self.ball_y > self.height + self.ball_r * 2:
            self.score_top += 1
            self.reset(vx=self.ball_vx, vy=-abs(self.ball_vy))
            return "top_score"
        return None

    def render(self, frame: np.ndarray, sprite_rgba: np.ndarray | None = None) -> np.ndarray:
        # center line
        cv2.line(frame, (0, self.height // 2), (self.width, self.height // 2), (60, 60, 60), 2)
        # paddles
        cv2.rectangle(frame, (int(self.paddle_top_x), self.paddle_top_y),
                      (int(self.paddle_top_x) + self.paddle_w, self.paddle_top_y + self.paddle_h),
                      self.fg, -1)
        cv2.rectangle(frame, (int(self.paddle_bot_x), self.paddle_bot_y),
                      (int(self.paddle_bot_x) + self.paddle_w, self.paddle_bot_y + self.paddle_h),
                      self.fg, -1)
        # ball
        if sprite_rgba is not None:
            from .core import Compositor
            d = self.ball_r * 2
            sp = cv2.resize(sprite_rgba, (d, d), interpolation=cv2.INTER_AREA)
            Compositor.overlay_rgba(frame, sp, int(self.ball_x - self.ball_r), int(self.ball_y - self.ball_r))
        else:
            cv2.circle(frame, (int(self.ball_x), int(self.ball_y)), self.ball_r, self.fg, -1)
        # scores
        cv2.putText(frame, str(self.score_top), (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 3.0, self.fg, 4, cv2.LINE_AA)
        cv2.putText(frame, str(self.score_bot), (60, self.height - 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, self.fg, 4, cv2.LINE_AA)
        return frame
