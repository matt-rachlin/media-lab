"""Core video primitives: writer, frame source, compositor.

All public functions operate on RGB uint8 numpy arrays (H, W, 3).
Video encoding goes through ffmpeg (system binary or imageio-ffmpeg).
"""
from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np


def _find_ffmpeg() -> str:
    """Return path to ffmpeg binary. Prefer system, fall back to imageio-ffmpeg."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as e:
        raise RuntimeError("ffmpeg not found (install ffmpeg or imageio-ffmpeg)") from e


def smoothstep(t: float | np.ndarray) -> float | np.ndarray:
    """Classic Hermite smoothstep, clamped to [0, 1]."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


class VideoBuilder:
    """Wraps an ffmpeg writer. Accepts RGB uint8 frames, writes mp4 (libx264 yuv420p).

    Typical use:
        vb = VideoBuilder(1080, 1920, fps=30)
        for frame in source: vb.add_frame(frame)
        vb.finalize("out.mp4")
    """

    def __init__(
        self,
        width: int,
        height: int,
        fps: int = 30,
        codec: str = "libx264",
        crf: int = 18,
        preset: str = "medium",
        audio_path: Path | str | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.codec = codec
        self.crf = crf
        self.preset = preset
        self.audio_path = Path(audio_path) if audio_path else None
        self._proc: subprocess.Popen | None = None
        self._output: Path | None = None
        self._n_frames = 0

    def _start(self, output: Path) -> None:
        ffmpeg = _find_ffmpeg()
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}",
            "-r", str(self.fps),
            "-i", "-",
        ]
        if self.audio_path and self.audio_path.exists():
            cmd += ["-i", str(self.audio_path), "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += [
            "-c:v", self.codec,
            "-pix_fmt", "yuv420p",
            "-preset", self.preset,
            "-crf", str(self.crf),
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-colorspace", "bt709",
            "-color_range", "tv",
            "-movflags", "+faststart",
            str(output),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._output = output

    def add_frame(self, img: np.ndarray) -> None:
        """Append one RGB uint8 frame. Lazy-starts ffmpeg on first call.

        For lazy-start to work, set self._pending_output before calling.
        Prefer using context manager or finalize() pattern."""
        if self._proc is None:
            if self._output is None:
                raise RuntimeError("call open(path) or use as context manager first")
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if img.shape[:2] != (self.height, self.width):
            img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
        assert self._proc and self._proc.stdin
        self._proc.stdin.write(np.ascontiguousarray(img).tobytes())
        self._n_frames += 1

    def open(self, output: Path | str) -> VideoBuilder:
        self._start(Path(output))
        return self

    def finalize(self, output: Path | str | None = None) -> Path:
        """Close stdin, wait for ffmpeg. If `output` given and not yet open, opens first."""
        if self._proc is None:
            if output is None:
                raise RuntimeError("nothing written and no output path")
            self._start(Path(output))
        assert self._proc and self._proc.stdin
        self._proc.stdin.close()
        rc = self._proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited {rc}")
        assert self._output
        return self._output

    def __enter__(self) -> VideoBuilder:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            self._proc.wait()


class FrameSource:
    """Iterator yielding RGB uint8 frames at a target FPS.

    Built from one of: image list, image directory, video file, generator function.
    """

    def __init__(
        self,
        frames: Iterable[np.ndarray] | None = None,
        fps: int = 30,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        self._frames = frames
        self.fps = fps
        self.width = width
        self.height = height

    @classmethod
    def from_images(cls, paths: list[Path | str], fps: int = 30) -> FrameSource:
        def gen() -> Iterator[np.ndarray]:
            for p in paths:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(p)
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return cls(gen(), fps=fps)

    @classmethod
    def from_dir(cls, directory: Path | str, glob: str = "*.png", fps: int = 30) -> FrameSource:
        paths = sorted(Path(directory).glob(glob))
        return cls.from_images(paths, fps=fps)

    @classmethod
    def from_video(cls, path: Path | str, fps: int | None = None) -> FrameSource:
        cap = cv2.VideoCapture(str(path))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        out_fps = int(fps or round(src_fps))

        def gen() -> Iterator[np.ndarray]:
            try:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            finally:
                cap.release()
        return cls(gen(), fps=out_fps)

    @classmethod
    def from_callable(cls, fn: Callable[[int], np.ndarray], n_frames: int, fps: int = 30) -> FrameSource:
        def gen() -> Iterator[np.ndarray]:
            for i in range(n_frames):
                yield fn(i)
        return cls(gen(), fps=fps)

    def __iter__(self) -> Iterator[np.ndarray]:
        if self._frames is None:
            raise RuntimeError("FrameSource has no frames")
        yield from self._frames


class Compositor:
    """Stateless overlay / blend / wipe primitives. RGB uint8 throughout."""

    @staticmethod
    def dissolve(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
        """Linear blend: u=0 -> a, u=1 -> b."""
        u = float(np.clip(u, 0.0, 1.0))
        if u <= 0.0:
            return a
        if u >= 1.0:
            return b
        return cv2.addWeighted(a, 1.0 - u, b, u, 0.0)

    @staticmethod
    def fade(img: np.ndarray, alpha: float) -> np.ndarray:
        """Multiply RGB by alpha (fade to/from black)."""
        alpha = float(np.clip(alpha, 0.0, 1.0))
        return (img.astype(np.float32) * alpha).astype(np.uint8)

    @staticmethod
    def overlay_rgba(canvas: np.ndarray, layer_rgba: np.ndarray, x: int, y: int,
                     global_alpha: float = 1.0) -> np.ndarray:
        """Alpha-composite an RGBA layer onto an RGB canvas at (x, y)."""
        if global_alpha <= 0.0:
            return canvas
        H, W = canvas.shape[:2]
        h, w = layer_rgba.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        if x2 <= x1 or y2 <= y1:
            return canvas
        sx0, sy0 = x1 - x, y1 - y
        sx1, sy1 = sx0 + (x2 - x1), sy0 + (y2 - y1)
        region = canvas[y1:y2, x1:x2].astype(np.float32)
        src = layer_rgba[sy0:sy1, sx0:sx1]
        if src.shape[2] == 4:
            rgb = src[:, :, :3].astype(np.float32)
            a = (src[:, :, 3:4].astype(np.float32) / 255.0) * global_alpha
        else:
            rgb = src.astype(np.float32)
            a = np.full((src.shape[0], src.shape[1], 1), global_alpha, dtype=np.float32)
        blended = region * (1.0 - a) + rgb * a
        canvas[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        return canvas

    @staticmethod
    def center_paste(canvas: np.ndarray, layer: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        """Center `layer` (RGB or RGBA) onto `canvas` with global alpha."""
        H, W = canvas.shape[:2]
        h, w = layer.shape[:2]
        x = (W - w) // 2
        y = (H - h) // 2
        if layer.ndim == 3 and layer.shape[2] == 3:
            rgba = np.dstack([layer, np.full(layer.shape[:2], 255, dtype=np.uint8)])
        else:
            rgba = layer
        return Compositor.overlay_rgba(canvas, rgba, x, y, alpha)

    @staticmethod
    def horizontal_wipe(a: np.ndarray, b: np.ndarray, u: float, feather: int = 24) -> np.ndarray:
        """Wipe from left (a) to right (b). u in [0,1] is the wipe position."""
        u = float(np.clip(u, 0.0, 1.0))
        H, W = a.shape[:2]
        edge = int(u * (W + feather)) - feather // 2
        xs = np.arange(W, dtype=np.float32)
        m = np.clip((xs - edge) / max(feather, 1), 0.0, 1.0)  # 0 = b, 1 = a
        m = m[None, :, None]
        out = b.astype(np.float32) * (1.0 - m) + a.astype(np.float32) * m
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def mask_blend(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Per-pixel blend: where mask=1 use b, where mask=0 use a. Mask is float [0,1] (H,W) or (H,W,1)."""
        if mask.ndim == 2:
            m = mask[:, :, None]
        else:
            m = mask
        out = a.astype(np.float32) * (1.0 - m) + b.astype(np.float32) * m
        return np.clip(out, 0, 255).astype(np.uint8)


def load_rgb(path: Path | str) -> np.ndarray:
    """Load image as RGB uint8. Uses PIL via cv2 (handles png/jpg/tif)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_rgba(path: Path | str) -> np.ndarray:
    """Load image as RGBA uint8 (4-ch). Adds opaque alpha if source has none."""
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(path)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGRA)
    if arr.shape[2] == 3:
        arr = np.dstack([arr, np.full(arr.shape[:2], 255, dtype=np.uint8)])
    # BGRA -> RGBA
    return np.dstack([arr[:, :, 2], arr[:, :, 1], arr[:, :, 0], arr[:, :, 3]])


def fit_to_width(img: np.ndarray, width: int, interp: int = cv2.INTER_AREA) -> np.ndarray:
    h, w = img.shape[:2]
    new_h = int(round(h * width / w))
    return cv2.resize(img, (width, new_h), interpolation=interp)


def fit_to_height(img: np.ndarray, height: int, interp: int = cv2.INTER_AREA) -> np.ndarray:
    h, w = img.shape[:2]
    new_w = int(round(w * height / h))
    return cv2.resize(img, (new_w, height), interpolation=interp)
