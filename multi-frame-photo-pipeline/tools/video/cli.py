"""CLI dispatcher.

Usage:
    python -m mfpp_video.cli dissolve --a A.png --b B.png --out out.mp4
    python -m mfpp_video.cli uv-visible --visible V.tif --uv UV.tif --mask M.png --out reel.mp4
    python -m mfpp_video.cli palette --src image.png --out palette.png [--k 8]
    python -m mfpp_video.cli bg-remove --src image.png --out image_nobg.png

If invoked as `python -m tools.video.cli`, same commands apply.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _cmd_dissolve(args: argparse.Namespace) -> int:
    from .reels import dissolve_reel_from_paths
    out = dissolve_reel_from_paths(args.a, args.b, args.out, fps=args.fps,
                                   width=args.width, height=args.height)
    print(f"wrote {out}")
    return 0


def _cmd_uv_visible(args: argparse.Namespace) -> int:
    from .reels import uv_visible_reel_from_paths
    out = uv_visible_reel_from_paths(
        args.visible, args.uv, args.out, mask_path=args.mask, fps=args.fps,
        width=args.width, height=args.height, duration=args.duration,
    )
    print(f"wrote {out}")
    return 0


def _cmd_palette(args: argparse.Namespace) -> int:
    from .core import load_rgb
    from .palette import save_palette_image
    rgb = load_rgb(args.src)
    out = save_palette_image(rgb, args.out, k=args.k)
    print(f"wrote {out}")
    return 0


def _cmd_bg_remove(args: argparse.Namespace) -> int:
    import cv2

    from .bgremove import remove_bg
    from .core import load_rgb
    rgb = load_rgb(args.src)
    rgba = remove_bg(rgb, lowvram=args.lowvram)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    cv2.imwrite(str(args.out), bgra)
    print(f"wrote {args.out}")
    return 0


def _cmd_pan_zoom(args: argparse.Namespace) -> int:
    from .core import load_rgb
    from .reels import pan_zoom_reel
    rgb = load_rgb(args.src)
    h, w = rgb.shape[:2]
    # Default Ken Burns: zoom from center 50% out to full frame
    cx, cy = w / 2, h / 2
    waypoints = [
        (cx, cy, w * 0.4, 0.0),
        (cx, cy, w * 1.0, args.duration),
    ]
    out = pan_zoom_reel(rgb, args.out, waypoints, fps=args.fps,
                        width=args.width, height=args.height)
    print(f"wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mfpp_video")
    sub = p.add_subparsers(dest="cmd", required=True)

    pd = sub.add_parser("dissolve", help="A/B dissolve reel")
    pd.add_argument("--a", type=Path, required=True)
    pd.add_argument("--b", type=Path, required=True)
    pd.add_argument("--out", type=Path, required=True)
    pd.add_argument("--fps", type=int, default=30)
    pd.add_argument("--width", type=int, default=1080)
    pd.add_argument("--height", type=int, default=1920)
    pd.set_defaults(func=_cmd_dissolve)

    pu = sub.add_parser("uv-visible", help="UV / visible flicker reel")
    pu.add_argument("--visible", type=Path, required=True)
    pu.add_argument("--uv", type=Path, required=True)
    pu.add_argument("--mask", type=Path, default=None)
    pu.add_argument("--out", type=Path, required=True)
    pu.add_argument("--fps", type=int, default=30)
    pu.add_argument("--width", type=int, default=1080)
    pu.add_argument("--height", type=int, default=1920)
    pu.add_argument("--duration", type=float, default=6.0)
    pu.set_defaults(func=_cmd_uv_visible)

    pp = sub.add_parser("palette", help="extract dominant colours")
    pp.add_argument("--src", type=Path, required=True)
    pp.add_argument("--out", type=Path, required=True)
    pp.add_argument("--k", type=int, default=8)
    pp.set_defaults(func=_cmd_palette)

    pb = sub.add_parser("bg-remove", help="RMBG-2.0 background removal")
    pb.add_argument("--src", type=Path, required=True)
    pb.add_argument("--out", type=Path, required=True)
    pb.add_argument("--lowvram", action="store_true")
    pb.set_defaults(func=_cmd_bg_remove)

    pz = sub.add_parser("pan-zoom", help="Ken Burns pan/zoom over a still")
    pz.add_argument("--src", type=Path, required=True)
    pz.add_argument("--out", type=Path, required=True)
    pz.add_argument("--duration", type=float, default=8.0)
    pz.add_argument("--fps", type=int, default=30)
    pz.add_argument("--width", type=int, default=1080)
    pz.add_argument("--height", type=int, default=1920)
    pz.set_defaults(func=_cmd_pan_zoom)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
