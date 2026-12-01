#!/usr/bin/env python3
"""Per-frame metadata sidecar (K2.9).

Each frame at `pieces/<piece>/<set>/raw/<frame>.<ext>` has a JSON sidecar
at `pieces/<piece>/<set>/raw/<frame>.json` describing capture-time and
inspection-time attributes (lighting, polarization, focus, calibration
presence, computed scores, pipeline roles).

The schema is the source of truth for Stage 1 inspection routing
(`docs/per_image_roles.md`) and capture-side metadata
(`docs/capture_guide.md` Section 1.6).

CLI:
    python frame_metadata.py show <frame>
    python frame_metadata.py init <frame>
    python frame_metadata.py set  <frame> --field <name> --value <json>
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

LIGHTING_MODES = ("dark_bg", "mid_bg", "colored_light", "uv", "white_bg")
SPECTRAL_MODES = ("visible", "uv_365", "uv_395", "gel_color")
POLARIZATIONS = ("none", "cross", "parallel")
FOCUS_MODES = ("single", "bracketed")
ROLES = (
    "alignment_pool",
    "fusion_sharp",
    "fusion_opal",
    "fusion_align",
    "photometric",
    "uv_layer",
    "reference_only",
    "chrome_ball",
    "colorchecker",
    "lightbox",
    "calibration",
)


@dataclass
class FrameMetadata:
    """Per-frame sidecar schema. Persisted as `<frame>.json` next to the frame."""

    piece: str = ""
    image_set: str = ""
    frame_id: str = ""
    capture_time: str | None = None
    exif: dict[str, Any] = field(default_factory=dict)
    lighting_mode: str = "dark_bg"
    spectral_mode: str = "visible"
    polarization: str = "none"
    focus_mode: str = "single"
    focus_distance_mm: float | None = None
    light_direction: dict[str, float] | None = None
    chrome_ball_present: bool = False
    colorchecker_present: bool = False
    lightbox_frame: bool = False
    classification_bucket: str = ""
    roles: list[str] = field(default_factory=list)
    tenengrad_sharpness: float | None = None
    chroma_p95: float | None = None
    notes: str = ""
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if self.lighting_mode not in LIGHTING_MODES:
            raise ValueError(f"lighting_mode={self.lighting_mode!r} not in {LIGHTING_MODES}")
        if self.spectral_mode not in SPECTRAL_MODES:
            raise ValueError(f"spectral_mode={self.spectral_mode!r} not in {SPECTRAL_MODES}")
        if self.polarization not in POLARIZATIONS:
            raise ValueError(f"polarization={self.polarization!r} not in {POLARIZATIONS}")
        if self.focus_mode not in FOCUS_MODES:
            raise ValueError(f"focus_mode={self.focus_mode!r} not in {FOCUS_MODES}")
        unknown = [r for r in self.roles if r not in ROLES]
        if unknown:
            raise ValueError(f"unknown roles: {unknown} (allowed: {ROLES})")
        if self.light_direction is not None:
            for key in ("azimuth_deg", "elevation_deg"):
                if key not in self.light_direction:
                    raise ValueError(f"light_direction missing key: {key}")


def sidecar_path(frame_path: str | Path) -> Path:
    """Return the `<frame>.json` path for a given frame image path."""
    p = Path(frame_path)
    return p.with_suffix(p.suffix + ".json") if p.suffix == "" else p.with_suffix(".json")


def to_json(metadata: FrameMetadata) -> str:
    return json.dumps(asdict(metadata), indent=2, sort_keys=False)


def from_json(s: str) -> FrameMetadata:
    data = json.loads(s)
    data.pop("schema_version", None)
    return FrameMetadata(**data, schema_version=SCHEMA_VERSION)


def load(frame_path: str | Path) -> FrameMetadata:
    """Read sidecar JSON for the given frame."""
    sp = sidecar_path(frame_path)
    if not sp.exists():
        raise FileNotFoundError(f"sidecar not found: {sp}")
    return from_json(sp.read_text(encoding="utf-8"))


def save(metadata: FrameMetadata, frame_path: str | Path) -> Path:
    """Write sidecar JSON next to the frame. Returns the sidecar path."""
    sp = sidecar_path(frame_path)
    sp.write_text(to_json(metadata), encoding="utf-8")
    return sp


def init_from_exif(frame_path: str | Path) -> FrameMetadata:
    """Bootstrap a metadata record from a frame's EXIF + path.

    Reads EXIF via Pillow when available; falls back to an empty exif dict if
    Pillow is missing or the file is unreadable. The frame's parent directory
    layout is assumed to be `pieces/<piece>/<set>/raw/<frame>` so piece and
    image_set fields can be inferred.
    """
    p = Path(frame_path)
    exif_dict: dict[str, Any] = {}
    capture_time: str | None = None
    try:
        from PIL import ExifTags, Image

        with Image.open(p) as img:
            raw_exif = img.getexif() or {}
            tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in raw_exif.items()}
            for k, v in tag_map.items():
                if isinstance(v, (str, int, float, bool)) or v is None:
                    exif_dict[k] = v
                else:
                    exif_dict[k] = str(v)
            capture_time = exif_dict.get("DateTimeOriginal") or exif_dict.get("DateTime")
    except Exception:
        pass

    piece, image_set = _infer_piece_and_set(p)
    return FrameMetadata(
        piece=piece,
        image_set=image_set,
        frame_id=p.stem,
        capture_time=capture_time,
        exif=exif_dict,
    )


def _infer_piece_and_set(frame_path: Path) -> tuple[str, str]:
    parts = frame_path.resolve().parts
    if "pieces" in parts:
        i = parts.index("pieces")
        piece = parts[i + 1] if i + 1 < len(parts) else ""
        image_set = parts[i + 2] if i + 2 < len(parts) else ""
        return piece, image_set
    return "", ""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cmd_show(args: argparse.Namespace) -> int:
    try:
        md = load(args.frame)
    except FileNotFoundError:
        print(f"no sidecar at {sidecar_path(args.frame)}", file=sys.stderr)
        return 1
    print(to_json(md))
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    if not Path(args.frame).exists():
        print(f"frame not found: {args.frame}", file=sys.stderr)
        return 1
    md = init_from_exif(args.frame)
    sp = save(md, args.frame)
    print(f"wrote {sp}")
    return 0


def _cmd_set(args: argparse.Namespace) -> int:
    sp = sidecar_path(args.frame)
    md = load(args.frame) if sp.exists() else init_from_exif(args.frame)
    try:
        value = json.loads(args.value)
    except json.JSONDecodeError:
        value = args.value
    data = asdict(md)
    if args.field not in data:
        print(f"unknown field: {args.field}", file=sys.stderr)
        return 2
    data[args.field] = value
    data.pop("schema_version", None)
    md = FrameMetadata(**data, schema_version=SCHEMA_VERSION)
    save(md, args.frame)
    print(f"set {args.field}={value!r} in {sp}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="per-frame metadata sidecar")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_show = sub.add_parser("show", help="print sidecar JSON")
    p_show.add_argument("frame", help="path to frame image")
    p_show.set_defaults(func=_cmd_show)

    p_init = sub.add_parser("init", help="initialize sidecar from EXIF")
    p_init.add_argument("frame", help="path to frame image")
    p_init.set_defaults(func=_cmd_init)

    p_set = sub.add_parser(
        "set", help="set a single field (value parsed as JSON, falls back to string)"
    )
    p_set.add_argument("frame", help="path to frame image")
    p_set.add_argument("--field", required=True, help="field name")
    p_set.add_argument("--value", required=True, help="JSON-encoded value (or raw string)")
    p_set.set_defaults(func=_cmd_set)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
