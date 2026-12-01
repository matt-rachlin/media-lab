"""Tests for tools/shared/frame_metadata.py."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from tools.shared import frame_metadata as fm


@pytest.mark.fast
def test_roundtrip_defaults(tmp_path: Path) -> None:
    md = fm.FrameMetadata(
        piece="muller-octopus-v1",
        image_set="2026-05-22-shoot-1",
        frame_id="IMG_8780",
    )
    frame = tmp_path / "IMG_8780.jpeg"
    frame.write_bytes(b"\x00")
    fm.save(md, frame)
    loaded = fm.load(frame)
    assert loaded == md


@pytest.mark.fast
def test_roundtrip_via_json() -> None:
    md = fm.FrameMetadata(
        piece="p",
        image_set="s",
        frame_id="f",
        lighting_mode="uv",
        spectral_mode="uv_365",
        polarization="cross",
        focus_mode="bracketed",
        focus_distance_mm=2.4,
        light_direction={"azimuth_deg": 35.2, "elevation_deg": 22.7},
        chrome_ball_present=True,
        colorchecker_present=True,
        roles=["fusion_sharp", "chrome_ball"],
        tenengrad_sharpness=142.7,
        chroma_p95=0.31,
        notes="ok",
    )
    again = fm.from_json(fm.to_json(md))
    assert asdict(again) == asdict(md)


@pytest.mark.fast
def test_validation_rejects_bad_role() -> None:
    with pytest.raises(ValueError, match="unknown roles"):
        fm.FrameMetadata(roles=["not_a_role"])


@pytest.mark.fast
def test_validation_rejects_bad_lighting_mode() -> None:
    with pytest.raises(ValueError, match="lighting_mode"):
        fm.FrameMetadata(lighting_mode="bogus")


@pytest.mark.fast
def test_validation_rejects_bad_light_direction() -> None:
    with pytest.raises(ValueError, match="light_direction"):
        fm.FrameMetadata(light_direction={"azimuth_deg": 0.0})


@pytest.mark.fast
def test_sidecar_path_strips_image_suffix(tmp_path: Path) -> None:
    frame = tmp_path / "IMG_1.jpeg"
    sp = fm.sidecar_path(frame)
    assert sp == tmp_path / "IMG_1.json"


@pytest.mark.fast
def test_init_from_exif_infers_piece_and_set(tmp_path: Path) -> None:
    raw = tmp_path / "pieces" / "muller-x" / "2026-05-22" / "raw"
    raw.mkdir(parents=True)
    frame = raw / "IMG_8780.jpeg"
    frame.write_bytes(b"\x00")
    md = fm.init_from_exif(frame)
    assert md.piece == "muller-x"
    assert md.image_set == "2026-05-22"
    assert md.frame_id == "IMG_8780"


@pytest.mark.fast
def test_load_missing_raises(tmp_path: Path) -> None:
    frame = tmp_path / "missing.jpeg"
    frame.write_bytes(b"\x00")
    with pytest.raises(FileNotFoundError):
        fm.load(frame)


@pytest.mark.fast
def test_cli_init_and_show(tmp_path: Path) -> None:
    frame = tmp_path / "IMG_1.jpeg"
    frame.write_bytes(b"\x00")
    mod_path = Path(fm.__file__)

    r = subprocess.run(
        [sys.executable, str(mod_path), "init", str(frame)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "IMG_1.json").exists()

    r = subprocess.run(
        [sys.executable, str(mod_path), "show", str(frame)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    parsed = json.loads(r.stdout)
    assert parsed["frame_id"] == "IMG_1"


@pytest.mark.fast
def test_cli_set_updates_field(tmp_path: Path) -> None:
    frame = tmp_path / "IMG_1.jpeg"
    frame.write_bytes(b"\x00")
    mod_path = Path(fm.__file__)

    subprocess.run(
        [sys.executable, str(mod_path), "init", str(frame)],
        capture_output=True,
        text=True,
        check=True,
    )
    r = subprocess.run(
        [
            sys.executable,
            str(mod_path),
            "set",
            str(frame),
            "--field",
            "polarization",
            "--value",
            '"cross"',
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    md = fm.load(frame)
    assert md.polarization == "cross"
