#!/usr/bin/env python3
"""Read/write helpers for TIF, PNG, JPG.

Conventions:
  - tifffile reads/writes RGB; OpenCV uses BGR. read_tif() returns BGR.
  - write_outputs() implements the canonical BR<stage>_<descriptor> set:
      <stem>.tif         RGB lossless (tifffile, zlib)
      <stem>.png         RGBA with alpha from silhouette
      <stem>_hq.jpg      full-resolution Q95
      <stem>.jpg         1200px preview Q92
  - write_image_tagged() / write_{png,jpg,tif}_with_icc embed an ICC profile
    per docs/color_policy.md. PIL is a soft optional import; if PIL is
    missing PNG/JPG fall back to untagged writers with a logging warning.
"""
from __future__ import annotations

import logging
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import tifffile

try:
    from PIL import Image as _PILImage  # type: ignore
    _HAVE_PIL = True
except Exception:  # pragma: no cover - import guard
    _PILImage = None
    _HAVE_PIL = False

_log = logging.getLogger(__name__)

# TIFF tag number for ICCProfile (per TIFF/EP and ICC.1:2010).
TIFF_TAG_ICCPROFILE = 34675


def read_tif(path: str | Path) -> np.ndarray:
    """Read TIF as BGR uint8."""
    arr = tifffile.imread(str(path))
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 4:
        # drop alpha for BGR return
        rgb = arr[..., :3]
    else:
        rgb = arr
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def write_tif(path: str | Path, bgr_u8: np.ndarray) -> None:
    """Write BGR uint8 array as RGB TIF (zlib-compressed)."""
    rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
    tifffile.imwrite(str(path), rgb, photometric="rgb", compression="zlib")


def read_image(path: str | Path) -> np.ndarray:
    """Read TIF/PNG/JPG as BGR uint8. Auto-dispatches on extension."""
    p = Path(path)
    if p.suffix.lower() in (".tif", ".tiff"):
        return read_tif(p)
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {p}")
    return img


def read_mask(path: str | Path, thresh: int = 127) -> np.ndarray:
    """Read mask as bool array. thresh in [0, 255]."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"cannot read mask: {path}")
    return m > thresh


def write_png_rgba(path: str | Path, rgba_u8: np.ndarray) -> None:
    """Manual PNG writer for RGBA (avoids OpenCV alpha quirks)."""
    h, w = rgba_u8.shape[:2]
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    be = np.ascontiguousarray(rgba_u8, dtype="u1").tobytes()
    bpr = w * 4
    filtered = bytearray()
    for y in range(h):
        filtered.append(0)
        filtered.extend(be[y * bpr : (y + 1) * bpr])
    idat = zlib.compress(bytes(filtered), 6)

    def _ck(t, d):
        crc = zlib.crc32(t + d)
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", crc)

    with open(path, "wb") as f:
        f.write(sig)
        f.write(_ck(b"IHDR", ihdr))
        f.write(_ck(b"IDAT", idat))
        f.write(_ck(b"IEND", b""))


def write_outputs(
    out_dir: str | Path,
    stage: int,
    descriptor: str,
    bgr_u8: np.ndarray,
    silhouette_u8: np.ndarray | None = None,
    preview_width: int = 1200,
) -> dict[str, Path]:
    """Write the canonical BR<stage>_<descriptor>.{tif,png,_hq.jpg,.jpg} set.

    Returns a dict mapping format -> path.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"BR{stage}_{descriptor}"
    paths: dict[str, Path] = {}

    tif_p = out / f"{stem}.tif"
    write_tif(tif_p, bgr_u8)
    paths["tif"] = tif_p

    H, W = bgr_u8.shape[:2]
    if silhouette_u8 is not None:
        alpha = cv2.GaussianBlur(silhouette_u8.astype(np.float32), (0, 0), sigmaX=1.5)
        alpha = np.clip(alpha, 0, 255).astype(np.uint8)
    else:
        alpha = np.full((H, W), 255, dtype=np.uint8)
    rgba = np.dstack([cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB), alpha])
    png_p = out / f"{stem}.png"
    write_png_rgba(png_p, rgba)
    paths["png"] = png_p

    hq_p = out / f"{stem}_hq.jpg"
    cv2.imwrite(str(hq_p), bgr_u8, [cv2.IMWRITE_JPEG_QUALITY, 95])
    paths["hq_jpg"] = hq_p

    prev_p = out / f"{stem}.jpg"
    pw = preview_width
    ph = int(H * pw / W)
    prev = cv2.resize(bgr_u8, (pw, ph), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(prev_p), prev, [cv2.IMWRITE_JPEG_QUALITY, 92])
    paths["preview_jpg"] = prev_p

    return paths


def iter_image_files(directory: str | Path) -> list[Path]:
    """Return sorted list of image files in directory (TIF/PNG/JPG/JPEG)."""
    d = Path(directory)
    exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    return sorted(p for p in d.iterdir() if p.suffix.lower() in exts and p.is_file())


# ---------------------------------------------------------------------------
# ICC-tagged writers (see docs/color_policy.md)
# ---------------------------------------------------------------------------


def _load_icc_bytes(profile_path: str | Path) -> bytes:
    """Read ICC profile bytes from disk. Raises FileNotFoundError if missing."""
    p = Path(profile_path)
    if not p.exists():
        raise FileNotFoundError(f"ICC profile not found: {p}")
    data = p.read_bytes()
    if len(data) < 128:
        raise ValueError(
            f"ICC profile too small to be valid ({len(data)} bytes): {p}"
        )
    return data


def write_png_with_icc(
    path: str | Path,
    image: np.ndarray,
    profile_path: str | Path,
) -> None:
    """Write a PNG (RGB or RGBA, uint8) with an embedded ICC profile.

    The image is interpreted as RGB(A). Falls back to a plain (untagged) PNG
    writer if PIL is unavailable.
    """
    if image.dtype != np.uint8:
        raise ValueError(f"write_png_with_icc expects uint8, got {image.dtype}")
    if image.ndim == 2:
        mode = "L"
    elif image.shape[2] == 3:
        mode = "RGB"
    elif image.shape[2] == 4:
        mode = "RGBA"
    else:
        raise ValueError(f"unsupported PNG channel count: {image.shape}")

    icc = _load_icc_bytes(profile_path)
    if not _HAVE_PIL:
        _log.warning("PIL unavailable; writing untagged PNG to %s", path)
        if mode == "RGBA":
            write_png_rgba(path, image)
        else:
            cv2.imwrite(
                str(path),
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if mode == "RGB" else image,
            )
        return

    img = _PILImage.fromarray(image, mode=mode)
    img.save(str(path), format="PNG", icc_profile=icc, optimize=False)


def write_jpg_with_icc(
    path: str | Path,
    image: np.ndarray,
    profile_path: str | Path,
    quality: int = 95,
) -> None:
    """Write a JPEG (RGB, uint8) with an embedded ICC APP2 profile.

    Falls back to a plain JPEG writer if PIL is unavailable.
    """
    if image.dtype != np.uint8:
        raise ValueError(f"write_jpg_with_icc expects uint8, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"write_jpg_with_icc expects RGB (H,W,3); got {image.shape}"
        )

    icc = _load_icc_bytes(profile_path)
    if not _HAVE_PIL:
        _log.warning("PIL unavailable; writing untagged JPG to %s", path)
        cv2.imwrite(
            str(path),
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
        )
        return

    img = _PILImage.fromarray(image, mode="RGB")
    img.save(
        str(path),
        format="JPEG",
        quality=int(quality),
        icc_profile=icc,
        subsampling=0 if quality >= 95 else 2,
    )


def write_tif_with_icc(
    path: str | Path,
    image: np.ndarray,
    profile_path: str | Path,
) -> None:
    """Write a TIFF (RGB, uint8) with an embedded ICC profile (tag 34675)."""
    if image.dtype != np.uint8:
        raise ValueError(f"write_tif_with_icc expects uint8, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"write_tif_with_icc expects RGB (H,W,3); got {image.shape}"
        )

    icc = _load_icc_bytes(profile_path)
    # tifffile passes through extra tags via `extratags`. Tag 34675 is
    # UNDEFINED (type 7), one element per byte.
    extratags = [(TIFF_TAG_ICCPROFILE, 7, len(icc), icc, True)]
    tifffile.imwrite(
        str(path),
        image,
        photometric="rgb",
        compression="zlib",
        extratags=extratags,
    )


def write_image_tagged(
    path: str | Path,
    image: np.ndarray,
    profile_path: str | Path,
    quality: int = 95,
) -> None:
    """Dispatcher: write an image with an embedded ICC profile.

    Picks the appropriate format from the file extension. The image must be
    uint8 in RGB or RGBA layout (NOT BGR). PNG accepts RGB or RGBA; JPG/TIF
    accept RGB only.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".png":
        write_png_with_icc(path, image, profile_path)
    elif suffix in (".jpg", ".jpeg"):
        write_jpg_with_icc(path, image, profile_path, quality=quality)
    elif suffix in (".tif", ".tiff"):
        write_tif_with_icc(path, image, profile_path)
    else:
        raise ValueError(f"unsupported extension for tagged write: {suffix}")
