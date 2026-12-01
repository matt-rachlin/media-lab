#!/usr/bin/env python3
"""Stage 02b: BiRefNet refinement chain after RMBG-2.0.

Reads the per-frame RMBG-2.0 hard masks emitted by ``pipelines/02_bgremove.py``
and refines each into a continuous-alpha matte via BiRefNet (matting variant).
This is the implementation dependency for the
``experiments/active/birefnet_vs_rmbg`` experiment — RMBG-alone (Stage 02) vs
RMBG → BiRefNet (Stage 02 → Stage 02b).

CLI:
    python 02b_birefnet_refine.py --set-dir <piece>/<set> [--force] [--stub]

Inputs:
    bgremoved_each/_alpha_only/<frame>.png   RMBG-2.0 hard alpha (uint8).
    raw/<frame>.{jpeg,jpg,tif,tiff,png}      Source RGB (post-rotation applied
                                              from ``manifest.rotation``).

Outputs (one per RMBG mask):
    bgremoved_each/_alpha_birefnet/<frame>.png   Continuous-alpha refined matte.

Model:
    Primary: ``ZhengPeng7/BiRefNet_HR-matting`` (HR variant). If unavailable
    in the local HF cache and offline mode prevents download, falls back to
    ``ZhengPeng7/BiRefNet-matting`` (1024x1024 input) which produces the same
    continuous-alpha output shape. Both are documented in the
    ``birefnet_vs_rmbg`` experiment README.

Stub mode (``--stub``):
    If the BiRefNet model cannot be loaded (no network + no cache) or the
    caller explicitly passes ``--stub``, the inference step is replaced by:
        1. Read RMBG mask.
        2. Soft Gaussian dilate (sigma=1.5) — feather the boundary.
        3. Save as continuous alpha.
    The output shape and dtype contract is identical to the real model so the
    experiment harness can swap implementations later.

Memory:
    Lazy-loads the model on first call. Uses CUDA if available; bf16/fp32 is
    decided by ``torch.cuda.is_available()``. Inputs are resized to 1024x1024
    for inference and the predicted alpha is resized back to source resolution
    with bicubic interpolation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

try:
    from tools.shared.manifest import load_manifest, save_manifest, record_stage
    from tools.shared.logging import open_stage_log
except Exception:  # pragma: no cover - shim path for direct execution
    def load_manifest(set_dir):
        return json.loads((Path(set_dir) / "manifest.json").read_text())

    def save_manifest(set_dir, m):
        (Path(set_dir) / "manifest.json").write_text(
            json.dumps(m, indent=2, default=str)
        )

    def record_stage(m, s, outputs, notes=""):
        m.setdefault("stages", {})[s] = {
            "status": "complete",
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "outputs": [str(o) for o in outputs],
            "notes": notes,
        }

    def open_stage_log(set_dir, stage):
        d = Path(set_dir) / "logs"
        d.mkdir(parents=True, exist_ok=True)
        return open(d / f"{stage}.log", "w")


# HF cache: prefer ~/.cache (where BiRefNet-matting is already cached) over /tmp.
os.environ.setdefault(
    "HF_HOME", os.path.expanduser("~/.cache/huggingface")
)

RAW_EXTS = (".jpeg", ".jpg", ".tif", ".tiff", ".png")

# Primary then fallback HF repo. The HR-matting variant has the same input
# contract; if it isn't cached we drop down to the standard matting model.
_BIREFNET_REPOS = [
    "ZhengPeng7/BiRefNet_HR-matting",
    "ZhengPeng7/BiRefNet-matting",
]


# ---------------------------------------------------------------------------
# Helpers


def _read_raw_rotated(p: Path, rotation: int):
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    if rotation == 180:
        bgr = cv2.rotate(bgr, cv2.ROTATE_180)
    elif rotation == 90:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    elif rotation == 270:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def _stub_refine(rmbg_mask_u8: np.ndarray) -> np.ndarray:
    """Stub-mode replacement for real BiRefNet inference.

    Feathers the RMBG hard mask with a small Gaussian to produce a continuous-
    alpha matte. Same dtype/shape contract as the real inference path so the
    experiment harness can swap implementations.
    """
    soft = cv2.GaussianBlur(rmbg_mask_u8.astype(np.float32), (0, 0), sigmaX=1.5)
    return np.clip(soft, 0, 255).astype(np.uint8)


class _BiRefNetSession:
    """Lazy-load + cache the BiRefNet model + transforms.

    Tries each repo in ``_BIREFNET_REPOS`` in order. The first successful
    ``from_pretrained`` call wins. If all repos fail, ``model`` is left None
    and callers fall back to ``_stub_refine``.
    """

    def __init__(self, log):
        self.log = log
        self.model = None
        self.device = "cpu"
        self.repo_loaded = None
        self.transform = None
        self.input_size = 1024

    def load(self) -> bool:
        if self.model is not None:
            return True
        try:
            import torch  # noqa: F401
            from torchvision import transforms
            from transformers import AutoModelForImageSegmentation
        except Exception as e:
            self.log.write(f"  BiRefNet deps not importable: {e}\n")
            return False

        import torch
        torch.set_float32_matmul_precision("high")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        last_err = None
        for repo in _BIREFNET_REPOS:
            try:
                self.log.write(f"  loading {repo} (device={self.device})\n")
                model = AutoModelForImageSegmentation.from_pretrained(
                    repo, trust_remote_code=True
                )
                model.to(self.device).eval()
                self.model = model
                self.repo_loaded = repo
                break
            except Exception as e:  # network failure, missing weights, etc.
                last_err = e
                self.log.write(f"    {repo}: {type(e).__name__}: {e}\n")
        if self.model is None:
            self.log.write(f"  BiRefNet unavailable: {last_err}\n")
            return False

        self.transform = transforms.Compose([
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        return True

    def refine(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Return uint8 continuous alpha at the same H,W as ``rgb_u8``."""
        import torch
        from PIL import Image
        from torchvision import transforms

        h, w = rgb_u8.shape[:2]
        pil = Image.fromarray(rgb_u8, mode="RGB")
        x = self.transform(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self.model(x)
        if isinstance(pred, (list, tuple)):
            tensor = pred[-1]
        else:
            tensor = pred
        # Some BiRefNet variants return logits, others post-sigmoid. Apply
        # sigmoid defensively; idempotent in [0,1].
        alpha_t = tensor.sigmoid().cpu().squeeze()
        small = transforms.ToPILImage()(alpha_t)
        full = small.resize((w, h), Image.BICUBIC)
        return np.asarray(full, dtype=np.uint8)

    def unload(self) -> None:
        if self.model is None:
            return
        try:
            import torch
            del self.model
            self.model = None
            torch.cuda.empty_cache()
        except Exception:
            self.model = None


def _refine_one(
    raw_bgr: np.ndarray,
    rmbg_mask: np.ndarray,
    session: _BiRefNetSession,
    use_stub: bool,
) -> tuple[np.ndarray, str]:
    """Refine a single frame. Returns (alpha_u8, method).

    ``method`` is one of ``"birefnet"`` or ``"stub"``.
    """
    if use_stub or session.model is None:
        return _stub_refine(rmbg_mask), "stub"
    rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    alpha = session.refine(rgb)
    return alpha, "birefnet"


# ---------------------------------------------------------------------------
# Entry point


def main(set_dir, force: bool = False, stub: bool = False) -> int:
    set_dir = Path(set_dir)
    log = open_stage_log(set_dir, "02b_birefnet_refine")
    try:
        manifest = load_manifest(set_dir)
        stage_rec = manifest.get("stages", {}).get("02b_birefnet_refine")
        if not force and stage_rec and stage_rec.get("status") == "complete":
            log.write("02b_birefnet_refine already complete\n")
            print(
                "02b_birefnet_refine already completed; pass --force to re-run",
                file=sys.stderr,
            )
            return 0

        rotation = int(manifest.get("rotation", 0))
        raw_dir = set_dir / "raw"
        in_alpha = set_dir / "bgremoved_each" / "_alpha_only"
        out_alpha = set_dir / "bgremoved_each" / "_alpha_birefnet"
        out_alpha.mkdir(parents=True, exist_ok=True)
        log.write(f"rotation={rotation} stub={stub}\n")

        if not in_alpha.exists():
            raise FileNotFoundError(
                f"RMBG masks dir missing: {in_alpha}. Run 02_bgremove.py first."
            )
        mask_files = sorted(in_alpha.glob("*.png"))
        if not mask_files:
            raise FileNotFoundError(f"No RMBG masks in {in_alpha}")
        log.write(f"  {len(mask_files)} RMBG masks\n")

        session = _BiRefNetSession(log)
        use_stub = stub or not session.load()
        if use_stub:
            log.write("  using STUB refinement (Gaussian feather sigma=1.5)\n")

        produced = []
        method_counts = {"birefnet": 0, "stub": 0, "skip": 0}
        for i, mp in enumerate(mask_files):
            stem = mp.stem
            out_p = out_alpha / f"{stem}.png"
            if out_p.exists() and not force:
                log.write(f"  [{i+1}/{len(mask_files)}] {stem}: already refined\n")
                produced.append(str(out_p))
                continue
            rmbg_mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if rmbg_mask is None:
                log.write(f"  [{i+1}/{len(mask_files)}] {stem}: unreadable\n")
                method_counts["skip"] += 1
                continue
            raw_bgr = None
            for ext in RAW_EXTS:
                rp = raw_dir / f"{stem}{ext}"
                if rp.exists():
                    raw_bgr = _read_raw_rotated(rp, rotation)
                    break
            if raw_bgr is None and not use_stub:
                log.write(
                    f"  [{i+1}/{len(mask_files)}] {stem}: raw missing, falling back to stub\n"
                )
                alpha, method = _stub_refine(rmbg_mask), "stub"
            else:
                if raw_bgr is None:
                    raw_bgr = cv2.cvtColor(rmbg_mask, cv2.COLOR_GRAY2BGR)
                alpha, method = _refine_one(raw_bgr, rmbg_mask, session, use_stub)
            cv2.imwrite(str(out_p), alpha)
            method_counts[method] = method_counts.get(method, 0) + 1
            produced.append(str(out_p))
            if i % 10 == 0 or i == len(mask_files) - 1:
                log.write(
                    f"  [{i+1}/{len(mask_files)}] {stem}: method={method}\n"
                )

        session.unload()

        notes = (
            f"refined={len(produced)} method_counts={method_counts} "
            f"stub_mode={use_stub} repo={session.repo_loaded}"
        )
        record_stage(
            manifest,
            "02b_birefnet_refine",
            outputs=[str(out_alpha)] + produced[:5],  # cap outputs list
            notes=notes,
        )
        save_manifest(set_dir, manifest)
        print(
            f"OK 02b_birefnet_refine: {len(produced)} refined "
            f"(birefnet={method_counts.get('birefnet', 0)} "
            f"stub={method_counts.get('stub', 0)})"
        )
        return 0
    except Exception as e:
        log.write(f"ERROR {e}\n{traceback.format_exc()}\n")
        print(f"FAIL 02b_birefnet_refine: {e}", file=sys.stderr)
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--stub",
        action="store_true",
        help="Force stub mode (Gaussian feather) instead of BiRefNet inference.",
    )
    args = ap.parse_args()
    sys.exit(main(args.set_dir, force=args.force, stub=args.stub))
