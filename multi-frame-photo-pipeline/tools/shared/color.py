"""Compatibility shim — re-exports from `tools.shared.colorspaces`.

Pipeline scripts (`pipelines/0X_*.py`) import as `from tools.shared.color import ...`.
The canonical module name is `colorspaces`; this shim preserves the shorter
`color` name without duplicating code.
"""
from tools.shared.colorspaces import (  # noqa: F401
    bgr_to_oklab,
    bgr_to_oklch,
    chroma_map,
    linear_to_srgb01,
    oklab_to_bgr,
    oklch_saturation_boost,
    oklch_to_bgr,
    srgb_to_linear01,
)
