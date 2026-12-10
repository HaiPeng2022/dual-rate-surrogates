from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from bundle_loader import load_final21_bundle


def predict_group(
    bundle_root: Path,
    chronological_rows: Sequence[Mapping[str, Any]],
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """Single formal group-inference entry point for the frozen bundle."""
    loaded = load_final21_bundle(bundle_root, device=device)
    return loaded.predict_group(chronological_rows)


__all__ = ["predict_group"]
