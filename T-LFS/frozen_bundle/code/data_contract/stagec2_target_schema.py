"""Single authoritative Stage C2 target-key schema.

Every training, validation and integrated-evaluation boundary must expose the
same nine tensors.  The three native phase masks are explicit; reconstructing
or silently dropping them at a downstream loss/evaluator boundary is
forbidden.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


STAGEC2_TARGET_SCHEMA_VERSION = (
    "V60_STAGEC2_TARGET_SCHEMA_V2_NATIVE_PHASE_MASKS"
)
STAGEC2_TARGET_KEYS = (
    "resin_projected_mask",
    "matrix_core_mask",
    "interface_projected_mask",
    "fiber_core_mask",
    "sdv14_physical_instantaneous",
    "sdv14_active",
    "sdv15_physical_three_snapshot_envelope",
    "sdv15_active",
    "sdv15_true_hotspot",
)
STAGEC2_NATIVE_PHASE_MASK_KEYS = (
    "matrix_core_mask",
    "interface_projected_mask",
    "fiber_core_mask",
)


def validate_stagec2_target_keys(
    target: Mapping[str, Any],
    *,
    exact: bool = True,
) -> None:
    observed = set(target)
    expected = set(STAGEC2_TARGET_KEYS)
    missing = expected - observed
    unexpected = observed - expected if exact else set()
    if missing or unexpected:
        raise ValueError(
            "Stage C2 target schema mismatch: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )


__all__ = [
    "STAGEC2_NATIVE_PHASE_MASK_KEYS",
    "STAGEC2_TARGET_KEYS",
    "STAGEC2_TARGET_SCHEMA_VERSION",
    "validate_stagec2_target_keys",
]
