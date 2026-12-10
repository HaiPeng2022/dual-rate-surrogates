"""Frozen schema and safety checks for the V60 clean rebuild.

The contract intentionally keeps native material tags and categorical phase
codes as different fields.  Frame/stage identifiers are metadata only and are
never model inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Mapping

import torch
from torch import Tensor

try:
    from .macro_schema import (
        MACRO_FEATURE_ORDER,
        MACRO_SCHEMA_SOURCE_SHA256,
        MACRO_SCHEMA_VERSION,
        assert_external_macro_semantics,
        assert_macro_schema,
        canonical_macro_schema_binding,
    )
except ImportError:  # pragma: no cover - direct script imports
    from macro_schema import (  # type: ignore
        MACRO_FEATURE_ORDER,
        MACRO_SCHEMA_SOURCE_SHA256,
        MACRO_SCHEMA_VERSION,
        assert_external_macro_semantics,
        assert_macro_schema,
        canonical_macro_schema_binding,
    )


CLEAN_DATA_CONTRACT_VERSION = "V60_PHYSICAL_THEN_TRAIN_ONLY_NORMALIZATION_V1"
NORMALIZATION_DEPTH = 1

NODE_INPUT_ORDER = ("X", "Y", "Z", "MatTag_native", "NodeType")
NODE_CONTINUOUS_ORDER = (
    "centered_X",
    "centered_Y",
    "centered_Z",
    "sin_periodic_X",
    "sin_periodic_Y",
    "sin_periodic_Z",
    "cos_periodic_X",
    "cos_periodic_Y",
    "cos_periodic_Z",
)
MACRO_DIMENSION = 24
if len(MACRO_FEATURE_ORDER) != MACRO_DIMENSION:
    raise RuntimeError("authoritative macro feature order must contain 24 names")

U_COMPONENTS = ("U1", "U2", "U3")
S_COMPONENTS = ("S11", "S22", "S33", "S12", "S13", "S23")
LE_COMPONENTS = ("LE11", "LE22", "LE33", "LE12", "LE13", "LE23")
SDV_COMPONENTS = ("SDV1", "SDV13", "SDV14", "SDV15", "SDV16")
TARGET_COMPONENTS = {
    "U": U_COMPONENTS,
    "S": S_COMPONENTS,
    "LE": LE_COMPONENTS,
    "SDV": SDV_COMPONENTS,
}
NORMALIZED_TARGET_COMPONENTS = {
    "U": U_COMPONENTS,
    "S": S_COMPONENTS,
    "LE": LE_COMPONENTS,
}
SDV_NORMALIZATION_POLICY = "DEFERRED_TO_SEMANTIC_TARGET_BUILDER"
NODE_TYPE_CONTRACT = "EXACT_FINITE_INTEGER_DOMAIN_0_1"
NODE_TYPE_CONTRACT_ERROR = "FAIL_V60_NODE_TYPE_EXACT_DOMAIN"

FORBIDDEN_PATH_TOKENS = (
    "locked_test",
    "final_test_consumed",
    "test_final_metrics",
    "test_per_group",
    "official_test",
)
LOCKED_TEST_DENIAL = "ACCESS_DENIED_LOCKED_TEST_PERMANENTLY_CONSUMED"
ALLOWED_DEVELOPMENT_SPLITS = frozenset({"train", "val", "validation"})


def assert_node_type_tensor_exact(
    node_type: Tensor,
    *,
    expected_count: int | None = None,
    label: str = "node_type",
) -> Tensor:
    """Return an int64 NodeType tensor only when its values are exactly 0/1.

    Formal data may arrive as a floating point PT feature column, but it must
    already encode an exact categorical value.  Rounding, clipping and
    thresholding are deliberately forbidden because each would silently
    change the source data contract.
    """

    value = torch.as_tensor(node_type)
    if value.ndim != 1:
        raise ValueError(
            f"{NODE_TYPE_CONTRACT_ERROR}: {label} must be one-dimensional, "
            f"got {tuple(value.shape)}"
        )
    if expected_count is not None and int(value.shape[0]) != int(expected_count):
        raise ValueError(
            f"{NODE_TYPE_CONTRACT_ERROR}: {label} count "
            f"{int(value.shape[0])} != {int(expected_count)}"
        )
    if value.dtype.is_floating_point and not bool(torch.isfinite(value).all()):
        raise ValueError(
            f"{NODE_TYPE_CONTRACT_ERROR}: {label} contains NaN/Inf"
        )
    if not bool(((value == 0) | (value == 1)).all()):
        invalid = torch.unique(value[(value != 0) & (value != 1)]).detach().cpu()
        raise ValueError(
            f"{NODE_TYPE_CONTRACT_ERROR}: {label} values must be exactly "
            f"integer {{0,1}}; observed {invalid[:10].tolist()}"
        )
    return value.to(dtype=torch.int64)


def assert_development_path_allowed(path: str | Path) -> Path:
    """Reject consumed/official-test assets before any file is opened."""
    candidate = Path(path)
    normalized = str(candidate).replace("\\", "/").lower()
    for token in FORBIDDEN_PATH_TOKENS:
        if token in normalized:
            raise PermissionError(f"{LOCKED_TEST_DENIAL}: token={token}")
    return candidate


def assert_development_split_allowed(split: Any) -> str:
    normalized = str(split).strip().lower()
    if normalized not in ALLOWED_DEVELOPMENT_SPLITS:
        raise PermissionError(
            f"{LOCKED_TEST_DENIAL}: split={normalized or '<missing>'}"
        )
    return normalized


@dataclass
class CleanGraphSample:
    """One lazily decoded graph with both physical and normalized values."""

    node_input: Tensor
    node_continuous: Tensor
    edge_index: Tensor
    edge_attr: Tensor
    coordinates: Tensor
    macro_physical: Tensor
    macro_normalized: Tensor
    target_physical: Dict[str, Tensor]
    target_normalized: Dict[str, Tensor]
    derived_physical: Dict[str, Tensor]
    mat_tag_native: Tensor
    phase_code: Tensor
    region_masks: Dict[str, Tensor]
    node_type: Tensor
    metadata: Dict[str, Any]
    normalization_depth: int = NORMALIZATION_DEPTH

    def __post_init__(self) -> None:
        if int(self.normalization_depth) != NORMALIZATION_DEPTH:
            raise ValueError(
                f"normalization_depth={self.normalization_depth}; expected exactly 1"
            )
        n_nodes = int(self.node_input.shape[0])
        if self.node_input.ndim != 2 or self.node_input.shape[1] != len(NODE_INPUT_ORDER):
            raise ValueError(f"node_input must be [N,{len(NODE_INPUT_ORDER)}]")
        if (
            self.node_continuous.ndim != 2
            or self.node_continuous.shape != (n_nodes, len(NODE_CONTINUOUS_ORDER))
        ):
            raise ValueError(
                f"node_continuous must be [N,{len(NODE_CONTINUOUS_ORDER)}] "
                "and contain no frame one-hot"
            )
        if self.macro_physical.numel() != MACRO_DIMENSION:
            raise ValueError(f"macro_physical must contain {MACRO_DIMENSION} values")
        if self.macro_normalized.numel() != MACRO_DIMENSION:
            raise ValueError(f"macro_normalized must contain {MACRO_DIMENSION} values")
        assert_macro_schema(
            self.metadata.get("macro_schema_version"),
            self.metadata.get("macro_feature_order") or (),
            self.metadata.get("macro_schema_source_sha256"),
        )
        assert_external_macro_semantics(
            self.metadata.get("macro_feature_units"),
            self.metadata.get("macro_value_unit_system"),
            self.metadata.get("macro_strain_shear_convention"),
        )
        canonical = canonical_macro_schema_binding()
        if (
            str(self.metadata.get("macro_schema_local_sha256", "")).upper()
            != str(canonical["macro_schema_local_sha256"]).upper()
        ):
            raise ValueError(
                "FAIL_V60_AUTHORITATIVE_24D_SCHEMA: local schema hash mismatch"
            )
        if self.mat_tag_native.shape != (n_nodes,) or self.phase_code.shape != (n_nodes,):
            raise ValueError("mat_tag_native and phase_code must each be [N]")
        if self.mat_tag_native.dtype not in (torch.float32, torch.float64):
            raise TypeError("mat_tag_native must remain floating-point native values")
        if self.phase_code.dtype != torch.int64:
            raise TypeError("phase_code must be torch.int64")
        validated_node_type = assert_node_type_tensor_exact(
            self.node_type,
            expected_count=n_nodes,
            label="CleanGraphSample.node_type",
        )
        if self.node_type.dtype != torch.int64:
            raise TypeError(
                f"{NODE_TYPE_CONTRACT_ERROR}: CleanGraphSample.node_type "
                "must be torch.int64 after source validation"
            )
        if not torch.equal(validated_node_type, self.node_type):
            raise ValueError(
                f"{NODE_TYPE_CONTRACT_ERROR}: CleanGraphSample.node_type changed"
            )
        node_input_type = self.node_input[:, len(NODE_INPUT_ORDER) - 1]
        assert_node_type_tensor_exact(
            node_input_type,
            expected_count=n_nodes,
            label="CleanGraphSample.node_input.NodeType",
        )
        if not torch.equal(
            node_input_type.to(dtype=torch.int64), self.node_type
        ):
            raise ValueError(
                f"{NODE_TYPE_CONTRACT_ERROR}: node_input NodeType and "
                "categorical node_type disagree"
            )
        if set(self.target_physical) != set(TARGET_COMPONENTS):
            raise ValueError("target_physical groups do not match the frozen schema")
        if set(self.target_normalized) != set(NORMALIZED_TARGET_COMPONENTS):
            raise ValueError(
                "target_normalized must contain only U/S/LE; "
                f"SDV policy is {SDV_NORMALIZATION_POLICY}"
            )
        if "SDV" in self.target_normalized:
            raise ValueError("raw SDV must never become a generic normalized target")
        if bool(self.metadata.get("frame_encoding_used", True)):
            raise ValueError("frame/stage encoding is forbidden as a model input")
        if (
            self.metadata.get("sdv_normalization_policy")
            != SDV_NORMALIZATION_POLICY
        ):
            raise ValueError("sample does not declare the frozen SDV normalization policy")

    def to(self, device: torch.device | str) -> "CleanGraphSample":
        values: Dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                values[field.name] = value.to(device, non_blocking=True)
            elif isinstance(value, dict):
                values[field.name] = {
                    key: item.to(device, non_blocking=True)
                    if isinstance(item, Tensor)
                    else item
                    for key, item in value.items()
                }
            else:
                values[field.name] = value
        return CleanGraphSample(**values)


def schema_manifest() -> Mapping[str, Any]:
    macro_binding = canonical_macro_schema_binding()
    return {
        "version": CLEAN_DATA_CONTRACT_VERSION,
        "normalization_depth": NORMALIZATION_DEPTH,
        "stored_pt_route": [
            "legacy_stored_normalized",
            "legacy_inverse_transform",
            "physical",
            "train_only_transform_once",
        ],
        "external_query_route": [
            "physical_24D_query",
            "train_only_transform_once",
        ],
        "macro_schema_version": MACRO_SCHEMA_VERSION,
        "macro_schema_source_sha256": MACRO_SCHEMA_SOURCE_SHA256,
        "macro_schema_local_path": macro_binding["macro_schema_local_path"],
        "macro_schema_local_sha256": macro_binding[
            "macro_schema_local_sha256"
        ],
        "macro_feature_order": list(MACRO_FEATURE_ORDER),
        "macro_feature_units": list(macro_binding["macro_feature_units"]),
        "macro_value_unit_system": macro_binding["macro_value_unit_system"],
        "macro_strain_shear_convention": macro_binding[
            "macro_strain_shear_convention"
        ],
        "macro_semantics_local_path": macro_binding[
            "macro_semantics_local_path"
        ],
        "macro_semantics_local_sha256": macro_binding[
            "macro_semantics_local_sha256"
        ],
        "node_input_order": list(NODE_INPUT_ORDER),
        "node_continuous_order": list(NODE_CONTINUOUS_ORDER),
        "frame_encoding": "FORBIDDEN_METADATA_ONLY",
        "mat_tag_native": "float values {0.0,0.5,1.0}",
        "phase_code": "int64 values {0,1,2}",
        "node_type_contract": NODE_TYPE_CONTRACT,
        "node_type": (
            "source values must be finite and exactly integer {0,1}; "
            "rounding/clipping/threshold repair is forbidden"
        ),
        "generic_normalized_targets": list(NORMALIZED_TARGET_COMPONENTS),
        "sdv_physical": "ALWAYS_RETURNED_UNMODIFIED",
        "sdv_normalization_policy": SDV_NORMALIZATION_POLICY,
        "sdv14_target": "INSTANTANEOUS_PHYSICAL_THEN_C2_SEMANTIC_TRANSFORM",
        "sdv15_target": "THREE_SNAPSHOT_CUMMAX_PHYSICAL_THEN_C2_SEMANTIC_TARGET",
        "sample_cache_size": 0,
    }
