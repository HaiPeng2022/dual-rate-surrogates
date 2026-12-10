"""Physical-contract, graph-balanced loss for the clean B3 U/LE branch.

The loss contract is deliberately narrow: predictions and targets must contain
exactly ``U`` and ``LE``. Hkin, stress, and SDV fields are not accepted.
Normalised U/LE tensors are differentiably inverse-transformed first.  The
optimisation residual is then divided by the frozen train-only component scale
so U and LE remain dimensionless and component-equal without mixing their
physical units.  Physical-space MSE is retained as a diagnostic.  Each graph
contributes one mean loss, then graphs are averaged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch


EXPECTED_OUTPUTS = frozenset({"U", "LE"})


@dataclass(frozen=True)
class AffineInverseSpec:
    """Differentiable inverse of a fitted affine standardisation."""

    mean: tuple[float, ...]
    scale: tuple[float, ...]
    source: str = "frozen_train_only_scaler"

    @classmethod
    def from_scaler(cls, scaler: Any, *, source: str = "frozen_train_only_scaler") -> "AffineInverseSpec":
        if not hasattr(scaler, "mean_") or not hasattr(scaler, "scale_"):
            raise TypeError("FAIL_CLEAN_B3_SCALER_NOT_AFFINE_STANDARD_SCALER")
        return cls(
            mean=tuple(float(value) for value in np.asarray(scaler.mean_).reshape(-1)),
            scale=tuple(float(value) for value in np.asarray(scaler.scale_).reshape(-1)),
            source=source,
        )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "AffineInverseSpec":
        return cls(
            mean=tuple(float(item) for item in value["mean"]),
            scale=tuple(float(item) for item in value["scale"]),
            source=str(value.get("source", "frozen_config")),
        )

    def inverse(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 2 or value.shape[1] != len(self.mean):
            raise RuntimeError(
                f"FAIL_CLEAN_B3_INVERSE_SHAPE actual={tuple(value.shape)} features={len(self.mean)}"
            )
        # Loss arithmetic is always FP32 even when the model forward is under
        # autocast; small physical residuals must not underflow before square.
        value = value.float()
        mean = value.new_tensor(self.mean, dtype=torch.float32)
        scale = value.new_tensor(self.scale, dtype=torch.float32)
        if not bool(torch.isfinite(mean).all() and torch.isfinite(scale).all()):
            raise RuntimeError("FAIL_CLEAN_B3_SCALER_NONFINITE")
        if bool((scale <= 0).any()):
            raise RuntimeError("FAIL_CLEAN_B3_SCALER_NONPOSITIVE_SCALE")
        return value * scale + mean


@dataclass(frozen=True)
class CleanB3LossConfig:
    u_component_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    le_component_weights: tuple[float, float, float, float, float, float] = (
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
    )
    u_field_weight: float = 1.0
    le_field_weight: float = 1.0
    weight_source: str = "frozen_config_no_validation_search"
    validation_weight_search: bool = False
    nondimensionalize_by_train_scale: bool = True

    def validate(self) -> None:
        if self.validation_weight_search:
            raise RuntimeError("FAIL_CLEAN_B3_VALIDATION_WEIGHT_SEARCH_FORBIDDEN")
        if not self.nondimensionalize_by_train_scale:
            raise RuntimeError(
                "FAIL_CLEAN_B3_DIMENSIONAL_U_LE_MSE_FORBIDDEN"
            )
        for name, values, size in (
            ("U", self.u_component_weights, 3),
            ("LE", self.le_component_weights, 6),
        ):
            if len(values) != size:
                raise RuntimeError(f"FAIL_CLEAN_B3_{name}_WEIGHT_COUNT")
            tensor = torch.tensor(values, dtype=torch.float64)
            if not bool(torch.isfinite(tensor).all()) or bool((tensor < 0).any()) or float(tensor.sum()) <= 0:
                raise RuntimeError(f"FAIL_CLEAN_B3_{name}_WEIGHTS")
        fields = torch.tensor((self.u_field_weight, self.le_field_weight), dtype=torch.float64)
        if not bool(torch.isfinite(fields).all()) or bool((fields < 0).any()) or float(fields.sum()) <= 0:
            raise RuntimeError("FAIL_CLEAN_B3_FIELD_WEIGHTS")
        if not self.weight_source:
            raise RuntimeError("FAIL_CLEAN_B3_WEIGHT_SOURCE_REQUIRED")


def _as_inverse_spec(value: AffineInverseSpec | Mapping[str, Any] | Any) -> AffineInverseSpec:
    if isinstance(value, AffineInverseSpec):
        return value
    if isinstance(value, Mapping):
        return AffineInverseSpec.from_mapping(value)
    return AffineInverseSpec.from_scaler(value)


def _validate_contract(name: str, value: Mapping[str, torch.Tensor]) -> None:
    keys = frozenset(value)
    if keys != EXPECTED_OUTPUTS:
        extra = sorted(keys - EXPECTED_OUTPUTS)
        missing = sorted(EXPECTED_OUTPUTS - keys)
        raise RuntimeError(
            f"FAIL_CLEAN_B3_{name.upper()}_CONTRACT extra={extra} missing={missing}; "
            "Hkin/S/SDV outputs are forbidden"
        )
    if value["U"].ndim != 2 or value["U"].shape[1] != 3:
        raise RuntimeError(f"FAIL_CLEAN_B3_{name.upper()}_U_SHAPE {tuple(value['U'].shape)}")
    if value["LE"].ndim != 2 or value["LE"].shape[1] != 6:
        raise RuntimeError(f"FAIL_CLEAN_B3_{name.upper()}_LE_SHAPE {tuple(value['LE'].shape)}")
    if value["U"].shape[0] != value["LE"].shape[0]:
        raise RuntimeError(f"FAIL_CLEAN_B3_{name.upper()}_NODE_ALIGNMENT")


def _graph_component_mse(
    error_squared: torch.Tensor,
    graph_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    graph_ids = torch.unique(graph_index, sorted=True)
    if graph_ids.numel() == 0:
        raise RuntimeError("FAIL_CLEAN_B3_EMPTY_GRAPH_BATCH")
    rows = []
    counts = []
    for graph_id in graph_ids:
        mask = graph_index == graph_id
        count = int(mask.sum().item())
        if count == 0:
            raise RuntimeError("FAIL_CLEAN_B3_EMPTY_GRAPH")
        rows.append(error_squared[mask].mean(dim=0))
        counts.append(count)
    return torch.stack(rows, dim=0), torch.tensor(counts, device=graph_index.device, dtype=torch.long)


def clean_b3_physical_loss(
    predictions_normalised: Mapping[str, torch.Tensor],
    targets_normalised: Mapping[str, torch.Tensor],
    *,
    u_inverse: AffineInverseSpec | Mapping[str, Any] | Any,
    le_inverse: AffineInverseSpec | Mapping[str, Any] | Any,
    graph_index: torch.Tensor | None = None,
    config: CleanB3LossConfig | None = None,
) -> dict[str, Any]:
    """Return physical-space loss and transparent graph/component diagnostics."""

    _validate_contract("prediction", predictions_normalised)
    _validate_contract("target", targets_normalised)
    if predictions_normalised["U"].shape != targets_normalised["U"].shape:
        raise RuntimeError("FAIL_CLEAN_B3_U_PREDICTION_TARGET_SHAPE")
    if predictions_normalised["LE"].shape != targets_normalised["LE"].shape:
        raise RuntimeError("FAIL_CLEAN_B3_LE_PREDICTION_TARGET_SHAPE")
    if predictions_normalised["U"].device != predictions_normalised["LE"].device:
        raise RuntimeError("FAIL_CLEAN_B3_PREDICTION_DEVICE_MISMATCH")

    configuration = config or CleanB3LossConfig()
    configuration.validate()
    u_spec = _as_inverse_spec(u_inverse)
    le_spec = _as_inverse_spec(le_inverse)

    pred_u = u_spec.inverse(predictions_normalised["U"])
    true_u = u_spec.inverse(targets_normalised["U"])
    pred_le = le_spec.inverse(predictions_normalised["LE"])
    true_le = le_spec.inverse(targets_normalised["LE"])
    for name, tensor in (("pred_U", pred_u), ("true_U", true_u), ("pred_LE", pred_le), ("true_LE", true_le)):
        if not bool(torch.isfinite(tensor).all()):
            raise RuntimeError(f"FAIL_CLEAN_B3_NONFINITE_PHYSICAL_{name}")

    nodes = int(pred_u.shape[0])
    if graph_index is None:
        graph_index = torch.zeros(nodes, device=pred_u.device, dtype=torch.long)
    else:
        graph_index = graph_index.to(device=pred_u.device, dtype=torch.long)
        if graph_index.ndim != 1 or graph_index.shape[0] != nodes:
            raise RuntimeError("FAIL_CLEAN_B3_GRAPH_INDEX_SHAPE")
        if bool((graph_index < 0).any()):
            raise RuntimeError("FAIL_CLEAN_B3_GRAPH_INDEX_NEGATIVE")

    u_scale = pred_u.new_tensor(u_spec.scale)
    le_scale = pred_le.new_tensor(le_spec.scale)
    u_physical_error_squared = (pred_u - true_u).square()
    le_physical_error_squared = (pred_le - true_le).square()
    u_graph_component_physical_mse, graph_node_counts = _graph_component_mse(
        u_physical_error_squared, graph_index
    )
    le_graph_component_physical_mse, le_counts = _graph_component_mse(
        le_physical_error_squared, graph_index
    )
    u_graph_component_mse, normalized_counts = _graph_component_mse(
        u_physical_error_squared / u_scale.square(), graph_index
    )
    le_graph_component_mse, normalized_le_counts = _graph_component_mse(
        le_physical_error_squared / le_scale.square(), graph_index
    )
    if not torch.equal(graph_node_counts, le_counts):
        raise RuntimeError("FAIL_CLEAN_B3_GRAPH_PARTITION_MISMATCH")
    if not torch.equal(graph_node_counts, normalized_counts) or not torch.equal(
        graph_node_counts, normalized_le_counts
    ):
        raise RuntimeError("FAIL_CLEAN_B3_NORMALIZED_GRAPH_PARTITION_MISMATCH")

    u_weights = pred_u.new_tensor(configuration.u_component_weights)
    le_weights = pred_le.new_tensor(configuration.le_component_weights)
    u_per_graph = (u_graph_component_mse * u_weights).sum(dim=1) / u_weights.sum()
    le_per_graph = (le_graph_component_mse * le_weights).sum(dim=1) / le_weights.sum()
    field_weights = pred_u.new_tensor((configuration.u_field_weight, configuration.le_field_weight))
    total_per_graph = (
        configuration.u_field_weight * u_per_graph + configuration.le_field_weight * le_per_graph
    ) / field_weights.sum()
    total = total_per_graph.mean()

    return {
        "loss": total,
        "total_per_graph": total_per_graph,
        "u_per_graph": u_per_graph,
        "le_per_graph": le_per_graph,
        "u_graph_component_mse": u_graph_component_mse,
        "le_graph_component_mse": le_graph_component_mse,
        "u_component_mse_graph_mean": u_graph_component_mse.mean(dim=0),
        "le_component_mse_graph_mean": le_graph_component_mse.mean(dim=0),
        "u_physical_component_mse_graph_mean": (
            u_graph_component_physical_mse.mean(dim=0)
        ),
        "le_physical_component_mse_graph_mean": (
            le_graph_component_physical_mse.mean(dim=0)
        ),
        "graph_node_counts": graph_node_counts,
        "graph_count": int(total_per_graph.numel()),
        "node_count": nodes,
        "loss_space": (
            "physical_residual_divided_by_frozen_train_only_component_scale"
        ),
        "physical_diagnostics": True,
        "normalization_depth": 1,
        "reduction": "component_weighted_per_graph_then_graph_mean",
        "weight_source": configuration.weight_source,
        "validation_weight_search": False,
        "allowed_outputs": ["U", "LE"],
        "loss_reduction_dtype": "float32",
    }


__all__ = [
    "AffineInverseSpec",
    "CleanB3LossConfig",
    "EXPECTED_OUTPUTS",
    "clean_b3_physical_loss",
]
