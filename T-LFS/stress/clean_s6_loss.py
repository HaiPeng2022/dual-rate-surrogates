"""Graph-balanced clean S6 objective in frozen physical scale.

The loss is the equally weighted six-component MSE of
``(prediction_physical - truth_physical) / train_only_s6_scale``, averaged
within each graph and then across graphs.  No free-Mises target or loss exists.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping

import numpy as np
import torch
from torch import Tensor, nn


S6_COMPONENTS = ("S11", "S22", "S33", "S12", "S13", "S23")
LOSS_CONTRACT = "CLEAN_S6_GRAPH_BALANCED_EQUAL_COMPONENT_MSE_V1"


@dataclass(frozen=True)
class CleanS6LossResult:
    loss: Tensor
    report: Mapping[str, Any]


class CleanS6GraphLoss(nn.Module):
    """Per-graph, equal-component S6 loss with physical diagnostics."""

    def __init__(self, s_scale: Tensor | np.ndarray) -> None:
        super().__init__()
        scale = torch.as_tensor(s_scale, dtype=torch.float32).reshape(-1)
        if scale.shape != (6,):
            raise ValueError("train-only S6 scale must have shape [6]")
        if not torch.isfinite(scale).all() or torch.any(scale <= 0):
            raise ValueError("train-only S6 scale must be finite and positive")
        self.register_buffer("s_scale", scale.clone())

    @staticmethod
    def _validate(
        prediction_physical: Tensor,
        truth_physical: Tensor,
        graph_index: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        # Model forward may be AMP, but physical inverse/residual/square and
        # graph reduction are deliberately FP32.
        pred = prediction_physical.float()
        true = truth_physical.float()
        index = graph_index
        if pred.ndim != 2 or pred.shape[1] != 6:
            raise ValueError(f"prediction_physical must be [N,6], got {tuple(pred.shape)}")
        if true.shape != pred.shape:
            raise ValueError(f"truth shape {tuple(true.shape)} != prediction {tuple(pred.shape)}")
        if index.ndim != 1 or index.shape[0] != pred.shape[0]:
            raise ValueError("graph_index must be [N]")
        if index.dtype != torch.int64:
            index = index.long()
        if pred.shape[0] == 0:
            raise ValueError("empty S6 graph batch")
        if int(index.min()) < 0:
            raise ValueError("graph_index must be nonnegative")
        if not torch.is_floating_point(pred) or not torch.is_floating_point(true):
            raise TypeError("prediction/truth must be floating tensors")
        if not torch.isfinite(pred).all() or not torch.isfinite(true).all():
            raise ValueError("prediction/truth contains NaN/Inf")
        return pred, true, index

    def forward(
        self,
        prediction_physical: Tensor,
        truth_physical: Tensor,
        graph_index: Tensor,
    ) -> CleanS6LossResult:
        pred, true, index = self._validate(
            prediction_physical, truth_physical, graph_index
        )
        scale = self.s_scale.to(device=pred.device, dtype=torch.float32)
        residual_physical = pred - true
        residual_normalized = residual_physical / scale.view(1, 6)
        squared_normalized = residual_normalized.square()

        graph_ids = torch.unique(index, sorted=True)
        per_graph_component = []
        per_graph_loss = []
        for graph_id in graph_ids:
            selected = index == graph_id
            component = squared_normalized[selected].mean(dim=0)
            per_graph_component.append(component)
            per_graph_loss.append(component.mean())
        graph_component_mse = torch.stack(per_graph_component, dim=0)
        graph_losses = torch.stack(per_graph_loss, dim=0)
        loss = graph_losses.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("clean S6 loss is NaN/Inf")

        component_norm_mse = graph_component_mse.mean(dim=0)
        component_physical_rmse = residual_physical.square().mean(dim=0).sqrt()
        report: Dict[str, Any] = {
            "contract": LOSS_CONTRACT,
            "graph_count": int(graph_ids.numel()),
            "node_count": int(pred.shape[0]),
            "component_weights": {
                name: 1.0 / 6.0 for name in S6_COMPONENTS
            },
            "component_normalized_mse": {
                name: float(component_norm_mse[i].detach().cpu())
                for i, name in enumerate(S6_COMPONENTS)
            },
            "component_physical_rmse": {
                name: float(component_physical_rmse[i].detach().cpu())
                for i, name in enumerate(S6_COMPONENTS)
            },
            "physical_rmse_all": float(
                residual_physical.square().mean().sqrt().detach().cpu()
            ),
            "normalized_mse_graph_balanced": float(loss.detach().cpu()),
            "free_mises_loss": False,
            "mises_policy": "DERIVED_OUTSIDE_MODEL_NOT_A_LOSS_TARGET",
            "loss_reduction_dtype": "float32",
        }
        return CleanS6LossResult(loss=loss, report=report)

    def from_normalized(
        self,
        prediction_normalized: Tensor,
        truth_normalized: Tensor,
        graph_index: Tensor,
        *,
        s_mean: Tensor | np.ndarray,
    ) -> CleanS6LossResult:
        """Audit helper showing equivalence to one normalized transform."""
        mean = torch.as_tensor(
            s_mean,
            dtype=prediction_normalized.dtype,
            device=prediction_normalized.device,
        ).reshape(-1)
        if mean.shape != (6,) or not torch.isfinite(mean).all():
            raise ValueError("S6 mean must be finite [6]")
        scale = self.s_scale.to(
            prediction_normalized.device, prediction_normalized.dtype
        )
        pred_physical = prediction_normalized * scale + mean
        true_physical = truth_normalized * scale + mean
        return self(pred_physical, true_physical, graph_index)
