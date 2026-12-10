"""Clean semantic Stage C2 model for physical SDV14/SDV15 tasks.

The model consumes the frozen clean-B3 node latent and clean graph descriptors.
It deliberately detaches ``node_h`` at the forward boundary so Stage C2 cannot
backpropagate into B3 even if a caller accidentally leaves the parent tensors
with ``requires_grad=True``.

No frame, selected-state, graph-family, SDV1, SDV13, or SDV16 signal is part of
the architecture. SDV15 supervision is supplied externally by the frozen
three-snapshot cumulative-envelope target builder.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F


PHYSICAL_EDGE_CONTRACT = (
    "AUTHORITATIVE_UNDIRECTED_CANONICAL_TO_EXPLICIT_BIDIRECTIONAL_V1"
)


def assert_explicit_bidirectional_physical_edges(
    physical_edges: Tensor,
    metadata: Mapping[str, Any],
) -> None:
    if physical_edges.ndim != 2 or physical_edges.shape[0] != 2:
        raise ValueError("FAIL_V60_PHYSICAL_EDGE_CONTRACT: expected [2,E]")
    count = int(physical_edges.shape[1])
    if count == 0 or count % 2:
        raise ValueError(
            "FAIL_V60_PHYSICAL_EDGE_CONTRACT: directed edge count must be "
            "positive and even"
        )
    half = count // 2
    if not torch.equal(
        physical_edges[:, half:], physical_edges[:, :half].flip(0)
    ):
        raise ValueError(
            "FAIL_V60_PHYSICAL_EDGE_CONTRACT: reverse half is not exact"
        )
    if bool((physical_edges[0] == physical_edges[1]).any()):
        raise ValueError("FAIL_V60_PHYSICAL_EDGE_CONTRACT: self loop")
    if metadata.get("physical_edge_contract") != PHYSICAL_EDGE_CONTRACT:
        raise ValueError(
            "FAIL_V60_PHYSICAL_EDGE_CONTRACT: missing frozen contract ID"
        )
    if (
        int(metadata.get("unique_undirected_edge_count", -1)) != half
        or int(metadata.get("directed_edge_count", -1)) != count
        or metadata.get("each_direction_exactly_once") is not True
    ):
        raise ValueError(
            "FAIL_V60_PHYSICAL_EDGE_CONTRACT: metadata count mismatch"
        )


def make_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    *,
    layers: int = 2,
) -> nn.Sequential:
    if layers < 2:
        return nn.Sequential(nn.Linear(input_dim, output_dim))
    modules: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.SiLU()]
    for _ in range(layers - 2):
        modules.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
    modules.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*modules)


def index_mean(messages: Tensor, index: Tensor, count: int) -> Tensor:
    # AMP may produce FP16/BF16 messages.  Accumulating nearly one million
    # physical-edge messages directly in a low-precision scatter is fragile
    # and amplified the Stage C2 gradient/resume diagnostics.  Match the
    # already-audited Exact-S6 path: accumulate the sum and degree in FP32,
    # then restore the residual-state dtype after the mean.
    accumulator_dtype = (
        torch.float32
        if messages.dtype in (torch.float16, torch.bfloat16)
        else messages.dtype
    )
    result = torch.zeros(
        (count, messages.shape[-1]),
        dtype=accumulator_dtype,
        device=messages.device,
    )
    result.index_add_(0, index, messages.to(dtype=accumulator_dtype))
    degree = torch.bincount(index, minlength=count).to(
        dtype=accumulator_dtype
    )
    return (
        result / degree.clamp_min_(1.0)[:, None]
    ).to(dtype=messages.dtype)


class PhysicalEdgeResidualBlock(nn.Module):
    """Residual physical-edge processor matching the clean V21/B3 convention."""

    def __init__(self, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(latent_dim)
        self.message = make_mlp(
            2 * latent_dim + 3, hidden_dim, latent_dim
        )
        self.update = make_mlp(
            2 * latent_dim, hidden_dim, latent_dim
        )

    def forward(
        self,
        node_h: Tensor,
        node_geometry: Tensor,
        physical_edges: Tensor,
    ) -> Tensor:
        if physical_edges.numel() == 0:
            return node_h
        source, target = physical_edges[0], physical_edges[1]
        normalised = self.norm(node_h)
        relative = node_geometry[target, :3] - node_geometry[source, :3]
        message = self.message(
            torch.cat(
                [normalised[source], normalised[target], relative], dim=-1
            )
        )
        aggregate = index_mean(message, target, node_h.shape[0])
        return node_h + self.update(
            torch.cat([normalised, aggregate], dim=-1)
        )


class CleanStageC2SDV(nn.Module):
    """Hurdle SDV14 and onset/localisation/ranking SDV15 model."""

    REQUIRED_GRAPH_FIELDS = (
        "node_continuous",
        "mat_category",
        "node_type_category",
        "macro_normalized",
        "physical_edges",
        "metadata",
    )

    OUTPUT_KEYS = (
        "sdv14_graph_onset_logit",
        "sdv14_node_active_logit",
        "sdv14_positive_magnitude_raw",
        "sdv14_positive_magnitude",
        "sdv14_continuous",
        "sdv15_graph_onset_logit",
        "sdv15_node_active_logit",
        "sdv15_severity_hotspot_score",
        "node_sdv_h",
    )

    def __init__(
        self,
        *,
        b3_node_dim: int = 64,
        b3_predicted_le_dim: int = 6,
        node_geometry_dim: int = 9,
        macro_input_dim: int = 24,
        adapter_dim: int = 80,
        macro_dim: int = 64,
        hidden_dim: int = 112,
        physical_edge_blocks: int = 3,
    ) -> None:
        super().__init__()
        if physical_edge_blocks != 3:
            raise ValueError("clean Stage C2 freezes exactly three physical-edge blocks")
        self.b3_node_dim = int(b3_node_dim)
        self.b3_predicted_le_dim = int(b3_predicted_le_dim)
        self.node_geometry_dim = int(node_geometry_dim)
        self.macro_input_dim = int(macro_input_dim)
        self.adapter_dim = int(adapter_dim)
        self.macro_dim = int(macro_dim)
        self.hidden_dim = int(hidden_dim)
        self.physical_edge_block_count = int(physical_edge_blocks)

        self.mat_embedding = nn.Embedding(3, 8)
        self.node_type_embedding = nn.Embedding(2, 4)
        self.macro_encoder = make_mlp(
            macro_input_dim, hidden_dim, macro_dim
        )
        adapter_input_dim = (
            b3_node_dim
            + b3_predicted_le_dim
            + node_geometry_dim
            + 8
            + 4
            + macro_dim
        )
        self.adapter = make_mlp(
            adapter_input_dim, hidden_dim, adapter_dim, layers=3
        )
        self.edge_blocks = nn.ModuleList(
            [
                PhysicalEdgeResidualBlock(adapter_dim, hidden_dim)
                for _ in range(physical_edge_blocks)
            ]
        )

        node_head_input = adapter_dim + macro_dim
        graph_head_input = 2 * adapter_dim + macro_dim
        self.sdv14_graph_onset_head = make_mlp(
            graph_head_input, hidden_dim, 1, layers=3
        )
        self.sdv14_node_active_head = make_mlp(
            node_head_input, hidden_dim, 1, layers=3
        )
        self.sdv14_positive_magnitude_head = make_mlp(
            node_head_input, hidden_dim, 1, layers=3
        )
        self.sdv15_graph_onset_head = make_mlp(
            graph_head_input, hidden_dim, 1, layers=3
        )
        self.sdv15_node_active_head = make_mlp(
            node_head_input, hidden_dim, 1, layers=3
        )
        self.sdv15_severity_hotspot_head = make_mlp(
            node_head_input, hidden_dim, 1, layers=3
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Random initialize all Stage C2-specific parameters."""

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # A small positive physical SDV14 magnitude is safer than softplus(0).
        magnitude_final = [
            module
            for module in self.sdv14_positive_magnitude_head.modules()
            if isinstance(module, nn.Linear)
        ][-1]
        nn.init.normal_(magnitude_final.weight, mean=0.0, std=1.0e-4)
        nn.init.constant_(magnitude_final.bias, -6.0)

    def _validate(
        self,
        node_h: Tensor,
        predicted_le6_normalized: Tensor,
        graph: Any,
    ) -> None:
        if node_h.ndim != 2 or node_h.shape[1] != self.b3_node_dim:
            raise ValueError(
                f"clean B3 node_h must be [N,{self.b3_node_dim}], "
                f"got {tuple(node_h.shape)}"
            )
        if (
            predicted_le6_normalized.ndim != 2
            or predicted_le6_normalized.shape
            != (node_h.shape[0], self.b3_predicted_le_dim)
        ):
            raise ValueError(
                "clean B3 predicted LE must be "
                f"[N,{self.b3_predicted_le_dim}], got "
                f"{tuple(predicted_le6_normalized.shape)}"
            )
        missing = [
            name for name in self.REQUIRED_GRAPH_FIELDS if not hasattr(graph, name)
        ]
        if missing:
            raise ValueError(f"clean Stage C2 graph missing fields: {missing}")
        node_count = node_h.shape[0]
        checks = [
            (
                graph.node_continuous.shape
                == (node_count, self.node_geometry_dim),
                "node_continuous",
            ),
            (graph.mat_category.shape == (node_count,), "mat_category"),
            (
                graph.node_type_category.shape == (node_count,),
                "node_type_category",
            ),
            (
                graph.macro_normalized.numel() == self.macro_input_dim,
                "macro_normalized",
            ),
            (
                graph.physical_edges.ndim == 2
                and graph.physical_edges.shape[0] == 2,
                "physical_edges",
            ),
        ]
        failed = [name for passed, name in checks if not passed]
        if failed:
            raise ValueError(f"clean Stage C2 graph contract failed: {failed}")
        if graph.mat_category.dtype != torch.int64:
            raise TypeError(
                "FAIL_V60_C2_PHASE_EXACT_DOMAIN: mat_category must be int64"
            )
        if not bool(
            (
                (graph.mat_category == 0)
                | (graph.mat_category == 1)
                | (graph.mat_category == 2)
            ).all()
        ):
            raise ValueError(
                "FAIL_V60_C2_PHASE_EXACT_DOMAIN: mat_category values must "
                "be exactly {0,1,2}"
            )
        if graph.node_type_category.dtype != torch.int64:
            raise TypeError(
                "FAIL_V60_C2_NODE_TYPE_EXACT_DOMAIN: "
                "node_type_category must be int64"
            )
        if not bool(
            (
                (graph.node_type_category == 0)
                | (graph.node_type_category == 1)
            ).all()
        ):
            raise ValueError(
                "FAIL_V60_C2_NODE_TYPE_EXACT_DOMAIN: "
                "node_type_category values must be exactly {0,1}"
            )
        assert_explicit_bidirectional_physical_edges(
            graph.physical_edges, graph.metadata
        )
        tensors = (
            node_h,
            predicted_le6_normalized,
            graph.node_continuous,
            graph.macro_normalized,
        )
        if not all(bool(torch.isfinite(value).all()) for value in tensors):
            raise ValueError("clean Stage C2 input contains NaN/Inf")

    def forward(
        self,
        node_h: Tensor,
        predicted_le6_normalized: Tensor,
        graph: Any,
    ) -> Dict[str, Tensor]:
        self._validate(node_h, predicted_le6_normalized, graph)
        # Formal parent freeze is enforced here in addition to requires_grad=False.
        frozen_b3_h = node_h.detach()
        frozen_b3_predicted_le6 = predicted_le6_normalized.detach()
        mat_h = self.mat_embedding(graph.mat_category)
        node_type_h = self.node_type_embedding(graph.node_type_category)
        macro_h = self.macro_encoder(graph.macro_normalized.reshape(-1))
        macro_node = macro_h.view(1, -1).expand(node_h.shape[0], -1)
        node_sdv_h = self.adapter(
            torch.cat(
                [
                    frozen_b3_h,
                    frozen_b3_predicted_le6,
                    graph.node_continuous,
                    mat_h,
                    node_type_h,
                    macro_node,
                ],
                dim=-1,
            )
        )
        for block in self.edge_blocks:
            node_sdv_h = block(
                node_sdv_h,
                graph.node_continuous,
                graph.physical_edges.long(),
            )

        node_features = torch.cat([node_sdv_h, macro_node], dim=-1)
        # SDV14/15 graph labels are defined on the resin-projected domain.
        # Pooling the much larger fiber population would silently change the
        # semantic task, so graph heads only aggregate native matrix/interface
        # phase codes (0/1); native fiber code 2 remains available to the node
        # adapter for contextual messages but is excluded from graph pooling.
        resin_projected = graph.mat_category.long() < 2
        if not bool(resin_projected.any()):
            raise ValueError("clean Stage C2 graph has no resin-projected nodes")
        graph_resin_h = node_sdv_h[resin_projected]
        graph_mean = graph_resin_h.mean(dim=0, keepdim=True)
        graph_max = graph_resin_h.max(dim=0, keepdim=True).values
        graph_features = torch.cat(
            [graph_mean, graph_max, macro_h.view(1, -1)], dim=-1
        )

        sdv14_graph_logit = self.sdv14_graph_onset_head(graph_features)
        sdv14_node_logit = self.sdv14_node_active_head(node_features)
        sdv14_magnitude_raw = self.sdv14_positive_magnitude_head(node_features)
        # This is a positive physical magnitude. The loss layer may apply the
        # frozen train-only log1p transform to prediction and target together.
        sdv14_positive_magnitude = F.softplus(sdv14_magnitude_raw)
        sdv14_continuous = (
            torch.sigmoid(sdv14_node_logit) * sdv14_positive_magnitude
        )

        output = {
            "sdv14_graph_onset_logit": sdv14_graph_logit,
            "sdv14_node_active_logit": sdv14_node_logit,
            "sdv14_positive_magnitude_raw": sdv14_magnitude_raw,
            "sdv14_positive_magnitude": sdv14_positive_magnitude,
            "sdv14_continuous": sdv14_continuous,
            "sdv15_graph_onset_logit": self.sdv15_graph_onset_head(
                graph_features
            ),
            "sdv15_node_active_logit": self.sdv15_node_active_head(
                node_features
            ),
            "sdv15_severity_hotspot_score": self.sdv15_severity_hotspot_head(
                node_features
            ),
            "node_sdv_h": node_sdv_h,
        }
        if set(output) != set(self.OUTPUT_KEYS):
            raise RuntimeError("clean Stage C2 output contract changed")
        if not all(bool(torch.isfinite(value).all()) for value in output.values()):
            raise FloatingPointError("clean Stage C2 output contains NaN/Inf")
        return output

    def parameter_report(self) -> dict[str, Any]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        module_names = (
            "mat_embedding",
            "node_type_embedding",
            "macro_encoder",
            "adapter",
            "edge_blocks",
            "sdv14_graph_onset_head",
            "sdv14_node_active_head",
            "sdv14_positive_magnitude_head",
            "sdv15_graph_onset_head",
            "sdv15_node_active_head",
            "sdv15_severity_hotspot_head",
        )
        breakdown: "OrderedDict[str, int]" = OrderedDict()
        for name in module_names:
            breakdown[name] = sum(
                parameter.numel()
                for parameter in getattr(self, name).parameters()
            )
        return {
            "model_name": "CleanStageC2SDV",
            "initialization": "RANDOM_STAGEC2_MODULES",
            "total_parameters": int(total),
            "trainable_parameters": int(trainable),
            "parameter_breakdown": breakdown,
            "b3_node_latent_source": "CLEAN_B3_NODE_H",
            "b3_node_latent_detached_in_forward": True,
            "b3_predicted_le6_source": "CLEAN_B3_LE_NODE_NORM",
            "b3_predicted_le6_component_order": [
                "LE11",
                "LE22",
                "LE33",
                "LE12",
                "LE13",
                "LE23",
            ],
            "b3_predicted_le6_detached_in_forward": True,
            "b3_predicted_le6_normalization_depth": 1,
            "b3_predicted_le6_retransform": False,
            "b3_formal_status": "FULLY_FROZEN_EXTERNAL_PARENT",
            "adapter_dim": self.adapter_dim,
            "physical_edge_blocks": self.physical_edge_block_count,
            "physical_edge_contract": PHYSICAL_EDGE_CONTRACT,
            "sdv14_tasks": [
                "graph_onset_logit",
                "node_active_logit",
                "positive_physical_magnitude_softplus",
                "hurdle_continuous_field",
            ],
            "sdv15_tasks": [
                "graph_onset_logit",
                "node_active_logit",
                "shared_severity_hotspot_ranking_score",
            ],
            "sdv15_target_policy": (
                "V60_SDV14_INSTANTANEOUS_"
                "SDV15_THREE_SNAPSHOT_CUMMAX_V1"
            ),
            "uses_frame_stage_or_graph_family_input": False,
            "graph_pooling_region": "NATIVE_MATRIX_PLUS_INTERFACE_ONLY",
            "contains_sdv1": False,
            "contains_sdv13": False,
            "contains_sdv16": False,
            "classification_and_ranking_loss_in_model": False,
            "output_keys": list(self.OUTPUT_KEYS),
        }


__all__ = [
    "CleanStageC2SDV",
    "PHYSICAL_EDGE_CONTRACT",
    "PhysicalEdgeResidualBlock",
    "assert_explicit_bidirectional_physical_edges",
    "index_mean",
    "make_mlp",
]
