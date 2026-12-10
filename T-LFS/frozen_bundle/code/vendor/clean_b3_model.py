"""Random-initialized clean B3 U/LE node-element graph model.

The architecture preserves the useful V21 inductive bias (node, element and
macro encoders; three alternating node-element blocks; physical-edge residual
blocks; direct U and gated normal/shear LE heads) while removing the historical
kinematic, stress and SDV execution paths.

Important clean-rebuild contracts:

* the forward pass never computes Hkin;
* the former Hkin feature slot and its permanently zero input weights are absent;
* no S, Mises, SDV, frame or stage input exists;
* all learned weights are random-initialized;
* U and LE normalizer statistics are buffers, not trainable parameters.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Dict, Mapping, Optional

import torch
from torch import Tensor, nn


PHYSICAL_EDGE_CONTRACT = (
    "AUTHORITATIVE_UNDIRECTED_CANONICAL_TO_EXPLICIT_BIDIRECTIONAL_V1"
)


def assert_explicit_bidirectional_physical_edges(
    physical_edges: Tensor,
    metadata: Mapping[str, Any],
) -> None:
    """Reject one-way or twice-expanded topology before message passing."""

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
    if messages.ndim != 2 or index.ndim != 1 or len(messages) != len(index):
        raise ValueError("index_mean expects messages [M,C] and index [M]")
    result = messages.new_zeros((count, messages.shape[-1]))
    result.index_add_(0, index, messages)
    degree = torch.bincount(index, minlength=count).to(messages.dtype).clamp_min_(1.0)
    return result / degree[:, None]


def element_to_node_mean(
    element_values: Tensor,
    incidence_node: Tensor,
    incidence_element: Tensor,
    node_count: int,
) -> Tensor:
    return index_mean(
        element_values[incidence_element], incidence_node, node_count
    )


class AlternatingNodeElementBlock(nn.Module):
    """Physical N->E and E->N residual update without a PBC execution path."""

    def __init__(
        self,
        node_dim: int,
        element_dim: int,
        macro_dim: int,
        slot_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.slot_embedding = nn.Embedding(8, slot_dim)
        self.node_norm = nn.LayerNorm(node_dim)
        self.element_norm = nn.LayerNorm(element_dim)
        self.element_film = nn.Linear(macro_dim, 2 * element_dim)
        self.node_film = nn.Linear(macro_dim, 2 * node_dim)
        self.ne_message = make_mlp(
            node_dim + slot_dim + 3 + 3 + macro_dim,
            hidden_dim,
            element_dim,
        )
        self.element_update = make_mlp(
            2 * element_dim, hidden_dim, element_dim
        )
        self.en_message = make_mlp(
            element_dim + slot_dim + 3 + 6,
            hidden_dim,
            node_dim,
        )
        self.node_update = make_mlp(2 * node_dim, hidden_dim, node_dim)

    def forward(
        self,
        node_h: Tensor,
        element_h: Tensor,
        macro_h: Tensor,
        incidence_node: Tensor,
        incidence_element: Tensor,
        local_slot: Tensor,
        incidence_relative: Tensor,
        natural_sign: Tensor,
        orientation_a1a2: Tensor,
    ) -> tuple[Tensor, Tensor]:
        slot_h = self.slot_embedding(local_slot)
        macro_incidence = macro_h.view(1, -1).expand(
            incidence_node.numel(), -1
        )
        ne = self.ne_message(
            torch.cat(
                [
                    self.node_norm(node_h)[incidence_node],
                    slot_h,
                    incidence_relative,
                    natural_sign,
                    macro_incidence,
                ],
                dim=-1,
            )
        )
        aggregate_element = ne.new_zeros(element_h.shape)
        aggregate_element.index_add_(0, incidence_element, ne)
        # Every valid C3D8R element has exactly eight incidence records.
        aggregate_element = aggregate_element / math.sqrt(8.0)

        element_scale, element_shift = self.element_film(macro_h).chunk(2, dim=-1)
        conditioned_element = (
            self.element_norm(element_h) * (1.0 + element_scale) + element_shift
        )
        element_h = element_h + self.element_update(
            torch.cat([conditioned_element, aggregate_element], dim=-1)
        )

        orientation_incidence = orientation_a1a2[incidence_element]
        element_to_node = self.en_message(
            torch.cat(
                [
                    self.element_norm(element_h)[incidence_element],
                    slot_h,
                    -incidence_relative,
                    orientation_incidence,
                ],
                dim=-1,
            )
        )
        aggregate_en = index_mean(
            element_to_node, incidence_node, node_h.shape[0]
        )

        node_scale, node_shift = self.node_film(macro_h).chunk(2, dim=-1)
        conditioned_node = (
            self.node_norm(node_h) * (1.0 + node_scale) + node_shift
        )
        node_h = node_h + self.node_update(
            torch.cat([conditioned_node, aggregate_en], dim=-1)
        )
        return node_h, element_h


class PhysicalEdgeResidualBlock(nn.Module):
    """V21 physical-edge residual block with degree-mean aggregation."""

    def __init__(self, node_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(node_dim)
        self.edge_mlp = make_mlp(
            2 * node_dim + 3, hidden_dim, node_dim
        )
        self.update = make_mlp(2 * node_dim, hidden_dim, node_dim)

    def forward(
        self,
        node_h: Tensor,
        node_continuous: Tensor,
        physical_edges: Tensor,
    ) -> Tensor:
        if physical_edges.numel() == 0:
            return node_h
        source, target = physical_edges[0], physical_edges[1]
        normalised = self.norm(node_h)
        relative = (
            node_continuous[target, :3] - node_continuous[source, :3]
        )
        message = self.edge_mlp(
            torch.cat(
                [normalised[source], normalised[target], relative], dim=-1
            )
        )
        aggregate = index_mean(message, target, node_h.shape[0])
        return node_h + self.update(
            torch.cat([normalised, aggregate], dim=-1)
        )


class CleanB3ULE(nn.Module):
    """Clean random-initialized U/LE branch compatible with clean_v21_factory."""

    REQUIRED_GRAPH_FIELDS = (
        "node_continuous",
        "mat_category",
        "node_type_category",
        "element_continuous",
        "macro_normalized",
        "incidence_node",
        "incidence_element",
        "local_slot",
        "incidence_relative",
        "natural_sign",
        "physical_edges",
        "metadata",
    )

    def __init__(
        self,
        *,
        node_continuous_dim: int = 9,
        element_continuous_dim: int = 9,
        macro_input_dim: int = 24,
        node_dim: int = 64,
        element_dim: int = 64,
        macro_dim: int = 64,
        blocks: int = 3,
        hidden_dim: int = 188,
        slot_dim: int = 8,
        use_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if blocks != 3:
            raise ValueError("Clean B3 protocol freezes exactly three alternating blocks")
        self.node_continuous_dim = int(node_continuous_dim)
        self.element_continuous_dim = int(element_continuous_dim)
        self.macro_input_dim = int(macro_input_dim)
        self.node_dim = int(node_dim)
        self.element_dim = int(element_dim)
        self.macro_dim = int(macro_dim)
        self.block_count = int(blocks)
        self.hidden_dim = int(hidden_dim)
        self.use_checkpointing = bool(use_checkpointing)

        self.mat_embedding = nn.Embedding(3, 8)
        self.node_type_embedding = nn.Embedding(2, 4)
        self.node_encoder = make_mlp(
            node_continuous_dim + 8 + 4,
            hidden_dim,
            node_dim,
        )
        self.element_encoder = make_mlp(
            element_continuous_dim, hidden_dim, element_dim
        )
        self.macro_encoder = make_mlp(
            macro_input_dim, hidden_dim, macro_dim
        )
        self.blocks = nn.ModuleList(
            [
                AlternatingNodeElementBlock(
                    node_dim,
                    element_dim,
                    macro_dim,
                    slot_dim,
                    hidden_dim,
                )
                for _ in range(blocks)
            ]
        )
        self.edge_blocks = nn.ModuleList(
            [
                PhysicalEdgeResidualBlock(node_dim, hidden_dim)
                for _ in range(blocks)
            ]
        )

        self.u_head = make_mlp(
            node_dim + macro_dim, hidden_dim, 3, layers=3
        )
        le_input_dim = element_dim + macro_dim + element_continuous_dim
        self.le_normal_head = make_mlp(
            le_input_dim, hidden_dim, 3, layers=3
        )
        self.le_shear_head = make_mlp(
            le_input_dim, hidden_dim, 3, layers=3
        )
        self.le_gate = make_mlp(
            element_dim + macro_dim, hidden_dim, 6, layers=3
        )

        # Clean normalizers are injected after the train-only scaler gate.
        self.register_buffer("u_mean", torch.zeros(3))
        self.register_buffer("u_scale", torch.ones(3))
        self.register_buffer("le_mean", torch.zeros(6))
        self.register_buffer("le_scale", torch.ones(6))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Random initialize all trainable modules without loading old weights."""

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        # Preserve the stable small-displacement initialization used in V21.
        u_final = [m for m in self.u_head.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.normal_(u_final.weight, mean=0.0, std=1.0e-4)
        nn.init.zeros_(u_final.bias)
        gate_final = [
            m for m in self.le_gate.modules() if isinstance(m, nn.Linear)
        ][-1]
        nn.init.zeros_(gate_final.weight)
        nn.init.constant_(gate_final.bias, -2.0)

    @torch.no_grad()
    def set_normalizers(
        self,
        normalizers: Mapping[str, Tensor],
    ) -> None:
        required = ("u_mean", "u_scale", "le_mean", "le_scale")
        missing = [name for name in required if name not in normalizers]
        if missing:
            raise KeyError(f"missing clean B3 normalizers: {missing}")
        for name in required:
            target = getattr(self, name)
            value = torch.as_tensor(
                normalizers[name], dtype=target.dtype, device=target.device
            ).reshape_as(target)
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} contains NaN/Inf")
            if name.endswith("_scale") and not bool((value > 0).all()):
                raise ValueError(f"{name} must be strictly positive")
            target.copy_(value)

    def denormalize_u(self, u_norm: Tensor) -> Tensor:
        return u_norm * self.u_scale.view(1, 3) + self.u_mean.view(1, 3)

    def denormalize_le(self, le_norm: Tensor) -> Tensor:
        return le_norm * self.le_scale.view(1, 6) + self.le_mean.view(1, 6)

    def _validate_graph(self, graph: Any) -> None:
        missing = [
            name for name in self.REQUIRED_GRAPH_FIELDS if not hasattr(graph, name)
        ]
        if missing:
            raise ValueError(f"clean_v21_factory graph missing fields: {missing}")
        node_count = int(graph.node_continuous.shape[0])
        element_count = int(graph.element_continuous.shape[0])
        checks = [
            (
                graph.node_continuous.ndim == 2
                and graph.node_continuous.shape[1] == self.node_continuous_dim,
                "node_continuous",
            ),
            (
                graph.element_continuous.ndim == 2
                and graph.element_continuous.shape[1]
                == self.element_continuous_dim,
                "element_continuous",
            ),
            (graph.macro_normalized.numel() == self.macro_input_dim, "macro_normalized"),
            (graph.mat_category.shape == (node_count,), "mat_category"),
            (
                graph.node_type_category.shape == (node_count,),
                "node_type_category",
            ),
            (graph.incidence_node.ndim == 1, "incidence_node"),
            (
                graph.incidence_element.shape == graph.incidence_node.shape,
                "incidence_element",
            ),
            (graph.local_slot.shape == graph.incidence_node.shape, "local_slot"),
            (
                graph.incidence_relative.shape
                == (len(graph.incidence_node), 3),
                "incidence_relative",
            ),
            (
                graph.natural_sign.shape == (len(graph.incidence_node), 3),
                "natural_sign",
            ),
            (
                graph.element_continuous.shape[0] == element_count,
                "element_count",
            ),
        ]
        failures = [name for passed, name in checks if not passed]
        if failures:
            raise ValueError(f"clean B3 graph shape contract failed: {failures}")
        if graph.mat_category.dtype != torch.int64:
            raise TypeError(
                "FAIL_V60_B3_PHASE_EXACT_DOMAIN: mat_category must be int64"
            )
        if not bool(
            (
                (graph.mat_category == 0)
                | (graph.mat_category == 1)
                | (graph.mat_category == 2)
            ).all()
        ):
            raise ValueError(
                "FAIL_V60_B3_PHASE_EXACT_DOMAIN: mat_category values must "
                "be exactly {0,1,2}"
            )
        if graph.node_type_category.dtype != torch.int64:
            raise TypeError(
                "FAIL_V60_B3_NODE_TYPE_EXACT_DOMAIN: "
                "node_type_category must be int64"
            )
        if not bool(
            (
                (graph.node_type_category == 0)
                | (graph.node_type_category == 1)
            ).all()
        ):
            raise ValueError(
                "FAIL_V60_B3_NODE_TYPE_EXACT_DOMAIN: "
                "node_type_category values must be exactly {0,1}"
            )
        assert_explicit_bidirectional_physical_edges(
            graph.physical_edges, graph.metadata
        )

    def _maybe_checkpoint(self, module: nn.Module, *arguments: Any):
        if not (self.training and self.use_checkpointing):
            return module(*arguments)
        from torch.utils.checkpoint import checkpoint

        return checkpoint(module, *arguments, use_reentrant=False)

    def forward(
        self,
        graph: Any,
    ) -> Dict[str, Tensor]:
        self._validate_graph(graph)
        mat_embedding = self.mat_embedding(graph.mat_category)
        node_type_embedding = self.node_type_embedding(
            graph.node_type_category
        )
        node_h = self.node_encoder(
            torch.cat(
                [
                    graph.node_continuous,
                    mat_embedding,
                    node_type_embedding,
                ],
                dim=-1,
            )
        )
        element_h = self.element_encoder(graph.element_continuous)
        macro_h = self.macro_encoder(graph.macro_normalized.reshape(-1))
        orientation_a1a2 = graph.element_continuous[:, 3:9]
        for block, edge_block in zip(self.blocks, self.edge_blocks):
            node_h, element_h = self._maybe_checkpoint(
                block,
                node_h,
                element_h,
                macro_h,
                graph.incidence_node.long(),
                graph.incidence_element.long(),
                graph.local_slot.long(),
                graph.incidence_relative,
                graph.natural_sign,
                orientation_a1a2,
            )
            node_h = self._maybe_checkpoint(
                edge_block,
                node_h,
                graph.node_continuous,
                graph.physical_edges.long(),
            )

        macro_node = macro_h.view(1, -1).expand(node_h.shape[0], -1)
        macro_element = macro_h.view(1, -1).expand(element_h.shape[0], -1)
        u_norm = self.u_head(torch.cat([node_h, macro_node], dim=-1))

        le_input = torch.cat(
            [
                element_h,
                macro_element,
                graph.element_continuous,
            ],
            dim=-1,
        )
        le_direct = torch.cat(
            [self.le_normal_head(le_input), self.le_shear_head(le_input)],
            dim=-1,
        )
        gate = torch.sigmoid(
            self.le_gate(
                torch.cat([element_h, macro_element], dim=-1)
            )
        )
        # Learned bounded attenuation replaces the former interpolation toward
        # an Hkin input.  No constant-zero feature or corresponding input
        # weight exists in this formulation.
        le_elem_norm = (1.0 - gate) * le_direct
        le_node_norm = element_to_node_mean(
            le_elem_norm,
            graph.incidence_node.long(),
            graph.incidence_element.long(),
            node_h.shape[0],
        )
        return {
            "U_norm": u_norm,
            "LE_node_norm": le_node_norm,
            "LE_elem_norm": le_elem_norm,
            "node_h": node_h,
        }

    def parameter_report(self) -> dict[str, Any]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        breakdown: "OrderedDict[str, int]" = OrderedDict()
        modules = (
            "mat_embedding",
            "node_type_embedding",
            "node_encoder",
            "element_encoder",
            "macro_encoder",
            "blocks",
            "edge_blocks",
            "u_head",
            "le_normal_head",
            "le_shear_head",
            "le_gate",
        )
        for name in modules:
            breakdown[name] = sum(
                parameter.numel()
                for parameter in getattr(self, name).parameters()
            )
        buffers = {
            name: {
                "shape": list(buffer.shape),
                "numel": int(buffer.numel()),
                "trainable": False,
            }
            for name, buffer in self.named_buffers()
        }
        return {
            "model_name": "CleanB3ULE",
            "initialization": "RANDOM_ONLY_NO_HISTORICAL_CHECKPOINT",
            "total_parameters": int(total),
            "trainable_parameters": int(trainable),
            "non_trainable_parameters": int(total - trainable),
            "parameter_breakdown": breakdown,
            "buffers": buffers,
            "alternating_blocks": self.block_count,
            "physical_edge_blocks": len(self.edge_blocks),
            "physical_edge_contract": PHYSICAL_EDGE_CONTRACT,
            "formal_graph_execution": "PHYSICAL_EDGE_ONLY",
            "contains_pbc_parameter_module": False,
            "consumes_pbc_graph_tensors": False,
            "normalization_depth": 1,
            "formal_forward_computes_hkin": False,
            "hkin_feature": "ABSENT_NO_ZERO_INPUT_WEIGHTS",
            "contains_stress_head": False,
            "contains_sdv_head": False,
            "uses_frame_or_stage_input": False,
            "output_keys": [
                "U_norm",
                "LE_node_norm",
                "LE_elem_norm",
                "node_h",
            ],
        }


__all__ = [
    "AlternatingNodeElementBlock",
    "CleanB3ULE",
    "PhysicalEdgeResidualBlock",
    "element_to_node_mean",
    "index_mean",
    "make_mlp",
]
