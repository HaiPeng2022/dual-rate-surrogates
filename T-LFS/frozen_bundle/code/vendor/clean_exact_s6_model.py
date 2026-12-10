"""CLEAN_EXACT_S6_V1: random-initialized, stress-only graph surrogate.

This is a clean V60 architecture, not a reproduction of the historical
warm-started Exact V8 checkpoint.  It predicts only normalized S6. Mises must
be derived outside the model from denormalized S6.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch
from torch import Tensor, nn


ARCHITECTURE_NAME = "CLEAN_EXACT_S6_V1"
OUTPUT_COMPONENTS = ("S11", "S22", "S33", "S12", "S13", "S23")
FORBIDDEN_OUTPUT_NAMES = (
    "U",
    "LE",
    "MISES",
    "SDV",
    "DISPLACEMENT",
    "STRAIN",
    "DAMAGE",
)
RANDOM_INITIALIZATION_POLICY = "RANDOM_INIT_NO_WARM_START"
PHYSICAL_EDGE_CONTRACT = (
    "AUTHORITATIVE_UNDIRECTED_CANONICAL_TO_EXPLICIT_BIDIRECTIONAL_V1"
)


def assert_explicit_bidirectional_physical_edges(
    physical_edges: Tensor,
    metadata: Optional[Mapping[str, Any]] = None,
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
    if metadata is not None:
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


@dataclass(frozen=True)
class CleanExactS6Config:
    node_dim: int = 9
    edge_dim: int = 4
    macro_dim: int = 24
    hidden_dim: int = 136
    processor_blocks: int = 3
    output_dim: int = 6
    mat_embedding_dim: int = 8
    node_type_embedding_dim: int = 4
    # CleanV21Factory already expands canonical undirected edges exactly once.
    edges_are_directed: bool = True

    def validate(self) -> None:
        expected = {
            "node_dim": 9,
            "edge_dim": 4,
            "macro_dim": 24,
            "hidden_dim": 136,
            "processor_blocks": 3,
            "output_dim": 6,
            "mat_embedding_dim": 8,
            "node_type_embedding_dim": 4,
        }
        for name, value in expected.items():
            if int(getattr(self, name)) != value:
                raise ValueError(
                    f"{ARCHITECTURE_NAME} requires {name}={value}, "
                    f"got {getattr(self, name)}"
                )
        if self.edges_are_directed is not True:
            raise ValueError(
                "CLEAN_EXACT_S6_V1 requires pre-expanded bidirectional "
                "physical edges; duplicate reverse expansion is forbidden"
            )


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class ResidualPhysicalEdgeBlock(nn.Module):
    """One residual edge-update/message/node-update block."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        h = int(hidden_dim)
        self.edge_update = _mlp(4 * h, h, h)
        self.edge_norm = nn.LayerNorm(h)
        self.message = _mlp(4 * h, h, h)
        self.node_update = _mlp(3 * h, h, h)
        self.node_norm = nn.LayerNorm(h)

    def forward(
        self,
        node_h: Tensor,
        edge_h: Tensor,
        edge_index: Tensor,
        macro_h: Tensor,
    ) -> tuple[Tensor, Tensor]:
        source, target = edge_index[0], edge_index[1]
        global_edge = macro_h.expand(edge_h.shape[0], -1)
        edge_delta = self.edge_update(
            torch.cat(
                [edge_h, node_h[source], node_h[target], global_edge],
                dim=-1,
            )
        )
        edge_h = self.edge_norm(edge_h + edge_delta)
        message = self.message(
            torch.cat(
                [node_h[source], node_h[target], edge_h, global_edge],
                dim=-1,
            )
        )
        # ``autocast`` may produce FP16/BF16 messages while residual node
        # states remain FP32.  ``index_add_`` requires identical dtypes, and
        # low-precision scatter accumulation is unnecessarily fragile.  Use
        # an FP32 accumulator for low-precision messages, then restore the
        # residual-state dtype after the mean.
        accumulator_dtype = (
            torch.float32
            if message.dtype in (torch.float16, torch.bfloat16)
            else message.dtype
        )
        aggregate = torch.zeros(
            (node_h.shape[0], message.shape[-1]),
            dtype=accumulator_dtype,
            device=message.device,
        )
        aggregate.index_add_(
            0, target, message.to(dtype=accumulator_dtype)
        )
        degree = torch.zeros(
            node_h.shape[0],
            dtype=accumulator_dtype,
            device=message.device,
        )
        degree.index_add_(
            0,
            target,
            torch.ones(
                target.shape[0],
                dtype=accumulator_dtype,
                device=message.device,
            ),
        )
        aggregate = (
            aggregate / degree.clamp_min(1.0).unsqueeze(-1)
        ).to(dtype=node_h.dtype)
        global_node = macro_h.expand(node_h.shape[0], -1)
        node_delta = self.node_update(
            torch.cat([node_h, aggregate, global_node], dim=-1)
        )
        node_h = self.node_norm(node_h + node_delta)
        return node_h, edge_h


class CleanExactS6(nn.Module):
    """Single-branch graph model producing only ``S6_norm [N,6]``."""

    def __init__(
        self,
        *,
        s_mean: Tensor | np.ndarray,
        s_scale: Tensor | np.ndarray,
        config: Optional[CleanExactS6Config] = None,
        initialization_seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.config = config or CleanExactS6Config()
        self.config.validate()
        self.architecture_name = ARCHITECTURE_NAME
        self.initialization_policy = RANDOM_INITIALIZATION_POLICY
        self.initialization_seed = (
            None if initialization_seed is None else int(initialization_seed)
        )

        h = self.config.hidden_dim
        self.macro_encoder = _mlp(self.config.macro_dim, h, h)
        self.mat_embedding = nn.Embedding(3, self.config.mat_embedding_dim)
        self.node_type_embedding = nn.Embedding(
            2, self.config.node_type_embedding_dim
        )
        self.node_encoder = _mlp(
            self.config.node_dim
            + self.config.mat_embedding_dim
            + self.config.node_type_embedding_dim
            + h,
            h,
            h,
        )
        self.edge_encoder = _mlp(self.config.edge_dim + h, h, h)
        self.processor = nn.ModuleList(
            ResidualPhysicalEdgeBlock(h)
            for _ in range(self.config.processor_blocks)
        )
        self.stress_decoder = _mlp(h + h, h, self.config.output_dim)

        mean = torch.as_tensor(s_mean, dtype=torch.float32).reshape(-1)
        scale = torch.as_tensor(s_scale, dtype=torch.float32).reshape(-1)
        if mean.shape != (6,) or scale.shape != (6,):
            raise ValueError("S scaler mean/scale must each have shape [6]")
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all():
            raise ValueError("S scaler buffers contain NaN/Inf")
        if torch.any(scale <= 0):
            raise ValueError("S scaler scale must be strictly positive")
        self.register_buffer("s_mean", mean.clone())
        self.register_buffer("s_scale", scale.clone())

    @staticmethod
    def build_physical_edge_attr(
        coordinates: Tensor,
        physical_edge_index: Tensor,
    ) -> Tensor:
        """Build normalized relative XYZ and distance for physical edges."""
        coordinates = coordinates.float()
        if coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError("coordinates must be [N,3]")
        if physical_edge_index.ndim != 2 or physical_edge_index.shape[0] != 2:
            raise ValueError("physical_edge_index must be [2,E]")
        minimum = coordinates.min(dim=0).values
        maximum = coordinates.max(dim=0).values
        span = (maximum - minimum).clamp_min(1.0e-12)
        source, target = physical_edge_index.long()
        delta = (coordinates[target] - coordinates[source]) / span
        distance = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
        return torch.cat([delta, distance], dim=1)

    def _validate_inputs(
        self,
        node_continuous: Tensor,
        mat_category: Tensor,
        node_type_category: Tensor,
        physical_edge_index: Tensor,
        edge_attr: Tensor,
        macro_clean_norm: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        node = node_continuous
        mat = mat_category
        node_type = node_type_category
        edges = physical_edge_index
        edge = edge_attr
        macro = macro_clean_norm
        if node.ndim != 2 or node.shape[1] != self.config.node_dim:
            raise ValueError(
                f"node_continuous must be [N,{self.config.node_dim}], got {tuple(node.shape)}"
            )
        if mat is None or mat.shape != (node.shape[0],):
            raise ValueError("mat_category is required and must be [N]")
        if node_type is None or node_type.shape != (node.shape[0],):
            raise ValueError("node_type_category is required and must be [N]")
        if mat.dtype != torch.int64 or node_type.dtype != torch.int64:
            raise TypeError("mat_category and node_type_category must be int64")
        if int(mat.min()) < 0 or int(mat.max()) > 2:
            raise ValueError("mat_category values must be in {0,1,2}")
        if int(node_type.min()) < 0 or int(node_type.max()) > 1:
            raise ValueError("node_type_category values must be in {0,1}")
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError(f"physical_edge_index must be [2,E], got {tuple(edges.shape)}")
        if edges.dtype != torch.int64:
            edges = edges.long()
        if edge.ndim != 2 or edge.shape != (edges.shape[1], self.config.edge_dim):
            raise ValueError(
                f"edge_attr must be [E,{self.config.edge_dim}], got {tuple(edge.shape)}"
            )
        if macro.ndim == 2 and macro.shape[0] == 1:
            macro = macro.reshape(-1)
        if macro.shape != (self.config.macro_dim,):
            raise ValueError(
                f"macro_clean_norm must be [{self.config.macro_dim}], got {tuple(macro.shape)}"
            )
        if edges.numel() == 0:
            raise ValueError("physical_edge_index is empty")
        if int(edges.min()) < 0 or int(edges.max()) >= node.shape[0]:
            raise ValueError("physical_edge_index contains an out-of-range node")
        assert_explicit_bidirectional_physical_edges(edges)
        for name, value in (
            ("node_continuous", node),
            ("edge_attr", edge),
            ("macro_clean_norm", macro),
        ):
            if not torch.is_floating_point(value) or not torch.isfinite(value).all():
                raise ValueError(f"{name} must be a finite floating tensor")
        return node, mat, node_type, edges, edge, macro

    @staticmethod
    def _reverse_edge_attr(edge_attr: Tensor) -> Tensor:
        reverse = edge_attr.clone()
        reverse[:, :3] = -reverse[:, :3]
        return reverse

    def forward(
        self,
        node_continuous: Tensor,
        mat_category: Tensor,
        node_type_category: Tensor,
        physical_edge_index: Tensor,
        edge_attr: Tensor,
        macro_clean_norm: Tensor,
    ) -> Tensor:
        node, mat, node_type, edges, edge, macro = self._validate_inputs(
            node_continuous,
            mat_category,
            node_type_category,
            physical_edge_index,
            edge_attr,
            macro_clean_norm,
        )
        macro_h = self.macro_encoder(macro)
        mat_h = self.mat_embedding(mat)
        node_type_h = self.node_type_embedding(node_type)
        node_h = self.node_encoder(
            torch.cat(
                [
                    node,
                    mat_h,
                    node_type_h,
                    macro_h.expand(node.shape[0], -1),
                ],
                dim=-1,
            )
        )
        edge_h = self.edge_encoder(
            torch.cat([edge, macro_h.expand(edge.shape[0], -1)], dim=-1)
        )
        for block in self.processor:
            node_h, edge_h = block(node_h, edge_h, edges, macro_h)
        s6_norm = self.stress_decoder(
            torch.cat([node_h, macro_h.expand(node_h.shape[0], -1)], dim=-1)
        )
        if s6_norm.shape != (node.shape[0], 6):
            raise RuntimeError(f"invalid S6 output shape {tuple(s6_norm.shape)}")
        if not torch.isfinite(s6_norm).all():
            raise FloatingPointError("S6_norm contains NaN/Inf")
        return s6_norm

    def forward_graph(
        self,
        graph: Any,
        edge_attr: Optional[Tensor] = None,
    ) -> Tensor:
        """Convenience entry for a ``CleanV21Sample.graph`` object."""
        metadata = getattr(graph, "metadata", None)
        if metadata is not None:
            assert_explicit_bidirectional_physical_edges(
                graph.physical_edges, metadata
            )
        if edge_attr is None:
            edge_attr = self.build_physical_edge_attr(
                graph.coordinates, graph.physical_edges
            )
        return self(
            graph.node_continuous,
            graph.mat_category,
            graph.node_type_category,
            graph.physical_edges,
            edge_attr,
            graph.macro_normalized,
        )

    def denormalize(self, s6_norm: Tensor) -> Tensor:
        if s6_norm.ndim != 2 or s6_norm.shape[1] != 6:
            raise ValueError("s6_norm must be [N,6]")
        if not torch.isfinite(s6_norm).all():
            raise ValueError("s6_norm contains NaN/Inf")
        return s6_norm * self.s_scale.to(s6_norm) + self.s_mean.to(s6_norm)

    def contract_report(self) -> Mapping[str, Any]:
        return {
            "architecture_name": ARCHITECTURE_NAME,
            "physical_edge_contract": PHYSICAL_EDGE_CONTRACT,
            "input_edges_are_explicitly_bidirectional": True,
            "model_adds_reverse_edges": False,
            "initialization_policy": self.initialization_policy,
            "initialization_seed": self.initialization_seed,
            "inputs": {
                "node_continuous": "[N,9]; live geometry only",
                "mat_category": "[N] int64; required values {0,1,2}; embedding dim 8",
                "node_type_category": "[N] int64; required values {0,1}; embedding dim 4",
                "physical_edge_index": "[2,E]",
                "edge_attr": "[E,4]; relative XYZ + distance",
                "macro_clean_norm": "[24]",
            },
            "output": {"name": "S6_norm", "shape": "[N,6]", "components": list(OUTPUT_COMPONENTS)},
            "excluded_outputs": ["U", "LE", "Mises", "SDV"],
            "mises_policy": "DERIVE_OUTSIDE_MODEL_FROM_DENORMALIZED_S6",
            "frame_stage_input": "FORBIDDEN",
            "legacy_scaler_access": False,
            "checkpoint_warm_start": False,
            "config": asdict(self.config),
        }

    def parameter_report(self) -> Mapping[str, Any]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        return {
            "architecture_name": ARCHITECTURE_NAME,
            "total_parameters": int(total),
            "trainable_parameters": int(trainable),
            "non_trainable_parameters": int(total - trainable),
            "buffer_elements": int(
                sum(buffer.numel() for buffer in self.buffers())
            ),
            "hidden_dim": int(self.config.hidden_dim),
            "processor_blocks": int(self.config.processor_blocks),
            "output_dim": 6,
        }


def create_clean_exact_s6(
    *,
    seed: int,
    s_mean: Tensor | np.ndarray,
    s_scale: Tensor | np.ndarray,
    config: Optional[CleanExactS6Config] = None,
) -> CleanExactS6:
    """Create a deterministic random initialization without warm-start state."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        model = CleanExactS6(
            s_mean=s_mean,
            s_scale=s_scale,
            config=config,
            initialization_seed=int(seed),
        )
    return model
