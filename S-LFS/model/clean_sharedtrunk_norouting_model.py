"""Clean parameter-matched shared-trunk baseline for V60.

One node/element/physical-edge message-passing trunk is shared by every
learned task.  Task-specific modules after the trunk are semantic output
heads only.  No router, expert selector, task identifier, historical
checkpoint, truth-LE input, or dummy parameter exists in this model.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Dict, Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F


ARCHITECTURE_NAME = "CleanSharedTrunk_NoRouting_seed20260727"
PHYSICAL_EDGE_CONTRACT = (
    "AUTHORITATIVE_UNDIRECTED_CANONICAL_TO_EXPLICIT_BIDIRECTIONAL_V1"
)


def make_mlp(input_dim: int, hidden_dim: int, output_dim: int, *, layers: int = 2) -> nn.Sequential:
    modules = [nn.Linear(input_dim, hidden_dim), nn.SiLU()]
    for _ in range(max(0, layers - 2)):
        modules.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
    modules.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*modules)


def index_mean(messages: Tensor, index: Tensor, count: int) -> Tensor:
    accumulator_dtype = (
        torch.float32 if messages.dtype in (torch.float16, torch.bfloat16) else messages.dtype
    )
    result = torch.zeros(
        (count, messages.shape[-1]), dtype=accumulator_dtype, device=messages.device
    )
    result.index_add_(0, index, messages.to(dtype=accumulator_dtype))
    degree = torch.bincount(index, minlength=count).to(dtype=accumulator_dtype)
    return (result / degree.clamp_min_(1.0)[:, None]).to(dtype=messages.dtype)


def element_to_node_mean(
    element_values: Tensor,
    incidence_node: Tensor,
    incidence_element: Tensor,
    node_count: int,
) -> Tensor:
    return index_mean(element_values[incidence_element], incidence_node, node_count)


def assert_physical_edges(edges: Tensor, metadata: Mapping[str, Any]) -> None:
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] <= 0 or edges.shape[1] % 2:
        raise ValueError("FAIL_P1_PHYSICAL_EDGE_SHAPE")
    half = edges.shape[1] // 2
    if not torch.equal(edges[:, half:], edges[:, :half].flip(0)):
        raise ValueError("FAIL_P1_PHYSICAL_EDGE_REVERSE_HALF")
    if bool((edges[0] == edges[1]).any()):
        raise ValueError("FAIL_P1_PHYSICAL_EDGE_SELF_LOOP")
    if metadata.get("physical_edge_contract") != PHYSICAL_EDGE_CONTRACT:
        raise ValueError("FAIL_P1_PHYSICAL_EDGE_CONTRACT")


class AlternatingSharedBlock(nn.Module):
    def __init__(self, latent_dim: int, macro_dim: int, hidden_dim: int, slot_dim: int) -> None:
        super().__init__()
        self.slot_embedding = nn.Embedding(8, slot_dim)
        self.node_norm = nn.LayerNorm(latent_dim)
        self.element_norm = nn.LayerNorm(latent_dim)
        self.element_film = nn.Linear(macro_dim, 2 * latent_dim)
        self.node_film = nn.Linear(macro_dim, 2 * latent_dim)
        self.ne_message = make_mlp(
            latent_dim + slot_dim + 3 + 3 + macro_dim, hidden_dim, latent_dim
        )
        self.element_update = make_mlp(2 * latent_dim, hidden_dim, latent_dim)
        self.en_message = make_mlp(latent_dim + slot_dim + 3 + 6, hidden_dim, latent_dim)
        self.node_update = make_mlp(2 * latent_dim, hidden_dim, latent_dim)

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
    ):
        slot_h = self.slot_embedding(local_slot)
        macro_incidence = macro_h.view(1, -1).expand(incidence_node.numel(), -1)
        ne = self.ne_message(
            torch.cat(
                [
                    self.node_norm(node_h)[incidence_node], slot_h,
                    incidence_relative, natural_sign, macro_incidence,
                ], dim=-1,
            )
        )
        aggregate_element = ne.new_zeros(element_h.shape)
        aggregate_element.index_add_(0, incidence_element, ne)
        aggregate_element = aggregate_element / math.sqrt(8.0)
        element_scale, element_shift = self.element_film(macro_h).chunk(2, dim=-1)
        conditioned_element = self.element_norm(element_h) * (1.0 + element_scale) + element_shift
        element_h = element_h + self.element_update(
            torch.cat([conditioned_element, aggregate_element], dim=-1)
        )
        en = self.en_message(
            torch.cat(
                [
                    self.element_norm(element_h)[incidence_element], slot_h,
                    -incidence_relative, orientation_a1a2[incidence_element],
                ], dim=-1,
            )
        )
        aggregate_node = index_mean(en, incidence_node, node_h.shape[0])
        node_scale, node_shift = self.node_film(macro_h).chunk(2, dim=-1)
        conditioned_node = self.node_norm(node_h) * (1.0 + node_scale) + node_shift
        node_h = node_h + self.node_update(
            torch.cat([conditioned_node, aggregate_node], dim=-1)
        )
        return node_h, element_h


class SharedPhysicalEdgeBlock(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(latent_dim)
        self.message = make_mlp(2 * latent_dim + 3, hidden_dim, latent_dim)
        self.update = make_mlp(2 * latent_dim, hidden_dim, latent_dim)

    def forward(self, node_h: Tensor, node_geometry: Tensor, edges: Tensor) -> Tensor:
        source, target = edges[0], edges[1]
        normalized = self.norm(node_h)
        relative = node_geometry[target, :3] - node_geometry[source, :3]
        messages = self.message(
            torch.cat([normalized[source], normalized[target], relative], dim=-1)
        )
        aggregate = index_mean(messages, target, node_h.shape[0])
        return node_h + self.update(torch.cat([normalized, aggregate], dim=-1))


class CleanSharedTrunkNoRouting(nn.Module):
    OUTPUT_KEYS = (
        "U_norm", "LE_node_norm", "LE_elem_norm", "S6_norm",
        "sdv14_graph_onset_logit", "sdv14_node_active_logit",
        "sdv14_positive_magnitude_raw", "sdv14_positive_magnitude",
        "sdv14_continuous", "sdv15_graph_onset_logit",
        "sdv15_node_active_logit", "sdv15_severity_hotspot_score",
        "shared_node_h", "shared_element_h", "c2_node_h",
    )

    def __init__(
        self,
        *,
        latent_dim: int,
        hidden_dim: int,
        c2_adapter_dim: int = 80,
        c2_hidden_dim: int = 112,
        blocks: int = 3,
        slot_dim: int = 8,
        use_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if blocks != 3:
            raise ValueError("P1 freezes exactly three shared message-passing blocks")
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.macro_dim = int(latent_dim)
        self.c2_adapter_dim = int(c2_adapter_dim)
        self.c2_hidden_dim = int(c2_hidden_dim)
        self.block_count = int(blocks)
        self.use_checkpointing = bool(use_checkpointing)

        self.mat_embedding = nn.Embedding(3, 8)
        self.node_type_embedding = nn.Embedding(2, 4)
        self.node_encoder = make_mlp(9 + 8 + 4, hidden_dim, latent_dim)
        self.element_encoder = make_mlp(9, hidden_dim, latent_dim)
        self.macro_encoder = make_mlp(24, hidden_dim, self.macro_dim)
        self.shared_blocks = nn.ModuleList(
            [AlternatingSharedBlock(latent_dim, self.macro_dim, hidden_dim, slot_dim) for _ in range(blocks)]
        )
        self.shared_edge_blocks = nn.ModuleList(
            [SharedPhysicalEdgeBlock(latent_dim, hidden_dim) for _ in range(blocks)]
        )

        node_head_input = latent_dim + self.macro_dim
        element_head_input = latent_dim + self.macro_dim + 9
        self.u_head = make_mlp(node_head_input, hidden_dim, 3, layers=3)
        self.le_normal_head = make_mlp(element_head_input, hidden_dim, 3, layers=3)
        self.le_shear_head = make_mlp(element_head_input, hidden_dim, 3, layers=3)
        self.le_gate = make_mlp(latent_dim + self.macro_dim, hidden_dim, 6, layers=3)
        self.s6_head = make_mlp(node_head_input, hidden_dim, 6, layers=3)

        c2_input = latent_dim + 6 + 9 + 8 + 4 + self.macro_dim
        self.c2_adapter = make_mlp(c2_input, c2_hidden_dim, c2_adapter_dim, layers=3)
        c2_node_input = c2_adapter_dim + self.macro_dim
        c2_graph_input = 2 * c2_adapter_dim + self.macro_dim
        self.sdv14_graph_onset_head = make_mlp(c2_graph_input, c2_hidden_dim, 1, layers=3)
        self.sdv14_node_active_head = make_mlp(c2_node_input, c2_hidden_dim, 1, layers=3)
        self.sdv14_positive_magnitude_head = make_mlp(c2_node_input, c2_hidden_dim, 1, layers=3)
        self.sdv15_graph_onset_head = make_mlp(c2_graph_input, c2_hidden_dim, 1, layers=3)
        self.sdv15_node_active_head = make_mlp(c2_node_input, c2_hidden_dim, 1, layers=3)
        self.sdv15_severity_hotspot_head = make_mlp(c2_node_input, c2_hidden_dim, 1, layers=3)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        u_final = [m for m in self.u_head.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.normal_(u_final.weight, mean=0.0, std=1.0e-4)
        magnitude_final = [m for m in self.sdv14_positive_magnitude_head.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.normal_(magnitude_final.weight, mean=0.0, std=1.0e-4)
        nn.init.constant_(magnitude_final.bias, -6.0)
        gate_final = [m for m in self.le_gate.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(gate_final.weight)
        nn.init.constant_(gate_final.bias, -2.0)

    def _checkpoint(self, module: nn.Module, *args: Any):
        if not (self.training and self.use_checkpointing):
            return module(*args)
        from torch.utils.checkpoint import checkpoint
        return checkpoint(module, *args, use_reentrant=False)

    def _validate_graph(self, graph: Any) -> None:
        required = (
            "node_continuous", "element_continuous", "macro_normalized",
            "mat_category", "node_type_category", "incidence_node",
            "incidence_element", "local_slot", "incidence_relative",
            "natural_sign", "physical_edges", "metadata",
        )
        missing = [name for name in required if not hasattr(graph, name)]
        if missing:
            raise ValueError("P1 graph missing fields: %s" % missing)
        n = graph.node_continuous.shape[0]
        if graph.node_continuous.shape != (n, 9) or graph.element_continuous.ndim != 2 or graph.element_continuous.shape[1] != 9:
            raise ValueError("FAIL_P1_GRAPH_FEATURE_SHAPE")
        if graph.macro_normalized.numel() != 24:
            raise ValueError("FAIL_P1_MACRO_SHAPE")
        if graph.mat_category.dtype != torch.int64 or not bool(torch.isin(graph.mat_category, graph.mat_category.new_tensor([0, 1, 2])).all()):
            raise ValueError("FAIL_P1_MAT_CATEGORY")
        if graph.node_type_category.dtype != torch.int64 or not bool(torch.isin(graph.node_type_category, graph.node_type_category.new_tensor([0, 1])).all()):
            raise ValueError("FAIL_P1_NODE_TYPE")
        assert_physical_edges(graph.physical_edges, graph.metadata)

    def forward(self, graph: Any) -> Dict[str, Tensor]:
        self._validate_graph(graph)
        mat_h = self.mat_embedding(graph.mat_category)
        node_type_h = self.node_type_embedding(graph.node_type_category)
        node_h = self.node_encoder(torch.cat([graph.node_continuous, mat_h, node_type_h], dim=-1))
        element_h = self.element_encoder(graph.element_continuous)
        macro_h = self.macro_encoder(graph.macro_normalized.reshape(-1))
        orientation = graph.element_continuous[:, 3:9]
        for block, edge_block in zip(self.shared_blocks, self.shared_edge_blocks):
            node_h, element_h = self._checkpoint(
                block, node_h, element_h, macro_h,
                graph.incidence_node.long(), graph.incidence_element.long(),
                graph.local_slot.long(), graph.incidence_relative,
                graph.natural_sign, orientation,
            )
            node_h = self._checkpoint(
                edge_block, node_h, graph.node_continuous, graph.physical_edges.long()
            )

        macro_node = macro_h.view(1, -1).expand(node_h.shape[0], -1)
        macro_element = macro_h.view(1, -1).expand(element_h.shape[0], -1)
        u_norm = self.u_head(torch.cat([node_h, macro_node], dim=-1))
        le_input = torch.cat([element_h, macro_element, graph.element_continuous], dim=-1)
        le_direct = torch.cat([self.le_normal_head(le_input), self.le_shear_head(le_input)], dim=-1)
        le_gate = torch.sigmoid(self.le_gate(torch.cat([element_h, macro_element], dim=-1)))
        le_elem_norm = (1.0 - le_gate) * le_direct
        le_node_norm = element_to_node_mean(
            le_elem_norm, graph.incidence_node.long(), graph.incidence_element.long(), node_h.shape[0]
        )
        s6_norm = self.s6_head(torch.cat([node_h, macro_node], dim=-1))

        # Same-forward predicted LE is consumed directly.  Truth LE is not an
        # argument and there is no detach: joint-task gradients reach the one
        # shared trunk, which is the formulation being tested.
        c2_node_h = self.c2_adapter(
            torch.cat([node_h, le_node_norm, graph.node_continuous, mat_h, node_type_h, macro_node], dim=-1)
        )
        resin = graph.mat_category.long() < 2
        if not bool(resin.any()):
            raise ValueError("FAIL_P1_NO_RESIN_PROJECTED_NODES")
        graph_mean = c2_node_h[resin].mean(dim=0, keepdim=True)
        graph_max = c2_node_h[resin].max(dim=0, keepdim=True).values
        graph_features = torch.cat([graph_mean, graph_max, macro_h.view(1, -1)], dim=-1)
        node_features = torch.cat([c2_node_h, macro_node], dim=-1)
        sdv14_node_logit = self.sdv14_node_active_head(node_features)
        magnitude_raw = self.sdv14_positive_magnitude_head(node_features)
        magnitude = F.softplus(magnitude_raw)
        output = {
            "U_norm": u_norm,
            "LE_node_norm": le_node_norm,
            "LE_elem_norm": le_elem_norm,
            "S6_norm": s6_norm,
            "sdv14_graph_onset_logit": self.sdv14_graph_onset_head(graph_features),
            "sdv14_node_active_logit": sdv14_node_logit,
            "sdv14_positive_magnitude_raw": magnitude_raw,
            "sdv14_positive_magnitude": magnitude,
            "sdv14_continuous": torch.sigmoid(sdv14_node_logit) * magnitude,
            "sdv15_graph_onset_logit": self.sdv15_graph_onset_head(graph_features),
            "sdv15_node_active_logit": self.sdv15_node_active_head(node_features),
            "sdv15_severity_hotspot_score": self.sdv15_severity_hotspot_head(node_features),
            "shared_node_h": node_h,
            "shared_element_h": element_h,
            "c2_node_h": c2_node_h,
        }
        if tuple(output) != self.OUTPUT_KEYS:
            raise RuntimeError("FAIL_P1_OUTPUT_KEY_ORDER")
        if not all(bool(torch.isfinite(value).all()) for value in output.values()):
            raise FloatingPointError("FAIL_P1_NONFINITE_OUTPUT")
        return output

    def parameter_report(self) -> Dict[str, Any]:
        total = int(sum(p.numel() for p in self.parameters()))
        trainable = int(sum(p.numel() for p in self.parameters() if p.requires_grad))
        groups = OrderedDict()
        for name in (
            "mat_embedding", "node_type_embedding", "node_encoder", "element_encoder",
            "macro_encoder", "shared_blocks", "shared_edge_blocks", "u_head",
            "le_normal_head", "le_shear_head", "le_gate", "s6_head", "c2_adapter",
            "sdv14_graph_onset_head", "sdv14_node_active_head",
            "sdv14_positive_magnitude_head", "sdv15_graph_onset_head",
            "sdv15_node_active_head", "sdv15_severity_hotspot_head",
        ):
            groups[name] = int(sum(p.numel() for p in getattr(self, name).parameters()))
        return {
            "architecture_name": ARCHITECTURE_NAME,
            "total_parameters": total,
            "trainable_parameters": trainable,
            "non_trainable_parameters": total - trainable,
            "parameter_breakdown": groups,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "shared_message_passing_blocks": self.block_count,
            "specialized_message_passing_blocks": 0,
            "router_parameters": 0,
            "dummy_parameters": 0,
            "truth_le_input": False,
            "predicted_le_source": "same_forward_LE_node_norm",
        }


__all__ = ["ARCHITECTURE_NAME", "CleanSharedTrunkNoRouting"]
