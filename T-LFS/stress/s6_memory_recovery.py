"""Memory-safe execution layer for resuming the frozen clean S6 model.

This module deliberately does *not* modify ``CleanExactS6Config``, model
parameters, buffers, losses, sampling, or checkpoint configuration.  It only
recomputes each residual processor block during backward via non-reentrant
activation checkpointing.  Evaluation bypasses checkpointing, so the frozen
inference path remains the original ``CLEAN_EXACT_S6_V1`` computation.

The layer lives outside the original frozen source so the historical sequence
identity can remain intact.  It is used only by the audited recovery launcher
after the Windows/WDDM VRAM-thrashing incident of 2026-08-03/04.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from clean_exact_s6_model import CleanExactS6, CleanExactS6Config


EXECUTION_POLICY = "S6_NONREENTRANT_PROCESSOR_ACTIVATION_CHECKPOINT_V1"


class MemorySafeCleanExactS6(CleanExactS6):
    """State-dict-compatible S6 model with training-only recomputation."""

    execution_policy = EXECUTION_POLICY

    def __init__(
        self,
        *,
        s_mean: Tensor | np.ndarray,
        s_scale: Tensor | np.ndarray,
        config: Optional[CleanExactS6Config] = None,
        initialization_seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            s_mean=s_mean,
            s_scale=s_scale,
            config=config,
            initialization_seed=initialization_seed,
        )
        # This is intentionally an execution attribute, not a parameter,
        # buffer, or serialized architecture/config field.
        self.use_activation_checkpointing = True

    def _run_processor_block(
        self,
        block: torch.nn.Module,
        node_h: Tensor,
        edge_h: Tensor,
        edges: Tensor,
        macro_h: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if not (self.training and self.use_activation_checkpointing):
            return block(node_h, edge_h, edges, macro_h)
        return checkpoint(
            block,
            node_h,
            edge_h,
            edges,
            macro_h,
            use_reentrant=False,
            preserve_rng_state=True,
        )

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
            node_h, edge_h = self._run_processor_block(
                block, node_h, edge_h, edges, macro_h
            )
        s6_norm = self.stress_decoder(
            torch.cat(
                [node_h, macro_h.expand(node_h.shape[0], -1)], dim=-1
            )
        )
        if s6_norm.shape != (node.shape[0], 6):
            raise RuntimeError(f"invalid S6 output shape {tuple(s6_norm.shape)}")
        if not torch.isfinite(s6_norm).all():
            raise FloatingPointError("S6_norm contains NaN/Inf")
        return s6_norm


def create_memory_safe_clean_exact_s6(
    *,
    seed: int,
    s_mean: Tensor | np.ndarray,
    s_scale: Tensor | np.ndarray,
    config: Optional[CleanExactS6Config] = None,
) -> MemorySafeCleanExactS6:
    """Create the recovery model with the original deterministic init policy."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        model = MemorySafeCleanExactS6(
            s_mean=s_mean,
            s_scale=s_scale,
            config=config,
            initialization_seed=int(seed),
        )
    return model

