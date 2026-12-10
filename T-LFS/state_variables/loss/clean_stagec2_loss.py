"""Graph-balanced FP32 losses for the clean semantic Stage C2 model.

One call represents exactly one graph. Every node loss is reduced inside that
graph first; the future trainer must average returned ``loss_total`` values
across graphs. This prevents graphs with more nodes from dominating training.

All classification terms use ``binary_cross_entropy_with_logits``. No loss
takes a logarithm of a probability. Damage ranking and hotspot terms are
strictly disabled for no-damage graphs.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


DATA_CONTRACT = Path(__file__).resolve().parents[2] / "01_data_contract"
if str(DATA_CONTRACT) not in sys.path:
    sys.path.insert(0, str(DATA_CONTRACT))
from stagec2_target_schema import STAGEC2_TARGET_KEYS  # noqa: E402


NA_NO_POSITIVE_MAGNITUDE = "NA_NO_POSITIVE_MAGNITUDE_ZERO_LOSS"
NA_NO_DAMAGE_GRAPH = "NA_NO_DAMAGE_GRAPH_ZERO_LOSS"
NEGATIVE_ONLY_VALID = "NEGATIVE_ONLY_CLASSIFICATION_VALID"
ACTIVE_VALID = "ACTIVE_EVENT_VALID"
FROZEN_LOSS_WEIGHTS = {
    "sdv14_graph_onset": 1.0,
    "sdv14_node_active": 1.0,
    "sdv14_positive_magnitude": 1.0,
    "sdv14_inactive_zero": 0.25,
    "sdv15_graph_onset": 1.0,
    "sdv15_node_active": 1.0,
    "sdv15_positive_ranking": 0.50,
    "sdv15_hotspot": 0.50,
    "sdv15_negative_graph_fp": 0.25,
}
RANKING_NODE_SELECTION_POLICY = (
    "DETERMINISTIC_FULL_INDEX_SPAN_STRATIFIED_V1"
)


class StageC2LossContractError(ValueError):
    pass


def zero_from(reference: Tensor) -> Tensor:
    return reference.float().sum() * 0.0


def finite_tensor(name: str, value: Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"{name} contains NaN/Inf")


def scalar_logit(name: str, value: Tensor) -> Tensor:
    value = value.float().reshape(-1)
    if value.numel() != 1:
        raise StageC2LossContractError(f"{name} must contain one graph logit")
    finite_tensor(name, value)
    return value


def node_column(name: str, value: Tensor, node_count: int) -> Tensor:
    value = value.float().reshape(-1)
    if value.numel() != node_count:
        raise StageC2LossContractError(
            f"{name} has {value.numel()} nodes, expected {node_count}"
        )
    finite_tensor(name, value)
    return value


class CleanStageC2Loss(nn.Module):
    """Frozen weighted Stage C2 objective with external train-only statistics."""

    REQUIRED_POS_WEIGHTS = (
        "sdv14_graph",
        "sdv14_node",
        "sdv15_graph",
        "sdv15_node",
        "sdv15_hotspot",
    )

    def __init__(
        self,
        *,
        pos_weights: Mapping[str, float],
        pos_weight_cap: float = 20.0,
        sdv14_log1p_mean: float,
        sdv14_log1p_scale: float,
        smooth_l1_beta: float = 1.0,
        eps14: float = 1.0e-8,
        eps15: float = 1.0e-2,
        maximum_ranking_nodes: int = 128,
    ) -> None:
        super().__init__()
        missing = [
            name for name in self.REQUIRED_POS_WEIGHTS if name not in pos_weights
        ]
        if missing:
            raise StageC2LossContractError(
                f"missing external train-only pos_weight values: {missing}"
            )
        if not (pos_weight_cap > 0 and sdv14_log1p_scale > 0):
            raise StageC2LossContractError("pos_weight cap and SDV14 scale must be positive")
        raw: dict[str, float] = {}
        capped: dict[str, float] = {}
        for name in self.REQUIRED_POS_WEIGHTS:
            value = float(pos_weights[name])
            if not torch.isfinite(torch.tensor(value)) or value <= 0:
                raise StageC2LossContractError(f"invalid pos_weight {name}={value}")
            raw[name] = value
            capped[name] = min(value, float(pos_weight_cap))
        self.raw_pos_weights = raw
        self.capped_pos_weights = capped
        self.pos_weight_cap = float(pos_weight_cap)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.eps14 = float(eps14)
        self.eps15 = float(eps15)
        self.maximum_ranking_nodes = int(maximum_ranking_nodes)
        if self.maximum_ranking_nodes < 2:
            raise StageC2LossContractError("maximum_ranking_nodes must be >= 2")

        self.register_buffer(
            "sdv14_log1p_mean",
            torch.tensor(float(sdv14_log1p_mean), dtype=torch.float32),
        )
        self.register_buffer(
            "sdv14_log1p_scale",
            torch.tensor(float(sdv14_log1p_scale), dtype=torch.float32),
        )
        for name, value in capped.items():
            self.register_buffer(
                f"pos_weight_{name}",
                torch.tensor([value], dtype=torch.float32),
            )

    def _positive_transform(self, physical: Tensor) -> Tensor:
        """Differentiable train-only log1p standardisation."""

        if bool((physical < 0).any()):
            raise StageC2LossContractError(
                "SDV14 positive-magnitude prediction/target cannot be negative"
            )
        return (
            torch.log1p(physical.float()) - self.sdv14_log1p_mean
        ) / self.sdv14_log1p_scale

    def _bce(
        self,
        logits: Tensor,
        targets: Tensor,
        pos_weight_name: str,
    ) -> Tensor:
        return F.binary_cross_entropy_with_logits(
            logits.float(),
            targets.float(),
            pos_weight=getattr(self, f"pos_weight_{pos_weight_name}"),
            reduction="mean",
        )

    def _region_balanced_bce(
        self,
        logits: Tensor,
        targets: Tensor,
        regions: tuple[Tensor, Tensor],
        pos_weight_name: str,
    ) -> Tensor:
        losses = [
            self._bce(logits[mask], targets[mask], pos_weight_name)
            for mask in regions
            if bool(mask.any())
        ]
        if not losses:
            raise StageC2LossContractError("no valid native resin region")
        return torch.stack(losses).mean()

    def _region_balanced_smooth_l1(
        self,
        predicted: Tensor,
        expected: Tensor,
        selection: Tensor,
        regions: tuple[Tensor, Tensor],
    ) -> Tensor:
        losses = [
            F.smooth_l1_loss(
                predicted[selection & mask],
                expected[selection & mask],
                beta=self.smooth_l1_beta,
                reduction="mean",
            )
            for mask in regions
            if bool((selection & mask).any())
        ]
        return torch.stack(losses).mean() if losses else zero_from(predicted)

    def _ranking_loss(
        self,
        scores: Tensor,
        active: Tensor,
    ) -> tuple[Tensor, int]:
        """Frozen active-localisation ranking: positive resin over negative."""

        positive = torch.nonzero(active, as_tuple=False).reshape(-1)
        negative = torch.nonzero(~active, as_tuple=False).reshape(-1)
        if positive.numel() == 0 or negative.numel() == 0:
            return zero_from(scores), 0
        maximum_per_class = max(1, self.maximum_ranking_nodes // 2)
        positive = self._deterministic_full_span_indices(
            positive, maximum_per_class
        )
        negative = self._deterministic_full_span_indices(
            negative, maximum_per_class
        )
        # All retained positive-vs-negative pairs. Each class is sampled
        # deterministically across its complete ordered candidate span rather
        # than truncating the lowest NodeID/index region. This removes a fixed
        # spatial bias without introducing RNG, validation-driven mining, or
        # any change to the frozen maximum of 128 retained nodes.
        differences = (
            scores[positive].reshape(-1, 1)
            - scores[negative].reshape(1, -1)
        )
        loss = F.softplus(-differences).mean()
        return loss, int(differences.numel())

    @staticmethod
    def _deterministic_full_span_indices(
        candidates: Tensor,
        maximum_count: int,
    ) -> Tensor:
        """Select an ordered, endpoint-preserving span without RNG.

        ``candidates`` is already in the stable order returned by
        ``torch.nonzero``. When subsampling is necessary, rounded linspace
        positions cover the complete candidate sequence and retain its first
        and last entries. ``unique_consecutive`` is a defensive guard against
        any device-specific floating rounding collision.
        """

        candidates = candidates.reshape(-1)
        maximum_count = int(maximum_count)
        if maximum_count < 1:
            raise StageC2LossContractError(
                "ranking class maximum_count must be >= 1"
            )
        if candidates.numel() <= maximum_count:
            return candidates
        positions = torch.linspace(
            0,
            int(candidates.numel()) - 1,
            steps=maximum_count,
            dtype=torch.float64,
            device=candidates.device,
        ).round().to(dtype=torch.long)
        positions = torch.unique_consecutive(positions)
        if positions.numel() != maximum_count:
            raise StageC2LossContractError(
                "deterministic full-span ranking selection lost positions"
            )
        selected = candidates[positions]
        if (
            selected.numel() != maximum_count
            or int(selected[0]) != int(candidates[0])
            or int(selected[-1]) != int(candidates[-1])
        ):
            raise StageC2LossContractError(
                "deterministic full-span ranking endpoint contract failed"
            )
        return selected

    def _validate_targets(
        self,
        targets: Mapping[str, Tensor],
        node_count: int,
    ) -> dict[str, Tensor]:
        required = STAGEC2_TARGET_KEYS
        missing = [name for name in required if name not in targets]
        if missing:
            raise StageC2LossContractError(f"missing Stage C2 targets: {missing}")
        resin = targets["resin_projected_mask"].bool().reshape(-1)
        matrix = targets["matrix_core_mask"].bool().reshape(-1)
        interface = targets["interface_projected_mask"].bool().reshape(-1)
        fiber = targets["fiber_core_mask"].bool().reshape(-1)
        sdv14 = targets["sdv14_physical_instantaneous"].float().reshape(-1)
        z14 = targets["sdv14_active"].bool().reshape(-1)
        sdv15 = targets[
            "sdv15_physical_three_snapshot_envelope"
        ].float().reshape(-1)
        z15 = targets["sdv15_active"].bool().reshape(-1)
        hotspot = targets["sdv15_true_hotspot"].bool().reshape(-1)
        for name, value in (
            ("resin_projected_mask", resin),
            ("matrix_core_mask", matrix),
            ("interface_projected_mask", interface),
            ("fiber_core_mask", fiber),
            ("sdv14_physical_instantaneous", sdv14),
            ("sdv14_active", z14),
            ("sdv15_physical_three_snapshot_envelope", sdv15),
            ("sdv15_active", z15),
            ("sdv15_true_hotspot", hotspot),
        ):
            if value.numel() != node_count:
                raise StageC2LossContractError(
                    f"{name} has {value.numel()} nodes, expected {node_count}"
                )
        if bool((matrix & interface).any()) or bool((resin & fiber).any()):
            raise StageC2LossContractError("native phase masks overlap")
        if not torch.equal(resin, matrix | interface):
            raise StageC2LossContractError(
                "resin mask must equal matrix_core union interface_projected"
            )
        if not torch.equal(~resin, fiber):
            raise StageC2LossContractError(
                "fiber_core must be the exact native non-resin complement"
            )
        finite_tensor("sdv14 target", sdv14)
        finite_tensor("sdv15 target", sdv15)
        expected_z14 = resin & (sdv14 > self.eps14)
        expected_z15 = resin & (sdv15 >= self.eps15)
        if not torch.equal(z14, expected_z14):
            raise StageC2LossContractError("SDV14 active label/eps14/resin mismatch")
        if not torch.equal(z15, expected_z15):
            raise StageC2LossContractError("SDV15 active label/eps15/resin mismatch")
        if bool((hotspot & ~z15).any()):
            raise StageC2LossContractError(
                "true hotspot must be a subset of active resin SDV15 nodes"
            )
        graph15 = bool(z15.any())
        if not graph15 and bool(hotspot.any()):
            raise StageC2LossContractError(
                "no-damage graph must have an all-zero hotspot target"
            )
        return {
            "resin": resin,
            "matrix": matrix,
            "interface": interface,
            "fiber": fiber,
            "sdv14": sdv14,
            "z14": z14,
            "sdv15": sdv15,
            "z15": z15,
            "hotspot": hotspot,
        }

    def forward(
        self,
        output: Mapping[str, Tensor],
        targets: Mapping[str, Tensor],
    ) -> Dict[str, Any]:
        required_outputs = (
            "sdv14_graph_onset_logit",
            "sdv14_node_active_logit",
            "sdv14_positive_magnitude",
            "sdv14_continuous",
            "sdv15_graph_onset_logit",
            "sdv15_node_active_logit",
            "sdv15_severity_hotspot_score",
        )
        missing = [name for name in required_outputs if name not in output]
        if missing:
            raise StageC2LossContractError(f"missing Stage C2 outputs: {missing}")
        node_count = int(output["sdv14_node_active_logit"].numel())
        parsed = self._validate_targets(targets, node_count)
        resin = parsed["resin"]
        if int(resin.sum()) == 0:
            raise StageC2LossContractError("graph has no resin-projected nodes")

        # Explicitly disable any outer AMP context for numerically sensitive
        # classification/ranking/log1p operations.
        device_type = output["sdv14_node_active_logit"].device.type
        with torch.autocast(device_type=device_type, enabled=False):
            graph14_logit = scalar_logit(
                "sdv14_graph_onset_logit",
                output["sdv14_graph_onset_logit"],
            )
            node14_logit = node_column(
                "sdv14_node_active_logit",
                output["sdv14_node_active_logit"],
                node_count,
            )
            magnitude14 = node_column(
                "sdv14_positive_magnitude",
                output["sdv14_positive_magnitude"],
                node_count,
            )
            continuous14 = node_column(
                "sdv14_continuous",
                output["sdv14_continuous"],
                node_count,
            )
            graph15_logit = scalar_logit(
                "sdv15_graph_onset_logit",
                output["sdv15_graph_onset_logit"],
            )
            node15_logit = node_column(
                "sdv15_node_active_logit",
                output["sdv15_node_active_logit"],
                node_count,
            )
            severity15 = node_column(
                "sdv15_severity_hotspot_score",
                output["sdv15_severity_hotspot_score"],
                node_count,
            )

            z14 = parsed["z14"]
            z15 = parsed["z15"]
            regions = (parsed["matrix"], parsed["interface"])
            graph14_target = torch.tensor(
                [float(bool(z14.any()))],
                dtype=torch.float32,
                device=graph14_logit.device,
            )
            graph15_target = torch.tensor(
                [float(bool(z15.any()))],
                dtype=torch.float32,
                device=graph15_logit.device,
            )
            loss14_graph = self._bce(
                graph14_logit, graph14_target, "sdv14_graph"
            )
            loss14_node = self._region_balanced_bce(
                node14_logit, z14, regions, "sdv14_node"
            )
            positive14_count = int(z14.sum())
            if positive14_count:
                predicted_transformed = self._positive_transform(
                    magnitude14[z14]
                )
                target_transformed = self._positive_transform(
                    parsed["sdv14"][z14]
                )
                transformed_prediction = torch.zeros_like(magnitude14)
                transformed_target = torch.zeros_like(magnitude14)
                transformed_prediction[z14] = predicted_transformed
                transformed_target[z14] = target_transformed
                loss14_magnitude = self._region_balanced_smooth_l1(
                    transformed_prediction,
                    transformed_target,
                    z14,
                    regions,
                )
                magnitude_status = ACTIVE_VALID
            else:
                loss14_magnitude = zero_from(magnitude14)
                magnitude_status = NA_NO_POSITIVE_MAGNITUDE

            inactive14 = resin & ~z14
            if bool(inactive14.any()):
                loss14_inactive_zero = self._region_balanced_smooth_l1(
                    continuous14,
                    torch.zeros_like(continuous14),
                    inactive14,
                    regions,
                )
                inactive_status = ACTIVE_VALID
            else:
                loss14_inactive_zero = zero_from(continuous14)
                inactive_status = "NA_NO_INACTIVE_RESIN_ZERO_LOSS"

            loss15_graph = self._bce(
                graph15_logit, graph15_target, "sdv15_graph"
            )
            loss15_node = self._region_balanced_bce(
                node15_logit, z15, regions, "sdv15_node"
            )
            damage_graph = bool(z15.any())
            if damage_graph:
                loss15_ranking, ranking_pair_count = self._ranking_loss(
                    severity15[resin],
                    z15[resin],
                )
                loss15_hotspot = self._region_balanced_bce(
                    severity15,
                    parsed["hotspot"],
                    regions,
                    "sdv15_hotspot",
                )
                loss15_negative_fp = zero_from(node15_logit)
                ranking_status = (
                    ACTIVE_VALID
                    if ranking_pair_count > 0
                    else "NA_NO_DISTINCT_ACTIVE_SEVERITY_ZERO_LOSS"
                )
                hotspot_status = ACTIVE_VALID
                negative_fp_status = "NA_DAMAGE_POSITIVE_GRAPH_ZERO_LOSS"
            else:
                loss15_ranking = zero_from(severity15)
                loss15_hotspot = zero_from(severity15)
                # Negative-graph false-positive suppression uses logits
                # directly; no probability logarithm is taken.
                loss15_negative_fp = self._region_balanced_bce(
                    node15_logit,
                    torch.zeros_like(z15),
                    regions,
                    "sdv15_node",
                )
                ranking_pair_count = 0
                ranking_status = NA_NO_DAMAGE_GRAPH
                hotspot_status = NA_NO_DAMAGE_GRAPH
                negative_fp_status = NEGATIVE_ONLY_VALID

            total = (
                FROZEN_LOSS_WEIGHTS["sdv14_graph_onset"] * loss14_graph
                + FROZEN_LOSS_WEIGHTS["sdv14_node_active"] * loss14_node
                + FROZEN_LOSS_WEIGHTS["sdv14_positive_magnitude"]
                * loss14_magnitude
                + FROZEN_LOSS_WEIGHTS["sdv14_inactive_zero"]
                * loss14_inactive_zero
                + FROZEN_LOSS_WEIGHTS["sdv15_graph_onset"] * loss15_graph
                + FROZEN_LOSS_WEIGHTS["sdv15_node_active"] * loss15_node
                + FROZEN_LOSS_WEIGHTS["sdv15_positive_ranking"]
                * loss15_ranking
                + FROZEN_LOSS_WEIGHTS["sdv15_hotspot"] * loss15_hotspot
                + FROZEN_LOSS_WEIGHTS["sdv15_negative_graph_fp"]
                * loss15_negative_fp
            )

        losses = {
            "loss_total": total,
            "loss_sdv14_graph_onset": loss14_graph,
            "loss_sdv14_node_active": loss14_node,
            "loss_sdv14_positive_magnitude": loss14_magnitude,
            "loss_sdv14_inactive_zero": loss14_inactive_zero,
            "loss_sdv15_graph_onset": loss15_graph,
            "loss_sdv15_node_active": loss15_node,
            "loss_sdv15_positive_ranking": loss15_ranking,
            "loss_sdv15_hotspot": loss15_hotspot,
            "loss_sdv15_negative_graph_fp": loss15_negative_fp,
        }
        for name, value in losses.items():
            finite_tensor(name, value)
        counts = {
            "graph_count": 1,
            "node_count": node_count,
            "resin_node_count": int(resin.sum()),
            "fiber_excluded_node_count": int((~resin).sum()),
            "matrix_core_node_count": int(parsed["matrix"].sum()),
            "interface_projected_node_count": int(
                parsed["interface"].sum()
            ),
            "sdv14_positive_node_count": positive14_count,
            "sdv14_inactive_resin_node_count": int(inactive14.sum()),
            "sdv14_graph_positive_count": int(bool(z14.any())),
            "sdv15_positive_node_count": int(z15.sum()),
            "sdv15_negative_resin_node_count": int((resin & ~z15).sum()),
            "sdv15_graph_positive_count": int(damage_graph),
            "sdv15_hotspot_positive_node_count": int(parsed["hotspot"].sum()),
            "sdv15_ranking_pair_count": int(ranking_pair_count),
        }
        branch_status = {
            "sdv14_graph_onset": (
                ACTIVE_VALID if bool(z14.any()) else NEGATIVE_ONLY_VALID
            ),
            "sdv14_node_active": (
                ACTIVE_VALID if positive14_count else NEGATIVE_ONLY_VALID
            ),
            "sdv14_positive_magnitude": magnitude_status,
            "sdv14_inactive_zero": inactive_status,
            "sdv15_graph_onset": (
                ACTIVE_VALID if damage_graph else NEGATIVE_ONLY_VALID
            ),
            "sdv15_node_active": (
                ACTIVE_VALID if damage_graph else NEGATIVE_ONLY_VALID
            ),
            "sdv15_positive_ranking": ranking_status,
            "sdv15_hotspot": hotspot_status,
            "sdv15_negative_graph_fp": negative_fp_status,
        }
        return {
            **losses,
            "counts": counts,
            "branch_status": branch_status,
            "graph_balancing_contract": (
                "ONE_FORWARD_ONE_GRAPH; OUTER_TRAINER_MUST_MEAN_GRAPH_LOSSES"
            ),
            "internal_dtype": "float32",
            "bce_implementation": "binary_cross_entropy_with_logits",
            "probability_log_used": False,
            "pos_weight_raw": dict(self.raw_pos_weights),
            "pos_weight_capped": dict(self.capped_pos_weights),
            "loss_weights": dict(FROZEN_LOSS_WEIGHTS),
            "maximum_ranking_nodes": self.maximum_ranking_nodes,
            "ranking_node_selection_policy": RANKING_NODE_SELECTION_POLICY,
            "native_region_balancing": (
                "MEAN_OF_MATRIX_CORE_AND_INTERFACE_PROJECTED_REGION_MEANS"
            ),
            "sdv15_ranking_semantics": (
                "ACTIVE_LOCALISATION_POSITIVE_VS_NEGATIVE_RESIN"
            ),
        }

    def contract_report(self) -> dict[str, Any]:
        return {
            "loss_name": "CleanStageC2Loss",
            "reduction_unit": "graph",
            "internal_dtype": "float32",
            "supports_outer_amp": True,
            "bce_with_logits_only": True,
            "probability_log_used": False,
            "eps14": self.eps14,
            "eps15": self.eps15,
            "pos_weight_source": "EXTERNAL_TRAIN_ONLY_STATISTICS",
            "pos_weight_cap": self.pos_weight_cap,
            "pos_weight_raw": dict(self.raw_pos_weights),
            "pos_weight_capped": dict(self.capped_pos_weights),
            "loss_weights": dict(FROZEN_LOSS_WEIGHTS),
            "maximum_ranking_nodes": self.maximum_ranking_nodes,
            "ranking_node_selection_policy": RANKING_NODE_SELECTION_POLICY,
            "sdv14_positive_transform": (
                "train-only StandardScaler(log1p(physical positive magnitude))"
            ),
            "no_damage_ranking": "DISABLED_ZERO_LOSS_NA",
            "no_damage_hotspot": "DISABLED_ZERO_LOSS_NA",
            "fiber_node_losses": "EXCLUDED_BY_NATIVE_RESIN_MASK",
            "native_region_balancing": (
                "matrix_core and interface_projected are reduced separately "
                "and then equally averaged when present"
            ),
            "sdv15_ranking_semantics": (
                "active resin nodes rank above inactive resin nodes; "
                "hotspot retrieval remains a separate BCE task"
            ),
        }


__all__ = [
    "ACTIVE_VALID",
    "CleanStageC2Loss",
    "FROZEN_LOSS_WEIGHTS",
    "NA_NO_DAMAGE_GRAPH",
    "NA_NO_POSITIVE_MAGNITUDE",
    "NEGATIVE_ONLY_VALID",
    "RANKING_NODE_SELECTION_POLICY",
    "StageC2LossContractError",
]
