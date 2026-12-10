from __future__ import annotations

import hashlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from final21_adapter import PreparedFrame, TopologyMetadata
from final21_models import FrozenModelSet
from p0_02_common import P0_01_ROOT


if str(P0_01_ROOT) not in sys.path:
    sys.path.insert(0, str(P0_01_ROOT))
from sdv1_rule_impl import (  # noqa: E402
    build_projection_plan,
    build_sdv13_compat,
    build_sdv16_compat,
    cumulative_max,
    instantaneous_element_sdv1_numpy,
    material_from_macro,
    mean8_numpy,
    phase_from_native_mat_tag,
    project_element_max_numpy,
)


CHANNEL_NAMES = (
    "U1", "U2", "U3",
    "S11", "S22", "S33", "S12", "S13", "S23",
    "Mises",
    "LE11", "LE22", "LE33", "LE12", "LE13", "LE23",
    "SDV1", "SDV13", "SDV14", "SDV15", "SDV16",
)


def _stable_sigmoid64(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    result = np.empty_like(array)
    nonnegative = array >= 0
    result[nonnegative] = 1.0 / (1.0 + np.exp(-array[nonnegative]))
    exponent = np.exp(array[~nonnegative])
    result[~nonnegative] = exponent / (1.0 + exponent)
    return result


def derived_mises_numpy(s6_physical: np.ndarray) -> np.ndarray:
    value = np.asarray(s6_physical, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 6:
        raise ValueError("S6 physical tensor must be [N,6]")
    s11, s22, s33, s12, s13, s23 = value.T
    squared = (
        0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2)
        + 3.0 * (s12 ** 2 + s13 ** 2 + s23 ** 2)
    )
    return np.sqrt(np.maximum(squared, 0.0)).reshape(-1, 1)


def topology_identity(topology: TopologyMetadata) -> str:
    digest = hashlib.sha256()
    for text in (
        topology.node_mapping_sha256,
        topology.connectivity_sha256,
        topology.physical_edges_sha256,
        topology.element_type,
        str(topology.num_nodes),
        str(topology.num_elements),
    ):
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    digest.update(topology.mat_tag_native.contiguous().numpy().tobytes())
    return digest.hexdigest().upper()


@dataclass
class SDV1CumulativeState:
    source_group_id: Optional[str] = None
    topology_sha256: Optional[str] = None
    previous_element_state: Optional[np.ndarray] = None
    previous_frame_local_idx: int = -1

    def reset(self) -> None:
        self.source_group_id = None
        self.topology_sha256 = None
        self.previous_element_state = None
        self.previous_frame_local_idx = -1

    def update(
        self,
        *,
        source_group_id: str,
        frame_local_idx: int,
        topology_sha256: str,
        trial_element_state: np.ndarray,
    ) -> np.ndarray:
        if self.source_group_id is None:
            if int(frame_local_idx) != 0:
                raise RuntimeError("new SDV1 state must start at frame_local_idx 0")
            self.source_group_id = str(source_group_id)
            self.topology_sha256 = str(topology_sha256)
        if str(source_group_id) != self.source_group_id:
            raise RuntimeError("SDV1 cumulative state cannot cross source groups")
        if str(topology_sha256) != self.topology_sha256:
            raise RuntimeError("SDV1 cumulative state topology changed")
        if int(frame_local_idx) != self.previous_frame_local_idx + 1:
            raise RuntimeError("SDV1 cumulative chronology is not 0,1,2")
        current = cumulative_max(self.previous_element_state, np.asarray(trial_element_state, dtype=np.float64))
        self.previous_element_state = current.copy()
        self.previous_frame_local_idx = int(frame_local_idx)
        return current


class Final21FrameModel(nn.Module):
    def __init__(self, frozen: FrozenModelSet) -> None:
        super().__init__()
        self.b3 = frozen.b3
        self.s6 = frozen.s6
        self.c2 = frozen.c2
        self.frozen = frozen
        self.forward_counts = {"B3": 0, "S6": 0, "C2": 0}
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        if mode:
            raise RuntimeError("Final21FrameModel is inference-only")
        return super().train(False)

    def forward_prepared(self, prepared: PreparedFrame) -> Dict[str, Any]:
        if torch.is_grad_enabled():
            raise RuntimeError("Final21FrameModel requires inference_mode/no_grad")
        graph = prepared.sample.graph.to(self.frozen.device)
        self.forward_counts["B3"] += 1
        b3_raw = self.b3(graph)
        self.forward_counts["S6"] += 1
        s6_norm = self.s6.forward_graph(graph)
        self.forward_counts["C2"] += 1
        c2_raw = self.c2(b3_raw["node_h"], b3_raw["LE_node_norm"], graph)

        tensor_outputs = list(b3_raw.values()) + [s6_norm] + list(c2_raw.values())
        if not all(bool(torch.isfinite(value).all()) for value in tensor_outputs if torch.is_tensor(value)):
            raise RuntimeError("non-finite learned output")
        n = prepared.topology.num_nodes
        scalers = self.frozen.scalers
        u_norm = b3_raw["U_norm"].detach().cpu().numpy().astype(np.float64)
        le_norm = b3_raw["LE_node_norm"].detach().cpu().numpy().astype(np.float64)
        s_norm = s6_norm.detach().cpu().numpy().astype(np.float64)
        u64 = u_norm * scalers.u_scale.reshape(1, 3) + scalers.u_mean.reshape(1, 3)
        le64 = le_norm * scalers.le_scale.reshape(1, 6) + scalers.le_mean.reshape(1, 6)
        s64 = s_norm * scalers.s_scale.reshape(1, 6) + scalers.s_mean.reshape(1, 6)
        mises64 = derived_mises_numpy(s64)
        if u64.shape != (n, 3) or le64.shape != (n, 6) or s64.shape != (n, 6):
            raise RuntimeError("learned physical output shape mismatch")

        mat_tag = prepared.topology.mat_tag_native.numpy()
        resin = (mat_tag == 0.0) | (mat_tag == 0.5)
        fiber = mat_tag == 1.0
        sdv14_continuous64 = c2_raw["sdv14_continuous"].detach().cpu().numpy().astype(np.float64).reshape(-1)
        sdv15_logit64 = c2_raw["sdv15_node_active_logit"].detach().cpu().numpy().astype(np.float64).reshape(-1)
        sdv15_probability64 = _stable_sigmoid64(sdv15_logit64)
        sdv14_main64 = np.where(resin, sdv14_continuous64, 0.0).reshape(-1, 1)
        sdv15_main64 = np.where(resin, sdv15_probability64, 0.0).reshape(-1, 1)
        if not np.all(sdv14_main64[fiber] == 0.0) or not np.all(sdv15_main64[fiber] == 0.0):
            raise RuntimeError("C2 main output fiber hard-zero failed")
        if float(sdv14_main64.min()) < 0.0 or float(sdv15_main64.min()) < 0.0 or float(sdv15_main64.max()) > 1.0:
            raise RuntimeError("C2 main output escaped frozen range")

        connectivity = prepared.topology.connectivity.numpy().astype(np.int64, copy=False)
        element_le64 = mean8_numpy(le64, connectivity)
        macro_physical = prepared.clean.macro_physical.detach().cpu().numpy().astype(np.float64)
        material = material_from_macro(macro_physical)
        fiber_elements, phase_audit = phase_from_native_mat_tag(mat_tag, connectivity)
        trial_element, trial_f1 = instantaneous_element_sdv1_numpy(
            element_le64, material, fiber_elements
        )
        if not np.all(np.isin(trial_element, (0.0, 0.5))):
            raise RuntimeError("SDV1 trial escaped {0,0.5}")

        auxiliary = {
            "SDV14_graph_onset_probability": float(torch.sigmoid(c2_raw["sdv14_graph_onset_logit"]).detach().cpu().reshape(-1)[0]),
            "SDV14_node_active_probability": torch.sigmoid(c2_raw["sdv14_node_active_logit"]).detach().cpu().float(),
            "SDV14_positive_magnitude": c2_raw["sdv14_positive_magnitude"].detach().cpu().float(),
            "SDV14_continuous_raw": c2_raw["sdv14_continuous"].detach().cpu().float(),
            "SDV15_graph_onset_probability": float(torch.sigmoid(c2_raw["sdv15_graph_onset_logit"]).detach().cpu().reshape(-1)[0]),
            "SDV15_node_active_probability": torch.from_numpy(sdv15_probability64.astype(np.float32)).reshape(-1, 1),
            "SDV15_hotspot_severity_score": c2_raw["sdv15_severity_hotspot_score"].detach().cpu().float(),
        }
        return {
            "u3_physical": torch.from_numpy(u64.astype(np.float32)),
            "s6_physical": torch.from_numpy(s64.astype(np.float32)),
            "mises_physical": torch.from_numpy(mises64.astype(np.float32)),
            "le6_physical": torch.from_numpy(le64.astype(np.float32)),
            "sdv1_trial_element": trial_element.reshape(-1, 1),
            "sdv14_physical": torch.from_numpy(sdv14_main64.astype(np.float32)),
            "sdv15_risk": torch.from_numpy(sdv15_main64.astype(np.float32)),
            "auxiliary": auxiliary,
            "adapter_ledger": dict(prepared.adapter_ledger),
            "reference64": {
                "U": u64,
                "S6": s64,
                "Mises": mises64,
                "LE": le64,
                "SDV14": sdv14_main64,
                "SDV15": sdv15_main64,
            },
            "normalized_reference": {"U": u_norm, "S6": s_norm, "LE": le_norm},
            "c2_raw_reference": {
                key: value.detach().cpu()
                for key, value in c2_raw.items()
            },
            "phase_audit": phase_audit,
            "sdv1_trial_f1_min": float(np.min(trial_f1[fiber_elements])) if bool(fiber_elements.any()) else None,
            "sdv1_trial_f1_max": float(np.max(trial_f1[fiber_elements])) if bool(fiber_elements.any()) else None,
            "frame_identity": dict(prepared.topology.frame_identity),
            "topology_sha256": topology_identity(prepared.topology),
        }


class Final21GroupAssembler:
    def __init__(self, frame_model: Final21FrameModel) -> None:
        self.frame_model = frame_model

    @staticmethod
    def _project_sdv1(
        cumulative_element: np.ndarray,
        topology: TopologyMetadata,
        projection_plan: Mapping[str, np.ndarray],
    ) -> torch.Tensor:
        node = project_element_max_numpy(
            cumulative_element,
            topology.num_nodes,
            projection_plan,
        )
        matrix = topology.mat_tag_native.numpy() == 0.0
        if not np.all(node[matrix] == 0.0):
            raise RuntimeError("SDV1 matrix-core hard-zero failure")
        if not np.all(np.isin(node, (0.0, 0.5))):
            raise RuntimeError("SDV1 node output escaped {0,0.5}")
        return torch.from_numpy(node.astype(np.float32)).reshape(-1, 1)

    @staticmethod
    def assemble_y21(frame: Mapping[str, Any], sdv1_node: torch.Tensor) -> torch.Tensor:
        n = int(frame["u3_physical"].shape[0])
        ones13 = build_sdv13_compat(n, torch.device("cpu"), torch.float32)
        ones16 = build_sdv16_compat(n, torch.device("cpu"), torch.float32)
        parts = [
            frame["u3_physical"],
            frame["s6_physical"],
            frame["mises_physical"],
            frame["le6_physical"],
            sdv1_node,
            ones13,
            frame["sdv14_physical"],
            frame["sdv15_risk"],
            ones16,
        ]
        if any(part.device.type != "cpu" for part in parts):
            raise RuntimeError("final CPU streaming assembler received non-CPU output")
        y21 = torch.cat(parts, dim=1).contiguous()
        if y21.shape != (n, 21) or y21.dtype != torch.float32:
            raise RuntimeError("final21 frame shape/dtype mismatch")
        if not bool(torch.isfinite(y21).all()):
            raise RuntimeError("final21 frame contains NaN/Inf")
        return y21

    def assemble_frame_output_with_state(
        self,
        *,
        prepared: PreparedFrame,
        frame_output: Mapping[str, Any],
        state: SDV1CumulativeState,
        projection_plan: Mapping[str, np.ndarray],
    ) -> Dict[str, Any]:
        identity = prepared.topology.frame_identity
        cumulative = state.update(
            source_group_id=str(identity["source_group_id"]),
            frame_local_idx=int(identity["frame_local_idx"]),
            topology_sha256=topology_identity(prepared.topology),
            trial_element_state=np.asarray(frame_output["sdv1_trial_element"], dtype=np.float64).reshape(-1),
        )
        sdv1_node = self._project_sdv1(cumulative, prepared.topology, projection_plan)
        y21 = self.assemble_y21(frame_output, sdv1_node)
        return {
            "y21": y21,
            "sdv1_node": sdv1_node,
            "sdv1_cumulative_element": cumulative,
            "frame_output": frame_output,
        }

    def predict_frame_with_state(
        self,
        prepared: PreparedFrame,
        state: SDV1CumulativeState,
        projection_plan: Optional[Mapping[str, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        if projection_plan is None:
            projection_plan = build_projection_plan(prepared.topology.connectivity.numpy())
        with torch.inference_mode():
            frame = self.frame_model.forward_prepared(prepared)
        return self.assemble_frame_output_with_state(
            prepared=prepared,
            frame_output=frame,
            state=state,
            projection_plan=projection_plan,
        )

    def predict_group(
        self,
        chronological_frames: Sequence[PreparedFrame],
        *,
        retain_frame_outputs: bool = True,
    ) -> Dict[str, Any]:
        if len(chronological_frames) != 3:
            raise RuntimeError("final21 group requires exactly three snapshots")
        group_ids = [str(frame.topology.frame_identity["source_group_id"]) for frame in chronological_frames]
        frame_indices = [int(frame.topology.frame_identity["frame_local_idx"]) for frame in chronological_frames]
        if len(set(group_ids)) != 1 or frame_indices != [0, 1, 2]:
            raise RuntimeError("source-group identity or chronology mismatch")
        topologies = [topology_identity(frame.topology) for frame in chronological_frames]
        if len(set(topologies)) != 1:
            raise RuntimeError("topology/mat-tag changed within source group")
        node_ids = chronological_frames[0].topology.node_ids
        if any(not torch.equal(frame.topology.node_ids, node_ids) for frame in chronological_frames[1:]):
            raise RuntimeError("NodeID order changed within source group")
        projection_plan = build_projection_plan(chronological_frames[0].topology.connectivity.numpy())
        state = SDV1CumulativeState()
        frames: List[Dict[str, Any]] = []
        y_values: List[torch.Tensor] = []
        counts_before = dict(self.frame_model.forward_counts)
        for prepared in chronological_frames:
            result = self.predict_frame_with_state(prepared, state, projection_plan)
            y_values.append(result["y21"])
            if retain_frame_outputs:
                frames.append(result)
        counts_after = dict(self.frame_model.forward_counts)
        call_delta = {name: counts_after[name] - counts_before[name] for name in counts_before}
        if call_delta != {"B3": 3, "S6": 3, "C2": 3}:
            raise RuntimeError("each learned branch must be called exactly once per frame")
        y21 = torch.stack(y_values, dim=0).contiguous()
        if y21.shape != (3, chronological_frames[0].topology.num_nodes, 21):
            raise RuntimeError("final21 group shape mismatch")
        return {
            "y21": y21,
            "node_ids": node_ids.clone(),
            "frame_ids": [int(frame.topology.frame_identity["frame_id"]) for frame in chronological_frames],
            "source_group_id": group_ids[0],
            "auxiliary": [frame["frame_output"]["auxiliary"] for frame in frames] if retain_frame_outputs else {},
            "frame_results": frames,
            "provenance": {
                "schema": list(CHANNEL_NAMES),
                "branch_forward_call_delta": call_delta,
                "topology_sha256": topologies[0],
                "adapter_ledgers": [dict(frame.adapter_ledger) for frame in chronological_frames],
                "sdv1_state_reset_per_group": True,
                "truth_LE_used_by_prediction": False,
                "target_used_by_prediction": False,
            },
        }


def build_final21_model(frozen: FrozenModelSet) -> Tuple[Final21FrameModel, Final21GroupAssembler]:
    frame_model = Final21FrameModel(frozen)
    assembler = Final21GroupAssembler(frame_model)
    return frame_model, assembler


__all__ = [
    "CHANNEL_NAMES",
    "Final21FrameModel",
    "Final21GroupAssembler",
    "SDV1CumulativeState",
    "build_final21_model",
    "derived_mises_numpy",
]
