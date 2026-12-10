from __future__ import annotations

import csv
import hashlib
import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import torch

from ncs_common import (
    BUNDLE_ROOT, CALIBRATION_SPLITS, FRAME_ORDER, GEOMETRY_ROOT, LOCKED_SPLITS,
    NCS_ROOT, array_sha256, geometry_records, master_records,
    resolve_orientation, sha256_file, source_geometry_paths,
)


HEX_EDGES_LOCAL = np.asarray(
    ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7),
     (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)), dtype=np.int64,
)
NATURAL_SIGNS = np.asarray(
    ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
     (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)), dtype=np.float32,
)
PHYSICAL_EDGE_CONTRACT = "AUTHORITATIVE_UNDIRECTED_CANONICAL_TO_EXPLICIT_BIDIRECTIONAL_V1"


@dataclass
class StaticTopology:
    graph_cache_key: str
    node_ids: torch.Tensor
    coordinates: torch.Tensor
    mat_tag_native: torch.Tensor
    phase_code: torch.Tensor
    node_type: torch.Tensor
    connectivity: torch.Tensor
    element_ids: torch.Tensor
    element_phase_code: torch.Tensor
    orientation_q: torch.Tensor
    element_continuous: torch.Tensor
    incidence_node: torch.Tensor
    incidence_element: torch.Tensor
    local_slot: torch.Tensor
    incidence_relative: torch.Tensor
    natural_sign: torch.Tensor
    physical_edges: torch.Tensor
    metadata: Dict[str, Any]


class NCSInputGuard:
    ALLOWED = frozenset((
        "x", "x_global", "pos", "edge_index", "edge_attr", "model_id",
        "sample_id", "frame_id", "frame_local_idx", "macro_row",
        "group_index", "global_csv_idx", "load_factor", "frame_time",
    ))
    FORBIDDEN = frozenset(("y", "target", "targets"))

    def __init__(self, raw: Any) -> None:
        self.raw = raw
        self.accessed = []
        self.target_access_count = 0

    def get(self, name: str) -> Any:
        if name in self.FORBIDDEN:
            self.target_access_count += 1
            raise PermissionError("prediction target access forbidden")
        if name not in self.ALLOWED:
            raise PermissionError("unregistered NCS PT field: {}".format(name))
        self.accessed.append(name)
        return getattr(self.raw, name)


class NCSDynamicFinal21Adapter:
    """Target-free dynamic-topology bridge into the hash-verified P0 bundle."""

    def __init__(self, loaded_bundle: Any, allowed_splits: Sequence[str]) -> None:
        self.loaded = loaded_bundle
        self.allowed_splits = frozenset(str(value) for value in allowed_splits)
        legal = CALIBRATION_SPLITS | LOCKED_SPLITS
        if not self.allowed_splits or not self.allowed_splits.issubset(legal):
            raise ValueError("invalid NCS split guard")
        self.base = loaded_bundle.adapter.factory
        self.decoder = self.base.decoder
        self.clean_scalers = self.base.clean
        self.master = master_records()
        self.geometries = geometry_records()
        self.static_cache: MutableMapping[str, StaticTopology] = {}
        self.input_access_records = []
        self.target_value_access_count = 0
        self.modules = self._runtime_modules()

    @staticmethod
    def _runtime_modules() -> Dict[str, Any]:
        return {
            "clean_schema": importlib.import_module("clean_schema"),
            "clean_physical": importlib.import_module("clean_physical_factory"),
            "clean_v21": importlib.import_module("clean_v21_factory"),
            "graph": importlib.import_module("v20_graph_data"),
            "orientation": importlib.import_module("orientation_utils"),
            "adapter": importlib.import_module("final21_adapter"),
        }

    @staticmethod
    def _numpy(value: Any) -> np.ndarray:
        return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)

    @staticmethod
    def _scalar(value: Any) -> int:
        array = NCSDynamicFinal21Adapter._numpy(value).reshape(-1)
        if array.size != 1:
            raise ValueError("metadata scalar expected")
        return int(array[0])

    def _assert_row(self, row: Mapping[str, str]) -> Path:
        split = str(row["calibration_or_final"])
        if split not in self.allowed_splits:
            raise PermissionError("NCS split guard refused {}".format(split))
        path = (NCS_ROOT / row["pt_file"]).resolve()
        if path.suffix.lower() != ".pt" or not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path) != str(row["pt_sha256"]).upper():
            raise RuntimeError("NCS PT SHA256 mismatch")
        return path

    def _load_raw_input(self, row: Mapping[str, str]) -> Tuple[Any, NCSInputGuard, Path]:
        path = self._assert_row(row)
        raw = torch.load(str(path), map_location="cpu", weights_only=False)
        guard = NCSInputGuard(raw)
        return raw, guard, path

    @staticmethod
    def _read_connectivity(path: Path, node_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        element_ids = []
        phase = []
        node_columns = []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"ElementID", "ElementType", "PhaseCode"} | {"N{}".format(i) for i in range(1, 9)}
            if not required.issubset(set(reader.fieldnames or ())):
                raise RuntimeError("connectivity header incomplete")
            for row in reader:
                if "C3D8" not in str(row["ElementType"]).upper():
                    raise RuntimeError("non-C3D8 element in NCS topology")
                element_ids.append(int(row["ElementID"]))
                phase.append(int(row["PhaseCode"]))
                node_columns.append([int(row["N{}".format(i)]) for i in range(1, 9)])
        ids = np.asarray(element_ids, dtype=np.int64)
        phase_array = np.asarray(phase, dtype=np.int64)
        connectivity_ids = np.asarray(node_columns, dtype=np.int64)
        mapped = np.searchsorted(node_ids, connectivity_ids)
        if mapped.min() < 0 or mapped.max() >= len(node_ids) or not np.array_equal(node_ids[mapped], connectivity_ids):
            raise RuntimeError("connectivity NodeID to GraphIdx mapping failed")
        return ids, phase_array, mapped.astype(np.int64, copy=False)

    @staticmethod
    def _physical_edges(connectivity: np.ndarray) -> torch.Tensor:
        undirected = connectivity[:, HEX_EDGES_LOCAL].reshape(-1, 2)
        undirected.sort(axis=1)
        undirected = np.unique(undirected[undirected[:, 0] != undirected[:, 1]], axis=0)
        forward = torch.from_numpy(undirected.T.copy()).long().contiguous()
        return torch.cat((forward, forward.flip(0)), dim=1).contiguous()

    def _orientation(self, path: Path, element_ids: np.ndarray) -> torch.Tensor:
        data = self.modules["orientation"].read_orientation_file(path)
        lookup = {int(value): index for index, value in enumerate(data.elem_ids)}
        if set(lookup) != set(map(int, element_ids)):
            raise RuntimeError("orientation/connectivity ElementID mismatch")
        order = np.asarray([lookup[int(value)] for value in element_ids], dtype=np.int64)
        q = np.asarray(data.Q[order], dtype=np.float32)
        check = self.modules["orientation"].validate_orientation_matrix(q)
        if float(np.max(check["orthogonality_error"])) > 1.0e-6 or float(np.min(check["determinant"])) <= 0.0:
            raise RuntimeError("invalid NCS orientation matrix")
        return torch.from_numpy(q)

    def _build_static(self, row: Mapping[str, str], x: np.ndarray, pos: np.ndarray) -> StaticTopology:
        key = str(row["graph_cache_key"])
        if key in self.static_cache:
            cached = self.static_cache[key]
            if not np.array_equal(cached.coordinates.numpy(), pos.astype(np.float32)):
                raise RuntimeError("cached topology coordinate drift")
            if not np.array_equal(cached.mat_tag_native.numpy(), x[:, 3].astype(np.float32)):
                raise RuntimeError("cached topology MatTag drift")
            return cached
        graph_path = NCS_ROOT / "graph_cache" / "graph_{}.pt".format(key)
        if not graph_path.is_file():
            raise FileNotFoundError(graph_path)
        graph = torch.load(str(graph_path), map_location="cpu", weights_only=False)
        node_ids = graph["node_ids"].detach().cpu().numpy().astype(np.int64, copy=False)
        if not np.all(node_ids[:-1] < node_ids[1:]):
            raise RuntimeError("NCS NodeID is not strictly increasing")
        if not np.array_equal(graph["x"].numpy(), x.astype(np.float32)) or not np.array_equal(graph["pos"].numpy(), pos.astype(np.float32)):
            raise RuntimeError("PT input differs from frozen NCS graph cache")
        source = source_geometry_paths(str(row["group_id"]))
        if sha256_file(source["connectivity"]) != str(row["source_element_connectivity_sha256"]).upper():
            raise RuntimeError("source connectivity SHA256 mismatch")
        if sha256_file(source["nodes"]) != str(row["source_node_coordinates_sha256"]).upper():
            raise RuntimeError("source node SHA256 mismatch")
        element_ids, element_phase, connectivity = self._read_connectivity(source["connectivity"], node_ids)
        if int(connectivity.shape[0]) != int(row["element_count"]):
            raise RuntimeError("element count mismatch")
        master = self.master[str(row["group_id"])]
        orientation_path = resolve_orientation(master, self.geometries)
        orientation_q = self._orientation(orientation_path, element_ids)
        coordinates = torch.from_numpy(pos.astype(np.float32, copy=False)).contiguous()
        connectivity_tensor = torch.from_numpy(connectivity.copy()).long().contiguous()
        element_continuous, centroids, span = self.modules["clean_v21"]._element_features(
            coordinates, connectivity_tensor, orientation_q
        )
        incidence_element = torch.arange(len(element_ids), dtype=torch.int64).repeat_interleave(8)
        incidence_node = connectivity_tensor.reshape(-1).contiguous()
        local_slot = torch.arange(8, dtype=torch.int64).repeat(len(element_ids))
        incidence_relative = (coordinates[incidence_node] - centroids[incidence_element]) / span
        natural_sign = torch.from_numpy(np.tile(NATURAL_SIGNS, (len(element_ids), 1))).float()
        physical_edges = self._physical_edges(connectivity)
        half = int(physical_edges.shape[1] // 2)
        source_phase_code = graph["phase_code"].detach().cpu().long().contiguous()
        mat_tag = torch.from_numpy(x[:, 3].astype(np.float32, copy=False)).contiguous()
        # The verified NCS legacy schema encodes PhaseCode as
        # 0=matrix, 1=fibre, 2=projected-interface, whereas the frozen V60
        # runtime contract uses 0=matrix, 1=projected-interface, 2=fibre.
        # Verify the source convention against MatTag first, then perform the
        # unique semantic recode required by the V60 adapter.
        source_expected_mat_tag = torch.empty_like(mat_tag)
        source_expected_mat_tag[source_phase_code == 0] = 0.0
        source_expected_mat_tag[source_phase_code == 1] = 1.0
        source_expected_mat_tag[source_phase_code == 2] = 0.5
        if not torch.equal(mat_tag, source_expected_mat_tag):
            raise RuntimeError("NCS source PhaseCode/MatTag mismatch")
        phase_code = torch.empty_like(source_phase_code)
        phase_code[mat_tag == 0.0] = 0
        phase_code[mat_tag == 0.5] = 1
        phase_code[mat_tag == 1.0] = 2
        metadata = {
            "physical_edge_contract": PHYSICAL_EDGE_CONTRACT,
            "unique_undirected_edge_count": half,
            "directed_edge_count": int(physical_edges.shape[1]),
            "each_direction_exactly_once": True,
            "pbc_mode": "DISABLED_PHYSICAL_EDGES_ONLY",
            "dynamic_topology": True,
            "graph_cache_key": key,
            "graph_cache_path": str(graph_path.resolve()),
            "graph_cache_sha256": sha256_file(graph_path),
            "node_source_path": str(source["nodes"].resolve()),
            "connectivity_source_path": str(source["connectivity"].resolve()),
            "orientation_path": str(orientation_path),
            "orientation_sha256": sha256_file(orientation_path),
            "node_mapping_sha256": array_sha256(node_ids),
            "connectivity_sha256": array_sha256(connectivity),
            "physical_edges_sha256": array_sha256(physical_edges.numpy()),
            "source_phase_code_convention": "NCS_LEGACY_0_MATRIX_1_FIBER_2_INTERFACE",
            "runtime_phase_code_convention": "V60_0_MATRIX_1_INTERFACE_2_FIBER",
            "source_phase_code_sha256": array_sha256(source_phase_code.numpy()),
            "runtime_phase_code_sha256": array_sha256(phase_code.numpy()),
        }
        value = StaticTopology(
            graph_cache_key=key,
            node_ids=torch.from_numpy(node_ids.copy()).long(),
            coordinates=coordinates,
            mat_tag_native=mat_tag,
            phase_code=phase_code,
            node_type=torch.from_numpy(x[:, 4].astype(np.int64, copy=False)).long(),
            connectivity=connectivity_tensor,
            element_ids=torch.from_numpy(element_ids.copy()).long(),
            element_phase_code=torch.from_numpy(element_phase.copy()).long(),
            orientation_q=orientation_q.float().contiguous(),
            element_continuous=element_continuous.float().contiguous(),
            incidence_node=incidence_node,
            incidence_element=incidence_element,
            local_slot=local_slot,
            incidence_relative=incidence_relative.float().contiguous(),
            natural_sign=natural_sign.contiguous(),
            physical_edges=physical_edges,
            metadata=metadata,
        )
        self.static_cache[key] = value
        return value

    def prepare_input(self, row: Mapping[str, str]) -> Tuple[Any, Any]:
        raw, guard, path = self._load_raw_input(row)
        x = self._numpy(guard.get("x")).astype(np.float32, copy=False)
        x_global = self._numpy(guard.get("x_global"))
        pos = self._numpy(guard.get("pos")).astype(np.float32, copy=False)
        edge_index_stored = self._numpy(guard.get("edge_index")).astype(np.int64, copy=False)
        edge_attr_stored = self._numpy(guard.get("edge_attr")).astype(np.float32, copy=False)
        metadata = {name: self._scalar(guard.get(name)) for name in (
            "group_index", "sample_id", "frame_id", "frame_local_idx", "macro_row"
        )}
        # NCS_GENERALIZATION_360_PYG_PT_V1 intentionally uses group_index as
        # the model/case identity and does not serialize the legacy model_id
        # attribute.  This is identity metadata only; no numerical model input
        # is changed.
        metadata["model_id"] = metadata["group_index"]
        if x.shape != (int(row["node_count"]), 5) or pos.shape != (int(row["node_count"]), 3):
            raise RuntimeError("NCS input tensor shape mismatch")
        if x_global.ndim == 1:
            x_global = x_global.reshape(1, -1)
        if x_global.shape != (1, 24):
            raise RuntimeError("NCS macro must be [1,24]")
        if metadata["frame_local_idx"] != int(row["frame_local_idx"]):
            raise RuntimeError("NCS frame-local identity mismatch")
        if metadata["group_index"] != int(row["group_index"]):
            raise RuntimeError("NCS group-index identity mismatch")
        macro_physical = np.asarray(
            self.decoder.scalers.macro.inverse_transform(x_global), dtype=np.float64
        )
        macro_normalized = self.modules["clean_physical"]._finite_transform_once(
            macro_physical, self.clean_scalers.macro, "macro"
        ).reshape(-1)
        static = self._build_static(row, x, pos)
        n = int(len(static.node_ids))
        zeros_u = torch.zeros((n, 3), dtype=torch.float32)
        zeros_s = torch.zeros((n, 6), dtype=torch.float32)
        zeros_le = torch.zeros((n, 6), dtype=torch.float32)
        zeros_sdv = torch.zeros((n, 5), dtype=torch.float32)
        clean = self.modules["clean_schema"].CleanGraphSample(
            node_input=torch.from_numpy(x.copy()).float(),
            node_continuous=torch.from_numpy(self.modules["clean_physical"].frame_free_node_continuous(pos)).float(),
            edge_index=static.physical_edges.clone(),
            edge_attr=torch.empty((static.physical_edges.shape[1], 0), dtype=torch.float32),
            coordinates=static.coordinates.clone(),
            macro_physical=torch.from_numpy(macro_physical.reshape(-1).astype(np.float32)),
            macro_normalized=torch.from_numpy(macro_normalized),
            target_physical={"U": zeros_u, "S": zeros_s, "LE": zeros_le, "SDV": zeros_sdv},
            target_normalized={"U": zeros_u.clone(), "S": zeros_s.clone(), "LE": zeros_le.clone()},
            derived_physical={"Mises_from_S6": torch.zeros((n, 1)), "Mises_legacy_label": torch.zeros((n, 1))},
            mat_tag_native=static.mat_tag_native.clone(),
            phase_code=static.phase_code.clone(),
            region_masks=self.modules["clean_physical"].build_region_masks(
                static.mat_tag_native.numpy(), atol=0.0
            )[1].as_torch_dict(),
            node_type=static.node_type.clone(),
            metadata={
                "contract_version": "NCS_DYNAMIC_TARGET_FREE_ADAPTER_V1",
                **self.modules["clean_schema"].canonical_macro_schema_binding(),
                "macro_schema_assertion_source": "NCS_LEGACY_INVERSE_THEN_FROZEN_V60_24D_ORDER",
                "source_group_id": str(row["group_id"]),
                "frame_order_metadata_only": int(row["frame_local_idx"]),
                "frame_id_metadata_only": int(row["frame_id"]),
                "frame_encoding_used": False,
                "sdv_normalization_policy": self.modules["clean_schema"].SDV_NORMALIZATION_POLICY,
                "sdv_target_contract": {
                    "actual_target_values_accessed": False,
                    "placeholder_fields_for_non_model_bridge_only": True,
                    "generic_sdv_scaler_used": False,
                },
                "normalization_trace": {"legacy_inverse_count": 1, "train_only_transform_count": 1, "normalization_depth": 1},
                "target_free_governance_wrapper": True,
                "graph_family": str(row["benchmark_class"]),
            },
            normalization_depth=1,
        )
        GraphSample = self.modules["graph"].GraphSample
        graph = GraphSample(
            coordinates=static.coordinates.clone(),
            node_continuous=clean.node_continuous.clone(),
            mat_category=static.phase_code.clone(),
            node_type_category=static.node_type.clone(),
            element_continuous=static.element_continuous.clone(),
            macro_normalized=clean.macro_normalized.detach().cpu().float(),
            connectivity=static.connectivity.clone(),
            incidence_node=static.incidence_node.clone(),
            incidence_element=static.incidence_element.clone(),
            local_slot=static.local_slot.clone(),
            incidence_relative=static.incidence_relative.clone(),
            natural_sign=static.natural_sign.clone(),
            physical_edges=static.physical_edges.clone(),
            pbc_edges=torch.empty((2, 0), dtype=torch.int64),
            pbc_shift=torch.empty((0, 3), dtype=torch.float32),
            pbc_axis_mask=torch.empty((0, 3), dtype=torch.float32),
            pbc_relation_type=torch.empty((0,), dtype=torch.int64),
            orientation_Q=static.orientation_q.clone(),
            dN_dX=torch.zeros((len(static.element_ids), 8, 3), dtype=torch.float32),
            geometry_valid=torch.zeros((len(static.element_ids),), dtype=torch.bool),
            u_true_physical=zeros_u,
            u_true_normalized=zeros_u.clone(),
            u_mean=torch.as_tensor(self.clean_scalers.u.mean_, dtype=torch.float32),
            u_scale=torch.as_tensor(self.clean_scalers.u.scale_, dtype=torch.float32),
            metadata=dict(static.metadata),
        )
        sample = self.modules["clean_v21"].CleanV21Sample(
            graph=graph,
            target={"U": zeros_u, "S": zeros_s, "LE": zeros_le},
            physical={"U": zeros_u, "S": zeros_s, "LE": zeros_le, "SDV": zeros_sdv},
            phase=static.phase_code.clone(),
            phase_validity=torch.zeros((3, 5), dtype=torch.bool),
            true_hkin_norm=None,
            meta={"target_free": True, "source_group_id": str(row["group_id"])},
        )
        TopologyMetadata = self.modules["adapter"].TopologyMetadata
        topology = TopologyMetadata(
            node_ids=static.node_ids.clone(),
            graph_indices=torch.arange(n, dtype=torch.int64),
            coordinates=static.coordinates.clone(),
            mat_tag_native=static.mat_tag_native.clone(),
            phase_code=static.phase_code.clone(),
            connectivity=static.connectivity.clone(),
            element_ids=static.element_ids.clone(),
            element_type="C3D8R",
            physical_edge_index=static.physical_edges.clone(),
            edge_attributes=None,
            source_group_id=str(row["group_id"]),
            frame_identity={
                "source_group_id": str(row["group_id"]),
                "source_sample_id": int(row["group_index"]),
                "model_id": metadata["model_id"],
                "frame_id": int(row["frame_id"]),
                "frame_local_idx": int(row["frame_local_idx"]),
            },
            node_mapping_sha256=static.metadata["node_mapping_sha256"],
            connectivity_sha256=static.metadata["connectivity_sha256"],
            physical_edges_sha256=static.metadata["physical_edges_sha256"],
        )
        # P0 fixed-topology inference can recover element phase from nodal
        # MatTag.  Dynamic NCS meshes also carry an authoritative element
        # PhaseCode in the hash-verified connectivity source.  Keep it as
        # topology provenance (never as a learned input) so the NCS execution
        # bridge can resolve the otherwise ambiguous mean-MatTag==0.5 case.
        topology.ncs_element_phase_code = static.element_phase_code.clone()
        topology.ncs_element_phase_source_sha256 = str(row["source_element_connectivity_sha256"]).upper()
        PreparedFrame = self.modules["adapter"].PreparedFrame
        ledger = {
            "entry": "NCS_LEGACY_COMPATIBLE_PT_TARGET_FREE_DYNAMIC_TOPOLOGY",
            "legacy_inverse_count": 1,
            "v60_transform_count": 1,
            "output_inverse_count": 1,
            "normalization_depth": 1,
            "source_path": str(path),
            "source_pt_sha256": str(row["pt_sha256"]).upper(),
            "stored_graph_edge_policy": "PHYSICAL_PLUS_PBC_NOT_USED_BY_V60",
            "model_graph_edge_policy": "PHYSICAL_EDGE_ONLY_REBUILT_FROM_HASH_BOUND_CONNECTIVITY",
            "target_used_by_prediction": False,
            "element_phase_used_as_model_input": False,
            "element_phase_source": "HASH_VERIFIED_SOURCE_CONNECTIVITY_PHASECODE",
        }
        prepared = PreparedFrame(sample, clean, dict(row), topology, ledger)
        record = {
            "group_id": str(row["group_id"]),
            "frame_local_idx": int(row["frame_local_idx"]),
            "pt_path": str(path),
            "pt_sha256": str(row["pt_sha256"]).upper(),
            "allowed_fields_accessed": list(guard.accessed),
            "target_value_access_count": int(guard.target_access_count),
            "x_sha256": array_sha256(x),
            "x_global_sha256": array_sha256(np.asarray(x_global, dtype=np.float32)),
            "stored_edge_index_sha256": array_sha256(edge_index_stored),
            "stored_edge_attr_sha256": array_sha256(edge_attr_stored),
            "model_physical_edges_sha256": static.metadata["physical_edges_sha256"],
            "normalization_depth": 1,
        }
        self.input_access_records.append(record)
        self.target_value_access_count += int(guard.target_access_count)
        return prepared, raw

    def decode_target_after_prediction(self, raw: Any) -> Dict[str, np.ndarray]:
        y = self._numpy(getattr(raw, "y")).astype(np.float32, copy=False)
        if y.ndim != 2 or y.shape[1] != 21:
            raise RuntimeError("legacy NCS target must be [N,21]")
        u = np.asarray(self.decoder.scalers.u.inverse_transform(y[:, 0:3]), dtype=np.float64)
        s7 = np.asarray(self.decoder.scalers.s.inverse_transform(y[:, 3:10]), dtype=np.float64)
        le = np.asarray(self.decoder.scalers.le.inverse_transform(y[:, 10:16]), dtype=np.float64)
        sdv = np.asarray(y[:, 16:21], dtype=np.float64)
        if not all(np.isfinite(value).all() for value in (u, s7, le, sdv)):
            raise RuntimeError("NCS target contains NaN/Inf")
        return {"U": u, "S6": s7[:, :6], "Mises_legacy": s7[:, 6:7], "LE": le, "SDV": sdv}


__all__ = ["NCSDynamicFinal21Adapter", "NCSInputGuard", "StaticTopology"]
