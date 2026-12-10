from __future__ import annotations

import csv
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch

from p0_02_common import MANIFEST, PROJECT_ROOT, V60_ROOT, assert_path_allowed, sha256_file


DATA_CONTRACT = V60_ROOT / "01_data_contract"
for directory in (DATA_CONTRACT,):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from clean_physical_factory import CleanPhysicalGraphFactory  # noqa: E402
from clean_v21_factory import CleanV21Factory  # noqa: E402


INCIDENCE_SOURCE = PROJECT_ROOT / "V20/06_pbc_validation/outputs/node_element_incidence.csv"


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest().upper()


@dataclass
class TopologyMetadata:
    node_ids: torch.Tensor
    graph_indices: torch.Tensor
    coordinates: torch.Tensor
    mat_tag_native: torch.Tensor
    phase_code: torch.Tensor
    connectivity: torch.Tensor
    element_ids: torch.Tensor
    element_type: str
    physical_edge_index: torch.Tensor
    edge_attributes: Optional[torch.Tensor]
    source_group_id: str
    frame_identity: Mapping[str, Any]
    node_mapping_sha256: str
    connectivity_sha256: str
    physical_edges_sha256: str

    @property
    def num_nodes(self) -> int:
        return int(self.node_ids.numel())

    @property
    def num_elements(self) -> int:
        return int(self.connectivity.shape[0])


@dataclass
class PreparedFrame:
    sample: Any
    clean: Any
    row: Mapping[str, Any]
    topology: TopologyMetadata
    adapter_ledger: Dict[str, Any]


class _PredecodedFactoryProxy:
    def __init__(self, original: CleanPhysicalGraphFactory) -> None:
        self.original = original
        self.current = None
        self.expected_path = None

    def set_current(self, clean: Any, row: Mapping[str, Any]) -> None:
        if self.current is not None:
            raise RuntimeError("predecoded proxy already contains a sample")
        self.current = clean
        self.expected_path = str(Path(str(row["absolute_path"])).resolve()).lower()

    def get(self, row: Mapping[str, Any]) -> Any:
        if self.current is None:
            raise RuntimeError("predecoded proxy has no current sample")
        observed = str(Path(str(row["absolute_path"])).resolve()).lower()
        if observed != self.expected_path:
            raise RuntimeError("predecoded proxy row identity mismatch")
        value = self.current
        self.current = None
        self.expected_path = None
        return value

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)


def load_explicit_node_mapping(path: Path = INCIDENCE_SOURCE) -> Dict[str, Any]:
    assert_path_allowed(path)
    node_to_graph: Dict[int, int] = {}
    graph_to_node: Dict[int, int] = {}
    element_ids: Dict[int, int] = {}
    row_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"ElemID", "element_index", "local_slot", "NodeID", "node_index"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise RuntimeError("incidence mapping header incomplete")
        for row in reader:
            row_count += 1
            node_id = int(row["NodeID"])
            graph_idx = int(row["node_index"])
            element_id = int(row["ElemID"])
            element_idx = int(row["element_index"])
            if node_id in node_to_graph and node_to_graph[node_id] != graph_idx:
                raise RuntimeError("NodeID has multiple GraphIdx values")
            if graph_idx in graph_to_node and graph_to_node[graph_idx] != node_id:
                raise RuntimeError("GraphIdx has multiple NodeID values")
            if element_idx in element_ids and element_ids[element_idx] != element_id:
                raise RuntimeError("element index has multiple element IDs")
            node_to_graph[node_id] = graph_idx
            graph_to_node[graph_idx] = node_id
            element_ids[element_idx] = element_id
    ordered_graph = sorted(graph_to_node)
    if ordered_graph != list(range(len(ordered_graph))):
        raise RuntimeError("explicit GraphIdx mapping is not contiguous")
    ordered_elements = sorted(element_ids)
    if ordered_elements != list(range(len(ordered_elements))):
        raise RuntimeError("explicit element index mapping is not contiguous")
    node_ids = np.asarray([graph_to_node[index] for index in ordered_graph], dtype=np.int64)
    element_id_values = np.asarray([element_ids[index] for index in ordered_elements], dtype=np.int64)
    mapping_digest = hashlib.sha256()
    for node_id in sorted(node_to_graph):
        mapping_digest.update(("{},{}\n".format(node_id, node_to_graph[node_id])).encode("ascii"))
    return {
        "node_ids": torch.from_numpy(node_ids),
        "graph_indices": torch.arange(len(node_ids), dtype=torch.int64),
        "element_ids": torch.from_numpy(element_id_values),
        "node_count": len(node_ids),
        "element_count": len(element_id_values),
        "incidence_row_count": row_count,
        "mapping_sha256": mapping_digest.hexdigest().upper(),
        "source_sha256": sha256_file(path),
        "source_path": str(path.resolve()),
    }


class Final21Adapter:
    """Canonical two-entry adapter; model normalization depth is always one."""

    def __init__(self, require_pt_metadata: bool = True) -> None:
        self.factory = CleanPhysicalGraphFactory.from_paths(
            require_pt_metadata=require_pt_metadata
        )
        self.proxy = _PredecodedFactoryProxy(self.factory)
        self.bridge = CleanV21Factory(self.proxy)
        self.mapping = load_explicit_node_mapping()
        self.legacy_rows_opened = 0
        self.physical_inputs_prepared = 0

    def _topology(
        self,
        clean: Any,
        sample: Any,
        row: Mapping[str, Any],
    ) -> TopologyMetadata:
        graph = sample.graph
        node_count = int(graph.coordinates.shape[0])
        element_count = int(graph.connectivity.shape[0])
        if node_count != int(self.mapping["node_count"]):
            raise RuntimeError("validation graph node count differs from explicit mapping")
        if element_count != int(self.mapping["element_count"]):
            raise RuntimeError("validation graph element count differs from explicit mapping")
        connectivity = graph.connectivity.detach().cpu().long().contiguous()
        if connectivity.ndim != 2 or connectivity.shape[1] != 8:
            raise RuntimeError("SDV1 topology must be C3D8R [E,8]")
        if int(connectivity.min()) < 0 or int(connectivity.max()) >= node_count:
            raise RuntimeError("connectivity references invalid GraphIdx")
        mat_tag = clean.mat_tag_native.detach().cpu().float().reshape(-1).contiguous()
        phase = clean.phase_code.detach().cpu().long().reshape(-1).contiguous()
        if not bool(torch.isin(mat_tag, torch.tensor([0.0, 0.5, 1.0])).all()):
            raise RuntimeError("mat_tag_native outside exact {0,0.5,1} contract")
        if not bool(torch.isin(phase, torch.tensor([0, 1, 2])).all()):
            raise RuntimeError("phase_code outside exact {0,1,2} cross-check domain")
        expected_phase = torch.empty_like(phase)
        expected_phase[mat_tag == 0.0] = 0
        expected_phase[mat_tag == 0.5] = 1
        expected_phase[mat_tag == 1.0] = 2
        if not torch.equal(phase, expected_phase):
            raise RuntimeError("phase_code/mat_tag_native exact cross-check failed")
        edges = graph.physical_edges.detach().cpu().long().contiguous()
        return TopologyMetadata(
            node_ids=self.mapping["node_ids"].clone(),
            graph_indices=self.mapping["graph_indices"].clone(),
            coordinates=graph.coordinates.detach().cpu().float().contiguous(),
            mat_tag_native=mat_tag,
            phase_code=phase,
            connectivity=connectivity,
            element_ids=self.mapping["element_ids"].clone(),
            element_type="C3D8R",
            physical_edge_index=edges,
            edge_attributes=None,
            source_group_id=str(row["split_group"]),
            frame_identity={
                "source_group_id": int(row["split_group"]),
                "source_sample_id": int(row["source_sample_id"]),
                "model_id": int(row["model_id"]),
                "frame_id": int(row["frame_id"]),
                "frame_local_idx": int(row["frame_local_idx"]),
            },
            node_mapping_sha256=str(self.mapping["mapping_sha256"]),
            connectivity_sha256=array_sha256(connectivity.numpy()),
            physical_edges_sha256=array_sha256(edges.numpy()),
        )

    def prepare_legacy_row(self, row: Mapping[str, Any]) -> PreparedFrame:
        split = str(row.get("split", "")).strip().lower()
        if split not in ("train", "val", "validation"):
            raise PermissionError("only development manifest train/validation rows are allowed")
        path = Path(str(row.get("absolute_path", "")))
        assert_path_allowed(path)
        if path.suffix.lower() != ".pt" or not path.is_file():
            raise FileNotFoundError(path)
        clean = self.factory.get(row)
        self.proxy.set_current(clean, row)
        sample = self.bridge.get(row)
        if self.proxy.current is not None:
            raise RuntimeError("canonical predecoded sample not consumed exactly once")
        self.legacy_rows_opened += 1
        ledger = {
            "entry": "legacy_compatible_pt",
            "legacy_inverse_count": 1,
            "v60_transform_count": 1,
            "output_inverse_count": 1,
            "normalization_depth": 1,
            "source_path": str(path.resolve()),
            "manifest_sha256": sha256_file(MANIFEST),
            "predicted_physical_LE_restandardized_for_SDV1": False,
        }
        return PreparedFrame(sample, clean, dict(row), self._topology(clean, sample, row), ledger)

    def prepare_physical_input(
        self,
        *,
        clean_physical: Any,
        graph_sample: Any,
        row_identity: Mapping[str, Any],
    ) -> PreparedFrame:
        """Accept a caller-validated physical clean sample and once-transformed graph.

        This entry never performs a legacy inverse.  Construction of arbitrary
        variable-mesh graph tensors remains an explicit caller responsibility;
        topology and schema checks are still enforced here.
        """
        if int(getattr(clean_physical, "normalization_depth", -1)) != 1:
            raise RuntimeError("physical input must carry exactly one V60 transform")
        sample = graph_sample
        row = dict(row_identity)
        row.setdefault("split_group", row.get("source_group_id"))
        row.setdefault("source_sample_id", row.get("source_group_id"))
        row.setdefault("model_id", 0)
        row.setdefault("frame_id", row.get("frame_local_idx", 0))
        topology = self._topology(clean_physical, sample, row)
        self.physical_inputs_prepared += 1
        ledger = {
            "entry": "external_physical_input",
            "legacy_inverse_count": 0,
            "v60_transform_count": 1,
            "output_inverse_count": 1,
            "normalization_depth": 1,
            "predicted_physical_LE_restandardized_for_SDV1": False,
        }
        return PreparedFrame(sample, clean_physical, row, topology, ledger)

    def stats(self) -> Dict[str, Any]:
        return {
            "legacy_rows_opened": self.legacy_rows_opened,
            "physical_inputs_prepared": self.physical_inputs_prepared,
            "factory_pt_load_count": getattr(self.factory, "_pt_load_count", None),
            "sample_cache_size": self.factory.sample_cache_size,
            "node_mapping_source": self.mapping["source_path"],
            "node_mapping_sha256": self.mapping["mapping_sha256"],
        }


__all__ = [
    "Final21Adapter",
    "PreparedFrame",
    "TopologyMetadata",
    "load_explicit_node_mapping",
]

