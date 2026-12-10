"""Static graph cache for V24C fast fullscale runtime."""
from __future__ import annotations

import hashlib
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import joblib
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
I4_DIR = ROOT / "V20/08_single_graph_preflight"
I1_DIR = ROOT / "V20/04_physical_data_adapter"
FULLFIELD_DIR = ROOT / "V20/14_v8_fullfield_exact"
ORIENTATION_DIR = ROOT / "V19/04_orientation_library"
for p in (I4_DIR, I1_DIR, FULLFIELD_DIR, ORIENTATION_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    import tqdm as _tqdm  # noqa: F401
except ModuleNotFoundError:
    import importlib.machinery
    fallback = types.ModuleType("tqdm")
    fallback.__spec__ = importlib.machinery.ModuleSpec("tqdm", loader=None)
    fallback.tqdm = lambda iterable=None, *args, **kwargs: iterable if iterable is not None else []
    sys.modules["tqdm"] = fallback

import config_i4 as i4_cfg  # noqa: E402
import config_fullfield as full_cfg  # noqa: E402
from orientation_utils import read_orientation_file, validate_orientation_matrix  # noqa: E402
from v20_physical_adapter import load_legacy_scalers  # noqa: E402


NATURAL_SIGNS = np.asarray([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
], dtype=np.float32)


class _StubData:
    def __init__(self, *args, **kwargs):
        self.__dict__.update(kwargs)
    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
    def __getattr__(self, name):
        store = self.__dict__.get("_store")
        if store is not None and hasattr(store, "_mapping") and name in store._mapping:
            return store._mapping[name]
        raise AttributeError(name)
    def keys(self):
        store = self.__dict__.get("_store")
        if store is not None and hasattr(store, "_mapping"):
            return list(store._mapping.keys())
        return [k for k in self.__dict__ if not k.startswith("_")]
    def __getitem__(self, key):
        return getattr(self, key)


class _StubStore:
    def __init__(self, *args, **kwargs):
        self._mapping: Dict[str, Any] = {}
        self.__dict__.update(kwargs)
    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
            self._mapping = self.__dict__.get("_mapping", self._mapping)
    def __getattr__(self, name):
        if name in self._mapping:
            return self._mapping[name]
        raise AttributeError(name)
    def __getitem__(self, key):
        return self._mapping[key]


class _StubAttr:
    pass


def install_torch_geometric_stub() -> None:
    if "torch_geometric" in sys.modules:
        return
    tg = types.ModuleType("torch_geometric")
    data_pkg = types.ModuleType("torch_geometric.data")
    data_mod = types.ModuleType("torch_geometric.data.data")
    storage_mod = types.ModuleType("torch_geometric.data.storage")
    data_mod.Data = _StubData
    data_mod.DataEdgeAttr = _StubAttr
    data_mod.DataTensorAttr = _StubAttr
    data_pkg.Data = _StubData
    storage_mod.GlobalStorage = _StubStore
    storage_mod.NodeStorage = _StubStore
    storage_mod.EdgeStorage = _StubStore
    storage_mod.BaseStorage = _StubStore
    sys.modules["torch_geometric"] = tg
    sys.modules["torch_geometric.data"] = data_pkg
    sys.modules["torch_geometric.data.data"] = data_mod
    sys.modules["torch_geometric.data.storage"] = storage_mod


def safe_load_pt(path: Path) -> Any:
    install_torch_geometric_stub()
    return torch.load(str(path), map_location="cpu", weights_only=False)


def tensor_hash(t: torch.Tensor, limit: int = 4096) -> str:
    arr = t.detach().cpu().contiguous().view(-1)
    if arr.numel() > limit:
        idx = torch.linspace(0, arr.numel() - 1, steps=limit).long()
        arr = arr[idx]
    return hashlib.sha256(arr.numpy().tobytes()).hexdigest()[:16]


def categorize_mat_tag(values: torch.Tensor) -> torch.Tensor:
    out = torch.empty(values.numel(), dtype=torch.long)
    flat = values.detach().cpu().float().view(-1)
    out[flat <= 0.25] = 0
    out[(flat > 0.25) & (flat < 0.75)] = 1
    out[flat >= 0.75] = 2
    return out


@dataclass
class StaticGraphContext:
    key: str
    incidence_node: torch.Tensor
    incidence_element: torch.Tensor
    local_slot: torch.Tensor
    natural_sign: torch.Tensor
    connectivity: torch.Tensor
    physical_edges: torch.Tensor
    pbc_edges: torch.Tensor
    pbc_shift: torch.Tensor
    pbc_axis_mask: torch.Tensor
    pbc_relation_type: torch.Tensor


class StaticGraphCache:
    def __init__(self) -> None:
        self._base_context: Optional[StaticGraphContext] = None
        self._last100_contexts: Dict[str, StaticGraphContext] = {}
        self._orientation: Dict[str, torch.Tensor] = {}
        self.base_hits = 0
        self.base_misses = 0
        self.last100_hits = 0
        self.last100_misses = 0

    @staticmethod
    def _read_common_context(key: str, node_count: int) -> StaticGraphContext:
        incidence = pd.read_csv(i4_cfg.INCIDENCE_CSV).sort_values(["element_index", "local_slot"], kind="stable")
        inc_e = torch.as_tensor(incidence["element_index"].to_numpy(np.int64), dtype=torch.long)
        inc_n = torch.as_tensor(incidence["node_index"].to_numpy(np.int64), dtype=torch.long)
        slots = torch.as_tensor(incidence["local_slot"].to_numpy(np.int64) - 1, dtype=torch.long)
        if int(inc_n.max().item()) >= int(node_count):
            raise ValueError(f"Incidence node index exceeds node_count={node_count}")
        connectivity = inc_n.view(-1, 8).contiguous()
        natural = torch.as_tensor(NATURAL_SIGNS[slots.numpy()], dtype=torch.float32)
        physical_edges = torch.empty((2, 0), dtype=torch.long)
        try:
            if Path(i4_cfg.PHYSICAL_EDGES_CSV).is_file():
                frame = pd.read_csv(i4_cfg.PHYSICAL_EDGES_CSV)
                physical_edges = torch.as_tensor(frame[["node_index_i", "node_index_j"]].to_numpy(np.int64).T, dtype=torch.long)
        except Exception:
            physical_edges = torch.empty((2, 0), dtype=torch.long)
        pbc_edges = torch.empty((2, 0), dtype=torch.long)
        pbc_shift = torch.empty((0, 3), dtype=torch.float32)
        pbc_axis = torch.empty((0, 3), dtype=torch.float32)
        pbc_type = torch.empty((0,), dtype=torch.long)
        return StaticGraphContext(
            key=key,
            incidence_node=inc_n,
            incidence_element=inc_e,
            local_slot=slots,
            natural_sign=natural,
            connectivity=connectivity,
            physical_edges=physical_edges,
            pbc_edges=pbc_edges,
            pbc_shift=pbc_shift,
            pbc_axis_mask=pbc_axis,
            pbc_relation_type=pbc_type,
        )

    def get_context(self, row: Mapping[str, Any], data: Any) -> StaticGraphContext:
        graph_family = str(row.get("graph_family", "unknown_graph_family"))
        node_count = int(getattr(data, "pos").shape[0])
        if graph_family == "base_graph_5000":
            if self._base_context is None:
                self.base_misses += 1
                self._base_context = self._read_common_context("base_graph_5000", node_count)
            else:
                self.base_hits += 1
            return self._base_context
        key = str(row.get("graph_signature") or f"{graph_family}:{node_count}:{tensor_hash(getattr(data, 'pos'))}")
        if key not in self._last100_contexts:
            self.last100_misses += 1
            self._last100_contexts[key] = self._read_common_context(key, node_count)
        else:
            self.last100_hits += 1
        return self._last100_contexts[key]

    def orientation(self, row: Mapping[str, Any], element_count: int) -> torch.Tensor:
        path = str(row.get("orientation_file") or "")
        key = path or f"identity:{element_count}"
        if key in self._orientation:
            return self._orientation[key]
        if path and Path(path).is_file():
            try:
                data = read_orientation_file(Path(path))
                q = data.Q.astype(np.float32)
                check = validate_orientation_matrix(q)
                if q.shape[0] == element_count and np.max(check["orthogonality_error"]) <= 1e-6:
                    value = torch.from_numpy(q)
                else:
                    value = torch.eye(3, dtype=torch.float32).view(1, 3, 3).repeat(element_count, 1, 1)
            except Exception:
                value = torch.eye(3, dtype=torch.float32).view(1, 3, 3).repeat(element_count, 1, 1)
        else:
            value = torch.eye(3, dtype=torch.float32).view(1, 3, 3).repeat(element_count, 1, 1)
        self._orientation[key] = value
        return value

    def cache_stats(self) -> Dict[str, int]:
        return {
            "base_graph_cache_hit": self.base_hits,
            "base_graph_cache_miss": self.base_misses,
            "last100_cache_size": len(self._last100_contexts),
            "last100_cache_hit": self.last100_hits,
            "last100_cache_miss": self.last100_misses,
            "orientation_cache_size": len(self._orientation),
            "static_geometry_cache_size": int((1 if self._base_context is not None else 0) + len(self._last100_contexts)),
        }

    def write_stats(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.cache_stats(), indent=2), encoding="utf-8")


def load_scalers() -> tuple[Any, Any, Any, Any]:
    legacy = load_legacy_scalers(
        i4_cfg.LEGACY_MACRO_SCALER,
        i4_cfg.LEGACY_U_SCALER,
        i4_cfg.LEGACY_S_SCALER,
        i4_cfg.LEGACY_LE_SCALER,
    )
    clean = joblib.load(full_cfg.FULLFIELD_SCALERS)
    u_scaler = joblib.load(full_cfg.V20_U_SCALER)
    macro_scaler = joblib.load(full_cfg.V20_MACRO_SCALER)
    return legacy, clean, u_scaler, macro_scaler
