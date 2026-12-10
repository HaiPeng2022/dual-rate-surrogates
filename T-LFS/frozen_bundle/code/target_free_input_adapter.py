from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping

import numpy as np
import torch

from p0_02r1_common import MANIFEST, P0_02_ROOT, V60_ROOT, sha256_file


if str(P0_02_ROOT) not in sys.path:
    sys.path.insert(0, str(P0_02_ROOT))
DATA_CONTRACT = V60_ROOT / "01_data_contract"
if str(DATA_CONTRACT) not in sys.path:
    sys.path.insert(0, str(DATA_CONTRACT))

from final21_adapter import Final21Adapter, _PredecodedFactoryProxy, load_explicit_node_mapping  # noqa: E402
from clean_v21_factory import CleanV21Factory  # noqa: E402
from clean_physical_factory import (  # noqa: E402
    CLEAN_DATA_CONTRACT_VERSION, NORMALIZATION_DEPTH, NODE_TYPE_CONTRACT,
    SDV_NORMALIZATION_POLICY, CleanGraphSample, CleanPhysicalGraphFactory,
    _finite_transform_once, assert_development_path_allowed,
    assert_development_split_allowed, assert_manifest_matches_decoded_pt,
    assert_node_type_tensor_exact, build_region_masks, canonical_macro_schema_binding,
    frame_free_node_continuous,
)


ALLOWED_PT_FIELDS = (
    "x", "x_global", "pos", "edge_index", "edge_attr",
    "model_id", "sample_id", "frame_id", "frame_local_idx", "macro_row",
)
FORBIDDEN_TARGET_FIELDS = ("y", "target", "targets")


def _array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest().upper()


def _as_numpy(value: Any, name: str, ndim: int = None) -> np.ndarray:
    if torch.is_tensor(value):
        result = value.detach().cpu().numpy()
    else:
        result = np.asarray(value)
    if ndim is not None and result.ndim != ndim:
        raise ValueError("{} must be {}D, got {}".format(name, ndim, result.shape))
    return result


def _scalar_int(value: Any, name: str) -> int:
    array = _as_numpy(value, name).reshape(-1)
    if array.size != 1:
        raise ValueError("{} metadata is not scalar".format(name))
    numeric = float(array[0])
    if not np.isfinite(numeric) or not numeric.is_integer():
        raise ValueError("{} metadata is not an integer".format(name))
    return int(numeric)


class InputOnlyPTGuard:
    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self.accessed_fields = []
        self.target_value_access_count = 0

    def get(self, name: str) -> Any:
        if name in FORBIDDEN_TARGET_FIELDS:
            self.target_value_access_count += 1
            raise PermissionError("target field access forbidden: {}".format(name))
        if name not in ALLOWED_PT_FIELDS:
            raise PermissionError("unregistered PT field access: {}".format(name))
        if not hasattr(self._raw, name):
            raise AttributeError(name)
        self.accessed_fields.append(name)
        return getattr(self._raw, name)


class TargetFreeCleanPhysicalFactory:
    """Parent canonical input/scaler path with actual target values never dereferenced."""

    def __init__(self, base: CleanPhysicalGraphFactory) -> None:
        self.base = base
        self.decoder = base.decoder
        self.clean = base.clean
        self.require_pt_metadata = True
        self.mat_tag_atol = 0.0
        self._pt_load_count = 0
        self.target_value_access_count = 0
        self.access_records = []
        self.pt_sha256_by_path = {}

    @property
    def sample_cache_size(self) -> int:
        return 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    def get(self, row: Mapping[str, Any]) -> CleanGraphSample:
        split = assert_development_split_allowed(row.get("split", ""))
        pt_path = assert_development_path_allowed(row.get("absolute_path", ""))
        pt_path = Path(pt_path)
        if not pt_path.is_file() or pt_path.suffix.lower() != ".pt":
            raise FileNotFoundError(pt_path)
        pt_hash = sha256_file(pt_path)
        self.pt_sha256_by_path[str(pt_path.resolve())] = pt_hash
        try:
            raw = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        except TypeError:
            raw = torch.load(str(pt_path), map_location="cpu")
        guard = InputOnlyPTGuard(raw)
        x = _as_numpy(guard.get("x"), "x", 2).astype(np.float64, copy=False)
        x_global = _as_numpy(guard.get("x_global"), "x_global")
        pos = _as_numpy(guard.get("pos"), "pos", 2).astype(np.float64, copy=False)
        edge_index = _as_numpy(guard.get("edge_index"), "edge_index", 2).astype(np.int64, copy=False)
        edge_attr = _as_numpy(guard.get("edge_attr"), "edge_attr", 2).astype(np.float64, copy=False)
        metadata = {
            name: _scalar_int(guard.get(name), name)
            for name in ("model_id", "sample_id", "frame_id", "frame_local_idx", "macro_row")
        }
        if guard.target_value_access_count != 0:
            raise PermissionError("target value access guard triggered")
        del raw
        if x.ndim != 2 or x.shape[1] != 5:
            raise ValueError("stored input x must be [N,5]")
        if pos.shape != (x.shape[0], 3) or edge_index.shape[0] != 2:
            raise ValueError("input geometry shape mismatch")
        if not np.array_equal(x[:, :3].astype(np.float32), pos.astype(np.float32)):
            raise ValueError("x coordinate columns differ from pos")
        if x_global.ndim == 1:
            x_global = x_global.reshape(1, -1)
        if x_global.shape != (1, 24):
            raise ValueError("stored x_global must be [1,24]")
        # Match the authoritative legacy adapter's exact dtype and operation
        # order: the stored float32 x_global enters inverse_transform without a
        # prior float64 cast, and only the decoded physical result is promoted.
        macro_phys = np.asarray(
            self.decoder.scalers.macro.inverse_transform(x_global),
            dtype=np.float64,
        )
        if not np.isfinite(macro_phys).all():
            raise ValueError("decoded macro contains NaN/Inf")
        macro_norm = _finite_transform_once(macro_phys, self.clean.macro, "macro").reshape(-1)
        mat_native = np.asarray(x[:, 3], dtype=np.float64).reshape(-1)
        node_type = np.asarray(x[:, 4], dtype=np.float64).reshape(-1)
        phase_np, masks = build_region_masks(mat_native, atol=0.0)
        node_type_tensor = assert_node_type_tensor_exact(
            torch.from_numpy(node_type), expected_count=int(pos.shape[0]),
            label="{}:input-only.NodeType".format(pt_path),
        )
        node_type_exact = node_type_tensor.numpy()
        node_type_sha = _array_sha(np.asarray(node_type_exact, dtype=np.int64))
        decoded_identity = SimpleNamespace(path=pt_path, metadata=metadata)
        verified = assert_manifest_matches_decoded_pt(row, decoded_identity, pt_path)
        n = int(pos.shape[0])
        zeros_u = torch.zeros((n, 3), dtype=torch.float32)
        zeros_s = torch.zeros((n, 6), dtype=torch.float32)
        zeros_le = torch.zeros((n, 6), dtype=torch.float32)
        zeros_sdv = torch.zeros((n, 5), dtype=torch.float32)
        clean_metadata = {
            "contract_version": CLEAN_DATA_CONTRACT_VERSION,
            **canonical_macro_schema_binding(),
            "macro_schema_assertion_source": "V60_STORED_PT_LEGACY_DECODE_BRIDGE_FROZEN_ORDER",
            "pt_file": str(row.get("pt_file", pt_path.name)), "absolute_path": str(pt_path),
            "split": split, "source_group_id": str(row.get("source_sample_id", "")),
            "graph_family": str(row.get("graph_family", "")),
            "frame_id_metadata_only": row.get("frame_id"),
            "frame_order_metadata_only": row.get("frame_order", row.get("frame_local_idx")),
            "frame_encoding_used": False, "node_type_contract": NODE_TYPE_CONTRACT,
            "node_type_fail_closed": True, "node_type_repair_applied": False,
            "source_node_type_sha256": node_type_sha, "manifest_pt_metadata_required": True,
            "manifest_pt_metadata_verified": True, "verified_pt_identity": dict(verified),
            "sdv_normalization_policy": SDV_NORMALIZATION_POLICY,
            "sdv_target_contract": {
                "actual_target_values_accessed": False,
                "placeholder_fields_for_non_model_bridge_only": True,
                "generic_sdv_scaler_used": False,
            },
            "normalization_trace": {
                "stored_pt_input_macro": "legacy_inverse_to_physical",
                "stored_pt_target": "NOT_ACCESSED",
                "train_only_transform_count": 1, "normalization_depth": NORMALIZATION_DEPTH,
            },
            "legacy_adapter_sha256": self.decoder.adapter_sha256,
            "clean_scaler_sha256": dict(self.clean.sha256),
            "clean_scaler_macro_schema_binding": dict(self.clean.macro_schema_binding),
            "target_free_governance_wrapper": True,
        }
        sample = CleanGraphSample(
            node_input=torch.from_numpy(np.column_stack([pos, mat_native, node_type]).astype(np.float32)),
            node_continuous=torch.from_numpy(frame_free_node_continuous(pos)),
            edge_index=torch.from_numpy(np.asarray(edge_index, dtype=np.int64).copy()).long(),
            edge_attr=torch.from_numpy(np.asarray(edge_attr, dtype=np.float32).copy()),
            coordinates=torch.from_numpy(pos.astype(np.float32)),
            macro_physical=torch.from_numpy(macro_phys.reshape(-1).astype(np.float32)),
            macro_normalized=torch.from_numpy(macro_norm),
            target_physical={"U": zeros_u, "S": zeros_s, "LE": zeros_le, "SDV": zeros_sdv},
            target_normalized={"U": zeros_u.clone(), "S": zeros_s.clone(), "LE": zeros_le.clone()},
            derived_physical={"Mises_from_S6": torch.zeros((n, 1), dtype=torch.float32), "Mises_legacy_label": torch.zeros((n, 1), dtype=torch.float32)},
            mat_tag_native=torch.from_numpy(mat_native.astype(np.float32)),
            phase_code=torch.from_numpy(phase_np).long(), region_masks=masks.as_torch_dict(),
            node_type=torch.from_numpy(node_type_exact).long(), metadata=clean_metadata,
            normalization_depth=NORMALIZATION_DEPTH,
        )
        self._pt_load_count += 1
        self.target_value_access_count += guard.target_value_access_count
        self.access_records.append({
            "path": str(pt_path.resolve()), "pt_sha256": pt_hash,
            "allowed_fields_accessed": list(guard.accessed_fields),
            "target_value_access_count": guard.target_value_access_count,
            "source_x_sha256": _array_sha(np.asarray(x, dtype=np.float32)),
            "source_x_global_sha256": _array_sha(np.asarray(x_global, dtype=np.float32)),
            "source_edge_index_sha256": _array_sha(np.asarray(edge_index, dtype=np.int64)),
            "source_edge_attr_sha256": _array_sha(np.asarray(edge_attr, dtype=np.float32)),
        })
        return sample


class TargetFreeFinal21Adapter(Final21Adapter):
    def __init__(self) -> None:
        base = CleanPhysicalGraphFactory.from_paths(require_pt_metadata=True)
        self.factory = TargetFreeCleanPhysicalFactory(base)
        self.proxy = _PredecodedFactoryProxy(self.factory)
        self.bridge = CleanV21Factory(self.proxy)
        self.mapping = load_explicit_node_mapping()
        self.legacy_rows_opened = 0
        self.physical_inputs_prepared = 0

    def stats(self) -> Dict[str, Any]:
        result = super().stats()
        result.update({
            "target_value_access_count": self.factory.target_value_access_count,
            "target_free_governance_wrapper": True,
            "input_pt_records": list(self.factory.access_records),
        })
        return result


__all__ = ["TargetFreeFinal21Adapter"]
