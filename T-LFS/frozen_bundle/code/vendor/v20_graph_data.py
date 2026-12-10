"""Read one V20 graph while reusing verified Gate I1/P1/I3 utilities."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from torch import Tensor

import config_i4 as cfg

for directory in [cfg.PHYSICAL_ADAPTER_DIR, cfg.KINEMATICS_DIR,
                  cfg.NUMPY_GEOMETRY_DIR, cfg.ORIENTATION_UTILS_DIR]:
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import c3d8r_kinematics_utils as geometry_reference  # noqa: E402
from orientation_utils import read_orientation_file, validate_orientation_matrix  # noqa: E402
from v20_physical_adapter import (  # noqa: E402
    load_legacy_scalers, recover_physical_graph, recover_physical_u_macro,
)
from v20_c3d8r_kinematics import precompute_c3d8r_center_operators  # noqa: E402


NATURAL_SIGNS = np.asarray([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
], dtype=np.float32)


@dataclass
class GraphSample:
    coordinates: Tensor
    node_continuous: Tensor
    mat_category: Tensor
    node_type_category: Tensor
    element_continuous: Tensor
    macro_normalized: Tensor
    connectivity: Tensor
    incidence_node: Tensor
    incidence_element: Tensor
    local_slot: Tensor
    incidence_relative: Tensor
    natural_sign: Tensor
    physical_edges: Tensor
    pbc_edges: Tensor
    pbc_shift: Tensor
    pbc_axis_mask: Tensor
    pbc_relation_type: Tensor
    orientation_Q: Tensor
    dN_dX: Tensor
    geometry_valid: Tensor
    u_true_physical: Tensor
    u_true_normalized: Tensor
    u_mean: Tensor
    u_scale: Tensor
    metadata: Dict[str, Any]

    def to(self, device: torch.device) -> "GraphSample":
        values: Dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            values[item.name] = value.to(device, non_blocking=True) if isinstance(value, Tensor) else value
        return GraphSample(**values)


def _read_json(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def verify_gate_inputs() -> Dict[str, Any]:
    paths = [cfg.CLEAN_MANIFEST, cfg.I1_REPORT, cfg.I2_REPORT, cfg.P1_REPORT,
             cfg.P2_REPORT, cfg.I3_REPORT, cfg.NODE_COORDINATES_CSV,
             cfg.ELEMENT_CONNECTIVITY_CSV, cfg.PHYSICAL_EDGES_CSV,
             cfg.INCIDENCE_CSV, cfg.PBC_DIRECTED_CSV, cfg.V20_U_SCALER,
             cfg.V20_MACRO_SCALER, cfg.V20_LOSS_SCALES]
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing I4 inputs:\n" + "\n".join(missing))
    reports = {
        "i1": _read_json(cfg.I1_REPORT), "i2": _read_json(cfg.I2_REPORT),
        "p1": _read_json(cfg.P1_REPORT), "p2": _read_json(cfg.P2_REPORT),
        "i3": _read_json(cfg.I3_REPORT),
    }
    for key, expected in cfg.EXPECTED_VERDICTS.items():
        actual = reports[key].get("verdict")
        if actual != expected:
            raise RuntimeError(f"{key.upper()} verdict {actual!r}, expected {expected!r}")
    if reports["p2"].get("pbc_jump_loss_available", False):
        raise RuntimeError("I4 contract requires macro PBC loss disabled")
    return reports


def _load_decoders():
    return load_legacy_scalers(cfg.LEGACY_MACRO_SCALER, cfg.LEGACY_U_SCALER,
                               cfg.LEGACY_S_SCALER, cfg.LEGACY_LE_SCALER)


def select_samples(manifest: pd.DataFrame, decoders) -> pd.DataFrame:
    base = manifest[
        _bool(manifest["include_in_training"])
        & manifest["split"].astype(str).eq("train")
        & manifest["data_source"].astype(str).eq("original")
        & (pd.to_numeric(manifest["frame_local_idx"], errors="coerce") == cfg.SELECTION_FRAME_LOCAL_IDX)
    ].copy().sort_values(["model_id", "source_sample_id", "frame_id"])
    if base.empty:
        raise ValueError("No train-original frame_local_idx=2 candidates")

    primary: Optional[pd.Series] = None
    checked = 0
    # Fixed-structure/common-orientation candidates precede variable-VF rows.
    fixed = base[pd.to_numeric(base["source_sample_id"], errors="coerce") < 5000]
    positions = np.linspace(0, len(fixed) - 1,
                            min(cfg.SELECTION_SCAN_LIMIT, len(fixed)), dtype=np.int64)
    for _, row in fixed.iloc[np.unique(positions)].iterrows():
        physical = recover_physical_u_macro(Path(str(row["absolute_path"])), decoders)
        shear = float(np.max(np.abs(physical.macro.reshape(-1)[21:24])))
        checked += 1
        if shear > cfg.NONZERO_MACRO_SHEAR_THRESHOLD:
            primary = row.copy()
            primary["selection_reason"] = "train original; local frame 2; fixed structure; nonzero macro shear"
            break
    if primary is None:
        raise ValueError(f"No nonzero-shear primary sample found in first {checked} deterministic candidates")

    selected = [primary]
    if cfg.RUN_OPTIONAL_SECOND_SAMPLE_SELECTION:
        variable = base[pd.to_numeric(base["source_sample_id"], errors="coerce") >= 5000]
        variable = variable[variable["orientation_hash"].astype(str) != str(primary["orientation_hash"])]
        if not variable.empty:
            second = variable.iloc[0].copy()
            second["selection_reason"] = "optional variable-VF sample with different orientation hash"
            selected.append(second)
    result = pd.DataFrame(selected)
    result["fixed_or_variable_vf"] = np.where(
        pd.to_numeric(result["source_sample_id"]) < 5000, "fixed_structure", "variable_vf")
    return result.reset_index(drop=True)


def _align_orientation(path: Path, elem_ids: np.ndarray) -> np.ndarray:
    data = read_orientation_file(path)
    if data.report.get("duplicate_elem_count", 0) or data.report.get("malformed_line_count", 0):
        raise ValueError(f"Invalid orientation file: {path}")
    lookup = {int(value): i for i, value in enumerate(data.elem_ids)}
    if set(lookup) != set(map(int, elem_ids)):
        raise ValueError("Orientation/connectivity ElemID mismatch")
    Q = data.Q[np.asarray([lookup[int(value)] for value in elem_ids], dtype=np.int64)]
    check = validate_orientation_matrix(Q)
    if np.max(check["orthogonality_error"]) > 1e-8 or np.min(check["determinant"]) <= 0:
        raise ValueError("Orientation matrix validation failed")
    return Q.astype(np.float32)


def _categorize_mat_tag(values: np.ndarray) -> np.ndarray:
    result = np.empty(len(values), dtype=np.int64)
    result[values <= 0.25] = 0
    result[(values > 0.25) & (values < 0.75)] = 1
    result[values >= 0.75] = 2
    return result


def build_graph_sample(row: Mapping[str, Any]) -> Tuple[GraphSample, Dict[str, float]]:
    started = time.perf_counter()
    nodes = geometry_reference.read_node_geometry(cfg.NODE_COORDINATES_CSV, [])
    elements = geometry_reference.read_c3d8r_connectivity(
        cfg.ELEMENT_CONNECTIVITY_CSV, nodes, [], strict=True)
    coordinates_authority = np.asarray(nodes.coordinates, dtype=np.float64)
    connectivity = np.asarray(elements.node_rows, dtype=np.int64)
    if coordinates_authority.shape[0] != cfg.EXPECTED_NODES or connectivity.shape != (cfg.EXPECTED_ELEMENTS, 8):
        raise ValueError("Authoritative geometry count mismatch")

    decoders = _load_decoders()
    physical = recover_physical_graph(Path(str(row["absolute_path"])), decoders)
    if physical.pos.shape != coordinates_authority.shape:
        raise ValueError("PT/geometry node count mismatch")
    if not np.allclose(physical.pos, coordinates_authority, atol=2e-6, rtol=0):
        raise ValueError("Selected original PT coordinates differ from authoritative geometry")

    v20_u = joblib.load(cfg.V20_U_SCALER)
    v20_macro = joblib.load(cfg.V20_MACRO_SCALER)
    u_norm = v20_u.transform(physical.u).astype(np.float32)
    macro_norm = v20_macro.transform(physical.macro).reshape(-1).astype(np.float32)
    u_mean = np.asarray(v20_u.mean_, dtype=np.float32)
    u_scale = np.asarray(v20_u.scale_, dtype=np.float32)
    if not np.isfinite(physical.mat_tag).all() or not np.isfinite(physical.node_type).all():
        raise ValueError("MatTag/NodeType contains NaN/Inf")
    node_type_integer = np.rint(physical.node_type).astype(np.int64)
    if not np.allclose(node_type_integer, physical.node_type, atol=0, rtol=0) or not set(
            np.unique(node_type_integer)).issubset({0, 1}):
        raise ValueError(f"Unexpected NodeType values: {np.unique(physical.node_type)[:20]}")

    incidence = pd.read_csv(cfg.INCIDENCE_CSV)
    incidence = incidence.sort_values(["element_index", "local_slot"], kind="stable")
    inc_e = incidence["element_index"].to_numpy(np.int64)
    inc_n = incidence["node_index"].to_numpy(np.int64)
    slots = incidence["local_slot"].to_numpy(np.int64) - 1
    if len(incidence) != cfg.EXPECTED_INCIDENCE or not np.array_equal(
            inc_n.reshape(-1, 8), connectivity):
        raise ValueError("P1 incidence CSV does not preserve authoritative C3D8R slots")

    physical_edges_frame = pd.read_csv(cfg.PHYSICAL_EDGES_CSV)
    physical_edges = physical_edges_frame[["node_index_i", "node_index_j"]].to_numpy(np.int64).T
    if physical_edges.shape[1] != cfg.EXPECTED_PHYSICAL_EDGES:
        raise ValueError("Unique physical-edge count mismatch")

    pbc = pd.read_csv(cfg.PBC_DIRECTED_CSV).sort_values("directed_relation_id")
    pbc_edges = pbc[["source_node_index", "target_node_index"]].to_numpy(np.int64).T
    pbc_shift = pbc[["shift_x", "shift_y", "shift_z"]].to_numpy(np.float32)
    pbc_axis = (pbc[["shift_nx", "shift_ny", "shift_nz"]].to_numpy(np.int64) != 0).astype(np.float32)
    type_map = {"face": 0, "edge": 1, "corner": 2}
    pbc_type = pbc["relation_type"].map(type_map)
    if pbc_type.isna().any() or pbc_edges.shape[1] != cfg.EXPECTED_PBC_DIRECTED:
        raise ValueError("PBC relation schema/count mismatch")

    X = physical.pos.astype(np.float32)
    box_min, box_max = X.min(axis=0), X.max(axis=0)
    length = box_max - box_min
    if np.any(length <= 0):
        raise ValueError("Degenerate RVE dimensions")
    centre = 0.5 * (box_min + box_max)
    centered = (X - centre) / length
    phase = 2.0 * np.pi * (X - box_min) / length
    frame_one_hot = np.zeros((len(X), 3), dtype=np.float32)
    frame_index = int(row["frame_local_idx"])
    if frame_index not in (0, 1, 2):
        raise ValueError("frame_local_idx must be 0/1/2")
    frame_one_hot[:, frame_index] = 1.0
    node_continuous = np.concatenate([centered, np.sin(phase), np.cos(phase), frame_one_hot], axis=1)

    X_e = X[connectivity]
    centroids = X_e.mean(axis=1)
    centroid_norm = (centroids - centre) / length
    Q = _align_orientation(Path(str(row["orientation_file"])), elements.elem_ids)
    element_frame = np.zeros((len(connectivity), 3), dtype=np.float32)
    element_frame[:, frame_index] = 1.0
    element_continuous = np.concatenate([centroid_norm, Q[:, :, 0], Q[:, :, 1], element_frame], axis=1)
    relative = (X[inc_n] - centroids[inc_e]) / length
    natural = NATURAL_SIGNS[slots]

    X_t = torch.from_numpy(X)
    conn_t = torch.from_numpy(connectivity).long()
    operators = precompute_c3d8r_center_operators(
        X_t, conn_t, jacobian_det_floor=cfg.JACOBIAN_DET_FLOOR,
        jacobian_condition_max=cfg.JACOBIAN_CONDITION_MAX)
    if not bool(operators.valid_geometry_mask.all()):
        raise ValueError("Invalid C3D8R geometry in I4 graph")

    graph = GraphSample(
        coordinates=X_t, node_continuous=torch.from_numpy(node_continuous),
        mat_category=torch.from_numpy(_categorize_mat_tag(physical.mat_tag)),
        node_type_category=torch.from_numpy(node_type_integer),
        element_continuous=torch.from_numpy(element_continuous),
        macro_normalized=torch.from_numpy(macro_norm), connectivity=conn_t,
        incidence_node=torch.from_numpy(inc_n).long(), incidence_element=torch.from_numpy(inc_e).long(),
        local_slot=torch.from_numpy(slots).long(), incidence_relative=torch.from_numpy(relative.astype(np.float32)),
        natural_sign=torch.from_numpy(natural), physical_edges=torch.from_numpy(physical_edges).long(),
        pbc_edges=torch.from_numpy(pbc_edges).long(), pbc_shift=torch.from_numpy(pbc_shift / length),
        pbc_axis_mask=torch.from_numpy(pbc_axis), pbc_relation_type=torch.from_numpy(pbc_type.to_numpy(np.int64)),
        orientation_Q=torch.from_numpy(Q), dN_dX=operators.dN_dX_center,
        geometry_valid=operators.valid_geometry_mask, u_true_physical=torch.from_numpy(physical.u.astype(np.float32)),
        u_true_normalized=torch.from_numpy(u_norm), u_mean=torch.from_numpy(u_mean),
        u_scale=torch.from_numpy(u_scale), metadata={
            "pt_file": str(row["pt_file"]), "absolute_path": str(row["absolute_path"]),
            "sample_id": int(row["source_sample_id"]), "frame_id": int(row["frame_id"]),
            "frame_local_idx": frame_index, "model_id": int(row["model_id"]),
            "split": str(row["split"]), "orientation_hash": str(row["orientation_hash"]),
        })
    return graph, {"static_graph_build_seconds": time.perf_counter() - started}
