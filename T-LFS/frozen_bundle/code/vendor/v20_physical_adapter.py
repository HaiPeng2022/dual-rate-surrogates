"""Read-only physical-space adapter for the legacy normalized PyG files.

This module defines the verified legacy storage schema only.  Legacy scalers are
used exclusively to decode file-format values into physical space; they are not
V20 training scalers.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch


U_COLUMNS = ["U1", "U2", "U3"]
S_COLUMNS = ["S11", "S22", "S33", "S12", "S13", "S23", "Mises"]
LE_COLUMNS = ["LE11", "LE22", "LE33", "LE12", "LE13", "LE23"]
SDV_COLUMNS = ["SDV1", "SDV13", "SDV14", "SDV15", "SDV16"]
MACRO_STRAIN_COLUMNS = [
    "Avg_Strain_11", "Avg_Strain_22", "Avg_Strain_33",
    "Avg_Strain_12", "Avg_Strain_13", "Avg_Strain_23",
]

Y_SLICES = {
    "U": slice(0, 3),
    "S": slice(3, 10),
    "LE": slice(10, 16),
    "SDV": slice(16, 21),
}
EXPECTED_X_DIM = 5
EXPECTED_Y_DIM = 21
EXPECTED_MACRO_DIM = 24


@dataclass(frozen=True)
class LegacyScalers:
    macro: Any
    u: Any
    s: Any
    le: Any
    paths: Mapping[str, str]
    sha256: Mapping[str, str]


@dataclass
class PhysicalGraph:
    path: Path
    u: np.ndarray
    s: np.ndarray
    le: np.ndarray
    sdv: np.ndarray
    macro: np.ndarray
    pos: np.ndarray
    mat_tag: np.ndarray
    node_type: np.ndarray
    x: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    metadata: Dict[str, Optional[int]]


@dataclass
class PhysicalUMacro:
    path: Path
    u: np.ndarray
    macro: np.ndarray
    metadata: Dict[str, Optional[int]]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def safe_torch_load(path: Path) -> Any:
    """Load a trusted project PT on CPU without importing historical code."""
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def _require_file(path: Path, label: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path


def _feature_count(scaler: Any) -> Optional[int]:
    value = getattr(scaler, "n_features_in_", None)
    return int(value) if value is not None else None


def load_legacy_scalers(
    macro_path: Path, u_path: Path, s_path: Path, le_path: Path
) -> LegacyScalers:
    paths = {
        "macro": _require_file(macro_path, "legacy macro scaler"),
        "u": _require_file(u_path, "legacy U scaler"),
        "s": _require_file(s_path, "legacy S scaler"),
        "le": _require_file(le_path, "legacy LE scaler"),
    }
    objects = {name: joblib.load(str(path)) for name, path in paths.items()}
    expected = {"macro": 24, "u": 3, "s": 7, "le": 6}
    for name, scaler in objects.items():
        if not hasattr(scaler, "inverse_transform"):
            raise TypeError(f"Legacy {name} scaler lacks inverse_transform")
        observed = _feature_count(scaler)
        if observed is not None and observed != expected[name]:
            raise ValueError(
                f"Legacy {name} scaler dimension {observed} != {expected[name]}"
            )
    return LegacyScalers(
        macro=objects["macro"], u=objects["u"], s=objects["s"], le=objects["le"],
        paths={k: str(v) for k, v in paths.items()},
        sha256={k: sha256_file(v) for k, v in paths.items()},
    )


def _as_numpy(value: Any, name: str, ndim: Optional[int] = None) -> np.ndarray:
    if torch.is_tensor(value):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} ndim {array.ndim} != {ndim}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN/Inf")
    return array


def scalar_int(value: Any, name: str, required: bool = True) -> Optional[int]:
    if value is None:
        if required:
            raise ValueError(f"Missing metadata {name}")
        return None
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(f"Metadata {name} is not scalar")
        value = value.detach().cpu().item()
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"Metadata {name} is not scalar")
    return int(array.reshape(-1)[0])


def recover_physical_graph(
    pt_path: Path, scalers: LegacyScalers, require_metadata: bool = True
) -> PhysicalGraph:
    pt_path = _require_file(pt_path, "PT")
    data = safe_torch_load(pt_path)
    required = ["x", "y", "x_global", "pos", "edge_index", "edge_attr"]
    missing = [name for name in required if not hasattr(data, name)]
    if missing:
        raise ValueError(f"{pt_path.name} missing PT attributes: {missing}")

    x = _as_numpy(data.x, "x", 2).astype(np.float64, copy=False)
    y = _as_numpy(data.y, "y", 2).astype(np.float64, copy=False)
    x_global = _as_numpy(data.x_global, "x_global")
    pos = _as_numpy(data.pos, "pos", 2).astype(np.float64, copy=False)
    edge_index = _as_numpy(data.edge_index, "edge_index", 2).astype(np.int64, copy=False)
    edge_attr = _as_numpy(data.edge_attr, "edge_attr", 2).astype(np.float64, copy=False)
    if x.shape[1] != EXPECTED_X_DIM or y.shape[1] != EXPECTED_Y_DIM:
        raise ValueError(f"Unexpected x/y shape in {pt_path}: {x.shape}, {y.shape}")
    if pos.shape != (x.shape[0], 3) or edge_index.shape[0] != 2:
        raise ValueError(f"Geometry shape mismatch in {pt_path}")
    if not np.allclose(x[:, :3], pos, atol=1e-7, rtol=0.0):
        raise ValueError(f"x coordinate columns differ from pos in {pt_path}")
    if x_global.ndim == 1:
        x_global = x_global.reshape(1, -1)
    if x_global.shape != (1, EXPECTED_MACRO_DIM):
        raise ValueError(f"Unexpected x_global shape {x_global.shape} in {pt_path}")

    u = scalers.u.inverse_transform(y[:, Y_SLICES["U"]])
    s = scalers.s.inverse_transform(y[:, Y_SLICES["S"]])
    le = scalers.le.inverse_transform(y[:, Y_SLICES["LE"]])
    macro = scalers.macro.inverse_transform(x_global)
    sdv = y[:, Y_SLICES["SDV"]].copy()
    for name, array in {"U": u, "S": s, "LE": le, "SDV": sdv, "macro": macro}.items():
        if not np.isfinite(array).all():
            raise ValueError(f"Recovered {name} contains NaN/Inf in {pt_path}")

    metadata = {}
    for name in ["model_id", "sample_id", "frame_id", "frame_local_idx", "macro_row"]:
        metadata[name] = scalar_int(
            getattr(data, name, None), name, required=require_metadata
        )
    return PhysicalGraph(
        path=pt_path,
        u=np.asarray(u, dtype=np.float64),
        s=np.asarray(s, dtype=np.float64),
        le=np.asarray(le, dtype=np.float64),
        sdv=np.asarray(sdv, dtype=np.float64),
        macro=np.asarray(macro, dtype=np.float64),
        pos=pos,
        mat_tag=x[:, 3].copy(),
        node_type=x[:, 4].copy(),
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        metadata=metadata,
    )


def recover_physical_u_macro(
    pt_path: Path, scalers: LegacyScalers, require_metadata: bool = True
) -> PhysicalUMacro:
    """Fast Stage-A reader that decodes only U and the 24-D macro vector."""
    pt_path = _require_file(pt_path, "PT")
    data = safe_torch_load(pt_path)
    if not hasattr(data, "y") or not hasattr(data, "x_global"):
        raise ValueError(f"{pt_path.name} lacks y or x_global")
    y = _as_numpy(data.y, "y", 2).astype(np.float64, copy=False)
    macro_norm = _as_numpy(data.x_global, "x_global")
    if y.shape[1] != EXPECTED_Y_DIM:
        raise ValueError(f"Unexpected y shape {y.shape} in {pt_path}")
    if macro_norm.ndim == 1:
        macro_norm = macro_norm.reshape(1, -1)
    if macro_norm.shape != (1, EXPECTED_MACRO_DIM):
        raise ValueError(f"Unexpected x_global shape {macro_norm.shape} in {pt_path}")
    u = np.asarray(
        scalers.u.inverse_transform(y[:, Y_SLICES["U"]]), dtype=np.float64
    )
    macro = np.asarray(scalers.macro.inverse_transform(macro_norm), dtype=np.float64)
    if not np.isfinite(u).all() or not np.isfinite(macro).all():
        raise ValueError(f"Decoded U/macro contains NaN/Inf in {pt_path}")
    metadata = {}
    for name in ["model_id", "sample_id", "frame_id", "frame_local_idx", "macro_row"]:
        metadata[name] = scalar_int(
            getattr(data, name, None), name, required=require_metadata
        )
    return PhysicalUMacro(path=pt_path, u=u, macro=macro, metadata=metadata)


def resolve_legacy_windows_path(value: str, project_drive: str = "H") -> Path:
    """Resolve historical 'H:model31\\file.csv' into 'H:\\model31\\file.csv'."""
    text = str(value).strip().strip('"')
    if not text:
        raise ValueError("Empty source CSV path")
    match = re.match(r"^([A-Za-z]):(?![\\/])(.*)$", text)
    if match:
        text = f"{match.group(1)}:\\{match.group(2)}"
    path = Path(text)
    if not path.is_absolute() and re.match(r"^[A-Za-z]:", text) is None:
        path = Path(f"{project_drive}:\\") / path
    return path


def read_csv_frame_preserve_order(
    csv_path: Path,
    frame_id: int,
    required_columns: Sequence[str],
    chunksize: int = 100_000,
) -> pd.DataFrame:
    csv_path = _require_file(csv_path, "raw field CSV")
    header = pd.read_csv(csv_path, nrows=0)
    missing = [name for name in required_columns if name not in header.columns]
    if missing:
        raise ValueError(f"{csv_path} missing columns: {missing}")
    pieces: List[pd.DataFrame] = []
    for chunk in pd.read_csv(
        csv_path, usecols=list(required_columns), chunksize=chunksize,
        low_memory=False,
    ):
        frame_numeric = pd.to_numeric(chunk["FrameID"], errors="raise")
        selected = chunk.loc[frame_numeric == int(frame_id)]
        if not selected.empty:
            pieces.append(selected.copy())
    if not pieces:
        raise ValueError(f"FrameID {frame_id} not found in {csv_path}")
    result = pd.concat(pieces, axis=0, ignore_index=True)
    if result["NodeID"].duplicated().any():
        raise ValueError(f"Duplicate NodeID in frame {frame_id}: {csv_path}")
    return result


def load_geometry_nodes(path: Path) -> pd.DataFrame:
    path = _require_file(path, "node_coordinates.csv")
    frame = pd.read_csv(path)
    required = ["NodeID", "NodeType", "X", "Y", "Z"]
    missing = [name for name in required if name not in frame.columns]
    if missing or frame["NodeID"].duplicated().any():
        raise ValueError(f"Invalid node geometry; missing={missing}")
    numeric = frame[required].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy(np.float64)).all():
        raise ValueError("node_coordinates.csv contains NaN/Inf")
    return numeric


def array_metrics(true: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    true = np.asarray(true, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    if true.shape != pred.shape or true.size == 0:
        raise ValueError(f"Metric shape mismatch {true.shape} vs {pred.shape}")
    error = pred - true
    return {
        "count": int(true.size),
        "max_absolute_error": float(np.max(np.abs(error))),
        "mean_absolute_error": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "bias": float(np.mean(error)),
        "true_max_abs": float(np.max(np.abs(true))),
        "nan_inf_count": int((~np.isfinite(true)).sum() + (~np.isfinite(pred)).sum()),
    }


def compare_components(
    true: np.ndarray,
    pred: np.ndarray,
    names: Sequence[str],
    atol: float,
    rtol: float,
) -> List[Dict[str, Any]]:
    true = np.asarray(true, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if true.shape != pred.shape or true.ndim != 2 or true.shape[1] != len(names):
        raise ValueError(f"Component shape mismatch {true.shape}, {pred.shape}, {len(names)}")
    rows = []
    for index, name in enumerate(names):
        metrics = array_metrics(true[:, index], pred[:, index])
        metrics.update({
            "component": name,
            "atol": float(atol),
            "rtol": float(rtol),
            "pass": bool(np.allclose(pred[:, index], true[:, index], atol=atol, rtol=rtol)),
        })
        rows.append(metrics)
    return rows


def rve_bounds(pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = np.asarray(pos, dtype=np.float64)
    minimum = pos.min(axis=0)
    maximum = pos.max(axis=0)
    dims = maximum - minimum
    if np.any(dims <= 1e-12):
        raise ValueError(f"Invalid RVE dimensions {dims}")
    return minimum, maximum, dims


def periodic_translate(pos: np.ndarray, shift_ratio: Sequence[float]) -> np.ndarray:
    minimum, _, dims = rve_bounds(pos)
    shift = np.asarray(shift_ratio, dtype=np.float64) * dims
    return np.mod(pos + shift - minimum, dims) + minimum


def rotate_positions(pos: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    minimum, maximum, _ = rve_bounds(pos)
    center = 0.5 * (minimum + maximum)
    return (pos - center) @ np.asarray(rotation, dtype=np.float64).T + center


def rotate_vectors(vectors: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    return np.asarray(vectors, dtype=np.float64) @ np.asarray(rotation, dtype=np.float64).T


def tensor6_to_matrix(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 6:
        raise ValueError("tensor6 input must be [N,6]")
    tensor = np.zeros((values.shape[0], 3, 3), dtype=np.float64)
    tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2] = values[:, 0], values[:, 1], values[:, 2]
    tensor[:, 0, 1] = tensor[:, 1, 0] = values[:, 3]
    tensor[:, 0, 2] = tensor[:, 2, 0] = values[:, 4]
    tensor[:, 1, 2] = tensor[:, 2, 1] = values[:, 5]
    return tensor


def matrix_to_tensor6(tensor: np.ndarray) -> np.ndarray:
    tensor = np.asarray(tensor, dtype=np.float64)
    return np.stack([
        tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2],
        tensor[:, 0, 1], tensor[:, 0, 2], tensor[:, 1, 2],
    ], axis=1)


def rotate_tensor6(values: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    tensor = tensor6_to_matrix(values)
    rotation = np.asarray(rotation, dtype=np.float64)
    return matrix_to_tensor6(np.einsum("ij,njk,lk->nil", rotation, tensor, rotation))


def rotate_macro_global(
    macro_row: np.ndarray,
    macro_columns: Sequence[str],
    rotation: np.ndarray,
) -> np.ndarray:
    macro = np.asarray(macro_row, dtype=np.float64).reshape(1, -1).copy()
    column_to_index = {name: index for index, name in enumerate(macro_columns)}
    missing = [name for name in MACRO_STRAIN_COLUMNS if name not in column_to_index]
    if missing:
        raise ValueError(f"Macro columns missing strain values: {missing}")
    indices = [column_to_index[name] for name in MACRO_STRAIN_COLUMNS]
    macro[:, indices] = rotate_tensor6(macro[:, indices], rotation)
    return macro


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    def convert(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            payload, handle, ensure_ascii=False, indent=2, allow_nan=False,
            default=convert,
        )
