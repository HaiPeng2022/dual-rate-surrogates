# -*- coding: utf-8 -*-
"""Orientation-library parsing, validation and tensor transformation utilities.

This module performs no PT loading and never modifies source .ori files.
"""
from __future__ import annotations

import csv
import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


@dataclass
class OrientationData:
    path: Path
    elem_ids: np.ndarray
    a1_raw: np.ndarray
    a2_raw: np.ndarray
    Q: np.ndarray
    diagnostics: dict
    report: dict


@dataclass
class ConnectivityData:
    path: Path
    elem_ids: np.ndarray
    element_types: np.ndarray
    node_ids: np.ndarray
    report: dict


def require_file(path, label="file"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("{} not found: {}".format(label, path))
    return path


def _split_orientation_line(line):
    line = line.strip().lstrip("\ufeff")
    if not line:
        return []
    if "," in line:
        return [token.strip() for token in next(csv.reader([line], skipinitialspace=True))]
    if ";" in line:
        return [token.strip() for token in line.split(";")]
    return re.split(r"\s+", line)


def _is_comment(line):
    stripped = line.strip().lstrip("\ufeff")
    return (
        not stripped
        or stripped.startswith("**")
        or stripped.startswith("#")
        or stripped.startswith("//")
        or stripped.startswith("!")
    )


def validate_orientation_matrix(Q):
    """Validate one or many right-handed orientation matrices.

    Parameters
    ----------
    Q : [..., 3, 3]
        Matrix whose columns are local directions expressed globally.
    """
    Q = np.asarray(Q, dtype=np.float64)
    if Q.shape[-2:] != (3, 3):
        raise ValueError("Q must have trailing shape [3,3], got {}".format(Q.shape))
    flat = Q.reshape(-1, 3, 3)
    finite = np.all(np.isfinite(flat), axis=(1, 2))
    gram = np.matmul(np.swapaxes(flat, 1, 2), flat)
    orthogonality_error = np.max(
        np.abs(gram - np.eye(3, dtype=np.float64).reshape(1, 3, 3)), axis=(1, 2)
    )
    determinant = np.linalg.det(flat)
    return {
        "finite": finite.reshape(Q.shape[:-2]),
        "orthogonality_error": orthogonality_error.reshape(Q.shape[:-2]),
        "determinant": determinant.reshape(Q.shape[:-2]),
    }


def build_orientation_matrix(
        a1, a2, vector_min_norm=1.0e-12,
        correction_trigger_tol=1.0e-12,
        max_correctable_norm_error=1.0e-3,
        max_correctable_dot_error=1.0e-3):
    """Construct Q=[a1,a2,a1xa2], applying controlled Gram-Schmidt.

    Raw errors are retained. Large errors and non-right-handed raw bases are
    marked invalid rather than silently repaired.
    """
    a1 = np.asarray(a1, dtype=np.float64)
    a2 = np.asarray(a2, dtype=np.float64)
    if a1.shape != a2.shape or a1.ndim != 2 or a1.shape[1] != 3:
        raise ValueError("a1 and a2 must both have shape [N,3]")
    finite = np.all(np.isfinite(a1), axis=1) & np.all(np.isfinite(a2), axis=1)
    norm_a1 = np.linalg.norm(a1, axis=1)
    norm_a2 = np.linalg.norm(a2, axis=1)
    safe1 = np.where(norm_a1 > vector_min_norm, norm_a1, 1.0)
    safe2 = np.where(norm_a2 > vector_min_norm, norm_a2, 1.0)
    a1_unit_raw = a1 / safe1[:, None]
    a2_unit_raw = a2 / safe2[:, None]
    normalized_dot = np.einsum("ni,ni->n", a1_unit_raw, a2_unit_raw)
    a3_raw = np.cross(a1, a2)
    Q_raw = np.stack([a1, a2, a3_raw], axis=2)
    raw_validation = validate_orientation_matrix(Q_raw)

    projection = a2 - np.einsum("ni,ni->n", a2, a1_unit_raw)[:, None] * a1_unit_raw
    projection_norm = np.linalg.norm(projection, axis=1)
    safe_projection = np.where(projection_norm > vector_min_norm, projection_norm, 1.0)
    a2_orthogonal = projection / safe_projection[:, None]
    a3 = np.cross(a1_unit_raw, a2_orthogonal)
    Q = np.stack([a1_unit_raw, a2_orthogonal, a3], axis=2)
    final_validation = validate_orientation_matrix(Q)

    norm_error = np.maximum(np.abs(norm_a1 - 1.0), np.abs(norm_a2 - 1.0))
    dot_error = np.abs(normalized_dot)
    correction_applied = (
        (norm_error > correction_trigger_tol) | (dot_error > correction_trigger_tol)
        | (raw_validation["orthogonality_error"] > correction_trigger_tol)
    )
    hard_invalid = (
        ~finite
        | (norm_a1 <= vector_min_norm)
        | (norm_a2 <= vector_min_norm)
        | (projection_norm <= vector_min_norm)
        | (norm_error > max_correctable_norm_error)
        | (dot_error > max_correctable_dot_error)
        | (raw_validation["determinant"] <= 0.0)
        | ~final_validation["finite"]
    )
    diagnostics = {
        "norm_a1": norm_a1,
        "norm_a2": norm_a2,
        "dot_a1_a2": np.einsum("ni,ni->n", a1, a2),
        "normalized_dot_a1_a2": normalized_dot,
        "raw_orthogonality_error": raw_validation["orthogonality_error"],
        "raw_determinant": raw_validation["determinant"],
        "orthogonality_error": final_validation["orthogonality_error"],
        "determinant": final_validation["determinant"],
        "correction_applied": correction_applied,
        "invalid": hard_invalid,
        "negative_raw_determinant": raw_validation["determinant"] < 0.0,
    }
    return Q, diagnostics


def read_orientation_file(
        path, vector_min_norm=1.0e-12,
        correction_trigger_tol=1.0e-12,
        max_correctable_norm_error=1.0e-3,
        max_correctable_dot_error=1.0e-3):
    """Read an .ori file without relying on fixed header line numbers."""
    path = require_file(path, "orientation file")
    elem_ids, a1_rows, a2_rows = [], [], []
    comment_count = empty_count = header_count = default_count = 0
    malformed = []
    with path.open("r", encoding="utf-8-sig", errors="strict") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            stripped = raw_line.strip()
            if not stripped:
                empty_count += 1
                continue
            if _is_comment(raw_line):
                comment_count += 1
                continue
            tokens = _split_orientation_line(raw_line)
            nonempty = [token for token in tokens if token != ""]
            if tokens and tokens[0] == "" and len(nonempty) == 6:
                try:
                    np.asarray(nonempty, dtype=np.float64)
                    default_count += 1
                    continue
                except ValueError:
                    pass
            if nonempty:
                try:
                    float(nonempty[0])
                except ValueError:
                    header_count += 1
                    continue
            if len(nonempty) != 7:
                malformed.append({
                    "line": int(line_number), "field_count": int(len(nonempty)),
                    "text": stripped[:300], "reason": "expected_ElemID_plus_6_values",
                })
                continue
            try:
                values = np.asarray(nonempty, dtype=np.float64)
                if not np.all(np.isfinite(values)):
                    raise ValueError("NaN/Inf")
                elem_float = values[0]
                elem_id = int(round(elem_float))
                if float(elem_id) != float(elem_float):
                    raise ValueError("non-integer ElemID")
                elem_ids.append(elem_id)
                a1_rows.append(values[1:4])
                a2_rows.append(values[4:7])
            except Exception as exc:
                malformed.append({
                    "line": int(line_number), "field_count": int(len(nonempty)),
                    "text": stripped[:300], "reason": str(exc),
                })
    if not elem_ids:
        raise ValueError("No orientation element rows parsed from {}".format(path))
    elem_ids = np.asarray(elem_ids, dtype=np.int64)
    a1 = np.asarray(a1_rows, dtype=np.float64)
    a2 = np.asarray(a2_rows, dtype=np.float64)
    Q, diagnostics = build_orientation_matrix(
        a1, a2, vector_min_norm, correction_trigger_tol,
        max_correctable_norm_error, max_correctable_dot_error,
    )
    unique_count = int(len(np.unique(elem_ids)))
    report = {
        "path": str(path.resolve()),
        "row_count": int(len(elem_ids)),
        "unique_elem_count": unique_count,
        "duplicate_elem_count": int(len(elem_ids) - unique_count),
        "min_elem_id": int(np.min(elem_ids)),
        "max_elem_id": int(np.max(elem_ids)),
        "comment_line_count": int(comment_count),
        "empty_line_count": int(empty_count),
        "header_line_count": int(header_count),
        "default_orientation_line_count": int(default_count),
        "malformed_line_count": int(len(malformed)),
        "malformed_line_examples": malformed[:20],
    }
    return OrientationData(path.resolve(), elem_ids, a1, a2, Q, diagnostics, report)


def _integer_array(values, label):
    numeric = pd.to_numeric(values, errors="raise").to_numpy(np.float64)
    if not np.all(np.isfinite(numeric)):
        raise ValueError("{} contains NaN/Inf".format(label))
    rounded = np.rint(numeric)
    if not np.array_equal(numeric, rounded):
        raise ValueError("{} contains non-integer values".format(label))
    return rounded.astype(np.int64)


def read_element_connectivity(path, strict_c3d8r=True):
    path = require_file(path, "element_connectivity.csv")
    raw = pd.read_csv(path, header=None, skiprows=1, dtype=str)
    if raw.shape[1] < 10:
        raise ValueError("Connectivity has {} columns; expected >=10".format(raw.shape[1]))
    elem_ids = _integer_array(raw.iloc[:, 0], "ElemID")
    types = raw.iloc[:, 1].fillna("").astype(str).str.strip().str.upper().to_numpy()
    connectivity = []
    malformed = []
    for row_number, row in tqdm(
            raw.iloc[:, 2:].iterrows(), total=len(raw),
            desc="Parse connectivity", unit="element"):
        tokens = [str(value).strip() for value in row.tolist()
                  if pd.notna(value) and str(value).strip()]
        try:
            values = np.asarray(tokens, dtype=np.float64)
            rounded = np.rint(values)
            if len(values) != 8 or not np.all(np.isfinite(values)) or not np.array_equal(values, rounded):
                raise ValueError("expected exactly eight integer NodeIDs")
            connectivity.append(rounded.astype(np.int64))
        except Exception as exc:
            malformed.append({"row": int(row_number), "reason": str(exc)})
            connectivity.append(np.full(8, -1, dtype=np.int64))
    node_ids = np.asarray(connectivity, dtype=np.int64)
    unique_elem_count = int(len(np.unique(elem_ids)))
    type_names, type_counts = np.unique(types, return_counts=True)
    type_summary = {str(k): int(v) for k, v in zip(type_names, type_counts)}
    duplicate_nodes = np.asarray([len(np.unique(row)) != 8 for row in node_ids])
    report = {
        "path": str(path.resolve()), "element_count": int(len(elem_ids)),
        "unique_elem_count": unique_elem_count,
        "duplicate_elem_count": int(len(elem_ids) - unique_elem_count),
        "element_type_counts": type_summary,
        "all_c3d8r": bool(np.all(types == "C3D8R")),
        "non_8_node_count": int(len(malformed)),
        "duplicate_node_within_element_count": int(np.sum(duplicate_nodes)),
        "min_elem_id": int(np.min(elem_ids)), "max_elem_id": int(np.max(elem_ids)),
    }
    errors = []
    if report["duplicate_elem_count"]:
        errors.append("duplicate ElemID")
    if strict_c3d8r and not report["all_c3d8r"]:
        errors.append("non-C3D8R element types")
    if malformed:
        errors.append("non-eight-node or malformed connectivity")
    if report["duplicate_node_within_element_count"]:
        errors.append("repeated NodeID within element")
    if errors:
        raise ValueError("Connectivity validation failed: {} | {}".format("; ".join(errors), report))
    return ConnectivityData(path.resolve(), elem_ids, types, node_ids, report)


def sort_orientation(data):
    order = np.argsort(data.elem_ids, kind="mergesort")
    return data.elem_ids[order], data.Q[order]


def orientation_sha256(elem_ids, Q, round_decimals=12):
    elem_ids = np.ascontiguousarray(np.asarray(elem_ids, dtype="<i8"))
    Q = np.ascontiguousarray(np.round(np.asarray(Q, dtype=np.float64), round_decimals).astype("<f8"))
    digest = hashlib.sha256()
    digest.update(elem_ids.tobytes(order="C"))
    digest.update(Q.tobytes(order="C"))
    return digest.hexdigest()


def compare_orientation_arrays(reference, candidate, equal_tolerance=1.0e-8):
    ref_ids, ref_Q = sort_orientation(reference)
    can_ids, can_Q = sort_orientation(candidate)
    common, ref_idx, can_idx = np.intersect1d(ref_ids, can_ids, assume_unique=False,
                                               return_indices=True)
    if len(common):
        difference = np.max(np.abs(ref_Q[ref_idx] - can_Q[can_idx]), axis=(1, 2))
        changed = difference > equal_tolerance
        max_difference = float(np.max(difference))
        mean_difference = float(np.mean(difference))
    else:
        difference = np.empty(0, dtype=np.float64)
        changed = np.empty(0, dtype=bool)
        max_difference = mean_difference = float("nan")
    return {
        "common_elem_count": int(len(common)),
        "missing_from_candidate_count": int(len(np.setdiff1d(ref_ids, can_ids))),
        "extra_in_candidate_count": int(len(np.setdiff1d(can_ids, ref_ids))),
        "changed_elem_count": int(np.sum(changed)),
        "unchanged_elem_count": int(len(changed) - np.sum(changed)),
        "changed_fraction": float(np.mean(changed)) if len(changed) else float("nan"),
        "max_matrix_difference": max_difference,
        "mean_matrix_difference": mean_difference,
    }


def classify_orientation_matrices(Q, tolerance=1.0e-8):
    Q = np.asarray(Q, dtype=np.float64)
    references = {
        "Identity": np.diag([1.0, 1.0, 1.0]),
        "Rx180": np.diag([1.0, -1.0, -1.0]),
        "Ry180": np.diag([-1.0, 1.0, -1.0]),
        "Rz180": np.diag([-1.0, -1.0, 1.0]),
    }
    labels = np.full(len(Q), "Other", dtype=object)
    for name, reference in references.items():
        match = np.max(np.abs(Q - reference.reshape(1, 3, 3)), axis=(1, 2)) <= tolerance
        labels[match] = name
    return labels


def approximate_unique_orientation_count(Q, tolerance=1.0e-8):
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    quantized = np.rint(np.asarray(Q, dtype=np.float64) / tolerance).astype(np.int64)
    return int(len(np.unique(quantized.reshape(len(quantized), 9), axis=0)))


def rotate_orientation(Q_source, R):
    """Return Q_aug=R@Q_source for one or many element matrices."""
    Q = np.asarray(Q_source, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    if Q.shape[-2:] != (3, 3) or R.shape != (3, 3):
        raise ValueError("Q must end in [3,3] and R must be [3,3]")
    rotation_check = validate_orientation_matrix(R)
    if (not bool(rotation_check["finite"])
            or float(rotation_check["orthogonality_error"]) > 1.0e-10
            or float(rotation_check["determinant"]) <= 0.0):
        raise ValueError("R is not a valid proper rotation")
    return np.einsum("ij,...jk->...ik", R, Q, optimize=True)


def global_tensor_to_local(H_global, Q):
    """Transform spatial tensors by H_local=Q.T@H_global@Q."""
    H = np.asarray(H_global, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    if H.shape[-2:] != (3, 3) or Q.shape[-2:] != (3, 3):
        raise ValueError("H_global and Q must end in [3,3]")
    if H.shape[:-2] != Q.shape[:-2]:
        raise ValueError("H_global and Q batch shapes differ")
    return np.einsum("...ji,...jk,...kl->...il", Q, H, Q, optimize=True)


def tensor_to_abaqus_engineering_voigt(H):
    H = np.asarray(H, dtype=np.float64)
    if H.shape[-2:] != (3, 3):
        raise ValueError("H must have trailing shape [3,3]")
    return np.stack([
        H[..., 0, 0], H[..., 1, 1], H[..., 2, 2],
        2.0 * H[..., 0, 1], 2.0 * H[..., 0, 2], 2.0 * H[..., 1, 2],
    ], axis=-1)
