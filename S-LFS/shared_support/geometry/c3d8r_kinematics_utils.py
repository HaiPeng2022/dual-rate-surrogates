# -*- coding: utf-8 -*-
"""C3D8R centre kinematics and historical element-to-node projection tools.

This module contains only forward operations. It does not contain an inverse
solver and does not infer historical element LE labels.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from tqdm import tqdm


@dataclass
class NodeGeometry:
    node_ids: np.ndarray
    node_types: np.ndarray
    coordinates: np.ndarray
    node_id_to_row: dict
    report: dict


@dataclass
class ElementGeometry:
    elem_ids: np.ndarray
    elem_types: np.ndarray
    node_ids: np.ndarray
    node_rows: np.ndarray
    centroids: np.ndarray
    report: dict


@dataclass
class ForwardOperator:
    B: sparse.csr_matrix
    A: sparse.csr_matrix
    degree: np.ndarray
    report: dict


def _require_file(path, label):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("{} not found: {}".format(label, path))
    return path


def _to_integer(values, label):
    numeric = pd.to_numeric(values, errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(numeric)):
        raise ValueError("{} contains NaN/Inf".format(label))
    rounded = np.rint(numeric)
    if not np.array_equal(numeric, rounded):
        raise ValueError("{} contains non-integer values".format(label))
    return rounded.astype(np.int64)


def read_node_geometry(path, virtual_nodes=None):
    path = _require_file(path, "node_coordinates.csv")
    virtual_nodes = set(int(v) for v in (virtual_nodes or []))
    frame = pd.read_csv(path)
    required = ["NodeID", "NodeType", "X", "Y", "Z"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError("node_coordinates.csv missing columns: {}".format(missing))

    node_ids_all = _to_integer(frame["NodeID"], "NodeID")
    if len(np.unique(node_ids_all)) != len(node_ids_all):
        duplicates = frame.loc[frame["NodeID"].duplicated(False), "NodeID"].head(20).tolist()
        raise ValueError("Duplicate NodeID values: {}".format(duplicates))
    node_types_all = pd.to_numeric(frame["NodeType"], errors="raise").to_numpy(dtype=np.float64)
    coordinates_all = frame[["X", "Y", "Z"]].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(node_types_all)) or not np.all(np.isfinite(coordinates_all)):
        raise ValueError("NodeType or coordinates contain NaN/Inf")

    virtual_mask = np.asarray([int(node) in virtual_nodes for node in node_ids_all], dtype=bool)
    keep = ~virtual_mask
    node_ids = node_ids_all[keep]
    node_types = node_types_all[keep]
    coordinates = coordinates_all[keep]
    node_id_to_row = {int(node): int(i) for i, node in enumerate(node_ids)}
    report = {
        "path": str(path.resolve()),
        "rows_in_file": int(len(frame)),
        "active_node_count": int(len(node_ids)),
        "expected_node_count_reference": 169680,
        "matches_expected_node_count_reference": bool(len(node_ids) == 169680),
        "node_id_unique": True,
        "virtual_nodes_configured": sorted(virtual_nodes),
        "virtual_nodes_found_and_removed": sorted(int(v) for v in node_ids_all[virtual_mask]),
        "virtual_nodes_in_active_geometry": 0,
        "coordinate_shape": list(coordinates.shape),
        "coordinate_min": np.min(coordinates, axis=0).tolist(),
        "coordinate_max": np.max(coordinates, axis=0).tolist(),
    }
    return NodeGeometry(node_ids, node_types, coordinates, node_id_to_row, report)


def read_c3d8r_connectivity(path, nodes, virtual_nodes=None, strict=True):
    path = _require_file(path, "element_connectivity.csv")
    virtual_nodes = set(int(v) for v in (virtual_nodes or []))
    raw = pd.read_csv(path, header=None, skiprows=1, dtype=str)
    if raw.shape[1] < 10:
        raise ValueError("Connectivity has {} columns; expected at least 10".format(raw.shape[1]))
    elem_ids = _to_integer(raw.iloc[:, 0], "ElemID")
    if len(np.unique(elem_ids)) != len(elem_ids):
        duplicates = pd.Series(elem_ids)[pd.Series(elem_ids).duplicated(False)].head(20).tolist()
        raise ValueError("Duplicate ElemID values: {}".format(duplicates))
    elem_types = raw.iloc[:, 1].fillna("").astype(str).str.strip().str.upper().to_numpy()

    connectivity = []
    bad_node_counts = []
    invalid_tokens = []
    for row_index, row in tqdm(
        raw.iloc[:, 2:].iterrows(), total=len(raw),
        desc="Parse C3D8R connectivity", unit="element"
    ):
        tokens = [value for value in row.tolist()
                  if pd.notna(value) and str(value).strip() != ""]
        try:
            numeric = np.asarray([float(value) for value in tokens], dtype=np.float64)
            rounded = np.rint(numeric)
            if not np.all(np.isfinite(numeric)) or not np.array_equal(numeric, rounded):
                raise ValueError("non-finite or non-integer node token")
            node_list = rounded.astype(np.int64).tolist()
        except Exception as exc:
            invalid_tokens.append({"row": int(row_index), "error": str(exc)})
            node_list = []
        if len(node_list) != 8:
            bad_node_counts.append(int(row_index))
        connectivity.append(node_list)

    type_counts = {
        str(key): int(value) for key, value in zip(*np.unique(elem_types, return_counts=True))
    }
    non_c3d8r = np.flatnonzero(elem_types != "C3D8R")
    unknown_elements = []
    virtual_elements = []
    duplicate_node_elements = []
    for i, node_list in enumerate(tqdm(
        connectivity, total=len(connectivity),
        desc="Validate C3D8R connectivity", unit="element"
    )):
        if len(node_list) != len(set(node_list)):
            duplicate_node_elements.append(int(elem_ids[i]))
        if any(int(node) in virtual_nodes for node in node_list):
            virtual_elements.append(int(elem_ids[i]))
        unknown = [int(node) for node in node_list if int(node) not in nodes.node_id_to_row]
        if unknown:
            unknown_elements.append({"ElemID": int(elem_ids[i]), "nodes": unknown})

    report = {
        "path": str(path.resolve()),
        "element_count": int(len(elem_ids)),
        "expected_element_count_reference": 156000,
        "matches_expected_element_count_reference": bool(len(elem_ids) == 156000),
        "element_type_counts": type_counts,
        "all_elements_c3d8r": bool(len(non_c3d8r) == 0),
        "non_c3d8r_count": int(len(non_c3d8r)),
        "non_8_node_count": int(len(bad_node_counts)),
        "unknown_node_element_count": int(len(unknown_elements)),
        "virtual_node_element_count": int(len(virtual_elements)),
        "duplicate_node_within_element_count": int(len(duplicate_node_elements)),
        "invalid_token_row_count": int(len(invalid_tokens)),
        "elem_id_unique": True,
        "connectivity_local_order_preserved": True,
        "virtual_nodes_added_to_operator": False,
    }
    errors = []
    if len(non_c3d8r):
        errors.append("non-C3D8R elements present: {}".format(type_counts))
    if bad_node_counts:
        errors.append("non-eight-node element rows present")
    if unknown_elements:
        errors.append("connectivity references unknown NodeID")
    if virtual_elements:
        errors.append("connectivity contains virtual NodeID")
    if duplicate_node_elements:
        errors.append("an element repeats a node")
    if invalid_tokens:
        errors.append("invalid connectivity tokens")
    if strict and errors:
        raise ValueError("Connectivity validation failed: {} | report={}".format(
            "; ".join(errors), report
        ))
    if errors:
        raise ValueError("Non-strict filtering is intentionally unsupported for kinematics")

    node_ids = np.asarray(connectivity, dtype=np.int64)
    node_rows = np.asarray([
        [nodes.node_id_to_row[int(node)] for node in row] for row in node_ids
    ], dtype=np.int64)
    centroids = nodes.coordinates[node_rows].mean(axis=1)
    return ElementGeometry(elem_ids, elem_types, node_ids, node_rows, centroids, report)


def sparse_memory_bytes(matrix):
    matrix = matrix.tocsr(copy=False)
    return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)


def build_forward_averaging_operator(nodes, elements, strict=True):
    n_nodes = len(nodes.node_ids)
    n_elements = len(elements.elem_ids)
    rows = elements.node_rows.reshape(-1)
    columns = np.repeat(np.arange(n_elements, dtype=np.int64), 8)
    values = np.ones(8 * n_elements, dtype=np.float64)
    B = sparse.coo_matrix(
        (values, (rows, columns)), shape=(n_nodes, n_elements), dtype=np.float64
    ).tocsr()
    B.sum_duplicates()
    B.sort_indices()
    degree = np.asarray(B.sum(axis=1)).reshape(-1).astype(np.float64)
    column_counts = np.asarray(B.sum(axis=0)).reshape(-1)
    isolated = np.flatnonzero(degree == 0.0)
    bad_columns = np.flatnonzero(column_counts != 8.0)
    if strict and (B.nnz != 8 * n_elements or len(isolated) or len(bad_columns)):
        raise ValueError(
            "Incidence validation failed: nnz={} expected={} isolated={} bad_columns={}".format(
                B.nnz, 8 * n_elements, len(isolated), len(bad_columns)
            )
        )
    inverse_degree = np.zeros_like(degree)
    inverse_degree[degree > 0.0] = 1.0 / degree[degree > 0.0]
    A = B.multiply(inverse_degree.reshape(-1, 1)).tocsr()
    A.sort_indices()
    report = {
        "B_shape": list(B.shape),
        "A_shape": list(A.shape),
        "B_nnz": int(B.nnz),
        "A_nnz": int(A.nnz),
        "expected_nnz": int(8 * n_elements),
        "all_columns_have_8": bool(len(bad_columns) == 0),
        "isolated_node_count": int(len(isolated)),
        "degree_min": float(np.min(degree[degree > 0.0])),
        "degree_max": float(np.max(degree)),
        "degree_mean": float(np.mean(degree[degree > 0.0])),
        "sparse_memory_bytes": sparse_memory_bytes(B) + sparse_memory_bytes(A),
        "dense_operator_created": False,
        "inverse_operator_created": False,
    }
    return ForwardOperator(B, A, degree, report)


def project_element_to_node(element_values, A):
    values = np.asarray(element_values, dtype=np.float64)
    if values.ndim not in (1, 2):
        raise ValueError("element_values must have shape [E] or [E,C]")
    if values.shape[0] != A.shape[1]:
        raise ValueError("element_values rows {} != {}".format(values.shape[0], A.shape[1]))
    if not np.all(np.isfinite(values)):
        raise ValueError("element_values contains NaN/Inf")
    result = np.asarray(A.dot(values), dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("Forward projection produced NaN/Inf")
    return result


def c3d8_center_shape_gradients():
    """Return dN/d[xi,eta,zeta] at the natural-coordinate centre.

    Abaqus C3D8 local node natural-coordinate signs, preserved without reorder:
      1: (-1,-1,-1)  2: (+1,-1,-1)  3: (+1,+1,-1)  4: (-1,+1,-1)
      5: (-1,-1,+1)  6: (+1,-1,+1)  7: (+1,+1,+1)  8: (-1,+1,+1)

    At xi=eta=zeta=0, dN/dxi_alpha = sign_alpha / 8.
    Shape: [8 local nodes, 3 natural directions].
    """
    signs = np.asarray([
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ], dtype=np.float64)
    return signs / 8.0


def symmetric_tensor_to_voigt(tensor, engineering_shear=False):
    tensor = np.asarray(tensor, dtype=np.float64)
    values = np.stack([
        tensor[..., 0, 0], tensor[..., 1, 1], tensor[..., 2, 2],
        tensor[..., 0, 1], tensor[..., 0, 2], tensor[..., 1, 2],
    ], axis=-1)
    if engineering_shear:
        values[..., 3:6] *= 2.0
    return values


def voigt_to_symmetric_tensor(values, engineering_shear=False):
    values = np.asarray(values, dtype=np.float64)
    shear = values[..., 3:6] * (0.5 if engineering_shear else 1.0)
    shape = values.shape[:-1] + (3, 3)
    tensor = np.zeros(shape, dtype=np.float64)
    tensor[..., 0, 0] = values[..., 0]
    tensor[..., 1, 1] = values[..., 1]
    tensor[..., 2, 2] = values[..., 2]
    tensor[..., 0, 1] = tensor[..., 1, 0] = shear[..., 0]
    tensor[..., 0, 2] = tensor[..., 2, 0] = shear[..., 1]
    tensor[..., 1, 2] = tensor[..., 2, 1] = shear[..., 2]
    return tensor


def batched_symmetric_log(tensor, eigenvalue_floor):
    tensor = np.asarray(tensor, dtype=np.float64)
    symmetric = 0.5 * (tensor + np.swapaxes(tensor, -1, -2))
    symmetry_error = np.max(np.abs(tensor - np.swapaxes(tensor, -1, -2)), axis=(-2, -1))
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    nonpositive = np.any(eigenvalues <= 0.0, axis=1)
    floored_count = np.sum((eigenvalues > 0.0) & (eigenvalues < eigenvalue_floor), axis=1)
    clipped = np.maximum(eigenvalues, float(eigenvalue_floor))
    log_values = np.log(clipped)
    log_tensor = np.einsum(
        "eik,ek,ejk->eij", eigenvectors, log_values, eigenvectors, optimize=True
    )
    return log_tensor, eigenvalues, nonpositive, floored_count, symmetry_error


def batched_symmetric_exp(tensor):
    symmetric = 0.5 * (tensor + np.swapaxes(tensor, -1, -2))
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    exp_values = np.exp(eigenvalues)
    return np.einsum(
        "eik,ek,ejk->eij", eigenvectors, exp_values, eigenvectors, optimize=True
    )


def compute_kinematics_chunk(
        X_e, U_e, eigenvalue_floor, jacobian_det_floor,
        deformation_det_floor, jacobian_condition_max):
    """Compute centre kinematics for one element chunk.

    Shapes and orientation:
      X_e, U_e: [E,8,3]
      dN_dxi:   [8,3] (node,natural direction)
      J:        [E,3,3], J[i,alpha] = dX_i/dxi_alpha
                J = X_e.T @ dN_dxi
      dN_dX:    [E,8,3], dN/dX = dN/dxi @ inv(J)
      grad_u:   [E,3,3], grad_u[i,J] = du_i/dX_J
                grad_u = U_e.T @ dN_dX
    """
    X_e = np.asarray(X_e, dtype=np.float64)
    U_e = np.asarray(U_e, dtype=np.float64)
    if X_e.shape != U_e.shape or X_e.ndim != 3 or X_e.shape[1:] != (8, 3):
        raise ValueError("X_e/U_e must both have shape [E,8,3]")
    dN_dxi = c3d8_center_shape_gradients()
    count = X_e.shape[0]
    identity = np.eye(3, dtype=np.float64).reshape(1, 3, 3)

    J = np.einsum("eai,ab->eib", X_e, dN_dxi, optimize=True)
    detJ = np.linalg.det(J)
    condJ = np.linalg.cond(J)
    finite_geometry = np.all(np.isfinite(J), axis=(1, 2)) & np.isfinite(detJ) & np.isfinite(condJ)
    validJ = finite_geometry & (detJ > jacobian_det_floor) & (condJ <= jacobian_condition_max)

    grad_u = np.full((count, 3, 3), np.nan, dtype=np.float64)
    F = np.full((count, 3, 3), np.nan, dtype=np.float64)
    detF = np.full(count, np.nan, dtype=np.float64)
    if np.any(validJ):
        invJ = np.linalg.inv(J[validJ])
        dN_dX = np.einsum("ab,ebj->eaj", dN_dxi, invJ, optimize=True)
        grad_u[validJ] = np.einsum(
            "eai,eaj->eij", U_e[validJ], dN_dX, optimize=True
        )
        F[validJ] = identity + grad_u[validJ]
        detF[validJ] = np.linalg.det(F[validJ])

    validF = validJ & np.isfinite(detF) & (detF > deformation_det_floor)
    small = np.full((count, 3, 3), np.nan, dtype=np.float64)
    green = np.full_like(small, np.nan)
    hencky_material = np.full_like(small, np.nan)
    hencky_spatial = np.full_like(small, np.nan)
    eigen_floor_count = np.zeros(count, dtype=np.int64)
    min_eigen_C = np.full(count, np.nan)
    min_eigen_B = np.full(count, np.nan)
    symmetry_error_C = np.full(count, np.nan)
    symmetry_error_B = np.full(count, np.nan)
    nonpositive_C = np.zeros(count, dtype=bool)
    nonpositive_B = np.zeros(count, dtype=bool)

    if np.any(validF):
        g = grad_u[validF]
        f = F[validF]
        small[validF] = 0.5 * (g + np.swapaxes(g, 1, 2))
        C = np.matmul(np.swapaxes(f, 1, 2), f)
        left_B = np.matmul(f, np.swapaxes(f, 1, 2))
        green[validF] = 0.5 * (C - identity)
        logC, eigC, badC, floorC, symC = batched_symmetric_log(C, eigenvalue_floor)
        logB, eigB, badB, floorB, symB = batched_symmetric_log(left_B, eigenvalue_floor)
        valid_indices = np.flatnonzero(validF)
        nonpositive_C[valid_indices] = badC
        nonpositive_B[valid_indices] = badB
        eigen_floor_count[valid_indices] = floorC + floorB
        min_eigen_C[valid_indices] = np.min(eigC, axis=1)
        min_eigen_B[valid_indices] = np.min(eigB, axis=1)
        symmetry_error_C[valid_indices] = symC
        symmetry_error_B[valid_indices] = symB
        good_log = ~(badC | badB)
        good_indices = valid_indices[good_log]
        hencky_material[good_indices] = 0.5 * logC[good_log]
        hencky_spatial[good_indices] = 0.5 * logB[good_log]

    valid = validF & ~nonpositive_C & ~nonpositive_B
    reasons = []
    for i in range(count):
        item = []
        if not finite_geometry[i]:
            item.append("nonfinite_geometry_or_jacobian")
        elif detJ[i] <= jacobian_det_floor:
            item.append("nonpositive_or_small_detJ")
        elif condJ[i] > jacobian_condition_max:
            item.append("jacobian_condition_exceeded")
        if validJ[i]:
            if not np.isfinite(detF[i]):
                item.append("nonfinite_detF")
            elif detF[i] <= deformation_det_floor:
                item.append("nonpositive_or_small_detF")
        if nonpositive_C[i]:
            item.append("nonpositive_eigenvalue_C")
        if nonpositive_B[i]:
            item.append("nonpositive_eigenvalue_B")
        reasons.append(";".join(item))

    candidates = {
        "small_tensor": symmetric_tensor_to_voigt(small, engineering_shear=False),
        "green_tensor": symmetric_tensor_to_voigt(green, engineering_shear=False),
        "hencky_material_tensor": symmetric_tensor_to_voigt(
            hencky_material, engineering_shear=False
        ),
        "hencky_spatial_tensor": symmetric_tensor_to_voigt(
            hencky_spatial, engineering_shear=False
        ),
    }
    peak_bytes = sum(array.nbytes for array in [
        X_e, U_e, J, grad_u, F, detJ, detF, condJ,
        small, green, hencky_material, hencky_spatial,
    ])
    return {
        "grad_u": grad_u,
        "F": F,
        "detJ": detJ,
        "detF": detF,
        "condJ": condJ,
        "valid": valid,
        "failure_reasons": reasons,
        "eigenvalue_floor_count": eigen_floor_count,
        "min_eigen_C": min_eigen_C,
        "min_eigen_B": min_eigen_B,
        "symmetry_error_C": symmetry_error_C,
        "symmetry_error_B": symmetry_error_B,
        "candidates": candidates,
        "estimated_peak_chunk_array_bytes": int(peak_bytes),
    }


def compute_all_element_kinematics(
        nodes, elements, nodal_displacement, chunk_size,
        eigenvalue_floor, jacobian_det_floor, deformation_det_floor,
        jacobian_condition_max, max_invalid_rows=100000):
    displacement = np.asarray(nodal_displacement, dtype=np.float64)
    if displacement.shape != (len(nodes.node_ids), 3):
        raise ValueError("nodal_displacement shape {} is not [N,3]".format(displacement.shape))
    if not np.all(np.isfinite(displacement)):
        raise ValueError("nodal_displacement contains NaN/Inf")
    n_elements = len(elements.elem_ids)
    candidate_names = [
        "small_tensor", "green_tensor",
        "hencky_material_tensor", "hencky_spatial_tensor",
    ]
    candidates = {
        name: np.full((n_elements, 6), np.nan, dtype=np.float64)
        for name in candidate_names
    }
    detJ = np.full(n_elements, np.nan)
    detF = np.full(n_elements, np.nan)
    condJ = np.full(n_elements, np.nan)
    valid = np.zeros(n_elements, dtype=bool)
    invalid_rows = []
    invalid_total = 0
    eigenvalue_floor_total = 0
    max_symmetry_error = 0.0
    peak_chunk_bytes = 0

    starts = range(0, n_elements, int(chunk_size))
    for start in tqdm(starts, total=int(math.ceil(n_elements / float(chunk_size))),
                      desc="C3D8R centre kinematics", unit="chunk"):
        stop = min(start + int(chunk_size), n_elements)
        rows = elements.node_rows[start:stop]
        result = compute_kinematics_chunk(
            nodes.coordinates[rows], displacement[rows], eigenvalue_floor,
            jacobian_det_floor, deformation_det_floor, jacobian_condition_max,
        )
        detJ[start:stop] = result["detJ"]
        detF[start:stop] = result["detF"]
        condJ[start:stop] = result["condJ"]
        valid[start:stop] = result["valid"]
        for name in candidate_names:
            candidates[name][start:stop] = result["candidates"][name]
        eigenvalue_floor_total += int(np.sum(result["eigenvalue_floor_count"]))
        finite_symmetry = np.concatenate([
            result["symmetry_error_C"][np.isfinite(result["symmetry_error_C"])],
            result["symmetry_error_B"][np.isfinite(result["symmetry_error_B"])],
        ])
        if len(finite_symmetry):
            max_symmetry_error = max(max_symmetry_error, float(np.max(finite_symmetry)))
        peak_chunk_bytes = max(
            peak_chunk_bytes, int(result["estimated_peak_chunk_array_bytes"])
        )
        local_invalid = np.flatnonzero(~result["valid"])
        invalid_total += int(len(local_invalid))
        for local in local_invalid:
            if len(invalid_rows) < int(max_invalid_rows):
                global_index = start + int(local)
                invalid_rows.append({
                    "ElemID": int(elements.elem_ids[global_index]),
                    "ElementType": str(elements.elem_types[global_index]),
                    "detJ": float(result["detJ"][local]),
                    "detF": float(result["detF"][local]),
                    "JacobianCondition": float(result["condJ"][local]),
                    "failure_reason": result["failure_reasons"][local],
                })
    return {
        "candidates": candidates,
        "detJ": detJ,
        "detF": detF,
        "condJ": condJ,
        "valid": valid,
        "invalid_rows": invalid_rows,
        "invalid_total": int(invalid_total),
        "invalid_rows_truncated": bool(invalid_total > len(invalid_rows)),
        "eigenvalue_floor_total": int(eigenvalue_floor_total),
        "max_tensor_symmetry_error": float(max_symmetry_error),
        "estimated_peak_chunk_array_bytes": int(peak_chunk_bytes),
    }


def affine_gradient_test(nodes, elements, element_count, tolerance,
                         eigenvalue_floor, jacobian_det_floor,
                         deformation_det_floor, jacobian_condition_max):
    count = min(int(element_count), len(elements.elem_ids))
    indices = np.linspace(0, len(elements.elem_ids) - 1, count, dtype=np.int64)
    rows = elements.node_rows[indices]
    X = nodes.coordinates[rows]
    H = np.asarray([
        [0.013, -0.021, 0.007],
        [0.004, -0.009, 0.018],
        [-0.006, 0.011, 0.005],
    ], dtype=np.float64)
    c = np.asarray([0.17, -0.08, 0.03], dtype=np.float64)
    U = np.einsum("ij,eaj->eai", H, X, optimize=True) + c.reshape(1, 1, 3)
    result = compute_kinematics_chunk(
        X, U, eigenvalue_floor, jacobian_det_floor,
        deformation_det_floor, jacobian_condition_max,
    )
    error = np.max(np.abs(result["grad_u"] - H.reshape(1, 3, 3)))
    return {
        "pass": bool(np.all(result["valid"]) and error <= tolerance),
        "elements_checked": int(count),
        "max_abs_grad_u_error": float(error),
        "tolerance": float(tolerance),
        "all_elements_valid": bool(np.all(result["valid"])),
    }


def metrics(true, pred):
    """Compute metrics(true, pred), with R2 variance defined from true."""
    true = np.asarray(true, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    if true.shape != pred.shape or true.size == 0:
        raise ValueError("metrics inputs have incompatible/empty shapes")
    if not np.all(np.isfinite(true)) or not np.all(np.isfinite(pred)):
        raise ValueError("metrics inputs contain NaN/Inf")
    error = pred - true
    ss_res = float(np.dot(error, error))
    centred = true - np.mean(true)
    ss_total = float(np.dot(centred, centred))
    r2 = float(1.0 - ss_res / ss_total) if ss_total > 0.0 else float("nan")
    true_std = float(np.std(true))
    pred_std = float(np.std(pred))
    pearson = (
        float(np.corrcoef(true, pred)[0, 1])
        if true_std > 0.0 and pred_std > 0.0 else float("nan")
    )
    return {
        "r2": r2,
        "pearson": pearson,
        "rmse": float(np.sqrt(np.mean(error * error))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "true_std": true_std,
        "pred_std": pred_std,
        "std_ratio": float(pred_std / true_std) if true_std > 0.0 else float("nan"),
        "max_abs_error": float(np.max(np.abs(error))),
        "count": int(true.size),
    }

