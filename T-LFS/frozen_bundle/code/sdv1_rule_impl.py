from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch


ACTIVE_VALUE = 0.5
INACTIVE_VALUE = 0.0
FAILURE_THRESHOLD = 1.0
ACTIVE_BINARY_THRESHOLD = 0.25
TARGET_TOLERANCE = 1.0e-5
LE_COMPONENT_ORDER = ("LE11", "LE22", "LE33", "LE12", "LE13", "LE23")


def material_from_macro(macro_physical: np.ndarray) -> Dict[str, float]:
    value = np.asarray(macro_physical, dtype=np.float64).reshape(-1)
    if value.shape != (24,) or not np.isfinite(value).all():
        raise ValueError("physical macro condition must be finite [24]")
    material = {
        "E11": float(value[1]),
        "E22": float(value[2]),
        "E33": float(value[3]),
        "nu12": float(value[4]),
        "nu13": float(value[5]),
        "nu23": float(value[6]),
        "G12": float(value[7]),
        "G13": float(value[8]),
        "G23": float(value[9]),
        "Xt": float(value[10]),
        "Xc": float(value[11]),
    }
    positive = ("E11", "E22", "E33", "G12", "G13", "G23", "Xt", "Xc")
    if any(material[key] <= 0.0 for key in positive):
        raise ValueError("fiber stiffnesses and axial strengths must be positive")
    return material


def orthotropic_stiffness_numpy(material: Mapping[str, float]) -> np.ndarray:
    e1, e2, e3 = [float(material[key]) for key in ("E11", "E22", "E33")]
    n12, n13, n23 = [float(material[key]) for key in ("nu12", "nu13", "nu23")]
    g12, g13, g23 = [float(material[key]) for key in ("G12", "G13", "G23")]
    n21, n31, n32 = e2 * n12 / e1, e3 * n13 / e1, e3 * n23 / e2
    y = 1.0 / (1.0 - n12*n21 - n23*n32 - n13*n31 - 2.0*n21*n32*n13)
    c = np.zeros((6, 6), dtype=np.float64)
    c[0, 0] = e1*y*(1.0-n23*n32)
    c[1, 1] = e2*y*(1.0-n13*n31)
    c[2, 2] = e3*y*(1.0-n12*n21)
    c[0, 1] = c[1, 0] = e1*y*(n21+n31*n23)
    c[0, 2] = c[2, 0] = e1*y*(n31+n21*n32)
    c[1, 2] = c[2, 1] = e2*y*(n32+n12*n31)
    c[3, 3], c[4, 4], c[5, 5] = g12, g13, g23
    if not np.isfinite(c).all():
        raise ValueError("non-finite orthotropic stiffness")
    return c


def trial_stress_numpy(le6: np.ndarray, material: Mapping[str, float]) -> np.ndarray:
    value = np.asarray(le6, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 6 or not np.isfinite(value).all():
        raise ValueError("LE must be finite [E,6]")
    return np.matmul(value, orthotropic_stiffness_numpy(material).T)


def axial_f1_numpy(stress6: np.ndarray, material: Mapping[str, float]) -> np.ndarray:
    value = np.asarray(stress6, dtype=np.float64)
    s11 = value[..., 0]
    xt, xc = float(material["Xt"]), float(material["Xc"])
    if xt <= 0.0 or xc <= 0.0:
        raise ValueError("Xt and Xc must be positive")
    return np.where(s11 >= 0.0, s11 / xt, -s11 / xc)


def instantaneous_element_sdv1_numpy(
    element_le6: np.ndarray,
    material: Mapping[str, float],
    fiber_element_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    stress = trial_stress_numpy(element_le6, material)
    f1 = axial_f1_numpy(stress, material)
    mask = np.asarray(fiber_element_mask, dtype=bool).reshape(-1)
    if mask.shape != f1.shape:
        raise ValueError("fiber element mask shape mismatch")
    damage = np.where(mask & (f1 > FAILURE_THRESHOLD), ACTIVE_VALUE, INACTIVE_VALUE)
    return damage.astype(np.float64, copy=False), f1


def mean8_numpy(node_values: np.ndarray, connectivity: np.ndarray) -> np.ndarray:
    values = np.asarray(node_values, dtype=np.float64)
    conn = np.asarray(connectivity, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 6:
        raise ValueError("node LE must be [N,6]")
    if conn.ndim != 2 or conn.shape[1] != 8:
        raise ValueError("C3D8R connectivity must be [E,8]")
    if conn.size == 0 or conn.min() < 0 or conn.max() >= values.shape[0]:
        raise ValueError("connectivity is empty or out of node range")
    result = np.zeros((conn.shape[0], 6), dtype=np.float64)
    for column in range(8):
        result += values[conn[:, column]]
    result *= 0.125
    return result


def phase_from_native_mat_tag(
    mat_tag_native: np.ndarray,
    connectivity: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    tag = np.asarray(mat_tag_native, dtype=np.float64).reshape(-1)
    conn = np.asarray(connectivity, dtype=np.int64)
    if not np.isfinite(tag).all() or not np.all(
        np.isclose(tag, 0.0, atol=0.0)
        | np.isclose(tag, 0.5, atol=0.0)
        | np.isclose(tag, 1.0, atol=0.0)
    ):
        raise ValueError("UNKNOWN native material tag")
    tag_mean = np.zeros(conn.shape[0], dtype=np.float64)
    for column in range(8):
        tag_mean += tag[conn[:, column]]
    tag_mean *= 0.125
    ambiguous = np.isclose(tag_mean, 0.5, atol=1.0e-12)
    if bool(ambiguous.any()):
        raise ValueError("UNKNOWN/ambiguous material element at mean MatTag=0.5")
    fiber = tag_mean > 0.5
    return fiber, {
        "fiber_elements": int(fiber.sum()),
        "matrix_elements": int((~fiber).sum()),
        "unknown_elements": int(ambiguous.sum()),
        "tag_mean_min": float(tag_mean.min()),
        "tag_mean_max": float(tag_mean.max()),
    }


def build_projection_plan(connectivity: np.ndarray) -> Dict[str, np.ndarray]:
    conn = np.asarray(connectivity, dtype=np.int64)
    if conn.ndim != 2 or conn.shape[1] != 8:
        raise ValueError("connectivity must be [E,8]")
    nodes = conn.reshape(-1)
    elements = np.repeat(np.arange(conn.shape[0], dtype=np.int64), 8)
    order = np.argsort(nodes, kind="stable")
    sorted_nodes = nodes[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_nodes)) + 1]
    return {
        "element_order": elements[order],
        "unique_nodes": sorted_nodes[starts],
        "starts": starts,
    }


def project_element_max_numpy(
    element_values: np.ndarray,
    node_count: int,
    plan: Mapping[str, np.ndarray],
) -> np.ndarray:
    values = np.asarray(element_values, dtype=np.float64).reshape(-1)
    order = np.asarray(plan["element_order"], dtype=np.int64)
    unique_nodes = np.asarray(plan["unique_nodes"], dtype=np.int64)
    starts = np.asarray(plan["starts"], dtype=np.int64)
    if order.size != values.size * 8:
        raise ValueError("projection plan/element count mismatch")
    out = np.zeros(int(node_count), dtype=np.float64)
    out[unique_nodes] = np.maximum.reduceat(values[order], starts)
    return out


def cumulative_max(previous: Optional[np.ndarray], current: np.ndarray) -> np.ndarray:
    value = np.asarray(current, dtype=np.float64)
    if previous is None:
        return value.copy()
    prior = np.asarray(previous, dtype=np.float64)
    if prior.shape != value.shape:
        raise ValueError("cumulative state shape mismatch")
    return np.maximum(prior, value)


def orthotropic_stiffness_torch(material: Mapping[str, float], device: torch.device) -> torch.Tensor:
    c = orthotropic_stiffness_numpy(material)
    return torch.as_tensor(c, dtype=torch.float64, device=device)


def instantaneous_element_sdv1_torch(
    element_le6: torch.Tensor,
    material: Mapping[str, float],
    fiber_element_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    value = torch.as_tensor(element_le6, dtype=torch.float64)
    c = orthotropic_stiffness_torch(material, value.device)
    stress = torch.matmul(value, c.transpose(0, 1))
    s11 = stress[:, 0]
    f1 = torch.where(
        s11 >= 0.0,
        s11 / float(material["Xt"]),
        -s11 / float(material["Xc"]),
    )
    mask = torch.as_tensor(fiber_element_mask, dtype=torch.bool, device=value.device)
    damage = torch.where(
        mask & (f1 > FAILURE_THRESHOLD),
        torch.tensor(ACTIVE_VALUE, dtype=torch.float64, device=value.device),
        torch.tensor(INACTIVE_VALUE, dtype=torch.float64, device=value.device),
    )
    return damage, f1


def build_sdv13_compat(num_nodes: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if dtype != torch.float32:
        raise TypeError("SDV13 deterministic compatibility dtype is frozen to float32")
    with torch.no_grad():
        return torch.ones((int(num_nodes), 1), device=device, dtype=dtype, requires_grad=False)


def build_sdv16_compat(num_nodes: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if dtype != torch.float32:
        raise TypeError("SDV16 deterministic compatibility dtype is frozen to float32")
    with torch.no_grad():
        return torch.ones((int(num_nodes), 1), device=device, dtype=dtype, requires_grad=False)


def binary_sufficient(
    truth_values: np.ndarray,
    prediction_values: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    truth = np.asarray(truth_values, dtype=np.float64).reshape(-1)
    pred = np.asarray(prediction_values, dtype=np.float64).reshape(-1)
    if truth.shape != pred.shape or not np.isfinite(truth).all() or not np.isfinite(pred).all():
        raise ValueError("metric arrays must be aligned and finite")
    if mask is not None:
        select = np.asarray(mask, dtype=bool).reshape(-1)
        if select.shape != truth.shape:
            raise ValueError("metric mask shape mismatch")
        truth, pred = truth[select], pred[select]
    truth_active = truth > ACTIVE_BINARY_THRESHOLD
    pred_active = pred > ACTIVE_BINARY_THRESHOLD
    error = pred - truth
    return {
        "n": int(truth.size),
        "tp": int(np.count_nonzero(truth_active & pred_active)),
        "fp": int(np.count_nonzero((~truth_active) & pred_active)),
        "tn": int(np.count_nonzero((~truth_active) & (~pred_active))),
        "fn": int(np.count_nonzero(truth_active & (~pred_active))),
        "exact_level_count": int(np.count_nonzero(np.abs(error) <= TARGET_TOLERANCE)),
        "sum_abs_error": float(np.abs(error).sum(dtype=np.float64)),
        "sum_squared_error": float(np.square(error).sum(dtype=np.float64)),
    }


def add_sufficient(target: Dict[str, float], source: Mapping[str, float]) -> None:
    for key in ("n", "tp", "fp", "tn", "fn", "exact_level_count"):
        target[key] = int(target.get(key, 0)) + int(source.get(key, 0))
    for key in ("sum_abs_error", "sum_squared_error"):
        target[key] = float(target.get(key, 0.0)) + float(source.get(key, 0.0))


def metrics_from_sufficient(stats: Mapping[str, float]) -> Dict[str, Any]:
    n = int(stats.get("n", 0))
    tp, fp = int(stats.get("tp", 0)), int(stats.get("fp", 0))
    tn, fn = int(stats.get("tn", 0)), int(stats.get("fn", 0))
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    specificity = tn / (tn + fp) if (tn + fp) else None
    f1 = 2.0 * tp / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) else None
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else None
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "balanced_accuracy": (
            0.5 * (recall + specificity)
            if recall is not None and specificity is not None else None
        ),
        "iou": iou,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else None,
        "false_negative_rate": fn / (fn + tp) if (fn + tp) else None,
        "exact_level_agreement": (
            int(stats.get("exact_level_count", 0)) / n if n else None
        ),
        "mae": float(stats.get("sum_abs_error", 0.0)) / n if n else None,
        "rmse": (
            float(stats.get("sum_squared_error", 0.0)) / n
        ) ** 0.5 if n else None,
    }

