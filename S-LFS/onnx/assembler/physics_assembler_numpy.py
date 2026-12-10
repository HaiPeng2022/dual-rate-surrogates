"""Frozen NumPy physics assembler for P66 ONNX learned outputs.

This module deliberately imports neither PyTorch nor torch-geometric.  It
implements the frozen final21 construction after ONNX learned inference:
inverse scaling, analytical Mises, C2 phase masks, rule-derived SDV1 with
three-frame cumulative state, and the 19/21 output schemas.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


SCIENTIFIC19 = (
    "U1", "U2", "U3",
    "S11", "S22", "S33", "S12", "S13", "S23",
    "Mises",
    "LE11", "LE22", "LE33", "LE12", "LE13", "LE23",
    "SDV1", "SDV14", "SDV15",
)
SOFTWARE21 = (
    "U1", "U2", "U3",
    "S11", "S22", "S33", "S12", "S13", "S23",
    "Mises",
    "LE11", "LE22", "LE33", "LE12", "LE13", "LE23",
    "SDV1", "SDV13", "SDV14", "SDV15", "SDV16",
)
SCIENTIFIC19_FROM_21 = np.asarray(
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19],
    dtype=np.int64,
)
FAILURE_THRESHOLD = 1.0
SDV1_ACTIVE_VALUE = 0.5


@dataclass(frozen=True)
class ScalerContract:
    u_mean: np.ndarray
    u_scale: np.ndarray
    s_mean: np.ndarray
    s_scale: np.ndarray
    le_mean: np.ndarray
    le_scale: np.ndarray

    @classmethod
    def from_mapping(cls, value: Mapping[str, Sequence[float]]) -> "ScalerContract":
        arrays = {name: np.asarray(value[name], dtype=np.float64).reshape(-1)
                  for name in ("u_mean", "u_scale", "s_mean", "s_scale", "le_mean", "le_scale")}
        for name, size in (("u_mean", 3), ("u_scale", 3), ("s_mean", 6),
                           ("s_scale", 6), ("le_mean", 6), ("le_scale", 6)):
            if arrays[name].shape != (size,) or not np.isfinite(arrays[name]).all():
                raise ValueError(f"invalid frozen scaler array: {name}")
            if name.endswith("_scale") and np.any(arrays[name] <= 0.0):
                raise ValueError(f"non-positive frozen scaler: {name}")
        return cls(**arrays)


def stable_sigmoid64(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    output = np.empty_like(array)
    nonnegative = array >= 0.0
    output[nonnegative] = 1.0 / (1.0 + np.exp(-array[nonnegative]))
    exponent = np.exp(array[~nonnegative])
    output[~nonnegative] = exponent / (1.0 + exponent)
    return output


def inverse_scale(value: np.ndarray, mean: np.ndarray, scale: np.ndarray,
                  components: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != components or not np.isfinite(array).all():
        raise ValueError(f"normalized learned output must be finite [N,{components}]")
    return array * np.asarray(scale, dtype=np.float64).reshape(1, components) + np.asarray(
        mean, dtype=np.float64
    ).reshape(1, components)


def derived_mises_numpy(s6_physical: np.ndarray) -> np.ndarray:
    value = np.asarray(s6_physical, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 6 or not np.isfinite(value).all():
        raise ValueError("S6 physical tensor must be finite [N,6]")
    s11, s22, s33, s12, s13, s23 = value.T
    squared = (
        0.5 * ((s11-s22)**2 + (s22-s33)**2 + (s33-s11)**2)
        + 3.0 * (s12**2 + s13**2 + s23**2)
    )
    return np.sqrt(np.maximum(squared, 0.0)).reshape(-1, 1)


def material_from_macro(macro_physical: np.ndarray) -> dict[str, float]:
    value = np.asarray(macro_physical, dtype=np.float64).reshape(-1)
    if value.shape != (24,) or not np.isfinite(value).all():
        raise ValueError("macro_physical must be finite [24]")
    keys = ("E11", "E22", "E33", "nu12", "nu13", "nu23", "G12", "G13", "G23", "Xt", "Xc")
    result = {key: float(value[index + 1]) for index, key in enumerate(keys)}
    if any(result[key] <= 0.0 for key in ("E11", "E22", "E33", "G12", "G13", "G23", "Xt", "Xc")):
        raise ValueError("frozen fibre material values must be positive")
    return result


def orthotropic_stiffness_numpy(material: Mapping[str, float]) -> np.ndarray:
    e1, e2, e3 = (float(material[key]) for key in ("E11", "E22", "E33"))
    n12, n13, n23 = (float(material[key]) for key in ("nu12", "nu13", "nu23"))
    g12, g13, g23 = (float(material[key]) for key in ("G12", "G13", "G23"))
    n21, n31, n32 = e2*n12/e1, e3*n13/e1, e3*n23/e2
    y = 1.0/(1.0-n12*n21-n23*n32-n13*n31-2.0*n21*n32*n13)
    c = np.zeros((6, 6), dtype=np.float64)
    c[0,0]=e1*y*(1.0-n23*n32); c[1,1]=e2*y*(1.0-n13*n31); c[2,2]=e3*y*(1.0-n12*n21)
    c[0,1]=c[1,0]=e1*y*(n21+n31*n23); c[0,2]=c[2,0]=e1*y*(n31+n21*n32)
    c[1,2]=c[2,1]=e2*y*(n32+n12*n31); c[3,3]=g12; c[4,4]=g13; c[5,5]=g23
    if not np.isfinite(c).all():
        raise ValueError("non-finite orthotropic stiffness")
    return c


def mean8_numpy(node_values: np.ndarray, connectivity: np.ndarray) -> np.ndarray:
    values = np.asarray(node_values, dtype=np.float64)
    conn = np.asarray(connectivity, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 6 or conn.ndim != 2 or conn.shape[1] != 8:
        raise ValueError("mean8 requires LE [N,6] and C3D8R connectivity [E,8]")
    if conn.size == 0 or conn.min() < 0 or conn.max() >= values.shape[0]:
        raise ValueError("connectivity out of bounds")
    result = np.zeros((conn.shape[0], 6), dtype=np.float64)
    for slot in range(8):
        result += values[conn[:, slot]]
    return result * 0.125


def fibre_element_mask(mat_tag_native: np.ndarray, connectivity: np.ndarray,
                       explicit_element_phase: np.ndarray | None = None) -> np.ndarray:
    tag = np.asarray(mat_tag_native, dtype=np.float64).reshape(-1)
    conn = np.asarray(connectivity, dtype=np.int64)
    if not np.all(np.isin(tag, (0.0, 0.5, 1.0))):
        raise ValueError("native MatTag escaped {0,0.5,1}")
    average = np.zeros(conn.shape[0], dtype=np.float64)
    for slot in range(8):
        average += tag[conn[:, slot]]
    average *= 0.125
    if np.any(np.isclose(average, 0.5, atol=1e-12)):
        if explicit_element_phase is None:
            raise ValueError("ambiguous element phase at mean MatTag=0.5")
        phase = np.asarray(explicit_element_phase, dtype=np.int64).reshape(-1)
        if phase.shape != (conn.shape[0],) or not np.all(np.isin(phase, (0, 1))):
            raise ValueError("explicit element phase must be exact [E] {0,1}")
        return phase == 1
    return average > 0.5


def instantaneous_element_sdv1(le_physical: np.ndarray, connectivity: np.ndarray,
                               mat_tag_native: np.ndarray, macro_physical: np.ndarray,
                               explicit_element_phase: np.ndarray | None = None) -> np.ndarray:
    element_le = mean8_numpy(le_physical, connectivity)
    material = material_from_macro(macro_physical)
    stress = element_le @ orthotropic_stiffness_numpy(material).T
    s11 = stress[:, 0]
    f1 = np.where(s11 >= 0.0, s11/material["Xt"], -s11/material["Xc"])
    fibre = fibre_element_mask(mat_tag_native, connectivity, explicit_element_phase)
    return np.where(fibre & (f1 > FAILURE_THRESHOLD), SDV1_ACTIVE_VALUE, 0.0).astype(np.float64)


def build_projection_plan(connectivity: np.ndarray) -> dict[str, np.ndarray]:
    conn = np.asarray(connectivity, dtype=np.int64)
    nodes = conn.reshape(-1)
    elements = np.repeat(np.arange(conn.shape[0], dtype=np.int64), 8)
    order = np.argsort(nodes, kind="stable")
    sorted_nodes = nodes[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_nodes)) + 1]
    return {"element_order": elements[order], "unique_nodes": sorted_nodes[starts], "starts": starts}


def project_element_max(element_values: np.ndarray, node_count: int,
                        plan: Mapping[str, np.ndarray], mat_tag_native: np.ndarray) -> np.ndarray:
    values = np.asarray(element_values, dtype=np.float64).reshape(-1)
    output = np.zeros(int(node_count), dtype=np.float64)
    output[np.asarray(plan["unique_nodes"], np.int64)] = np.maximum.reduceat(
        values[np.asarray(plan["element_order"], np.int64)], np.asarray(plan["starts"], np.int64)
    )
    output[np.asarray(mat_tag_native, dtype=np.float64).reshape(-1) == 0.0] = 0.0
    if not np.all(np.isin(output, (0.0, 0.5))):
        raise RuntimeError("SDV1 node output escaped {0,0.5}")
    return output.reshape(-1, 1)


def assemble_group(raw_frames: Sequence[Mapping[str, np.ndarray]], scalers: ScalerContract,
                   macro_physical: np.ndarray, connectivity: np.ndarray,
                   mat_tag_native: np.ndarray,
                   explicit_element_phase: np.ndarray | None = None) -> dict[str, np.ndarray]:
    if len(raw_frames) != 3:
        raise ValueError("frozen SDV1 chronology requires exactly three frames")
    macros = np.asarray(macro_physical, dtype=np.float64)
    if macros.shape != (3, 24):
        raise ValueError("macro_physical must be [3,24]")
    tag = np.asarray(mat_tag_native, dtype=np.float64).reshape(-1)
    resin = (tag == 0.0) | (tag == 0.5)
    plan = build_projection_plan(connectivity)
    previous = None
    final21 = []
    for index, raw in enumerate(raw_frames):
        u64 = inverse_scale(raw["U_norm"], scalers.u_mean, scalers.u_scale, 3)
        s64 = inverse_scale(raw["S6_norm"], scalers.s_mean, scalers.s_scale, 6)
        le64 = inverse_scale(raw["LE_node_norm"], scalers.le_mean, scalers.le_scale, 6)
        n = u64.shape[0]
        if s64.shape[0] != n or le64.shape[0] != n or tag.shape != (n,):
            raise ValueError("node-aligned output shape mismatch")
        sdv14 = np.where(resin, np.asarray(raw["sdv14_continuous"], np.float64).reshape(-1), 0.0).reshape(-1,1)
        sdv15 = np.where(resin, stable_sigmoid64(raw["sdv15_node_active_logit"]).reshape(-1), 0.0).reshape(-1,1)
        trial = instantaneous_element_sdv1(
            le64, connectivity, tag, macros[index], explicit_element_phase
        )
        previous = trial.copy() if previous is None else np.maximum(previous, trial)
        sdv1 = project_element_max(previous, n, plan, tag)
        parts = (u64, s64, derived_mises_numpy(s64), le64, sdv1,
                 np.ones((n,1),np.float64), sdv14, sdv15, np.ones((n,1),np.float64))
        frame = np.concatenate(parts, axis=1).astype(np.float32)
        if frame.shape != (n, 21) or not np.isfinite(frame).all():
            raise RuntimeError("assembled final21 shape/finite failure")
        final21.append(frame)
    final21_array = np.stack(final21, axis=0)
    return {"final21": final21_array,
            "scientific19": np.ascontiguousarray(final21_array[..., SCIENTIFIC19_FROM_21]),
            "channel_order_21": SOFTWARE21, "channel_order_19": SCIENTIFIC19}


__all__ = ["ScalerContract", "SCIENTIFIC19", "SOFTWARE21", "assemble_group",
           "derived_mises_numpy", "stable_sigmoid64"]
