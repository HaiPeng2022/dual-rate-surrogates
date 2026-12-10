"""Unambiguous native-MatTag to phase-code mapping and named region masks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
from torch import Tensor


NATIVE_MAT_TAG_VALUES = np.asarray([0.0, 0.5, 1.0], dtype=np.float64)


def _native_array(values: np.ndarray | Tensor) -> np.ndarray:
    if torch.is_tensor(values):
        result = values.detach().cpu().numpy()
    else:
        result = np.asarray(values)
    result = np.asarray(result, dtype=np.float64).reshape(-1)
    if not np.isfinite(result).all():
        raise ValueError("mat_tag_native contains NaN/Inf")
    return result


def phase_code_from_native(
    mat_tag_native: np.ndarray | Tensor,
    *,
    atol: float = 0.0,
) -> np.ndarray:
    """Map literal native tags 0/0.5/1 to categorical codes 0/1/2."""
    if float(atol) != 0.0:
        raise ValueError(
            "FAIL_V60_MAT_TAG_EXACT_DOMAIN: nonzero MatTag tolerance is forbidden"
        )
    native = _native_array(mat_tag_native)
    valid = np.isin(native, NATIVE_MAT_TAG_VALUES)
    if not bool(valid.all()):
        bad = np.unique(native[~valid])[:10]
        raise ValueError(
            "FAIL_V60_MAT_TAG_EXACT_DOMAIN: mat_tag_native contains values "
            f"outside literal {{0,0.5,1}}; examples={bad.tolist()}"
        )
    return np.rint(2.0 * native).astype(np.int64)


@dataclass(frozen=True)
class RegionMasks:
    matrix_core: np.ndarray
    interface_projected: np.ndarray
    fiber_core: np.ndarray
    resin_projected: np.ndarray
    all_nodes: np.ndarray

    def as_numpy_dict(self) -> Dict[str, np.ndarray]:
        return {
            "matrix_core": self.matrix_core,
            "interface_projected": self.interface_projected,
            "fiber_core": self.fiber_core,
            "resin_projected": self.resin_projected,
            "all_nodes": self.all_nodes,
        }

    def as_torch_dict(self) -> Dict[str, Tensor]:
        return {
            name: torch.from_numpy(value.copy()).bool()
            for name, value in self.as_numpy_dict().items()
        }


def build_region_masks(
    mat_tag_native: np.ndarray | Tensor,
    *,
    atol: float = 0.0,
) -> tuple[np.ndarray, RegionMasks]:
    phase = phase_code_from_native(mat_tag_native, atol=atol)
    matrix = phase == 0
    interface = phase == 1
    fiber = phase == 2
    resin = matrix | interface
    all_nodes = np.ones(phase.shape, dtype=bool)
    if not np.array_equal(matrix | interface | fiber, all_nodes):
        raise AssertionError("phase masks are not exhaustive")
    if np.any((matrix.astype(np.int8) + interface + fiber) != 1):
        raise AssertionError("phase masks overlap")
    return phase, RegionMasks(
        matrix_core=matrix,
        interface_projected=interface,
        fiber_core=fiber,
        resin_projected=resin,
        all_nodes=all_nodes,
    )
