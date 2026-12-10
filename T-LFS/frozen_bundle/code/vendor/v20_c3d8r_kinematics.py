"""Differentiable C3D8R centre kinematics for V20 Gate I3.

Tensor convention (identical to the verified NumPy implementation):

* connectivity local slots are Abaqus C3D8R slots 1..8, never reordered;
* ``dN_dX[e,a,J] = dN_a/dX_J``;
* ``grad_u[e,i,J] = sum_a U[e,a,i] * dN_dX[e,a,J]``;
* ``F = I + grad_u`` and spatial Hencky ``H = 0.5*log(F F^T)``;
* orientation columns form Q and ``H_local = Q^T H_global Q``;
* Voigt order is ``11,22,33,12,13,23`` with engineering shear ``2*Hij``.

There is no NumPy/SciPy/detach/CPU round-trip in the differentiable forward.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Tuple

import torch
from torch import Tensor


@dataclass
class GeometryOperators:
    dN_dX_center: Tensor
    detJ: Tensor
    condJ: Tensor
    valid_geometry_mask: Tensor


@dataclass
class KinematicsOutput:
    grad_u: Tensor
    F: Tensor
    B: Tensor
    H_global: Tensor
    H_local: Tensor
    LE_global_voigt: Tensor
    LE_local_voigt: Tensor
    detF: Tensor
    eigenvalues_B: Tensor
    invalid_mask: Tensor
    clamp_mask: Tensor
    detJ: Optional[Tensor] = None
    orientation_invalid_mask: Optional[Tensor] = None
    eigenvalue_floor: float = 1.0e-12

    def diagnostics(self) -> Dict[str, object]:
        finite_eigen = self.eigenvalues_B[torch.isfinite(self.eigenvalues_B)]
        finite_det = self.detF[torch.isfinite(self.detF)]
        return {
            "element_count": int(self.detF.numel()),
            "invalid_element_count": int(self.invalid_mask.sum().item()),
            "eigenvalue_clamp_count": int(self.clamp_mask.sum().item()),
            "eigenvalue_clamp_fraction": float(
                self.clamp_mask.float().mean().item() if self.clamp_mask.numel() else 0.0
            ),
            "minimum_raw_eigenvalue": float(finite_eigen.min().item()) if finite_eigen.numel() else float("nan"),
            "minimum_safe_eigenvalue": float(
                torch.clamp(finite_eigen, min=self.eigenvalue_floor).min().item()
            ) if finite_eigen.numel() else float("nan"),
            "minimum_detF": float(finite_det.min().item()) if finite_det.numel() else float("nan"),
            "nan_inf_count": int(sum(
                (~torch.isfinite(value)).sum().item()
                for value in [
                    self.grad_u, self.F, self.B, self.H_global, self.H_local,
                    self.LE_global_voigt, self.LE_local_voigt, self.detF,
                    self.eigenvalues_B,
                ]
            )),
        }


@dataclass(frozen=True)
class LossScaleMetadata:
    """Validated metadata carrier; it does not choose or apply loss weights."""

    component_valid_mask: Tensor
    effective_scale: Tensor
    low_variance_flag: Tensor


def c3d8_center_shape_gradients(
    *, dtype: torch.dtype, device: torch.device
) -> Tensor:
    """Return [8,3] dN/d(xi,eta,zeta) at the natural centre.

    Slots: 1(-,-,-), 2(+,-,-), 3(+,+,-), 4(-,+,-),
    5(-,-,+), 6(+,-,+), 7(+,+,+), 8(-,+,+).
    """
    signs = torch.tensor([
        [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
    ], dtype=dtype, device=device)
    return signs / 8.0


def _require_float_tensor(value: Tensor, name: str, shape_tail: Tuple[int, ...]) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be torch.Tensor")
    if value.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} dtype must be float32/float64, got {value.dtype}")
    if tuple(value.shape[-len(shape_tail):]) != shape_tail:
        raise ValueError(f"{name} expected tail {shape_tail}, got {tuple(value.shape)}")


def validate_orientation(
    orientation_Q: Tensor,
    orthogonality_tol: float = 1.0e-6,
    determinant_tol: float = 1.0e-6,
) -> Tuple[Tensor, Tensor, Tensor]:
    _require_float_tensor(orientation_Q, "orientation_Q", (3, 3))
    identity = torch.eye(3, dtype=orientation_Q.dtype, device=orientation_Q.device)
    gram = orientation_Q.transpose(-1, -2) @ orientation_Q
    orthogonality_error = torch.amax(torch.abs(gram - identity), dim=(-2, -1))
    determinant = torch.linalg.det(orientation_Q)
    invalid = (
        (~torch.isfinite(orientation_Q)).any(dim=(-2, -1))
        | (~torch.isfinite(determinant))
        | (orthogonality_error > orthogonality_tol)
        | (torch.abs(determinant - 1.0) > determinant_tol)
    )
    return invalid, orthogonality_error, determinant


def precompute_c3d8r_center_operators(
    node_coordinates: Tensor,
    element_connectivity: Tensor,
    *,
    jacobian_det_floor: float = 1.0e-12,
    jacobian_condition_max: float = 1.0e10,
) -> GeometryOperators:
    """Precompute dN/dX without breaking autograd for any downstream U."""
    _require_float_tensor(node_coordinates, "node_coordinates", (3,))
    if node_coordinates.ndim != 2:
        raise ValueError("node_coordinates must be [N_node,3]")
    if element_connectivity.dtype != torch.long or element_connectivity.ndim != 2:
        raise TypeError("element_connectivity must be torch.long [N_elem,8]")
    if element_connectivity.shape[1] != 8:
        raise ValueError("element_connectivity must preserve 8 local slots")
    if element_connectivity.device != node_coordinates.device:
        raise ValueError("coordinates/connectivity must share device")
    if element_connectivity.numel() and (
        int(element_connectivity.min().item()) < 0
        or int(element_connectivity.max().item()) >= node_coordinates.shape[0]
    ):
        raise IndexError("element_connectivity references an invalid node row")
    X_e = node_coordinates[element_connectivity]
    dN_dxi = c3d8_center_shape_gradients(
        dtype=node_coordinates.dtype, device=node_coordinates.device
    )
    J = X_e.transpose(1, 2) @ dN_dxi
    detJ = torch.linalg.det(J)
    condJ = torch.linalg.cond(J)
    finite = torch.isfinite(J).all(dim=(-2, -1)) & torch.isfinite(detJ) & torch.isfinite(condJ)
    valid = finite & (detJ > jacobian_det_floor) & (condJ <= jacobian_condition_max)
    safe_J = torch.where(valid[:, None, None], J, torch.eye(
        3, dtype=J.dtype, device=J.device
    ).expand_as(J))
    inverse_J = torch.linalg.inv(safe_J)
    dN_dX = dN_dxi.unsqueeze(0) @ inverse_J
    return GeometryOperators(dN_dX, detJ, condJ, valid)


def tensor_to_engineering_voigt(tensor: Tensor) -> Tensor:
    _require_float_tensor(tensor, "tensor", (3, 3))
    return torch.stack([
        tensor[..., 0, 0], tensor[..., 1, 1], tensor[..., 2, 2],
        2.0 * tensor[..., 0, 1], 2.0 * tensor[..., 0, 2],
        2.0 * tensor[..., 1, 2],
    ], dim=-1)


class _SymmetricMatrixLogFrechet(torch.autograd.Function):
    """SPD matrix logarithm with a repeated-eigenvalue-safe backward.

    Autograd through eigenvectors contains ``1/(lambda_i-lambda_j)`` and is
    undefined at repeated spectra, even though the matrix logarithm itself is
    smooth on SPD matrices.  The backward below applies the exact Loewner/
    Frechet derivative and replaces the divided difference by its analytic
    limit ``1/lambda`` when eigenvalues coincide.
    """

    @staticmethod
    def forward(ctx, symmetric: Tensor, eigenvalue_floor: float) -> Tensor:
        eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
        safe = torch.clamp(eigenvalues, min=float(eigenvalue_floor))
        logged = eigenvectors @ torch.diag_embed(torch.log(safe)) @ eigenvectors.transpose(-1, -2)
        ctx.save_for_backward(eigenvalues, safe, eigenvectors)
        ctx.eigenvalue_floor = float(eigenvalue_floor)
        return logged

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        raw, safe, eigenvectors = ctx.saved_tensors
        grad_symmetric = 0.5 * (grad_output + grad_output.transpose(-1, -2))
        spectral_grad = eigenvectors.transpose(-1, -2) @ grad_symmetric @ eigenvectors

        raw_i, raw_j = raw.unsqueeze(-1), raw.unsqueeze(-2)
        safe_i, safe_j = safe.unsqueeze(-1), safe.unsqueeze(-2)
        denominator = raw_i - raw_j
        numerator = torch.log(safe_i) - torch.log(safe_j)
        scale = torch.maximum(torch.maximum(raw_i.abs(), raw_j.abs()), torch.ones_like(denominator))
        close = denominator.abs() <= (64.0 * torch.finfo(raw.dtype).eps) * scale
        # For valid SPD spectra the repeated-value limit is 1/lambda. For the
        # clamped constant branch the derivative is zero.
        both_active = (raw_i > ctx.eigenvalue_floor) & (raw_j > ctx.eigenvalue_floor)
        repeated_limit = torch.where(both_active, 2.0 / (safe_i + safe_j), torch.zeros_like(safe_i))
        divided = torch.where(close, repeated_limit, numerator / denominator)
        diagonal = torch.where(raw > ctx.eigenvalue_floor, 1.0 / safe, torch.zeros_like(safe))
        eye = torch.eye(raw.shape[-1], dtype=torch.bool, device=raw.device)
        divided = torch.where(eye, torch.diag_embed(diagonal), divided)
        grad_matrix = eigenvectors @ (divided * spectral_grad) @ eigenvectors.transpose(-1, -2)
        grad_matrix = 0.5 * (grad_matrix + grad_matrix.transpose(-1, -2))
        return grad_matrix, None


def symmetric_matrix_log(
    matrix: Tensor, eigenvalue_floor: float
) -> Tuple[Tensor, Tensor, Tensor]:
    """Return log(SPD matrix), raw eigenvalues and explicit clamp mask.

    Forward values still use ``torch.linalg.eigh``.  Only the unstable generic
    eigenvector backward is replaced by the exact Frechet derivative above.
    """
    _require_float_tensor(matrix, "matrix", (3, 3))
    symmetric = 0.5 * (matrix + matrix.transpose(-1, -2))
    eigenvalues = torch.linalg.eigvalsh(symmetric)
    clamp_mask = eigenvalues < eigenvalue_floor
    logged = _SymmetricMatrixLogFrechet.apply(symmetric, float(eigenvalue_floor))
    return logged, eigenvalues, clamp_mask


def _chunk_ranges(count: int, chunk_size: Optional[int]) -> Iterator[Tuple[int, int]]:
    size = count if chunk_size is None else int(chunk_size)
    if size <= 0:
        raise ValueError("element_chunk_size must be positive or None")
    for start in range(0, count, size):
        yield start, min(start + size, count)


def _compute_chunk(
    node_displacement: Tensor,
    connectivity: Tensor,
    dN_dX: Tensor,
    orientation_Q: Tensor,
    geometry_valid: Tensor,
    orientation_invalid: Tensor,
    *,
    eigenvalue_floor: float,
    deformation_det_floor: float,
) -> KinematicsOutput:
    U_e = node_displacement[connectivity]
    grad_u = U_e.transpose(1, 2) @ dN_dX
    identity = torch.eye(3, dtype=grad_u.dtype, device=grad_u.device).unsqueeze(0)
    F = identity + grad_u
    detF = torch.linalg.det(F)
    B = F @ F.transpose(-1, -2)
    log_B, eigenvalues, clamp_mask = symmetric_matrix_log(B, eigenvalue_floor)
    H_global = 0.5 * log_B
    H_local = orientation_Q.transpose(-1, -2) @ H_global @ orientation_Q
    LE_global = tensor_to_engineering_voigt(H_global)
    LE_local = tensor_to_engineering_voigt(H_local)
    nonfinite = (
        (~torch.isfinite(grad_u)).any(dim=(-2, -1))
        | (~torch.isfinite(F)).any(dim=(-2, -1))
        | (~torch.isfinite(B)).any(dim=(-2, -1))
        | (~torch.isfinite(H_global)).any(dim=(-2, -1))
        | (~torch.isfinite(H_local)).any(dim=(-2, -1))
        | (~torch.isfinite(detF))
        | (~torch.isfinite(eigenvalues)).any(dim=-1)
    )
    nonpositive_eigen = (eigenvalues <= 0.0).any(dim=-1)
    invalid = (
        (~geometry_valid) | orientation_invalid | nonfinite
        | (detF <= deformation_det_floor) | nonpositive_eigen
    )
    return KinematicsOutput(
        grad_u=grad_u, F=F, B=B, H_global=H_global, H_local=H_local,
        LE_global_voigt=LE_global, LE_local_voigt=LE_local,
        detF=detF, eigenvalues_B=eigenvalues, invalid_mask=invalid,
        clamp_mask=clamp_mask, orientation_invalid_mask=orientation_invalid,
        eigenvalue_floor=float(eigenvalue_floor),
    )


def compute_c3d8r_kinematics(
    node_coordinates: Tensor,
    element_connectivity: Tensor,
    node_displacement: Tensor,
    orientation_Q: Tensor,
    *,
    dN_dX_center: Optional[Tensor] = None,
    geometry_operators: Optional[GeometryOperators] = None,
    element_chunk_size: Optional[int] = None,
    valid_element_mask: Optional[Tensor] = None,
    eigenvalue_floor: float = 1.0e-12,
    jacobian_det_floor: float = 1.0e-12,
    jacobian_condition_max: float = 1.0e10,
    deformation_det_floor: float = 1.0e-12,
    orientation_orthogonality_tol: float = 1.0e-6,
    orientation_determinant_tol: float = 1.0e-6,
) -> KinematicsOutput:
    """Compute all requested fields while preserving the U autograd graph."""
    _require_float_tensor(node_coordinates, "node_coordinates", (3,))
    _require_float_tensor(node_displacement, "node_displacement", (3,))
    _require_float_tensor(orientation_Q, "orientation_Q", (3, 3))
    if node_coordinates.shape != node_displacement.shape:
        raise ValueError("node_coordinates and node_displacement shapes differ")
    if node_displacement.device != node_coordinates.device or node_displacement.dtype != node_coordinates.dtype:
        raise ValueError("coordinates/displacement must share dtype and device")
    if orientation_Q.device != node_coordinates.device or orientation_Q.dtype != node_coordinates.dtype:
        raise ValueError("orientation_Q must share coordinate dtype and device")
    if element_connectivity.device != node_coordinates.device or element_connectivity.dtype != torch.long:
        raise ValueError("element_connectivity must be torch.long on the coordinate device")
    count = int(element_connectivity.shape[0])
    if orientation_Q.shape[0] != count:
        raise ValueError("orientation_Q row count must equal element count")
    if geometry_operators is not None and dN_dX_center is not None:
        raise ValueError("Provide geometry_operators or dN_dX_center, not both")
    if geometry_operators is None:
        if dN_dX_center is None:
            geometry_operators = precompute_c3d8r_center_operators(
                node_coordinates, element_connectivity,
                jacobian_det_floor=jacobian_det_floor,
                jacobian_condition_max=jacobian_condition_max,
            )
        else:
            _require_float_tensor(dN_dX_center, "dN_dX_center", (8, 3))
            if dN_dX_center.shape[0] != count:
                raise ValueError("dN_dX_center row count must equal element count")
            valid_geometry = torch.isfinite(dN_dX_center).all(dim=(-2, -1))
            geometry_operators = GeometryOperators(
                dN_dX_center, torch.full((count,), float("nan"), dtype=node_coordinates.dtype, device=node_coordinates.device),
                torch.full((count,), float("nan"), dtype=node_coordinates.dtype, device=node_coordinates.device),
                valid_geometry,
            )
    if (geometry_operators.dN_dX_center.device != node_coordinates.device
            or geometry_operators.dN_dX_center.dtype != node_coordinates.dtype):
        raise ValueError("geometry operators have wrong device/dtype")
    geometry_valid = geometry_operators.valid_geometry_mask
    if valid_element_mask is not None:
        if valid_element_mask.shape != (count,) or valid_element_mask.dtype != torch.bool:
            raise ValueError("valid_element_mask must be bool [N_elem]")
        geometry_valid = geometry_valid & valid_element_mask.to(node_coordinates.device)
    orientation_invalid, _, _ = validate_orientation(
        orientation_Q, orientation_orthogonality_tol, orientation_determinant_tol
    )

    pieces = []
    for start, stop in _chunk_ranges(count, element_chunk_size):
        piece = _compute_chunk(
            node_displacement, element_connectivity[start:stop],
            geometry_operators.dN_dX_center[start:stop], orientation_Q[start:stop],
            geometry_valid[start:stop], orientation_invalid[start:stop],
            eigenvalue_floor=eigenvalue_floor,
            deformation_det_floor=deformation_det_floor,
        )
        piece.detJ = geometry_operators.detJ[start:stop]
        pieces.append(piece)

    def cat(name: str) -> Tensor:
        return torch.cat([getattr(piece, name) for piece in pieces], dim=0)

    return KinematicsOutput(
        grad_u=cat("grad_u"), F=cat("F"), B=cat("B"),
        H_global=cat("H_global"), H_local=cat("H_local"),
        LE_global_voigt=cat("LE_global_voigt"),
        LE_local_voigt=cat("LE_local_voigt"), detF=cat("detF"),
        eigenvalues_B=cat("eigenvalues_B"), invalid_mask=cat("invalid_mask"),
        clamp_mask=cat("clamp_mask"), detJ=cat("detJ"),
        orientation_invalid_mask=cat("orientation_invalid_mask"),
        eigenvalue_floor=float(eigenvalue_floor),
    )


def validate_loss_scale_metadata(
    component_valid_mask: Tensor,
    effective_scale: Tensor,
    low_variance_flag: Tensor,
) -> LossScaleMetadata:
    """Validate future loss metadata without selecting a scale floor/weight."""
    if component_valid_mask.dtype != torch.bool or low_variance_flag.dtype != torch.bool:
        raise TypeError("component_valid_mask and low_variance_flag must be bool")
    if component_valid_mask.shape != effective_scale.shape or effective_scale.shape != low_variance_flag.shape:
        raise ValueError("loss metadata tensors must have identical component shape")
    if not torch.isfinite(effective_scale).all() or torch.any(effective_scale <= 0.0):
        raise ValueError("effective_scale must be finite and strictly positive")
    return LossScaleMetadata(component_valid_mask, effective_scale, low_variance_flag)
