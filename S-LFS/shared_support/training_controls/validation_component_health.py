"""Streaming finite/non-collapse audit for formal validation predictions."""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch


class StreamingComponentHealth:
    """Accumulate per-component moments without retaining node predictions."""

    def __init__(self, names: Sequence[str], *, std_floor: float = 1.0e-8):
        self.names = tuple(str(name) for name in names)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("component names must be unique and nonempty")
        self.std_floor = float(std_floor)
        self.count = 0
        width = len(self.names)
        self.sum = torch.zeros(width, dtype=torch.float64)
        self.sum_square = torch.zeros(width, dtype=torch.float64)
        self.minimum = torch.full(
            (width,), float("inf"), dtype=torch.float64
        )
        self.maximum = torch.full(
            (width,), float("-inf"), dtype=torch.float64
        )
        self.finite = True

    def update(self, value: torch.Tensor) -> None:
        tensor = value.detach()
        if tensor.ndim == 1:
            tensor = tensor.reshape(-1, 1)
        else:
            tensor = tensor.reshape(-1, tensor.shape[-1])
        if tensor.shape[1] != len(self.names):
            raise RuntimeError("FAIL_VALIDATION_COMPONENT_HEALTH_WIDTH")
        finite = bool(torch.isfinite(tensor).all())
        self.finite = self.finite and finite
        if not finite:
            return
        reduced = tensor.to(dtype=torch.float64)
        self.count += int(reduced.shape[0])
        self.sum += reduced.sum(dim=0).cpu()
        self.sum_square += reduced.square().sum(dim=0).cpu()
        self.minimum = torch.minimum(
            self.minimum, reduced.amin(dim=0).cpu()
        )
        self.maximum = torch.maximum(
            self.maximum, reduced.amax(dim=0).cpu()
        )

    def report(self) -> dict[str, dict[str, Any]]:
        if not self.finite or self.count <= 1:
            raise RuntimeError(
                "FAIL_VALIDATION_COMPONENT_HEALTH_NONFINITE_OR_EMPTY"
            )
        mean = self.sum / self.count
        variance = torch.clamp(
            self.sum_square / self.count - mean.square(), min=0.0
        )
        standard_deviation = torch.sqrt(variance)
        result: dict[str, dict[str, Any]] = {}
        for index, name in enumerate(self.names):
            std = float(standard_deviation[index])
            minimum = float(self.minimum[index])
            maximum = float(self.maximum[index])
            finite = all(
                math.isfinite(value)
                for value in (std, minimum, maximum)
            )
            noncollapsed = bool(
                finite
                and std > self.std_floor
                and maximum > minimum
            )
            result[name] = {
                "count": int(self.count),
                "std": std,
                "min": minimum,
                "max": maximum,
                "finite": finite,
                "noncollapsed": noncollapsed,
                "std_floor": self.std_floor,
            }
        return result

