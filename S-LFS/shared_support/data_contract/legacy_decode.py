"""Thin, hash-recorded wrapper around the authoritative legacy decoder.

Legacy scalers are file-format decoders only.  This module never fits or uses
them as V60 training normalizers.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Mapping

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ADAPTER_PATH = (
    PROJECT_ROOT / "V20/04_physical_data_adapter/v20_physical_adapter.py"
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_module_from_file(path: Path) -> ModuleType:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Authoritative physical adapter not found: {path}")
    name = f"_v60_authoritative_physical_adapter_{sha256_file(path)[:16]}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load authoritative adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class LegacyScalerPaths:
    macro: Path
    u: Path
    s: Path
    le: Path

    @classmethod
    def project_defaults(cls) -> "LegacyScalerPaths":
        root = Path(r"H:\processed_dataset_all_models\scalers")
        return cls(
            macro=root / "macro_scaler.pkl",
            u=root / "micro_u_scaler.pkl",
            s=root / "micro_s_scaler.pkl",
            le=root / "micro_le_scaler.pkl",
        )


class LegacyPhysicalDecoder:
    """Decode a trusted stored PT to physical space exactly once."""

    def __init__(
        self,
        scaler_paths: LegacyScalerPaths,
        *,
        adapter_path: Path = DEFAULT_ADAPTER_PATH,
    ) -> None:
        self.adapter_path = Path(adapter_path).resolve()
        self.adapter_sha256 = sha256_file(self.adapter_path)
        self.module = _load_module_from_file(self.adapter_path)
        self.scaler_paths = scaler_paths
        self.scalers = self.module.load_legacy_scalers(
            scaler_paths.macro,
            scaler_paths.u,
            scaler_paths.s,
            scaler_paths.le,
        )
        self.decode_count = 0

    def decode_graph(self, pt_path: Path, *, require_metadata: bool = False) -> Any:
        self.decode_count += 1
        return self.module.recover_physical_graph(
            Path(pt_path),
            self.scalers,
            require_metadata=require_metadata,
        )

    def decode_stored_macro(self, stored_macro: np.ndarray) -> np.ndarray:
        array = np.asarray(stored_macro, dtype=np.float64).reshape(1, -1)
        if array.shape[1] != 24:
            raise ValueError(f"stored macro must be [1,24], got {array.shape}")
        physical = self.scalers.macro.inverse_transform(array)
        if not np.isfinite(physical).all():
            raise ValueError("decoded macro contains NaN/Inf")
        return np.asarray(physical, dtype=np.float64)

    def decode_stored_targets(self, stored_y: np.ndarray) -> Dict[str, np.ndarray]:
        y = np.asarray(stored_y, dtype=np.float64)
        if y.ndim != 2 or y.shape[1] != 21:
            raise ValueError(f"stored target must be [N,21], got {y.shape}")
        result = {
            "U": self.scalers.u.inverse_transform(y[:, 0:3]),
            "S7_legacy": self.scalers.s.inverse_transform(y[:, 3:10]),
            "LE": self.scalers.le.inverse_transform(y[:, 10:16]),
            "SDV": y[:, 16:21].copy(),
        }
        if any(not np.isfinite(value).all() for value in result.values()):
            raise ValueError("decoded target contains NaN/Inf")
        return {key: np.asarray(value, dtype=np.float64) for key, value in result.items()}

    def provenance(self) -> Mapping[str, Any]:
        return {
            "role": "LEGACY_INVERSE_TRANSFORM_FILE_FORMAT_ADAPTER_ONLY",
            "adapter_path": str(self.adapter_path),
            "adapter_sha256": self.adapter_sha256,
            "legacy_scaler_paths": dict(self.scalers.paths),
            "legacy_scaler_sha256": dict(self.scalers.sha256),
            "decode_count": int(self.decode_count),
        }
