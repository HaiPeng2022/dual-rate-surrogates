"""Atomic and strict checkpointing for CLEAN_EXACT_S6_V1."""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional

import numpy as np
import torch
from torch import nn


GOVERNANCE = Path(__file__).resolve().parents[1] / "00_governance"
if str(GOVERNANCE) not in sys.path:
    sys.path.insert(0, str(GOVERNANCE))
from checkpoint_transaction import (  # noqa: E402
    commit_checkpoint_generation,
    gc_checkpoint_generations,
    resolve_committed_checkpoint,
)


CHECKPOINT_FORMAT = "V60_CLEAN_S6_CHECKPOINT_V1"
LOCKED_TEST_DENIAL = "ACCESS_DENIED_LOCKED_TEST_PERMANENTLY_CONSUMED"
FORBIDDEN_PATH_TOKENS = (
    "locked_test",
    "final_test_consumed",
    "test_final_metrics",
    "test_per_group",
    "official_test",
)


def assert_checkpoint_path_allowed(path: str | Path) -> Path:
    candidate = Path(path)
    normalized = str(candidate).replace("\\", "/").lower()
    for token in FORBIDDEN_PATH_TOKENS:
        if token in normalized:
            raise PermissionError(f"{LOCKED_TEST_DENIAL}: token={token}")
    return candidate


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def capture_rng_state() -> Mapping[str, Any]:
    result: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": None,
    }
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        result["torch_cuda"] = torch.cuda.get_rng_state_all()
    return result


def _cpu_byte_rng_state(value: Any, *, label: str) -> torch.Tensor:
    if not torch.is_tensor(value) or value.dtype != torch.uint8:
        raise TypeError(f"{label} must be a torch.uint8 tensor")
    # map_location follows model placement and can move serialized RNG state
    # tensors to CUDA. RNG restore APIs require CPU ByteTensors.
    return value.detach().to(device="cpu").contiguous()


def restore_rng_state(state: Mapping[str, Any]) -> None:
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    if set(state) != required:
        raise ValueError(f"RNG state keys mismatch: {set(state)}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(
        _cpu_byte_rng_state(state["torch_cpu"], label="torch_cpu RNG state")
    )
    cuda_state = state["torch_cuda"]
    if cuda_state is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG but CUDA is unavailable")
        if not isinstance(cuda_state, (list, tuple)):
            raise TypeError("torch_cuda RNG state must be a sequence")
        torch.cuda.set_rng_state_all(
            [
                _cpu_byte_rng_state(
                    value, label=f"torch_cuda RNG state {index}"
                )
                for index, value in enumerate(cuda_state)
            ]
        )


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    def write_payload(temporary: Path) -> None:
        with temporary.open("wb") as handle:
            torch.save(dict(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())

    commit_checkpoint_generation(path, write_payload=write_payload)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def checkpoint_hash_path(path: Path) -> Path:
    return Path(f"{path}.sha256")


def save_clean_s6_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    grad_scaler: Any,
    epoch: int,
    global_step: int,
    best_state: Mapping[str, Any],
    early_stop_state: Mapping[str, Any],
    config: Mapping[str, Any],
    manifest_hashes: Mapping[str, str],
    scaler_hashes: Mapping[str, str],
    locked_test_access_count: int = 0,
) -> Mapping[str, Any]:
    destination = assert_checkpoint_path_allowed(path)
    if int(locked_test_access_count) != 0:
        raise PermissionError(LOCKED_TEST_DENIAL)
    if int(epoch) < 0 or int(global_step) < 0:
        raise ValueError("epoch/global_step must be nonnegative")
    if not manifest_hashes or not scaler_hashes:
        raise ValueError("manifest_hashes and scaler_hashes must be nonempty")
    if optimizer is None or scheduler is None or grad_scaler is None:
        raise ValueError("optimizer/scheduler/GradScaler are required")
    architecture_name = str(getattr(model, "architecture_name", ""))
    if architecture_name != "CLEAN_EXACT_S6_V1":
        raise ValueError(f"unexpected model architecture {architecture_name!r}")
    payload = {
        "format": CHECKPOINT_FORMAT,
        "architecture_name": architecture_name,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "grad_scaler_state": grad_scaler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_state": dict(best_state),
        "early_stop_state": dict(early_stop_state),
        "rng_state": capture_rng_state(),
        "config": dict(config),
        "manifest_hashes": dict(manifest_hashes),
        "scaler_hashes": dict(scaler_hashes),
        "locked_test_access_count": 0,
    }
    _atomic_torch_save(payload, destination)
    digest = str(resolve_committed_checkpoint(destination)["sha256"]).lower()
    return {
        "path": str(destination.resolve()),
        "sha256": digest,
        "sha256_path": str(checkpoint_hash_path(destination).resolve()),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "locked_test_access_count": 0,
    }


def _safe_load(path: Path, map_location: str | torch.device) -> Mapping[str, Any]:
    try:
        value = torch.load(
            str(path), map_location=map_location, weights_only=False
        )
    except TypeError:
        value = torch.load(str(path), map_location=map_location)
    if not isinstance(value, Mapping):
        raise TypeError("checkpoint payload must be a mapping")
    return value


def _verify_sidecar(path: Path) -> str:
    sidecar = checkpoint_hash_path(path)
    if not sidecar.is_file():
        raise FileNotFoundError(f"checkpoint SHA256 sidecar missing: {sidecar}")
    expected = sidecar.read_text(encoding="utf-8").strip().split()[0].lower()
    if len(expected) != 64:
        raise ValueError("invalid checkpoint SHA256 sidecar")
    observed = sha256_file(path).lower()
    if observed != expected:
        raise ValueError(
            f"CHECKPOINT_SHA256_MISMATCH: expected={expected}, observed={observed}"
        )
    return observed


def _require_equal(label: str, observed: Any, expected: Any) -> None:
    if _canonical(observed) != _canonical(expected):
        raise ValueError(
            f"{label.upper()}_MISMATCH: "
            f"observed={_canonical(observed)}, expected={_canonical(expected)}"
        )


def _validate_model_state(model: nn.Module, state: Mapping[str, Any]) -> None:
    current = model.state_dict()
    if set(current) != set(state):
        missing = sorted(set(current) - set(state))
        unexpected = sorted(set(state) - set(current))
        raise ValueError(
            f"MODEL_STATE_KEYS_MISMATCH: missing={missing}, unexpected={unexpected}"
        )
    for name, value in current.items():
        incoming = state[name]
        if not torch.is_tensor(incoming) or incoming.shape != value.shape:
            raise ValueError(
                f"MODEL_STATE_SHAPE_MISMATCH: {name} "
                f"{getattr(incoming, 'shape', None)} != {value.shape}"
            )
        if not torch.isfinite(incoming).all():
            raise ValueError(f"MODEL_STATE_NONFINITE: {name}")


def load_clean_s6_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    grad_scaler: Any,
    expected_config: Mapping[str, Any],
    expected_manifest_hashes: Mapping[str, str],
    expected_scaler_hashes: Mapping[str, str],
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> Mapping[str, Any]:
    source = assert_checkpoint_path_allowed(path)
    gc_checkpoint_generations(source)
    committed = resolve_committed_checkpoint(source)
    digest = str(committed["sha256"]).lower()
    payload = _safe_load(Path(committed["generation_path"]), map_location)
    required = {
        "format",
        "architecture_name",
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "grad_scaler_state",
        "epoch",
        "global_step",
        "best_state",
        "early_stop_state",
        "rng_state",
        "config",
        "manifest_hashes",
        "scaler_hashes",
        "locked_test_access_count",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(f"checkpoint fields missing: {sorted(missing)}")
    if payload["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"CHECKPOINT_FORMAT_MISMATCH: {payload['format']}")
    if payload["architecture_name"] != getattr(model, "architecture_name", None):
        raise ValueError("CHECKPOINT_ARCHITECTURE_MISMATCH")
    if int(payload["locked_test_access_count"]) != 0:
        raise PermissionError(LOCKED_TEST_DENIAL)
    _require_equal("config", payload["config"], expected_config)
    _require_equal(
        "manifest_hashes",
        payload["manifest_hashes"],
        expected_manifest_hashes,
    )
    _require_equal(
        "scaler_hashes",
        payload["scaler_hashes"],
        expected_scaler_hashes,
    )
    if int(payload["epoch"]) < 0 or int(payload["global_step"]) < 0:
        raise ValueError("invalid epoch/global_step")
    _validate_model_state(model, payload["model_state"])
    for label in ("optimizer_state", "scheduler_state", "grad_scaler_state"):
        if payload[label] is None:
            raise ValueError(f"{label} is missing")

    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])
    grad_scaler.load_state_dict(payload["grad_scaler_state"])
    if restore_rng:
        restore_rng_state(payload["rng_state"])
    return {
        "path": str(source.resolve()),
        "sha256": digest,
        "epoch": int(payload["epoch"]),
        "global_step": int(payload["global_step"]),
        "best_state": dict(payload["best_state"]),
        "early_stop_state": dict(payload["early_stop_state"]),
        "config": dict(payload["config"]),
        "manifest_hashes": dict(payload["manifest_hashes"]),
        "scaler_hashes": dict(payload["scaler_hashes"]),
        "locked_test_access_count": 0,
    }
