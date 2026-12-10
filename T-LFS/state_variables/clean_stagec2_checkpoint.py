"""Atomic and identity-strict checkpoints for the clean Stage C2 branch."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Mapping


V60_ROOT = Path(__file__).resolve().parents[1]
GOVERNANCE = V60_ROOT / "00_governance"
sys.path.insert(0, str(GOVERNANCE))
from locked_test_guard import (  # noqa: E402
    assert_zero_locked_test_access,
    deny_protected_command,
    deny_protected_path,
    install_python_open_audit_hook,
)
from checkpoint_transaction import (  # noqa: E402
    commit_checkpoint_generation,
    gc_checkpoint_generations,
    resolve_committed_checkpoint,
)

install_python_open_audit_hook()
deny_protected_command(sys.argv)

import numpy as np  # noqa: E402
import torch  # noqa: E402


CHECKPOINT_FORMAT = "CLEAN_STAGE_C2_CHECKPOINT_V1"


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _cpu_byte_rng_state(value: Any, *, label: str) -> torch.Tensor:
    if not torch.is_tensor(value) or value.dtype != torch.uint8:
        raise TypeError(f"{label} must be a torch.uint8 tensor")
    # A CUDA map_location is correct for model/optimizer tensors but not for
    # serialized RNG states, which PyTorch requires as CPU ByteTensors.
    return value.detach().to(device="cpu").contiguous()


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(
        _cpu_byte_rng_state(state["torch_cpu"], label="torch_cpu RNG state")
    )
    if torch.cuda.is_available() and "torch_cuda" in state:
        cuda_state = state["torch_cuda"]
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


def build_identity(
    identity_paths: Mapping[str, str | Path],
) -> tuple[dict[str, Path], dict[str, Any]]:
    if not identity_paths:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_IDENTITY_PATHS_EMPTY")
    paths: dict[str, Path] = {}
    artifacts: dict[str, dict[str, str]] = {}
    for name, value in sorted(identity_paths.items()):
        path = deny_protected_path(value)
        if not path.is_file():
            raise FileNotFoundError(path)
        paths[str(name)] = path
        artifacts[str(name)] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
        }
    identity = {
        "format": CHECKPOINT_FORMAT,
        "artifacts": artifacts,
        "locked_test_access_count": 0,
    }
    return paths, identity


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> str:
    def write_payload(temporary: Path) -> None:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())

    return str(
        commit_checkpoint_generation(
            path, write_payload=write_payload
        )["sha256"]
    )


def save_clean_stagec2_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    grad_scaler: Any,
    epoch: int,
    global_step: int,
    best: Mapping[str, Any],
    formal_history: list[dict[str, Any]],
    training_health: Mapping[str, Any],
    identity_paths: Mapping[str, str | Path],
    b3_parent_sha256: str,
    b3_state_sha256: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    destination = deny_protected_path(path)
    if epoch < 0 or global_step < 0:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_NEGATIVE_PROGRESS")
    if scheduler is None or not hasattr(scheduler, "state_dict"):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_SCHEDULER_REQUIRED")
    if grad_scaler is None or not hasattr(grad_scaler, "state_dict"):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_GRAD_SCALER_REQUIRED")
    _, identity = build_identity(identity_paths)
    identity_sha256 = canonical_json_sha256(identity)
    payload: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "model_name": "CleanStageC2SDV",
        "output_contract": [
            "SDV14_graph_onset",
            "SDV14_node_active",
            "SDV14_positive_magnitude",
            "SDV15_graph_onset",
            "SDV15_node_active",
            "SDV15_severity_hotspot_score",
        ],
        "forbidden_outputs": ["SDV1", "SDV13", "SDV16"],
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "grad_scaler_state": grad_scaler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best": dict(best),
        "formal_history": list(formal_history),
        "training_health": dict(training_health),
        "rng_state": capture_rng_state(),
        "identity": identity,
        "identity_sha256": identity_sha256,
        "b3_parent_sha256": str(b3_parent_sha256).upper(),
        "b3_state_sha256": str(b3_state_sha256).upper(),
        "b3_parameters_in_optimizer": 0,
        "sample_cache_size": 0,
        "locked_test_access_count": 0,
        "extra": dict(extra or {}),
    }
    checksum = _atomic_torch_save(destination, payload)
    return {
        "path": str(destination.resolve()),
        "sha256": checksum,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "identity_sha256": identity_sha256,
        "b3_parent_sha256": str(b3_parent_sha256).upper(),
        "b3_state_sha256": str(b3_state_sha256).upper(),
        "locked_test_access_count": 0,
    }


def _companion_sha256(path: Path) -> str | None:
    companion = path.with_name(path.name + ".sha256")
    if not companion.is_file():
        return None
    tokens = companion.read_text(encoding="ascii").strip().split()
    return tokens[0].upper() if tokens else None


def load_clean_stagec2_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    grad_scaler: Any,
    identity_paths: Mapping[str, str | Path],
    expected_b3_parent_sha256: str,
    expected_b3_state_sha256: str,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    source = deny_protected_path(path)
    gc_checkpoint_generations(source)
    committed = resolve_committed_checkpoint(source)
    generation_source = Path(committed["generation_path"])
    actual = str(committed["sha256"])
    _, expected_identity = build_identity(identity_paths)
    payload = torch.load(
        generation_source, map_location=map_location, weights_only=False
    )
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_CHECKPOINT_FORMAT")
    assert_zero_locked_test_access(payload.get("locked_test_access_count"))
    stored_identity = payload.get("identity")
    if not isinstance(stored_identity, Mapping):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_CHECKPOINT_IDENTITY_MISSING")
    if canonical_json_sha256(stored_identity) != payload.get("identity_sha256"):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_CHECKPOINT_IDENTITY_HASH")
    if dict(stored_identity) != expected_identity:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_CHECKPOINT_IDENTITY_DRIFT")
    if (
        str(payload.get("b3_parent_sha256", "")).upper()
        != str(expected_b3_parent_sha256).upper()
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_B3_PARENT_HASH")
    if (
        str(payload.get("b3_state_sha256", "")).upper()
        != str(expected_b3_state_sha256).upper()
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_B3_STATE_HASH")
    if int(payload.get("b3_parameters_in_optimizer", -1)) != 0:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_B3_IN_OPTIMIZER")
    if int(payload.get("sample_cache_size", -1)) != 0:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_SAMPLE_CACHE")
    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])
    grad_scaler.load_state_dict(payload["grad_scaler_state"])
    if restore_rng:
        restore_rng_state(payload["rng_state"])
    return {
        "epoch": int(payload["epoch"]),
        "global_step": int(payload["global_step"]),
        "best": dict(payload["best"]),
        "formal_history": list(payload["formal_history"]),
        "training_health": dict(payload["training_health"]),
        "checkpoint_sha256": actual,
        "identity_sha256": payload["identity_sha256"],
        "b3_parent_sha256": str(payload["b3_parent_sha256"]).upper(),
        "b3_state_sha256": str(payload["b3_state_sha256"]).upper(),
        "locked_test_access_count": 0,
        "payload": payload,
    }


__all__ = [
    "CHECKPOINT_FORMAT",
    "build_identity",
    "canonical_json_sha256",
    "capture_rng_state",
    "load_clean_stagec2_checkpoint",
    "restore_rng_state",
    "save_clean_stagec2_checkpoint",
    "sha256_file",
]
