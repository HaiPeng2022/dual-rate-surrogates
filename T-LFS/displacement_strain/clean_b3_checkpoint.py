"""Atomic, identity-strict checkpoints for clean B3 training."""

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


CHECKPOINT_FORMAT = "CLEAN_B3_CHECKPOINT_V1"


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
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
    # torch.load(map_location="cuda") also maps serialized RNG tensors to
    # CUDA. PyTorch RNG restore APIs require CPU ByteTensors even when the
    # model/optimizer checkpoint itself is restored on CUDA.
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


def _identity(
    *,
    manifest_sha256: str,
    scaler_sha256: Mapping[str, str],
    config_sha256: str,
) -> dict[str, Any]:
    return {
        "format": CHECKPOINT_FORMAT,
        "manifest_sha256": manifest_sha256.upper(),
        "scaler_sha256": {str(key): str(value).upper() for key, value in sorted(scaler_sha256.items())},
        "config_sha256": config_sha256.upper(),
        "locked_test_access_count": 0,
    }


def _hash_inputs(
    manifest_path: str | Path,
    scaler_paths: Mapping[str, str | Path],
    config_path: str | Path,
) -> tuple[Path, dict[str, Path], Path, dict[str, Any]]:
    manifest = deny_protected_path(manifest_path)
    config = deny_protected_path(config_path)
    scalers = {str(name): deny_protected_path(path) for name, path in scaler_paths.items()}
    if not scalers:
        raise RuntimeError("FAIL_CLEAN_B3_SCALER_PATHS_EMPTY")
    for path in (manifest, config, *scalers.values()):
        if not path.is_file():
            raise FileNotFoundError(path)
    identity = _identity(
        manifest_sha256=sha256_file(manifest),
        scaler_sha256={name: sha256_file(path) for name, path in scalers.items()},
        config_sha256=sha256_file(config),
    )
    return manifest, scalers, config, identity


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


def save_clean_b3_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    grad_scaler: Any,
    epoch: int,
    global_step: int,
    best: Mapping[str, Any],
    early_stop: Mapping[str, Any],
    manifest_path: str | Path,
    scaler_paths: Mapping[str, str | Path],
    config_path: str | Path,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    destination = deny_protected_path(path)
    if scheduler is None or not hasattr(scheduler, "state_dict"):
        raise RuntimeError("FAIL_CLEAN_B3_SCHEDULER_REQUIRED")
    if grad_scaler is None or not hasattr(grad_scaler, "state_dict"):
        raise RuntimeError("FAIL_CLEAN_B3_GRAD_SCALER_REQUIRED")
    if epoch < 0 or global_step < 0:
        raise RuntimeError("FAIL_CLEAN_B3_NEGATIVE_PROGRESS")
    manifest, scalers, config, identity = _hash_inputs(manifest_path, scaler_paths, config_path)
    identity_sha256 = canonical_json_sha256(identity)

    payload: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "model_name": "CleanB3_U_LE",
        "output_contract": ["U1", "U2", "U3", "LE11", "LE22", "LE33", "LE12", "LE13", "LE23"],
        "forbidden_outputs": ["Hkin", "S", "Mises", "SDV"],
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "grad_scaler_state": grad_scaler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best": dict(best),
        "early_stop": dict(early_stop),
        "rng_state": capture_rng_state(),
        "manifest": {"path": str(manifest), "sha256": identity["manifest_sha256"]},
        "scalers": {
            name: {"path": str(scalers[name]), "sha256": identity["scaler_sha256"][name]}
            for name in sorted(scalers)
        },
        "config": {"path": str(config), "sha256": identity["config_sha256"]},
        "identity": identity,
        "identity_sha256": identity_sha256,
        "locked_test_access_count": 0,
        "extra": dict(extra or {}),
    }
    checksum = _atomic_torch_save(destination, payload)
    return {
        "path": str(destination),
        "sha256": checksum,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "identity_sha256": identity_sha256,
        "locked_test_access_count": 0,
    }


def _read_companion_checksum(path: Path) -> str | None:
    companion = path.with_name(path.name + ".sha256")
    if not companion.is_file():
        return None
    tokens = companion.read_text(encoding="utf-8").strip().split()
    return tokens[0].upper() if tokens else None


def load_clean_b3_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    grad_scaler: Any,
    manifest_path: str | Path,
    scaler_paths: Mapping[str, str | Path],
    config_path: str | Path,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    source = deny_protected_path(path)
    gc_checkpoint_generations(source)
    committed = resolve_committed_checkpoint(source)
    generation_source = Path(committed["generation_path"])
    actual_file_sha256 = str(committed["sha256"])

    _, _, _, expected_identity = _hash_inputs(manifest_path, scaler_paths, config_path)
    payload = torch.load(
        generation_source, map_location=map_location, weights_only=False
    )
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise RuntimeError("FAIL_CLEAN_B3_CHECKPOINT_FORMAT")
    assert_zero_locked_test_access(payload.get("locked_test_access_count"))
    stored_identity = payload.get("identity")
    if not isinstance(stored_identity, Mapping):
        raise RuntimeError("FAIL_CLEAN_B3_CHECKPOINT_IDENTITY_MISSING")
    if canonical_json_sha256(stored_identity) != payload.get("identity_sha256"):
        raise RuntimeError("FAIL_CLEAN_B3_CHECKPOINT_IDENTITY_HASH")
    if dict(stored_identity) != expected_identity:
        if stored_identity.get("config_sha256") != expected_identity["config_sha256"]:
            raise RuntimeError("FAIL_CLEAN_B3_CONFIG_HASH")
        if stored_identity.get("manifest_sha256") != expected_identity["manifest_sha256"]:
            raise RuntimeError("FAIL_CLEAN_B3_MANIFEST_HASH")
        if stored_identity.get("scaler_sha256") != expected_identity["scaler_sha256"]:
            raise RuntimeError("FAIL_CLEAN_B3_SCALER_HASH")
        raise RuntimeError("FAIL_CLEAN_B3_CHECKPOINT_IDENTITY")

    if scheduler is None or grad_scaler is None:
        raise RuntimeError("FAIL_CLEAN_B3_RESUME_STATE_OBJECTS_REQUIRED")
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
        "early_stop": dict(payload["early_stop"]),
        "checkpoint_sha256": actual_file_sha256,
        "identity_sha256": payload["identity_sha256"],
        "locked_test_access_count": 0,
        "payload": payload,
    }


__all__ = [
    "CHECKPOINT_FORMAT",
    "capture_rng_state",
    "load_clean_b3_checkpoint",
    "restore_rng_state",
    "save_clean_b3_checkpoint",
    "sha256_file",
]
