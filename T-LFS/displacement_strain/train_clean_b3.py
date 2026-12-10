"""Train the clean random-initialized B3 U/LE branch.

The locked-test audit hook is deliberately installed before importing torch or
any PT-aware project module.  Formal hyperparameters are compiled from the
governance plan plus the explicitly frozen B3 sampling protocol; no CLI option
can override them.
"""

from __future__ import annotations

# ---- history protection: this block must remain before torch/PT imports ----
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


V60_ROOT = Path(__file__).resolve().parents[1]
GOVERNANCE = V60_ROOT / "00_governance"
if str(GOVERNANCE) not in sys.path:
    sys.path.insert(0, str(GOVERNANCE))

from locked_test_guard import (  # noqa: E402
    assert_zero_locked_test_access,
    deny_protected_command,
    deny_protected_path,
    install_python_open_audit_hook,
)
from checkpoint_transaction import (  # noqa: E402
    commit_last_then_promote_best,
    recover_pending_best_promotion,
)
from training_resume_protocol import (  # noqa: E402
    EPOCH_COMMITTED,
    PENDING_VALIDATION,
    PERIODIC_RECOVERY_INTERVAL_STEPS,
    TRAINING_IN_PROGRESS,
    assert_sample_sequence_identity,
    committed_history_epoch_for_phase,
    configure_runtime_reproducibility,
    cumulative_runtime,
    formal_safe_stop_request,
    ordered_sample_sequence_identity,
    source_pt_launch_identity_from_environment,
    validate_checkpoint_phase,
)

install_python_open_audit_hook()
deny_protected_command(sys.argv)

# No import above this line may load torch or a PT-aware project module.
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from formal_candidate_protocol import retain_formal_candidate  # noqa: E402
from validation_component_health import (  # noqa: E402
    StreamingComponentHealth,
)

DATA_CONTRACT = V60_ROOT / "01_data_contract"
THIS_DIR = Path(__file__).resolve().parent
for directory in (DATA_CONTRACT, THIS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from clean_physical_factory import (  # noqa: E402
    CleanPhysicalGraphFactory,
    CleanScalerPaths,
)
from clean_v21_factory import CleanV21Factory  # noqa: E402
from clean_b3_checkpoint import (  # noqa: E402
    load_clean_b3_checkpoint,
    save_clean_b3_checkpoint,
    sha256_file,
)
from clean_b3_loss import (  # noqa: E402
    AffineInverseSpec,
    CleanB3LossConfig,
    clean_b3_physical_loss,
)
from clean_b3_model import CleanB3ULE  # noqa: E402
from clean_b3_sampler import (  # noqa: E402
    CleanB3EpochSampler,
    load_clean_manifest,
    validate_group_split,
)


DEFAULT_PLAN = GOVERNANCE / "frozen_retraining_plan.json"
DEFAULT_MANIFEST = GOVERNANCE / "clean_dev_manifest.csv"
DEFAULT_SCALER_MANIFEST = (
    V60_ROOT / "02_scalers/outputs/v60_frozen_scaler_manifest.json"
)
TRAINER_FORMAT = "CLEAN_B3_TRAINER_V1"


@dataclass(frozen=True)
class FrozenB3Protocol:
    plan_id: str
    branch: str
    seed: int = 20260727
    graphs_per_epoch: int = 512
    base_fraction: float = 0.65
    last100_fraction: float = 0.35
    frame0_fraction: float = 0.15
    frame1_fraction: float = 0.30
    frame2_fraction: float = 0.55
    max_epochs: int = 80
    minimum_epochs: int = 30
    full_validation_every_epochs: int = 5
    patience_full_validations: int = 6
    optimizer: str = "AdamW"
    learning_rate: float = 1.0e-4
    weight_decay: float = 1.0e-6
    scheduler: str = "cosine"
    amp: bool = True
    gradient_clip: float = 1.0
    batch_size: int = 1
    num_workers: int = 0
    sample_cache_size: int = 0
    augmentation: int = 0
    min_delta: float = 0.0


def load_sequence_binding(
    args: argparse.Namespace, *, formal: bool
) -> dict[str, Any] | None:
    if not formal:
        return None
    if (
        args.sequence_identity_manifest is None
        or args.sequence_branch_config is None
    ):
        raise RuntimeError("FAIL_CLEAN_B3_FORMAL_SEQUENCE_IDENTITY_REQUIRED")
    identity_path = deny_protected_path(args.sequence_identity_manifest)
    branch_path = deny_protected_path(args.sequence_branch_config)
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    branch = json.loads(branch_path.read_text(encoding="utf-8"))
    identity_sha256 = sha256_file(identity_path)
    if str(branch.get("branch", "")).lower() != "b3":
        raise RuntimeError("FAIL_CLEAN_B3_SEQUENCE_BRANCH")
    if (
        str(branch.get("sequence_identity_sha256", "")).upper()
        != identity_sha256
    ):
        raise RuntimeError("FAIL_CLEAN_B3_SEQUENCE_IDENTITY_HASH")
    assert_zero_locked_test_access(identity.get("locked_test_access_count"))
    assert_zero_locked_test_access(branch.get("locked_test_access_count"))
    return {
        "sequence_identity_manifest": str(identity_path.resolve()),
        "sequence_identity_sha256": identity_sha256,
        "sequence_branch_config": str(branch_path.resolve()),
        "sequence_branch_config_sha256": sha256_file(branch_path),
    }


EXPECTED_BRANCH = {
    "branch": "CLEAN_B3_U_LE_V1",
    "max_epochs": 80,
    "graphs_per_epoch": 512,
    "full_validation_every_epochs": 5,
    "formal_validation_scope": (
        "all_1530_original_validation_rows_natural_distribution"
    ),
    "formal_selection_metric": "graph_balanced_total_U_LE_loss",
    "formal_selection_direction": "minimize",
    "minimum_epochs": 30,
    "early_stopping_patience_full_validations": 6,
    "early_stopping_min_delta": 0.0,
    "optimizer": "AdamW",
    "learning_rate": 0.0001,
    "weight_decay": 0.000001,
    "scheduler": "cosine",
    "amp": True,
    "gradient_clip": 1.0,
    "sample_cache_size": 0,
}
EXPECTED_OUTPUTS = [
    "U1",
    "U2",
    "U3",
    "LE11",
    "LE22",
    "LE33",
    "LE12",
    "LE13",
    "LE23",
]
MODEL_CONFIG = {
    "node_continuous_dim": 9,
    "element_continuous_dim": 9,
    "macro_input_dim": 24,
    "node_dim": 64,
    "element_dim": 64,
    "macro_dim": 64,
    "blocks": 3,
    "hidden_dim": 188,
    "slot_dim": 8,
    "use_checkpointing": True,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest().upper()


def atomic_bytes(path: Path, payload: bytes) -> None:
    path = deny_protected_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_bytes(path, json.dumps(payload, indent=2, allow_nan=False).encode("utf-8"))


def atomic_text(path: Path, text: str) -> None:
    atomic_bytes(path, text.encode("utf-8"))


def atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        atomic_text(path, "")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    temporary = deny_protected_path(path).with_name(path.name + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def reconcile_committed_history(
    path: Path,
    *,
    committed_epoch: int,
    committed_row: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    existing = read_csv_rows(path)
    rows = [
        dict(row)
        for row in existing
        if int(row.get("epoch", -1)) < int(committed_epoch)
    ]
    if committed_epoch > 0:
        if committed_row is None:
            matches = [
                dict(row)
                for row in existing
                if int(row.get("epoch", -1)) == int(committed_epoch)
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    "FAIL_CLEAN_B3_RESUME_HISTORY_NOT_RECONSTRUCTIBLE"
                )
            committed_row = matches[0]
        if int(committed_row.get("epoch", -1)) != int(committed_epoch):
            raise RuntimeError("FAIL_CLEAN_B3_COMMITTED_HISTORY_EPOCH")
        rows.append(dict(committed_row))
    atomic_csv(path, rows)
    return rows


def load_frozen_protocol(
    plan_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    enforce_manifest_path: bool = True,
) -> tuple[FrozenB3Protocol, dict[str, Any]]:
    path = deny_protected_path(plan_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan.get("plan_id") != "V60_CLEAN_PHYSICS_SEMANTIC_RETRAINING_V1":
        raise RuntimeError("FAIL_CLEAN_B3_PLAN_ID_DRIFT")
    if plan.get("frozen_before_formal_training") is not True:
        raise RuntimeError("FAIL_CLEAN_B3_PLAN_NOT_FROZEN")
    data = plan.get("data", {})
    data_expected = {
        "train_groups": 4080,
        "train_rows": 12240,
        "validation_groups": 510,
        "validation_rows": 1530,
        "original_only": True,
        "augmentation": 0,
        "group_wise_split": True,
        "frame_or_stage_model_input": False,
        "old_locked_test_allowed": False,
        "old_locked_test_access_count_required": 0,
    }
    for key, expected in data_expected.items():
        if data.get(key) != expected:
            raise RuntimeError(
                f"FAIL_CLEAN_B3_PLAN_DATA_DRIFT key={key} expected={expected!r} actual={data.get(key)!r}"
            )
    if manifest_path is not None and enforce_manifest_path:
        declared = deny_protected_path(data.get("manifest", ""))
        actual = deny_protected_path(manifest_path)
        if declared != actual:
            raise RuntimeError("FAIL_CLEAN_B3_PLAN_MANIFEST_DRIFT")
    branches = [
        value
        for value in plan.get("branch_sequence", [])
        if value.get("branch") == "CLEAN_B3_U_LE_V1"
    ]
    if len(branches) != 1:
        raise RuntimeError("FAIL_CLEAN_B3_PLAN_BRANCH")
    branch = branches[0]
    for key, expected in EXPECTED_BRANCH.items():
        if branch.get(key) != expected:
            raise RuntimeError(
                f"FAIL_CLEAN_B3_PROTOCOL_DRIFT key={key} expected={expected!r} actual={branch.get(key)!r}"
            )
    if branch.get("outputs") != EXPECTED_OUTPUTS:
        raise RuntimeError("FAIL_CLEAN_B3_OUTPUT_PROTOCOL_DRIFT")
    forbidden = set(branch.get("forbidden_outputs", []))
    if not {"S6", "Mises", "SDV"}.issubset(forbidden):
        raise RuntimeError("FAIL_CLEAN_B3_FORBIDDEN_OUTPUT_PROTOCOL_DRIFT")
    if "removed" not in str(branch.get("hkin", "")).lower():
        raise RuntimeError("FAIL_CLEAN_B3_HKIN_PROTOCOL_DRIFT")
    if int(branch.get("seed", -1)) != 20260727:
        raise RuntimeError("FAIL_CLEAN_B3_SEED_PROTOCOL_DRIFT")
    architecture = branch.get("architecture", {})
    expected_architecture = {
        "node_continuous_dim": 9,
        "element_continuous_dim": 9,
        "node_latent_dim": 64,
        "element_latent_dim": 64,
        "macro_latent_dim": 64,
        "hidden_dim": 188,
        "alternating_node_element_blocks": 3,
        "physical_edge_blocks": 3,
        "pbc_messages": False,
        "pbc_parameter_modules_retained_for_historical_capacity_match": False,
        "formal_graph_execution": "PHYSICAL_EDGE_ONLY",
        "hkin_input": "ABSENT_NO_ZERO_INPUT_WEIGHTS",
        "activation_checkpointing": True,
        "parameter_count_expected": 980999,
        "historical_branch_parameter_count": 981833,
    }
    for key, expected in expected_architecture.items():
        if architecture.get(key) != expected:
            raise RuntimeError(
                f"FAIL_CLEAN_B3_ARCHITECTURE_PROTOCOL_DRIFT key={key} "
                f"expected={expected!r} actual={architecture.get(key)!r}"
            )
    sampling = branch.get("train_sampling", {})
    expected_sampling = {
        "base_fraction": 0.65,
        "last100_fraction": 0.35,
        "frame0_fraction": 0.15,
        "frame1_fraction": 0.30,
        "frame2_fraction": 0.55,
        "source_group_repeat_limited": True,
    }
    for key, expected in expected_sampling.items():
        if sampling.get(key) != expected:
            raise RuntimeError(
                f"FAIL_CLEAN_B3_SAMPLING_PROTOCOL_DRIFT key={key} "
                f"expected={expected!r} actual={sampling.get(key)!r}"
            )
    protocol = FrozenB3Protocol(
        plan_id=str(plan["plan_id"]),
        branch=str(branch["branch"]),
        seed=int(branch["seed"]),
        graphs_per_epoch=int(branch["graphs_per_epoch"]),
        base_fraction=float(sampling["base_fraction"]),
        last100_fraction=float(sampling["last100_fraction"]),
        frame0_fraction=float(sampling["frame0_fraction"]),
        frame1_fraction=float(sampling["frame1_fraction"]),
        frame2_fraction=float(sampling["frame2_fraction"]),
        max_epochs=int(branch["max_epochs"]),
        minimum_epochs=int(branch["minimum_epochs"]),
        full_validation_every_epochs=int(branch["full_validation_every_epochs"]),
        patience_full_validations=int(
            branch["early_stopping_patience_full_validations"]
        ),
        min_delta=float(branch["early_stopping_min_delta"]),
        optimizer=str(branch["optimizer"]),
        learning_rate=float(branch["learning_rate"]),
        weight_decay=float(branch["weight_decay"]),
        scheduler=str(branch["scheduler"]),
        amp=bool(branch["amp"]),
        gradient_clip=float(branch["gradient_clip"]),
        sample_cache_size=int(branch["sample_cache_size"]),
        augmentation=int(data["augmentation"]),
    )
    if protocol != FrozenB3Protocol(
        plan_id=protocol.plan_id, branch=protocol.branch
    ):
        raise RuntimeError("FAIL_CLEAN_B3_COMPILED_PROTOCOL_DRIFT")
    return protocol, plan


def validate_scaler_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = deny_protected_path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    if value.get("verdict") != "PASS_V60_FROZEN_TRAIN_ONLY_SCALERS":
        raise RuntimeError("FAIL_CLEAN_B3_SCALERS_NOT_FORMALLY_FROZEN")
    if value.get("formal_complete") is not True:
        raise RuntimeError("FAIL_CLEAN_B3_SCALERS_PARTIAL")
    if value.get("normalization_depth") != 1:
        raise RuntimeError("FAIL_CLEAN_B3_NORMALIZATION_DEPTH")
    assert_zero_locked_test_access(value.get("locked_test_access_count"))
    expected = {"MACRO": 24, "U": 3, "S6": 6, "LE6": 6}
    artifacts = value.get("artifacts", {})
    for entity, width in expected.items():
        artifact = artifacts.get(entity, {})
        artifact_path = deny_protected_path(artifact.get("path", ""))
        if not artifact_path.is_file():
            raise FileNotFoundError(artifact_path)
        if int(artifact.get("features", -1)) != width:
            raise RuntimeError(f"FAIL_CLEAN_B3_SCALER_WIDTH_{entity}")
        actual = sha256_file(artifact_path)
        if actual != str(artifact.get("sha256", "")).upper():
            raise RuntimeError(f"FAIL_CLEAN_B3_SCALER_HASH_{entity}")
        if "TRAIN_ONLY" not in str(artifact.get("fit_scope", "")).upper():
            raise RuntimeError(f"FAIL_CLEAN_B3_SCALER_SCOPE_{entity}")
    return value


def build_frozen_config(
    *,
    protocol: FrozenB3Protocol,
    plan_path: str | Path,
    manifest_path: str | Path,
    scaler_manifest_path: str | Path,
    scaler_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    artifacts = scaler_manifest["artifacts"]
    return {
        "format": TRAINER_FORMAT,
        "model_name": "CleanB3_U_LE",
        "initialization": "random",
        "protocol": asdict(protocol),
        "model": dict(MODEL_CONFIG),
        "loss": {
            "prediction_mapping": {
                "U": "U_norm",
                "LE": "LE_node_norm",
            },
            "target_mapping": {"U": "target.U", "LE": "target.LE"},
            "space": (
                "physical_residual_divided_by_frozen_train_only_component_scale"
            ),
            "reduction": "per_graph_then_graph_mean",
            "field_weighting": (
                "equal_U_LE_fields_then_equal_components_within_each_field"
            ),
            "formula": (
                "0.5*mean(U3_normalized_component_MSE)"
                "+0.5*mean(LE6_normalized_component_MSE)"
            ),
            "u_component_weights": [1.0, 1.0, 1.0],
            "le_component_weights": [1.0] * 6,
            "effective_single_u_component_weight": 1.0 / 6.0,
            "effective_single_le_component_weight": 1.0 / 12.0,
            "validation_weight_search": False,
        },
        "data": {
            "manifest_path": str(deny_protected_path(manifest_path)),
            "manifest_sha256": sha256_file(deny_protected_path(manifest_path)),
            "train_only_sampling": True,
            "validation": "full_natural_distribution_every_5_epochs",
            "batch_size": 1,
            "num_workers": 0,
            "sample_cache_size": 0,
        },
        "scalers": {
            "manifest_path": str(deny_protected_path(scaler_manifest_path)),
            "manifest_sha256": sha256_file(
                deny_protected_path(scaler_manifest_path)
            ),
            "normalization_depth": 1,
            "artifacts": {
                entity: {
                    "path": str(deny_protected_path(artifacts[entity]["path"])),
                    "sha256": str(artifacts[entity]["sha256"]).upper(),
                }
                for entity in ("MACRO", "U", "S6", "LE6")
            },
        },
        "governance": {
            "plan_path": str(deny_protected_path(plan_path)),
            "plan_sha256": sha256_file(deny_protected_path(plan_path)),
            "old_locked_test_allowed": False,
            "locked_test_access_count": 0,
        },
        "forbidden_outputs": ["Hkin", "S", "Mises", "SDV"],
    }


def ensure_frozen_config(path: str | Path, expected: Mapping[str, Any]) -> str:
    destination = deny_protected_path(path)
    payload = canonical_json_bytes(expected)
    expected_hash = hashlib.sha256(payload).hexdigest().upper()
    if destination.is_file():
        existing = destination.read_bytes()
        if existing != payload:
            raise RuntimeError("FAIL_CLEAN_B3_CONFIG_DRIFT")
    else:
        atomic_bytes(destination, payload)
    actual_hash = sha256_file(destination)
    if actual_hash != expected_hash:
        raise RuntimeError("FAIL_CLEAN_B3_CONFIG_HASH_AFTER_WRITE")
    return actual_hash


def build_dry_run_contract(
    *,
    protocol: FrozenB3Protocol,
    rows: Sequence[Any],
    frozen_config: Mapping[str, Any],
    strict_counts: bool = True,
) -> dict[str, Any]:
    split = validate_group_split(rows)
    if strict_counts:
        expected = {
            "train_groups": 4080,
            "validation_groups": 510,
            "train_rows": 12240,
            "validation_rows": 1530,
        }
        for key, count in expected.items():
            if int(split[key]) != count:
                raise RuntimeError(
                    f"FAIL_CLEAN_B3_MANIFEST_COUNT_{key.upper()} expected={count} actual={split[key]}"
                )
    sampler = CleanB3EpochSampler(
        rows,
        seed=protocol.seed,
        graphs_per_epoch=protocol.graphs_per_epoch,
        family_weights=(protocol.base_fraction, protocol.last100_fraction),
        frame_weights=(
            protocol.frame0_fraction,
            protocol.frame1_fraction,
            protocol.frame2_fraction,
        ),
    )
    audit = sampler.epoch_audit(1)
    if audit["family_counts"] != {"base": 333, "last100": 179}:
        raise RuntimeError("FAIL_CLEAN_B3_FAMILY_QUOTA")
    if audit["frame_counts"] != {"0": 77, "1": 154, "2": 281}:
        raise RuntimeError("FAIL_CLEAN_B3_FRAME_QUOTA")
    if not audit["train_only"]:
        raise RuntimeError("FAIL_CLEAN_B3_SAMPLER_NOT_TRAIN_ONLY")
    return {
        "format": "CLEAN_B3_DRY_RUN_CONTRACT_V1",
        "protocol": asdict(protocol),
        "split_audit": split,
        "epoch1_sampler_audit": audit,
        "validation_row_order": (
            "source_group_id_ascending_then_frame_local_idx_ascending"
        ),
        "validation_is_natural_distribution": True,
        "formal_validation_only_updates_best": True,
        "checkpoint_policy": "atomic_last_every_epoch_and_formal_best_only",
        "config_sha256": canonical_sha256(frozen_config),
        "pt_files_opened": 0,
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "gpu_initialized": False,
        "locked_test_access_count": 0,
        "verdict": "PASS_CLEAN_B3_DRY_RUN_CONTRACT",
    }


def _scaler_paths(value: Mapping[str, Any]) -> tuple[CleanScalerPaths, dict[str, Path]]:
    artifacts = value["artifacts"]
    paths = {
        "macro": deny_protected_path(artifacts["MACRO"]["path"]),
        "u": deny_protected_path(artifacts["U"]["path"]),
        "s": deny_protected_path(artifacts["S6"]["path"]),
        "le": deny_protected_path(artifacts["LE6"]["path"]),
    }
    return (
        CleanScalerPaths(
            macro=paths["macro"],
            u=paths["u"],
            s=paths["s"],
            le=paths["le"],
            source_mode="FORMAL_V60_INDEPENDENT",
        ),
        paths,
    )


def _set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_optimizer_state(
    optimizer: torch.optim.Optimizer, device: torch.device
) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _autocast(device: torch.device, enabled: bool):
    return torch.amp.autocast(
        device_type=device.type,
        enabled=bool(enabled and device.type == "cuda"),
    )


def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:  # older supported PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _grad_scaler_scale(scaler: Any) -> float:
    return float(scaler.get_scale()) if hasattr(scaler, "get_scale") else 1.0


def _lower_grad_scaler(scaler: Any) -> None:
    current = _grad_scaler_scale(scaler)
    try:
        scaler.update(new_scale=max(current / 2.0, 1.0))
    except TypeError:
        scaler.update(max(current / 2.0, 1.0))


def _loss_inputs(
    output: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    required_output = {"U_norm", "LE_node_norm"}
    if not required_output.issubset(output):
        raise RuntimeError("FAIL_CLEAN_B3_MODEL_OUTPUT_MAPPING")
    if not {"U", "LE"}.issubset(target):
        raise RuntimeError("FAIL_CLEAN_B3_TARGET_MAPPING")
    return (
        {"U": output["U_norm"], "LE": output["LE_node_norm"]},
        {"U": target["U"], "LE": target["LE"]},
    )


def _assert_physical_only_graph(graph: Any) -> None:
    """Reject a context that would make the frozen execution claim ambiguous."""

    if hasattr(graph, "pbc_edges") and int(graph.pbc_edges.numel()) != 0:
        raise RuntimeError("FAIL_CLEAN_B3_FORMAL_CONTEXT_PBC_EDGES_NOT_EMPTY")


def _validate_full(
    *,
    model: torch.nn.Module,
    factory: CleanV21Factory,
    rows: Sequence[Mapping[str, Any]],
    device: torch.device,
    amp: bool,
    u_inverse: AffineInverseSpec,
    le_inverse: AffineInverseSpec,
    loss_config: CleanB3LossConfig,
) -> dict[str, Any]:
    if any(str(row.get("split", "")).lower() != "val" for row in rows):
        raise RuntimeError("FAIL_CLEAN_B3_VALIDATION_SPLIT")
    model.eval()
    total = 0.0
    u_total = 0.0
    le_total = 0.0
    u_physical = np.zeros(3, dtype=np.float64)
    le_physical = np.zeros(6, dtype=np.float64)
    u_output_health = StreamingComponentHealth(("U1", "U2", "U3"))
    le_output_health = StreamingComponentHealth(
        ("LE11", "LE22", "LE33", "LE12", "LE13", "LE23")
    )
    count = 0
    with torch.no_grad():
        for row in rows:
            sample = factory.get(row, require_kinematics=False).to(device)
            _assert_physical_only_graph(sample.graph)
            with _autocast(device, amp):
                output = model(sample.graph)
                predictions, targets = _loss_inputs(output, sample.target)
                result = clean_b3_physical_loss(
                    predictions,
                    targets,
                    u_inverse=u_inverse,
                    le_inverse=le_inverse,
                    config=loss_config,
                )
            if not all(
                bool(torch.isfinite(value).all())
                for value in output.values()
                if torch.is_tensor(value)
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_B3_NONFINITE_VALIDATION_OUTPUT"
                )
            u_output_health.update(output["U_norm"])
            le_output_health.update(output["LE_node_norm"])
            loss = float(result["loss"].detach().cpu())
            if not np.isfinite(loss):
                raise RuntimeError("FAIL_CLEAN_B3_NONFINITE_VALIDATION_LOSS")
            total += loss
            u_total += float(result["u_per_graph"].mean().detach().cpu())
            le_total += float(result["le_per_graph"].mean().detach().cpu())
            u_physical += (
                result["u_physical_component_mse_graph_mean"]
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            le_physical += (
                result["le_physical_component_mse_graph_mean"]
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            count += 1
            del sample, output, predictions, targets, result
    if count != len(rows) or count == 0:
        raise RuntimeError("FAIL_CLEAN_B3_VALIDATION_COUNT")
    prediction_component_health = {
        **u_output_health.report(),
        **le_output_health.report(),
    }
    if not all(
        row["finite"] is True and row["noncollapsed"] is True
        for row in prediction_component_health.values()
    ):
        raise RuntimeError(
            "FAIL_CLEAN_B3_FORMAL_VALIDATION_COMPONENT_COLLAPSE"
        )
    return {
        "row_count": count,
        "loss": total / count,
        "u_loss": u_total / count,
        "le_loss": le_total / count,
        **{f"U{i + 1}_physical_mse": float(u_physical[i] / count) for i in range(3)},
        **{
            f"LE{name}_physical_mse": float(le_physical[i] / count)
            for i, name in enumerate(("11", "22", "33", "12", "13", "23"))
        },
        "distribution": "full_validation_natural_manifest_order",
        "formal": True,
        "finite": True,
        "invalid_nan_inf_count": 0,
        "prediction_component_health": prediction_component_health,
        "all_prediction_components_noncollapsed": True,
        "locked_test_access_count": 0,
    }


def _checkpoint_extra(
    *,
    checkpoint_phase: str,
    resume_epoch: int,
    resume_cursor: int,
    sample_sequence_identity: Mapping[str, Any],
    epoch_loss_sum: float,
    epoch_u_loss_sum: float,
    epoch_le_loss_sum: float,
    epoch_steps: int,
    epoch_attempts: int,
    epoch_skipped: int,
    grad_scaler_scale_start: float,
    attempted_steps_total: int,
    successful_steps_total: int,
    skipped_steps_total: int,
    pending_epoch_row: Mapping[str, Any] | None,
    formal_validation_count: int,
    sampler_audit: Mapping[str, Any],
    run_mode: str,
    runtime_reproducibility: Mapping[str, Any],
    source_pt_launch_identity: Mapping[str, Any] | None,
    runtime_totals: Mapping[str, float],
) -> dict[str, Any]:
    phase = validate_checkpoint_phase(checkpoint_phase)
    return {
        "checkpoint_phase": phase,
        "resume_epoch": int(resume_epoch),
        "resume_cursor": int(resume_cursor),
        "sample_sequence_identity": dict(sample_sequence_identity),
        "epoch_loss_sum": float(epoch_loss_sum),
        "epoch_u_loss_sum": float(epoch_u_loss_sum),
        "epoch_le_loss_sum": float(epoch_le_loss_sum),
        "epoch_steps": int(epoch_steps),
        "epoch_attempts": int(epoch_attempts),
        "epoch_skipped": int(epoch_skipped),
        "grad_scaler_scale_start": float(grad_scaler_scale_start),
        "attempted_steps_total": int(attempted_steps_total),
        "successful_steps_total": int(successful_steps_total),
        "skipped_steps_total": int(skipped_steps_total),
        "pending_epoch_row": (
            dict(pending_epoch_row)
            if pending_epoch_row is not None
            else None
        ),
        "formal_validation_count": int(formal_validation_count),
        "sampler_audit": dict(sampler_audit),
        "run_mode": run_mode,
        "runtime_reproducibility": dict(runtime_reproducibility),
        "runtime_totals": dict(runtime_totals),
        "source_pt_launch_identity": (
            dict(source_pt_launch_identity)
            if source_pt_launch_identity is not None
            else None
        ),
        "periodic_recovery_interval_steps": (
            PERIODIC_RECOVERY_INTERVAL_STEPS
        ),
        "locked_test_access_count": 0,
    }


def _environment(
    device_requested: str,
    runtime_reproducibility: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "generated_at": utc_now(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device_requested": device_requested,
        "cuda_environment": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "runtime_reproducibility": dict(runtime_reproducibility),
        "sample_cache_size": 0,
        "locked_test_access_count": 0,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    assert_zero_locked_test_access(0)
    plan_path = deny_protected_path(args.plan)
    manifest_path = deny_protected_path(args.manifest)
    scaler_manifest_path = deny_protected_path(args.scaler_manifest)
    output_dir = deny_protected_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    protocol, _ = load_frozen_protocol(
        plan_path, manifest_path=manifest_path, enforce_manifest_path=True
    )
    scaler_manifest = validate_scaler_manifest(scaler_manifest_path)
    rows = load_clean_manifest(manifest_path)
    sequence_binding = load_sequence_binding(
        args, formal=not args.smoke and not args.dry_run
    )
    frozen_config = build_frozen_config(
        protocol=protocol,
        plan_path=plan_path,
        manifest_path=manifest_path,
        scaler_manifest_path=scaler_manifest_path,
        scaler_manifest=scaler_manifest,
    )
    frozen_config["formal_sequence_binding"] = sequence_binding
    frozen_config["resume_protocol"] = {
        "phases": [
            TRAINING_IN_PROGRESS,
            PENDING_VALIDATION,
            EPOCH_COMMITTED,
        ],
        "periodic_recovery_interval_steps": (
            PERIODIC_RECOVERY_INTERVAL_STEPS
        ),
        "ordered_sample_sequence_identity_required": True,
        "validation_crash_replays_optimizer_steps": False,
        "cuda_bitwise_trajectory_claimed": False,
    }
    config_path = output_dir / "config_frozen.json"
    config_sha256 = ensure_frozen_config(config_path, frozen_config)
    sampler = CleanB3EpochSampler(rows)
    contract = build_dry_run_contract(
        protocol=protocol,
        rows=rows,
        frozen_config=frozen_config,
        strict_counts=True,
    )
    atomic_json(output_dir / "dry_run_contract.json", contract)
    command = " ".join(f'"{value}"' if " " in value else value for value in sys.argv)
    atomic_text(output_dir / "command.txt", command + "\n")

    if args.dry_run:
        status = {
            "format": TRAINER_FORMAT,
            "status": "DRY_RUN_COMPLETE",
            "config_sha256": config_sha256,
            "formal_training_started": False,
            "pt_files_opened": 0,
            "validation_pt_reads": 0,
            "test_pt_reads": 0,
            "gpu_initialized": False,
            "locked_test_access_count": 0,
            "verdict": "PASS_CLEAN_B3_DRY_RUN_CONTRACT",
        }
        atomic_json(output_dir / "run_status.json", status)
        atomic_json(
            output_dir / "environment.json",
            {
                "python": sys.version,
                "python_executable": sys.executable,
                "platform": platform.platform(),
                "device_requested": args.device,
                "gpu_initialized": False,
                "locked_test_access_count": 0,
            },
        )
        return status

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("FAIL_CLEAN_B3_CUDA_UNAVAILABLE")
    runtime_reproducibility = configure_runtime_reproducibility(
        torch, protocol.seed
    )
    source_pt_launch_identity = source_pt_launch_identity_from_environment(
        required=not args.smoke
    )
    scaler_paths, checkpoint_scaler_paths = _scaler_paths(scaler_manifest)
    clean_factory = CleanPhysicalGraphFactory.from_paths(
        clean_scalers=scaler_paths,
        require_pt_metadata=True,
        allow_audited_v20_test_scalers=False,
    )
    factory = CleanV21Factory(clean_factory)
    if factory.sample_cache_size != 0:
        raise RuntimeError("FAIL_CLEAN_B3_SAMPLE_CACHE")
    model = CleanB3ULE(**MODEL_CONFIG).to(device)
    parameter_report = model.parameter_report()
    if int(parameter_report["trainable_parameters"]) != 980999:
        raise RuntimeError(
            "FAIL_CLEAN_B3_PARAMETER_COUNT "
            f"expected=980999 actual={parameter_report['trainable_parameters']}"
        )
    if (
        parameter_report.get("formal_graph_execution") != "PHYSICAL_EDGE_ONLY"
        or parameter_report.get("contains_pbc_parameter_module") is not False
        or parameter_report.get("consumes_pbc_graph_tensors") is not False
    ):
        raise RuntimeError("FAIL_CLEAN_B3_FORMAL_GRAPH_EXECUTION_CONTRACT")
    model.set_normalizers(
        {
            "u_mean": clean_factory.clean.u.mean_,
            "u_scale": clean_factory.clean.u.scale_,
            "le_mean": clean_factory.clean.le.mean_,
            "le_scale": clean_factory.clean.le.scale_,
        }
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=protocol.learning_rate,
        weight_decay=protocol.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=protocol.max_epochs
    )
    amp_enabled = bool(protocol.amp and device.type == "cuda")
    grad_scaler = _grad_scaler(amp_enabled)
    u_inverse = AffineInverseSpec.from_scaler(
        clean_factory.clean.u, source="formal_v60_train_only_U"
    )
    le_inverse = AffineInverseSpec.from_scaler(
        clean_factory.clean.le, source="formal_v60_train_only_LE6"
    )
    loss_config = CleanB3LossConfig()
    loss_config.validate()

    best: dict[str, Any] = {
        "formal_validation_loss": None,
        "epoch": None,
        "checkpoint": None,
    }
    early_stop: dict[str, Any] = {
        "bad_formal_validations": 0,
        "patience": protocol.patience_full_validations,
        "minimum_epochs": protocol.minimum_epochs,
        "min_delta": protocol.min_delta,
        "optimizer_step_attempts_total": 0,
        "optimizer_successful_steps_total": 0,
        "skipped_nonfinite_steps_total": 0,
        "maximum_epoch_skipped_ratio": 0.0,
        "committed_epoch_row": None,
        "committed_validation_history": [],
        "checkpoint_transaction": {
            "commit_source": "last.pt",
            "best_is_promoted_from_last": True,
            "resume_recovery_count": 0,
        },
    }
    global_step = 0
    start_epoch = 1
    checkpoint_phase = EPOCH_COMMITTED
    resume_cursor = 0
    sample_sequence_identity: dict[str, Any] = {}
    epoch_loss_sum = 0.0
    epoch_u_loss_sum = 0.0
    epoch_le_loss_sum = 0.0
    epoch_steps = 0
    epoch_attempts_resume = 0
    epoch_skipped_resume = 0
    epoch_grad_scaler_scale_start_resume: float | None = None
    pending_epoch_row: dict[str, Any] | None = None
    formal_validation_count = 0
    training_history: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []
    prior_elapsed_seconds = 0.0
    prior_gpu_hours = 0.0
    history_path = output_dir / "training_history.csv"
    validation_history_path = output_dir / "full_validation_history.csv"

    if args.resume:
        resume_path = (
            output_dir / "last.pt"
            if str(args.resume).lower() == "auto"
            else deny_protected_path(args.resume)
        )
        state = load_clean_b3_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_scaler=grad_scaler,
            manifest_path=manifest_path,
            scaler_paths=checkpoint_scaler_paths,
            config_path=config_path,
            restore_rng=True,
            map_location=device,
        )
        _move_optimizer_state(optimizer, device)
        global_step = state["global_step"]
        best = state["best"]
        early_stop = state["early_stop"]
        extra = state["payload"].get("extra", {})
        assert_zero_locked_test_access(extra.get("locked_test_access_count", 0))
        checkpoint_phase = validate_checkpoint_phase(
            extra.get("checkpoint_phase", EPOCH_COMMITTED)
        )
        start_epoch = int(extra.get("resume_epoch", state["epoch"] + 1))
        resume_cursor = int(extra.get("resume_cursor", 0))
        sample_sequence_identity = dict(
            extra.get("sample_sequence_identity") or {}
        )
        epoch_loss_sum = float(extra.get("epoch_loss_sum", 0.0))
        epoch_u_loss_sum = float(extra.get("epoch_u_loss_sum", 0.0))
        epoch_le_loss_sum = float(extra.get("epoch_le_loss_sum", 0.0))
        epoch_steps = int(extra.get("epoch_steps", 0))
        epoch_attempts_resume = int(extra.get("epoch_attempts", 0))
        epoch_skipped_resume = int(extra.get("epoch_skipped", 0))
        epoch_grad_scaler_scale_start_resume = float(
            extra.get(
                "grad_scaler_scale_start",
                _grad_scaler_scale(grad_scaler),
            )
        )
        pending_value = extra.get("pending_epoch_row")
        pending_epoch_row = (
            dict(pending_value)
            if isinstance(pending_value, Mapping)
            else None
        )
        formal_validation_count = int(extra.get("formal_validation_count", 0))
        stored_runtime_totals = dict(extra.get("runtime_totals") or {})
        prior_elapsed_seconds = float(
            stored_runtime_totals.get("cumulative_elapsed_seconds", 0.0)
        )
        prior_gpu_hours = float(
            stored_runtime_totals.get("cumulative_gpu_hours", 0.0)
        )
        attempted_steps_total = int(
            extra.get(
                "attempted_steps_total",
                early_stop.get("optimizer_step_attempts_total", 0),
            )
        )
        successful_steps_total = int(
            extra.get(
                "successful_steps_total",
                early_stop.get("optimizer_successful_steps_total", 0),
            )
        )
        skipped_steps_total = int(
            extra.get(
                "skipped_steps_total",
                early_stop.get("skipped_nonfinite_steps_total", 0),
            )
        )
        stored_runtime = extra.get("runtime_reproducibility")
        if (
            isinstance(stored_runtime, Mapping)
            and dict(stored_runtime) != runtime_reproducibility
        ):
            raise RuntimeError("FAIL_CLEAN_B3_RUNTIME_CONTRACT_DRIFT")
        stored_launch = extra.get("source_pt_launch_identity")
        if (
            not args.smoke
            and (
                not isinstance(stored_launch, Mapping)
                or str(
                    stored_launch.get("inventory_summary_sha256", "")
                ).upper()
                != str(
                    source_pt_launch_identity.get(
                        "inventory_summary_sha256", ""
                    )
                ).upper()
                or dict(
                    stored_launch.get(
                        "inventory_aggregate_sha256", {}
                    )
                )
                != dict(
                    source_pt_launch_identity.get(
                        "inventory_aggregate_sha256", {}
                    )
                )
            )
        ):
            raise RuntimeError("FAIL_CLEAN_B3_SOURCE_PT_INVENTORY_DRIFT")
        committed_history_epoch = committed_history_epoch_for_phase(
            checkpoint_phase=checkpoint_phase,
            checkpoint_epoch=int(state["epoch"]),
        )
        committed_row_candidate = early_stop.get("committed_epoch_row")
        committed_row = (
            committed_row_candidate
            if isinstance(committed_row_candidate, Mapping)
            and int(committed_row_candidate.get("epoch", -1))
            == committed_history_epoch
            else None
        )
        training_history = reconcile_committed_history(
            history_path,
            committed_epoch=committed_history_epoch,
            committed_row=committed_row,
        )
        validation_history = [
            dict(row)
            for row in early_stop.get("committed_validation_history", [])
        ]
        atomic_csv(validation_history_path, validation_history)
        if Path(resume_path).resolve() == (output_dir / "last.pt").resolve():
            recovery = recover_pending_best_promotion(
                last_path=output_dir / "last.pt",
                best_path=output_dir / "best_validation.pt",
                committed_epoch=int(state["epoch"]),
                best_epoch=best.get("epoch"),
            )
            transaction = dict(early_stop.get("checkpoint_transaction", {}))
            transaction["last_resume_recovery"] = recovery
            if recovery.get("recovered") is True:
                transaction["resume_recovery_count"] = (
                    int(transaction.get("resume_recovery_count", 0)) + 1
                )
            early_stop["checkpoint_transaction"] = transaction
            if (
                checkpoint_phase == EPOCH_COMMITTED
                and validation_history
                and int(validation_history[-1].get("epoch", -1))
                == int(state["epoch"])
            ):
                restored_validation = validation_history[-1]
                retain_formal_candidate(
                    output_dir=output_dir,
                    branch="b3",
                    epoch=int(state["epoch"]),
                    last_path=output_dir / "last.pt",
                    validation=restored_validation,
                    selection_metric_name=(
                        "graph_balanced_total_U_LE_loss"
                    ),
                    selection_metric_value=float(
                        restored_validation["loss"]
                    ),
                    component_health=restored_validation[
                        "prediction_component_health"
                    ],
                    required_components=(
                        "U1",
                        "U2",
                        "U3",
                        "LE11",
                        "LE22",
                        "LE33",
                        "LE12",
                        "LE13",
                        "LE23",
                    ),
                )

    run_mode = "SMOKE" if args.smoke else "FORMAL"
    max_steps = int(args.max_steps)
    if args.smoke and max_steps <= 0:
        max_steps = global_step + 2
    atomic_json(
        output_dir / "environment.json",
        _environment(args.device, runtime_reproducibility),
    )
    start_time = time.time()
    segment_started = time.perf_counter()

    def _runtime_now() -> dict[str, float]:
        return cumulative_runtime(
            prior_elapsed_seconds=prior_elapsed_seconds,
            prior_gpu_hours=prior_gpu_hours,
            segment_started_monotonic=segment_started,
            device_type=device.type,
        )
    status: dict[str, Any] = {
        "format": TRAINER_FORMAT,
        "status": "RUNNING",
        "run_mode": run_mode,
        "start_time": utc_now(),
        "seed": protocol.seed,
        "epoch": start_epoch,
        "global_step": global_step,
        "config_sha256": config_sha256,
        "formal_sequence_binding": sequence_binding,
        "locked_test_access_count": 0,
    }
    atomic_json(output_dir / "run_status.json", status)

    validation_rows = sampler.validation_rows()
    stop_reason = "MAX_EPOCHS"
    last_completed_epoch = start_epoch - 1
    if not args.resume:
        attempted_steps_total = int(
            early_stop.get("optimizer_step_attempts_total", 0)
        )
        successful_steps_total = int(
            early_stop.get("optimizer_successful_steps_total", 0)
        )
        skipped_steps_total = int(
            early_stop.get("skipped_nonfinite_steps_total", 0)
        )
    for epoch in range(start_epoch, protocol.max_epochs + 1):
        sampled_rows = sampler.sample_epoch(epoch)
        audit = sampler.epoch_audit(epoch)
        observed_sequence_identity = ordered_sample_sequence_identity(
            sampled_rows
        )
        resume_same_epoch = (
            epoch == start_epoch
            and checkpoint_phase
            in {TRAINING_IN_PROGRESS, PENDING_VALIDATION}
        )
        if resume_same_epoch:
            if not sample_sequence_identity:
                raise RuntimeError(
                    "FAIL_CLEAN_B3_RESUME_SAMPLE_SEQUENCE_MISSING"
                )
            assert_sample_sequence_identity(
                sampled_rows, sample_sequence_identity
            )
        else:
            sample_sequence_identity = observed_sequence_identity
        pending_validation_resume = (
            epoch == start_epoch
            and checkpoint_phase == PENDING_VALIDATION
        )
        cursor = (
            len(sampled_rows)
            if pending_validation_resume
            else (resume_cursor if resume_same_epoch else 0)
        )
        if cursor < 0 or cursor > len(sampled_rows):
            raise RuntimeError("FAIL_CLEAN_B3_RESUME_CURSOR")
        if not resume_same_epoch:
            epoch_loss_sum = 0.0
            epoch_u_loss_sum = 0.0
            epoch_le_loss_sum = 0.0
            epoch_steps = 0
            epoch_attempts_resume = 0
            epoch_skipped_resume = 0
            pending_epoch_row = None
        epoch_attempts = (
            epoch_attempts_resume if resume_same_epoch else 0
        )
        epoch_skipped = epoch_skipped_resume if resume_same_epoch else 0
        grad_scaler_scale_start = (
            float(epoch_grad_scaler_scale_start_resume)
            if resume_same_epoch
            and epoch_grad_scaler_scale_start_resume is not None
            else _grad_scaler_scale(grad_scaler)
        )
        model.train()
        epoch_started = time.time()

        def _commit_training_recovery(
            next_cursor: int, *, force: bool = False
        ) -> None:
            if (
                not force
                and epoch_attempts % PERIODIC_RECOVERY_INTERVAL_STEPS != 0
            ):
                return
            save_clean_b3_checkpoint(
                output_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                grad_scaler=grad_scaler,
                epoch=epoch - 1,
                global_step=global_step,
                best=best,
                early_stop=early_stop,
                manifest_path=manifest_path,
                scaler_paths=checkpoint_scaler_paths,
                config_path=config_path,
                extra=_checkpoint_extra(
                    checkpoint_phase=TRAINING_IN_PROGRESS,
                    resume_epoch=epoch,
                    resume_cursor=next_cursor,
                    sample_sequence_identity=sample_sequence_identity,
                    epoch_loss_sum=epoch_loss_sum,
                    epoch_u_loss_sum=epoch_u_loss_sum,
                    epoch_le_loss_sum=epoch_le_loss_sum,
                    epoch_steps=epoch_steps,
                    epoch_attempts=epoch_attempts,
                    epoch_skipped=epoch_skipped,
                    grad_scaler_scale_start=grad_scaler_scale_start,
                    attempted_steps_total=attempted_steps_total,
                    successful_steps_total=successful_steps_total,
                    skipped_steps_total=skipped_steps_total,
                    pending_epoch_row=None,
                    formal_validation_count=formal_validation_count,
                    sampler_audit=audit,
                    run_mode=run_mode,
                    runtime_reproducibility=runtime_reproducibility,
                    source_pt_launch_identity=source_pt_launch_identity,
                    runtime_totals=_runtime_now(),
                ),
            )

        def _finish_at_max_steps(next_cursor: int) -> bool:
            nonlocal stop_reason
            if not (max_steps > 0 and global_step >= max_steps):
                return False
            _commit_training_recovery(next_cursor, force=True)
            stop_reason = (
                "SMOKE_MAX_STEPS" if args.smoke else "MAX_STEPS"
            )
            status.update(
                {
                    "status": (
                        "SMOKE_COMPLETE"
                        if args.smoke
                        else "INTERRUPTED_MAX_STEPS"
                    ),
                    "checkpoint_phase": TRAINING_IN_PROGRESS,
                    "epoch": epoch,
                    "resume_cursor": next_cursor,
                    "global_step": global_step,
                    "stop_reason": stop_reason,
                    "elapsed_seconds": _runtime_now()[
                        "cumulative_elapsed_seconds"
                    ],
                    "training_gpu_hours": _runtime_now()[
                        "cumulative_gpu_hours"
                    ],
                    "pt_load_count": clean_factory.stats()[
                        "pt_load_count"
                    ],
                    "validation_pt_reads": 0,
                    "test_pt_reads": 0,
                }
            )
            atomic_json(output_dir / "run_status.json", status)
            return True

        for row_index in range(cursor, len(sampled_rows)):
            epoch_attempts += 1
            attempted_steps_total += 1
            row = sampled_rows[row_index]
            sample = factory.get(row, require_kinematics=False).to(device)
            _assert_physical_only_graph(sample.graph)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, amp_enabled):
                output = model(sample.graph)
                predictions, targets = _loss_inputs(output, sample.target)
                result = clean_b3_physical_loss(
                    predictions,
                    targets,
                    u_inverse=u_inverse,
                    le_inverse=le_inverse,
                    config=loss_config,
                )
                loss = result["loss"]
            outputs_finite = all(
                bool(torch.isfinite(value).all())
                for value in output.values()
                if torch.is_tensor(value)
            )
            if not outputs_finite or not bool(torch.isfinite(loss)):
                epoch_skipped += 1
                skipped_steps_total += 1
                global_step += 1
                optimizer.zero_grad(set_to_none=True)
                _lower_grad_scaler(grad_scaler)
                del sample, output, predictions, targets, result, loss
                _commit_training_recovery(row_index + 1)
                if _finish_at_max_steps(row_index + 1):
                    return status
                continue
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            gradients_finite = all(
                parameter.grad is None
                or bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters()
            )
            if not gradients_finite:
                epoch_skipped += 1
                skipped_steps_total += 1
                global_step += 1
                optimizer.zero_grad(set_to_none=True)
                _lower_grad_scaler(grad_scaler)
                del sample, output, predictions, targets, result, loss
                _commit_training_recovery(row_index + 1)
                if _finish_at_max_steps(row_index + 1):
                    return status
                continue
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), protocol.gradient_clip
            )
            if not bool(torch.isfinite(torch.as_tensor(gradient_norm))):
                epoch_skipped += 1
                skipped_steps_total += 1
                global_step += 1
                optimizer.zero_grad(set_to_none=True)
                _lower_grad_scaler(grad_scaler)
                del sample, output, predictions, targets, result, loss
                _commit_training_recovery(row_index + 1)
                if _finish_at_max_steps(row_index + 1):
                    return status
                continue
            scale_before_step = _grad_scaler_scale(grad_scaler)
            grad_scaler.step(optimizer)
            grad_scaler.update()
            if _grad_scaler_scale(grad_scaler) < scale_before_step:
                epoch_skipped += 1
                skipped_steps_total += 1
                global_step += 1
                del sample, output, predictions, targets, result, loss
                _commit_training_recovery(row_index + 1)
                if _finish_at_max_steps(row_index + 1):
                    return status
                continue
            global_step += 1
            epoch_steps += 1
            successful_steps_total += 1
            epoch_loss_sum += float(loss.detach().cpu())
            epoch_u_loss_sum += float(
                result["u_per_graph"].mean().detach().cpu()
            )
            epoch_le_loss_sum += float(
                result["le_per_graph"].mean().detach().cpu()
            )
            del sample, output, predictions, targets, result, loss

            _commit_training_recovery(row_index + 1)
            if _finish_at_max_steps(row_index + 1):
                return status

        if not pending_validation_resume:
            epoch_skip_ratio = epoch_skipped / max(epoch_attempts, 1)
            total_skip_ratio = skipped_steps_total / max(
                attempted_steps_total, 1
            )
            if (
                epoch_attempts <= 0
                or epoch_steps <= 0
                or epoch_skip_ratio >= 0.01
                or total_skip_ratio >= 0.01
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_B3_GRADIENT_STABILITY "
                    f"epoch={epoch}, attempts={epoch_attempts}, "
                    f"successes={epoch_steps}, "
                    f"epoch_ratio={epoch_skip_ratio:.6g}, "
                    f"total_ratio={total_skip_ratio:.6g}"
                )
            # This transition happens exactly once. A PENDING_VALIDATION
            # resume restores the scheduler state after this call and never
            # steps it again for the same epoch.
            scheduler.step()
            last_completed_epoch = epoch
            epoch_row = {
                "epoch": epoch,
                "train_loss": epoch_loss_sum / epoch_steps,
                "train_u_loss": epoch_u_loss_sum / epoch_steps,
                "train_le_loss": epoch_le_loss_sum / epoch_steps,
                "steps": epoch_steps,
                "optimizer_step_attempts": epoch_attempts,
                "skipped_nonfinite_steps_epoch": epoch_skipped,
                "skipped_nonfinite_ratio_epoch": epoch_skip_ratio,
                "optimizer_step_attempts_total": attempted_steps_total,
                "optimizer_successful_steps_total": successful_steps_total,
                "skipped_nonfinite_steps_total": skipped_steps_total,
                "skipped_nonfinite_ratio_total": total_skip_ratio,
                "grad_scaler_scale_start": grad_scaler_scale_start,
                "grad_scaler_scale_end": _grad_scaler_scale(grad_scaler),
                "global_step": global_step,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "seconds": time.time() - epoch_started,
                "sampled_rows": audit["row_count"],
                "unique_groups": audit["unique_group_count"],
                "repeat_rows": audit["repeat_row_count"],
                "locked_test_access_count": 0,
            }
            pending_epoch_row = dict(epoch_row)
            early_stop["optimizer_step_attempts_total"] = (
                attempted_steps_total
            )
            early_stop["optimizer_successful_steps_total"] = (
                successful_steps_total
            )
            early_stop["skipped_nonfinite_steps_total"] = (
                skipped_steps_total
            )
            early_stop["maximum_epoch_skipped_ratio"] = max(
                float(
                    early_stop.get("maximum_epoch_skipped_ratio", 0.0)
                ),
                epoch_skip_ratio,
            )
            # Commit the completed training transition before any validation.
            save_clean_b3_checkpoint(
                output_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                grad_scaler=grad_scaler,
                epoch=epoch,
                global_step=global_step,
                best=best,
                early_stop=early_stop,
                manifest_path=manifest_path,
                scaler_paths=checkpoint_scaler_paths,
                config_path=config_path,
                extra=_checkpoint_extra(
                    checkpoint_phase=PENDING_VALIDATION,
                    resume_epoch=epoch,
                    resume_cursor=len(sampled_rows),
                    sample_sequence_identity=sample_sequence_identity,
                    epoch_loss_sum=epoch_loss_sum,
                    epoch_u_loss_sum=epoch_u_loss_sum,
                    epoch_le_loss_sum=epoch_le_loss_sum,
                    epoch_steps=epoch_steps,
                    epoch_attempts=epoch_attempts,
                    epoch_skipped=epoch_skipped,
                    grad_scaler_scale_start=grad_scaler_scale_start,
                    attempted_steps_total=attempted_steps_total,
                    successful_steps_total=successful_steps_total,
                    skipped_steps_total=skipped_steps_total,
                    pending_epoch_row=epoch_row,
                    formal_validation_count=formal_validation_count,
                    sampler_audit=audit,
                    run_mode=run_mode,
                    runtime_reproducibility=runtime_reproducibility,
                    source_pt_launch_identity=source_pt_launch_identity,
                    runtime_totals=_runtime_now(),
                ),
            )
        else:
            if pending_epoch_row is None:
                raise RuntimeError(
                    "FAIL_CLEAN_B3_PENDING_EPOCH_ROW_MISSING"
                )
            epoch_row = dict(pending_epoch_row)
            epoch_skip_ratio = float(
                epoch_row["skipped_nonfinite_ratio_epoch"]
            )
            total_skip_ratio = float(
                epoch_row["skipped_nonfinite_ratio_total"]
            )
            last_completed_epoch = epoch

        formal = (
            not args.smoke
            and epoch % protocol.full_validation_every_epochs == 0
        )
        validation: dict[str, Any] | None = None
        if formal:
            validation = _validate_full(
                model=model,
                factory=factory,
                rows=validation_rows,
                device=device,
                amp=amp_enabled,
                u_inverse=u_inverse,
                le_inverse=le_inverse,
                loss_config=loss_config,
            )
            if (
                validation.get("finite") is not True
                or int(validation.get("invalid_nan_inf_count", -1)) != 0
                or not np.isfinite(float(validation["loss"]))
            ):
                raise RuntimeError("FAIL_CLEAN_B3_UNSAFE_FORMAL_VALIDATION")
            formal_validation_count += 1
            validation_row = {
                "epoch": epoch,
                **validation,
                "best_updated": False,
            }
            previous_best = best.get("formal_validation_loss")
            improved = previous_best is None or (
                float(validation["loss"])
                < float(previous_best) - protocol.min_delta
            )
            if improved:
                best = {
                    "formal_validation_loss": float(validation["loss"]),
                    "epoch": epoch,
                    "checkpoint": str(output_dir / "best_validation.pt"),
                }
                early_stop["bad_formal_validations"] = 0
                validation_row["best_updated"] = True
            else:
                early_stop["bad_formal_validations"] = (
                    int(early_stop["bad_formal_validations"]) + 1
                )
            validation_history.append(validation_row)
            early_stop["committed_validation_history"] = [
                dict(row) for row in validation_history
            ]
        early_stop["committed_epoch_row"] = dict(epoch_row)
        transaction = dict(early_stop.get("checkpoint_transaction", {}))
        transaction["last_commit_epoch"] = epoch
        transaction["best_promotion_required"] = bool(formal and improved)
        early_stop["checkpoint_transaction"] = transaction

        def _commit_last() -> Mapping[str, Any]:
            return save_clean_b3_checkpoint(
                output_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                grad_scaler=grad_scaler,
                epoch=epoch,
                global_step=global_step,
                best=best,
                early_stop=early_stop,
                manifest_path=manifest_path,
                scaler_paths=checkpoint_scaler_paths,
                config_path=config_path,
                extra=_checkpoint_extra(
                    checkpoint_phase=EPOCH_COMMITTED,
                    resume_epoch=epoch + 1,
                    resume_cursor=0,
                    sample_sequence_identity=sample_sequence_identity,
                    epoch_loss_sum=0.0,
                    epoch_u_loss_sum=0.0,
                    epoch_le_loss_sum=0.0,
                    epoch_steps=0,
                    epoch_attempts=0,
                    epoch_skipped=0,
                    grad_scaler_scale_start=_grad_scaler_scale(
                        grad_scaler
                    ),
                    attempted_steps_total=attempted_steps_total,
                    successful_steps_total=successful_steps_total,
                    skipped_steps_total=skipped_steps_total,
                    pending_epoch_row=None,
                    formal_validation_count=formal_validation_count,
                    sampler_audit=audit,
                    run_mode=run_mode,
                    runtime_reproducibility=runtime_reproducibility,
                    source_pt_launch_identity=source_pt_launch_identity,
                    runtime_totals=_runtime_now(),
                ),
            )

        transaction_result = commit_last_then_promote_best(
            save_last=_commit_last,
            last_path=output_dir / "last.pt",
            best_path=output_dir / "best_validation.pt",
            improved=bool(formal and improved),
        )
        transaction["last_commit_sha256"] = transaction_result["last_sha256"]
        transaction["best_promoted"] = bool(formal and improved)
        early_stop["checkpoint_transaction"] = transaction
        candidate_receipt = None
        if formal:
            if validation is None:
                raise RuntimeError(
                    "FAIL_CLEAN_B3_FORMAL_CANDIDATE_VALIDATION_MISSING"
                )
            candidate_receipt = retain_formal_candidate(
                output_dir=output_dir,
                branch="b3",
                epoch=epoch,
                last_path=output_dir / "last.pt",
                validation=validation,
                selection_metric_name=(
                    "graph_balanced_total_U_LE_loss"
                ),
                selection_metric_value=float(validation["loss"]),
                component_health=validation[
                    "prediction_component_health"
                ],
                required_components=(
                    "U1",
                    "U2",
                    "U3",
                    "LE11",
                    "LE22",
                    "LE33",
                    "LE12",
                    "LE13",
                    "LE23",
                ),
            )
        checkpoint_phase = EPOCH_COMMITTED
        resume_cursor = 0
        epoch_attempts_resume = 0
        epoch_skipped_resume = 0
        epoch_grad_scaler_scale_start_resume = None
        pending_epoch_row = None
        training_history = [
            row
            for row in training_history
            if int(row.get("epoch", -1)) < epoch
        ]
        training_history.append(epoch_row)
        atomic_csv(history_path, training_history)
        atomic_csv(validation_history_path, validation_history)
        status.update(
            {
                "status": "RUNNING",
                "epoch": epoch,
                "global_step": global_step,
                "best": best,
                "early_stop": early_stop,
                "formal_validation_count": formal_validation_count,
                "last_validation": validation,
                "last_formal_candidate": candidate_receipt,
                "elapsed_seconds": _runtime_now()[
                    "cumulative_elapsed_seconds"
                ],
                "training_gpu_hours": _runtime_now()[
                    "cumulative_gpu_hours"
                ],
                "pt_load_count": clean_factory.stats()["pt_load_count"],
                "locked_test_access_count": 0,
            }
        )
        atomic_json(output_dir / "run_status.json", status)
        safe_stop = formal_safe_stop_request(output_dir)
        if safe_stop is not None:
            atomic_json(
                output_dir / "formal_safe_stop_receipt.json",
                {
                    "verdict": "SAFE_STOPPED_AFTER_EPOCH_COMMIT",
                    "branch": "b3",
                    "epoch": epoch,
                    "last_checkpoint": str(
                        (output_dir / "last.pt").resolve()
                    ),
                    "last_checkpoint_committed": True,
                    "request": safe_stop,
                    "locked_test_access_count": 0,
                },
            )
            raise RuntimeError(
                "SAFE_STOP_V60_B3_AFTER_COMMITTED_EPOCH_LOW_DISK"
            )
        if (
            epoch >= protocol.minimum_epochs
            and int(early_stop["bad_formal_validations"])
            >= protocol.patience_full_validations
        ):
            stop_reason = "EARLY_STOP"
            break

    status.update(
        {
            "status": "COMPLETED",
            "end_time": utc_now(),
            "last_completed_epoch": last_completed_epoch,
            "global_step": global_step,
            "best": best,
            "early_stop": early_stop,
            "formal_validation_count": formal_validation_count,
            "optimizer_step_attempts": attempted_steps_total,
            "optimizer_successful_steps": successful_steps_total,
            "skipped_nonfinite_steps": skipped_steps_total,
            "skipped_nonfinite_step_ratio": (
                skipped_steps_total / attempted_steps_total
                if attempted_steps_total
                else 0.0
            ),
            "maximum_epoch_skipped_nonfinite_step_ratio": float(
                early_stop.get("maximum_epoch_skipped_ratio", 0.0)
            ),
            "gradient_stability_gate": (
                attempted_steps_total > 0
                and successful_steps_total > 0
                and skipped_steps_total / attempted_steps_total < 0.01
                and float(
                    early_stop.get("maximum_epoch_skipped_ratio", 1.0)
                )
                < 0.01
            ),
            "formal_candidate_manifest": str(
                (
                    output_dir
                    / "formal_candidates"
                    / "formal_candidate_manifest.json"
                ).resolve()
            ),
            "stop_reason": stop_reason,
            "elapsed_seconds": _runtime_now()["cumulative_elapsed_seconds"],
            "training_gpu_hours": _runtime_now()["cumulative_gpu_hours"],
            "sample_cache_size": 0,
            "validation_distribution": "natural",
            "validation_pt_reads": (
                len(validation_rows) * formal_validation_count
            ),
            "test_pt_reads": 0,
            "locked_test_access_count": 0,
            "verdict": "PASS_CLEAN_B3_TRAINING_COMPLETE",
        }
    )
    atomic_json(output_dir / "run_status.json", status)
    return status


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--scaler_manifest", type=Path, default=DEFAULT_SCALER_MANIFEST
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--resume", default="")
    parser.add_argument("--sequence_identity_manifest", type=Path)
    parser.add_argument("--sequence_branch_config", type=Path)
    parser.add_argument("--smoke", type=int, choices=(0, 1), default=0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--dry_run", type=int, choices=(0, 1), default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parsed = parser.parse_args(argv)
    parsed.smoke = bool(parsed.smoke)
    parsed.dry_run = bool(parsed.dry_run)
    if parsed.max_steps < 0:
        parser.error("--max_steps must be nonnegative")
    deny_protected_command(sys.argv if argv is None else tuple(argv))
    for value in (
        parsed.plan,
        parsed.manifest,
        parsed.scaler_manifest,
        parsed.output_dir,
        parsed.sequence_identity_manifest,
        parsed.sequence_branch_config,
    ):
        if value is not None:
            deny_protected_path(value)
    if parsed.resume and str(parsed.resume).lower() != "auto":
        deny_protected_path(parsed.resume)
    return parsed


def main() -> None:
    result = run(parse_args())
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
