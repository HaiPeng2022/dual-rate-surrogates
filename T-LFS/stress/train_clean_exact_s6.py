"""Train CLEAN_EXACT_S6_V1 under the frozen V60 protocol.

This runner never changes protocol hyperparameters from the command line.
``--dry_contract`` reads metadata only; it does not open PT targets or
initialize CUDA.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

# Install the consumed-test audit hook before importing numerical or model
# libraries.  This keeps every later Python-level open in the formal runner
# behind the same permanent history-protection contract.
THIS_DIR = Path(__file__).resolve().parent
V60_ROOT = THIS_DIR.parent
GOVERNANCE_DIR = V60_ROOT / "00_governance"
if str(GOVERNANCE_DIR) not in sys.path:
    sys.path.insert(0, str(GOVERNANCE_DIR))
from locked_test_guard import (  # noqa: E402
    assert_zero_locked_test_access,
    deny_protected_command,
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
assert_zero_locked_test_access(0)

import numpy as np
import pandas as pd
import torch
from formal_candidate_protocol import retain_formal_candidate  # noqa: E402
from validation_component_health import (  # noqa: E402
    StreamingComponentHealth,
)


DATA_CONTRACT_DIR = V60_ROOT / "01_data_contract"
for directory in (THIS_DIR, DATA_CONTRACT_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from clean_exact_s6_model import (  # noqa: E402
    CleanExactS6Config,
    create_clean_exact_s6,
)
from clean_physical_factory import CleanPhysicalGraphFactory  # noqa: E402
from clean_s6_checkpoint import (  # noqa: E402
    load_clean_s6_checkpoint,
    save_clean_s6_checkpoint,
    sha256_file,
)
from clean_s6_loss import CleanS6GraphLoss  # noqa: E402
from clean_s6_sampler import (  # noqa: E402
    CleanS6EpochSampler,
    CleanS6TrainingProtocol,
    load_frozen_s6_protocol,
    natural_validation_rows,
    validate_development_manifest,
)
from clean_v21_factory import CleanV21Factory  # noqa: E402


DEFAULT_PLAN = V60_ROOT / "00_governance/frozen_retraining_plan.json"
FORBIDDEN_PATH_TOKENS = (
    "locked_test",
    "final_test_consumed",
    "test_final_metrics",
    "test_per_group",
    "official_test",
)


def _guard_development_path(path: Path) -> Path:
    normalized = str(path).replace("\\", "/").lower()
    if any(token in normalized for token in FORBIDDEN_PATH_TOKENS):
        raise PermissionError("ACCESS_DENIED_LOCKED_TEST_PERMANENTLY_CONSUMED")
    return path


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    fields = sorted({key for row in rows for key in row})
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_sequence_binding(
    args: argparse.Namespace, *, formal: bool
) -> dict[str, Any] | None:
    if not formal:
        return None
    if (
        args.sequence_identity_manifest is None
        or args.sequence_branch_config is None
    ):
        raise RuntimeError("FAIL_CLEAN_S6_FORMAL_SEQUENCE_IDENTITY_REQUIRED")
    identity_path = _guard_development_path(args.sequence_identity_manifest)
    branch_path = _guard_development_path(args.sequence_branch_config)
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    branch = json.loads(branch_path.read_text(encoding="utf-8"))
    identity_sha256 = sha256_file(identity_path).upper()
    if str(branch.get("branch", "")).lower() != "s6":
        raise RuntimeError("FAIL_CLEAN_S6_SEQUENCE_BRANCH")
    if (
        str(branch.get("sequence_identity_sha256", "")).upper()
        != identity_sha256
    ):
        raise RuntimeError("FAIL_CLEAN_S6_SEQUENCE_IDENTITY_HASH")
    if int(identity.get("locked_test_access_count", -1)) != 0 or int(
        branch.get("locked_test_access_count", -1)
    ) != 0:
        raise RuntimeError("FAIL_CLEAN_S6_SEQUENCE_LOCKED_TEST_ACCESS")
    return {
        "sequence_identity_manifest": str(identity_path.resolve()),
        "sequence_identity_sha256": identity_sha256,
        "sequence_branch_config": str(branch_path.resolve()),
        "sequence_branch_config_sha256": sha256_file(branch_path).upper(),
    }


def read_history(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def reconcile_committed_history(
    path: Path,
    *,
    committed_epoch: int,
    committed_row: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Materialize history from the authoritative checkpoint phase."""

    existing = read_history(path)
    history = [
        row
        for row in existing
        if int(row.get("epoch", -1)) < int(committed_epoch)
    ]
    if committed_epoch > 0:
        if committed_row is None:
            matching = [
                row
                for row in existing
                if int(row.get("epoch", -1)) == int(committed_epoch)
            ]
            if len(matching) != 1:
                raise RuntimeError(
                    "FAIL_CLEAN_S6_RESUME_HISTORY_NOT_RECONSTRUCTIBLE"
                )
            committed_row = matching[0]
        if int(committed_row.get("epoch", -1)) != int(committed_epoch):
            raise RuntimeError(
                "FAIL_CLEAN_S6_COMMITTED_HISTORY_EPOCH_MISMATCH"
            )
        history.append(dict(committed_row))
    atomic_csv(path, history)
    return history


def grad_scaler_scale(grad_scaler: Any) -> float:
    try:
        value = float(grad_scaler.get_scale())
    except Exception as error:
        raise RuntimeError(
            "FAIL_CLEAN_S6_GRADSCALER_SCALE_READ"
        ) from error
    if not np.isfinite(value) or value <= 0.0:
        raise RuntimeError("FAIL_CLEAN_S6_GRADSCALER_SCALE_INVALID")
    return value


def lower_grad_scaler(grad_scaler: Any) -> None:
    current = grad_scaler_scale(grad_scaler)
    try:
        grad_scaler.update(new_scale=max(current / 2.0, 1.0))
    except TypeError as error:
        raise RuntimeError(
            "FAIL_CLEAN_S6_GRADSCALER_EXPLICIT_UPDATE_UNSUPPORTED"
        ) from error


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _manifest_from_plan(plan_path: Path) -> Path:
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    return _guard_development_path(Path(payload["data"]["manifest"]))


def dry_contract(
    plan_path: Path,
    manifest_path: Optional[Path] = None,
    *,
    strict_formal_counts: bool = True,
) -> Mapping[str, Any]:
    protocol = load_frozen_s6_protocol(plan_path)
    manifest = _guard_development_path(
        manifest_path or _manifest_from_plan(plan_path)
    )
    rows = validate_development_manifest(
        pd.read_csv(manifest, low_memory=False),
        strict_formal_counts=strict_formal_counts,
    )
    train = rows[rows["split"].eq("train")].copy()
    sampler = CleanS6EpochSampler(train, protocol)
    sampled, audit = sampler.sample_epoch(1)
    validation = natural_validation_rows(rows)
    return {
        "verdict": "PASS_CLEAN_EXACT_S6_DRY_CONTRACT",
        "protocol": protocol.to_dict(),
        "manifest": str(manifest.resolve()),
        "manifest_sha256": sha256_file(manifest),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "sample_epoch_audit": dict(audit),
        "sampled_paths_opened": 0,
        "validation_pt_rows_opened": 0,
        "test_pt_rows_opened": 0,
        "locked_test_access_count": 0,
        "cuda_initialized": bool(torch.cuda.is_initialized()),
    }


def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _mises(s6: torch.Tensor) -> torch.Tensor:
    a, b, c, d, e, f = (s6[:, index] for index in range(6))
    return torch.sqrt(
        torch.clamp(
            0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2)
            + 3.0 * (d**2 + e**2 + f**2),
            min=0.0,
        )
    )


@torch.inference_mode()
def full_natural_validation(
    model,
    bridge: CleanV21Factory,
    criterion: CleanS6GraphLoss,
    rows: pd.DataFrame,
    device: torch.device,
    amp_enabled: bool,
) -> Mapping[str, Any]:
    model.eval()
    graph_losses = []
    squared_sum = torch.zeros(6, dtype=torch.float64)
    count = 0
    mises_squared = 0.0
    mises_count = 0
    prediction_health = StreamingComponentHealth(
        ("S11", "S22", "S33", "S12", "S13", "S23")
    )
    for _, row in rows.iterrows():
        sample = bridge.get(row.to_dict()).to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled and device.type == "cuda",
        ):
            pred_norm = model.forward_graph(sample.graph)
        pred_physical = model.denormalize(pred_norm.float())
        prediction_health.update(pred_norm)
        truth = sample.physical["S"].float()
        graph_index = torch.zeros(
            truth.shape[0], dtype=torch.long, device=device
        )
        result = criterion(pred_physical, truth, graph_index)
        graph_losses.append(float(result.loss.detach().cpu()))
        error = (pred_physical - truth).double()
        squared_sum += error.square().sum(dim=0).cpu()
        count += int(truth.shape[0])
        mises_error = _mises(pred_physical) - _mises(truth)
        mises_squared += float(mises_error.double().square().sum().cpu())
        mises_count += int(mises_error.numel())
        del sample, pred_norm, pred_physical, truth, result
    component_rmse = torch.sqrt(squared_sum / max(count, 1))
    prediction_component_health = prediction_health.report()
    if not all(
        row["finite"] is True and row["noncollapsed"] is True
        for row in prediction_component_health.values()
    ):
        raise RuntimeError(
            "FAIL_CLEAN_S6_FORMAL_VALIDATION_COMPONENT_COLLAPSE"
        )
    return {
        "scope": "FULL_NATURAL_VALIDATION_ONLY",
        "row_count": int(len(rows)),
        "graph_balanced_loss": float(np.mean(graph_losses)),
        "component_physical_rmse": {
            name: float(component_rmse[index])
            for index, name in enumerate(
                ("S11", "S22", "S33", "S12", "S13", "S23")
            )
        },
        "derived_mises_rmse": float(
            np.sqrt(mises_squared / max(mises_count, 1))
        ),
        "free_mises_loss": False,
        "finite": bool(
            np.isfinite(graph_losses).all()
            and torch.isfinite(component_rmse).all()
        ),
        "invalid_nan_inf_count": 0,
        "prediction_component_health": prediction_component_health,
        "all_prediction_components_noncollapsed": True,
    }


def _checkpoint_config(
    protocol: CleanS6TrainingProtocol,
    model_config: CleanExactS6Config,
    *,
    run_mode: str,
    max_steps: int,
) -> Mapping[str, Any]:
    return {
        "protocol": protocol.to_dict(),
        "model": asdict(model_config),
        "run_mode": run_mode,
        "max_steps": int(max_steps),
        "only_output": "S6_norm",
        "mises": "derived_validation_only",
    }


def train(args: argparse.Namespace) -> Mapping[str, Any]:
    plan_path = Path(args.plan)
    protocol = load_frozen_s6_protocol(plan_path)
    manifest_path = _guard_development_path(
        Path(args.manifest) if args.manifest else _manifest_from_plan(plan_path)
    )
    rows = validate_development_manifest(
        pd.read_csv(manifest_path, low_memory=False),
        strict_formal_counts=True,
    )
    train_rows = rows[rows["split"].eq("train")].copy()
    val_rows = natural_validation_rows(rows)
    sampler = CleanS6EpochSampler(train_rows, protocol)
    run_mode = "smoke" if args.smoke else "formal"
    if run_mode == "smoke" and int(args.max_steps) <= 0:
        raise ValueError("smoke mode requires a positive max_steps")
    if run_mode == "formal" and int(args.max_steps) != 0:
        raise ValueError("max_steps is smoke-only and cannot truncate formal training")
    if run_mode == "formal" and str(args.device).lower() != "cuda":
        raise RuntimeError("formal CLEAN_EXACT_S6_V1 training requires CUDA")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    runtime_reproducibility = configure_runtime_reproducibility(
        torch, protocol.seed
    )
    source_pt_launch_identity = source_pt_launch_identity_from_environment(
        required=run_mode == "formal"
    )
    clean_factory = CleanPhysicalGraphFactory.from_paths(
        require_pt_metadata=True
    )
    if clean_factory.sample_cache_size != 0:
        raise RuntimeError("FAIL_CLEAN_S6_SAMPLE_CACHE_NONZERO")
    bridge = CleanV21Factory(clean_factory)
    model_config = CleanExactS6Config(
        hidden_dim=protocol.hidden_dim,
        processor_blocks=protocol.processor_blocks,
        mat_embedding_dim=protocol.mat_embedding_dim,
        node_type_embedding_dim=protocol.node_type_embedding_dim,
    )
    model = create_clean_exact_s6(
        seed=protocol.seed,
        s_mean=clean_factory.clean.s.mean_,
        s_scale=clean_factory.clean.s.scale_,
        config=model_config,
    ).to(device)
    parameter_report = model.parameter_report()
    if (
        int(parameter_report["trainable_parameters"])
        != protocol.parameter_count_expected
    ):
        raise RuntimeError(
            "FAIL_CLEAN_S6_PROTOCOL_DRIFT_PARAMETER_COUNT: "
            f"observed={parameter_report['trainable_parameters']!r}, "
            f"expected={protocol.parameter_count_expected!r}"
        )
    criterion = CleanS6GraphLoss(clean_factory.clean.s.scale_).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=protocol.learning_rate,
        weight_decay=protocol.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=protocol.max_epochs
    )
    amp_enabled = protocol.amp and device.type == "cuda"
    grad_scaler = _grad_scaler(amp_enabled)
    sequence_binding = load_sequence_binding(
        args, formal=run_mode == "formal"
    )
    config = _checkpoint_config(
        protocol, model_config, run_mode=run_mode, max_steps=args.max_steps
    )
    config["formal_sequence_binding"] = sequence_binding
    config["resume_protocol"] = {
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
        "runtime_reproducibility_policy": runtime_reproducibility["policy"],
        "cuda_bitwise_trajectory_claimed": False,
    }
    manifest_hashes = {
        "clean_dev_manifest": sha256_file(manifest_path),
        "frozen_retraining_plan": sha256_file(plan_path),
    }
    if sequence_binding is not None:
        manifest_hashes.update(
            {
                "sequence_identity_manifest": sequence_binding[
                    "sequence_identity_sha256"
                ],
                "sequence_branch_config": sequence_binding[
                    "sequence_branch_config_sha256"
                ],
            }
        )
    scaler_hashes = dict(clean_factory.clean.sha256)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    history_path = output / "training_history.csv"
    history: list[Mapping[str, Any]] = []
    start_epoch = 1
    global_step = 0
    best_state: Dict[str, Any] = {
        "metric": None,
        "epoch": None,
        "checkpoint": None,
    }
    early_stop: Dict[str, Any] = {
        "bad_full_validations": 0,
        "patience": protocol.early_stopping_patience_full_validations,
        "checkpoint_transaction": {
            "commit_source": "last.pt",
            "best_is_promoted_from_last": True,
            "resume_recovery_count": 0,
        },
        "optimizer_step_attempts_total": 0,
        "optimizer_successful_steps_total": 0,
        "skipped_nonfinite_steps_total": 0,
        "committed_full_validations": [],
        "recovery": {
            "checkpoint_phase": EPOCH_COMMITTED,
            "resume_epoch": 1,
            "resume_cursor": 0,
        },
    }
    checkpoint_phase = EPOCH_COMMITTED
    resume_cursor = 0
    resume_sequence_identity: dict[str, Any] = {}
    partial_loss_sum = 0.0
    partial_loss_count = 0
    epoch_attempts_resume = 0
    epoch_skipped_resume = 0
    successful_steps_resume = 0
    scaler_scale_start_resume: float | None = None
    pending_epoch_row: dict[str, Any] | None = None
    prior_elapsed_seconds = 0.0
    prior_gpu_hours = 0.0
    if args.resume:
        resumed = load_clean_s6_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_scaler=grad_scaler,
            expected_config=config,
            expected_manifest_hashes=manifest_hashes,
            expected_scaler_hashes=scaler_hashes,
            map_location=device,
        )
        global_step = int(resumed["global_step"])
        best_state = dict(resumed["best_state"])
        early_stop = dict(resumed["early_stop_state"])
        recovery_state = dict(early_stop.get("recovery") or {})
        checkpoint_phase = validate_checkpoint_phase(
            recovery_state.get("checkpoint_phase", EPOCH_COMMITTED)
        )
        start_epoch = int(
            recovery_state.get(
                "resume_epoch", int(resumed["epoch"]) + 1
            )
        )
        resume_cursor = int(recovery_state.get("resume_cursor", 0))
        resume_sequence_identity = dict(
            recovery_state.get("sample_sequence_identity") or {}
        )
        partial_loss_sum = float(
            recovery_state.get("partial_loss_sum", 0.0)
        )
        partial_loss_count = int(
            recovery_state.get("partial_loss_count", 0)
        )
        epoch_attempts_resume = int(
            recovery_state.get("epoch_attempts", 0)
        )
        epoch_skipped_resume = int(
            recovery_state.get("epoch_skipped", 0)
        )
        successful_steps_resume = int(
            recovery_state.get("epoch_successful_steps", 0)
        )
        scaler_scale_start_resume = float(
            recovery_state.get(
                "grad_scaler_scale_start",
                grad_scaler_scale(grad_scaler),
            )
        )
        pending_value = recovery_state.get("pending_epoch_row")
        pending_epoch_row = (
            dict(pending_value)
            if isinstance(pending_value, Mapping)
            else None
        )
        stored_runtime_totals = dict(
            recovery_state.get("runtime_totals") or {}
        )
        prior_elapsed_seconds = float(
            stored_runtime_totals.get("cumulative_elapsed_seconds", 0.0)
        )
        prior_gpu_hours = float(
            stored_runtime_totals.get("cumulative_gpu_hours", 0.0)
        )
        stored_runtime = recovery_state.get("runtime_reproducibility")
        if (
            not isinstance(stored_runtime, Mapping)
            or dict(stored_runtime) != runtime_reproducibility
        ):
            raise RuntimeError("FAIL_CLEAN_S6_RUNTIME_CONTRACT_DRIFT")
        stored_source = recovery_state.get("source_pt_launch_identity")
        if (
            run_mode == "formal"
            and (
                not isinstance(stored_source, Mapping)
                or str(
                    stored_source.get("inventory_summary_sha256", "")
                ).upper()
                != str(
                    source_pt_launch_identity.get(
                        "inventory_summary_sha256", ""
                    )
                ).upper()
                or dict(
                    stored_source.get(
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
            raise RuntimeError("FAIL_CLEAN_S6_SOURCE_PT_INVENTORY_DRIFT")
        committed_epoch = committed_history_epoch_for_phase(
            checkpoint_phase=checkpoint_phase,
            checkpoint_epoch=int(resumed["epoch"]),
        )
        committed_row_candidate = early_stop.get("committed_epoch_row")
        committed_row = (
            committed_row_candidate
            if isinstance(committed_row_candidate, Mapping)
            and int(committed_row_candidate.get("epoch", -1))
            == committed_epoch
            else None
        )
        history = reconcile_committed_history(
            history_path,
            committed_epoch=committed_epoch,
            committed_row=committed_row,
        )
        if Path(args.resume).resolve() == (output / "last.pt").resolve():
            recovery = recover_pending_best_promotion(
                last_path=output / "last.pt",
                best_path=output / "best_validation.pt",
                committed_epoch=committed_epoch,
                best_epoch=best_state.get("epoch"),
            )
            transaction = dict(
                early_stop.get("checkpoint_transaction", {})
            )
            transaction["last_resume_recovery"] = recovery
            if recovery.get("recovered") is True:
                transaction["resume_recovery_count"] = (
                    int(transaction.get("resume_recovery_count", 0)) + 1
                )
            early_stop["checkpoint_transaction"] = transaction
            committed_validations = [
                dict(row)
                for row in early_stop.get(
                    "committed_full_validations", []
                )
            ]
            if (
                checkpoint_phase == EPOCH_COMMITTED
                and committed_validations
                and int(committed_validations[-1].get("epoch", -1))
                == int(resumed["epoch"])
            ):
                restored_validation = committed_validations[-1]
                retain_formal_candidate(
                    output_dir=output,
                    branch="s6",
                    epoch=int(resumed["epoch"]),
                    last_path=output / "last.pt",
                    validation=restored_validation,
                    selection_metric_name="graph_balanced_S6_loss",
                    selection_metric_value=float(
                        restored_validation["graph_balanced_loss"]
                    ),
                    component_health=restored_validation[
                        "prediction_component_health"
                    ],
                    required_components=(
                        "S11",
                        "S22",
                        "S33",
                        "S12",
                        "S13",
                        "S23",
                    ),
                )

    max_steps = int(args.max_steps)
    skipped_steps = int(early_stop.get("skipped_nonfinite_steps_total", 0))
    attempted_steps = int(early_stop.get("optimizer_step_attempts_total", 0))
    successful_steps_total = int(
        early_stop.get("optimizer_successful_steps_total", 0)
    )
    started = time.time()
    segment_started = time.perf_counter()

    def _runtime_now() -> dict[str, float]:
        return cumulative_runtime(
            prior_elapsed_seconds=prior_elapsed_seconds,
            prior_gpu_hours=prior_gpu_hours,
            segment_started_monotonic=segment_started,
            device_type=device.type,
        )
    stopped_by_max_steps = False
    for epoch in range(start_epoch, protocol.max_epochs + 1):
        model.train()
        sampled, sample_audit = sampler.sample_epoch(epoch)
        sampled_records = sampled.to_dict(orient="records")
        observed_sequence = ordered_sample_sequence_identity(
            sampled_records
        )
        resume_same_epoch = (
            epoch == start_epoch
            and checkpoint_phase
            in {TRAINING_IN_PROGRESS, PENDING_VALIDATION}
        )
        if resume_same_epoch:
            if not resume_sequence_identity:
                raise RuntimeError(
                    "FAIL_CLEAN_S6_RESUME_SAMPLE_SEQUENCE_MISSING"
                )
            assert_sample_sequence_identity(
                sampled_records, resume_sequence_identity
            )
        else:
            resume_sequence_identity = observed_sequence
        pending_validation_resume = (
            epoch == start_epoch
            and checkpoint_phase == PENDING_VALIDATION
        )
        cursor = (
            len(sampled_records)
            if pending_validation_resume
            else (resume_cursor if resume_same_epoch else 0)
        )
        if cursor < 0 or cursor > len(sampled_records):
            raise RuntimeError("FAIL_CLEAN_S6_RESUME_CURSOR")
        if not resume_same_epoch:
            partial_loss_sum = 0.0
            partial_loss_count = 0
            epoch_attempts_resume = 0
            epoch_skipped_resume = 0
            successful_steps_resume = 0
            pending_epoch_row = None
        successful_steps = (
            successful_steps_resume if resume_same_epoch else 0
        )
        epoch_attempts = (
            epoch_attempts_resume if resume_same_epoch else 0
        )
        epoch_skipped = (
            epoch_skipped_resume if resume_same_epoch else 0
        )
        scaler_scale_start = (
            float(scaler_scale_start_resume)
            if resume_same_epoch and scaler_scale_start_resume is not None
            else grad_scaler_scale(grad_scaler)
        )

        def _save_recovery(
            *,
            phase: str,
            next_cursor: int,
            pending_row: Mapping[str, Any] | None,
            checkpoint_epoch: int,
            force: bool = False,
        ) -> None:
            if (
                phase == TRAINING_IN_PROGRESS
                and not force
                and epoch_attempts % PERIODIC_RECOVERY_INTERVAL_STEPS != 0
            ):
                return
            early_stop["skipped_nonfinite_steps_total"] = skipped_steps
            early_stop["optimizer_step_attempts_total"] = attempted_steps
            early_stop["optimizer_successful_steps_total"] = (
                successful_steps_total
            )
            early_stop["recovery"] = {
                "checkpoint_phase": validate_checkpoint_phase(phase),
                "resume_epoch": (
                    epoch + 1 if phase == EPOCH_COMMITTED else epoch
                ),
                "resume_cursor": int(next_cursor),
                "sample_sequence_identity": dict(
                    resume_sequence_identity
                ),
                "partial_loss_sum": float(partial_loss_sum),
                "partial_loss_count": int(partial_loss_count),
                "epoch_attempts": int(epoch_attempts),
                "epoch_skipped": int(epoch_skipped),
                "epoch_successful_steps": int(successful_steps),
                "grad_scaler_scale_start": float(scaler_scale_start),
                "pending_epoch_row": (
                    dict(pending_row)
                    if pending_row is not None
                    else None
                ),
                "runtime_reproducibility": dict(
                    runtime_reproducibility
                ),
                "runtime_totals": _runtime_now(),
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
            save_clean_s6_checkpoint(
                output / "last.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                grad_scaler=grad_scaler,
                epoch=checkpoint_epoch,
                global_step=global_step,
                best_state=best_state,
                early_stop_state=early_stop,
                config=config,
                manifest_hashes=manifest_hashes,
                scaler_hashes=scaler_hashes,
            )

        for row_index in range(cursor, len(sampled_records)):
            epoch_attempts += 1
            attempted_steps += 1
            row = sampled_records[row_index]
            sample = bridge.get(row).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                prediction_norm = model.forward_graph(sample.graph)
                prediction_physical = model.denormalize(prediction_norm.float())
                graph_index = torch.zeros(
                    prediction_physical.shape[0],
                    dtype=torch.long,
                    device=device,
                )
                result = criterion(
                    prediction_physical,
                    sample.physical["S"].float(),
                    graph_index,
                )
            output_and_loss_finite = bool(
                torch.isfinite(prediction_norm).all()
                and torch.isfinite(prediction_physical).all()
                and torch.isfinite(result.loss)
            )
            if not output_and_loss_finite:
                skipped_steps += 1
                epoch_skipped += 1
                global_step += 1
                optimizer.zero_grad(set_to_none=True)
                lower_grad_scaler(grad_scaler)
                del sample, prediction_norm, prediction_physical, result
                _save_recovery(
                    phase=TRAINING_IN_PROGRESS,
                    next_cursor=row_index + 1,
                    pending_row=None,
                    checkpoint_epoch=epoch - 1,
                )
                if max_steps > 0 and global_step >= max_steps:
                    _save_recovery(
                        phase=TRAINING_IN_PROGRESS,
                        next_cursor=row_index + 1,
                        pending_row=None,
                        checkpoint_epoch=epoch - 1,
                        force=True,
                    )
                    stopped_by_max_steps = True
                    break
                continue
            grad_scaler.scale(result.loss).backward()
            grad_scaler.unscale_(optimizer)
            gradients_finite = all(
                parameter.grad is None
                or bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters()
            )
            if gradients_finite:
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), protocol.gradient_clip
                )
                gradients_finite = bool(
                    torch.isfinite(torch.as_tensor(gradient_norm))
                )
            if gradients_finite:
                scale_before_step = grad_scaler_scale(grad_scaler)
                grad_scaler.step(optimizer)
                grad_scaler.update()
                if grad_scaler_scale(grad_scaler) < scale_before_step:
                    skipped_steps += 1
                    epoch_skipped += 1
                else:
                    successful_steps += 1
                    successful_steps_total += 1
                    partial_loss_sum += float(result.loss.detach().cpu())
                    partial_loss_count += 1
            else:
                skipped_steps += 1
                epoch_skipped += 1
                optimizer.zero_grad(set_to_none=True)
                lower_grad_scaler(grad_scaler)
            global_step += 1
            del sample, prediction_norm, prediction_physical, result
            _save_recovery(
                phase=TRAINING_IN_PROGRESS,
                next_cursor=row_index + 1,
                pending_row=None,
                checkpoint_epoch=epoch - 1,
            )
            if max_steps > 0 and global_step >= max_steps:
                _save_recovery(
                    phase=TRAINING_IN_PROGRESS,
                    next_cursor=row_index + 1,
                    pending_row=None,
                    checkpoint_epoch=epoch - 1,
                    force=True,
                )
                stopped_by_max_steps = True
                break
        if stopped_by_max_steps:
            break
        if not pending_validation_resume:
            if (
                epoch_attempts <= 0
                or successful_steps <= 0
                or partial_loss_count <= 0
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_S6_NO_SUCCESSFUL_STEP_IN_EPOCH"
                )
            epoch_skip_ratio = epoch_skipped / epoch_attempts
            total_skip_ratio = skipped_steps / attempted_steps
            if epoch_skip_ratio >= 0.01 or total_skip_ratio >= 0.01:
                raise RuntimeError(
                    "FAIL_CLEAN_S6_GRADIENT_STABILITY "
                    f"epoch_ratio={epoch_skip_ratio:.6g} "
                    f"total_ratio={total_skip_ratio:.6g}"
                )
            scheduler.step()
            epoch_row = {
                "epoch": epoch,
                "global_step": global_step,
                "train_graph_balanced_loss": (
                    partial_loss_sum / partial_loss_count
                ),
                "optimizer_successful_steps": successful_steps,
                "optimizer_step_attempts": epoch_attempts,
                "skipped_nonfinite_steps_epoch": epoch_skipped,
                "skipped_nonfinite_ratio_epoch": epoch_skip_ratio,
                "skipped_nonfinite_steps_total": skipped_steps,
                "optimizer_step_attempts_total": attempted_steps,
                "optimizer_successful_steps_total": (
                    successful_steps_total
                ),
                "skipped_nonfinite_ratio_total": total_skip_ratio,
                "grad_scaler_scale_start": scaler_scale_start,
                "grad_scaler_scale_end": grad_scaler_scale(
                    grad_scaler
                ),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "full_validation": False,
                "full_validation_loss": None,
                "best_updated": False,
                "sample_unique_groups": sample_audit[
                    "unique_source_groups"
                ],
                "sample_repeated_exposures": sample_audit[
                    "repeated_exposures"
                ],
            }
            pending_epoch_row = dict(epoch_row)
            _save_recovery(
                phase=PENDING_VALIDATION,
                next_cursor=len(sampled_records),
                pending_row=epoch_row,
                checkpoint_epoch=epoch,
                force=True,
            )
        else:
            if pending_epoch_row is None:
                raise RuntimeError(
                    "FAIL_CLEAN_S6_PENDING_EPOCH_ROW_MISSING"
                )
            epoch_row = dict(pending_epoch_row)
            epoch_skip_ratio = float(
                epoch_row["skipped_nonfinite_ratio_epoch"]
            )
            total_skip_ratio = float(
                epoch_row["skipped_nonfinite_ratio_total"]
            )

        validation = None
        improved = False
        # Smoke/max-step runs never create or update a formal best checkpoint.
        if (
            run_mode == "formal"
            and epoch % protocol.full_validation_every_epochs == 0
        ):
            validation = full_natural_validation(
                model, bridge, criterion, val_rows, device, amp_enabled
            )
            if not validation["finite"]:
                raise FloatingPointError("nonfinite full validation")
            metric = float(validation["graph_balanced_loss"])
            previous = best_state.get("metric")
            improved = previous is None or metric < (
                float(previous) - float(protocol.early_stopping_min_delta)
            )
            if improved:
                best_state = {
                    "metric": metric,
                    "epoch": epoch,
                    "checkpoint": str((output / "best_validation.pt").resolve()),
                }
                early_stop["bad_full_validations"] = 0
            else:
                early_stop["bad_full_validations"] = (
                    int(early_stop["bad_full_validations"]) + 1
                )
            validation_record = {"epoch": epoch, **dict(validation)}
            committed_validations = [
                dict(row)
                for row in early_stop.get(
                    "committed_full_validations", []
                )
                if int(row.get("epoch", -1)) < epoch
            ]
            committed_validations.append(validation_record)
            early_stop["committed_full_validations"] = (
                committed_validations
            )
        epoch_row["full_validation"] = validation is not None
        epoch_row["full_validation_loss"] = (
            validation["graph_balanced_loss"] if validation else None
        )
        epoch_row["best_updated"] = improved
        early_stop["committed_epoch_row"] = dict(epoch_row)
        early_stop["skipped_nonfinite_steps_total"] = skipped_steps
        early_stop["optimizer_step_attempts_total"] = attempted_steps
        early_stop["optimizer_successful_steps_total"] = (
            successful_steps_total
        )
        transaction = dict(early_stop.get("checkpoint_transaction", {}))
        transaction["last_commit_epoch"] = epoch
        transaction["best_promotion_required"] = improved
        early_stop["checkpoint_transaction"] = transaction
        early_stop["recovery"] = {
            "checkpoint_phase": EPOCH_COMMITTED,
            "resume_epoch": epoch + 1,
            "resume_cursor": 0,
            "sample_sequence_identity": dict(resume_sequence_identity),
            "partial_loss_sum": 0.0,
            "partial_loss_count": 0,
            "epoch_attempts": 0,
            "epoch_skipped": 0,
            "epoch_successful_steps": 0,
            "grad_scaler_scale_start": grad_scaler_scale(grad_scaler),
            "pending_epoch_row": None,
            "runtime_reproducibility": dict(runtime_reproducibility),
            "runtime_totals": _runtime_now(),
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

        def _commit_last() -> Mapping[str, Any]:
            return save_clean_s6_checkpoint(
                output / "last.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                grad_scaler=grad_scaler,
                epoch=epoch,
                global_step=global_step,
                best_state=best_state,
                early_stop_state=early_stop,
                config=config,
                manifest_hashes=manifest_hashes,
                scaler_hashes=scaler_hashes,
            )

        transaction_result = commit_last_then_promote_best(
            save_last=_commit_last,
            last_path=output / "last.pt",
            best_path=output / "best_validation.pt",
            improved=improved,
        )
        transaction["last_commit_sha256"] = transaction_result["last_sha256"]
        transaction["best_promoted"] = improved
        early_stop["checkpoint_transaction"] = transaction
        candidate_receipt = None
        if validation is not None:
            candidate_receipt = retain_formal_candidate(
                output_dir=output,
                branch="s6",
                epoch=epoch,
                last_path=output / "last.pt",
                validation=validation,
                selection_metric_name="graph_balanced_S6_loss",
                selection_metric_value=float(
                    validation["graph_balanced_loss"]
                ),
                component_health=validation[
                    "prediction_component_health"
                ],
                required_components=(
                    "S11",
                    "S22",
                    "S33",
                    "S12",
                    "S13",
                    "S23",
                ),
            )
        checkpoint_phase = EPOCH_COMMITTED
        resume_cursor = 0
        partial_loss_sum = 0.0
        partial_loss_count = 0
        epoch_attempts_resume = 0
        epoch_skipped_resume = 0
        successful_steps_resume = 0
        scaler_scale_start_resume = None
        pending_epoch_row = None
        history = [
            row for row in history if int(row.get("epoch", -1)) < epoch
        ]
        history.append(epoch_row)
        atomic_csv(history_path, history)
        atomic_json(
            output / "run_status.json",
            {
                "status": "running",
                "run_mode": run_mode,
                "epoch": epoch,
                "global_step": global_step,
                "best_state": best_state,
                "early_stop_state": early_stop,
                "last_formal_candidate": candidate_receipt,
                "elapsed_seconds": _runtime_now()[
                    "cumulative_elapsed_seconds"
                ],
                "training_gpu_hours": _runtime_now()[
                    "cumulative_gpu_hours"
                ],
                "sample_cache_size": bridge.sample_cache_size,
                "locked_test_access_count": 0,
            },
        )
        safe_stop = formal_safe_stop_request(output)
        if safe_stop is not None:
            atomic_json(
                output / "formal_safe_stop_receipt.json",
                {
                    "verdict": "SAFE_STOPPED_AFTER_EPOCH_COMMIT",
                    "branch": "s6",
                    "epoch": epoch,
                    "last_checkpoint": str(
                        (output / "last.pt").resolve()
                    ),
                    "last_checkpoint_committed": True,
                    "request": safe_stop,
                    "locked_test_access_count": 0,
                },
            )
            raise RuntimeError(
                "SAFE_STOP_V60_S6_AFTER_COMMITTED_EPOCH_LOW_DISK"
            )
        if stopped_by_max_steps:
            break
        if (
            run_mode == "formal"
            and epoch >= protocol.minimum_epochs
            and int(early_stop["bad_full_validations"])
            >= protocol.early_stopping_patience_full_validations
        ):
            break

    result = {
        "verdict": (
            "PASS_CLEAN_EXACT_S6_SMOKE_RUN"
            if run_mode == "smoke"
            else "PASS_CLEAN_EXACT_S6_TRAINING_RUN"
        ),
        "run_mode": run_mode,
        "epochs_completed": history[-1]["epoch"] if history else start_epoch - 1,
        "global_step": global_step,
        "best_state": best_state,
        "early_stop_state": early_stop,
        "skipped_nonfinite_steps": skipped_steps,
        "optimizer_step_attempts": attempted_steps,
        "optimizer_successful_steps": successful_steps_total,
        "skipped_nonfinite_step_ratio": (
            skipped_steps / attempted_steps if attempted_steps else 0.0
        ),
        "maximum_epoch_skipped_nonfinite_step_ratio": max(
            (
                float(row.get("skipped_nonfinite_ratio_epoch", 0.0))
                for row in history
            ),
            default=0.0,
        ),
        "gradient_stability_gate": (
            attempted_steps > 0
            and successful_steps_total > 0
            and skipped_steps / attempted_steps < 0.01
            and all(
                float(row.get("skipped_nonfinite_ratio_epoch", 1.0))
                < 0.01
                and int(row.get("optimizer_successful_steps", 0)) > 0
                for row in history
            )
        ),
        "elapsed_seconds": _runtime_now()["cumulative_elapsed_seconds"],
        "training_gpu_hours": _runtime_now()["cumulative_gpu_hours"],
        "sample_cache_size": bridge.sample_cache_size,
        "locked_test_access_count": 0,
        "test_pt_reads": 0,
        "model_parameter_report": model.parameter_report(),
        "formal_validation_count": len(
            early_stop.get("committed_full_validations", [])
        ),
        "formal_validation_epochs": [
            int(row["epoch"])
            for row in early_stop.get(
                "committed_full_validations", []
            )
        ],
        "validation_pt_reads": int(len(val_rows))
        * len(early_stop.get("committed_full_validations", [])),
        "formal_candidate_manifest": str(
            (
                output
                / "formal_candidates"
                / "formal_candidate_manifest.json"
            ).resolve()
        ),
        "formal_sequence_binding": sequence_binding,
    }
    atomic_json(output / "run_status.json", {"status": "complete", **result})
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=THIS_DIR / "outputs")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--sequence_identity_manifest", type=Path)
    parser.add_argument("--sequence_branch_config", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", type=int, choices=(0, 1), default=0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--dry_contract", type=int, choices=(0, 1), default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_steps < 0:
        raise ValueError("max_steps must be nonnegative")
    if args.dry_contract:
        report = dry_contract(Path(args.plan), args.manifest)
    else:
        report = train(args)
    print(json.dumps(report, indent=2, allow_nan=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
