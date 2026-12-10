"""Train the V60 clean semantic Stage C2 branch on a frozen clean B3 parent.

Modes
-----
``contract``
    Validate frozen artifacts/configuration without loading graph PT files.
``smoke``
    Run a bounded number of real train steps and an atomic exact-resume test.
``small_overfit``
    Repeatedly optimise one fixed real graph to verify memorisation.
``formal``
    Run the frozen 30-epoch/512-graphs protocol with natural full validation
    at epochs 5, 10, 15, 20, 25 and 30.

No mode accepts a test split.  The process-wide locked-test audit hook is
installed before importing torch, pandas, joblib, or any PT data loader.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


STAGEC2_ROOT = Path(__file__).resolve().parent
V60_ROOT = STAGEC2_ROOT.parent
PROJECT_ROOT = V60_ROOT.parents[2]
GOVERNANCE = V60_ROOT / "00_governance"
DATA_CONTRACT = V60_ROOT / "01_data_contract"
B3_ROOT = V60_ROOT / "04_b3"
MODEL_ROOT = STAGEC2_ROOT / "model"
LOSS_ROOT = STAGEC2_ROOT / "loss"
for directory in (
    GOVERNANCE,
    DATA_CONTRACT,
    B3_ROOT,
    STAGEC2_ROOT,
    MODEL_ROOT,
    LOSS_ROOT,
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from locked_test_guard import (  # noqa: E402
    assert_zero_locked_test_access,
    deny_protected_command,
    deny_protected_path,
    install_python_open_audit_hook,
)
from checkpoint_transaction import (  # noqa: E402
    commit_last_then_promote_best,
    recover_pending_best_promotion,
    resolve_committed_checkpoint,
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

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from formal_candidate_protocol import retain_formal_candidate  # noqa: E402
from validation_component_health import (  # noqa: E402
    StreamingComponentHealth,
)

from clean_physical_factory import (  # noqa: E402
    CleanPhysicalGraphFactory,
    CleanScalerBundle,
    CleanScalerPaths,
)
from clean_v21_factory import CleanV21Factory  # noqa: E402
from clean_b3_checkpoint import (  # noqa: E402
    CHECKPOINT_FORMAT as B3_CHECKPOINT_FORMAT,
    canonical_json_sha256 as b3_identity_sha256,
)
from clean_b3_model import CleanB3ULE  # noqa: E402
from clean_stagec2_checkpoint import (  # noqa: E402
    capture_rng_state,
    load_clean_stagec2_checkpoint,
    save_clean_stagec2_checkpoint,
    sha256_file,
)
from clean_stagec2_data import (  # noqa: E402
    FormalTrainTargetCache,
    build_validation_group_targets,
    load_clean_dev_rows,
)
from clean_stagec2_loss import (  # noqa: E402
    FROZEN_LOSS_WEIGHTS,
    RANKING_NODE_SELECTION_POLICY,
    CleanStageC2Loss,
)
from clean_stagec2_sampler import (  # noqa: E402
    FAMILY_ORDER,
    CleanStageC2Sampler,
)
from clean_stagec2_sdv_model import CleanStageC2SDV  # noqa: E402


FORMAL_EPOCHS = 30
FORMAL_GRAPHS_PER_EPOCH = 512
FORMAL_VALIDATION_EPOCHS = (5, 10, 15, 20, 25, 30)
FORMAL_SEED = 20260727
FROZEN_PLAN_C2_PARAMETERS = 404454
EXPECTED_C2_PARAMETERS = 405126
AMENDMENT_V3 = GOVERNANCE / "pre_formal_protocol_amendment_v3.json"
AMENDMENT_V3_SHA256 = (
    "EF8C5EE201EC78BF5C461AEF422F0269BF2F8760D1988D46441CC4E273CBF056"
)
CUDA_RESUME_AMENDMENT_V5 = (
    GOVERNANCE / "pre_formal_cuda_resume_equivalence_amendment_v5.json"
)
CUDA_RESUME_AMENDMENT_V5_SHA256 = (
    "57ED5BF5009F20D7BD5F5475D4A48075CF7B535ADC5B80C4E298586026A04B68"
)
STAGEC2_NUMERICAL_AMENDMENT_V6 = (
    GOVERNANCE / "pre_formal_stagec2_numerical_stability_amendment_v6.json"
)
STAGEC2_NUMERICAL_AMENDMENT_V6_SHA256 = (
    "3CB7E445D58F46FFC06C604BFBBA2C4C7464DD6823E8C3CFCFBA02992654A09E"
)
STAGEC2_NUMERICAL_DIAGNOSTIC_V6 = (
    V60_ROOT / "03_preflight" / "c2_train_only_numerical_diagnostic_v6.json"
)
STAGEC2_NUMERICAL_DIAGNOSTIC_V6_SHA256 = (
    "CDDC73397FD4ED401F97350BBF01A96A8A521919AFF5409ACC0DD796E8777C84"
)
STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7 = (
    GOVERNANCE / "pre_formal_stagec2_release_identity_amendment_v7.json"
)
STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7_SHA256 = (
    "BA0096D7E5433694B17BD74A69B29EF42AB4F71BB40BE3EEFD8D4C6206F0733F"
)
CUDA_RESUME_LOSS_ATOL = 1.0e-7
CUDA_RESUME_LOSS_RTOL = 1.0e-6
CUDA_RESUME_MODEL_ATOL = 1.0e-6
CUDA_RESUME_OPTIMIZER_ATOL = 1.0e-5
C2_GRAD_SCALER_INIT_SCALE = 8192.0
C2_GRAD_SCALER_GROWTH_INTERVAL = 2000
NONFINITE_SKIP_RATE_LIMIT = 0.01
PREFLIGHT_BRANCH_MIN_REDUCTION = 1.0e-6
PREFLIGHT_OUTPUT_STD_FLOOR = 1.0e-8
PREFLIGHT_GRAPH_LOGIT_CHANGE_FLOOR = 1.0e-8
CONFIG_FORMAT = "CLEAN_STAGE_C2_FROZEN_CONFIG_V1"
ADAPTER_LR = 1.0e-4
HEAD_LR = 2.0e-4
WEIGHT_DECAY = 1.0e-6
POS_WEIGHT_CAP = 20.0
MAXIMUM_RANKING_NODES = 128
PROBABILITY_THRESHOLDS = {
    "sdv14_graph_onset": 0.5,
    "sdv14_node_active": 0.5,
    "sdv15_graph_onset": 0.5,
    "sdv15_node_active": 0.5,
}
FORMAL_SELECTION = (
    "minimum natural full-validation graph-balanced total loss"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest().upper()


def atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_bytes(path, json.dumps(
        payload, indent=2, ensure_ascii=False, allow_nan=False, default=str
    ).encode("utf-8"))


def atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def reconcile_committed_history(
    path: Path,
    *,
    committed_epoch: int,
    committed_row: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Materialize CSV state from the atomic ``last.pt`` commit source."""

    existing = read_csv_rows(path)
    rows = [
        dict(row)
        for row in existing
        if int(row.get("epoch", -1)) < int(committed_epoch)
    ]
    if committed_epoch > 0:
        if committed_row is None:
            matching = [
                dict(row)
                for row in existing
                if int(row.get("epoch", -1)) == int(committed_epoch)
            ]
            if len(matching) != 1:
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_RESUME_HISTORY_NOT_RECONSTRUCTIBLE"
                )
            committed_row = matching[0]
        if int(committed_row.get("epoch", -1)) != int(committed_epoch):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_COMMITTED_HISTORY_EPOCH_MISMATCH"
            )
        rows.append(dict(committed_row))
    atomic_csv(path, rows)
    return rows


def assert_nested_state_equal(
    expected: Any,
    observed: Any,
    *,
    label: str,
    path: str = "root",
) -> None:
    """Bitwise-compare checkpointed optimizer/scheduler/scaler/RNG state."""

    if torch.is_tensor(expected) or torch.is_tensor(observed):
        if not (torch.is_tensor(expected) and torch.is_tensor(observed)):
            raise RuntimeError(f"{label}: type mismatch at {path}")
        if (
            expected.dtype != observed.dtype
            or tuple(expected.shape) != tuple(observed.shape)
            or not torch.equal(expected.detach().cpu(), observed.detach().cpu())
        ):
            raise RuntimeError(f"{label}: tensor mismatch at {path}")
        return
    if isinstance(expected, np.ndarray) or isinstance(observed, np.ndarray):
        if not (
            isinstance(expected, np.ndarray)
            and isinstance(observed, np.ndarray)
            and expected.dtype == observed.dtype
            and expected.shape == observed.shape
            and np.array_equal(expected, observed)
        ):
            raise RuntimeError(f"{label}: ndarray mismatch at {path}")
        return
    if isinstance(expected, Mapping) or isinstance(observed, Mapping):
        if not (isinstance(expected, Mapping) and isinstance(observed, Mapping)):
            raise RuntimeError(f"{label}: mapping type mismatch at {path}")
        if set(expected) != set(observed):
            raise RuntimeError(f"{label}: mapping keys mismatch at {path}")
        for key in sorted(expected, key=str):
            assert_nested_state_equal(
                expected[key],
                observed[key],
                label=label,
                path=f"{path}.{key}",
            )
        return
    if isinstance(expected, (list, tuple)) or isinstance(
        observed, (list, tuple)
    ):
        if not (
            isinstance(expected, (list, tuple))
            and isinstance(observed, (list, tuple))
            and type(expected) is type(observed)
            and len(expected) == len(observed)
        ):
            raise RuntimeError(f"{label}: sequence mismatch at {path}")
        for index, (left, right) in enumerate(zip(expected, observed)):
            assert_nested_state_equal(
                left,
                right,
                label=label,
                path=f"{path}[{index}]",
            )
        return
    if expected != observed:
        raise RuntimeError(
            f"{label}: scalar mismatch at {path}: {expected!r} != {observed!r}"
        )


def compare_nested_numeric_state(
    expected: Any,
    observed: Any,
    *,
    path: str = "state",
) -> dict[str, Any]:
    """Compare state while separating floating drift from contract drift.

    CUDA scatter/index-add reductions can differ in their final few floating
    bits even when the serialized checkpoint, RNG state, request, and training
    protocol are identical.  Shape, dtype, keys, sequence types, integer
    tensors, and all other non-floating values remain exact hard gates.
    """

    maximum_absolute_difference = 0.0
    maximum_relative_difference = 0.0
    mismatches: list[str] = []
    floating_mismatches: list[str] = []
    structural_mismatches: list[str] = []
    nonfinite_paths: list[str] = []

    def update_floating(left: Any, right: Any, current_path: str) -> None:
        nonlocal maximum_absolute_difference
        nonlocal maximum_relative_difference
        left_array = np.asarray(left, dtype=np.float64)
        right_array = np.asarray(right, dtype=np.float64)
        if not (
            np.isfinite(left_array).all()
            and np.isfinite(right_array).all()
        ):
            mismatches.append(current_path)
            floating_mismatches.append(current_path)
            nonfinite_paths.append(current_path)
            return
        if left_array.size:
            absolute = np.abs(left_array - right_array)
            denominator = np.maximum(
                np.maximum(np.abs(left_array), np.abs(right_array)),
                1.0e-30,
            )
            maximum_absolute_difference = max(
                maximum_absolute_difference,
                float(np.max(absolute)),
            )
            maximum_relative_difference = max(
                maximum_relative_difference,
                float(np.max(absolute / denominator)),
            )
        if not np.array_equal(left_array, right_array):
            mismatches.append(current_path)
            floating_mismatches.append(current_path)

    def visit(left: Any, right: Any, current_path: str) -> None:
        if torch.is_tensor(left) or torch.is_tensor(right):
            if not (torch.is_tensor(left) and torch.is_tensor(right)):
                mismatches.append(current_path)
                structural_mismatches.append(current_path)
                return
            left_cpu = left.detach().cpu()
            right_cpu = right.detach().cpu()
            if (
                left_cpu.dtype != right_cpu.dtype
                or tuple(left_cpu.shape) != tuple(right_cpu.shape)
            ):
                mismatches.append(current_path)
                structural_mismatches.append(current_path)
                return
            if torch.is_floating_point(left_cpu) or torch.is_complex(left_cpu):
                update_floating(
                    left_cpu.numpy(),
                    right_cpu.numpy(),
                    current_path,
                )
            elif not torch.equal(left_cpu, right_cpu):
                mismatches.append(current_path)
                structural_mismatches.append(current_path)
            return
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            if not (
                isinstance(left, np.ndarray)
                and isinstance(right, np.ndarray)
                and left.dtype == right.dtype
                and left.shape == right.shape
            ):
                mismatches.append(current_path)
                structural_mismatches.append(current_path)
                return
            if np.issubdtype(left.dtype, np.inexact):
                update_floating(left, right, current_path)
            elif not np.array_equal(left, right):
                mismatches.append(current_path)
                structural_mismatches.append(current_path)
            return
        if isinstance(left, Mapping) or isinstance(right, Mapping):
            if not (isinstance(left, Mapping) and isinstance(right, Mapping)):
                mismatches.append(current_path)
                structural_mismatches.append(current_path)
                return
            if set(left) != set(right):
                mismatches.append(current_path)
                structural_mismatches.append(current_path)
                return
            for key in sorted(left, key=str):
                visit(left[key], right[key], f"{current_path}.{key}")
            return
        if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
            if not (
                isinstance(left, (list, tuple))
                and isinstance(right, (list, tuple))
                and type(left) is type(right)
                and len(left) == len(right)
            ):
                mismatches.append(current_path)
                structural_mismatches.append(current_path)
                return
            for index, (left_item, right_item) in enumerate(
                zip(left, right)
            ):
                visit(
                    left_item,
                    right_item,
                    f"{current_path}[{index}]",
                )
            return
        if isinstance(left, (float, np.floating)) or isinstance(
            right, (float, np.floating)
        ):
            if not (
                isinstance(left, (float, np.floating))
                and isinstance(right, (float, np.floating))
            ):
                mismatches.append(current_path)
                structural_mismatches.append(current_path)
                return
            update_floating(float(left), float(right), current_path)
            return
        if type(left) is not type(right) or left != right:
            mismatches.append(current_path)
            structural_mismatches.append(current_path)

    visit(expected, observed, path)
    return {
        "exact": len(mismatches) == 0,
        "finite": len(nonfinite_paths) == 0,
        "maximum_absolute_difference": float(
            maximum_absolute_difference
        ),
        "maximum_relative_difference": float(
            maximum_relative_difference
        ),
        "mismatch_count": len(mismatches),
        "floating_mismatch_count": len(floating_mismatches),
        "structural_or_nonfloating_mismatch_count": len(
            structural_mismatches
        ),
        "first_mismatches": mismatches[:20],
        "first_structural_or_nonfloating_mismatches": (
            structural_mismatches[:20]
        ),
        "first_nonfinite_paths": nonfinite_paths[:20],
    }


def numeric_state_within_absolute_tolerance(
    comparison: Mapping[str, Any],
    *,
    tolerance: float,
) -> bool:
    return bool(
        comparison.get("finite") is True
        and int(
            comparison.get(
                "structural_or_nonfloating_mismatch_count", -1
            )
        )
        == 0
        and float(
            comparison.get("maximum_absolute_difference", math.inf)
        )
        <= float(tolerance)
    )


def assert_validation_safe(validation: Mapping[str, Any]) -> None:
    if validation.get("finite") is not True:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_VALIDATION_NONFINITE")
    if int(validation.get("invalid_nan_inf_count", -1)) != 0:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_VALIDATION_INVALID_OUTPUT")

    def visit(value: Any, path: str) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                visit(item, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
        elif isinstance(value, (float, np.floating)):
            if not math.isfinite(float(value)):
                raise RuntimeError(
                    f"FAIL_CLEAN_STAGEC2_VALIDATION_NONFINITE_METRIC: {path}"
                )

    visit(validation, "validation")
    score = float((validation.get("loss") or {}).get("loss_total", math.nan))
    if not math.isfinite(score):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_VALIDATION_SELECTION_SCORE")


def materialize_formal_history(
    output_dir: Path, formal_history: Sequence[Mapping[str, Any]]
) -> None:
    for record in formal_history:
        epoch = int(record["epoch"])
        atomic_json(
            output_dir / f"formal_validation_epoch_{epoch:02d}.json",
            record,
        )
    atomic_json(
        output_dir / "formal_validation_history.json",
        {"formal_history": list(formal_history)},
    )


def module_state_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest().upper()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def autocast_context(device: torch.device, enabled: bool):
    if device.type == "cuda":
        return torch.autocast("cuda", enabled=enabled, dtype=torch.float16)
    return contextlib.nullcontext()


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler(
            "cuda",
            enabled=enabled,
            init_scale=C2_GRAD_SCALER_INIT_SCALE,
            growth_interval=C2_GRAD_SCALER_GROWTH_INTERVAL,
        )
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(
            enabled=enabled,
            init_scale=C2_GRAD_SCALER_INIT_SCALE,
            growth_interval=C2_GRAD_SCALER_GROWTH_INTERVAL,
        )


def load_json(path: str | Path) -> dict[str, Any]:
    source = deny_protected_path(path)
    return json.loads(source.read_text(encoding="utf-8"))


def load_scaler_manifest(
    path: str | Path,
) -> tuple[CleanScalerPaths, dict[str, Path], dict[str, Any]]:
    source = deny_protected_path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    assert_zero_locked_test_access(payload.get("locked_test_access_count"))
    if (
        payload.get("verdict") != "PASS_V60_FROZEN_TRAIN_ONLY_SCALERS"
        or not bool(payload.get("formal_complete"))
        or int(payload.get("normalization_depth", -1)) != 1
        or payload.get("release_format")
        != "V60_FROZEN_TRAIN_ONLY_SCALER_V2_MACRO_SEMANTICS_BOUND"
        or payload.get("fit_scope")
        != "ORIGINAL_TRAIN_ONLY_4080_GROUPS_12240_ROWS"
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_FORMAL_SCALER_MANIFEST")
    artifacts = payload.get("artifacts", {})
    required = ("MACRO", "U", "S6", "LE6")
    if any(name not in artifacts for name in required):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_SCALER_ARTIFACTS_MISSING")
    paths = {
        name: deny_protected_path(artifacts[name]["path"]) for name in required
    }
    expected_features = {"MACRO": 24, "U": 3, "S6": 6, "LE6": 6}
    expected_format = str(payload["release_format"])
    expected_fit_scope = str(payload["fit_scope"])
    expected_macro_binding = payload.get("macro_schema_binding")
    expected_dataset_binding = payload.get("macro_dataset_binding")
    if not isinstance(expected_macro_binding, Mapping) or not isinstance(
        expected_dataset_binding, Mapping
    ):
        raise RuntimeError(
            "FAIL_CLEAN_STAGEC2_SCALER_SEMANTIC_BINDING_MISSING"
        )
    for name, artifact_path in paths.items():
        metadata = artifacts[name]
        if not artifact_path.is_file():
            raise FileNotFoundError(artifact_path)
        if (
            int(metadata.get("features", -1)) != expected_features[name]
            or str(metadata.get("fit_scope", "")) != expected_fit_scope
        ):
            raise RuntimeError(
                f"FAIL_CLEAN_STAGEC2_SCALER_METADATA_{name}"
            )
        if sha256_file(artifact_path) != str(
            metadata["sha256"]
        ).upper():
            raise RuntimeError(f"FAIL_CLEAN_STAGEC2_SCALER_HASH_{name}")
        artifact = joblib.load(artifact_path)
        assert_zero_locked_test_access(artifact.get("locked_test_access_count"))
        if (
            artifact.get("format") != expected_format
            or artifact.get("entity") != name
            or int(artifact.get("normalization_depth", -1)) != 1
            or str(artifact.get("fit_scope", "")) != expected_fit_scope
            or artifact.get("macro_schema_binding")
            != expected_macro_binding
            or artifact.get("macro_dataset_binding")
            != expected_dataset_binding
            or "scaler" not in artifact
        ):
            raise RuntimeError(f"FAIL_CLEAN_STAGEC2_SCALER_CONTRACT_{name}")
    clean_paths = CleanScalerPaths(
        macro=paths["MACRO"],
        u=paths["U"],
        s=paths["S6"],
        le=paths["LE6"],
    )
    # Reuse the authoritative data-contract validator for feature width,
    # transform/inverse-transform availability, train-only fit scope, and the
    # complete 24-D order/unit/shear binding.
    CleanScalerBundle.load(clean_paths)
    return clean_paths, paths, payload


def frozen_plan_branch(plan: Mapping[str, Any], branch: str) -> dict[str, Any]:
    values = [
        value for value in plan.get("branch_sequence", [])
        if value.get("branch") == branch
    ]
    if len(values) != 1:
        raise RuntimeError(f"frozen plan branch is not unique: {branch}")
    return dict(values[0])


def load_amendment_v3() -> dict[str, Any]:
    source = deny_protected_path(AMENDMENT_V3)
    observed_sha256 = sha256_file(source)
    if observed_sha256 != AMENDMENT_V3_SHA256:
        raise RuntimeError(
            "FAIL_CLEAN_STAGEC2_AMENDMENT_V3_SHA256: "
            f"{observed_sha256}"
        )
    payload = load_json(source)
    capacity = payload.get("stageC2_capacity") or {}
    input_contract = payload.get("stageC2_input_contract") or {}
    evidence = (
        payload.get("historical_frozen_checkpoint_input_weight_evidence")
        or {}
    )
    if (
        payload.get("status") != "FROZEN_BEFORE_ANY_V60_FORMAL_TRAINING"
        or payload.get("decision")
        != "GO_RESTORE_DETACHED_CLEAN_B3_PREDICTED_LE6_TO_STAGEC2"
        or int(capacity.get("amended_clean_parameter_count_expected", -1))
        != EXPECTED_C2_PARAMETERS
        or input_contract.get("predicted_LE6_detached") is not True
        or int(input_contract.get("predicted_LE6_normalization_depth", -1))
        != 1
        or input_contract.get("predicted_LE6_retransform") is not False
        or input_contract.get("predicted_U_forbidden_as_input") is not True
        or input_contract.get("Hkin_forbidden_as_input") is not True
        or int(evidence.get("V60_validation_or_test_used_for_decision", -1))
        != 0
        or int(evidence.get("historical_metric_values_read", -1)) != 0
        or int(payload.get("locked_test_access_count", -1)) != 0
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_AMENDMENT_V3_CONTRACT")
    evidence_path = deny_protected_path(evidence["report_path"])
    audit_code_path = deny_protected_path(evidence["audit_code_path"])
    if (
        not evidence_path.is_file()
        or sha256_file(evidence_path)
        != str(evidence["report_sha256"]).upper()
        or not audit_code_path.is_file()
        or sha256_file(audit_code_path)
        != str(evidence["audit_code_sha256"]).upper()
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_AMENDMENT_V3_EVIDENCE")
    return payload


def load_cuda_resume_amendment_v5() -> dict[str, Any]:
    source = deny_protected_path(CUDA_RESUME_AMENDMENT_V5)
    observed_sha256 = sha256_file(source)
    if observed_sha256 != CUDA_RESUME_AMENDMENT_V5_SHA256:
        raise RuntimeError(
            "FAIL_CLEAN_STAGEC2_CUDA_RESUME_V5_SHA256: "
            f"{observed_sha256}"
        )
    payload = load_json(source)
    requirements = payload.get("one_next_cuda_step_requirements") or {}
    immediate = payload.get("immediate_restore_requirements") or {}
    expected_immediate = {
        "model_state_bitwise_exact": True,
        "optimizer_state_bitwise_exact": True,
        "scheduler_state_bitwise_exact": True,
        "grad_scaler_state_bitwise_exact": True,
        "python_numpy_torch_rng_state_bitwise_exact": True,
    }
    if (
        payload.get("format")
        != "V60_PRE_FORMAL_CUDA_RESUME_EQUIVALENCE_AMENDMENT_V5"
        or payload.get("status")
        != "FROZEN_BEFORE_ANY_V60_FORMAL_TRAINING"
        or payload.get("verdict")
        != "PASS_V60_CUDA_RESUME_EQUIVALENCE_POLICY_FREEZE"
        or payload.get("formal_training_started_before_amendment") is not False
        or int(payload.get("formal_optimizer_steps_before_amendment", -1))
        != 0
        or immediate != expected_immediate
        or float(requirements.get("loss_absolute_tolerance", math.inf))
        != CUDA_RESUME_LOSS_ATOL
        or float(requirements.get("loss_relative_tolerance", math.inf))
        != CUDA_RESUME_LOSS_RTOL
        or float(
            requirements.get(
                "model_state_max_absolute_tolerance", math.inf
            )
        )
        != CUDA_RESUME_MODEL_ATOL
        or float(
            requirements.get(
                "optimizer_state_max_absolute_tolerance", math.inf
            )
        )
        != CUDA_RESUME_OPTIMIZER_ATOL
        or requirements.get("scheduler_state_bitwise_exact") is not True
        or requirements.get("grad_scaler_state_bitwise_exact") is not True
        or requirements.get("rng_state_bitwise_exact") is not True
        or int(
            requirements.get(
                "structural_or_nonfloating_mismatch_count", -1
            )
        )
        != 0
        or requirements.get("all_outputs_and_gradients_finite") is not True
        or int(payload.get("validation_metrics_read", -1)) != 0
        or int(payload.get("test_metrics_read", -1)) != 0
        or int(payload.get("locked_test_access_count", -1)) != 0
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_CUDA_RESUME_V5_CONTRACT")
    return payload


def load_stagec2_numerical_amendment_v6() -> dict[str, Any]:
    source = deny_protected_path(STAGEC2_NUMERICAL_AMENDMENT_V6)
    diagnostic_path = deny_protected_path(STAGEC2_NUMERICAL_DIAGNOSTIC_V6)
    if (
        sha256_file(source) != STAGEC2_NUMERICAL_AMENDMENT_V6_SHA256
        or sha256_file(diagnostic_path)
        != STAGEC2_NUMERICAL_DIAGNOSTIC_V6_SHA256
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_NUMERICAL_V6_SHA256")
    payload = load_json(source)
    numerical = payload.get("stagec2_numerical_contract") or {}
    conditional = payload.get("conditional_output_preflight_contract") or {}
    resume = payload.get("checkpoint_resume_probe_contract") or {}
    bindings = payload.get("governance_bindings") or {}
    if (
        payload.get("format")
        != "V60_PRE_FORMAL_STAGEC2_NUMERICAL_STABILITY_AMENDMENT_V6"
        or payload.get("status")
        != "FROZEN_BEFORE_ANY_V60_FORMAL_TRAINING"
        or payload.get("verdict")
        != "PASS_V60_STAGEC2_NUMERICAL_STABILITY_POLICY_FREEZE"
        or payload.get("formal_training_started_before_amendment") is not False
        or int(payload.get("formal_optimizer_steps_before_amendment", -1))
        != 0
        or numerical.get(
            "physical_edge_message_accumulator_dtype_for_fp16_bf16"
        )
        != "float32"
        or float(numerical.get("grad_scaler_initial_scale", -1.0))
        != C2_GRAD_SCALER_INIT_SCALE
        or int(numerical.get("grad_scaler_growth_interval", -1))
        != C2_GRAD_SCALER_GROWTH_INTERVAL
        or float(
            numerical.get("nonfinite_skip_rate_fail_threshold", -1.0)
        )
        != NONFINITE_SKIP_RATE_LIMIT
        or conditional.get("conditional_head")
        != "sdv14_positive_magnitude"
        or conditional.get(
            "conditional_head_requires_positive_target_scope"
        )
        is not True
        or conditional.get(
            "conditional_head_noncollapsed_on_at_least_one_positive_target_request_after_update"
        )
        is not True
        or resume.get("v5_loss_and_state_tolerances_unchanged") is not True
        or resume.get("shared_parent_payload")
        != (
            "ONE_DETACHED_FROZEN_B3_NODE_H_AND_PREDICTED_LE6_PAYLOAD_"
            "REUSED_BY_REFERENCE_AND_RESUMED_STEP"
        )
        or str(
            bindings.get("train_only_numerical_diagnostic_sha256", "")
        ).upper()
        != STAGEC2_NUMERICAL_DIAGNOSTIC_V6_SHA256
        or int(payload.get("validation_metrics_read", -1)) != 0
        or int(payload.get("test_metrics_read", -1)) != 0
        or int(payload.get("locked_test_access_count", -1)) != 0
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_NUMERICAL_V6_CONTRACT")
    diagnostic = load_json(diagnostic_path)
    if (
        diagnostic.get("verdict")
        != "PASS_V60_C2_TRAIN_ONLY_NUMERICAL_DIAGNOSIS"
        or diagnostic.get("formal_training_started") is not False
        or int(diagnostic.get("formal_optimizer_steps", -1)) != 0
        or int(
            (diagnostic.get("data_scope") or {}).get(
                "locked_test_access_count", -1
            )
        )
        != 0
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_NUMERICAL_V6_DIAGNOSTIC")
    return payload


def load_stagec2_release_identity_amendment_v7() -> dict[str, Any]:
    source = deny_protected_path(STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7)
    if (
        sha256_file(source)
        != STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7_SHA256
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_RELEASE_IDENTITY_V7_SHA256")
    payload = load_json(source)
    bindings = payload.get("governance_bindings") or {}
    capacity = payload.get("current_authoritative_capacity") or {}
    sources = payload.get("current_live_model_sources") or {}
    expected_sources = {
        "CLEAN_B3_U_LE_V1": (
            B3_ROOT / "clean_b3_model.py",
            980999,
        ),
        "CLEAN_EXACT_S6_V1": (
            V60_ROOT / "05_v8" / "clean_exact_s6_model.py",
            918854,
        ),
        "CLEAN_STAGE_C2_SEMANTIC_SDV_V1": (
            STAGEC2_ROOT / "model" / "clean_stagec2_sdv_model.py",
            EXPECTED_C2_PARAMETERS,
        ),
    }
    if (
        payload.get("format")
        != "V60_PRE_FORMAL_STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7"
        or payload.get("status")
        != "FROZEN_BEFORE_ANY_V60_FORMAL_TRAINING"
        or payload.get("verdict")
        != "PASS_V60_STAGEC2_POST_NUMERICAL_SOURCE_IDENTITY_FREEZE"
        or payload.get("formal_training_started_before_amendment") is not False
        or int(payload.get("formal_optimizer_steps_before_amendment", -1))
        != 0
        or str(
            bindings.get(
                "pre_formal_source_identity_amendment_v4_sha256", ""
            )
        ).upper()
        != "8DB67AE866CA21D84D2C45F53B416C9F3E1A796A962DC5C5502D6A4A77D4AD42"
        or str(
            bindings.get(
                "pre_formal_cuda_resume_equivalence_amendment_v5_sha256",
                "",
            )
        ).upper()
        != CUDA_RESUME_AMENDMENT_V5_SHA256
        or str(
            bindings.get(
                "pre_formal_stagec2_numerical_stability_amendment_v6_sha256",
                "",
            )
        ).upper()
        != STAGEC2_NUMERICAL_AMENDMENT_V6_SHA256
        or str(
            bindings.get(
                "stagec2_train_only_numerical_diagnostic_v6_sha256", ""
            )
        ).upper()
        != STAGEC2_NUMERICAL_DIAGNOSTIC_V6_SHA256
        or int(payload.get("validation_metrics_read", -1)) != 0
        or int(payload.get("test_metrics_read", -1)) != 0
        or int(payload.get("locked_test_access_count", -1)) != 0
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_RELEASE_IDENTITY_V7_CONTRACT")
    capacity_path = deny_protected_path(capacity.get("report_path", ""))
    if (
        not capacity_path.is_file()
        or sha256_file(capacity_path)
        != str(capacity.get("report_sha256", "")).upper()
        or capacity.get("counts")
        != {
            "CLEAN_B3_U_LE_V1": 980999,
            "CLEAN_EXACT_S6_V1": 918854,
            "CLEAN_STAGE_C2_SEMANTIC_SDV_V1": 405126,
            "clean_total_parameters": 2304979,
        }
        or set(sources) != set(expected_sources)
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_RELEASE_IDENTITY_V7_CAPACITY")
    for branch, (path, count) in expected_sources.items():
        row = sources.get(branch) or {}
        if (
            Path(str(row.get("path", ""))).resolve() != path.resolve()
            or str(row.get("sha256", "")).upper() != sha256_file(path)
            or int(row.get("trainable_parameters", -1)) != count
        ):
            raise RuntimeError(
                f"FAIL_CLEAN_STAGEC2_RELEASE_IDENTITY_V7_SOURCE: {branch}"
            )
    return payload


def assert_frozen_c2_plan(branch: Mapping[str, Any]) -> None:
    architecture = branch.get("architecture", {})
    expected_architecture = {
        "b3_node_latent_dim": 64,
        "node_geometry_dim": 9,
        "adapter_dim": 80,
        "macro_latent_dim": 64,
        "hidden_dim": 112,
        "physical_edge_blocks": 3,
        "graph_pooling_region": "native matrix plus interface only",
        "parameter_count_expected": FROZEN_PLAN_C2_PARAMETERS,
    }
    for name, expected in expected_architecture.items():
        if architecture.get(name) != expected:
            raise RuntimeError(
                f"FAIL_CLEAN_STAGEC2_FROZEN_PLAN_ARCH_{name.upper()}"
            )
    expected_scalars = {
        "max_epochs": FORMAL_EPOCHS,
        "graphs_per_epoch": FORMAL_GRAPHS_PER_EPOCH,
        "optimizer": "AdamW",
        "adapter_learning_rate": ADAPTER_LR,
        "head_learning_rate": HEAD_LR,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "CosineAnnealingLR",
        "scheduler_t_max": FORMAL_EPOCHS,
        "batch_size": 1,
        "amp": True,
        "gradient_clip": 1.0,
        "nonfinite_skip_rate_fail_threshold": NONFINITE_SKIP_RATE_LIMIT,
        "classification_and_ranking_loss_dtype": "float32",
        "pos_weight_cap": POS_WEIGHT_CAP,
        "maximum_ranking_nodes": MAXIMUM_RANKING_NODES,
        "ranking_node_selection_policy": RANKING_NODE_SELECTION_POLICY,
        "formal_checkpoint_selection": FORMAL_SELECTION,
        "early_stopping": "none; exactly 30 epochs",
        "early_stopping_min_delta": None,
        "activation_checkpointing": False,
        "explicit_loss_regularization": (
            "none; AdamW weight_decay is the only parameter regularization"
        ),
        "sample_cache_size": 0,
        "b3_parameters_in_optimizer": 0,
    }
    for name, expected in expected_scalars.items():
        if branch.get(name) != expected:
            raise RuntimeError(
                f"FAIL_CLEAN_STAGEC2_FROZEN_PLAN_{name.upper()}: "
                f"{branch.get(name)!r} != {expected!r}"
            )
    if tuple(branch.get("formal_validation_epochs", ())) != FORMAL_VALIDATION_EPOCHS:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_FROZEN_PLAN_FORMAL_EPOCHS")
    observed_weights = {
        str(name): float(value)
        for name, value in branch.get("loss_weights", {}).items()
    }
    if observed_weights != FROZEN_LOSS_WEIGHTS:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_FROZEN_PLAN_LOSS_WEIGHTS")
    observed_thresholds = {
        str(name): float(value)
        for name, value in branch.get("probability_thresholds", {}).items()
    }
    if observed_thresholds != PROBABILITY_THRESHOLDS:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_FROZEN_PLAN_THRESHOLDS")
    sampling = branch.get("train_sampling", {})
    expected_sampling = {
        "clean_fraction": 0.2,
        "plastic_only_fraction": 0.3,
        "damage_active_fraction": 0.5,
        "base_fraction_within_bucket": 0.65,
        "last100_fraction_within_bucket": 0.35,
        "source_group_repeat_limited": True,
    }
    if dict(sampling) != expected_sampling:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_FROZEN_PLAN_SAMPLING")


def load_frozen_b3(
    checkpoint_path: str | Path,
    plan: Mapping[str, Any],
    *,
    device: torch.device,
) -> tuple[CleanB3ULE, dict[str, Any]]:
    logical_source = deny_protected_path(checkpoint_path)
    committed = resolve_committed_checkpoint(logical_source)
    if bool(committed.get("legacy_single_file")):
        raise RuntimeError(
            "FAIL_CLEAN_STAGEC2_B3_PARENT_NOT_COMMITTED_GENERATION"
        )
    generation_source = deny_protected_path(committed["generation_path"])
    checkpoint_sha256 = str(committed["sha256"]).upper()
    if (
        not generation_source.is_file()
        or sha256_file(generation_source) != checkpoint_sha256
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_B3_GENERATION_SHA256")
    logical_mirror_present = logical_source.is_file()
    logical_mirror_sha256 = (
        sha256_file(logical_source) if logical_mirror_present else None
    )
    payload = torch.load(
        generation_source, map_location="cpu", weights_only=False
    )
    if payload.get("format") != B3_CHECKPOINT_FORMAT:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_B3_CHECKPOINT_FORMAT")
    assert_zero_locked_test_access(payload.get("locked_test_access_count"))
    if payload.get("output_contract") != [
        "U1",
        "U2",
        "U3",
        "LE11",
        "LE22",
        "LE33",
        "LE12",
        "LE13",
        "LE23",
    ]:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_B3_OUTPUT_CONTRACT")
    if (
        not isinstance(payload.get("identity"), Mapping)
        or b3_identity_sha256(payload["identity"])
        != payload.get("identity_sha256")
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_B3_IDENTITY")
    branch = frozen_plan_branch(plan, "CLEAN_B3_U_LE_V1")
    architecture = branch["architecture"]
    model = CleanB3ULE(
        node_dim=int(architecture["node_latent_dim"]),
        element_dim=int(architecture["element_latent_dim"]),
        macro_dim=int(architecture["macro_latent_dim"]),
        blocks=int(architecture["alternating_node_element_blocks"]),
        hidden_dim=int(architecture["hidden_dim"]),
        use_checkpointing=False,
    )
    model.load_state_dict(payload["model_state"], strict=True)
    total = sum(parameter.numel() for parameter in model.parameters())
    expected = int(architecture["parameter_count_expected"])
    if total != expected:
        raise RuntimeError(
            f"FAIL_CLEAN_STAGEC2_B3_PARAMETER_COUNT: {total} != {expected}"
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval().to(device)
    state_sha256 = module_state_sha256(model)
    return model, {
        "path": str(logical_source.resolve()),
        "logical_path": str(logical_source.resolve()),
        "logical_mirror_present": logical_mirror_present,
        "logical_mirror_sha256": logical_mirror_sha256,
        "logical_mirror_matches_generation": (
            logical_mirror_sha256 == checkpoint_sha256
            if logical_mirror_sha256 is not None
            else False
        ),
        "commit_manifest": committed["commit_manifest"],
        "commit_manifest_sha256": sha256_file(
            deny_protected_path(committed["commit_manifest"])
        ),
        "generation_path": str(generation_source.resolve()),
        "generation_id": committed["generation_id"],
        "generation_sha256": checkpoint_sha256,
        "legacy_single_file": False,
        "sha256": checkpoint_sha256,
        "state_sha256": state_sha256,
        "parameter_count": total,
        "requires_grad_parameter_count": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "checkpoint_epoch": int(payload.get("epoch", -1)),
        "checkpoint_best": payload.get("best", {}),
        "locked_test_access_count": 0,
    }


def build_c2_optimizer(
    model: CleanStageC2SDV,
) -> tuple[torch.optim.Optimizer, dict[str, Any]]:
    adapter_names = (
        "mat_embedding",
        "node_type_embedding",
        "macro_encoder",
        "adapter",
        "edge_blocks",
    )
    head_names = (
        "sdv14_graph_onset_head",
        "sdv14_node_active_head",
        "sdv14_positive_magnitude_head",
        "sdv15_graph_onset_head",
        "sdv15_node_active_head",
        "sdv15_severity_hotspot_head",
    )
    adapter = [
        parameter
        for name in adapter_names
        for parameter in getattr(model, name).parameters()
    ]
    heads = [
        parameter
        for name in head_names
        for parameter in getattr(model, name).parameters()
    ]
    if set(map(id, adapter)).intersection(map(id, heads)):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_OPTIMIZER_GROUP_OVERLAP")
    all_ids = {id(parameter) for parameter in model.parameters()}
    if set(map(id, adapter + heads)) != all_ids:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_OPTIMIZER_PARAMETER_COVERAGE")
    optimizer = torch.optim.AdamW(
        [
            {"params": adapter, "lr": ADAPTER_LR, "name": "adapter"},
            {"params": heads, "lr": HEAD_LR, "name": "heads"},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    return optimizer, {
        "optimizer": "AdamW",
        "adapter_lr": ADAPTER_LR,
        "head_lr": HEAD_LR,
        "weight_decay": WEIGHT_DECAY,
        "adapter_parameter_count": sum(value.numel() for value in adapter),
        "head_parameter_count": sum(value.numel() for value in heads),
    }


def assert_parent_not_in_optimizer(
    b3: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> None:
    parent_ids = {id(parameter) for parameter in b3.parameters()}
    optimizer_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    overlap = parent_ids.intersection(optimizer_ids)
    if overlap:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_B3_IN_OPTIMIZER")
    if any(parameter.requires_grad for parameter in b3.parameters()):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_B3_REQUIRES_GRAD")


def load_sequence_binding(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.mode != "formal":
        return None
    if (
        args.sequence_identity_manifest is None
        or args.sequence_branch_config is None
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_FORMAL_SEQUENCE_IDENTITY_REQUIRED")
    identity_path = deny_protected_path(args.sequence_identity_manifest)
    branch_path = deny_protected_path(args.sequence_branch_config)
    identity = load_json(identity_path)
    branch = load_json(branch_path)
    identity_sha256 = sha256_file(identity_path)
    if str(branch.get("branch", "")).lower() != "c2":
        raise RuntimeError("FAIL_CLEAN_STAGEC2_SEQUENCE_BRANCH")
    if (
        str(branch.get("sequence_identity_sha256", "")).upper()
        != identity_sha256
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_SEQUENCE_IDENTITY_HASH")
    if int(identity.get("locked_test_access_count", -1)) != 0 or int(
        branch.get("locked_test_access_count", -1)
    ) != 0:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_SEQUENCE_LOCKED_TEST_ACCESS")
    return {
        "sequence_identity_manifest": str(identity_path.resolve()),
        "sequence_identity_sha256": identity_sha256,
        "sequence_branch_config": str(branch_path.resolve()),
        "sequence_branch_config_sha256": sha256_file(branch_path),
    }


def build_frozen_config(
    *,
    args: argparse.Namespace,
    plan_path: Path,
    manifest_path: Path,
    scaler_manifest_path: Path,
    target_cache: FormalTrainTargetCache,
    b3_report: Mapping[str, Any],
    optimizer_report: Mapping[str, Any],
    sequence_binding: Mapping[str, Any] | None,
    amendment_v3: Mapping[str, Any],
    cuda_resume_v5: Mapping[str, Any],
    numerical_v6: Mapping[str, Any],
    release_identity_v7: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "format": CONFIG_FORMAT,
        "branch": "CLEAN_STAGE_C2_SEMANTIC_SDV_V1",
        "mode": args.mode,
        "seed": FORMAL_SEED,
        "architecture": {
            "b3_node_dim": 64,
            "b3_predicted_le_dim": 6,
            "b3_predicted_le_component_order": [
                "LE11",
                "LE22",
                "LE33",
                "LE12",
                "LE13",
                "LE23",
            ],
            "b3_predicted_le_detached": True,
            "b3_predicted_le_normalization_depth": 1,
            "b3_predicted_le_retransform": False,
            "node_geometry_dim": 9,
            "adapter_dim": 80,
            "macro_dim": 64,
            "hidden_dim": 112,
            "physical_edge_blocks": 3,
            "expected_parameter_count": EXPECTED_C2_PARAMETERS,
        },
        "parent": dict(b3_report),
        "data": {
            "manifest": str(manifest_path.resolve()),
            "manifest_sha256": sha256_file(manifest_path),
            "scaler_manifest": str(scaler_manifest_path.resolve()),
            "scaler_manifest_sha256": sha256_file(scaler_manifest_path),
            "target_cache": target_cache.contract_report(),
            "train_groups": 4080,
            "train_rows": 12240,
            "validation_groups": 510,
            "validation_rows": 1530,
            "augmentation": 0,
            "sample_cache_size": 0,
        },
        "training": {
            "epochs": FORMAL_EPOCHS,
            "graphs_per_epoch": FORMAL_GRAPHS_PER_EPOCH,
            "batch_size": 1,
            "amp": True,
            "grad_scaler_initial_scale": C2_GRAD_SCALER_INIT_SCALE,
            "grad_scaler_growth_interval": (
                C2_GRAD_SCALER_GROWTH_INTERVAL
            ),
            "physical_edge_message_accumulator_dtype": "float32",
            "gradient_clip": 1.0,
            "nonfinite_skip_rate_limit": NONFINITE_SKIP_RATE_LIMIT,
            "formal_validation_epochs": list(FORMAL_VALIDATION_EPOCHS),
            "formal_validation_distribution": "natural_510_groups_1530_rows",
            "scheduler": "CosineAnnealingLR_Tmax30",
            "formal_checkpoint_selection": FORMAL_SELECTION,
            "early_stopping": None,
            "early_stopping_min_delta": None,
            "activation_checkpointing": False,
            "resume_protocol": {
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
                "immediate_checkpoint_state_bitwise_exact": True,
                "next_cuda_step_numerical_equivalence": {
                    "policy": cuda_resume_v5["format"],
                    "policy_sha256": CUDA_RESUME_AMENDMENT_V5_SHA256,
                    **dict(
                        cuda_resume_v5[
                            "one_next_cuda_step_requirements"
                        ]
                    ),
                },
                "stagec2_parent_payload_policy": (
                    numerical_v6["checkpoint_resume_probe_contract"][
                        "shared_parent_payload"
                    ]
                ),
            },
            **dict(optimizer_report),
        },
        "targets": {
            "SDV14": "physical instantaneous; eps14=1e-8",
            "SDV15": "three-snapshot chronological per-node cummax; eps15=0.01",
            "resin_projected_mask": "native MatTag in {0,0.5}",
            "fiber_excluded": True,
            "no_damage_hotspot": "all zero; loss disabled",
        },
        "loss": {
            "implementation": "CleanStageC2Loss",
            "graph_balanced": True,
            "classification_and_ranking_dtype": "FP32",
            "pos_weight_source": "formal train target cache only",
            "pos_weight_cap": POS_WEIGHT_CAP,
            "maximum_ranking_nodes": MAXIMUM_RANKING_NODES,
            "ranking_node_selection_policy": (
                RANKING_NODE_SELECTION_POLICY
            ),
            "weights": dict(FROZEN_LOSS_WEIGHTS),
            "explicit_parameter_regularization": (
                "none in loss; AdamW weight_decay only"
            ),
        },
        "probability_thresholds": dict(PROBABILITY_THRESHOLDS),
        "plan_path": str(plan_path.resolve()),
        "plan_sha256": sha256_file(plan_path),
        "pre_formal_protocol_amendment_v3": {
            "path": str(AMENDMENT_V3.resolve()),
            "sha256": sha256_file(AMENDMENT_V3),
            "decision": amendment_v3["decision"],
        },
        "pre_formal_cuda_resume_equivalence_amendment_v5": {
            "path": str(CUDA_RESUME_AMENDMENT_V5.resolve()),
            "sha256": sha256_file(CUDA_RESUME_AMENDMENT_V5),
            "verdict": cuda_resume_v5["verdict"],
        },
        "pre_formal_stagec2_numerical_stability_amendment_v6": {
            "path": str(STAGEC2_NUMERICAL_AMENDMENT_V6.resolve()),
            "sha256": sha256_file(STAGEC2_NUMERICAL_AMENDMENT_V6),
            "verdict": numerical_v6["verdict"],
            "diagnostic_path": str(
                STAGEC2_NUMERICAL_DIAGNOSTIC_V6.resolve()
            ),
            "diagnostic_sha256": sha256_file(
                STAGEC2_NUMERICAL_DIAGNOSTIC_V6
            ),
        },
        "pre_formal_stagec2_release_identity_amendment_v7": {
            "path": str(
                STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7.resolve()
            ),
            "sha256": sha256_file(
                STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7
            ),
            "verdict": release_identity_v7["verdict"],
        },
        "formal_sequence_binding": (
            dict(sequence_binding) if sequence_binding is not None else None
        ),
        "validation_only": True,
        "test_allowed": False,
        "locked_test_access_count": 0,
    }


def ensure_frozen_config(path: Path, payload: Mapping[str, Any]) -> str:
    expected = canonical_json_bytes(payload)
    if path.is_file():
        observed = path.read_bytes()
        if observed != expected:
            raise RuntimeError("FAIL_CLEAN_STAGEC2_FROZEN_CONFIG_DRIFT")
    else:
        atomic_bytes(path, expected)
    checksum = sha256_file(path)
    atomic_bytes(
        path.with_name(path.name + ".sha256"),
        f"{checksum}  {path.name}\n".encode("ascii"),
    )
    return checksum


def row_lookup(rows: Any) -> dict[tuple[int, int], dict[str, Any]]:
    output: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows.to_dict(orient="records"):
        key = (int(row["split_group"]), int(row["frame_local_idx"]))
        if key in output:
            raise RuntimeError(f"duplicate manifest group/frame: {key}")
        output[key] = row
    return output


class StreamingBinaryHistogram:
    """Bounded-memory probability metrics for node-level health monitoring."""

    def __init__(self, bins: int = 4096) -> None:
        self.bins = int(bins)
        self.positive = np.zeros(self.bins, dtype=np.int64)
        self.negative = np.zeros(self.bins, dtype=np.int64)
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        probability = torch.sigmoid(logits.detach().float()).cpu().numpy().reshape(-1)
        truth = target.detach().bool().cpu().numpy().reshape(-1)
        index = np.minimum(
            (np.clip(probability, 0.0, 1.0) * self.bins).astype(np.int64),
            self.bins - 1,
        )
        self.positive += np.bincount(index[truth], minlength=self.bins)
        self.negative += np.bincount(index[~truth], minlength=self.bins)
        predicted = probability >= 0.5
        self.tp += int(np.sum(predicted & truth))
        self.fp += int(np.sum(predicted & ~truth))
        self.fn += int(np.sum(~predicted & truth))
        self.tn += int(np.sum(~predicted & ~truth))

    def metrics(self) -> dict[str, Any]:
        positive_count = int(self.positive.sum())
        negative_count = int(self.negative.sum())
        if positive_count:
            tp = np.cumsum(self.positive[::-1])
            fp = np.cumsum(self.negative[::-1])
            precision = tp / np.maximum(tp + fp, 1)
            recall = tp / positive_count
            previous = np.concatenate([[0.0], recall[:-1]])
            ap = float(np.sum((recall - previous) * precision))
        else:
            ap = None
        precision_05 = self.tp / max(self.tp + self.fp, 1)
        recall_05 = self.tp / max(self.tp + self.fn, 1)
        f1 = (
            2 * precision_05 * recall_05 / max(precision_05 + recall_05, 1.0e-30)
        )
        fpr = self.fp / max(self.fp + self.tn, 1)
        prevalence = positive_count / max(positive_count + negative_count, 1)
        return {
            "average_precision_approx_histogram_4096": ap,
            "ap_lift_approx_histogram_4096": (
                ap / prevalence if ap is not None and prevalence > 0 else None
            ),
            "average_precision_exact": False,
            "metric_role": "bounded_memory_training_health_only",
            "checkpoint_selection_uses_average_precision": False,
            "F1_at_0.5": float(f1),
            "precision_at_0.5": float(precision_05),
            "recall_at_0.5": float(recall_05),
            "FPR_at_0.5": float(fpr),
            "positive_count": positive_count,
            "negative_count": negative_count,
            "prevalence": float(prevalence),
            "TP": int(self.tp),
            "FP": int(self.fp),
            "FN": int(self.fn),
            "TN": int(self.tn),
        }


def _ndcg_at_budget(scores: np.ndarray, relevance: np.ndarray, budget: int) -> float:
    if budget <= 0 or not np.any(relevance > 0):
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")[:budget]
    gains = relevance[order]
    discount = 1.0 / np.log2(np.arange(len(order)) + 2.0)
    dcg = float(np.sum(gains * discount))
    ideal = np.sort(relevance)[::-1][:budget]
    idcg = float(np.sum(ideal * discount[: len(ideal)]))
    return dcg / idcg if idcg > 0 else float("nan")


@torch.no_grad()
def full_validation(
    *,
    b3: CleanB3ULE,
    model: CleanStageC2SDV,
    loss_fn: CleanStageC2Loss,
    bridge: CleanV21Factory,
    validation_rows: Any,
    device: torch.device,
    amp: bool,
    max_groups: int | None = None,
) -> dict[str, Any]:
    b3.eval()
    model.eval()
    grouped = list(validation_rows.groupby("split_group", sort=True))
    if max_groups is not None:
        grouped = grouped[: int(max_groups)]
    branch_sums: defaultdict[str, float] = defaultdict(float)
    graph_count = 0
    histograms = {
        "sdv14_graph_onset_frame_row": StreamingBinaryHistogram(),
        "sdv14_node_active_native_resin": StreamingBinaryHistogram(),
        "sdv15_graph_onset_frame_row": StreamingBinaryHistogram(),
        "sdv15_node_active_native_resin": StreamingBinaryHistogram(),
    }
    hotspot_recall: list[float] = []
    hotspot_precision: list[float] = []
    hotspot_iou: list[float] = []
    hotspot_binary_ndcg: list[float] = []
    severity_continuous_ndcg: list[float] = []
    invalid_count = 0
    graph14_health = StreamingComponentHealth(
        ("SDV14_graph_onset_logit",)
    )
    graph15_health = StreamingComponentHealth(
        ("SDV15_graph_onset_logit",)
    )
    node14_health = StreamingComponentHealth(
        (
            "SDV14_node_active_logit",
            "SDV14_positive_magnitude",
            "SDV14_continuous",
        )
    )
    node15_health = StreamingComponentHealth(
        (
            "SDV15_node_active_logit",
            "SDV15_hotspot_score",
        )
    )
    sdv14_main_fiber_max_abs = 0.0
    sdv15_main_fiber_max_abs = 0.0
    auxiliary_fiber_raw_finite = True
    native_fiber_node_count = 0
    start = time.perf_counter()
    for group_id, rows in grouped:
        ordered = rows.sort_values("frame_local_idx", kind="mergesort")
        cpu_samples = [bridge.get(row) for row in ordered.to_dict(orient="records")]
        targets = build_validation_group_targets(cpu_samples, device=device)
        for state, (cpu_sample, target) in enumerate(zip(cpu_samples, targets)):
            sample = cpu_sample.to(device)
            with autocast_context(device, amp):
                parent_output = b3(sample.graph)
                output = model(
                    parent_output["node_h"],
                    parent_output["LE_node_norm"],
                    sample.graph,
                )
            result = loss_fn(output, target)
            for name, value in result.items():
                if name.startswith("loss_") and torch.is_tensor(value):
                    branch_sums[name] += float(value.detach().cpu())
            resin = target["resin_projected_mask"].bool()
            fiber = ~resin
            z14 = target["sdv14_active"].bool()
            z15 = target["sdv15_active"].bool()
            graph14_health.update(output["sdv14_graph_onset_logit"])
            graph15_health.update(output["sdv15_graph_onset_logit"])
            node14_health.update(
                torch.cat(
                    [
                        output["sdv14_node_active_logit"].reshape(-1, 1),
                        output["sdv14_positive_magnitude"].reshape(-1, 1),
                        output["sdv14_continuous"].reshape(-1, 1),
                    ],
                    dim=1,
                )[resin]
            )
            node15_health.update(
                torch.cat(
                    [
                        output["sdv15_node_active_logit"].reshape(-1, 1),
                        output["sdv15_severity_hotspot_score"].reshape(
                            -1, 1
                        ),
                    ],
                    dim=1,
                )[resin]
            )
            raw_sdv14 = output["sdv14_continuous"].reshape(-1)
            raw_sdv15 = torch.sigmoid(
                output["sdv15_node_active_logit"].reshape(-1)
            )
            deployment_sdv14 = torch.where(
                resin, raw_sdv14, torch.zeros_like(raw_sdv14)
            )
            deployment_sdv15 = torch.where(
                resin, raw_sdv15, torch.zeros_like(raw_sdv15)
            )
            if bool(fiber.any()):
                native_fiber_node_count += int(fiber.sum().cpu())
                sdv14_main_fiber_max_abs = max(
                    sdv14_main_fiber_max_abs,
                    float(deployment_sdv14[fiber].abs().max().cpu()),
                )
                sdv15_main_fiber_max_abs = max(
                    sdv15_main_fiber_max_abs,
                    float(deployment_sdv15[fiber].abs().max().cpu()),
                )
                auxiliary_fiber_raw_finite = (
                    auxiliary_fiber_raw_finite
                    and bool(torch.isfinite(raw_sdv14[fiber]).all())
                    and bool(torch.isfinite(raw_sdv15[fiber]).all())
                    and bool(
                        torch.isfinite(
                            output["sdv15_severity_hotspot_score"]
                            .reshape(-1)[fiber]
                        ).all()
                    )
                )
            histograms["sdv14_graph_onset_frame_row"].update(
                output["sdv14_graph_onset_logit"],
                torch.tensor([bool(z14.any())], device=device),
            )
            histograms["sdv14_node_active_native_resin"].update(
                output["sdv14_node_active_logit"].reshape(-1)[resin],
                z14[resin],
            )
            histograms["sdv15_graph_onset_frame_row"].update(
                output["sdv15_graph_onset_logit"],
                torch.tensor([bool(z15.any())], device=device),
            )
            histograms["sdv15_node_active_native_resin"].update(
                output["sdv15_node_active_logit"].reshape(-1)[resin],
                z15[resin],
            )
            if bool(z15.any()):
                resin_indices = torch.nonzero(resin, as_tuple=False).reshape(-1)
                budget = int(math.ceil(0.05 * len(resin_indices)))
                scores = (
                    output["sdv15_severity_hotspot_score"]
                    .reshape(-1)[resin_indices]
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                )
                true_hotspot = (
                    target["sdv15_true_hotspot"][resin_indices]
                    .detach()
                    .bool()
                    .cpu()
                    .numpy()
                )
                severity = (
                    target["sdv15_physical_three_snapshot_envelope"][
                        resin_indices
                    ]
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                )
                predicted = np.zeros_like(true_hotspot, dtype=bool)
                order = np.argsort(-scores, kind="mergesort")[:budget]
                predicted[order] = True
                intersection = int(np.sum(predicted & true_hotspot))
                union = int(np.sum(predicted | true_hotspot))
                hotspot_recall.append(
                    intersection / max(int(true_hotspot.sum()), 1)
                )
                hotspot_precision.append(intersection / max(int(predicted.sum()), 1))
                hotspot_iou.append(intersection / max(union, 1))
                hotspot_binary_ndcg.append(
                    _ndcg_at_budget(
                        scores, true_hotspot.astype(np.float64), budget
                    )
                )
                severity_continuous_ndcg.append(
                    _ndcg_at_budget(scores, severity, budget)
                )
            if not all(
                bool(torch.isfinite(value).all())
                for value in output.values()
                if torch.is_tensor(value)
            ):
                invalid_count += 1
            graph_count += 1
            del sample, output, parent_output, result
    if graph_count != 3 * len(grouped):
        raise RuntimeError("formal Stage C2 validation row count changed")
    prediction_component_health = {
        **graph14_health.report(),
        **graph15_health.report(),
        **node14_health.report(),
        **node15_health.report(),
    }
    if not all(
        row["finite"] is True and row["noncollapsed"] is True
        for row in prediction_component_health.values()
    ):
        raise RuntimeError(
            "FAIL_CLEAN_STAGEC2_FORMAL_VALIDATION_HEAD_COLLAPSE"
        )
    main_field_fiber_hard_zero_gate = bool(
        native_fiber_node_count > 0
        and sdv14_main_fiber_max_abs == 0.0
        and sdv15_main_fiber_max_abs == 0.0
    )
    auxiliary_fiber_na_gate = bool(
        native_fiber_node_count > 0 and auxiliary_fiber_raw_finite
    )
    if not main_field_fiber_hard_zero_gate or not auxiliary_fiber_na_gate:
        raise RuntimeError(
            "FAIL_CLEAN_STAGEC2_FORMAL_VALIDATION_FIBER_SCOPE"
        )
    result: dict[str, Any] = {
        "validation_scope": "ORIGINAL_NATURAL_VALIDATION_ONLY",
        "source_group_count": len(grouped),
        "row_count": graph_count,
        "invalid_nan_inf_count": invalid_count,
        "finite": bool(
            invalid_count == 0
            and all(math.isfinite(float(value)) for value in branch_sums.values())
        ),
        "prediction_component_health": prediction_component_health,
        "all_prediction_components_noncollapsed": True,
        "deployment_scope": {
            "resin_projected_definition": (
                "native_mat_category_in_{0,1}"
            ),
            "fiber_core_definition": "native_mat_category_equals_2",
            "native_fiber_node_count": native_fiber_node_count,
            "main_field": {
                "SDV14_fiber_policy": "DETERMINISTIC_HARD_ZERO",
                "SDV15_fiber_policy": "DETERMINISTIC_HARD_ZERO",
                "SDV14_fiber_max_abs": sdv14_main_fiber_max_abs,
                "SDV15_fiber_max_abs": sdv15_main_fiber_max_abs,
                "fiber_values_are_exact_zero": (
                    main_field_fiber_hard_zero_gate
                ),
            },
            "auxiliary_fiber": {
                "status": "NA_OUTSIDE_RESIN_PROJECTED_SCOPE",
                "scientific_value": None,
                "included_in_metrics": False,
                "raw_values_retained_for_finite_audit_only": True,
                "raw_values_finite": auxiliary_fiber_raw_finite,
            },
        },
        "main_field_fiber_hard_zero_gate": (
            main_field_fiber_hard_zero_gate
        ),
        "auxiliary_fiber_na_gate": auxiliary_fiber_na_gate,
        "loss": {
            name: value / graph_count for name, value in sorted(branch_sums.items())
        },
        "formal_metric_unit_contract": {
            "graph_onset_unit": "frame_row",
            "graph_onset_frame_row_count": graph_count,
            "source_group_count": len(grouped),
            "node_classification_scope": "native_resin_nodes_per_frame_row",
            "source_group_trajectory_summary_in_this_health_report": False,
            "average_precision": (
                "approximate_4096_bin_histogram_for_training_health_only"
            ),
            "checkpoint_selection": "mean_formal_validation_loss_only",
            "hotspot_unit": "damage_positive_frame_row",
            "hotspot_budget": "ceil(0.05 * native_resin_node_count_per_frame_row)",
        },
        "classification_approximate_training_health": {
            name: histogram.metrics() for name, histogram in histograms.items()
        },
        "hotspot_damage_positive_frame_row_count": len(hotspot_recall),
        "hotspot_damage_positive_frame_row_metrics": {
            "hotspot_recall_mean": (
                float(np.mean(hotspot_recall)) if hotspot_recall else None
            ),
            "hotspot_precision_mean": (
                float(np.mean(hotspot_precision)) if hotspot_precision else None
            ),
            "hotspot_IoU_mean": (
                float(np.mean(hotspot_iou)) if hotspot_iou else None
            ),
            "SDV15_hotspot_NDCG_binary_at_5pct_mean": (
                float(np.nanmean(hotspot_binary_ndcg))
                if hotspot_binary_ndcg
                else None
            ),
            "SDV15_severity_NDCG_continuous_at_5pct_mean": (
                float(np.nanmean(severity_continuous_ndcg))
                if severity_continuous_ndcg
                else None
            ),
        },
        "elapsed_seconds": time.perf_counter() - start,
        "sample_cache_size": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    model.train()
    return result


def gradient_is_finite(model: torch.nn.Module) -> bool:
    for parameter in model.parameters():
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
            return False
    return True


def lower_grad_scaler(grad_scaler: Any) -> None:
    if not grad_scaler.is_enabled():
        return
    current = float(grad_scaler.get_scale())
    grad_scaler.update(new_scale=max(current / 2.0, 1.0))


def branch_gradient_norms(model: torch.nn.Module) -> dict[str, float]:
    """Finite L2 gradient norms for every semantic output module."""

    prefixes = {
        "sdv14_graph_onset": "sdv14_graph_onset_head",
        "sdv14_node_active": "sdv14_node_active_head",
        "sdv14_positive_magnitude": "sdv14_positive_magnitude_head",
        "sdv15_graph_onset": "sdv15_graph_onset_head",
        "sdv15_node_active": "sdv15_node_active_head",
        "sdv15_ranking_hotspot": "sdv15_severity_hotspot_head",
    }
    squared = {name: 0.0 for name in prefixes}
    seen = {name: 0 for name in prefixes}
    for parameter_name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        for branch, prefix in prefixes.items():
            if parameter_name.startswith(prefix):
                value = parameter.grad.detach().float()
                squared[branch] += float(torch.sum(value * value).cpu())
                seen[branch] += 1
    result: dict[str, float] = {}
    for branch in prefixes:
        result[branch] = float(math.sqrt(squared[branch]))
        if seen[branch] == 0:
            result[branch] = 0.0
    return result


def parent_node_h_health(node_h: torch.Tensor) -> dict[str, Any]:
    """Detect a collapsed frozen B3 latent before Stage C2 is trained."""

    value = node_h.detach().float()
    if value.ndim != 2 or value.shape[0] <= 0 or value.shape[1] <= 0:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_PARENT_NODE_H_SHAPE")
    finite = bool(torch.isfinite(value).all())
    if finite:
        per_channel_std = value.std(dim=0, unbiased=False)
        global_std = float(value.std(unbiased=False).cpu())
        active_threshold = max(1.0e-8, global_std * 1.0e-4)
        active_channel_count = int(
            (per_channel_std > active_threshold).sum().cpu()
        )
        channel_count = int(value.shape[1])
        required_active_channels = max(1, math.ceil(channel_count / 2))
        collapse_gate = bool(
            global_std > 1.0e-8
            and active_channel_count >= required_active_channels
        )
        std_values = [float(item) for item in per_channel_std.cpu().tolist()]
    else:
        global_std = float("nan")
        active_threshold = 1.0e-8
        active_channel_count = 0
        channel_count = int(value.shape[1])
        required_active_channels = max(1, math.ceil(channel_count / 2))
        collapse_gate = False
        std_values = []
    return {
        "finite": finite,
        "node_count": int(value.shape[0]),
        "channel_count": channel_count,
        "per_channel_std": std_values,
        "global_std": global_std,
        "active_threshold": active_threshold,
        "active_channel_count": active_channel_count,
        "required_active_channels": required_active_channels,
        "active_channel_fraction": (
            active_channel_count / channel_count if channel_count else 0.0
        ),
        "collapse_gate": collapse_gate,
    }


def stagec2_preflight_output_audit(
    output: Mapping[str, torch.Tensor],
    graph: Any,
) -> dict[str, Any]:
    """Audit task-head response and the frozen resin/fiber deployment scope.

    Raw logits remain finite on all nodes for engineering diagnostics.  They
    are *not* scientific predictions on native fiber nodes: deployment SDV14
    and SDV15 are hard-zero there and auxiliary fiber values are explicitly
    represented as NA in the report, never promoted to the main field.
    """

    mat_category = graph.mat_category.detach().long().reshape(-1)
    resin = mat_category < 2
    fiber = mat_category == 2
    if not bool(resin.any()) or not bool(fiber.any()):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_PREFLIGHT_NATIVE_PHASE_COVERAGE")

    node_count = int(mat_category.numel())
    node_keys = (
        "sdv14_node_active_logit",
        "sdv14_positive_magnitude",
        "sdv14_continuous",
        "sdv15_node_active_logit",
        "sdv15_severity_hotspot_score",
    )
    graph_keys = (
        "sdv14_graph_onset_logit",
        "sdv15_graph_onset_logit",
    )
    head_health: dict[str, Any] = {}
    for name in node_keys:
        value = output[name].detach().float().reshape(-1)
        if value.numel() != node_count:
            raise RuntimeError(
                f"FAIL_CLEAN_STAGEC2_PREFLIGHT_OUTPUT_SHAPE: {name}"
            )
        selected = value[resin]
        finite = bool(torch.isfinite(selected).all())
        std = float(selected.std(unbiased=False).cpu()) if finite else float("nan")
        dynamic_range = (
            float((selected.max() - selected.min()).cpu())
            if finite
            else float("nan")
        )
        head_health[name] = {
            "kind": "node_resin_field",
            "finite": finite,
            "resin_node_count": int(selected.numel()),
            "resin_spatial_std": std,
            "resin_spatial_range": dynamic_range,
            "minimum_std_required": PREFLIGHT_OUTPUT_STD_FLOOR,
            "spatial_noncollapse": bool(
                finite
                and std > PREFLIGHT_OUTPUT_STD_FLOOR
                and dynamic_range > PREFLIGHT_OUTPUT_STD_FLOOR
            ),
            "mean": float(selected.mean().cpu()) if finite else None,
        }
    for name in graph_keys:
        value = output[name].detach().float().reshape(-1)
        finite = bool(value.numel() == 1 and torch.isfinite(value).all())
        head_health[name] = {
            "kind": "graph_scalar",
            "finite": finite,
            "value": float(value[0].cpu()) if finite else None,
            "training_response_checked_separately": True,
        }

    sdv14_raw = output["sdv14_continuous"].detach().float().reshape(-1)
    sdv15_raw_probability = torch.sigmoid(
        output["sdv15_node_active_logit"].detach().float().reshape(-1)
    )
    deployment_sdv14 = torch.where(
        resin, sdv14_raw, torch.zeros_like(sdv14_raw)
    )
    deployment_sdv15 = torch.where(
        resin, sdv15_raw_probability, torch.zeros_like(sdv15_raw_probability)
    )
    main14_fiber_max = float(deployment_sdv14[fiber].abs().max().cpu())
    main15_fiber_max = float(deployment_sdv15[fiber].abs().max().cpu())
    deployment_scope = {
        "resin_projected_definition": "native_mat_category_in_{0,1}",
        "fiber_core_definition": "native_mat_category_equals_2",
        "resin_node_count": int(resin.sum().cpu()),
        "fiber_node_count": int(fiber.sum().cpu()),
        "main_field": {
            "SDV14_fiber_policy": "DETERMINISTIC_HARD_ZERO",
            "SDV15_fiber_policy": "DETERMINISTIC_HARD_ZERO",
            "SDV14_fiber_max_abs": main14_fiber_max,
            "SDV15_fiber_max_abs": main15_fiber_max,
            "fiber_values_are_exact_zero": bool(
                main14_fiber_max == 0.0 and main15_fiber_max == 0.0
            ),
        },
        "auxiliary_fiber": {
            "status": "NA_OUTSIDE_RESIN_PROJECTED_SCOPE",
            "scientific_value": None,
            "included_in_metrics": False,
            "raw_values_retained_for_finite_audit_only": True,
            "raw_SDV14_max_abs": float(sdv14_raw[fiber].abs().max().cpu()),
            "raw_SDV15_probability_max": float(
                sdv15_raw_probability[fiber].max().cpu()
            ),
            "raw_SDV15_hotspot_score_max_abs": float(
                output["sdv15_severity_hotspot_score"]
                .detach()
                .float()
                .reshape(-1)[fiber]
                .abs()
                .max()
                .cpu()
            ),
        },
    }
    return {
        "head_health": head_health,
        "all_heads_finite": all(
            row["finite"] for row in head_health.values()
        ),
        "all_node_heads_spatially_noncollapsed": all(
            row["spatial_noncollapse"]
            for row in head_health.values()
            if row["kind"] == "node_resin_field"
        ),
        "deployment_scope": deployment_scope,
        "main_field_fiber_hard_zero_gate": deployment_scope["main_field"][
            "fiber_values_are_exact_zero"
        ],
        "auxiliary_fiber_na_gate": (
            deployment_scope["auxiliary_fiber"]["status"]
            == "NA_OUTSIDE_RESIN_PROJECTED_SCOPE"
            and deployment_scope["auxiliary_fiber"]["scientific_value"] is None
            and deployment_scope["auxiliary_fiber"]["included_in_metrics"]
            is False
        ),
    }


def stagec2_preflight_output_scope_gate(
    *,
    step_results: Sequence[Mapping[str, Any]],
    output_audits: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Apply non-collapse checks in the task scope where each head is trained.

    The SDV14 positive-magnitude head is intentionally initialized close to
    zero.  Under FP16 its pre-update field can be exactly constant, and clean
    graphs do not train that conditional head at all.  Every output is still
    required to be finite and correctly scoped on every request.  Spatial
    non-collapse for the conditional magnitude is required after at least one
    successful positive-magnitude update and on a positive-target request.
    """

    successful = [
        (result, audit)
        for result, audit in zip(step_results, output_audits)
        if result.get("success") is True
    ]
    if len(successful) != len(output_audits) or not successful:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_PREFLIGHT_OUTPUT_AUDIT_COUNT")
    per_request_scope = []
    conditional_observations = []
    positive_update_seen = False
    for result, audit in successful:
        heads = audit.get("head_health") or {}
        unconditional_rows = [
            row
            for name, row in heads.items()
            if row.get("kind") == "node_resin_field"
            and name != "sdv14_positive_magnitude"
        ]
        unconditional_gate = bool(
            unconditional_rows
            and all(
                row.get("spatial_noncollapse") is True
                for row in unconditional_rows
            )
        )
        scope_gate = bool(
            audit.get("all_heads_finite") is True
            and audit.get("main_field_fiber_hard_zero_gate") is True
            and audit.get("auxiliary_fiber_na_gate") is True
            and unconditional_gate
        )
        positive_count = int(
            (result.get("counts") or {}).get(
                "sdv14_positive_node_count", 0
            )
        )
        magnitude = heads.get("sdv14_positive_magnitude") or {}
        if positive_update_seen and positive_count > 0:
            conditional_observations.append(
                {
                    "source_group_id": result.get("source_group_id"),
                    "frame_local_idx": result.get("frame_local_idx"),
                    "positive_node_count": positive_count,
                    "resin_spatial_std": magnitude.get(
                        "resin_spatial_std"
                    ),
                    "resin_spatial_range": magnitude.get(
                        "resin_spatial_range"
                    ),
                    "spatial_noncollapse": magnitude.get(
                        "spatial_noncollapse"
                    )
                    is True,
                }
            )
        per_request_scope.append(
            {
                "source_group_id": result.get("source_group_id"),
                "frame_local_idx": result.get("frame_local_idx"),
                "all_heads_finite": audit.get("all_heads_finite") is True,
                "unconditional_node_head_noncollapse": unconditional_gate,
                "main_field_fiber_hard_zero": (
                    audit.get("main_field_fiber_hard_zero_gate") is True
                ),
                "auxiliary_fiber_na": (
                    audit.get("auxiliary_fiber_na_gate") is True
                ),
                "passed": scope_gate,
            }
        )
        if (
            positive_count > 0
            and float(
                (result.get("semantic_branch_gradient_norms") or {}).get(
                    "sdv14_positive_magnitude", 0.0
                )
            )
            > 0.0
        ):
            positive_update_seen = True
    conditional_gate = bool(
        conditional_observations
        and any(
            row["spatial_noncollapse"]
            for row in conditional_observations
        )
    )
    return {
        "policy": (
            "UNCONDITIONAL_EVERY_REQUEST_AND_CONDITIONAL_"
            "POSITIVE_AFTER_UPDATE_V1"
        ),
        "per_request_scope": per_request_scope,
        "all_request_scope_gates_passed": all(
            row["passed"] for row in per_request_scope
        ),
        "positive_magnitude_update_seen": positive_update_seen,
        "conditional_magnitude_observations": conditional_observations,
        "conditional_magnitude_noncollapse_gate": conditional_gate,
        "passed": bool(
            all(row["passed"] for row in per_request_scope)
            and conditional_gate
        ),
    }


def stagec2_preflight_loss_response(
    step_results: Sequence[Mapping[str, Any]],
    *,
    minimum_reduction: float = PREFLIGHT_BRANCH_MIN_REDUCTION,
) -> dict[str, Any]:
    """Require every active loss branch on the fixed graph to respond."""

    successful = [row for row in step_results if row.get("success") is True]
    if len(successful) < 2:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_PREFLIGHT_LOSS_RESPONSE_STEPS")
    initial_losses = dict(successful[0].get("losses") or {})
    branch_status = dict(successful[0].get("branch_status") or {})
    active_loss_names = ["loss_total"]
    for branch, status in sorted(branch_status.items()):
        if str(status).startswith("NA_"):
            continue
        active_loss_names.append(f"loss_{branch}")
    rows: dict[str, Any] = {}
    for name in active_loss_names:
        values = [
            float((row.get("losses") or {})[name])
            for row in successful
        ]
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError(
                f"FAIL_CLEAN_STAGEC2_PREFLIGHT_BRANCH_LOSS_NONFINITE: {name}"
            )
        if values[0] <= 0.0:
            raise RuntimeError(
                f"FAIL_CLEAN_STAGEC2_PREFLIGHT_BRANCH_LOSS_NONPOSITIVE: {name}"
            )
        best_index = min(range(len(values)), key=values.__getitem__)
        best = values[best_index]
        reduction = (values[0] - best) / values[0]
        rows[name] = {
            "initial_loss": values[0],
            "final_observed_loss": values[-1],
            "best_loss": best,
            "best_step_index": int(best_index),
            "best_loss_reduction_fraction": float(reduction),
            "minimum_required_reduction_fraction": float(minimum_reduction),
            "passed": bool(reduction >= float(minimum_reduction)),
        }
    return {
        "active_loss_names": active_loss_names,
        "minimum_required_reduction_fraction": float(minimum_reduction),
        "branches": rows,
        "all_active_branches_passed": all(
            row["passed"] for row in rows.values()
        ),
        "gate_frozen_before_run": True,
    }


def stagec2_preflight_head_response(
    first: Mapping[str, Any],
    last: Mapping[str, Any],
) -> dict[str, Any]:
    """Combine spatial non-collapse with graph-logit training response."""

    first_heads = first["head_health"]
    last_heads = last["head_health"]
    if set(first_heads) != set(last_heads):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_PREFLIGHT_HEAD_KEY_DRIFT")
    rows: dict[str, Any] = {}
    for name in sorted(first_heads):
        before = first_heads[name]
        after = last_heads[name]
        if before["kind"] != after["kind"]:
            raise RuntimeError(
                f"FAIL_CLEAN_STAGEC2_PREFLIGHT_HEAD_KIND_DRIFT: {name}"
            )
        if after["kind"] == "graph_scalar":
            change = abs(float(after["value"]) - float(before["value"]))
            passed = bool(
                before["finite"]
                and after["finite"]
                and change > PREFLIGHT_GRAPH_LOGIT_CHANGE_FLOOR
            )
            rows[name] = {
                "kind": "graph_scalar",
                "initial_value": before["value"],
                "final_observed_value": after["value"],
                "absolute_change": change,
                "minimum_change_required": (
                    PREFLIGHT_GRAPH_LOGIT_CHANGE_FLOOR
                ),
                "passed": passed,
            }
        else:
            rows[name] = {
                "kind": "node_resin_field",
                "initial_spatial_std": before["resin_spatial_std"],
                "final_spatial_std": after["resin_spatial_std"],
                "final_spatial_range": after["resin_spatial_range"],
                "minimum_std_required": PREFLIGHT_OUTPUT_STD_FLOOR,
                "passed": bool(after["spatial_noncollapse"]),
            }
    return {
        "heads": rows,
        "all_heads_passed": all(row["passed"] for row in rows.values()),
        "graph_logit_change_floor": PREFLIGHT_GRAPH_LOGIT_CHANGE_FLOOR,
        "node_output_std_floor": PREFLIGHT_OUTPUT_STD_FLOOR,
        "gate_frozen_before_run": True,
    }


def optimizer_step_with_amp_accounting(
    *,
    grad_scaler: Any,
    optimizer: torch.optim.Optimizer,
) -> dict[str, Any]:
    """Return whether ``GradScaler.step`` actually applied an optimizer step.

    PyTorch silently skips ``optimizer.step`` when unscaled gradients contain
    an overflow.  The authoritative indication is a decrease in GradScaler's
    scale after ``update``; treating every call to ``step`` as successful
    would under-report skipped optimizer steps.
    """

    scale_before = float(grad_scaler.get_scale())
    grad_scaler.step(optimizer)
    grad_scaler.update()
    scale_after = float(grad_scaler.get_scale())
    return {
        "step_applied": bool(scale_after >= scale_before),
        "amp_overflow_step_skipped": bool(scale_after < scale_before),
        "grad_scaler_scale_before_step": scale_before,
        "grad_scaler_scale_after_step": scale_after,
    }


def c2_loss_precision_equivalence(
    *,
    row: Mapping[str, Any],
    source_group_id: int,
    frame_local_idx: int,
    bridge: CleanV21Factory,
    target_cache: FormalTrainTargetCache,
    b3: CleanB3ULE,
    model: CleanStageC2SDV,
    loss_fn: CleanStageC2Loss,
    device: torch.device,
    relative_tolerance: float = 0.05,
    absolute_tolerance: float = 1.0e-6,
) -> dict[str, Any]:
    """Check C2 FP32 loss reduction and AMP-forward equivalence."""

    sample = bridge.get(row).to(device)
    target = target_cache.get(
        source_group_id,
        frame_local_idx,
        graph=sample.graph,
        device=device,
    )
    b3.eval()
    model.eval()
    values: dict[str, float] = {}
    dtypes: dict[str, str] = {}
    with torch.no_grad():
        for name, enabled in (
            ("fp32", False),
            ("amp", device.type == "cuda"),
        ):
            with autocast_context(device, enabled):
                parent_output = b3(sample.graph)
                output = model(
                    parent_output["node_h"],
                    parent_output["LE_node_norm"],
                    sample.graph,
                )
            result = loss_fn(output, target)
            loss = result["loss_total"]
            if not bool(torch.isfinite(loss)) or loss.dtype != torch.float32:
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_LOSS_REDUCTION_NOT_FINITE_FP32"
                )
            values[name] = float(loss.detach().cpu())
            dtypes[name] = str(loss.dtype)
    absolute = abs(values["amp"] - values["fp32"])
    relative = absolute / max(abs(values["fp32"]), 1.0e-12)
    passed = bool(
        absolute <= absolute_tolerance or relative <= relative_tolerance
    )
    if not passed:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_FP32_AMP_LOSS_EQUIVALENCE")
    model.train()
    return {
        "loss_reduction_dtype_fp32": dtypes["fp32"],
        "loss_reduction_dtype_amp": dtypes["amp"],
        "fp32_loss": values["fp32"],
        "amp_loss": values["amp"],
        "absolute_difference": absolute,
        "relative_difference": relative,
        "absolute_tolerance": absolute_tolerance,
        "relative_tolerance": relative_tolerance,
        "passed": passed,
    }


def train_one_request(
    *,
    row: Mapping[str, Any],
    source_group_id: int,
    frame_local_idx: int,
    bridge: CleanV21Factory,
    target_cache: FormalTrainTargetCache,
    b3: CleanB3ULE,
    model: CleanStageC2SDV,
    loss_fn: CleanStageC2Loss,
    optimizer: torch.optim.Optimizer,
    grad_scaler: Any,
    device: torch.device,
    amp: bool,
    collect_preflight_sentinels: bool = False,
    parent_output_override: Mapping[str, Tensor] | None = None,
) -> dict[str, Any]:
    optimizer.zero_grad(set_to_none=True)
    sample = bridge.get(row).to(device)
    target = target_cache.get(
        source_group_id,
        frame_local_idx,
        graph=sample.graph,
        device=device,
    )
    try:
        if parent_output_override is None:
            with torch.no_grad(), autocast_context(device, amp):
                parent_output = b3(sample.graph)
        else:
            if set(parent_output_override) != {"node_h", "LE_node_norm"}:
                raise FloatingPointError(
                    "FAIL_CLEAN_STAGEC2_SHARED_PARENT_PAYLOAD_KEYS"
                )
            parent_output = {
                name: value.detach()
                for name, value in parent_output_override.items()
            }
            if (
                parent_output["node_h"].shape[0]
                != sample.graph.node_continuous.shape[0]
                or parent_output["LE_node_norm"].shape
                != (sample.graph.node_continuous.shape[0], 6)
                or not bool(torch.isfinite(parent_output["node_h"]).all())
                or not bool(
                    torch.isfinite(parent_output["LE_node_norm"]).all()
                )
            ):
                raise FloatingPointError(
                    "FAIL_CLEAN_STAGEC2_SHARED_PARENT_PAYLOAD_CONTRACT"
                )
        latent_health = parent_node_h_health(parent_output["node_h"])
        if latent_health["collapse_gate"] is not True:
            raise FloatingPointError(
                "FAIL_CLEAN_STAGEC2_PARENT_NODE_H_COLLAPSE"
            )
        with autocast_context(device, amp):
            output = model(
                parent_output["node_h"],
                parent_output["LE_node_norm"],
                sample.graph,
            )
        preflight_output_audit = (
            stagec2_preflight_output_audit(output, sample.graph)
            if collect_preflight_sentinels
            else None
        )
        loss_result = loss_fn(output, target)
        loss = loss_result["loss_total"]
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite clean Stage C2 loss")
        grad_scaler.scale(loss).backward()
        grad_scaler.unscale_(optimizer)
        if not gradient_is_finite(model):
            optimizer.zero_grad(set_to_none=True)
            lower_grad_scaler(grad_scaler)
            return {
                "success": False,
                "skip_reason": "NONFINITE_GRADIENT",
                "loss_total": float(loss.detach().cpu()),
            }
        semantic_gradient_norms = branch_gradient_norms(model)
        if not all(
            math.isfinite(value)
            for value in semantic_gradient_norms.values()
        ):
            optimizer.zero_grad(set_to_none=True)
            lower_grad_scaler(grad_scaler)
            return {
                "success": False,
                "skip_reason": "NONFINITE_SEMANTIC_BRANCH_GRADIENT",
                "loss_total": float(loss.detach().cpu()),
            }
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )
        if not bool(torch.isfinite(gradient_norm)):
            optimizer.zero_grad(set_to_none=True)
            lower_grad_scaler(grad_scaler)
            return {
                "success": False,
                "skip_reason": "NONFINITE_GRADIENT_NORM",
                "loss_total": float(loss.detach().cpu()),
            }
        step_audit = optimizer_step_with_amp_accounting(
            grad_scaler=grad_scaler,
            optimizer=optimizer,
        )
        scale_before_step = step_audit[
            "grad_scaler_scale_before_step"
        ]
        scale_after_step = step_audit["grad_scaler_scale_after_step"]
        if step_audit["amp_overflow_step_skipped"]:
            optimizer.zero_grad(set_to_none=True)
            return {
                "success": False,
                "skip_reason": "AMP_OVERFLOW_STEP_SKIPPED",
                "loss_total": float(loss.detach().cpu()),
                "grad_scaler_scale_before_step": scale_before_step,
                "grad_scaler_scale_after_step": scale_after_step,
                "parent_node_h_health": latent_health,
            }
        return {
            "success": True,
            "loss_total": float(loss.detach().cpu()),
            "gradient_norm_before_clip": float(gradient_norm.detach().cpu()),
            "losses": {
                name: float(value.detach().cpu())
                for name, value in loss_result.items()
                if name.startswith("loss_") and torch.is_tensor(value)
            },
            "counts": loss_result["counts"],
            "branch_status": loss_result["branch_status"],
            "semantic_branch_gradient_norms": semantic_gradient_norms,
            "grad_scaler_scale_before_step": scale_before_step,
            "grad_scaler_scale_after_step": scale_after_step,
            "parent_node_h_health": latent_health,
            "preflight_output_audit": preflight_output_audit,
        }
    except FloatingPointError as exc:
        optimizer.zero_grad(set_to_none=True)
        lower_grad_scaler(grad_scaler)
        return {
            "success": False,
            "skip_reason": type(exc).__name__,
            "skip_message": str(exc),
            "loss_total": None,
        }


def identity_paths(
    *,
    args: argparse.Namespace,
    config_path: Path,
    scaler_paths: Mapping[str, Path],
    target_cache: FormalTrainTargetCache,
) -> dict[str, Path]:
    report = target_cache.report
    paths = {
        "frozen_plan": deny_protected_path(args.frozen_plan),
        "pre_formal_protocol_amendment_v3": deny_protected_path(
            AMENDMENT_V3
        ),
        "pre_formal_cuda_resume_equivalence_amendment_v5": (
            deny_protected_path(CUDA_RESUME_AMENDMENT_V5)
        ),
        "pre_formal_stagec2_numerical_stability_amendment_v6": (
            deny_protected_path(STAGEC2_NUMERICAL_AMENDMENT_V6)
        ),
        "stagec2_train_only_numerical_diagnostic_v6": deny_protected_path(
            STAGEC2_NUMERICAL_DIAGNOSTIC_V6
        ),
        "pre_formal_stagec2_release_identity_amendment_v7": (
            deny_protected_path(STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7)
        ),
        "clean_manifest": deny_protected_path(args.manifest),
        "scaler_manifest": deny_protected_path(args.scaler_manifest),
        **{f"scaler_{name.lower()}": path for name, path in scaler_paths.items()},
        "target_cache_report": target_cache.report_path,
        "target_cache_index": deny_protected_path(report["cache_index_path"]),
        "target_cache_v2_execution_provenance": deny_protected_path(
            target_cache.provenance_binding["provenance_path"]
        ),
        "target_cache_v2_provenance_gate": deny_protected_path(
            target_cache.provenance_binding["provenance_gate_path"]
        ),
        "target_cache_v2_artifact_manifest": deny_protected_path(
            target_cache.provenance_binding["artifact_manifest_path"]
        ),
        "target_group_buckets": target_cache.group_buckets_path,
        "target_row_buckets": target_cache.row_buckets_path,
        "target_class_region_state_family_counts": deny_protected_path(
            report["output_files"]["class_region_state_family_counts"]
        ),
        "sdv14_positive_transform": target_cache.transform_path,
        "b3_parent_checkpoint": deny_protected_path(args.b3_checkpoint),
        "c2_frozen_config": config_path,
    }
    if args.mode == "formal":
        paths["sequence_identity_manifest"] = deny_protected_path(
            args.sequence_identity_manifest
        )
        paths["sequence_branch_config"] = deny_protected_path(
            args.sequence_branch_config
        )
    return paths


def checkpoint_extra(
    *,
    checkpoint_phase: str = EPOCH_COMMITTED,
    resume_epoch: int = 1,
    resume_cursor: int = 0,
    sample_sequence_identity: Mapping[str, Any] | None = None,
    epoch_loss_sums: Mapping[str, float] | None = None,
    epoch_attempts: int = 0,
    epoch_successes: int = 0,
    epoch_skipped: int = 0,
    epoch_skip_reasons: Mapping[str, int] | None = None,
    grad_scaler_scale_start: float = 1.0,
    epoch_base_health: Mapping[str, Any] | None = None,
    pending_epoch_row: Mapping[str, Any] | None = None,
    sampler_audit: Mapping[str, Any] | None,
    parent_before: str,
    parent_after: str,
    mode: str,
    runtime_reproducibility: Mapping[str, Any] | None = None,
    source_pt_launch_identity: Mapping[str, Any] | None = None,
    runtime_totals: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    return {
        "checkpoint_phase": validate_checkpoint_phase(checkpoint_phase),
        "resume_epoch": int(resume_epoch),
        "resume_cursor": int(resume_cursor),
        "sample_sequence_identity": dict(
            sample_sequence_identity or {}
        ),
        "epoch_loss_sums": {
            str(key): float(value)
            for key, value in (epoch_loss_sums or {}).items()
        },
        "epoch_attempts": int(epoch_attempts),
        "epoch_successes": int(epoch_successes),
        "epoch_skipped": int(epoch_skipped),
        "epoch_skip_reasons": {
            str(key): int(value)
            for key, value in (epoch_skip_reasons or {}).items()
        },
        "grad_scaler_scale_start": float(grad_scaler_scale_start),
        "epoch_base_health": dict(epoch_base_health or {}),
        "pending_epoch_row": (
            dict(pending_epoch_row)
            if pending_epoch_row is not None
            else None
        ),
        "mode": mode,
        "sampler_audit": dict(sampler_audit or {}),
        "parent_state_sha256_before": parent_before,
        "parent_state_sha256_after": parent_after,
        "parent_invariance": parent_before == parent_after,
        "b3_requires_grad_parameter_count": 0,
        "b3_parameters_in_optimizer": 0,
        "sample_cache_size": 0,
        "runtime_reproducibility": dict(
            runtime_reproducibility or {}
        ),
        "runtime_totals": dict(runtime_totals or {}),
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


def select_semantic_preflight_requests(
    *,
    target_cache: FormalTrainTargetCache,
    train_lookup: Mapping[tuple[int, int], Mapping[str, Any]],
    mode: str,
) -> list[dict[str, Any]]:
    """Deterministically cover real semantic buckets without val/test access."""

    rows = pd.read_csv(target_cache.row_buckets_path, low_memory=False)
    required = {
        "source_group_id",
        "frame_local_idx",
        "graph_family",
        "bucket",
        "sdv14_active_node_count",
        "sdv15_active_node_count",
        "sdv15_true_hotspot_node_count",
    }
    missing = required.difference(rows.columns)
    if missing:
        raise RuntimeError(
            "FAIL_CLEAN_STAGEC2_PREFLIGHT_BUCKET_COLUMNS: "
            + str(sorted(missing))
        )
    rows = rows.copy()
    for name in (
        "source_group_id",
        "frame_local_idx",
        "sdv14_active_node_count",
        "sdv15_active_node_count",
        "sdv15_true_hotspot_node_count",
    ):
        rows[name] = pd.to_numeric(rows[name], errors="raise").astype(int)
    if mode == "small_overfit":
        damage = rows.loc[
            rows["bucket"].eq("damage-active")
            & rows["sdv15_active_node_count"].gt(0)
            & rows["sdv15_true_hotspot_node_count"].gt(0)
        ].sort_values(
            [
                "sdv15_active_node_count",
                "source_group_id",
                "frame_local_idx",
            ],
            ascending=[False, True, True],
            kind="mergesort",
        )
        if damage.empty:
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_PREFLIGHT_DAMAGE_ACTIVE_ROW_MISSING"
            )
        selected_rows = [damage.iloc[0]]
    elif mode == "smoke":
        selected_rows = []
        # One strongest deterministic row per semantic bucket ensures positive
        # magnitude and damage ranking/hotspot paths are actually exercised.
        for bucket, ordering in (
            ("clean", ["source_group_id", "frame_local_idx"]),
            (
                "plastic-only",
                [
                    "sdv14_active_node_count",
                    "source_group_id",
                    "frame_local_idx",
                ],
            ),
            (
                "damage-active",
                [
                    "sdv15_active_node_count",
                    "source_group_id",
                    "frame_local_idx",
                ],
            ),
        ):
            subset = rows.loc[rows["bucket"].eq(bucket)]
            if subset.empty:
                raise RuntimeError(
                    f"FAIL_CLEAN_STAGEC2_PREFLIGHT_BUCKET_MISSING_{bucket}"
                )
            descending = bucket != "clean"
            subset = subset.sort_values(
                ordering,
                ascending=(
                    [False] + [True] * (len(ordering) - 1)
                    if descending
                    else True
                ),
                kind="mergesort",
            )
            selected_rows.append(subset.iloc[0])
        selected_keys = {
            (
                int(row["source_group_id"]),
                int(row["frame_local_idx"]),
            )
            for row in selected_rows
        }
        for family in FAMILY_ORDER:
            if any(
                str(row["graph_family"]) == family
                for row in selected_rows
            ):
                continue
            family_rows = rows.loc[rows["graph_family"].eq(family)].sort_values(
                [
                    "sdv15_active_node_count",
                    "sdv14_active_node_count",
                    "source_group_id",
                    "frame_local_idx",
                ],
                ascending=[False, False, True, True],
                kind="mergesort",
            )
            if family_rows.empty:
                raise RuntimeError(
                    f"FAIL_CLEAN_STAGEC2_PREFLIGHT_FAMILY_MISSING_{family}"
                )
            for _, candidate in family_rows.iterrows():
                key = (
                    int(candidate["source_group_id"]),
                    int(candidate["frame_local_idx"]),
                )
                if key not in selected_keys:
                    selected_rows.append(candidate)
                    selected_keys.add(key)
                    break
    else:
        raise ValueError(mode)

    requests: list[dict[str, Any]] = []
    for row in selected_rows:
        group_id = int(row["source_group_id"])
        frame = int(row["frame_local_idx"])
        key = (group_id, frame)
        if key not in train_lookup:
            raise RuntimeError(
                f"FAIL_CLEAN_STAGEC2_PREFLIGHT_ROW_LOOKUP_{group_id}_{frame}"
            )
        requests.append(
            {
                "row": train_lookup[key],
                "source_group_id": group_id,
                "frame_local_idx": frame,
                "graph_family": str(row["graph_family"]),
                "bucket": str(row["bucket"]),
                "sdv14_active_node_count": int(
                    row["sdv14_active_node_count"]
                ),
                "sdv15_active_node_count": int(
                    row["sdv15_active_node_count"]
                ),
                "sdv15_true_hotspot_node_count": int(
                    row["sdv15_true_hotspot_node_count"]
                ),
            }
        )
    if mode == "smoke":
        if {item["bucket"] for item in requests} != {
            "clean",
            "plastic-only",
            "damage-active",
        }:
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_PREFLIGHT_BUCKET_COVERAGE"
            )
        if {item["graph_family"] for item in requests} != set(FAMILY_ORDER):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_PREFLIGHT_FAMILY_COVERAGE"
            )
        if not 3 <= len(requests) <= 6:
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_PREFLIGHT_REQUEST_COUNT"
            )
    return requests


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.mode == "formal" and args.device != "cuda":
        raise RuntimeError("formal clean Stage C2 training requires --device cuda")
    if args.mode == "formal" and (
        args.max_epochs != FORMAL_EPOCHS
        or args.graphs_per_epoch != FORMAL_GRAPHS_PER_EPOCH
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_FORMAL_PROTOCOL_OVERRIDE")
    start = time.perf_counter()
    output_dir = deny_protected_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = deny_protected_path(args.frozen_plan)
    manifest_path = deny_protected_path(args.manifest)
    scaler_manifest_path = deny_protected_path(args.scaler_manifest)
    plan = load_json(plan_path)
    c2_plan = frozen_plan_branch(plan, "CLEAN_STAGE_C2_SEMANTIC_SDV_V1")
    assert_frozen_c2_plan(c2_plan)
    amendment_v3 = load_amendment_v3()
    cuda_resume_v5 = load_cuda_resume_amendment_v5()
    numerical_v6 = load_stagec2_numerical_amendment_v6()
    release_identity_v7 = load_stagec2_release_identity_amendment_v7()
    if (
        int(c2_plan["architecture"]["parameter_count_expected"])
        != FROZEN_PLAN_C2_PARAMETERS
        or int(c2_plan["max_epochs"]) != FORMAL_EPOCHS
        or int(c2_plan["graphs_per_epoch"]) != FORMAL_GRAPHS_PER_EPOCH
        or tuple(c2_plan["formal_validation_epochs"])
        != FORMAL_VALIDATION_EPOCHS
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_FROZEN_PLAN_DRIFT")

    target_cache = FormalTrainTargetCache(args.target_cache_report)
    train_rows, validation_rows = load_clean_dev_rows(manifest_path)
    train_lookup = row_lookup(train_rows)
    clean_scaler_paths, scaler_paths, scaler_manifest = load_scaler_manifest(
        scaler_manifest_path
    )
    assert_zero_locked_test_access(scaler_manifest["locked_test_access_count"])
    requested_device = torch.device(
        "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    if args.device == "cuda" and requested_device.type != "cuda":
        raise RuntimeError("FAIL_CLEAN_STAGEC2_CUDA_UNAVAILABLE")
    runtime_reproducibility = configure_runtime_reproducibility(
        torch, FORMAL_SEED
    )
    source_pt_launch_identity = source_pt_launch_identity_from_environment(
        required=args.mode == "formal"
    )
    b3, b3_report = load_frozen_b3(
        args.b3_checkpoint, plan, device=requested_device
    )
    parent_state_before = b3_report["state_sha256"]
    model = CleanStageC2SDV(
        b3_node_dim=64,
        b3_predicted_le_dim=6,
        node_geometry_dim=9,
        adapter_dim=80,
        macro_dim=64,
        hidden_dim=112,
        physical_edge_blocks=3,
    ).to(requested_device)
    parameter_report = model.parameter_report()
    if (
        parameter_report["total_parameters"] != EXPECTED_C2_PARAMETERS
        or parameter_report["trainable_parameters"] != EXPECTED_C2_PARAMETERS
    ):
        raise RuntimeError("FAIL_CLEAN_STAGEC2_PARAMETER_COUNT")
    optimizer, optimizer_report = build_c2_optimizer(model)
    assert_parent_not_in_optimizer(b3, optimizer)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FORMAL_EPOCHS
    )
    amp = bool(args.amp) and requested_device.type == "cuda"
    grad_scaler = make_grad_scaler(amp)
    loss_fn = CleanStageC2Loss(
        pos_weights=target_cache.pos_weights,
        pos_weight_cap=POS_WEIGHT_CAP,
        sdv14_log1p_mean=target_cache.sdv14_log1p_mean,
        sdv14_log1p_scale=target_cache.sdv14_log1p_scale,
        eps14=1.0e-8,
        eps15=1.0e-2,
        maximum_ranking_nodes=MAXIMUM_RANKING_NODES,
    ).to(requested_device)
    sampler = CleanStageC2Sampler.from_csv(
        target_cache.row_buckets_path,
        seed=FORMAL_SEED,
        graphs_per_epoch=args.graphs_per_epoch,
    )
    sequence_binding = load_sequence_binding(args)
    frozen_config = build_frozen_config(
        args=args,
        plan_path=plan_path,
        manifest_path=manifest_path,
        scaler_manifest_path=scaler_manifest_path,
        target_cache=target_cache,
        b3_report=b3_report,
        optimizer_report=optimizer_report,
        sequence_binding=sequence_binding,
        amendment_v3=amendment_v3,
        cuda_resume_v5=cuda_resume_v5,
        numerical_v6=numerical_v6,
        release_identity_v7=release_identity_v7,
    )
    config_path = output_dir / "config_frozen.json"
    config_sha256 = ensure_frozen_config(config_path, frozen_config)
    identities = identity_paths(
        args=args,
        config_path=config_path,
        scaler_paths=scaler_paths,
        target_cache=target_cache,
    )
    contract = {
        "verdict": "PASS_CLEAN_STAGEC2_CONTRACT",
        "mode": args.mode,
        "config_path": str(config_path.resolve()),
        "config_sha256": config_sha256,
        "parameter_report": parameter_report,
        "parent": b3_report,
        "parent_parameters_in_optimizer": 0,
        "optimizer": optimizer_report,
        "loss": loss_fn.contract_report(),
        "sampler": sampler.contract_report(),
        "target_cache": target_cache.contract_report(),
        "device": str(requested_device),
        "amp": amp,
        "stagec2_numerical_stability": {
            "policy": numerical_v6["format"],
            "policy_sha256": STAGEC2_NUMERICAL_AMENDMENT_V6_SHA256,
            "grad_scaler_initial_scale": C2_GRAD_SCALER_INIT_SCALE,
            "grad_scaler_growth_interval": C2_GRAD_SCALER_GROWTH_INTERVAL,
            "physical_edge_message_accumulator_dtype": "float32",
        },
        "stagec2_release_identity": {
            "policy": release_identity_v7["format"],
            "policy_sha256": STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7_SHA256,
        },
        "sample_cache_size": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    atomic_json(output_dir / "contract_report.json", contract)
    atomic_json(
        output_dir / "environment.json",
        {
            "generated_at_utc": utc_now(),
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "runtime_reproducibility": runtime_reproducibility,
            "source_pt_launch_identity": source_pt_launch_identity,
            "sample_cache_size": 0,
            "locked_test_access_count": 0,
        },
    )
    if args.mode == "contract":
        return contract

    physical_factory = CleanPhysicalGraphFactory.from_paths(
        clean_scalers=clean_scaler_paths,
        require_pt_metadata=True,
    )
    bridge = CleanV21Factory(physical_factory)
    best: dict[str, Any] = {
        "epoch": None,
        "validation_loss_total": None,
        "checkpoint": None,
    }
    formal_history: list[dict[str, Any]] = []
    training_history: list[dict[str, Any]] = []
    sampler_history: list[dict[str, Any]] = []
    training_health: dict[str, Any] = {
        "optimizer_step_attempts": 0,
        "successful_optimizer_steps": 0,
        "skipped_nonfinite_steps": 0,
        "skipped_ratio": 0.0,
        "maximum_epoch_skipped_ratio": 0.0,
        "sample_cache_size": 0,
        "loss_finite": True,
        "output_finite": True,
        "amp_overflow_skipped_steps": 0,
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
    resume_sequence_identity: dict[str, Any] = {}
    epoch_loss_sums_resume: dict[str, float] = {}
    epoch_attempts_resume = 0
    epoch_successes_resume = 0
    epoch_skipped_resume = 0
    epoch_skip_reasons_resume: dict[str, int] = {}
    grad_scaler_scale_start_resume: float | None = None
    epoch_base_health_resume: dict[str, Any] = {}
    pending_epoch_row: dict[str, Any] | None = None
    resumed_epoch: int | None = None
    prior_elapsed_seconds = 0.0
    prior_gpu_hours = 0.0
    if args.resume:
        state = load_clean_stagec2_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_scaler=grad_scaler,
            identity_paths=identities,
            expected_b3_parent_sha256=b3_report["sha256"],
            expected_b3_state_sha256=parent_state_before,
            map_location=requested_device,
        )
        global_step = state["global_step"]
        best = state["best"]
        formal_history = state["formal_history"]
        training_health = state["training_health"]
        extra = dict(state["payload"].get("extra") or {})
        checkpoint_phase = validate_checkpoint_phase(
            extra.get("checkpoint_phase", EPOCH_COMMITTED)
        )
        start_epoch = int(
            extra.get("resume_epoch", state["epoch"] + 1)
        )
        resumed_epoch = int(state["epoch"])
        resume_cursor = int(extra.get("resume_cursor", 0))
        resume_sequence_identity = dict(
            extra.get("sample_sequence_identity") or {}
        )
        epoch_loss_sums_resume = {
            str(key): float(value)
            for key, value in (
                extra.get("epoch_loss_sums") or {}
            ).items()
        }
        epoch_attempts_resume = int(extra.get("epoch_attempts", 0))
        epoch_successes_resume = int(extra.get("epoch_successes", 0))
        epoch_skipped_resume = int(extra.get("epoch_skipped", 0))
        epoch_skip_reasons_resume = {
            str(key): int(value)
            for key, value in (
                extra.get("epoch_skip_reasons") or {}
            ).items()
        }
        grad_scaler_scale_start_resume = float(
            extra.get("grad_scaler_scale_start", grad_scaler.get_scale())
        )
        epoch_base_health_resume = dict(
            extra.get("epoch_base_health") or {}
        )
        pending_value = extra.get("pending_epoch_row")
        pending_epoch_row = (
            dict(pending_value)
            if isinstance(pending_value, Mapping)
            else None
        )
        stored_runtime_totals = dict(extra.get("runtime_totals") or {})
        prior_elapsed_seconds = float(
            stored_runtime_totals.get("cumulative_elapsed_seconds", 0.0)
        )
        prior_gpu_hours = float(
            stored_runtime_totals.get("cumulative_gpu_hours", 0.0)
        )
        stored_runtime = extra.get("runtime_reproducibility")
        if (
            not isinstance(stored_runtime, Mapping)
            or dict(stored_runtime) != runtime_reproducibility
        ):
            raise RuntimeError("FAIL_CLEAN_STAGEC2_RUNTIME_CONTRACT_DRIFT")
        stored_source = extra.get("source_pt_launch_identity")
        if (
            args.mode == "formal"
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
            raise RuntimeError("FAIL_CLEAN_STAGEC2_SOURCE_PT_INVENTORY_DRIFT")
        history_path = output_dir / "training_history.csv"
        committed_history_epoch = committed_history_epoch_for_phase(
            checkpoint_phase=checkpoint_phase,
            checkpoint_epoch=int(state["epoch"]),
        )
        committed_row_candidate = training_health.get("committed_epoch_row")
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
        materialize_formal_history(output_dir, formal_history)
        if Path(args.resume).resolve() == (output_dir / "last.pt").resolve():
            recovery = recover_pending_best_promotion(
                last_path=output_dir / "last.pt",
                best_path=output_dir / "best_formal.pt",
                committed_epoch=int(state["epoch"]),
                best_epoch=best.get("epoch"),
            )
            transaction = dict(
                training_health.get("checkpoint_transaction", {})
            )
            transaction["last_resume_recovery"] = recovery
            if recovery.get("recovered") is True:
                transaction["resume_recovery_count"] = (
                    int(transaction.get("resume_recovery_count", 0)) + 1
                )
            training_health["checkpoint_transaction"] = transaction
            if (
                checkpoint_phase == EPOCH_COMMITTED
                and formal_history
                and int(formal_history[-1].get("epoch", -1))
                == int(state["epoch"])
            ):
                restored_validation = formal_history[-1]
                retain_formal_candidate(
                    output_dir=output_dir,
                    branch="c2",
                    epoch=int(state["epoch"]),
                    last_path=output_dir / "last.pt",
                    validation=restored_validation,
                    selection_metric_name=(
                        "graph_balanced_validation_loss_total"
                    ),
                    selection_metric_value=float(
                        restored_validation["loss"]["loss_total"]
                    ),
                    component_health=restored_validation[
                        "prediction_component_health"
                    ],
                    required_components=(
                        "SDV14_graph_onset_logit",
                        "SDV15_graph_onset_logit",
                        "SDV14_node_active_logit",
                        "SDV14_positive_magnitude",
                        "SDV14_continuous",
                        "SDV15_node_active_logit",
                        "SDV15_hotspot_score",
                    ),
                )

    def _runtime_now() -> dict[str, float]:
        return cumulative_runtime(
            prior_elapsed_seconds=prior_elapsed_seconds,
            prior_gpu_hours=prior_gpu_hours,
            segment_started_monotonic=start,
            device_type=requested_device.type,
        )

    if args.mode in {"smoke", "small_overfit"}:
        requests = select_semantic_preflight_requests(
            target_cache=target_cache,
            train_lookup=train_lookup,
            mode=args.mode,
        )
        steps = (
            len(requests)
            if args.mode == "smoke"
            else int(args.overfit_steps)
        )
        losses = []
        step_seconds: list[float] = []
        step_results: list[dict[str, Any]] = []
        success = 0
        skipped = 0
        precision_request = requests[0]
        loss_precision_equivalence = c2_loss_precision_equivalence(
            row=precision_request["row"],
            source_group_id=precision_request["source_group_id"],
            frame_local_idx=precision_request["frame_local_idx"],
            bridge=bridge,
            target_cache=target_cache,
            b3=b3,
            model=model,
            loss_fn=loss_fn,
            device=requested_device,
        )
        model.train()
        for step_index in range(int(steps)):
            request = (
                requests[step_index]
                if args.mode == "smoke"
                else requests[0]
            )
            step_started = time.perf_counter()
            result = train_one_request(
                row=request["row"],
                source_group_id=request["source_group_id"],
                frame_local_idx=request["frame_local_idx"],
                bridge=bridge,
                target_cache=target_cache,
                b3=b3,
                model=model,
                loss_fn=loss_fn,
                optimizer=optimizer,
                grad_scaler=grad_scaler,
                device=requested_device,
                amp=amp,
                collect_preflight_sentinels=True,
            )
            step_seconds.append(time.perf_counter() - step_started)
            losses.append(result.get("loss_total"))
            step_results.append(
                {
                    **{
                        key: value
                        for key, value in request.items()
                        if key != "row"
                    },
                    **result,
                }
            )
            if result["success"]:
                success += 1
                global_step += 1
            else:
                skipped += 1
        finite_losses = [value for value in losses if value is not None]
        if not finite_losses or skipped / max(steps, 1) >= NONFINITE_SKIP_RATE_LIMIT:
            raise RuntimeError("FAIL_CLEAN_STAGEC2_PREFLIGHT_GRADIENT_STABILITY")
        for result in step_results:
            if not result["success"]:
                continue
            if not all(
                math.isfinite(float(value))
                for value in (result.get("losses") or {}).values()
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_PREFLIGHT_BRANCH_LOSS_NONFINITE"
                )
        latent_health_records = [
            {
                "source_group_id": result["source_group_id"],
                "frame_local_idx": result["frame_local_idx"],
                "graph_family": result["graph_family"],
                **dict(result.get("parent_node_h_health") or {}),
            }
            for result in step_results
            if result["success"]
        ]
        if (
            len(latent_health_records) != success
            or not latent_health_records
            or not all(
                record.get("finite") is True
                and record.get("collapse_gate") is True
                for record in latent_health_records
            )
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_PREFLIGHT_PARENT_NODE_H_HEALTH"
            )
        output_audits = [
            dict(result.get("preflight_output_audit") or {})
            for result in step_results
            if result["success"]
        ]
        output_scope_gate = stagec2_preflight_output_scope_gate(
            step_results=step_results,
            output_audits=output_audits,
        )
        if output_scope_gate["passed"] is not True:
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_PREFLIGHT_OUTPUT_SCOPE_OR_COLLAPSE"
            )
        if args.mode == "smoke":
            positive14 = [
                result
                for result in step_results
                if int(
                    (result.get("counts") or {}).get(
                        "sdv14_positive_node_count", 0
                    )
                )
                > 0
            ]
            positive15 = [
                result
                for result in step_results
                if int(
                    (result.get("counts") or {}).get(
                        "sdv15_positive_node_count", 0
                    )
                )
                > 0
            ]
            if not positive14 or not positive15:
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_PREFLIGHT_POSITIVE_BRANCH_COVERAGE"
                )
            if not any(
                float(
                    (result.get("semantic_branch_gradient_norms") or {}).get(
                        "sdv14_positive_magnitude", 0.0
                    )
                )
                > 0.0
                for result in positive14
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_PREFLIGHT_SDV14_MAGNITUDE_GRADIENT"
                )
            if not any(
                int(
                    (result.get("counts") or {}).get(
                        "sdv15_ranking_pair_count", 0
                    )
                )
                > 0
                and int(
                    (result.get("counts") or {}).get(
                        "sdv15_hotspot_positive_node_count", 0
                    )
                )
                > 0
                and float(
                    (result.get("semantic_branch_gradient_norms") or {}).get(
                        "sdv15_ranking_hotspot", 0.0
                    )
                )
                > 0.0
                for result in positive15
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_PREFLIGHT_SDV15_POSITIVE_GRADIENT"
                )
        overfit_reduction = (
            1.0 - finite_losses[-1] / finite_losses[0]
            if finite_losses[0] != 0
            else 0.0
        )
        if args.mode == "small_overfit" and overfit_reduction < args.overfit_min_reduction:
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_SMALL_OVERFIT: "
                f"reduction={overfit_reduction:.6g}"
            )
        per_branch_loss_response = None
        per_head_output_response = None
        if args.mode == "small_overfit":
            per_branch_loss_response = stagec2_preflight_loss_response(
                step_results
            )
            if (
                per_branch_loss_response["all_active_branches_passed"]
                is not True
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_PREFLIGHT_PER_BRANCH_LOSS_RESPONSE"
                )
            per_head_output_response = stagec2_preflight_head_response(
                output_audits[0], output_audits[-1]
            )
            if per_head_output_response["all_heads_passed"] is not True:
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_PREFLIGHT_HEAD_OUTPUT_RESPONSE"
                )
        validation_smoke = None
        training_peak_gpu_memory = (
            int(torch.cuda.max_memory_allocated())
            if requested_device.type == "cuda"
            else 0
        )
        if args.mode == "smoke":
            validation_smoke = full_validation(
                b3=b3,
                model=model,
                loss_fn=loss_fn,
                bridge=bridge,
                validation_rows=validation_rows,
                device=requested_device,
                amp=amp,
                max_groups=1,
            )
        parent_after = module_state_sha256(b3)
        if parent_after != parent_state_before:
            raise RuntimeError("FAIL_CLEAN_STAGEC2_PARENT_INVARIANCE")
        checkpoint_path = output_dir / "preflight_exact_resume.pt"
        save_clean_stagec2_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_scaler=grad_scaler,
            epoch=0,
            global_step=global_step,
            best=best,
            formal_history=[],
            training_health={
                **training_health,
                "optimizer_step_attempts": int(steps),
                "successful_optimizer_steps": success,
                "skipped_nonfinite_steps": skipped,
                "skipped_ratio": skipped / max(steps, 1),
            },
            identity_paths=identities,
            b3_parent_sha256=b3_report["sha256"],
            b3_state_sha256=parent_state_before,
            extra=checkpoint_extra(
                sampler_audit=None,
                parent_before=parent_state_before,
                parent_after=parent_after,
                mode=args.mode,
            ),
        )
        before_reload = module_state_sha256(model)
        reloaded = CleanStageC2SDV().to(requested_device)
        reload_optimizer, _ = build_c2_optimizer(reloaded)
        reload_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            reload_optimizer, T_max=FORMAL_EPOCHS
        )
        reload_scaler = make_grad_scaler(amp)
        reload_state = load_clean_stagec2_checkpoint(
            checkpoint_path,
            model=reloaded,
            optimizer=reload_optimizer,
            scheduler=reload_scheduler,
            grad_scaler=reload_scaler,
            identity_paths=identities,
            expected_b3_parent_sha256=b3_report["sha256"],
            expected_b3_state_sha256=parent_state_before,
            restore_rng=False,
            map_location=requested_device,
        )
        after_reload = module_state_sha256(reloaded)
        if before_reload != after_reload:
            raise RuntimeError("FAIL_CLEAN_STAGEC2_EXACT_RESUME_MODEL_STATE")
        assert_nested_state_equal(
            optimizer.state_dict(),
            reload_optimizer.state_dict(),
            label="FAIL_CLEAN_STAGEC2_EXACT_RESUME_OPTIMIZER_STATE",
        )
        assert_nested_state_equal(
            scheduler.state_dict(),
            reload_scheduler.state_dict(),
            label="FAIL_CLEAN_STAGEC2_EXACT_RESUME_SCHEDULER_STATE",
        )
        assert_nested_state_equal(
            grad_scaler.state_dict(),
            reload_scaler.state_dict(),
            label="FAIL_CLEAN_STAGEC2_EXACT_RESUME_GRADSCALER_STATE",
        )

        # Prove the checkpoint reproduces the *next optimizer step*, not just
        # a model hash.  Each side is restored independently from the same
        # atomic checkpoint including RNG state, then consumes the identical
        # real semantic request.
        resume_probe_request = requests[0]
        resume_probe_sample = bridge.get(
            resume_probe_request["row"]
        ).to(requested_device)
        with torch.no_grad(), autocast_context(requested_device, amp):
            shared_parent_raw = b3(resume_probe_sample.graph)
        shared_parent_payload = {
            "node_h": shared_parent_raw["node_h"].detach().clone(),
            "LE_node_norm": (
                shared_parent_raw["LE_node_norm"].detach().clone()
            ),
        }
        if not all(
            bool(torch.isfinite(value).all())
            for value in shared_parent_payload.values()
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_SHARED_PARENT_PAYLOAD_NONFINITE"
            )
        original_state = load_clean_stagec2_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_scaler=grad_scaler,
            identity_paths=identities,
            expected_b3_parent_sha256=b3_report["sha256"],
            expected_b3_state_sha256=parent_state_before,
            restore_rng=True,
            map_location=requested_device,
        )
        original_rng = capture_rng_state()
        original_next = train_one_request(
            row=resume_probe_request["row"],
            source_group_id=resume_probe_request["source_group_id"],
            frame_local_idx=resume_probe_request["frame_local_idx"],
            bridge=bridge,
            target_cache=target_cache,
            b3=b3,
            model=model,
            loss_fn=loss_fn,
            optimizer=optimizer,
            grad_scaler=grad_scaler,
            device=requested_device,
            amp=amp,
            collect_preflight_sentinels=True,
            parent_output_override=shared_parent_payload,
        )
        if not original_next.get("success"):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_EXACT_RESUME_NEXT_STEP_ORIGINAL"
            )
        original_rng_after_step = capture_rng_state()
        load_clean_stagec2_checkpoint(
            checkpoint_path,
            model=reloaded,
            optimizer=reload_optimizer,
            scheduler=reload_scheduler,
            grad_scaler=reload_scaler,
            identity_paths=identities,
            expected_b3_parent_sha256=b3_report["sha256"],
            expected_b3_state_sha256=parent_state_before,
            restore_rng=True,
            map_location=requested_device,
        )
        reloaded_rng = capture_rng_state()
        assert_nested_state_equal(
            original_rng,
            reloaded_rng,
            label="FAIL_CLEAN_STAGEC2_EXACT_RESUME_RNG_STATE",
        )
        reloaded_next = train_one_request(
            row=resume_probe_request["row"],
            source_group_id=resume_probe_request["source_group_id"],
            frame_local_idx=resume_probe_request["frame_local_idx"],
            bridge=bridge,
            target_cache=target_cache,
            b3=b3,
            model=reloaded,
            loss_fn=loss_fn,
            optimizer=reload_optimizer,
            grad_scaler=reload_scaler,
            device=requested_device,
            amp=amp,
            collect_preflight_sentinels=True,
            parent_output_override=shared_parent_payload,
        )
        if not reloaded_next.get("success"):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_EXACT_RESUME_NEXT_STEP_RELOADED"
            )
        reloaded_rng_after_step = capture_rng_state()

        next_loss_reference = float(original_next["loss_total"])
        next_loss_resumed = float(reloaded_next["loss_total"])
        next_loss_absolute_difference = abs(
            next_loss_reference - next_loss_resumed
        )
        next_loss_relative_difference = (
            next_loss_absolute_difference
            / max(
                abs(next_loss_reference),
                abs(next_loss_resumed),
                1.0e-30,
            )
        )
        next_loss_numerically_equivalent = bool(
            math.isfinite(next_loss_reference)
            and math.isfinite(next_loss_resumed)
            and next_loss_absolute_difference <= CUDA_RESUME_LOSS_ATOL
            and next_loss_relative_difference <= CUDA_RESUME_LOSS_RTOL
        )
        next_step_state_comparison = {
            "model": compare_nested_numeric_state(
                model.state_dict(),
                reloaded.state_dict(),
                path="model",
            ),
            "optimizer": compare_nested_numeric_state(
                optimizer.state_dict(),
                reload_optimizer.state_dict(),
                path="optimizer",
            ),
            "scheduler": compare_nested_numeric_state(
                scheduler.state_dict(),
                reload_scheduler.state_dict(),
                path="scheduler",
            ),
            "grad_scaler": compare_nested_numeric_state(
                grad_scaler.state_dict(),
                reload_scaler.state_dict(),
                path="grad_scaler",
            ),
            "rng": compare_nested_numeric_state(
                original_rng_after_step,
                reloaded_rng_after_step,
                path="rng",
            ),
        }
        next_step_state_numerically_equivalent = {
            "model": numeric_state_within_absolute_tolerance(
                next_step_state_comparison["model"],
                tolerance=CUDA_RESUME_MODEL_ATOL,
            ),
            "optimizer": numeric_state_within_absolute_tolerance(
                next_step_state_comparison["optimizer"],
                tolerance=CUDA_RESUME_OPTIMIZER_ATOL,
            ),
            "scheduler": bool(
                next_step_state_comparison["scheduler"]["exact"]
            ),
            "grad_scaler": bool(
                next_step_state_comparison["grad_scaler"]["exact"]
            ),
            "rng": bool(next_step_state_comparison["rng"]["exact"]),
        }
        next_step_numerically_equivalent = bool(
            next_loss_numerically_equivalent
            and all(next_step_state_numerically_equivalent.values())
        )
        next_step_observed_bitwise_exact = bool(
            next_loss_reference == next_loss_resumed
            and all(
                comparison["exact"]
                for comparison in next_step_state_comparison.values()
            )
        )
        loss_component_comparison = compare_nested_numeric_state(
            original_next["losses"],
            reloaded_next["losses"],
            path="loss_components",
        )
        if (
            loss_component_comparison["finite"] is not True
            or int(
                loss_component_comparison[
                    "structural_or_nonfloating_mismatch_count"
                ]
            )
            != 0
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_RESUME_NEXT_LOSS_COMPONENT_STRUCTURE"
            )
        assert_nested_state_equal(
            original_next["counts"],
            reloaded_next["counts"],
            label="FAIL_CLEAN_STAGEC2_RESUME_NEXT_STEP_COUNTS",
        )
        assert_nested_state_equal(
            original_next["branch_status"],
            reloaded_next["branch_status"],
            label="FAIL_CLEAN_STAGEC2_RESUME_NEXT_STEP_BRANCH_STATUS",
        )
        if not next_loss_numerically_equivalent:
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_CUDA_RESUME_NEXT_LOSS_EQUIVALENCE"
            )
        if not all(next_step_state_numerically_equivalent.values()):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_CUDA_RESUME_NEXT_STATE_EQUIVALENCE"
            )
        report = {
            "verdict": (
                "PASS_CLEAN_STAGEC2_SMOKE"
                if args.mode == "smoke"
                else "PASS_CLEAN_STAGEC2_SMALL_OVERFIT"
            ),
            "mode": args.mode,
            "steps": int(steps),
            "requested_smoke_steps_legacy_argument": (
                int(args.smoke_steps) if args.mode == "smoke" else None
            ),
            "selected_train_requests": [
                {
                    key: value
                    for key, value in request.items()
                    if key != "row"
                }
                for request in requests
            ],
            "semantic_bucket_coverage": sorted(
                {request["bucket"] for request in requests}
            ),
            "graph_family_coverage": sorted(
                {request["graph_family"] for request in requests}
            ),
            "per_request_branch_audit": step_results,
            "parent_node_h_health": latent_health_records,
            "parent_node_h_collapse_gate": True,
            "parent_node_h_graph_family_coverage": sorted(
                {record["graph_family"] for record in latent_health_records}
            ),
            "per_request_output_audit": output_audits,
            "output_scope_and_conditional_noncollapse": output_scope_gate,
            "main_field_fiber_hard_zero_gate": True,
            "auxiliary_fiber_na_gate": True,
            "node_head_noncollapse_gate": output_scope_gate["passed"],
            "per_branch_loss_response": per_branch_loss_response,
            "per_head_output_response": per_head_output_response,
            "per_branch_loss_response_gate": (
                args.mode != "small_overfit"
                or per_branch_loss_response["all_active_branches_passed"]
                is True
            ),
            "per_head_output_response_gate": (
                args.mode != "small_overfit"
                or per_head_output_response["all_heads_passed"] is True
            ),
            "positive_branch_gradient_gate": (
                args.mode == "smoke"
            ),
            "successful_steps": success,
            "skipped_nonfinite_steps": skipped,
            "amp_overflow_skipped_steps": sum(
                1
                for result in step_results
                if result.get("skip_reason") == "AMP_OVERFLOW_STEP_SKIPPED"
            ),
            "skipped_ratio": skipped / max(steps, 1),
            "loss_first": finite_losses[0],
            "loss_last": finite_losses[-1],
            "loss_reduction": overfit_reduction,
            "loss_precision_equivalence": loss_precision_equivalence,
            "mean_step_seconds": float(np.mean(step_seconds)),
            "max_step_seconds": float(np.max(step_seconds)),
            "validation_smoke": validation_smoke,
            "parent_state_sha256_before": parent_state_before,
            "parent_state_sha256_after": parent_after,
            "parent_invariance": True,
            "stagec2_target_policy_A": dict(
                target_cache.authoritative_policy
            ),
            "exact_resume_model_state": True,
            "exact_resume_optimizer_state": True,
            "exact_resume_scheduler_state": True,
            "exact_resume_grad_scaler_state": True,
            "exact_resume_rng_state": True,
            "immediate_resume_state_exact": {
                "model": True,
                "optimizer": True,
                "scheduler": True,
                "grad_scaler": True,
                "rng": True,
            },
            "next_step_loss_comparison": {
                "reference": next_loss_reference,
                "resumed": next_loss_resumed,
                "exact": next_loss_reference == next_loss_resumed,
                "absolute_difference": next_loss_absolute_difference,
                "relative_difference": next_loss_relative_difference,
                "numerically_equivalent": (
                    next_loss_numerically_equivalent
                ),
            },
            "next_step_loss_component_comparison": (
                loss_component_comparison
            ),
            "next_step_state_comparison": next_step_state_comparison,
            "next_step_state_numerically_equivalent": (
                next_step_state_numerically_equivalent
            ),
            "next_step_observed_bitwise_exact": (
                next_step_observed_bitwise_exact
            ),
            "next_step_numerically_equivalent": (
                next_step_numerically_equivalent
            ),
            "resume_probe_shared_parent_payload": {
                "policy": (
                    "ONE_DETACHED_FROZEN_B3_NODE_H_AND_PREDICTED_LE6_"
                    "PAYLOAD_REUSED_BY_REFERENCE_AND_RESUMED_STEP"
                ),
                "node_h_shape": list(
                    shared_parent_payload["node_h"].shape
                ),
                "predicted_le6_shape": list(
                    shared_parent_payload["LE_node_norm"].shape
                ),
                "finite": True,
                "detached": True,
                "same_tensor_payload_reused": True,
            },
            "cuda_resume_policy": {
                "path": str(CUDA_RESUME_AMENDMENT_V5.resolve()),
                "sha256": CUDA_RESUME_AMENDMENT_V5_SHA256,
                "loss_absolute_tolerance": CUDA_RESUME_LOSS_ATOL,
                "loss_relative_tolerance": CUDA_RESUME_LOSS_RTOL,
                "model_state_max_absolute_tolerance": (
                    CUDA_RESUME_MODEL_ATOL
                ),
                "optimizer_state_max_absolute_tolerance": (
                    CUDA_RESUME_OPTIMIZER_ATOL
                ),
            },
            "stagec2_numerical_stability_policy": {
                "path": str(STAGEC2_NUMERICAL_AMENDMENT_V6.resolve()),
                "sha256": STAGEC2_NUMERICAL_AMENDMENT_V6_SHA256,
                "grad_scaler_initial_scale": C2_GRAD_SCALER_INIT_SCALE,
                "grad_scaler_growth_interval": (
                    C2_GRAD_SCALER_GROWTH_INTERVAL
                ),
                "physical_edge_message_accumulator_dtype": "float32",
                "resume_probe_parent_payload": (
                    "ONE_DETACHED_FROZEN_B3_NODE_H_AND_PREDICTED_LE6_"
                    "PAYLOAD_REUSED_BY_REFERENCE_AND_RESUMED_STEP"
                ),
            },
            "stagec2_release_identity_policy": {
                "path": str(
                    STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7.resolve()
                ),
                "sha256": STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7_SHA256,
                "verdict": release_identity_v7["verdict"],
            },
            "exact_resume_checkpoint_epoch": int(reload_state["epoch"]),
            "exact_resume_checkpoint_global_step": int(
                original_state["global_step"]
            ),
            "peak_gpu_memory_bytes": (
                int(torch.cuda.max_memory_allocated())
                if requested_device.type == "cuda"
                else 0
            ),
            "training_peak_gpu_memory_bytes": training_peak_gpu_memory,
            "gpu_memory_allocated_bytes": (
                int(torch.cuda.memory_allocated())
                if requested_device.type == "cuda"
                else 0
            ),
            "gpu_memory_reserved_bytes": (
                int(torch.cuda.memory_reserved())
                if requested_device.type == "cuda"
                else 0
            ),
            "peak_gpu_memory_reserved_bytes": (
                int(torch.cuda.max_memory_reserved())
                if requested_device.type == "cuda"
                else 0
            ),
            "sample_cache_size": 0,
            "train_pt_reads": int(steps) + 3,
            "validation_pt_reads": 3 if args.mode == "smoke" else 0,
            "test_pt_reads": 0,
            "locked_test_access_count": 0,
        }
        atomic_json(output_dir / f"{args.mode}_report.json", report)
        return report

    def write_formal_report(
        *,
        verdict: str,
        epochs_completed: int,
    ) -> dict[str, Any]:
        parent_final = module_state_sha256(b3)
        if parent_final != parent_state_before:
            raise RuntimeError("FAIL_CLEAN_STAGEC2_PARENT_INVARIANCE")
        if (
            int(training_health.get("optimizer_step_attempts", 0)) <= 0
            or int(training_health.get("successful_optimizer_steps", 0)) <= 0
            or float(training_health.get("skipped_ratio", 1.0))
            >= NONFINITE_SKIP_RATE_LIMIT
            or float(training_health.get("maximum_epoch_skipped_ratio", 1.0))
            >= NONFINITE_SKIP_RATE_LIMIT
        ):
            raise RuntimeError("FAIL_CLEAN_STAGEC2_GRADIENT_STABILITY_TOTAL")
        epochs_observed = {
            int(record.get("epoch", -1)) for record in formal_history
        }
        if int(epochs_completed) == FORMAL_EPOCHS and epochs_observed != set(
            FORMAL_VALIDATION_EPOCHS
        ):
            raise RuntimeError("FAIL_CLEAN_STAGEC2_FORMAL_HISTORY_COMPLETE")
        for validation in formal_history:
            assert_validation_safe(validation)
        training_health["amp_overflow_skipped_ratio"] = (
            int(training_health.get("amp_overflow_skipped_steps", 0))
            / max(int(training_health.get("optimizer_step_attempts", 0)), 1)
        )
        training_health["gradient_stability_gate"] = True
        if (
            best.get("epoch") is None
            or best.get("validation_loss_total") is None
            or not math.isfinite(float(best["validation_loss_total"]))
            or not (output_dir / "best_formal.pt").is_file()
        ):
            raise RuntimeError("FAIL_CLEAN_STAGEC2_SAFE_BEST_MISSING")
        materialize_formal_history(output_dir, formal_history)
        report = {
            "verdict": verdict,
            "epochs_completed": int(epochs_completed),
            "formal_validation_epochs": list(FORMAL_VALIDATION_EPOCHS),
            "best": best,
            "formal_history": formal_history,
            "training_health": training_health,
            "parent": {
                **b3_report,
                "state_sha256_before": parent_state_before,
                "state_sha256_after": parent_final,
                "invariance": True,
                "parameters_in_optimizer": 0,
            },
            "parameter_report": parameter_report,
            "peak_gpu_memory_bytes": (
                int(torch.cuda.max_memory_allocated())
                if requested_device.type == "cuda"
                else 0
            ),
            "elapsed_seconds": _runtime_now()["cumulative_elapsed_seconds"],
            "training_gpu_hours": _runtime_now()["cumulative_gpu_hours"],
            "sample_cache_size": 0,
            "formal_candidate_manifest": str(
                (
                    output_dir
                    / "formal_candidates"
                    / "formal_candidate_manifest.json"
                ).resolve()
            ),
            "pre_formal_protocol_amendment_v3": {
                "path": str(AMENDMENT_V3.resolve()),
                "sha256": sha256_file(AMENDMENT_V3),
            },
            "pre_formal_cuda_resume_equivalence_amendment_v5": {
                "path": str(CUDA_RESUME_AMENDMENT_V5.resolve()),
                "sha256": sha256_file(CUDA_RESUME_AMENDMENT_V5),
            },
            "pre_formal_stagec2_numerical_stability_amendment_v6": {
                "path": str(STAGEC2_NUMERICAL_AMENDMENT_V6.resolve()),
                "sha256": sha256_file(STAGEC2_NUMERICAL_AMENDMENT_V6),
                "grad_scaler_initial_scale": C2_GRAD_SCALER_INIT_SCALE,
                "physical_edge_message_accumulator_dtype": "float32",
            },
            "pre_formal_stagec2_release_identity_amendment_v7": {
                "path": str(
                    STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7.resolve()
                ),
                "sha256": sha256_file(
                    STAGEC2_RELEASE_IDENTITY_AMENDMENT_V7
                ),
                "verdict": release_identity_v7["verdict"],
            },
            "formal_sequence_binding": sequence_binding,
            "stagec2_target_policy_A": dict(
                target_cache.authoritative_policy
            ),
            "validation_pt_reads": 1530 * len(formal_history),
            "test_pt_reads": 0,
            "locked_test_access_count": 0,
        }
        atomic_json(output_dir / "formal_training_report.json", report)
        atomic_json(output_dir / "training_health.json", training_health)
        return report

    # Formal 30-epoch run. The unified checkpoint phase machine below handles
    # validation-only resume; it never replays an optimizer epoch.
    if start_epoch > FORMAL_EPOCHS:
        if (
            resumed_epoch == FORMAL_EPOCHS
            and any(
                int(record.get("epoch", -1)) == FORMAL_EPOCHS
                for record in formal_history
            )
        ):
            return write_formal_report(
                verdict="PASS_CLEAN_STAGEC2_FORMAL_TRAINING",
                epochs_completed=FORMAL_EPOCHS,
            )
        raise RuntimeError("clean Stage C2 checkpoint progress is invalid")
    if requested_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    for epoch in range(start_epoch, FORMAL_EPOCHS + 1):
        model.train()
        requests, sampler_audit = sampler.sample_epoch(epoch)
        sampler_history.append(sampler_audit)
        request_identities = [
            {
                "source_group_id": int(request.source_group_id),
                "frame_local_idx": int(request.frame_local_idx),
                "bucket": str(request.bucket),
                "graph_family": str(request.graph_family),
                "draw_index": int(request.draw_index),
            }
            for request in requests
        ]
        observed_sequence = ordered_sample_sequence_identity(
            request_identities
        )
        resume_same_epoch = (
            epoch == start_epoch
            and checkpoint_phase
            in {TRAINING_IN_PROGRESS, PENDING_VALIDATION}
        )
        if resume_same_epoch:
            if not resume_sequence_identity:
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_RESUME_SAMPLE_SEQUENCE_MISSING"
                )
            assert_sample_sequence_identity(
                request_identities, resume_sequence_identity
            )
        else:
            resume_sequence_identity = observed_sequence
        pending_validation_resume = (
            epoch == start_epoch
            and checkpoint_phase == PENDING_VALIDATION
        )
        cursor = (
            len(requests)
            if pending_validation_resume
            else (resume_cursor if resume_same_epoch else 0)
        )
        if cursor < 0 or cursor > len(requests):
            raise RuntimeError("FAIL_CLEAN_STAGEC2_RESUME_CURSOR")
        epoch_start = time.perf_counter()
        if resume_same_epoch:
            epoch_losses: defaultdict[str, float] = defaultdict(
                float, epoch_loss_sums_resume
            )
            attempts = int(epoch_attempts_resume)
            successes = int(epoch_successes_resume)
            skipped = int(epoch_skipped_resume)
            skip_reasons: Counter[str] = Counter(
                epoch_skip_reasons_resume
            )
            grad_scaler_scale_start = float(
                grad_scaler_scale_start_resume
            )
            epoch_base_health = dict(epoch_base_health_resume)
        else:
            epoch_losses = defaultdict(float)
            attempts = successes = skipped = 0
            skip_reasons = Counter()
            grad_scaler_scale_start = float(grad_scaler.get_scale())
            epoch_base_health = {
                "optimizer_step_attempts": int(
                    training_health["optimizer_step_attempts"]
                ),
                "successful_optimizer_steps": int(
                    training_health["successful_optimizer_steps"]
                ),
                "skipped_nonfinite_steps": int(
                    training_health["skipped_nonfinite_steps"]
                ),
                "maximum_epoch_skipped_ratio": float(
                    training_health["maximum_epoch_skipped_ratio"]
                ),
            }
            pending_epoch_row = None

        def _commit_c2_recovery(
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
                and attempts % PERIODIC_RECOVERY_INTERVAL_STEPS != 0
            ):
                return
            save_clean_stagec2_checkpoint(
                output_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                grad_scaler=grad_scaler,
                epoch=checkpoint_epoch,
                global_step=global_step,
                best=best,
                formal_history=formal_history,
                training_health=training_health,
                identity_paths=identities,
                b3_parent_sha256=b3_report["sha256"],
                b3_state_sha256=parent_state_before,
                extra=checkpoint_extra(
                    checkpoint_phase=phase,
                    resume_epoch=(
                        epoch + 1
                        if phase == EPOCH_COMMITTED
                        else epoch
                    ),
                    resume_cursor=next_cursor,
                    sample_sequence_identity=resume_sequence_identity,
                    epoch_loss_sums=epoch_losses,
                    epoch_attempts=attempts,
                    epoch_successes=successes,
                    epoch_skipped=skipped,
                    epoch_skip_reasons=skip_reasons,
                    grad_scaler_scale_start=grad_scaler_scale_start,
                    epoch_base_health=epoch_base_health,
                    pending_epoch_row=pending_row,
                    sampler_audit=sampler_audit,
                    parent_before=parent_state_before,
                    parent_after=module_state_sha256(b3),
                    mode="formal",
                    runtime_reproducibility=runtime_reproducibility,
                    source_pt_launch_identity=source_pt_launch_identity,
                    runtime_totals=_runtime_now(),
                ),
            )

        for request_index in range(cursor, len(requests)):
            request = requests[request_index]
            attempts += 1
            result = train_one_request(
                row=train_lookup[
                    (request.source_group_id, request.frame_local_idx)
                ],
                source_group_id=request.source_group_id,
                frame_local_idx=request.frame_local_idx,
                bridge=bridge,
                target_cache=target_cache,
                b3=b3,
                model=model,
                loss_fn=loss_fn,
                optimizer=optimizer,
                grad_scaler=grad_scaler,
                device=requested_device,
                amp=amp,
            )
            if result["success"]:
                successes += 1
                global_step += 1
                for name, value in result["losses"].items():
                    epoch_losses[name] += float(value)
            else:
                skipped += 1
                skip_reason = str(result.get("skip_reason", "UNKNOWN"))
                skip_reasons[skip_reason] += 1
                if skip_reason == "AMP_OVERFLOW_STEP_SKIPPED":
                    training_health["amp_overflow_skipped_steps"] = (
                        int(
                            training_health.get(
                                "amp_overflow_skipped_steps", 0
                            )
                        )
                        + 1
                    )
            _commit_c2_recovery(
                phase=TRAINING_IN_PROGRESS,
                next_cursor=request_index + 1,
                pending_row=None,
                checkpoint_epoch=epoch - 1,
            )
        if not pending_validation_resume:
            skipped_ratio = skipped / max(attempts, 1)
            training_health["optimizer_step_attempts"] = (
                int(epoch_base_health["optimizer_step_attempts"])
                + attempts
            )
            training_health["successful_optimizer_steps"] = (
                int(epoch_base_health["successful_optimizer_steps"])
                + successes
            )
            training_health["skipped_nonfinite_steps"] = (
                int(epoch_base_health["skipped_nonfinite_steps"])
                + skipped
            )
            training_health["skipped_ratio"] = (
                training_health["skipped_nonfinite_steps"]
                / max(training_health["optimizer_step_attempts"], 1)
            )
            training_health["maximum_epoch_skipped_ratio"] = max(
                float(
                    epoch_base_health["maximum_epoch_skipped_ratio"]
                ),
                skipped_ratio,
            )
            if (
                attempts <= 0
                or successes <= 0
                or skipped_ratio >= NONFINITE_SKIP_RATE_LIMIT
                or training_health["skipped_ratio"]
                >= NONFINITE_SKIP_RATE_LIMIT
            ):
                atomic_json(
                    output_dir / "training_health.json",
                    training_health,
                )
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_GRADIENT_STABILITY: "
                    f"epoch={epoch}, attempts={attempts}, "
                    f"successes={successes}, "
                    f"epoch_skipped_ratio={skipped_ratio:.6g}, "
                    "total_skipped_ratio="
                    f"{training_health['skipped_ratio']:.6g}"
                )
            scheduler.step()
            epoch_record = {
                "epoch": epoch,
                "attempts": attempts,
                "successful_steps": successes,
                "skipped_nonfinite_steps": skipped,
                "skipped_ratio": skipped_ratio,
                "skip_reasons": json.dumps(
                    dict(skip_reasons), sort_keys=True
                ),
                "global_step": global_step,
                "learning_rate_adapter": optimizer.param_groups[0]["lr"],
                "learning_rate_heads": optimizer.param_groups[1]["lr"],
                "grad_scaler_scale_start": grad_scaler_scale_start,
                "grad_scaler_scale_end": float(grad_scaler.get_scale()),
                "elapsed_seconds": time.perf_counter() - epoch_start,
                "sampler_request_sha256": sampler_audit[
                    "request_sha256"
                ],
                "sampler_unique_groups": sampler_audit[
                    "unique_source_groups"
                ],
                "sampler_repeat_ratio": sampler_audit["repeat_ratio"],
                **{
                    f"mean_{name}": value / max(successes, 1)
                    for name, value in sorted(epoch_losses.items())
                },
            }
            pending_epoch_row = dict(epoch_record)
            _commit_c2_recovery(
                phase=PENDING_VALIDATION,
                next_cursor=len(requests),
                pending_row=epoch_record,
                checkpoint_epoch=epoch,
                force=True,
            )
        else:
            if pending_epoch_row is None:
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_PENDING_EPOCH_ROW_MISSING"
                )
            epoch_record = dict(pending_epoch_row)
            skipped_ratio = float(epoch_record["skipped_ratio"])

        parent_after = module_state_sha256(b3)
        if parent_after != parent_state_before:
            raise RuntimeError("FAIL_CLEAN_STAGEC2_PARENT_INVARIANCE")
        improved = False
        if epoch in FORMAL_VALIDATION_EPOCHS:
            validation = full_validation(
                b3=b3,
                model=model,
                loss_fn=loss_fn,
                bridge=bridge,
                validation_rows=validation_rows,
                device=requested_device,
                amp=amp,
            )
            assert_validation_safe(validation)
            validation["epoch"] = epoch
            validation["checkpoint_selection_metric"] = (
                "graph_balanced_validation_loss_total_minimum"
            )
            formal_history.append(validation)
            score = float(validation["loss"]["loss_total"])
            previous = best["validation_loss_total"]
            if previous is None or score < float(previous):
                improved = True
                best = {
                    "epoch": epoch,
                    "validation_loss_total": score,
                    "checkpoint": str(
                        (output_dir / "best_formal.pt").resolve()
                    ),
                }

        transaction = dict(
            training_health.get("checkpoint_transaction", {})
        )
        transaction["last_commit_epoch"] = epoch
        transaction["best_promotion_required"] = improved
        training_health["checkpoint_transaction"] = transaction
        training_health["committed_epoch_row"] = dict(epoch_record)

        def _commit_last() -> Mapping[str, Any]:
            return save_clean_stagec2_checkpoint(
                output_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                grad_scaler=grad_scaler,
                epoch=epoch,
                global_step=global_step,
                best=best,
                formal_history=formal_history,
                training_health=training_health,
                identity_paths=identities,
                b3_parent_sha256=b3_report["sha256"],
                b3_state_sha256=parent_state_before,
                extra=checkpoint_extra(
                    checkpoint_phase=EPOCH_COMMITTED,
                    resume_epoch=epoch + 1,
                    resume_cursor=0,
                    sample_sequence_identity=resume_sequence_identity,
                    epoch_loss_sums={},
                    epoch_attempts=0,
                    epoch_successes=0,
                    epoch_skipped=0,
                    epoch_skip_reasons={},
                    grad_scaler_scale_start=float(
                        grad_scaler.get_scale()
                    ),
                    epoch_base_health={},
                    pending_epoch_row=None,
                    sampler_audit=sampler_audit,
                    parent_before=parent_state_before,
                    parent_after=parent_after,
                    mode="formal",
                    runtime_reproducibility=runtime_reproducibility,
                    source_pt_launch_identity=source_pt_launch_identity,
                    runtime_totals=_runtime_now(),
                ),
            )

        transaction_result = commit_last_then_promote_best(
            save_last=_commit_last,
            last_path=output_dir / "last.pt",
            best_path=output_dir / "best_formal.pt",
            improved=improved,
        )
        transaction["last_commit_sha256"] = transaction_result[
            "last_sha256"
        ]
        transaction["best_promoted"] = improved
        training_health["checkpoint_transaction"] = transaction
        candidate_receipt = None
        if epoch in FORMAL_VALIDATION_EPOCHS:
            if not formal_history or int(formal_history[-1]["epoch"]) != epoch:
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_FORMAL_CANDIDATE_VALIDATION_MISSING"
                )
            formal_validation = formal_history[-1]
            candidate_receipt = retain_formal_candidate(
                output_dir=output_dir,
                branch="c2",
                epoch=epoch,
                last_path=output_dir / "last.pt",
                validation=formal_validation,
                selection_metric_name=(
                    "graph_balanced_validation_loss_total"
                ),
                selection_metric_value=float(
                    formal_validation["loss"]["loss_total"]
                ),
                component_health=formal_validation[
                    "prediction_component_health"
                ],
                required_components=(
                    "SDV14_graph_onset_logit",
                    "SDV15_graph_onset_logit",
                    "SDV14_node_active_logit",
                    "SDV14_positive_magnitude",
                    "SDV14_continuous",
                    "SDV15_node_active_logit",
                    "SDV15_hotspot_score",
                ),
            )
        checkpoint_phase = EPOCH_COMMITTED
        resume_cursor = 0
        epoch_loss_sums_resume = {}
        epoch_attempts_resume = 0
        epoch_successes_resume = 0
        epoch_skipped_resume = 0
        epoch_skip_reasons_resume = {}
        grad_scaler_scale_start_resume = None
        epoch_base_health_resume = {}
        pending_epoch_row = None
        if epoch in FORMAL_VALIDATION_EPOCHS:
            materialize_formal_history(output_dir, formal_history)

        # ``last.pt`` is the epoch commit source.  Derived CSV/JSON files are
        # materialized only after the checkpoint (and any formal refresh)
        # commits, so a crash can be reconciled deterministically.
        training_history = [
            row
            for row in training_history
            if int(row.get("epoch", -1)) < epoch
        ]
        training_history.append(epoch_record)
        atomic_csv(output_dir / "training_history.csv", training_history)
        atomic_json(
            output_dir / f"sampler_epoch_{epoch:02d}.json", sampler_audit
        )
        if candidate_receipt is not None:
            atomic_json(
                output_dir
                / f"formal_candidate_epoch_{epoch:02d}_receipt.json",
                candidate_receipt,
            )
        safe_stop = formal_safe_stop_request(output_dir)
        if safe_stop is not None:
            atomic_json(
                output_dir / "formal_safe_stop_receipt.json",
                {
                    "verdict": "SAFE_STOPPED_AFTER_EPOCH_COMMIT",
                    "branch": "c2",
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
                "SAFE_STOP_V60_C2_AFTER_COMMITTED_EPOCH_LOW_DISK"
            )

    return write_formal_report(
        verdict="PASS_CLEAN_STAGEC2_FORMAL_TRAINING",
        epochs_completed=FORMAL_EPOCHS,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("contract", "smoke", "small_overfit", "formal"),
        default="contract",
    )
    parser.add_argument("--b3_checkpoint", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=GOVERNANCE / "clean_dev_manifest.csv",
    )
    parser.add_argument(
        "--scaler_manifest",
        type=Path,
        default=V60_ROOT / "02_scalers/outputs/v60_frozen_scaler_manifest.json",
    )
    parser.add_argument("--target_cache_report", type=Path, required=True)
    parser.add_argument(
        "--frozen_plan",
        type=Path,
        default=GOVERNANCE / "frozen_retraining_plan.json",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--sequence_identity_manifest", type=Path)
    parser.add_argument("--sequence_branch_config", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--amp", type=int, choices=(0, 1), default=1)
    parser.add_argument("--max_epochs", type=int, default=FORMAL_EPOCHS)
    parser.add_argument(
        "--graphs_per_epoch", type=int, default=FORMAL_GRAPHS_PER_EPOCH
    )
    parser.add_argument("--smoke_steps", type=int, default=2)
    parser.add_argument("--overfit_steps", type=int, default=20)
    parser.add_argument("--overfit_min_reduction", type=float, default=0.05)
    args = parser.parse_args(argv)
    if args.smoke_steps < 2 or args.overfit_steps < 2:
        parser.error("smoke/overfit steps must be >=2")
    return args


def main() -> None:
    result = run(parse_args())
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
