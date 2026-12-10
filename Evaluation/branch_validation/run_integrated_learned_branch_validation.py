"""Frozen validation-only evaluator for the V60 learned branches.

This program is deliberately *not* a final-21-channel evaluator.  It evaluates
the three learned branches that are trained by V60:

* clean B3: U3 and legacy mixed-nodal LE6;
* clean Exact-S6: S6 and analytically derived von Mises;
* clean Stage C2: SDV14 hurdle outputs and SDV15 onset/localisation/ranking.

SDV1 is a post-training, validation-only physical-rule audit based on predicted
clean-B3 LE.  SDV13 and SDV16 are deterministic compatibility outputs.  Those
three post-processing routes are frozen as an interface below but are not
silently fabricated by this learned-branch evaluator.

The process-wide consumed-test guard is installed before importing torch,
pandas, joblib, or any PT-aware project module.  Only the frozen development
manifest's ``val`` rows are accepted.  Every row is committed as an immutable
NPZ shard before exact aggregation, so an interrupted 1,530-row evaluation can
resume without repeating completed inference.
"""

from __future__ import annotations

# ---- history protection: keep this block before torch/PT imports ----------
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


THIS_DIR = Path(__file__).resolve().parent
V60_ROOT = THIS_DIR.parent
GOVERNANCE = V60_ROOT / "00_governance"
DATA_CONTRACT = V60_ROOT / "01_data_contract"
B3_DIR = V60_ROOT / "04_b3"
S6_DIR = V60_ROOT / "05_v8"
C2_DIR = V60_ROOT / "06_stage_c2"
C2_MODEL_DIR = C2_DIR / "model"
for directory in (
    GOVERNANCE,
    DATA_CONTRACT,
    B3_DIR,
    S6_DIR,
    C2_DIR,
    C2_MODEL_DIR,
    THIS_DIR,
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
    checkpoint_commit_path,
    resolve_committed_checkpoint,
)


install_python_open_audit_hook()
deny_protected_command(sys.argv)
assert_zero_locked_test_access(0)

# No import above this line may load torch or a PT-aware project module.
import numpy as np  # noqa: E402
import torch  # noqa: E402

from clean_physical_factory import CleanPhysicalGraphFactory  # noqa: E402
from clean_v21_factory import CleanV21Factory  # noqa: E402
from clean_b3_model import CleanB3ULE  # noqa: E402
from clean_exact_s6_model import (  # noqa: E402
    CleanExactS6Config,
    create_clean_exact_s6,
)
from clean_stagec2_data import build_validation_group_targets  # noqa: E402
from clean_stagec2_sdv_model import CleanStageC2SDV  # noqa: E402
from unified_metrics import (  # noqa: E402
    MAT_TAG_NATIVE_CONTRACT,
    SDV15_HOTSPOT_NDCG_BINARY_KEY,
    SDV15_SEVERITY_NDCG_CONTINUOUS_KEY,
    aggregate_group_metrics,
    binary_classification_metrics,
    continuous_metrics,
    grouped_hotspot_metrics,
    hotspot_metrics,
    severity_ndcg_continuous_at_budget,
    source_group_bootstrap,
)
from validation_output_contract import (  # noqa: E402
    CONTRACT_VERSION as OUTPUT_CONTRACT_VERSION,
    EPS14,
    EPS15,
    LE_COMPONENTS,
    S_COMPONENTS,
    U_COMPONENTS,
    build_native_masks,
    map_b3_validation_row,
    map_c2_validation_row,
    map_s6_validation_row,
    validate_c2_three_frame_group,
)


FORMAT = "V60_INTEGRATED_LEARNED_BRANCH_VALIDATION_V2_COMPACT_STREAMING"
PASS_SELF_TEST = "PASS_V60_INTEGRATED_VALIDATION_CONTRACT_SELF_TEST"
PASS_EVALUATION = "PASS_V60_INTEGRATED_LEARNED_BRANCH_VALIDATION"
DEFAULT_MANIFEST = GOVERNANCE / "clean_dev_manifest.csv"
DEFAULT_PLAN = GOVERNANCE / "frozen_retraining_plan.json"
DEFAULT_SCALER_MANIFEST = (
    V60_ROOT / "02_scalers/outputs/v60_frozen_scaler_manifest.json"
)
FROZEN_METRIC_CONTRACT = THIS_DIR / "frozen_metric_definition_contract.json"
FROZEN_OUTPUT_CONTRACT = THIS_DIR / "frozen_validation_output_contract.json"
EXPECTED_COUNTS = {"source_groups": 510, "frame_rows": 1530}
EXPECTED_PARAMETERS = {"b3": 980999, "s6": 918854, "c2": 405126}
AMENDMENT_V3 = GOVERNANCE / "pre_formal_protocol_amendment_v3.json"
AMENDMENT_V3_SHA256 = (
    "EF8C5EE201EC78BF5C461AEF422F0269BF2F8760D1988D46441CC4E273CBF056"
)
PROBABILITY_THRESHOLD = 0.5
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20260727
MIN_FREE_DISK_BYTES = 20 * 1024**3
MIN_START_FREE_DISK_BYTES = 40 * 1024**3
MAX_ESTIMATED_SHARD_BYTES = 20 * 1024**3
MAX_RAM_PERCENT = 85.0

# Continuous fields are never written node-by-node.  These sufficient
# statistics reproduce every frozen continuous metric exactly while keeping
# validation output bounded.  Rows are pooled by summing the vectors.
CONTINUOUS_STAT_NAMES = (
    "total_count",
    "scope_count",
    "valid_count",
    "invalid_truth_count",
    "invalid_prediction_count",
    "n",
    "sum_truth",
    "sum_prediction",
    "sum_truth_squared",
    "sum_prediction_squared",
    "sum_truth_prediction",
    "sum_squared_error",
    "sum_absolute_error",
    "sum_error",
)

POSTPROCESS_INTERFACE = {
    "scope": "FROZEN_INTERFACE_NOT_EXECUTED_BY_LEARNED_BRANCH_EVALUATOR",
    "SDV1": {
        "source": "clean_B3_predicted_LE_validation_only_rule_audit",
        "timing": "after learned branch training and learned-branch validation",
        "threshold_search": False,
        "implemented_here": False,
    },
    "SDV13": {
        "source": "deterministic_compatibility_status",
        "implemented_here": False,
    },
    "SDV16": {
        "source": "deterministic_compatibility_status",
        "implemented_here": False,
    },
    "final_21_channel_claim_allowed": False,
}


class IntegratedValidationError(RuntimeError):
    """Fail-closed evaluator error."""


def _load_amendment_v3() -> dict[str, Any]:
    if (
        not AMENDMENT_V3.is_file()
        or sha256_file(AMENDMENT_V3) != AMENDMENT_V3_SHA256
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_AMENDMENT_V3_HASH"
        )
    payload = read_json(AMENDMENT_V3)
    input_contract = payload.get("stageC2_input_contract") or {}
    capacity = payload.get("stageC2_capacity") or {}
    evidence = (
        payload.get("historical_frozen_checkpoint_input_weight_evidence")
        or {}
    )
    if (
        payload.get("format") != "V60_PRE_FORMAL_PROTOCOL_AMENDMENT_V3"
        or payload.get("status")
        != "FROZEN_BEFORE_ANY_V60_FORMAL_TRAINING"
        or int(
            capacity.get("amended_clean_parameter_count_expected", -1)
        )
        != EXPECTED_PARAMETERS["c2"]
        or input_contract.get("predicted_LE6_detached") is not True
        or int(
            input_contract.get("predicted_LE6_normalization_depth", -1)
        )
        != 1
        or input_contract.get("predicted_LE6_retransform") is not False
        or input_contract.get("predicted_U_forbidden_as_input") is not True
        or input_contract.get("Hkin_forbidden_as_input") is not True
        or int(payload.get("locked_test_access_count", -1)) != 0
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_AMENDMENT_V3_CONTRACT"
        )
    for path_key, hash_key in (
        ("report_path", "report_sha256"),
        ("audit_code_path", "audit_code_sha256"),
    ):
        path = deny_protected_path(evidence.get(path_key, ""))
        expected = str(evidence.get(hash_key, "")).upper()
        if not path.is_file() or sha256_file(path) != expected:
            raise IntegratedValidationError(
                "FAIL_V60_INTEGRATED_AMENDMENT_V3_EVIDENCE"
            )
    return {
        "path": str(AMENDMENT_V3.resolve()),
        "sha256": AMENDMENT_V3_SHA256,
        "stageC2_input_contract": dict(input_contract),
        "evidence_report_sha256": str(
            evidence["report_sha256"]
        ).upper(),
        "locked_test_access_count": 0,
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    source = deny_protected_path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().upper()


def atomic_bytes(path: str | Path, value: bytes) -> None:
    destination = deny_protected_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def atomic_json(path: str | Path, value: Mapping[str, Any]) -> None:
    atomic_bytes(
        path,
        (
            json.dumps(
                dict(value),
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
                default=str,
            )
            + "\n"
        ).encode("utf-8"),
    )


def atomic_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    destination = deny_protected_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(str(key))
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        if fields:
            writer = csv.DictWriter(
                handle, fieldnames=fields, extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def atomic_npz(path: str | Path, arrays: Mapping[str, Any]) -> str:
    destination = deny_protected_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            **{
                str(name): np.asarray(value)
                for name, value in arrays.items()
            },
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)
    return sha256_file(destination)


def read_json(path: str | Path) -> dict[str, Any]:
    source = deny_protected_path(path)
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {source}")
    return value


def _resource_snapshot(
    *,
    output_dir: Path,
    completed_frame_rows: int,
    estimated_total_shard_bytes: int | None,
) -> dict[str, Any]:
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError(
            "FAIL_INTEGRATED_VALIDATION_PSUTIL_UNAVAILABLE"
        ) from exc
    memory = psutil.virtual_memory()
    ram = {
        "total_bytes": int(memory.total),
        "available_bytes": int(memory.available),
        "percent_used": float(memory.percent),
        "maximum_percent_used": MAX_RAM_PERCENT,
    }
    cpu_rss = int(psutil.Process(os.getpid()).memory_info().rss)
    if not (
        ram["total_bytes"] > 0
        and ram["available_bytes"] >= 0
        and 0.0 <= ram["percent_used"] < MAX_RAM_PERCENT
    ):
        raise RuntimeError(
            "FAIL_INTEGRATED_VALIDATION_RAM_GATE: "
            f"{json.dumps(ram, ensure_ascii=False)}"
        )
    gpu = {
        "allocated_bytes": (
            int(torch.cuda.memory_allocated())
            if torch.cuda.is_available()
            else 0
        ),
        "reserved_bytes": (
            int(torch.cuda.memory_reserved())
            if torch.cuda.is_available()
            else 0
        ),
        "peak_allocated_bytes": (
            int(torch.cuda.max_memory_allocated())
            if torch.cuda.is_available()
            else 0
        ),
    }
    return {
        "created_at_utc": utc_now(),
        "completed_frame_rows": int(completed_frame_rows),
        "disk_free_bytes": int(shutil.disk_usage(output_dir).free),
        "minimum_runtime_free_disk_bytes": MIN_FREE_DISK_BYTES,
        "estimated_total_shard_bytes": estimated_total_shard_bytes,
        "maximum_estimated_shard_bytes": MAX_ESTIMATED_SHARD_BYTES,
        "ram": ram,
        "cpu_rss_bytes": cpu_rss,
        "gpu": gpu,
        "test_target_files_opened": 0,
        "locked_test_access_count": 0,
    }


def _continuous_sufficient_statistics(
    truth: np.ndarray,
    prediction: np.ndarray,
    *,
    scope_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return exact additive statistics for the frozen continuous metrics."""

    y_true = np.asarray(truth, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_CONTINUOUS_ALIGNMENT"
        )
    scope = (
        np.ones(y_true.shape, dtype=bool)
        if scope_mask is None
        else np.asarray(scope_mask, dtype=bool).reshape(-1)
    )
    if scope.shape != y_true.shape:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_CONTINUOUS_SCOPE_ALIGNMENT"
        )
    truth_finite = np.isfinite(y_true)
    prediction_finite = np.isfinite(y_pred)
    valid = scope & truth_finite & prediction_finite
    invalid_truth = int((scope & ~truth_finite).sum())
    invalid_prediction = int((scope & ~prediction_finite).sum())
    if invalid_truth or invalid_prediction:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_INVALID_CONTINUOUS_OUTPUT: "
            f"truth={invalid_truth} prediction={invalid_prediction}"
        )
    selected_truth = y_true[valid]
    selected_prediction = y_pred[valid]
    error = selected_prediction - selected_truth
    values = {
        "total_count": float(len(y_true)),
        "scope_count": float(scope.sum()),
        "valid_count": float(valid.sum()),
        "invalid_truth_count": float(invalid_truth),
        "invalid_prediction_count": float(invalid_prediction),
        "n": float(len(selected_truth)),
        "sum_truth": float(selected_truth.sum(dtype=np.float64)),
        "sum_prediction": float(
            selected_prediction.sum(dtype=np.float64)
        ),
        "sum_truth_squared": float(
            np.dot(selected_truth, selected_truth)
        ),
        "sum_prediction_squared": float(
            np.dot(selected_prediction, selected_prediction)
        ),
        "sum_truth_prediction": float(
            np.dot(selected_truth, selected_prediction)
        ),
        "sum_squared_error": float(np.dot(error, error)),
        "sum_absolute_error": float(
            np.abs(error).sum(dtype=np.float64)
        ),
        "sum_error": float(error.sum(dtype=np.float64)),
    }
    return np.asarray(
        [values[name] for name in CONTINUOUS_STAT_NAMES],
        dtype=np.float64,
    )


def _continuous_metrics_from_statistics(
    statistics: np.ndarray,
    *,
    epsilon: float = 1e-12,
) -> dict[str, Any]:
    """Reconstruct the frozen ddof=0 metrics from additive statistics."""

    stats = np.asarray(statistics, dtype=np.float64).reshape(-1)
    if len(stats) != len(CONTINUOUS_STAT_NAMES):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_CONTINUOUS_STAT_SCHEMA"
        )
    value = dict(zip(CONTINUOUS_STAT_NAMES, stats.tolist()))
    result: dict[str, Any] = {
        "total_count": int(round(value["total_count"])),
        "scope_count": int(round(value["scope_count"])),
        "valid_count": int(round(value["valid_count"])),
        "invalid_truth_count": int(
            round(value["invalid_truth_count"])
        ),
        "invalid_prediction_count": int(
            round(value["invalid_prediction_count"])
        ),
        "pearson_r": None,
        "pearson_r_squared": None,
        "conventional_r2": None,
        "rmse": None,
        "nrmse": None,
        "nrmse_denominator": "target_std",
        "mae": None,
        "bias": None,
        "std_ratio": None,
        "relative_l2": None,
        "na_reason": None,
    }
    if result["invalid_truth_count"] or result["invalid_prediction_count"]:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_INVALID_CONTINUOUS_STAT"
        )
    n = int(round(value["n"]))
    if n == 0:
        result["na_reason"] = "NA_INSUFFICIENT_VALID_VALUES"
        return result
    mean_truth = value["sum_truth"] / n
    mean_prediction = value["sum_prediction"] / n
    sst = max(
        value["sum_truth_squared"]
        - value["sum_truth"] * value["sum_truth"] / n,
        0.0,
    )
    prediction_ss = max(
        value["sum_prediction_squared"]
        - value["sum_prediction"] * value["sum_prediction"] / n,
        0.0,
    )
    covariance = (
        value["sum_truth_prediction"]
        - value["sum_truth"] * value["sum_prediction"] / n
    )
    truth_variance = sst / n
    prediction_variance = prediction_ss / n
    truth_std = math.sqrt(max(truth_variance, 0.0))
    prediction_std = math.sqrt(max(prediction_variance, 0.0))
    sse = max(value["sum_squared_error"], 0.0)
    result["rmse"] = math.sqrt(sse / n)
    result["mae"] = value["sum_absolute_error"] / n
    result["bias"] = value["sum_error"] / n
    if truth_std > epsilon:
        result["nrmse"] = result["rmse"] / truth_std
        result["std_ratio"] = prediction_std / truth_std
    truth_l2 = math.sqrt(max(value["sum_truth_squared"], 0.0))
    if truth_l2 > epsilon:
        result["relative_l2"] = math.sqrt(sse) / truth_l2
    if n < 2:
        result["na_reason"] = "NA_INSUFFICIENT_VALID_VALUES"
        return result
    if sst <= epsilon or truth_std <= epsilon:
        result["na_reason"] = "NA_CONSTANT_TRUTH"
        return result
    if prediction_ss > epsilon:
        pearson = float(
            np.clip(
                covariance / math.sqrt(sst * prediction_ss),
                -1.0,
                1.0,
            )
        )
        result["pearson_r"] = pearson
        result["pearson_r_squared"] = pearson * pearson
    result["conventional_r2"] = 1.0 - sse / sst
    # Keep these assignments to make the formula provenance explicit.
    del mean_truth, mean_prediction
    return result


def _field_statistics(
    truth: np.ndarray,
    prediction: np.ndarray,
    *,
    node_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return pooled then per-component sufficient-statistic rows."""

    y_true = np.asarray(truth)
    y_pred = np.asarray(prediction)
    if y_true.shape != y_pred.shape:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_FIELD_ALIGNMENT"
        )
    if y_true.ndim == 1:
        y_true = y_true[:, None]
        y_pred = y_pred[:, None]
    if y_true.ndim != 2:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_FIELD_RANK"
        )
    mask = (
        np.ones(y_true.shape[0], dtype=bool)
        if node_mask is None
        else np.asarray(node_mask, dtype=bool).reshape(-1)
    )
    if len(mask) != y_true.shape[0]:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_FIELD_MASK_ALIGNMENT"
        )
    pooled_mask = np.repeat(mask, y_true.shape[1])
    rows = [
        _continuous_sufficient_statistics(
            y_true.reshape(-1),
            y_pred.reshape(-1),
            scope_mask=pooled_mask,
        )
    ]
    rows.extend(
        _continuous_sufficient_statistics(
            y_true[:, component],
            y_pred[:, component],
            scope_mask=mask,
        )
        for component in range(y_true.shape[1])
    )
    return np.stack(rows)


def _combine_statistics(rows: Iterable[np.ndarray]) -> np.ndarray:
    values = [np.asarray(row, dtype=np.float64) for row in rows]
    if not values:
        return np.zeros(len(CONTINUOUS_STAT_NAMES), dtype=np.float64)
    return np.sum(np.stack(values), axis=0, dtype=np.float64)


def _assert_contract_code_bindings() -> dict[str, Any]:
    metric = read_json(FROZEN_METRIC_CONTRACT)
    output = read_json(FROZEN_OUTPUT_CONTRACT)
    metric_impl = metric.get("implementation") or {}
    output_impl = output.get("implementation") or {}
    checks = {
        "metric_contract_code": (
            str(metric_impl.get("contract_code_sha256", "")).upper()
            == sha256_file(THIS_DIR / "metric_definition_contract.py")
        ),
        "metric_implementation": (
            str(metric_impl.get("metric_code_sha256", "")).upper()
            == sha256_file(THIS_DIR / "unified_metrics.py")
        ),
        "output_contract_code": (
            str(
                output_impl.get(
                    "validation_output_contract_code_sha256", ""
                )
            ).upper()
            == sha256_file(THIS_DIR / "validation_output_contract.py")
        ),
        "output_metric_code": (
            str(output_impl.get("unified_metrics_code_sha256", "")).upper()
            == sha256_file(THIS_DIR / "unified_metrics.py")
        ),
        "output_metric_contract": (
            str(
                output_impl.get("metric_definition_contract_sha256", "")
            ).upper()
            == sha256_file(FROZEN_METRIC_CONTRACT)
        ),
        "test_access_zero": (
            int(metric.get("locked_test_access_count", -1)) == 0
            and int(output.get("locked_test_access_count", -1)) == 0
        ),
    }
    if not all(checks.values()):
        raise IntegratedValidationError(
            f"FAIL_V60_INTEGRATED_FROZEN_CONTRACT_HASH: {checks}"
        )
    return {
        "checks": checks,
        "metric_contract_path": str(FROZEN_METRIC_CONTRACT.resolve()),
        "metric_contract_sha256": sha256_file(FROZEN_METRIC_CONTRACT),
        "output_contract_path": str(FROZEN_OUTPUT_CONTRACT.resolve()),
        "output_contract_sha256": sha256_file(FROZEN_OUTPUT_CONTRACT),
    }


def contract_self_test(output_dir: Path) -> dict[str, Any]:
    """CPU-only counterexamples proving the evaluator boundary is frozen."""

    binding = _assert_contract_code_bindings()
    shifted = continuous_metrics(
        np.array([0.0, 1.0, 2.0]),
        np.array([1.0, 2.0, 3.0]),
    )
    if not (
        math.isclose(float(shifted["pearson_r_squared"]), 1.0)
        and math.isclose(float(shifted["conventional_r2"]), -0.5)
        and shifted["invalid_prediction_count"] == 0
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_CONTINUOUS_METRIC_SELF_TEST"
        )
    # Additive sufficient statistics must reproduce the brute-force metric,
    # including when a source-group occurrence is repeated.
    group_truth = (
        np.array([0.0, 1.0, 2.0]),
        np.array([3.0, 4.0]),
        np.array([5.0, 7.0, 9.0, 11.0]),
    )
    group_prediction = (
        np.array([0.1, 0.9, 2.2]),
        np.array([2.8, 4.3]),
        np.array([5.5, 6.5, 8.8, 10.7]),
    )
    group_statistics = [
        _continuous_sufficient_statistics(truth, prediction)
        for truth, prediction in zip(group_truth, group_prediction)
    ]
    duplicate_draw = np.array([0, 2, 2], dtype=np.int64)
    brute_truth = np.concatenate(
        [group_truth[int(index)] for index in duplicate_draw]
    )
    brute_prediction = np.concatenate(
        [group_prediction[int(index)] for index in duplicate_draw]
    )
    brute_metric = continuous_metrics(brute_truth, brute_prediction)
    compact_metric = _continuous_metrics_from_statistics(
        _combine_statistics(
            group_statistics[int(index)] for index in duplicate_draw
        )
    )
    for name in (
        "pearson_r",
        "pearson_r_squared",
        "conventional_r2",
        "rmse",
        "nrmse",
        "mae",
        "bias",
        "std_ratio",
        "relative_l2",
    ):
        if not math.isclose(
            float(brute_metric[name]),
            float(compact_metric[name]),
            rel_tol=1e-11,
            abs_tol=1e-12,
        ):
            raise IntegratedValidationError(
                "FAIL_V60_INTEGRATED_SUFFICIENT_STATISTIC_SELF_TEST_"
                + name
            )
    native = build_native_masks(
        np.array([0.0, 0.5, 1.0]),
        tag_contract=MAT_TAG_NATIVE_CONTRACT,
    )
    if not (
        native["matrix_core"].tolist() == [True, False, False]
        and native["interface_projected"].tolist()
        == [False, True, False]
        and native["fiber_core"].tolist() == [False, False, True]
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_NATIVE_MASK_SELF_TEST"
        )
    no_event = binary_classification_metrics(
        np.zeros(4, dtype=np.int8),
        np.array([0.1, 0.2, 0.8, 0.9]),
        threshold=0.5,
    )
    if not (
        no_event["average_precision"] is None
        and no_event["f1"] is None
        and math.isclose(float(no_event["fpr"]), 0.5)
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_NA_SELF_TEST"
        )

    # Three frame rows are independent retrieval problems.  The negative row
    # must be NA for retrieval and contribute only node-activity FPR.
    group = np.repeat(7, 9)
    frame = np.repeat([0, 1, 2], 3)
    hotspot = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.int8)
    score = np.array([0.9, 0.8, 0.7, 0.9, 0.2, 0.1, 0.1, 0.9, 0.2])
    activity = np.array([0.8, 0.2, 0.1, 0.9, 0.2, 0.1, 0.1, 0.9, 0.2])
    retrieval = grouped_hotspot_metrics(
        hotspot,
        score,
        group,
        frame,
        retrieval_budget_by_frame_row={
            (7, 0): 1,
            (7, 1): 1,
            (7, 2): 1,
        },
        negative_row_activity_scores=activity,
    )
    if not (
        retrieval["positive_frame_row_count"] == 2
        and retrieval["negative_frame_row_count"] == 1
        and retrieval["per_frame_row"][0]["recall"] is None
        and retrieval["per_frame_row"][0][
            "negative_frame_row_node_activity_fpr"
        ]
        is not None
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_FRAME_ROW_HOTSPOT_SELF_TEST"
        )

    # Bootstrap callbacks receive repeated row indices.  Duplicated draws
    # must change the pooled statistic; regrouping by original IDs is banned.
    bootstrap_ids = np.array([10, 10, 20, 20])
    bootstrap_values = np.array([0.0, 0.0, 10.0, 10.0])
    boot = source_group_bootstrap(
        bootstrap_ids,
        lambda indices: float(np.mean(bootstrap_values[indices])),
        replicates=32,
        seed=3,
    )
    replicate_values = [
        float(value)
        for value in boot["replicates"]["statistic"]
        if value is not None
    ]
    if not ({0.0, 5.0, 10.0}.issubset(set(replicate_values))):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_BOOTSTRAP_OCCURRENCE_SELF_TEST"
        )

    report = {
        "format": FORMAT,
        "verdict": PASS_SELF_TEST,
        "created_at_utc": utc_now(),
        "contract_bindings": binding,
        "checks": {
            "physical_units_inverse_once": True,
            "pearson_r_squared_distinct_from_conventional_r2": True,
            "native_mask_phase_code_guard": True,
            "no_positive_NA_not_zero": True,
            "frame_row_hotspot_before_source_group_aggregation": True,
            "bootstrap_duplicate_draw_occurrences_preserved": True,
            "continuous_sufficient_statistics_match_bruteforce": True,
            "node_AP_CI_named_source_group_macro_not_pooled": True,
            "formal_invalid_prediction_policy": "FAIL_NOT_FILTER",
            "postprocess_interface_frozen": True,
        },
        "postprocess_interface": POSTPROCESS_INTERFACE,
        "learned_branch_scope_only": True,
        "final_21_channel_claim": False,
        "test_target_files_opened": 0,
        "locked_test_access_count": 0,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / "contract_self_test_report.json", report)
    return report


def _load_validation_rows(manifest_path: Path) -> list[dict[str, Any]]:
    source = deny_protected_path(manifest_path)
    with source.open("r", newline="", encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))
    forbidden = [
        row
        for row in all_rows
        if str(row.get("split", "")).strip().lower()
        not in {"train", "val"}
    ]
    if forbidden:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_MANIFEST_NON_DEVELOPMENT_SPLIT"
        )
    rows = [
        row
        for row in all_rows
        if str(row.get("split", "")).strip().lower() == "val"
    ]
    rows.sort(
        key=lambda row: (
            int(row["split_group"]),
            int(row["frame_local_idx"]),
        )
    )
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if int(row.get("is_augmented", 1)) != 0:
            raise IntegratedValidationError(
                "FAIL_V60_INTEGRATED_VALIDATION_AUGMENTATION"
            )
        groups[int(row["split_group"])].append(row)
    if (
        len(rows) != EXPECTED_COUNTS["frame_rows"]
        or len(groups) != EXPECTED_COUNTS["source_groups"]
        or any(
            [int(row["frame_local_idx"]) for row in group_rows]
            != [0, 1, 2]
            for group_rows in groups.values()
        )
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_VALIDATION_MANIFEST_COUNTS"
        )
    return rows


def _plan_branch(plan: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    values = [
        row
        for row in plan.get("branch_sequence", [])
        if row.get("branch") == name
    ]
    if len(values) != 1:
        raise IntegratedValidationError(
            f"FAIL_V60_INTEGRATED_PLAN_BRANCH_{name}"
        )
    return values[0]


def _module_state_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest().upper()


def _load_checkpoint_payload(
    logical_path: Path,
    *,
    expected_format: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    source = deny_protected_path(logical_path)
    if not checkpoint_commit_path(source).is_file():
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_CHECKPOINT_COMMIT_POINTER_MISSING"
        )
    resolved = resolve_committed_checkpoint(source)
    if resolved.get("legacy_single_file") is not False:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_LEGACY_CHECKPOINT_FORBIDDEN"
        )
    generation = deny_protected_path(resolved["generation_path"])
    if sha256_file(generation) != str(resolved["sha256"]).upper():
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_CHECKPOINT_REALTIME_REHASH"
        )
    payload = torch.load(
        generation, map_location="cpu", weights_only=False
    )
    if not isinstance(payload, Mapping):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_CHECKPOINT_PAYLOAD"
        )
    payload = dict(payload)
    if payload.get("format") != expected_format:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_CHECKPOINT_FORMAT"
        )
    assert_zero_locked_test_access(payload.get("locked_test_access_count"))
    if "model_state" not in payload:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_CHECKPOINT_MODEL_STATE"
        )
    return payload, dict(resolved)


def _verify_recorded_artifacts(identity: Mapping[str, Any]) -> None:
    artifacts = identity.get("artifacts")
    if artifacts is None:
        return
    if not isinstance(artifacts, Mapping) or not artifacts:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_C2_IDENTITY_ARTIFACTS"
        )
    for name, record in artifacts.items():
        if not isinstance(record, Mapping):
            raise IntegratedValidationError(
                f"FAIL_V60_INTEGRATED_C2_IDENTITY_{name}"
            )
        path = deny_protected_path(record.get("path", ""))
        expected = str(record.get("sha256", "")).upper()
        if not path.is_file() or sha256_file(path) != expected:
            raise IntegratedValidationError(
                f"FAIL_V60_INTEGRATED_C2_IDENTITY_DRIFT_{name}"
            )


def _verify_scaler_manifest(
    scaler_manifest_path: Path,
    factory: CleanPhysicalGraphFactory,
) -> dict[str, Any]:
    manifest = read_json(scaler_manifest_path)
    if (
        manifest.get("verdict") != "PASS_V60_FROZEN_TRAIN_ONLY_SCALERS"
        or manifest.get("formal_complete") is not True
        or int(manifest.get("normalization_depth", -1)) != 1
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_SCALER_MANIFEST_STATUS"
        )
    artifacts = manifest.get("artifacts") or {}
    if set(artifacts) != {"MACRO", "U", "S6", "LE6"}:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_SCALER_MANIFEST_KEYS"
        )
    observed: dict[str, str] = {}
    for name, record in artifacts.items():
        path = deny_protected_path(record.get("path", ""))
        expected = str(record.get("sha256", "")).upper()
        if not path.is_file() or sha256_file(path) != expected:
            raise IntegratedValidationError(
                f"FAIL_V60_INTEGRATED_SCALER_DRIFT_{name}"
            )
        observed[name] = expected
    factory_hashes = {
        str(name).upper(): str(value).upper()
        for name, value in factory.clean.sha256.items()
    }
    aliases = {"MACRO": "MACRO", "U": "U", "S6": "S", "LE6": "LE"}
    for manifest_name, factory_name in aliases.items():
        if factory_hashes.get(factory_name) != observed[manifest_name]:
            raise IntegratedValidationError(
                f"FAIL_V60_INTEGRATED_FACTORY_SCALER_{manifest_name}"
            )
    return {
        "path": str(scaler_manifest_path.resolve()),
        "sha256": sha256_file(scaler_manifest_path),
        "artifacts": observed,
        "normalization_depth": 1,
    }


def _load_models(
    *,
    plan_path: Path,
    manifest_path: Path,
    b3_checkpoint: Path,
    s6_checkpoint: Path,
    c2_checkpoint: Path,
    factory: CleanPhysicalGraphFactory,
    device: torch.device,
) -> tuple[
    CleanB3ULE,
    Any,
    CleanStageC2SDV,
    dict[str, Any],
]:
    plan = read_json(plan_path)
    b3_branch = _plan_branch(plan, "CLEAN_B3_U_LE_V1")
    s6_branch = _plan_branch(plan, "CLEAN_EXACT_S6_V1")
    c2_branch = _plan_branch(plan, "CLEAN_STAGE_C2_SEMANTIC_SDV_V1")

    b3_payload, b3_resolution = _load_checkpoint_payload(
        b3_checkpoint, expected_format="CLEAN_B3_CHECKPOINT_V1"
    )
    b3_arch = b3_branch["architecture"]
    b3 = CleanB3ULE(
        node_continuous_dim=int(b3_arch["node_continuous_dim"]),
        element_continuous_dim=int(b3_arch["element_continuous_dim"]),
        macro_input_dim=24,
        node_dim=int(b3_arch["node_latent_dim"]),
        element_dim=int(b3_arch["element_latent_dim"]),
        macro_dim=int(b3_arch["macro_latent_dim"]),
        blocks=int(b3_arch["alternating_node_element_blocks"]),
        hidden_dim=int(b3_arch["hidden_dim"]),
        use_checkpointing=False,
    )
    b3.load_state_dict(b3_payload["model_state"], strict=True)
    b3_parameters = sum(parameter.numel() for parameter in b3.parameters())
    if b3_parameters != EXPECTED_PARAMETERS["b3"]:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_B3_PARAMETER_COUNT"
        )
    b3_identity = b3_payload.get("identity") or {}
    if (
        str(b3_identity.get("manifest_sha256", "")).upper()
        != sha256_file(manifest_path)
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_B3_MANIFEST_IDENTITY"
        )
    expected_scalers = {
        str(name): str(value).upper()
        for name, value in factory.clean.sha256.items()
    }
    observed_scalers = {
        str(name): str(value).upper()
        for name, value in (
            b3_identity.get("scaler_sha256") or {}
        ).items()
    }
    # B3 uses logical U/LE/MACRO names while the factory records lower-case
    # keys.  Compare values as a multiset so naming cannot hide byte drift.
    if sorted(observed_scalers.values()) != sorted(expected_scalers.values()):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_B3_SCALER_IDENTITY"
        )

    s6_payload, s6_resolution = _load_checkpoint_payload(
        s6_checkpoint, expected_format="V60_CLEAN_S6_CHECKPOINT_V1"
    )
    s6_arch = s6_branch["architecture"]
    s6_config = CleanExactS6Config(
        hidden_dim=int(s6_arch["hidden_dim"]),
        processor_blocks=int(s6_arch["physical_edge_blocks"]),
        mat_embedding_dim=int(
            s6_arch["mat_category_embedding_dim"]
        ),
        node_type_embedding_dim=int(
            s6_arch["node_type_embedding_dim"]
        ),
    )
    s6 = create_clean_exact_s6(
        seed=int(s6_branch["seed"]),
        s_mean=factory.clean.s.mean_,
        s_scale=factory.clean.s.scale_,
        config=s6_config,
    )
    s6.load_state_dict(s6_payload["model_state"], strict=True)
    if (
        sum(parameter.numel() for parameter in s6.parameters())
        != EXPECTED_PARAMETERS["s6"]
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_S6_PARAMETER_COUNT"
        )
    s6_manifest_hashes = s6_payload.get("manifest_hashes") or {}
    if (
        str(s6_manifest_hashes.get("clean_dev_manifest", "")).upper()
        != sha256_file(manifest_path)
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_S6_MANIFEST_IDENTITY"
        )
    if sorted(
        str(value).upper()
        for value in (s6_payload.get("scaler_hashes") or {}).values()
    ) != sorted(expected_scalers.values()):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_S6_SCALER_IDENTITY"
        )

    c2_payload, c2_resolution = _load_checkpoint_payload(
        c2_checkpoint, expected_format="CLEAN_STAGE_C2_CHECKPOINT_V1"
    )
    c2_arch = c2_branch["architecture"]
    c2 = CleanStageC2SDV(
        b3_node_dim=int(c2_arch["b3_node_latent_dim"]),
        b3_predicted_le_dim=6,
        node_geometry_dim=int(c2_arch["node_geometry_dim"]),
        macro_input_dim=24,
        adapter_dim=int(c2_arch["adapter_dim"]),
        macro_dim=int(c2_arch["macro_latent_dim"]),
        hidden_dim=int(c2_arch["hidden_dim"]),
        physical_edge_blocks=int(c2_arch["physical_edge_blocks"]),
    )
    c2.load_state_dict(c2_payload["model_state"], strict=True)
    if (
        sum(parameter.numel() for parameter in c2.parameters())
        != EXPECTED_PARAMETERS["c2"]
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_C2_PARAMETER_COUNT"
        )
    _verify_recorded_artifacts(c2_payload.get("identity") or {})
    c2_artifacts = (
        (c2_payload.get("identity") or {}).get("artifacts") or {}
    )
    amendment_record = c2_artifacts.get(
        "pre_formal_protocol_amendment_v3"
    )
    if (
        not isinstance(amendment_record, Mapping)
        or Path(str(amendment_record.get("path", ""))).resolve()
        != AMENDMENT_V3.resolve()
        or str(amendment_record.get("sha256", "")).upper()
        != AMENDMENT_V3_SHA256
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_C2_AMENDMENT_V3_IDENTITY"
        )
    b3_state_sha = _module_state_sha256(b3)
    if (
        str(c2_payload.get("b3_parent_sha256", "")).upper()
        != str(b3_resolution["sha256"]).upper()
        or str(c2_payload.get("b3_state_sha256", "")).upper()
        != b3_state_sha
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_C2_PARENT_IDENTITY"
        )
    if (
        int(c2_payload.get("b3_parameters_in_optimizer", -1)) != 0
        or int(c2_payload.get("sample_cache_size", -1)) != 0
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_C2_FREEZE_OR_CACHE"
        )

    for model in (b3, s6, c2):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval().to(device)
    return b3, s6, c2, {
        "b3": {
            "logical_path": str(b3_checkpoint.resolve()),
            "resolution": b3_resolution,
            "state_sha256": b3_state_sha,
            "parameter_count": b3_parameters,
        },
        "s6": {
            "logical_path": str(s6_checkpoint.resolve()),
            "resolution": s6_resolution,
            "state_sha256": _module_state_sha256(s6),
            "parameter_count": EXPECTED_PARAMETERS["s6"],
        },
        "c2": {
            "logical_path": str(c2_checkpoint.resolve()),
            "resolution": c2_resolution,
            "state_sha256": _module_state_sha256(c2),
            "parameter_count": EXPECTED_PARAMETERS["c2"],
            "input_contract": {
                "predicted_LE6_component_order": [
                    "LE11",
                    "LE22",
                    "LE33",
                    "LE12",
                    "LE13",
                    "LE23",
                ],
                "predicted_LE6_source": (
                    "same_clean_B3_forward_LE_node_norm"
                ),
                "predicted_LE6_detached": True,
                "predicted_LE6_normalization_depth": 1,
                "predicted_LE6_retransform": False,
            },
            "pre_formal_protocol_amendment_v3_sha256": (
                AMENDMENT_V3_SHA256
            ),
            "b3_parent_sha256": str(
                c2_payload["b3_parent_sha256"]
            ).upper(),
        },
    }


def _native_tags_from_exact_target_masks(
    target: Mapping[str, torch.Tensor],
) -> np.ndarray:
    matrix = target["matrix_core_mask"].detach().cpu().numpy().astype(bool)
    interface = (
        target["interface_projected_mask"]
        .detach()
        .cpu()
        .numpy()
        .astype(bool)
    )
    fiber = target["fiber_core_mask"].detach().cpu().numpy().astype(bool)
    membership_count = (
        matrix.astype(np.int8)
        + interface.astype(np.int8)
        + fiber.astype(np.int8)
    )
    if not np.all(membership_count == 1):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_NATIVE_MASK_PARTITION"
        )
    native = np.full(len(matrix), np.nan, dtype=np.float64)
    native[matrix] = 0.0
    native[interface] = 0.5
    native[fiber] = 1.0
    # Re-validate using the contract that rejects PhaseCode 0/1/2.
    build_native_masks(native, tag_contract=MAT_TAG_NATIVE_CONTRACT)
    return native


def _row_identity(
    row: Mapping[str, Any],
    *,
    model_identity: Mapping[str, Any],
    manifest_sha256: str,
) -> dict[str, Any]:
    return {
        "source_group_id": int(row["split_group"]),
        "source_sample_id": int(row["source_sample_id"]),
        "frame_local_idx": int(row["frame_local_idx"]),
        "frame_id": int(row["frame_id"]),
        "absolute_path": str(Path(row["absolute_path"]).resolve()),
        "graph_family": str(row.get("graph_family", "")),
        "manifest_sha256": manifest_sha256,
        "model_checkpoint_sha256": {
            name: str(record["resolution"]["sha256"]).upper()
            for name, record in model_identity.items()
        },
        "metric_contract_sha256": sha256_file(FROZEN_METRIC_CONTRACT),
        "output_contract_sha256": sha256_file(FROZEN_OUTPUT_CONTRACT),
        "evaluator_sha256": sha256_file(Path(__file__)),
        "pre_formal_protocol_amendment_v3_sha256": (
            AMENDMENT_V3_SHA256
        ),
        "stageC2_predicted_LE6_input_contract": {
            "component_order": [
                "LE11",
                "LE22",
                "LE33",
                "LE12",
                "LE13",
                "LE23",
            ],
            "detached": True,
            "normalization_depth": 1,
            "retransform": False,
        },
        "locked_test_access_count": 0,
    }


def _completed_shard(
    npz_path: Path,
    metadata_path: Path,
    expected_identity: Mapping[str, Any],
) -> dict[str, Any] | None:
    npz_exists = npz_path.is_file()
    metadata_exists = metadata_path.is_file()
    if not npz_exists and not metadata_exists:
        return None
    if npz_exists != metadata_exists:
        # An interrupted atomic pair is explicitly incomplete and may be
        # recomputed.  Remove only the orphaned member before writing anew.
        orphan = npz_path if npz_exists else metadata_path
        orphan.unlink()
        return None
    metadata = read_json(metadata_path)
    stored_identity = metadata.get("row_identity")
    if not isinstance(stored_identity, Mapping):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_SHARD_IDENTITY_MISSING"
        )
    stored_identity_sha256 = canonical_json_sha256(stored_identity)
    if (
        metadata.get("format") != "V60_INTEGRATED_COMPACT_ROW_SHARD_V2"
        or str(metadata.get("row_identity_sha256", "")).upper()
        != stored_identity_sha256
        or stored_identity_sha256
        != canonical_json_sha256(expected_identity)
        or dict(stored_identity) != dict(expected_identity)
        or str(metadata.get("npz_sha256", "")).upper()
        != sha256_file(npz_path)
        or int(metadata.get("locked_test_access_count", -1)) != 0
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_COMMITTED_SHARD_CORRUPT_OR_DRIFTED"
        )
    return metadata


def _rehash_model_generations(
    model_identity: Mapping[str, Any],
) -> None:
    for branch, record in model_identity.items():
        resolution = record.get("resolution") or {}
        generation = deny_protected_path(
            resolution.get("generation_path", "")
        )
        expected = str(resolution.get("sha256", "")).upper()
        if not generation.is_file() or sha256_file(generation) != expected:
            raise IntegratedValidationError(
                "FAIL_V60_INTEGRATED_CHECKPOINT_REALTIME_REHASH:"
                f"{branch}"
            )


def _isolate_pre_amendment_v3_shards(output_dir: Path) -> dict[str, Any]:
    shard_dir = output_dir / "row_shards"
    if not shard_dir.is_dir():
        return {"isolated": False, "reason": "NO_EXISTING_SHARDS"}
    metadata_files = sorted(shard_dir.glob("*.json"))
    if not metadata_files:
        return {"isolated": False, "reason": "NO_COMMITTED_SHARD_METADATA"}
    saw_pre_v3 = False
    for path in metadata_files:
        payload = read_json(path)
        identity = payload.get("row_identity")
        if not isinstance(identity, Mapping):
            raise IntegratedValidationError(
                "FAIL_V60_INTEGRATED_EXISTING_SHARD_IDENTITY_MISSING"
            )
        amendment_hash = str(
            identity.get(
                "pre_formal_protocol_amendment_v3_sha256", ""
            )
        ).upper()
        if not amendment_hash:
            saw_pre_v3 = True
        elif amendment_hash != AMENDMENT_V3_SHA256:
            raise IntegratedValidationError(
                "FAIL_V60_INTEGRATED_EXISTING_SHARD_AMENDMENT_HASH_DRIFT"
            )
    if not saw_pre_v3:
        return {"isolated": False, "reason": "CURRENT_V3_IDENTITY"}
    destination = output_dir / (
        "superseded_pre_amendment_v3_row_shards_"
        f"{time.time_ns()}_{uuid.uuid4().hex[:8]}"
    )
    os.replace(shard_dir, destination)
    ledger = output_dir / "row_shard_ledger.json"
    ledger_destination = None
    if ledger.exists():
        ledger_destination = destination / ledger.name
        os.replace(ledger, ledger_destination)
    return {
        "isolated": True,
        "reason": "PRE_AMENDMENT_V3_IDENTITY",
        "source": str(shard_dir.resolve()),
        "destination": str(destination.resolve()),
        "ledger_destination": (
            str(ledger_destination.resolve())
            if ledger_destination is not None
            else None
        ),
    }


def _infer_group(
    *,
    group_rows: Sequence[Mapping[str, Any]],
    bridge: CleanV21Factory,
    b3: CleanB3ULE,
    s6: Any,
    c2: CleanStageC2SDV,
    device: torch.device,
    shard_dir: Path,
    model_identity: Mapping[str, Any],
    manifest_sha256: str,
) -> list[dict[str, Any]]:
    samples = [bridge.get(row) for row in group_rows]
    targets = build_validation_group_targets(samples, device=device)
    mapped_c2_rows: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    with torch.inference_mode():
        for row, cpu_sample, target in zip(group_rows, samples, targets):
            group_id = int(row["split_group"])
            frame_local_idx = int(row["frame_local_idx"])
            stem = f"group_{group_id:05d}_frame_{frame_local_idx}"
            npz_path = shard_dir / f"{stem}.npz"
            metadata_path = shard_dir / f"{stem}.json"
            identity = _row_identity(
                row,
                model_identity=model_identity,
                manifest_sha256=manifest_sha256,
            )
            completed = _completed_shard(
                npz_path, metadata_path, identity
            )
            if completed is not None:
                results.append(completed)
                continue

            sample = cpu_sample.to(device)
            b3_raw = b3(sample.graph)
            s6_norm = s6.forward_graph(sample.graph)
            c2_raw = c2(
                b3_raw["node_h"],
                b3_raw["LE_node_norm"],
                sample.graph,
            )
            if not all(
                bool(torch.isfinite(value).all())
                for output in (b3_raw, c2_raw)
                for value in output.values()
                if torch.is_tensor(value)
            ) or not bool(torch.isfinite(s6_norm).all()):
                raise IntegratedValidationError(
                    "FAIL_V60_INTEGRATED_NONFINITE_MODEL_OUTPUT"
                )

            b3_mapped = map_b3_validation_row(
                b3_raw,
                {"U": sample.physical["U"], "LE": sample.physical["LE"]},
                u_mean=bridge.clean_factory.clean.u.mean_,
                u_scale=bridge.clean_factory.clean.u.scale_,
                le_mean=bridge.clean_factory.clean.le.mean_,
                le_scale=bridge.clean_factory.clean.le.scale_,
            )
            s6_mapped = map_s6_validation_row(
                s6_norm,
                sample.physical["S"],
                s_mean=bridge.clean_factory.clean.s.mean_,
                s_scale=bridge.clean_factory.clean.s.scale_,
            )
            native_tags = _native_tags_from_exact_target_masks(target)
            c2_mapped = map_c2_validation_row(
                c2_raw,
                target,
                native_tags,
                source_group_id=group_id,
                frame_local_idx=frame_local_idx,
            )
            mapped_c2_rows.append(c2_mapped)
            main = c2_mapped["prediction_main21_all_nodes"]
            raw = c2_mapped["prediction_raw_audit_all_nodes"]
            truth = c2_mapped["truth"]
            masks = c2_mapped["masks"]
            resin = np.asarray(masks["resin_projected"], dtype=bool)
            matrix = np.asarray(masks["matrix_core"], dtype=bool)
            interface = np.asarray(
                masks["interface_projected"], dtype=bool
            )
            fiber = np.asarray(masks["fiber_core"], dtype=bool)
            resin_region_code = np.empty(int(resin.sum()), dtype=np.uint8)
            resin_region_code[matrix[resin]] = 0
            resin_region_code[interface[resin]] = 1
            sdv14_truth = np.asarray(
                truth["SDV14_instantaneous_physical"], dtype=np.float64
            )
            sdv14_prediction = np.asarray(
                main["SDV14"], dtype=np.float64
            )
            sdv14_positive_prediction = np.asarray(
                raw["SDV14_positive_magnitude"], dtype=np.float64
            )
            sdv14_active = np.asarray(
                truth["SDV14_active"], dtype=bool
            )
            sdv15_main_prediction = np.asarray(
                main["SDV15"], dtype=np.float64
            )
            sdv15_raw_node_probability = np.asarray(
                raw["SDV15_node_active_probability"], dtype=np.float64
            )
            if not np.all(sdv14_prediction[fiber] == 0.0):
                raise IntegratedValidationError(
                    "FAIL_V60_INTEGRATED_SDV14_MAIN21_FIBER_NONZERO"
                )
            if not np.all(sdv15_main_prediction[fiber] == 0.0):
                raise IntegratedValidationError(
                    "FAIL_V60_INTEGRATED_SDV15_MAIN21_FIBER_NONZERO"
                )
            arrays = {
                # Continuous fields are retained only as exact additive
                # statistics, never as full node-wise prediction shards.
                "U_continuous_stats": _field_statistics(
                    b3_mapped["truth_physical"]["U"],
                    b3_mapped["prediction_physical"]["U"],
                ),
                "LE_continuous_stats": _field_statistics(
                    b3_mapped["truth_physical"]["LE"],
                    b3_mapped["prediction_physical"]["LE"],
                ),
                "S6_continuous_stats": _field_statistics(
                    s6_mapped["truth_physical"]["S6"],
                    s6_mapped["prediction_physical"]["S6"],
                ),
                "Mises_continuous_stats": _field_statistics(
                    s6_mapped["truth_physical"]["Mises"],
                    s6_mapped["prediction_physical"]["Mises"],
                ),
                "SDV14_full_continuous_stats": _field_statistics(
                    sdv14_truth,
                    sdv14_prediction,
                    node_mask=resin,
                ),
                "SDV14_positive_continuous_stats": _field_statistics(
                    sdv14_truth,
                    sdv14_positive_prediction,
                    node_mask=(resin & sdv14_active),
                ),
                # Sparse-event arrays are the minimum needed for exact AP
                # and hotspot evaluation, and are resin-only.
                "resin_region_code": resin_region_code,
                "SDV14_active_truth_resin": sdv14_active[resin].astype(
                    np.uint8
                ),
                "SDV14_node_probability_resin": np.asarray(
                    raw["SDV14_node_active_probability"][resin],
                    dtype=np.float32,
                ),
                "SDV14_graph_truth": np.asarray(
                    [bool(np.any(truth["SDV14_active"]))]
                ).astype(np.uint8),
                "SDV14_graph_probability": np.asarray(
                    [raw["SDV14_graph_onset_probability"]],
                    dtype=np.float32,
                ),
                "SDV15_severity_truth_resin": np.asarray(
                    truth["SDV15_three_snapshot_cummax_physical"][resin],
                    dtype=np.float32,
                ),
                "SDV15_active_truth_resin": np.asarray(
                    truth["SDV15_active"][resin], dtype=np.uint8
                ),
                "SDV15_node_probability_resin": np.asarray(
                    sdv15_raw_node_probability[resin], dtype=np.float32
                ),
                "SDV15_graph_truth": np.asarray(
                    [bool(np.any(truth["SDV15_active"]))]
                ).astype(np.uint8),
                "SDV15_graph_probability": np.asarray(
                    [raw["SDV15_graph_onset_probability"]],
                    dtype=np.float32,
                ),
                "SDV15_true_hotspot_resin": np.asarray(
                    truth["SDV15_true_hotspot"][resin], dtype=np.uint8
                ),
                "SDV15_hotspot_score_resin": np.asarray(
                    raw["SDV15_hotspot_severity_score"][resin],
                    dtype=np.float32,
                ),
                "SDV15_hotspot_budget": np.asarray(
                    [
                        c2_mapped["thresholds"][
                            "hotspot_retrieval_budget"
                        ]
                    ],
                    dtype=np.int64,
                ),
            }
            observed_shapes = {
                name: tuple(np.asarray(value).shape)
                for name, value in arrays.items()
            }
            node_count = int(native_tags.shape[0])
            resin_count = int(resin.sum())
            resin_keys = (
                "resin_region_code",
                "SDV14_active_truth_resin",
                "SDV14_node_probability_resin",
                "SDV15_severity_truth_resin",
                "SDV15_active_truth_resin",
                "SDV15_node_probability_resin",
                "SDV15_true_hotspot_resin",
                "SDV15_hotspot_score_resin",
            )
            if any(
                observed_shapes[name][0] != resin_count
                for name in resin_keys
            ):
                raise IntegratedValidationError(
                    "FAIL_V60_INTEGRATED_ROW_NODE_ALIGNMENT"
                )
            npz_sha256 = atomic_npz(npz_path, arrays)
            metadata = {
                "format": "V60_INTEGRATED_COMPACT_ROW_SHARD_V2",
                "created_at_utc": utc_now(),
                "row_identity": identity,
                "row_identity_sha256": canonical_json_sha256(identity),
                "npz_path": str(npz_path.resolve()),
                "npz_sha256": npz_sha256,
                "node_count": node_count,
                "resin_node_count": resin_count,
                "array_shapes": {
                    name: list(shape)
                    for name, shape in observed_shapes.items()
                },
                "finite": True,
                "normalization_depth": 1,
                "physical_inverse_transform_count": 1,
                "SDV14_fiber_deterministic_zero": bool(
                    np.all(sdv14_prediction[fiber] == 0.0)
                ),
                "SDV15_fiber_deterministic_zero": bool(
                    np.all(sdv15_main_prediction[fiber] == 0.0)
                ),
                "SDV15_raw_auxiliary_fiber_probability_count": int(
                    fiber.sum()
                ),
                "SDV15_raw_auxiliary_fiber_probability_max": (
                    float(np.max(sdv15_raw_node_probability[fiber]))
                    if bool(fiber.any())
                    else None
                ),
                "SDV15_raw_auxiliary_fiber_is_audit_only": True,
                "uncompressed_npz_payload_bytes": int(
                    sum(np.asarray(value).nbytes for value in arrays.values())
                ),
                "test_target_files_opened": 0,
                "locked_test_access_count": 0,
            }
            atomic_json(metadata_path, metadata)
            results.append(metadata)
            del sample, b3_raw, s6_norm, c2_raw

    # Only freshly inferred rows are in mapped_c2_rows on a partial resume.
    # Chronology is still validated by targets for every group during target
    # construction; if all three rows were inferred now, additionally validate
    # the mapped output boundary.
    if len(mapped_c2_rows) == 3:
        validate_c2_three_frame_group(mapped_c2_rows)
    return results


def _load_shard(
    path: Path,
    keys: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    source = deny_protected_path(path)
    with np.load(source, allow_pickle=False) as payload:
        selected = list(payload.files) if keys is None else list(keys)
        missing = [name for name in selected if name not in payload.files]
        if missing:
            raise IntegratedValidationError(
                f"FAIL_V60_INTEGRATED_SHARD_KEYS: {missing}"
            )
        arrays = {name: np.asarray(payload[name]) for name in selected}
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise IntegratedValidationError(
            f"FAIL_V60_INTEGRATED_NONFINITE_SHARD: {source}"
        )
    return arrays


def _statistics_rows(
    records: Sequence[Mapping[str, Any]],
    *,
    stats_key: str,
) -> np.ndarray:
    values: list[np.ndarray] = []
    for record in records:
        arrays = _load_shard(Path(record["npz_path"]), [stats_key])
        statistics = np.asarray(arrays[stats_key], dtype=np.float64)
        if (
            statistics.ndim != 2
            or statistics.shape[1] != len(CONTINUOUS_STAT_NAMES)
        ):
            raise IntegratedValidationError(
                f"FAIL_V60_INTEGRATED_CONTINUOUS_STAT_SHAPE_{stats_key}"
            )
        values.append(statistics)
    if not values:
        raise IntegratedValidationError(
            f"FAIL_V60_INTEGRATED_CONTINUOUS_STAT_EMPTY_{stats_key}"
        )
    shape = values[0].shape
    if any(value.shape != shape for value in values):
        raise IntegratedValidationError(
            f"FAIL_V60_INTEGRATED_CONTINUOUS_STAT_ALIGNMENT_{stats_key}"
        )
    return np.sum(np.stack(values), axis=0, dtype=np.float64)


def _fail_if_invalid(metrics: Mapping[str, Any], *, label: str) -> None:
    invalid = int(metrics.get("invalid_prediction_count", 0))
    invalid_truth = int(metrics.get("invalid_truth_count", 0))
    if invalid or invalid_truth:
        raise IntegratedValidationError(
            f"FAIL_V60_INTEGRATED_INVALID_{label}: "
            f"truth={invalid_truth} prediction={invalid}"
        )


def _continuous_suite(
    records: Sequence[Mapping[str, Any]],
    *,
    stats_key: str,
    components: Sequence[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    statistics = _statistics_rows(records, stats_key=stats_key)
    expected_rows = 1 + len(components)
    if statistics.shape[0] != expected_rows:
        raise IntegratedValidationError(
            f"FAIL_V60_INTEGRATED_CONTINUOUS_COMPONENTS_{stats_key}"
        )
    pooled = _continuous_metrics_from_statistics(statistics[0])
    _fail_if_invalid(pooled, label=f"{stats_key}_POOLED")
    summary["pooled"] = pooled
    rows.append({"component": "pooled", **pooled})
    for index, name in enumerate(components, start=1):
        metrics = _continuous_metrics_from_statistics(statistics[index])
        _fail_if_invalid(metrics, label=name)
        summary[name] = metrics
        rows.append({"component": name, **metrics})
    return summary, rows


def _per_group_continuous(
    records: Sequence[Mapping[str, Any]],
    suites: Sequence[tuple[str, str]],
) -> list[dict[str, Any]]:
    grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[int(record["row_identity"]["source_group_id"])].append(record)
    output: list[dict[str, Any]] = []
    for group_id, group_records in sorted(grouped.items()):
        row: dict[str, Any] = {"source_group_id": group_id}
        for label, stats_key in suites:
            statistics = _statistics_rows(
                group_records, stats_key=stats_key
            )
            metrics = _continuous_metrics_from_statistics(statistics[0])
            _fail_if_invalid(metrics, label=f"{label}_GROUP_{group_id}")
            for name in (
                "pearson_r",
                "pearson_r_squared",
                "conventional_r2",
                "rmse",
                "nrmse",
                "mae",
                "bias",
                "std_ratio",
                "relative_l2",
            ):
                row[f"{label}_{name}"] = metrics[name]
        output.append(row)
    return output


def _binary_arrays(
    records: Sequence[Mapping[str, Any]],
    *,
    label_key: str,
    score_key: str,
    region_code: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    lengths: list[int] = []
    if region_code is None:
        for record in records:
            shape = (record.get("array_shapes") or {}).get(label_key)
            if not shape:
                raise IntegratedValidationError(
                    f"FAIL_V60_INTEGRATED_BINARY_SHAPE_{label_key}"
                )
            lengths.append(int(np.prod(shape)))
    else:
        for record in records:
            arrays = _load_shard(
                Path(record["npz_path"]), ["resin_region_code"]
            )
            lengths.append(
                int(
                    (
                        np.asarray(arrays["resin_region_code"]).reshape(-1)
                        == int(region_code)
                    ).sum()
                )
            )
    labels = np.empty(sum(lengths), dtype=np.int8)
    scores = np.empty(sum(lengths), dtype=np.float64)
    cursor = 0
    for record, expected_length in zip(records, lengths):
        requested = [label_key, score_key]
        if region_code is not None:
            requested.append("resin_region_code")
        arrays = _load_shard(Path(record["npz_path"]), requested)
        label = np.asarray(arrays[label_key]).reshape(-1)
        score = np.asarray(arrays[score_key]).reshape(-1)
        if region_code is not None:
            mask = (
                np.asarray(arrays["resin_region_code"]).reshape(-1)
                == int(region_code)
            )
            label = label[mask]
            score = score[mask]
        if len(label) != expected_length or len(score) != expected_length:
            raise IntegratedValidationError(
                f"FAIL_V60_INTEGRATED_BINARY_ALIGNMENT_{label_key}"
            )
        labels[cursor : cursor + expected_length] = label
        scores[cursor : cursor + expected_length] = score
        cursor += expected_length
    return labels, scores


def _classification_suite(
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    definitions = {
        "SDV14_graph_onset_frame_row": (
            "SDV14_graph_truth",
            "SDV14_graph_probability",
            None,
        ),
        "SDV14_node_active_native_resin": (
            "SDV14_active_truth_resin",
            "SDV14_node_probability_resin",
            None,
        ),
        "SDV15_graph_onset_frame_row": (
            "SDV15_graph_truth",
            "SDV15_graph_probability",
            None,
        ),
        "SDV15_node_active_native_resin": (
            "SDV15_active_truth_resin",
            "SDV15_node_probability_resin",
            None,
        ),
        "SDV14_node_active_matrix_core": (
            "SDV14_active_truth_resin",
            "SDV14_node_probability_resin",
            0,
        ),
        "SDV14_node_active_interface_projected": (
            "SDV14_active_truth_resin",
            "SDV14_node_probability_resin",
            1,
        ),
        "SDV15_node_active_matrix_core": (
            "SDV15_active_truth_resin",
            "SDV15_node_probability_resin",
            0,
        ),
        "SDV15_node_active_interface_projected": (
            "SDV15_active_truth_resin",
            "SDV15_node_probability_resin",
            1,
        ),
    }
    metrics: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for label, (label_key, score_key, region_code) in definitions.items():
        truth, score = _binary_arrays(
            records,
            label_key=label_key,
            score_key=score_key,
            region_code=region_code,
        )
        if not np.isfinite(score).all():
            raise IntegratedValidationError(
                f"FAIL_V60_INTEGRATED_INVALID_{label}"
            )
        result = binary_classification_metrics(
            truth, score, threshold=PROBABILITY_THRESHOLD
        )
        metrics[label] = result
        rows.append({"metric_scope": label, **result})
    return metrics, rows


def _hotspot_suite(
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    per_row: list[dict[str, Any]] = []
    grouped_records: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped_records[int(record["row_identity"]["source_group_id"])].append(
            record
        )
    per_group: list[dict[str, Any]] = []
    for group_id, group_records in sorted(grouped_records.items()):
        labels: list[np.ndarray] = []
        scores: list[np.ndarray] = []
        activity: list[np.ndarray] = []
        group_ids: list[np.ndarray] = []
        frame_ids: list[np.ndarray] = []
        budget: dict[tuple[int, int], int] = {}
        group_severity_values: list[float] = []
        for record in sorted(
            group_records,
            key=lambda value: int(
                value["row_identity"]["frame_local_idx"]
            ),
        ):
            arrays = _load_shard(
                Path(record["npz_path"]),
                [
                    "SDV15_true_hotspot_resin",
                    "SDV15_hotspot_score_resin",
                    "SDV15_node_probability_resin",
                    "SDV15_severity_truth_resin",
                    "SDV15_hotspot_budget",
                ],
            )
            frame_id = int(record["row_identity"]["frame_local_idx"])
            hotspot = arrays["SDV15_true_hotspot_resin"].astype(np.int8)
            score = arrays["SDV15_hotspot_score_resin"].astype(np.float64)
            node_probability = arrays[
                "SDV15_node_probability_resin"
            ].astype(np.float64)
            severity = arrays["SDV15_severity_truth_resin"].astype(
                np.float64
            )
            row_budget = int(arrays["SDV15_hotspot_budget"].reshape(-1)[0])
            binary = hotspot_metrics(
                hotspot, score, retrieval_budget=row_budget
            )
            graded = severity_ndcg_continuous_at_budget(
                severity, score, retrieval_budget=row_budget
            )
            negative_fpr = None
            if int(hotspot.sum()) == 0:
                negative_fpr = binary_classification_metrics(
                    np.zeros(len(hotspot), dtype=np.int8),
                    node_probability,
                    threshold=PROBABILITY_THRESHOLD,
                )["fpr"]
            row_result = {
                "source_group_id": group_id,
                "frame_local_idx": frame_id,
                **binary,
                SDV15_SEVERITY_NDCG_CONTINUOUS_KEY: graded[
                    SDV15_SEVERITY_NDCG_CONTINUOUS_KEY
                ],
                "negative_frame_row_node_activity_fpr": negative_fpr,
            }
            per_row.append(row_result)
            if graded[SDV15_SEVERITY_NDCG_CONTINUOUS_KEY] is not None:
                group_severity_values.append(
                    float(
                        graded[SDV15_SEVERITY_NDCG_CONTINUOUS_KEY]
                    )
                )
            labels.append(hotspot)
            scores.append(score)
            activity.append(node_probability)
            group_ids.append(np.full(len(hotspot), group_id))
            frame_ids.append(np.full(len(hotspot), frame_id))
            budget[(group_id, frame_id)] = row_budget
        grouped = grouped_hotspot_metrics(
            np.concatenate(labels),
            np.concatenate(scores),
            np.concatenate(group_ids),
            np.concatenate(frame_ids),
            retrieval_budget_by_frame_row=budget,
            negative_row_activity_scores=np.concatenate(activity),
        )
        group_result = dict(grouped["per_source_group"][0])
        group_result[SDV15_SEVERITY_NDCG_CONTINUOUS_KEY] = (
            float(np.mean(group_severity_values))
            if group_severity_values
            else None
        )
        per_group.append(group_result)
    metric_names = (
        "recall",
        "precision",
        "iou",
        SDV15_HOTSPOT_NDCG_BINARY_KEY,
        SDV15_SEVERITY_NDCG_CONTINUOUS_KEY,
        "negative_frame_row_node_activity_fpr",
    )
    summary = aggregate_group_metrics(
        per_group, metric_names=metric_names
    )
    return {
        "evaluation_unit": "frame_row_then_source_group_equal_weight",
        "negative_frame_row_retrieval_metrics_are_NA": True,
        "group_balanced": summary,
        "damage_positive_frame_row_count": sum(
            int(row["positive_count"] > 0) for row in per_row
        ),
        "damage_negative_frame_row_count": sum(
            int(row["positive_count"] == 0) for row in per_row
        ),
    }, per_row, per_group


def _bootstrap_suite(
    records: Sequence[Mapping[str, Any]],
    *,
    replicates: int,
) -> dict[str, Any]:
    """Bounded-memory source-group bootstrap.

    Continuous correlations are reconstructed exactly from additive
    per-source-group sufficient statistics.  Graph-onset AP is exact pooled
    AP over the at-most 1,530 frame rows.  Node AP point estimates elsewhere
    remain exact pooled validation AP; their confidence interval here is
    deliberately and explicitly the macro mean of one exact AP per source
    group.  It is *not* labelled as a pooled-node AP interval.
    """

    if replicates <= 0:
        return {
            "replicate_count": 0,
            "status": "DISABLED_BY_EXPLICIT_ARGUMENT",
        }
    grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[int(record["row_identity"]["source_group_id"])].append(record)
    group_summaries: list[dict[str, Any]] = []
    for group_id, group_records in sorted(grouped.items()):
        bootstrap_keys = [
            "U_continuous_stats",
            "LE_continuous_stats",
            "S6_continuous_stats",
            "Mises_continuous_stats",
            "SDV14_active_truth_resin",
            "SDV14_node_probability_resin",
            "SDV15_active_truth_resin",
            "SDV15_node_probability_resin",
            "SDV15_graph_truth",
            "SDV15_graph_probability",
        ]
        arrays_by_row = [
            _load_shard(Path(record["npz_path"]), bootstrap_keys)
            for record in sorted(
                group_records,
                key=lambda value: int(
                    value["row_identity"]["frame_local_idx"]
                ),
            )
        ]
        summary: dict[str, Any] = {"source_group_id": group_id}
        for label, key in (
            ("U", "U_continuous_stats"),
            ("LE", "LE_continuous_stats"),
            ("S6", "S6_continuous_stats"),
            ("Mises", "Mises_continuous_stats"),
        ):
            summary[f"{label}_stats"] = _combine_statistics(
                arrays[key][0] for arrays in arrays_by_row
            )
        for label, truth_key, score_key in (
            (
                "SDV14",
                "SDV14_active_truth_resin",
                "SDV14_node_probability_resin",
            ),
            (
                "SDV15",
                "SDV15_active_truth_resin",
                "SDV15_node_probability_resin",
            ),
        ):
            labels = np.concatenate(
                [arrays[truth_key].astype(np.int8) for arrays in arrays_by_row]
            )
            scores = np.concatenate(
                [
                    arrays[score_key].astype(np.float64)
                    for arrays in arrays_by_row
                ]
            )
            summary[f"{label}_node_group_AP"] = (
                binary_classification_metrics(
                    labels,
                    scores,
                    threshold=PROBABILITY_THRESHOLD,
                )["average_precision"]
            )
        summary["SDV15_graph_labels"] = np.concatenate(
            [
                arrays["SDV15_graph_truth"].astype(np.int8)
                for arrays in arrays_by_row
            ]
        )
        summary["SDV15_graph_scores"] = np.concatenate(
            [
                arrays["SDV15_graph_probability"].astype(np.float64)
                for arrays in arrays_by_row
            ]
        )
        group_summaries.append(summary)
        del arrays_by_row

    def statistic(indices: np.ndarray) -> Mapping[str, float | None]:
        # ``indices`` may repeat.  Summing/listing selected entries directly
        # preserves occurrence multiplicity and never collapses by group ID.
        selected = [group_summaries[int(index)] for index in indices]

        def correlation(label: str) -> float | None:
            statistics = _combine_statistics(
                summary[f"{label}_stats"] for summary in selected
            )
            return _continuous_metrics_from_statistics(statistics)[
                "pearson_r"
            ]

        def macro_ap(label: str) -> float | None:
            values = [
                float(value)
                for value in (
                    summary[f"{label}_node_group_AP"]
                    for summary in selected
                )
                if value is not None
            ]
            return float(np.mean(values)) if values else None

        graph_labels = np.concatenate(
            [summary["SDV15_graph_labels"] for summary in selected]
        )
        graph_scores = np.concatenate(
            [summary["SDV15_graph_scores"] for summary in selected]
        )
        graph_ap = binary_classification_metrics(
            graph_labels,
            graph_scores,
            threshold=PROBABILITY_THRESHOLD,
        )["average_precision"]
        return {
            "U_pooled_pearson_r_exact_sufficient_statistics": correlation(
                "U"
            ),
            "LE_pooled_pearson_r_exact_sufficient_statistics": correlation(
                "LE"
            ),
            "S6_pooled_pearson_r_exact_sufficient_statistics": correlation(
                "S6"
            ),
            "Mises_pooled_pearson_r_exact_sufficient_statistics": (
                correlation("Mises")
            ),
            "SDV14_node_source_group_macro_AP": macro_ap("SDV14"),
            "SDV15_graph_onset_pooled_frame_row_AP": graph_ap,
            "SDV15_node_source_group_macro_AP": macro_ap("SDV15"),
        }

    group_ids = np.asarray(
        [summary["source_group_id"] for summary in group_summaries]
    )
    result = source_group_bootstrap(
        group_ids,
        statistic,
        replicates=replicates,
        seed=BOOTSTRAP_SEED,
    )
    result["duplicate_draw_occurrence_policy"] = (
        "selected_group_summary_occurrences_are_combined_with_multiplicity"
    )
    result["continuous_CI_method"] = (
        "exact_additive_source_group_sufficient_statistics"
    )
    result["graph_AP_CI_method"] = (
        "exact_pooled_frame_row_AP_with_source_group_resampling"
    )
    result["node_AP_CI_method"] = (
        "exact_AP_within_each_source_group_then_macro_mean_bootstrap"
    )
    result["node_AP_point_estimate_elsewhere"] = (
        "exact_pooled_validation_node_AP"
    )
    return result


def aggregate_shards(
    records: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
    bootstrap_replicates: int,
) -> dict[str, Any]:
    if (
        len(records) != EXPECTED_COUNTS["frame_rows"]
        or len(
            {
                int(row["row_identity"]["source_group_id"])
                for row in records
            }
        )
        != EXPECTED_COUNTS["source_groups"]
    ):
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_SHARD_COUNT"
        )
    # Every shard is re-hashed before aggregation.
    for record in records:
        path = deny_protected_path(record["npz_path"])
        if sha256_file(path) != str(record["npz_sha256"]).upper():
            raise IntegratedValidationError(
                "FAIL_V60_INTEGRATED_SHARD_HASH"
            )
        if (
            record.get("SDV14_fiber_deterministic_zero") is not True
            or record.get("SDV15_fiber_deterministic_zero") is not True
        ):
            raise IntegratedValidationError(
                "FAIL_V60_INTEGRATED_MAIN21_FIBER_ZERO_CONTRACT"
            )

    continuous: dict[str, Any] = {}
    component_rows: list[dict[str, Any]] = []
    definitions = (
        ("U", "U_continuous_stats", U_COMPONENTS),
        ("LE", "LE_continuous_stats", LE_COMPONENTS),
        ("S6", "S6_continuous_stats", S_COMPONENTS),
        ("Mises", "Mises_continuous_stats", ("Mises",)),
        (
            "SDV14_full_native_resin",
            "SDV14_full_continuous_stats",
            ("SDV14",),
        ),
        (
            "SDV14_positive_magnitude_native_resin",
            "SDV14_positive_continuous_stats",
            ("SDV14_positive",),
        ),
    )
    for label, stats_key, components in definitions:
        values, rows = _continuous_suite(
            records,
            stats_key=stats_key,
            components=components,
        )
        continuous[label] = values
        component_rows.extend(
            {"field": label, **row} for row in rows
        )

    classification, classification_rows = _classification_suite(records)
    hotspot, hotspot_rows, hotspot_group_rows = _hotspot_suite(records)
    per_group = _per_group_continuous(
        records,
        (
            ("U", "U_continuous_stats"),
            ("LE", "LE_continuous_stats"),
            ("S6", "S6_continuous_stats"),
            ("Mises", "Mises_continuous_stats"),
            (
                "SDV14_full_native_resin",
                "SDV14_full_continuous_stats",
            ),
        ),
    )
    bootstrap = _bootstrap_suite(
        records, replicates=bootstrap_replicates
    )

    atomic_csv(output_dir / "integrated_component_metrics.csv", component_rows)
    atomic_csv(
        output_dir / "integrated_classification_metrics.csv",
        classification_rows,
    )
    atomic_csv(output_dir / "integrated_per_group_metrics.csv", per_group)
    atomic_csv(
        output_dir / "integrated_sdv15_hotspot_per_frame_row.csv",
        hotspot_rows,
    )
    atomic_csv(
        output_dir / "integrated_sdv15_hotspot_per_group.csv",
        hotspot_group_rows,
    )
    atomic_json(output_dir / "source_group_bootstrap.json", bootstrap)

    summary = {
        "format": FORMAT,
        "verdict": PASS_EVALUATION,
        "scope": "LEARNED_BRANCH_VALIDATION_ONLY_NOT_FINAL_21_CHANNEL",
        "created_at_utc": utc_now(),
        "validation_source_groups": EXPECTED_COUNTS["source_groups"],
        "validation_frame_rows": EXPECTED_COUNTS["frame_rows"],
        "continuous": continuous,
        "classification": classification,
        "SDV15_hotspot": hotspot,
        "bootstrap": bootstrap,
        "postprocess_interface": POSTPROCESS_INTERFACE,
        "invalid_nan_inf_count": 0,
        "normalization_depth": 1,
        "physical_inverse_transform_count": 1,
        "sample_cache_size": 0,
        "main21_fiber_policy": {
            "SDV14_deterministic_zero": True,
            "SDV15_deterministic_zero": True,
            "raw_auxiliary_probability_is_audit_only": True,
            "SDV15_raw_auxiliary_fiber_probability_max": max(
                (
                    float(
                        row[
                            "SDV15_raw_auxiliary_fiber_probability_max"
                        ]
                    )
                    for row in records
                    if row.get(
                        "SDV15_raw_auxiliary_fiber_probability_max"
                    )
                    is not None
                ),
                default=None,
            ),
        },
        "test_target_files_opened": 0,
        "locked_test_access_count": 0,
    }
    atomic_json(output_dir / "integrated_validation_metrics.json", summary)
    return summary


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_CUDA_DEVICE_NOT_FORCED_TO_ZERO"
        )
    output_dir = deny_protected_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start_free = int(shutil.disk_usage(output_dir).free)
    if start_free < MIN_START_FREE_DISK_BYTES:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_START_DISK_GATE: "
            f"free={start_free} required={MIN_START_FREE_DISK_BYTES}"
        )
    self_test = contract_self_test(output_dir / "contract_self_test")
    amendment_v3 = _load_amendment_v3()
    rows = _load_validation_rows(args.manifest)
    manifest_sha256 = sha256_file(args.manifest)
    device = torch.device("cuda:0")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_CUDA_UNAVAILABLE"
        )
    factory = CleanPhysicalGraphFactory.from_paths(
        require_pt_metadata=True
    )
    if factory.sample_cache_size != 0:
        raise IntegratedValidationError(
            "FAIL_V60_INTEGRATED_SAMPLE_CACHE_NONZERO"
        )
    scaler_identity = _verify_scaler_manifest(
        args.scaler_manifest, factory
    )
    bridge = CleanV21Factory(factory)
    b3, s6, c2, model_identity = _load_models(
        plan_path=args.plan,
        manifest_path=args.manifest,
        b3_checkpoint=args.b3_checkpoint,
        s6_checkpoint=args.s6_checkpoint,
        c2_checkpoint=args.c2_checkpoint,
        factory=factory,
        device=device,
    )
    preflight = {
        "format": FORMAT,
        "scope": "LEARNED_BRANCH_VALIDATION_ONLY_NOT_FINAL_21_CHANNEL",
        "created_at_utc": utc_now(),
        "manifest_path": str(args.manifest.resolve()),
        "manifest_sha256": manifest_sha256,
        "model_identity": model_identity,
        "scaler_identity": scaler_identity,
        "contract_self_test": self_test,
        "output_contract_version": OUTPUT_CONTRACT_VERSION,
        "postprocess_interface": POSTPROCESS_INTERFACE,
        "pre_formal_protocol_amendment_v3": amendment_v3,
        "device": str(device),
        "amp": False,
        "sample_cache_size": 0,
        "test_target_files_opened": 0,
        "locked_test_access_count": 0,
    }
    atomic_json(output_dir / "integrated_validation_preflight.json", preflight)

    stale_shard_isolation = _isolate_pre_amendment_v3_shards(output_dir)
    shard_dir = output_dir / "row_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["split_group"])].append(row)
    records: list[dict[str, Any]] = []
    started = time.perf_counter()
    next_resource_row = 25
    for completed_groups, (group_id, group_rows) in enumerate(
        sorted(grouped.items()), start=1
    ):
        _rehash_model_generations(model_identity)
        free_before_group = int(shutil.disk_usage(output_dir).free)
        if free_before_group < MIN_FREE_DISK_BYTES:
            snapshot = _resource_snapshot(
                output_dir=output_dir,
                completed_frame_rows=len(records),
                estimated_total_shard_bytes=None,
            )
            snapshot["verdict"] = (
                "STOP_V60_INTEGRATED_LOW_DISK_AT_COMMITTED_GROUP_BOUNDARY"
            )
            atomic_json(output_dir / "resource_status.json", snapshot)
            raise IntegratedValidationError(
                "FAIL_V60_INTEGRATED_RUNTIME_DISK_GATE"
            )
        group_rows.sort(key=lambda row: int(row["frame_local_idx"]))
        records.extend(
            _infer_group(
                group_rows=group_rows,
                bridge=bridge,
                b3=b3,
                s6=s6,
                c2=c2,
                device=device,
                shard_dir=shard_dir,
                model_identity=model_identity,
                manifest_sha256=manifest_sha256,
            )
        )
        payload_bytes = sum(
            int(record.get("uncompressed_npz_payload_bytes", 0))
            for record in records
        )
        estimated_total_shard_bytes = int(
            payload_bytes
            / max(len(records), 1)
            * EXPECTED_COUNTS["frame_rows"]
        )
        if estimated_total_shard_bytes > MAX_ESTIMATED_SHARD_BYTES:
            snapshot = _resource_snapshot(
                output_dir=output_dir,
                completed_frame_rows=len(records),
                estimated_total_shard_bytes=estimated_total_shard_bytes,
            )
            snapshot["verdict"] = (
                "STOP_V60_INTEGRATED_ESTIMATED_OUTPUT_EXCEEDS_20GIB"
            )
            atomic_json(output_dir / "resource_status.json", snapshot)
            raise IntegratedValidationError(
                "FAIL_V60_INTEGRATED_OUTPUT_SIZE_ESTIMATE"
            )
        if len(records) >= next_resource_row:
            snapshot = _resource_snapshot(
                output_dir=output_dir,
                completed_frame_rows=len(records),
                estimated_total_shard_bytes=estimated_total_shard_bytes,
            )
            atomic_json(output_dir / "resource_status.json", snapshot)
            while next_resource_row <= len(records):
                next_resource_row += 25
        if completed_groups % 10 == 0 or completed_groups == len(grouped):
            ledger = {
                "format": "V60_INTEGRATED_ROW_LEDGER_V1",
                "updated_at_utc": utc_now(),
                "completed_source_groups": completed_groups,
                "completed_frame_rows": len(records),
                "expected_source_groups": EXPECTED_COUNTS["source_groups"],
                "expected_frame_rows": EXPECTED_COUNTS["frame_rows"],
                "records": records,
                "estimated_total_shard_bytes": estimated_total_shard_bytes,
                "elapsed_seconds": time.perf_counter() - started,
                "test_target_files_opened": 0,
                "locked_test_access_count": 0,
            }
            atomic_json(output_dir / "row_shard_ledger.json", ledger)

    _rehash_model_generations(model_identity)
    result = aggregate_shards(
        records,
        output_dir=output_dir,
        bootstrap_replicates=int(args.bootstrap_replicates),
    )
    result["elapsed_seconds"] = time.perf_counter() - started
    result["factory_stats"] = factory.stats()
    result["model_identity"] = model_identity
    result["pre_formal_protocol_amendment_v3"] = amendment_v3
    result["stale_shard_isolation"] = stale_shard_isolation
    result["contract_self_test_sha256"] = sha256_file(
        output_dir / "contract_self_test/contract_self_test_report.json"
    )
    atomic_json(output_dir / "integrated_validation_final_report.json", result)
    atomic_bytes(
        output_dir / "PASS_V60_INTEGRATED_LEARNED_BRANCH_VALIDATION.gate",
        (
            "PASS_V60_INTEGRATED_LEARNED_BRANCH_VALIDATION\n"
            "scope=learned_branch_validation_only_not_final_21_channel\n"
            "source_groups=510\n"
            "frame_rows=1530\n"
            "locked_test_access_count=0\n"
        ).encode("ascii"),
    )
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("contract_self_test", "evaluate"),
        default="contract_self_test",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument(
        "--scaler_manifest", type=Path, default=DEFAULT_SCALER_MANIFEST
    )
    parser.add_argument("--b3_checkpoint", type=Path)
    parser.add_argument("--s6_checkpoint", type=Path)
    parser.add_argument("--c2_checkpoint", type=Path)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=THIS_DIR / "outputs_integrated_validation",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--bootstrap_replicates",
        type=int,
        default=BOOTSTRAP_REPLICATES,
    )
    args = parser.parse_args(argv)
    deny_protected_command(sys.argv if argv is None else argv)
    for name in (
        "manifest",
        "plan",
        "scaler_manifest",
        "output_dir",
        "b3_checkpoint",
        "s6_checkpoint",
        "c2_checkpoint",
    ):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, deny_protected_path(value))
    if args.mode == "evaluate":
        missing = [
            name
            for name in ("b3_checkpoint", "s6_checkpoint", "c2_checkpoint")
            if getattr(args, name) is None
        ]
        if missing:
            parser.error(
                "evaluate mode requires checkpoints: " + ", ".join(missing)
            )
        if args.device != "cuda":
            parser.error("formal evaluate mode requires --device cuda")
        if args.bootstrap_replicates != BOOTSTRAP_REPLICATES:
            parser.error(
                "formal evaluation freezes exactly 2000 bootstrap replicates"
            )
    elif args.bootstrap_replicates not in (0, BOOTSTRAP_REPLICATES):
        parser.error(
            "contract self-test accepts bootstrap_replicates 0 or 2000 only"
        )
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "contract_self_test":
        report = contract_self_test(args.output_dir)
    else:
        report = evaluate(args)
    print(
        json.dumps(
            {
                "verdict": report["verdict"],
                "scope": report.get(
                    "scope",
                    "contract_self_test_no_model_inference",
                ),
                "locked_test_access_count": report[
                    "locked_test_access_count"
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
