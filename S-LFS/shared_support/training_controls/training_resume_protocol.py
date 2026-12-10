"""Shared crash-resume and runtime-identity rules for V60 formal trainers."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence


TRAINING_IN_PROGRESS = "TRAINING_IN_PROGRESS"
PENDING_VALIDATION = "PENDING_VALIDATION"
EPOCH_COMMITTED = "EPOCH_COMMITTED"
FORMAL_SAFE_STOP_REQUEST_FILENAME = "FORMAL_SAFE_STOP_REQUEST.json"
CHECKPOINT_PHASES = (
    TRAINING_IN_PROGRESS,
    PENDING_VALIDATION,
    EPOCH_COMMITTED,
)
PERIODIC_RECOVERY_INTERVAL_STEPS = 25
SAMPLE_SEQUENCE_POLICY = "DETERMINISTIC_ORDERED_ROW_IDENTITY_SHA256_V1"
GPU_REPRODUCIBILITY_POLICY = (
    "RNG_AND_CURSOR_EXACT; CPU_BITWISE; CUDA_NUMERIC_TOLERANCE_REQUIRED_V1"
)


def formal_safe_stop_request(
    output_dir: str | Path,
) -> dict[str, Any] | None:
    """Return a valid orchestrator request at a safe epoch boundary.

    Formal trainers call this only after the authoritative ``last.pt`` and
    derived histories have been atomically committed.  The helper never
    terminates a process or interrupts checkpoint serialization.
    """

    path = Path(output_dir) / FORMAL_SAFE_STOP_REQUEST_FILENAME
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("format") != "V60_FORMAL_SAFE_STOP_REQUEST_V1"
        or value.get("reason") != "RUNTIME_FREE_DISK_BELOW_20_GIB"
        or int(value.get("locked_test_access_count", -1)) != 0
    ):
        raise RuntimeError("FAIL_V60_FORMAL_SAFE_STOP_REQUEST_FORMAT")
    return dict(value)


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().upper()


def _stable_row_identity(row: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "split",
        "split_group",
        "source_group_id",
        "source_sample_id",
        "model_id",
        "sample_id",
        "frame_id",
        "frame_local_idx",
        "absolute_path",
        "pt_path",
        "filename",
    )
    value = {
        key: row[key]
        for key in keys
        if key in row and row[key] is not None
    }
    if not value:
        value = {
            str(key): row[key]
            for key in sorted(row)
            if not str(key).startswith("_")
        }
    return value


def ordered_sample_sequence_identity(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    identities = [_stable_row_identity(row) for row in rows]
    return {
        "policy": SAMPLE_SEQUENCE_POLICY,
        "row_count": len(identities),
        "ordered_row_identity_sha256": canonical_json_sha256(identities),
        "first_row_identity_sha256": (
            canonical_json_sha256(identities[0]) if identities else None
        ),
        "last_row_identity_sha256": (
            canonical_json_sha256(identities[-1]) if identities else None
        ),
    }


def assert_sample_sequence_identity(
    rows: Sequence[Mapping[str, Any]],
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    observed = ordered_sample_sequence_identity(rows)
    if dict(observed) != dict(expected):
        raise RuntimeError(
            "FAIL_V60_RESUME_SAMPLE_SEQUENCE_IDENTITY: "
            f"observed={observed}, expected={dict(expected)}"
        )
    return observed


def configure_runtime_reproducibility(torch_module: Any, seed: int) -> dict[str, Any]:
    """Freeze safe backend flags without claiming deterministic CUDA scatter."""

    random.seed(int(seed))
    try:
        import numpy as np

        np.random.seed(int(seed))
    except ImportError:
        # NumPy is optional for the shared helper, but an installed NumPy
        # package that fails while importing/seeding is a corrupted runtime,
        # not permission to continue with an unseeded stochastic path.
        pass
    torch_module.manual_seed(int(seed))
    if torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(int(seed))
    cudnn = getattr(torch_module.backends, "cudnn", None)
    if cudnn is not None:
        cudnn.benchmark = False
        # index_add/scatter CUDA kernels may remain non-bitwise. Do not claim
        # deterministic algorithms without a real-GPU compatibility proof.
        cudnn.deterministic = False
        if hasattr(cudnn, "allow_tf32"):
            cudnn.allow_tf32 = False
    cuda_backend = getattr(torch_module.backends, "cuda", None)
    matmul = getattr(cuda_backend, "matmul", None)
    if matmul is not None and hasattr(matmul, "allow_tf32"):
        matmul.allow_tf32 = False
    cuda_available = bool(torch_module.cuda.is_available())
    cuda_device_name = None
    cuda_device_capability = None
    cuda_device_count = None
    cuda_device_query_error = None
    if cuda_available:
        try:
            cuda_device_count = int(torch_module.cuda.device_count())
            if cuda_device_count <= 0:
                raise RuntimeError(
                    "CUDA reported available but no visible device is "
                    "queryable"
                )
            cuda_device_name = str(torch_module.cuda.get_device_name(0))
            cuda_device_capability = list(
                torch_module.cuda.get_device_capability(0)
            )
        except Exception as exc:
            # A formal process that sees CUDA as available must bind a
            # concrete device identity.  Silently recording an unknown device
            # would allow the preflight and training process to use different
            # hardware/visibility contracts.
            raise RuntimeError(
                "FAIL_V60_RUNTIME_CUDA_DEVICE_IDENTITY: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    driver_version = None
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        driver_version = (
            completed.stdout.strip().splitlines()[0].strip()
            if completed.stdout.strip()
            else None
        )
    except Exception:
        driver_version = None
    return {
        "policy": GPU_REPRODUCIBILITY_POLICY,
        "seed": int(seed),
        "torch_version": str(torch_module.__version__),
        "torch_cuda_build": str(getattr(torch_module.version, "cuda", None)),
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_device_count,
        "cuda_device_name": cuda_device_name,
        "cuda_device_capability": cuda_device_capability,
        "cuda_device_query_error": cuda_device_query_error,
        "cuda_driver_version": driver_version,
        "cudnn_version": (
            int(cudnn.version())
            if cudnn is not None and cudnn.version() is not None
            else None
        ),
        "cudnn_benchmark": bool(
            getattr(cudnn, "benchmark", False)
        ),
        "cudnn_deterministic": bool(
            getattr(cudnn, "deterministic", False)
        ),
        "cudnn_allow_tf32": bool(
            getattr(cudnn, "allow_tf32", False)
        ),
        "cuda_matmul_allow_tf32": bool(
            getattr(matmul, "allow_tf32", False)
        ),
        "deterministic_algorithms_enabled": bool(
            torch_module.are_deterministic_algorithms_enabled()
        ),
        "cuda_bitwise_trajectory_claimed": False,
        "cpu_bitwise_resume_expected": True,
        "cuda_resume_comparison": (
            "state/cursor/counters exact; next output/loss within documented "
            "floating tolerance"
        ),
    }


def validate_checkpoint_phase(value: Any) -> str:
    phase = str(value)
    if phase not in CHECKPOINT_PHASES:
        raise RuntimeError(
            f"FAIL_V60_CHECKPOINT_PHASE: {phase!r}"
        )
    return phase


def cumulative_runtime(
    *,
    prior_elapsed_seconds: float,
    prior_gpu_hours: float,
    segment_started_monotonic: float,
    device_type: str,
    now_monotonic: float | None = None,
) -> dict[str, float]:
    """Return resume-safe cumulative wall time and GPU-hours.

    ``prior_*`` values come from the authoritative checkpoint generation.
    Segment-local time is never reported as whole-run time after a resume.
    GPU-hours count wall time only for segments whose declared device is CUDA.
    """

    import time

    now = time.perf_counter() if now_monotonic is None else float(now_monotonic)
    segment = max(0.0, now - float(segment_started_monotonic))
    elapsed = max(0.0, float(prior_elapsed_seconds)) + segment
    gpu_hours = max(0.0, float(prior_gpu_hours))
    if str(device_type).lower() == "cuda":
        gpu_hours += segment / 3600.0
    return {
        "cumulative_elapsed_seconds": elapsed,
        "cumulative_gpu_hours": gpu_hours,
        "current_process_segment_elapsed_seconds": segment,
    }


def committed_history_epoch_for_phase(
    *, checkpoint_phase: str, checkpoint_epoch: int
) -> int:
    """Return the last epoch whose history row is authoritatively committed.

    ``TRAINING_IN_PROGRESS`` payloads are saved with ``checkpoint_epoch`` equal
    to the previously committed epoch.  ``PENDING_VALIDATION`` payloads are
    saved with the current epoch after its optimizer/scheduler transition but
    before its validation/history commit, so exactly that phase subtracts one.
    """

    phase = validate_checkpoint_phase(checkpoint_phase)
    epoch = int(checkpoint_epoch)
    if phase == PENDING_VALIDATION:
        return epoch - 1
    return epoch


def source_pt_launch_identity_from_environment(
    *,
    required: bool,
) -> dict[str, Any] | None:
    receipt_text = os.environ.get("V60_SOURCE_PT_QUICK_RECEIPT", "").strip()
    receipt_sha = os.environ.get(
        "V60_SOURCE_PT_QUICK_RECEIPT_SHA256", ""
    ).strip().upper()
    if not receipt_text:
        if required:
            raise RuntimeError(
                "FAIL_V60_SOURCE_PT_QUICK_RECEIPT_REQUIRED"
            )
        return None
    receipt_path = Path(receipt_text)
    if not receipt_path.is_file():
        raise RuntimeError("FAIL_V60_SOURCE_PT_QUICK_RECEIPT_MISSING")
    observed_sha = hashlib.sha256(receipt_path.read_bytes()).hexdigest().upper()
    if observed_sha != receipt_sha:
        raise RuntimeError("FAIL_V60_SOURCE_PT_QUICK_RECEIPT_SHA256")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (
        receipt.get("format")
        != "V60_SOURCE_PT_LAUNCH_RESUME_RECEIPT_V1"
        or int(receipt.get("locked_test_access_count", -1)) != 0
    ):
        raise RuntimeError("FAIL_V60_SOURCE_PT_QUICK_RECEIPT_FORMAT")
    return {
        "receipt_path": str(receipt_path.resolve()),
        "receipt_sha256": observed_sha,
        "quick_report_sha256": str(
            receipt.get("quick_report_sha256", "")
        ).upper(),
        "quick_semantic_identity_sha256": str(
            receipt.get("quick_semantic_identity_sha256", "")
        ).upper(),
        "inventory_summary_sha256": str(
            (receipt.get("inventory") or {}).get("summary_sha256", "")
        ).upper(),
        "inventory_aggregate_sha256": dict(
            (receipt.get("inventory") or {}).get("aggregate_sha256") or {}
        ),
        "locked_test_access_count": 0,
    }


__all__ = [
    "CHECKPOINT_PHASES",
    "EPOCH_COMMITTED",
    "FORMAL_SAFE_STOP_REQUEST_FILENAME",
    "GPU_REPRODUCIBILITY_POLICY",
    "PENDING_VALIDATION",
    "PERIODIC_RECOVERY_INTERVAL_STEPS",
    "SAMPLE_SEQUENCE_POLICY",
    "TRAINING_IN_PROGRESS",
    "assert_sample_sequence_identity",
    "canonical_json_sha256",
    "configure_runtime_reproducibility",
    "committed_history_epoch_for_phase",
    "cumulative_runtime",
    "formal_safe_stop_request",
    "ordered_sample_sequence_identity",
    "source_pt_launch_identity_from_environment",
    "validate_checkpoint_phase",
]
