"""Build the only formal V60 Stage-C2 target cache with prelaunch provenance.

The earlier ``formal_clean_sdv_target_cache`` directory is retained as a
pilot.  It was started before the final locked-test guard/code identity was
frozen and is never accepted for formal training.  This runner writes an
execution identity *before* spawning the numerical builder, builds into a new
empty directory with ``--resume 0``, verifies that every recorded source is
unchanged, and cross-checks all semantic payload hashes against the pilot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parents[1]
GOVERNANCE = ROOT / "00_governance"
sys.path.insert(0, str(GOVERNANCE))

from locked_test_guard import (  # noqa: E402
    assert_zero_locked_test_access,
    deny_protected_command,
    deny_protected_path,
    install_python_open_audit_hook,
)


install_python_open_audit_hook()
deny_protected_command(sys.argv)

HERE = Path(__file__).resolve().parent
NUMERICAL_RUNNER = HERE / "run_formal_clean_sdv_target_cache.py"
PILOT_DIR = HERE / "formal_clean_sdv_target_cache"
DEFAULT_OUTPUT = HERE / "formal_clean_sdv_target_cache_v2"
MANIFEST = ROOT / "00_governance/clean_dev_manifest.csv"
PLAN = ROOT / "00_governance/frozen_retraining_plan.json"
AMENDMENT = ROOT / "00_governance/pre_formal_protocol_amendment_v2.json"
FULL_SOURCE_INVENTORY = (
    ROOT
    / "03_preflight/outputs_source_pt_inventory_formal"
    / "v60_source_pt_inventory.json"
)
SOURCE_PT_INVENTORY_AUDITOR = (
    ROOT / "03_preflight/audit_v60_source_pt_inventory.py"
)
EXPECTED_INVENTORY_SUMMARY_SHA256 = (
    "B7CB418032E1A8A4A20B09BF35C69A3193808A3A8CBC625673327A52E3D4D602"
)
EXPECTED_INVENTORY_COMBINED_SHA256 = (
    "3645D2EC352230B771954F31069F8EA4BC991AD07B834CB6927D691A2FF43120"
)
POLICY_A = (
    PROJECT
    / "V20/47_stageC2_semantic_sdv"
    / "outputs_stageC2_policyA_20260714_031423"
    / "stageC2_target_policy_A.json"
)
POLICY_A_ID = "STAGEC2_POLICY_A_LABEL_BUCKETS_SDV15_3FRAME_CUMMAX_V1"
POLICY_A_SHA256 = (
    "332A3F1D769A26E1686DFC642799303C193FD57B95E7B1AEEE69216341184449"
)
POLICY_A_FILE_SHA256 = (
    "C7E3B0990D32BD90FD5BCCB57570DF557A5B4F6D8FE35876E496CABF10942746"
)
LEGACY_SCALER_DIR = Path(r"H:\processed_dataset_all_models\scalers")
PASS_VERDICT = "PASS_V60_FORMAL_TARGET_CACHE_V2_PROVENANCE"
PHYSICAL_NONNEGATIVE_FIELDS = (
    "sdv14_physical_instantaneous",
    "sdv15_physical_raw",
    "sdv15_physical_three_snapshot_envelope",
)
PHYSICAL_NONNEGATIVE_AUDIT_KEYS = {
    "verdict",
    "scope",
    "contract",
    "repair_or_clamp_applied",
    "fields",
    "validation_pt_reads",
    "test_pt_reads",
    "locked_test_access_count",
}
PHYSICAL_NONNEGATIVE_FIELD_KEYS = {
    "global_minimum",
    "negative_count",
}

EXECUTION_SOURCES = (
    Path(__file__).resolve(),
    NUMERICAL_RUNNER,
    HERE / "build_clean_sdv_targets.py",
    HERE / "fit_sdv14_positive_transform.py",
    ROOT / "01_data_contract/legacy_decode.py",
    PROJECT / "V20/04_physical_data_adapter/v20_physical_adapter.py",
    GOVERNANCE / "locked_test_guard.py",
    SOURCE_PT_INVENTORY_AUDITOR,
)
INPUT_ARTIFACTS = (
    MANIFEST,
    PLAN,
    AMENDMENT,
    FULL_SOURCE_INVENTORY,
    POLICY_A,
    LEGACY_SCALER_DIR / "macro_scaler.pkl",
    LEGACY_SCALER_DIR / "micro_u_scaler.pkl",
    LEGACY_SCALER_DIR / "micro_s_scaler.pkl",
    LEGACY_SCALER_DIR / "micro_le_scaler.pkl",
)


class TargetCacheBuildLockError(RuntimeError):
    """Fail-closed output reservation error; never write into the output."""


@dataclass(frozen=True)
class OutputBuildLockOwnership:
    descriptor: int
    lock_path: Path
    output_dir: Path
    owner_uuid: str
    pid: int
    process_create_time: float


def audit_source_inventory_binding(
    quick_report_path: str | Path,
    quick_gate_path: str | Path,
) -> dict[str, Any]:
    inventory = read_json(FULL_SOURCE_INVENTORY)
    quick_report_path = deny_protected_path(quick_report_path)
    quick_gate_path = deny_protected_path(quick_gate_path)
    quick = read_json(quick_report_path)
    quick_gate = read_json(quick_gate_path)
    inventory_sha256 = sha256_file(FULL_SOURCE_INVENTORY)
    counts = inventory.get("counts") or {}
    inventory_details = inventory.get("inventory") or {}
    aggregate = {
        "train": str(inventory_details.get("train_aggregate_sha256", "")).upper(),
        "validation": str(
            inventory_details.get("validation_aggregate_sha256", "")
        ).upper(),
        "combined": str(
            inventory_details.get("combined_aggregate_sha256", "")
        ).upper(),
    }
    quick_aggregate = quick.get("inventory_aggregate_sha256") or {}
    require(
        inventory.get("verdict") == "PASS_V60_SOURCE_PT_FULL_HASH_INVENTORY"
        and inventory_sha256 == EXPECTED_INVENTORY_SUMMARY_SHA256
        and int(counts.get("rows", -1)) == 13770
        and int(counts.get("train_rows", -1)) == 12240
        and int(counts.get("validation_rows", -1)) == 1530
        and str(aggregate.get("combined", "")).upper()
        == EXPECTED_INVENTORY_COMBINED_SHA256
        and int(inventory.get("locked_test_access_count", -1)) == 0,
        "FAIL_V60_TARGET_V2_FULL_SOURCE_INVENTORY_BINDING",
    )
    require(
        quick.get("verdict") == "PASS_V60_SOURCE_PT_QUICK_METADATA_GATE"
        and str(quick.get("inventory_summary_sha256", "")).upper()
        == EXPECTED_INVENTORY_SUMMARY_SHA256
        and int(quick.get("rows_checked", -1)) == 13770
        and quick_aggregate == aggregate
        and bool((quick.get("checks") or {}).get("path_size_mtime_ns_exact"))
        and int((quick.get("checks") or {}).get("pt_payload_bytes_read", -1)) == 0
        and int(quick.get("locked_test_access_count", -1)) == 0,
        "FAIL_V60_TARGET_V2_SOURCE_QUICK_GATE_BINDING",
    )
    require(
        quick_gate == quick,
        "FAIL_V60_TARGET_V2_SOURCE_QUICK_GATE_RECEIPT",
    )
    return {
        "inventory_summary_path": str(FULL_SOURCE_INVENTORY.resolve()),
        "inventory_summary_sha256": inventory_sha256,
        "inventory_aggregate_sha256": aggregate,
        "quick_report_path": str(quick_report_path.resolve()),
        "quick_report_sha256": sha256_file(quick_report_path),
        "quick_gate_path": str(quick_gate_path.resolve()),
        "quick_gate_sha256": sha256_file(quick_gate_path),
        "quick_gate_current_run": True,
        "rows_bound": 13770,
        "train_rows_bound": 12240,
        "validation_rows_bound": 1530,
        "source_bytes_bound": int(inventory_details.get("total_bytes", -1)),
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    source = deny_protected_path(path)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: str | Path) -> dict[str, Any]:
    source = deny_protected_path(path)
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {source}")
    return value


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    destination = deny_protected_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, destination)


def require(condition: bool, code: str, detail: str = "") -> None:
    if not condition:
        raise RuntimeError(f"{code}{': ' + detail if detail else ''}")


def validate_physical_nonnegative_audit(
    value: Any, *, location: str
) -> dict[str, Any]:
    """Validate the core train-only physical target proof exactly."""

    require(
        isinstance(value, Mapping)
        and set(value) == PHYSICAL_NONNEGATIVE_AUDIT_KEYS,
        "FAIL_V60_TARGET_V2_PHYSICAL_NONNEGATIVE_STRUCTURE",
        location,
    )
    require(
        value.get("verdict")
        == "PASS_V60_C2_FULL_TRAIN_PHYSICAL_NONNEGATIVE_TARGETS"
        and value.get("scope") == "ORIGINAL_TRAIN_ONLY"
        and value.get("contract")
        == "SDV14_AND_SDV15_PHYSICAL_VALUES_MUST_BE_FINITE_AND_GE_ZERO"
        and value.get("repair_or_clamp_applied") is False,
        "FAIL_V60_TARGET_V2_PHYSICAL_NONNEGATIVE_CONTRACT",
        location,
    )
    for counter in (
        "validation_pt_reads",
        "test_pt_reads",
        "locked_test_access_count",
    ):
        observed = value.get(counter)
        require(
            isinstance(observed, int)
            and not isinstance(observed, bool)
            and observed == 0,
            "FAIL_V60_TARGET_V2_PHYSICAL_NONNEGATIVE_ACCESS",
            f"{location}:{counter}",
        )
    fields = value.get("fields")
    require(
        isinstance(fields, Mapping)
        and set(fields) == set(PHYSICAL_NONNEGATIVE_FIELDS),
        "FAIL_V60_TARGET_V2_PHYSICAL_NONNEGATIVE_FIELDS",
        location,
    )
    normalized_fields: dict[str, dict[str, Any]] = {}
    for field_name in PHYSICAL_NONNEGATIVE_FIELDS:
        field = fields[field_name]
        require(
            isinstance(field, Mapping)
            and set(field) == PHYSICAL_NONNEGATIVE_FIELD_KEYS,
            "FAIL_V60_TARGET_V2_PHYSICAL_NONNEGATIVE_FIELD_STRUCTURE",
            f"{location}:{field_name}",
        )
        minimum_raw = field.get("global_minimum")
        negative_raw = field.get("negative_count")
        require(
            isinstance(minimum_raw, (int, float))
            and not isinstance(minimum_raw, bool),
            "FAIL_V60_TARGET_V2_PHYSICAL_NONNEGATIVE_FIELD_TYPE",
            f"{location}:{field_name}:global_minimum",
        )
        require(
            isinstance(negative_raw, int)
            and not isinstance(negative_raw, bool),
            "FAIL_V60_TARGET_V2_PHYSICAL_NONNEGATIVE_FIELD_TYPE",
            f"{location}:{field_name}:negative_count",
        )
        minimum = float(minimum_raw)
        negative_count = int(negative_raw)
        require(
            math.isfinite(minimum)
            and minimum >= 0.0
            and negative_count == 0,
            "FAIL_V60_TARGET_V2_PHYSICAL_NONNEGATIVE_FIELD",
            f"{location}:{field_name}",
        )
        normalized_fields[field_name] = {
            "global_minimum": minimum,
            "negative_count": negative_count,
        }
    return {
        "verdict": str(value["verdict"]),
        "scope": str(value["scope"]),
        "contract": str(value["contract"]),
        "repair_or_clamp_applied": False,
        "fields": normalized_fields,
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }


def validate_physical_nonnegative_triplet(
    report: Mapping[str, Any],
    provenance: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    normalized = {
        location: validate_physical_nonnegative_audit(
            payload.get("physical_nonnegative_audit"),
            location=location,
        )
        for location, payload in (
            ("formal_report", report),
            ("execution_provenance", provenance),
            ("pass_gate", gate),
        )
    }
    require(
        normalized["formal_report"]
        == normalized["execution_provenance"]
        == normalized["pass_gate"],
        "FAIL_V60_TARGET_V2_PHYSICAL_NONNEGATIVE_DRIFT",
    )
    return normalized["formal_report"]


def _current_process_create_time() -> float:
    import psutil

    try:
        value = float(psutil.Process(os.getpid()).create_time())
    except (psutil.NoSuchProcess, psutil.ZombieProcess) as exc:
        raise TargetCacheBuildLockError(
            "FAIL_V60_TARGET_V2_CURRENT_PROCESS_IDENTITY"
        ) from exc
    except (psutil.AccessDenied, OSError) as exc:
        raise TargetCacheBuildLockError(
            "FAIL_V60_TARGET_V2_PROCESS_IDENTITY_UNCERTAIN"
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        raise TargetCacheBuildLockError(
            "FAIL_V60_TARGET_V2_CURRENT_PROCESS_CREATE_TIME"
        )
    return value


def _existing_process_identity_status(
    pid: int, process_create_time: float
) -> str:
    import psutil

    try:
        process = psutil.Process(int(pid))
        if not process.is_running():
            return "dead"
        if process.status() == psutil.STATUS_ZOMBIE:
            return "dead"
        observed = float(process.create_time())
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return "dead"
    except (psutil.AccessDenied, OSError) as exc:
        raise TargetCacheBuildLockError(
            "FAIL_V60_TARGET_V2_PROCESS_IDENTITY_UNCERTAIN"
        ) from exc
    if not math.isfinite(observed):
        raise TargetCacheBuildLockError(
            "FAIL_V60_TARGET_V2_PROCESS_IDENTITY_UNCERTAIN"
        )
    if abs(observed - float(process_create_time)) > 1.0e-3:
        return "pid_reused"
    return "same_process"


def _output_build_lock_path(output_dir: Path) -> Path:
    return output_dir.with_name(output_dir.name + ".exclusive_build.lock")


def _validate_output_build_lock(
    value: Mapping[str, Any], *, output_dir: Path
) -> dict[str, Any]:
    try:
        owner_uuid = str(uuid.UUID(str(value["owner_uuid"])))
        pid = int(value["pid"])
        process_create_time = float(value["process_create_time"])
        recorded_output = Path(str(value["output_dir"])).resolve()
    except (KeyError, TypeError, ValueError) as exc:
        raise TargetCacheBuildLockError(
            "FAIL_V60_TARGET_V2_BUILD_LOCK_CORRUPT"
        ) from exc
    if (
        value.get("format") != "V60_TARGET_CACHE_V2_BUILD_LOCK_V1"
        or pid <= 0
        or not math.isfinite(process_create_time)
        or process_create_time <= 0.0
        or recorded_output != output_dir.resolve()
        or int(value.get("locked_test_access_count", -1)) != 0
    ):
        raise TargetCacheBuildLockError(
            "FAIL_V60_TARGET_V2_BUILD_LOCK_CORRUPT"
        )
    return {
        **dict(value),
        "owner_uuid": owner_uuid,
        "pid": pid,
        "process_create_time": process_create_time,
    }


def acquire_output_build_lock(
    output_dir: str | Path,
) -> OutputBuildLockOwnership:
    """Reserve one canonical output before any emptiness check or write."""

    output = deny_protected_path(output_dir)
    lock_path = deny_protected_path(_output_build_lock_path(output))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    owner_uuid = str(uuid.uuid4())
    pid = os.getpid()
    process_create_time = _current_process_create_time()
    try:
        descriptor = os.open(
            lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY
        )
    except FileExistsError as exc:
        try:
            existing_raw = json.loads(
                lock_path.read_text(encoding="utf-8")
            )
            if not isinstance(existing_raw, dict):
                raise TypeError("lock payload is not an object")
            existing = _validate_output_build_lock(
                existing_raw, output_dir=output
            )
        except TargetCacheBuildLockError:
            raise
        except (json.JSONDecodeError, OSError, TypeError) as parse_exc:
            raise TargetCacheBuildLockError(
                "FAIL_V60_TARGET_V2_BUILD_LOCK_CORRUPT"
            ) from parse_exc
        status = _existing_process_identity_status(
            int(existing["pid"]),
            float(existing["process_create_time"]),
        )
        if status == "same_process":
            code = "FAIL_V60_TARGET_V2_DUPLICATE_BUILD"
        else:
            # A crash can leave both a partial output and a stale lock.  The
            # formal cache is resume-forbidden, so automatic lock removal
            # would be a TOCTOU permission to overwrite evidence.
            code = "FAIL_V60_TARGET_V2_STALE_BUILD_LOCK_REVIEW_REQUIRED"
        raise TargetCacheBuildLockError(
            f"{code}: pid={existing['pid']}, status={status}"
        ) from exc
    payload = json.dumps(
        {
            "format": "V60_TARGET_CACHE_V2_BUILD_LOCK_V1",
            "owner_uuid": owner_uuid,
            "pid": pid,
            "process_create_time": process_create_time,
            "output_dir": str(output.resolve()),
            "created_at_utc": utc_now(),
            "resume": False,
            "locked_test_access_count": 0,
        },
        indent=2,
        allow_nan=False,
    ).encode("utf-8")
    view = memoryview(payload)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            os.close(descriptor)
            raise TargetCacheBuildLockError(
                "FAIL_V60_TARGET_V2_BUILD_LOCK_WRITE"
            )
        view = view[written:]
    os.fsync(descriptor)
    return OutputBuildLockOwnership(
        descriptor=descriptor,
        lock_path=lock_path,
        output_dir=output.resolve(),
        owner_uuid=owner_uuid,
        pid=pid,
        process_create_time=process_create_time,
    )


def release_output_build_lock(
    ownership: OutputBuildLockOwnership,
) -> None:
    try:
        os.close(ownership.descriptor)
    finally:
        if not ownership.lock_path.is_file():
            raise TargetCacheBuildLockError(
                "FAIL_V60_TARGET_V2_BUILD_LOCK_MISSING_ON_RELEASE"
            )
        try:
            current_raw = json.loads(
                ownership.lock_path.read_text(encoding="utf-8")
            )
            if not isinstance(current_raw, dict):
                raise TypeError("lock payload is not an object")
            current = _validate_output_build_lock(
                current_raw,
                output_dir=ownership.output_dir,
            )
        except TargetCacheBuildLockError:
            raise
        except (json.JSONDecodeError, OSError, TypeError) as exc:
            raise TargetCacheBuildLockError(
                "FAIL_V60_TARGET_V2_BUILD_LOCK_CORRUPT_ON_RELEASE"
            ) from exc
        if (
            current["owner_uuid"] != ownership.owner_uuid
            or int(current["pid"]) != ownership.pid
            or abs(
                float(current["process_create_time"])
                - ownership.process_create_time
            )
            > 1.0e-3
            or Path(str(current["output_dir"])).resolve()
            != ownership.output_dir
        ):
            raise TargetCacheBuildLockError(
                "FAIL_V60_TARGET_V2_BUILD_LOCK_OWNER_MISMATCH_ON_RELEASE"
            )
        ownership.lock_path.unlink()


def file_identity(path: Path) -> dict[str, Any]:
    source = deny_protected_path(path)
    require(source.is_file(), "FAIL_V60_TARGET_V2_SOURCE_MISSING", str(source))
    stat = source.stat()
    return {
        "path": str(source.resolve()),
        "sha256": sha256_file(source),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def assert_no_conflicting_cache_worker() -> None:
    import psutil

    ancestors: set[int] = set()
    try:
        parent = psutil.Process(os.getpid()).parent()
        while parent is not None:
            ancestors.add(int(parent.pid))
            parent = parent.parent()
    except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied, OSError) as exc:
        raise RuntimeError(
            "FAIL_V60_TARGET_V2_PROCESS_IDENTITY_UNCERTAIN: "
            f"ancestor_scan={type(exc).__name__}"
        ) from exc

    found: list[dict[str, Any]] = []
    uncertain_python: list[dict[str, Any]] = []
    for process in psutil.process_iter(
        ["pid", "name", "exe", "cmdline", "create_time"]
    ):
        if process.pid == os.getpid():
            continue
        try:
            info = dict(process.info or {})
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except (psutil.AccessDenied, OSError) as exc:
            raise RuntimeError(
                "FAIL_V60_TARGET_V2_PROCESS_IDENTITY_UNCERTAIN: "
                f"pid={process.pid}"
            ) from exc
        process_pid = int(info.get("pid", process.pid))
        if process_pid in ancestors:
            continue
        name = str(info.get("name") or "").lower()
        executable = str(info.get("exe") or "").replace(
            "\\", "/"
        ).lower()
        python_like = (
            name.startswith("python")
            or Path(executable).name.lower().startswith("python")
        )
        command_fields = info.get("cmdline")
        if not command_fields:
            if python_like:
                uncertain_python.append(
                    {
                        "pid": process_pid,
                        "name": name or None,
                        "exe": executable or None,
                        "reason": "CMDLINE_UNAVAILABLE",
                    }
                )
            continue
        try:
            command = " ".join(str(field) for field in command_fields)
        except (TypeError, ValueError) as exc:
            if python_like:
                uncertain_python.append(
                    {
                        "pid": process_pid,
                        "name": name or None,
                        "exe": executable or None,
                        "reason": f"CMDLINE_INVALID_{type(exc).__name__}",
                    }
                )
            continue
        normalized = command.replace("\\", "/").lower()
        legacy_builder = (
            "run_formal_clean_sdv_target_cache.py" in normalized
        )
        another_v2_wrapper = (
            "run_formal_clean_sdv_target_cache_v2.py" in normalized
        )
        unrelated_launcher = (
            "continue_after_formal_scalers.py" in normalized
        )
        if legacy_builder or another_v2_wrapper or unrelated_launcher:
            found.append({"pid": process_pid, "command": command})
    require(
        not uncertain_python,
        "FAIL_V60_TARGET_V2_PROCESS_IDENTITY_UNCERTAIN",
        json.dumps(uncertain_python),
    )
    require(
        not found,
        "FAIL_V60_TARGET_V2_CONFLICTING_CACHE_WORKER",
        json.dumps(found),
    )


def run_current_source_quick_gate(
    *,
    output_dir: Path,
    python: Path,
    directory_name: str,
) -> tuple[Path, Path]:
    """Create a fresh 13,770-row path/size/mtime receipt for this cache run."""

    require(
        directory_name
        in {
            "source_pt_quick_gate_prebuild",
            "source_pt_quick_gate_postbuild",
        },
        "FAIL_V60_TARGET_V2_QUICK_GATE_DIRECTORY",
    )
    quick_dir = output_dir / directory_name
    quick_dir.mkdir(parents=True, exist_ok=False)
    command = [
        str(python),
        str(SOURCE_PT_INVENTORY_AUDITOR),
        "--mode",
        "quick",
        "--manifest",
        str(MANIFEST),
        "--inventory_summary",
        str(FULL_SOURCE_INVENTORY),
        "--output_dir",
        str(quick_dir),
    ]
    deny_protected_command(command)
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    with (quick_dir / "quick_stdout.log").open(
        "w", encoding="utf-8"
    ) as stdout, (quick_dir / "quick_stderr.log").open(
        "w", encoding="utf-8"
    ) as stderr:
        completed = subprocess.run(
            command,
            cwd=str(ROOT),
            env=environment,
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
    require(
        completed.returncode == 0,
        "FAIL_V60_TARGET_V2_CURRENT_SOURCE_QUICK_GATE",
        str(completed.returncode),
    )
    report_path = quick_dir / "v60_source_pt_quick_gate_report.json"
    gate_path = quick_dir / "PASS_V60_SOURCE_PT_QUICK_METADATA_GATE.gate"
    require(
        report_path.is_file() and gate_path.is_file(),
        "FAIL_V60_TARGET_V2_CURRENT_SOURCE_QUICK_OUTPUT",
    )
    return report_path, gate_path


def audit_train_chronology() -> dict[str, Any]:
    with deny_protected_path(MANIFEST).open(
        "r", newline="", encoding="utf-8-sig"
    ) as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if str(row.get("split", "")).strip().lower() == "train"
            and str(row.get("include_in_training", "")).strip().lower()
            in {"1", "true", "yes"}
        ]
    groups: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(int(row["source_sample_id"]), []).append(row)
    require(
        len(rows) == 12240 and len(groups) == 4080,
        "FAIL_V60_TARGET_V2_CHRONOLOGY_SCOPE",
    )
    frame_id_hash = hashlib.sha256()
    for group_id in sorted(groups):
        ordered = sorted(
            groups[group_id],
            key=lambda row: int(row["frame_local_idx"]),
        )
        local = [int(row["frame_local_idx"]) for row in ordered]
        frame_ids = [int(row["frame_id"]) for row in ordered]
        require(
            local == [0, 1, 2]
            and len(set(frame_ids)) == 3
            and frame_ids[0] < frame_ids[1] < frame_ids[2],
            "FAIL_V60_TARGET_V2_FRAME_CHRONOLOGY",
            f"group={group_id}, local={local}, frame_ids={frame_ids}",
        )
        frame_id_hash.update(
            f"{group_id}:{frame_ids[0]},{frame_ids[1]},{frame_ids[2]}\n".encode(
                "ascii"
            )
        )
    return {
        "chronology_source": (
            "frozen frame_local_idx corroborated by increasing FrameID"
        ),
        "train_group_count": 4080,
        "train_row_count": 12240,
        "groups_with_exactly_three_frames": 4080,
        "groups_with_strictly_increasing_unique_frame_ids": 4080,
        "frame_id_sequence_sha256": frame_id_hash.hexdigest().upper(),
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }


def compare_with_pilot(output_dir: Path) -> dict[str, Any]:
    pilot_report = PILOT_DIR / "formal_clean_sdv_target_cache_report.json"
    pilot_index_path = PILOT_DIR / "stageC2_group_cache_index.json"
    v2_report_path = output_dir / "formal_clean_sdv_target_cache_report.json"
    v2_index_path = output_dir / "stageC2_group_cache_index.json"
    for path in (
        pilot_report,
        pilot_index_path,
        v2_report_path,
        v2_index_path,
    ):
        require(
            deny_protected_path(path).is_file(),
            "FAIL_V60_TARGET_V2_CROSSCHECK_INPUT",
            str(path),
        )
    pilot = read_json(pilot_report)
    v2 = read_json(v2_report_path)
    pilot_index = read_json(pilot_index_path)
    v2_index = read_json(v2_index_path)
    require(
        pilot.get("formal_complete") is True
        and v2.get("formal_complete") is True,
        "FAIL_V60_TARGET_V2_FORMAL_SCOPE",
    )
    for field in (
        "requested_group_count",
        "row_count",
        "group_bucket_counts",
        "row_bucket_counts",
        "family_group_counts",
        "target_semantics",
        "corrected_monotonic_violation_count",
        "no_damage_hotspot_violation_count",
    ):
        require(
            pilot.get(field) == v2.get(field),
            "FAIL_V60_TARGET_V2_PILOT_AGGREGATE_MISMATCH",
            field,
        )
    pilot_entries = {
        int(row["source_group_id"]): str(
            row["semantic_payload_sha256"]
        ).upper()
        for row in pilot_index.get("entries", [])
    }
    v2_entries = {
        int(row["source_group_id"]): str(
            row["semantic_payload_sha256"]
        ).upper()
        for row in v2_index.get("entries", [])
    }
    require(
        len(pilot_entries) == 4080
        and pilot_entries == v2_entries,
        "FAIL_V60_TARGET_V2_SEMANTIC_PAYLOAD_MISMATCH",
    )
    return {
        "pilot_status": "PILOT_ONLY_NOT_FORMAL_RELEASE",
        "pilot_report": str(pilot_report.resolve()),
        "pilot_report_sha256": sha256_file(pilot_report),
        "v2_report": str(v2_report_path.resolve()),
        "v2_report_sha256": sha256_file(v2_report_path),
        "aggregate_statistics_identical": True,
        "semantic_payload_hashes_identical": True,
        "semantic_payload_group_count": 4080,
    }


def _run_locked(*, output_dir: Path, python: Path) -> Mapping[str, Any]:
    assert_no_conflicting_cache_worker()
    output_dir = deny_protected_path(output_dir)
    python = deny_protected_path(python)
    require(python.is_file(), "FAIL_V60_TARGET_V2_PYTHON", str(python))
    if output_dir.exists():
        require(
            not any(output_dir.iterdir()),
            "FAIL_V60_TARGET_V2_OUTPUT_NOT_EMPTY_RESUME_FORBIDDEN",
            str(output_dir),
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    quick_report_path, quick_gate_path = run_current_source_quick_gate(
        output_dir=output_dir,
        python=python,
        directory_name="source_pt_quick_gate_prebuild",
    )
    source_inventory_prebuild = audit_source_inventory_binding(
        quick_report_path,
        quick_gate_path,
    )
    chronology = audit_train_chronology()
    policy = read_json(POLICY_A)
    policy_binding = {
        "path": str(POLICY_A.resolve()),
        "file_sha256": sha256_file(POLICY_A),
        "policy_id": policy.get("policy_id"),
        "policy_sha256": (
            (policy.get("validation") or {}).get("policy_hash")
        ),
        "frame_semantics_audit_verdict_preserved": policy.get(
            "frame_semantics_audit_verdict_preserved"
        ),
        "frame_role": policy.get("frame_role"),
        "bucket_rule": policy.get("bucket_rule"),
        "fixed_stage_semantics_used": False,
        "state0_elastic_or_damage_free_claim_allowed": False,
        "locked_test_access_count": 0,
    }
    require(
        policy_binding["file_sha256"] == POLICY_A_FILE_SHA256
        and policy_binding["policy_id"] == POLICY_A_ID
        and str(policy_binding["policy_sha256"]).upper() == POLICY_A_SHA256
        and policy_binding["frame_semantics_audit_verdict_preserved"]
        == "FAIL_STAGEC_FRAME_SEMANTICS"
        and policy_binding["frame_role"]
        == "chronological_audit_and_sampling_only"
        and policy_binding["bucket_rule"]
        == "label_derived_g14_g15_never_fixed_stage",
        "FAIL_V60_TARGET_V2_POLICY_A_BINDING",
    )
    cache_dir = output_dir / "group_cache"
    input_artifact_paths = (
        *INPUT_ARTIFACTS,
        quick_report_path,
        quick_gate_path,
    )
    identities = {
        "execution_sources": [
            file_identity(path) for path in EXECUTION_SOURCES
        ],
        "input_artifacts": [
            file_identity(path) for path in input_artifact_paths
        ],
    }
    command = [
        str(python),
        str(NUMERICAL_RUNNER),
        "--manifest",
        str(MANIFEST),
        "--legacy_scaler_dir",
        str(LEGACY_SCALER_DIR),
        "--output_dir",
        str(output_dir),
        "--target_cache_dir",
        str(cache_dir),
        "--audit_groups",
        "4080",
        "--resume",
        "0",
        "--fit_positive_transform",
        "1",
        "--rebuild_invalid_cache",
        "0",
    ]
    deny_protected_command(command)
    prelaunch = {
        "format": "V60_FORMAL_TARGET_CACHE_EXECUTION_IDENTITY_V2",
        "status": "PRELAUNCH_FROZEN",
        "created_at_utc": utc_now(),
        "pid": os.getpid(),
        "command": command,
        "resume": False,
        "output_was_empty": True,
        **identities,
        "source_pt_inventory_binding": source_inventory_prebuild,
        "chronology_audit": chronology,
        "stagec2_target_policy_A": policy_binding,
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    prelaunch_path = output_dir / "execution_identity_prelaunch.json"
    atomic_json(prelaunch_path, prelaunch)
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["OMP_NUM_THREADS"] = "4"
    environment["MKL_NUM_THREADS"] = "4"
    stdout_path = output_dir / "builder_stdout.log"
    stderr_path = output_dir / "builder_stderr.log"
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        completed = subprocess.run(
            command,
            cwd=str(ROOT),
            env=environment,
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
    require(
        completed.returncode == 0,
        "FAIL_V60_TARGET_V2_BUILDER",
        str(completed.returncode),
    )
    post_quick_report_path, post_quick_gate_path = (
        run_current_source_quick_gate(
            output_dir=output_dir,
            python=python,
            directory_name="source_pt_quick_gate_postbuild",
        )
    )
    source_inventory_postbuild = audit_source_inventory_binding(
        post_quick_report_path,
        post_quick_gate_path,
    )
    require(
        source_inventory_prebuild["inventory_aggregate_sha256"]
        == source_inventory_postbuild["inventory_aggregate_sha256"]
        and source_inventory_prebuild["rows_bound"]
        == source_inventory_postbuild["rows_bound"]
        and source_inventory_prebuild["source_bytes_bound"]
        == source_inventory_postbuild["source_bytes_bound"],
        "FAIL_V60_TARGET_V2_SOURCE_INVENTORY_DRIFT_DURING_BUILD",
    )
    post_identities = {
        "execution_sources": [
            file_identity(path) for path in EXECUTION_SOURCES
        ],
        "input_artifacts": [
            file_identity(path) for path in input_artifact_paths
        ],
    }
    require(
        identities == post_identities,
        "FAIL_V60_TARGET_V2_EXECUTION_IDENTITY_DRIFT",
    )
    report_path = output_dir / "formal_clean_sdv_target_cache_report.json"
    artifact_path = (
        output_dir / "formal_clean_sdv_target_cache_artifact_hashes.json"
    )
    report = read_json(report_path)
    require(
        report.get("verdict")
        == "PASS_V60_FORMAL_CLEAN_SDV_TARGET_CACHE"
        and report.get("formal_complete") is True
        and int(report.get("built_group_count", -1)) == 4080
        and int(report.get("resumed_group_count", -1)) == 0,
        "FAIL_V60_TARGET_V2_NOT_FRESH_FORMAL",
    )
    native_domain = report.get("native_domain_audit") or {}
    require(
        native_domain.get("verdict")
        == "PASS_V60_C2_FULL_TRAIN_NATIVE_DOMAINS"
        and int(native_domain.get("group_count", -1)) == 4080
        and int(native_domain.get("source_row_count", -1)) == 12240
        and int(native_domain.get("invalid_mat_tag_count", -1)) == 0
        and int(native_domain.get("invalid_node_type_count", -1)) == 0
        and native_domain.get("mat_tag_contract")
        == "FINITE_EXACT_SET_{0,0.5,1}"
        and native_domain.get("node_type_contract")
        == "FINITE_EXACT_SET_{0,1}"
        and native_domain.get("repair_applied") is False,
        "FAIL_V60_TARGET_V2_NATIVE_CATEGORICAL_DOMAIN",
    )
    physical_nonnegative_audit = validate_physical_nonnegative_audit(
        report.get("physical_nonnegative_audit"),
        location="formal_report",
    )
    require(
        (report.get("authoritative_policy") or {}) == policy_binding,
        "FAIL_V60_TARGET_V2_REPORT_POLICY_A_BINDING",
    )
    crosscheck = compare_with_pilot(output_dir)
    assert_zero_locked_test_access(0)
    provenance = {
        "verdict": PASS_VERDICT,
        "completed_at_utc": utc_now(),
        "prelaunch_identity_path": str(prelaunch_path.resolve()),
        "prelaunch_identity_sha256": sha256_file(prelaunch_path),
        "command": command,
        "returncode": 0,
        "resume": False,
        "built_group_count": 4080,
        "resumed_group_count": 0,
        "source_identity_unchanged_during_run": True,
        "source_pt_inventory_binding": source_inventory_prebuild,
        "source_pt_inventory_binding_postbuild": (
            source_inventory_postbuild
        ),
        "source_pt_unchanged_prebuild_to_postbuild": True,
        "execution_sources": post_identities["execution_sources"],
        "input_artifacts": post_identities["input_artifacts"],
        "formal_report_path": str(report_path.resolve()),
        "formal_report_sha256": sha256_file(report_path),
        "artifact_manifest_path": str(artifact_path.resolve()),
        "artifact_manifest_sha256": sha256_file(artifact_path),
        "pilot_crosscheck": crosscheck,
        "chronology_audit": chronology,
        "stagec2_target_policy_A": policy_binding,
        "native_domain_audit": native_domain,
        "physical_nonnegative_audit": physical_nonnegative_audit,
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    provenance_path = output_dir / "execution_provenance_v2.json"
    atomic_json(provenance_path, provenance)
    gate = {
        "verdict": PASS_VERDICT,
        "provenance_path": str(provenance_path.resolve()),
        "provenance_sha256": sha256_file(provenance_path),
        "formal_report_sha256": sha256_file(report_path),
        "artifact_manifest_sha256": sha256_file(artifact_path),
        "fresh_resume_zero_build": True,
        "pilot_semantic_payload_crosscheck": True,
        "chronology_source": chronology["chronology_source"],
        "all_4080_groups_strict_frame_chronology": True,
        "source_pt_inventory_binding": source_inventory_prebuild,
        "source_pt_inventory_binding_postbuild": (
            source_inventory_postbuild
        ),
        "source_pt_unchanged_prebuild_to_postbuild": True,
        "stagec2_target_policy_A": policy_binding,
        "native_domain_audit": native_domain,
        "physical_nonnegative_audit": physical_nonnegative_audit,
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    validate_physical_nonnegative_triplet(report, provenance, gate)
    atomic_json(output_dir / f"{PASS_VERDICT}.gate", gate)
    return provenance


def run(*, output_dir: Path, python: Path) -> Mapping[str, Any]:
    """Run once under an output-adjacent O_EXCL reservation.

    The reservation is acquired before the output emptiness check, closing the
    two-wrapper TOCTOU window.  A stale or unreadable lock is preserved for
    review because this formal cache explicitly forbids resume.
    """

    output = deny_protected_path(output_dir)
    ownership = acquire_output_build_lock(output)
    try:
        return _run_locked(output_dir=output, python=python)
    finally:
        release_output_build_lock(ownership)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(r"C:\ProgramData\anaconda3\envs\fiber\python.exe"),
    )
    args = parser.parse_args(argv)
    try:
        result = run(output_dir=args.output_dir, python=args.python)
        print(json.dumps(result, indent=2), flush=True)
        return 0
    except Exception as exc:
        failure = {
            "verdict": "FAIL_V60_FORMAL_TARGET_CACHE_V2",
            "error": f"{type(exc).__name__}: {exc}",
            "validation_pt_reads": 0,
            "test_pt_reads": 0,
            "locked_test_access_count": 0,
        }
        if not isinstance(exc, TargetCacheBuildLockError):
            args.output_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(
                args.output_dir / "execution_provenance_failure.json",
                failure,
            )
        print(json.dumps(failure, indent=2), file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
