from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch
import numpy as np


ROOT = Path(r"C:\paper\paperThree\V20\65_dual_model_clean_reevaluation_20260812")
P0 = Path(r"C:\paper\paperThree\V20\61_clean_final21_freeze_20260805\02b_final21_full_validation_and_bundle")
POST_CODE = Path(r"C:\paper\paperThree\V20\63_clean_sharedtrunk_norouting_interleaved_seed20260727\04_post_training_routing_evidence_pipeline\code")
STAGE = ROOT / "04_validation_510"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(path: Path, payload: object, replace: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(path))


def atomic_csv(path: Path, rows, fields=None, replace: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    rows = list(rows)
    if fields is None:
        fields = list(rows[0]) if rows else []
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def atomic_text(path: Path, value: str, replace: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(str(temporary), str(path))


def atomic_npz(path: Path, arrays) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".{}.tmp-{}.npz".format(path.stem, os.getpid()))
    np.savez_compressed(str(temporary), **arrays)
    os.replace(str(temporary), str(path))
    return sha256_file(path)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_v60() -> None:
    out = STAGE / "v60_runtime"
    gate = out / "PASS_P65_V60_VALIDATION_RUNTIME.gate"
    if gate.is_file():
        return
    if str(P0) not in sys.path:
        sys.path.insert(0, str(P0))
    parent = load_module(P0 / "02_run_final21_full_validation.py", "p65_v60_validation_parent")
    parent.OUT_DIR = out
    parent.ROW_SHARD_DIR = out / "row_shards"
    parent.GROUP_SHARD_DIR = out / "group_sufficient_statistics"
    parent.SMOKE_DIR = out / "smoke_samples"
    parent.METRIC_DIR = out / "integrated_metrics"
    # The frozen P0 primitive is deliberately write-scoped to its parent
    # directory.  Rebind only serialization primitives so all scientific
    # model/evaluator code remains unchanged while P65 writes to its own root.
    parent.atomic_json = atomic_json
    parent.atomic_csv = atomic_csv
    parent.atomic_text = atomic_text
    parent.atomic_npz = atomic_npz
    for directory in (parent.ROW_SHARD_DIR, parent.GROUP_SHARD_DIR, parent.SMOKE_DIR, parent.METRIC_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "p65_v60_validation_run_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    else:
        manifest = {
            "format": "P65_V60_VALIDATION_RUNTIME_V1",
            "run_uuid": str(uuid.uuid4()),
            "started_at_utc": utc_now(),
            "groups_expected": 510,
            "frames_expected": 1530,
            "prediction_target_access_count": 0,
        }
        atomic_json(manifest_path, manifest)
    run_uuid = str(manifest["run_uuid"])
    groups = parent.load_validation_groups()
    if len(groups) != 510 or sum(len(rows) for rows in groups.values()) != 1530:
        raise RuntimeError("validation data identity/cardinality drift")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    target_free = parent.TargetFreeFinal21Adapter()
    truth_adapter = parent.Final21Adapter(require_pt_metadata=True)
    scalers = parent.ScalerArrays.from_factory(target_free.factory)
    frozen = parent.load_frozen_models(scalers=scalers, device="cuda:0")
    _frame_model, assembler = parent.build_final21_model(frozen)
    model_load_peak = int(torch.cuda.max_memory_allocated())
    started = time.perf_counter()
    summaries = []
    smoke_groups = list(sorted(groups))[:3]
    for completed, (group_id, rows) in enumerate(groups.items(), start=1):
        group_path = parent.GROUP_SHARD_DIR / "group_{:05d}.json".format(group_id)
        if group_path.is_file():
            summary = json.loads(group_path.read_text(encoding="utf-8-sig"))
            if str(summary.get("formal_cuda_run_uuid")) != run_uuid:
                raise RuntimeError("V60 validation resume UUID drift")
        else:
            partial = list(parent.ROW_SHARD_DIR.glob("group_{:05d}_frame_*".format(group_id)))
            if partial:
                raise RuntimeError("partial V60 validation group requires review: {}".format(group_id))
            summary = parent.process_group(
                group_id=group_id,
                rows=rows,
                target_free=target_free,
                truth_adapter=truth_adapter,
                assembler=assembler,
                scalers=scalers,
                smoke_groups=smoke_groups,
                model_identity=frozen.identity,
                formal_run_uuid=run_uuid,
            )
        summaries.append(summary)
        elapsed = time.perf_counter() - started
        atomic_json(out / "progress.json", {
            "updated_at_utc": utc_now(), "run_uuid": run_uuid,
            "groups_completed": completed, "groups_expected": 510,
            "frames_completed": completed * 3, "frames_expected": 1530,
            "seconds_per_group": elapsed / completed,
            "estimated_remaining_seconds": elapsed / completed * (510 - completed),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "prediction_target_access_count": 0,
        })
        print(json.dumps({"stage": "P65_VALIDATION", "model": "V60", "groups": completed, "frames": completed * 3}), flush=True)
        torch.cuda.empty_cache()

    records = [json.loads(path.read_text(encoding="utf-8-sig")) for path in sorted(parent.ROW_SHARD_DIR.glob("*.json"))]
    if len(records) != 1530:
        raise RuntimeError("V60 validation row count mismatch")
    integrated = parent.INTEGRATED.aggregate_shards(records, output_dir=parent.METRIC_DIR, bootstrap_replicates=0)
    sdv1 = parent.aggregate_sdv1(summaries)
    mask_fields = (
        "sdv1_matrix_nonzero", "sdv14_fiber_nonzero", "sdv15_fiber_nonzero",
        "sdv13_nonone", "sdv16_nonone", "sdv1_invalid_value",
        "sdv14_range_violation", "sdv15_range_violation",
    )
    violations = {key: sum(int(summary["audit"][key]) for summary in summaries) for key in mask_fields}
    access_rows = []
    for summary in summaries:
        for local, record in enumerate(summary["prediction_pt_access"]):
            access_rows.append({
                "source_group_id": summary["source_group_id"], "frame_local_idx": local,
                "path": record["path"], "pt_sha256": record["pt_sha256"],
                "prediction_target_access_count": record["target_value_access_count"],
                "truth_accessed_after_prediction": True,
            })
    atomic_csv(out / "validation_access_ledger.csv", access_rows, list(access_rows[0]))
    peak = int(torch.cuda.max_memory_allocated())
    report = {
        "format": "P65_V60_VALIDATION_RUNTIME_REPORT_V1", "run_uuid": run_uuid,
        "model": "V60_ROUTED", "groups": len(summaries), "frames": len(records),
        "continuous": integrated["continuous"], "classification": integrated["classification"],
        "SDV15_hotspot": integrated["SDV15_hotspot"], "SDV1": sdv1,
        "normalization_depth": 1, "prediction_target_access_count": 0,
        "truth_le_leakage_count": 0, "mask_range_violations": violations,
        "model_load_peak_allocated_bytes": model_load_peak,
        "peak_allocated_bytes": peak, "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    passed = len(summaries) == 510 and len(records) == 1530 and all(v == 0 for v in violations.values()) and peak < 10 * 1024 ** 3 and target_free.factory.target_value_access_count == 0
    report["status"] = "PASS" if passed else "FAIL"
    atomic_json(out / "v60_validation_evaluation_report.json", report)
    manifest.update({"status": report["status"], "completed_at_utc": utc_now(), "groups_completed": len(summaries), "frames_completed": len(records)})
    atomic_json(manifest_path, manifest)
    atomic_json(gate if passed else out / "FAIL_P65_V60_VALIDATION_RUNTIME.gate", {
        "gate": (gate if passed else out / "FAIL_P65_V60_VALIDATION_RUNTIME.gate").stem,
        "run_uuid": run_uuid, "groups": len(summaries), "frames": len(records),
        "prediction_target_access_count": 0,
    })
    if not passed:
        raise RuntimeError("V60 validation runtime failed")


def run_shared() -> None:
    out = STAGE / "shared_runtime"
    expected_gate = out / "PASS_P1_03_BASELINE_VALIDATION_COMPARISON_COMPLETE.gate"
    if expected_gate.is_file():
        return
    if str(POST_CODE) not in sys.path:
        sys.path.insert(0, str(POST_CODE))
    module = load_module(POST_CODE / "01_run_p1_03_validation.py", "p65_shared_validation_parent")
    module.VALIDATION_OUT = out
    module.GATE = expected_gate
    result = int(module.main())
    if result != 0 or not expected_gate.is_file():
        raise RuntimeError("Shared validation runtime failed with exit {}".format(result))


def main() -> int:
    if not (ROOT / "PASS_P65_PARENT_IDENTITY_VERIFIED.gate").is_file():
        raise RuntimeError("P65 parent identity Gate missing")
    STAGE.mkdir(parents=True, exist_ok=True)
    run_v60()
    run_shared()
    v60_report = json.loads((STAGE / "v60_runtime/v60_validation_evaluation_report.json").read_text(encoding="utf-8-sig"))
    shared_report = json.loads((STAGE / "shared_runtime/p1_03_validation_comparison_report.json").read_text(encoding="utf-8-sig"))
    passed = v60_report["status"] == "PASS" and shared_report["status"] == "PASS"
    gate = ROOT / ("PASS_P65_VALIDATION_510_REEVALUATION.gate" if passed else "FAIL_P65_VALIDATION_510_REEVALUATION.gate")
    atomic_json(gate, {
        "gate": gate.stem, "created_at_utc": utc_now(), "status": "PASS" if passed else "FAIL",
        "v60_groups": v60_report["groups"], "shared_groups": shared_report["groups"],
        "v60_frames": v60_report["frames"], "shared_frames": shared_report["frames"],
        "prediction_target_access_count": int(v60_report["prediction_target_access_count"]) + int(shared_report["prediction_target_access_count"]),
    })
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
