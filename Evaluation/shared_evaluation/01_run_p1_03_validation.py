from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from post_training_common import *


GATE = VALIDATION_OUT / "PASS_P1_03_BASELINE_VALIDATION_COMPARISON_COMPLETE.gate"


def main() -> int:
    if GATE.is_file():
        return 0
    ready = SUPERVISOR / "POST_TRAINING_PIPELINE_READY.gate"
    training_gate = TRAIN / "PASS_P1_02N_INTERLEAVED_BASELINE_TRAINING_COMPLETE.gate"
    if not ready.is_file() or not training_gate.is_file():
        raise RuntimeError("post-training READY and training PASS gates are required")
    for directory in (
        VALIDATION_OUT / "row_shards", VALIDATION_OUT / "group_sufficient_statistics",
        VALIDATION_OUT / "smoke_samples", VALIDATION_OUT / "integrated_metrics",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    manifest_path = VALIDATION_OUT / "p1_03_run_manifest.json"
    if manifest_path.is_file():
        run_manifest = read_json(manifest_path); run_uuid = str(run_manifest["run_uuid"])
    else:
        run_uuid = str(uuid.uuid4())
        run_manifest = {
            "format": "P1_03_BASELINE_VALIDATION_RUN_V1", "run_uuid": run_uuid,
            "started_at_utc": utc_now(), "checkpoint": identity(CHECKPOINT),
            "groups_expected": 510, "frames_expected": 1530,
            "bootstrap": {"unit": "source_group_id", "replicates": 2000, "seed": SEED},
            "v60_final_test_access_count": 0, "ncs_access_count": 0,
            "prediction_construction_target_access_count": 0,
        }
        atomic_json(manifest_path, run_manifest, replace=False)

    parent = load_module(P0 / "02_run_final21_full_validation.py", "p1_03_parent_validation")
    parent.OUT_DIR = VALIDATION_OUT
    parent.ROW_SHARD_DIR = VALIDATION_OUT / "row_shards"
    parent.GROUP_SHARD_DIR = VALIDATION_OUT / "group_sufficient_statistics"
    parent.SMOKE_DIR = VALIDATION_OUT / "smoke_samples"
    parent.METRIC_DIR = VALIDATION_OUT / "integrated_metrics"
    # Preserve the frozen evaluator and shard schema while rebinding only its
    # output primitive to this versioned baseline stage directory.
    parent.atomic_json = atomic_json
    parent.atomic_csv = atomic_csv
    parent.atomic_text = atomic_text
    parent.atomic_npz = atomic_npz
    groups = parent.load_validation_groups()
    if len(groups) != 510 or sum(len(rows) for rows in groups.values()) != 1530:
        raise RuntimeError("validation split cardinality drift")

    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    loaded = load_baseline_final21("cuda:0")
    truth_adapter = Final21Adapter(require_pt_metadata=True)
    model_load_peak = int(torch.cuda.max_memory_allocated())
    started = time.perf_counter()
    summaries = []
    smoke_groups = list(sorted(groups))[:3]
    for completed, (group_id, rows) in enumerate(groups.items(), start=1):
        group_path = parent.GROUP_SHARD_DIR / "group_{:05d}.json".format(group_id)
        if group_path.is_file():
            summary = read_json(group_path)
            if str(summary.get("formal_cuda_run_uuid")) != run_uuid:
                raise RuntimeError("validation resume group run UUID drift")
        else:
            partial = list(parent.ROW_SHARD_DIR.glob("group_{:05d}_frame_*".format(group_id)))
            if partial:
                raise RuntimeError("partial validation group shard requires review: {}".format(group_id))
            summary = parent.process_group(
                group_id=group_id, rows=rows, target_free=loaded.adapter,
                truth_adapter=truth_adapter, assembler=loaded.assembler,
                scalers=loaded.frozen.scalers, smoke_groups=smoke_groups,
                model_identity=loaded.frozen.identity, formal_run_uuid=run_uuid,
            )
            summary["baseline_execution"] = {
                "shared_trunk_forward_count": 3,
                "semantic_head_emissions": {"ULE": 3, "S6": 3, "C2": 3},
                "separate_specialized_trunk_calls": 0,
            }
            atomic_json(group_path, summary)
        summaries.append(summary)
        elapsed = time.perf_counter() - started
        atomic_json(VALIDATION_OUT / "validation_progress.json", {
            "run_uuid": run_uuid, "updated_at_utc": utc_now(),
            "groups_completed": completed, "groups_expected": 510,
            "frames_completed": completed * 3, "frames_expected": 1530,
            "estimated_remaining_seconds": elapsed / completed * (510 - completed),
            "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "test_access_count": 0, "ncs_access_count": 0,
        })
        print(json.dumps({"stage": "P1-03", "groups": completed, "frames": completed * 3}), flush=True)
        torch.cuda.empty_cache()

    records = read_row_records(parent.ROW_SHARD_DIR)
    if len(records) != 1530:
        raise RuntimeError("validation row-shard count mismatch")
    integrated = parent.INTEGRATED.aggregate_shards(records, output_dir=parent.METRIC_DIR, bootstrap_replicates=2000)
    sdv1 = parent.aggregate_sdv1(summaries)
    atomic_json(VALIDATION_OUT / "baseline_validation_aggregate_metrics.json", {
        "format": "P1_03_BASELINE_VALIDATION_AGGREGATE_V1", "run_uuid": run_uuid,
        "groups": 510, "frames": 1530, "continuous": integrated["continuous"],
        "classification": integrated["classification"], "SDV15_hotspot": integrated["SDV15_hotspot"],
        "SDV1": sdv1, "normalization_depth": 1,
    })
    shutil.copy2(str(parent.METRIC_DIR / "integrated_component_metrics.csv"), str(VALIDATION_OUT / "baseline_validation_component_metrics.csv"))
    atomic_csv(VALIDATION_OUT / "baseline_validation_sdv1_per_group.csv", sdv1["per_group"])

    baseline_task = task_metrics_from_records(
        records, parent.INTEGRATED,
        parent.METRIC_DIR / "integrated_per_group_metrics.csv",
        parent.METRIC_DIR / "integrated_sdv15_hotspot_per_group.csv",
        sdv1["per_group"],
    )
    v60_records = read_row_records(P0 / "row_shards")
    v60_task = task_metrics_from_records(
        v60_records, parent.INTEGRATED,
        P0 / "integrated_metrics_recomputed/integrated_per_group_metrics.csv",
        P0 / "integrated_metrics_recomputed/integrated_sdv15_hotspot_per_group.csv",
        read_csv(P0 / "final21_sdv1_per_group_metrics.csv"),
    )
    atomic_csv(VALIDATION_OUT / "baseline_validation_per_group_sufficient_statistics.csv", baseline_task)
    paired = paired_bootstrap_rows(v60_task, baseline_task, "source_group_id", scope="VALIDATION_510")
    atomic_csv(VALIDATION_OUT / "v60_baseline_validation_paired_comparison.csv", paired)
    atomic_json(VALIDATION_OUT / "v60_baseline_validation_paired_bootstrap.json", {
        "format": "P1_03_PAIRED_SOURCE_GROUP_BOOTSTRAP_V1", "unit": "source_group_id",
        "replicates": 2000, "seed": SEED, "confidence": 0.95, "metrics": paired,
    })
    atomic_csv(VALIDATION_OUT / "v60_baseline_validation_paired_bootstrap.csv", paired)

    violations = {key: int(sum(int(summary["audit"][key]) for summary in summaries)) for key in (
        "sdv1_matrix_nonzero", "sdv14_fiber_nonzero", "sdv15_fiber_nonzero",
        "sdv13_nonone", "sdv16_nonone", "sdv1_invalid_value",
        "sdv14_range_violation", "sdv15_range_violation",
    )}
    prediction_target_access = int(sum(int(summary["prediction_target_value_access_count"]) for summary in summaries))
    peak_allocated = int(torch.cuda.max_memory_allocated())
    runtime = {
        "elapsed_seconds": time.perf_counter() - started, "model_load_peak_allocated_bytes": model_load_peak,
        "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "peak_allocated_gib": peak_allocated / float(1024 ** 3), "batch_size": 1,
        "shared_trunk_forward_count": 1530, "autocast_enabled": False, "dtype": "float32",
    }
    atomic_json(VALIDATION_OUT / "baseline_validation_runtime_memory.json", runtime)
    passed = (
        len(summaries) == 510 and len(records) == 1530 and all(value == 0 for value in violations.values())
        and prediction_target_access == 0 and runtime["peak_allocated_gib"] < 10.0
        and all(int(summary["audit"]["nodes_per_frame"]) > 0 for summary in summaries)
    )
    report = {
        "format": "P1_03_BASELINE_VALIDATION_COMPARISON_REPORT_V1", "run_uuid": run_uuid,
        "status": "PASS" if passed else "FAIL", "groups": 510, "frames": 1530,
        "checkpoint": identity(CHECKPOINT), "schema": list(CHANNEL_NAMES),
        "mask_range_violations": violations, "prediction_target_access_count": prediction_target_access,
        "v60_final_test_access_count": 0, "ncs_access_count": 0, "runtime_memory": runtime,
        "paired_metrics": len(paired), "comparison_scope": "single-seed fixed-budget parameter-matched",
    }
    atomic_json(VALIDATION_OUT / "p1_03_validation_comparison_report.json", report)
    run_manifest.update({"status": report["status"], "completed_at_utc": utc_now(), "groups_completed": 510, "frames_completed": 1530})
    atomic_json(manifest_path, run_manifest)
    gate = GATE if passed else VALIDATION_OUT / "FAIL_P1_03_BASELINE_VALIDATION_COMPARISON.gate"
    atomic_json(gate, {
        "gate": gate.stem, "run_uuid": run_uuid, "created_at_utc": utc_now(),
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "report_sha256": sha256_file(VALIDATION_OUT / "p1_03_validation_comparison_report.json"),
        "groups": 510, "frames": 1530, "prediction_target_access_count": 0,
        "v60_final_test_access_count": 0, "ncs_access_count": 0,
    })
    output_manifest(VALIDATION_OUT)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
