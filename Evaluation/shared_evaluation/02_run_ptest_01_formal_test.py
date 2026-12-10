from __future__ import annotations

import json
import shutil
import time
import uuid

import torch

from post_training_common import *


GATE = TEST_OUT / "PASS_PTEST_01_BASELINE_FINAL_TEST_COMPLETE.gate"
PAIR_GATE = TEST_OUT / "PASS_V60_BASELINE_FINAL_TEST_PAIRED_COMPARISON.gate"


def main() -> int:
    if GATE.is_file() and PAIR_GATE.is_file():
        return 0
    if not (VALIDATION_OUT / "PASS_P1_03_BASELINE_VALIDATION_COMPARISON_COMPLETE.gate").is_file():
        raise RuntimeError("P1-03 PASS is required before formal-test access")
    if not (PTEST / "PASS_V60_FINAL_TEST_510_COMPLETE.gate").is_file():
        raise RuntimeError("frozen V60 formal-test evidence is missing")
    for directory in (
        TEST_OUT / "row_shards", TEST_OUT / "group_sufficient_statistics",
        TEST_OUT / "smoke_samples", TEST_OUT / "integrated_metrics",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    manifest_path = TEST_OUT / "ptest_01_run_manifest.json"
    if manifest_path.is_file():
        run_manifest = read_json(manifest_path); run_uuid = str(run_manifest["run_uuid"])
    else:
        run_uuid = str(uuid.uuid4())
        run_manifest = {
            "format": "PTEST_01_BASELINE_FORMAL_TEST_RUN_V1", "run_uuid": run_uuid,
            "started_at_utc": utc_now(), "checkpoint": identity(CHECKPOINT),
            "frozen_v60_test_gate": identity(PTEST / "PASS_V60_FINAL_TEST_510_COMPLETE.gate"),
            "groups_expected": 510, "frames_expected": 1530,
            "bootstrap": {"unit": "source_group_id", "replicates": 2000, "seed": SEED},
            "prediction_construction_target_access_count": 0, "ncs_access_count": 0,
        }
        atomic_json(manifest_path, run_manifest, replace=False)

    parent = load_module(PTEST / "code/01_run_v60_final_test.py", "ptest_01_parent_evaluator", "PTEST01_BASELINE_RUNTIME")
    parent.OUT_DIR = TEST_OUT
    parent.ROW_SHARD_DIR = TEST_OUT / "row_shards"
    parent.GROUP_SHARD_DIR = TEST_OUT / "group_sufficient_statistics"
    parent.SMOKE_DIR = TEST_OUT / "smoke_samples"
    parent.METRIC_DIR = TEST_OUT / "integrated_metrics"
    parent.atomic_json = atomic_json
    parent.atomic_csv = atomic_csv
    parent.atomic_text = atomic_text
    parent.atomic_npz = atomic_npz
    groups = parent.load_validation_groups()
    if len(groups) != 510 or sum(len(rows) for rows in groups.values()) != 1530:
        raise RuntimeError("formal-test frozen manifest cardinality drift")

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
                raise RuntimeError("formal-test resume group run UUID drift")
        else:
            partial = list(parent.ROW_SHARD_DIR.glob("group_{:05d}_frame_*".format(group_id)))
            if partial:
                raise RuntimeError("partial formal-test group shard requires review: {}".format(group_id))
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
        atomic_json(TEST_OUT / "formal_test_progress.json", {
            "run_uuid": run_uuid, "updated_at_utc": utc_now(),
            "groups_completed": completed, "groups_expected": 510,
            "frames_completed": completed * 3, "frames_expected": 1530,
            "estimated_remaining_seconds": elapsed / completed * (510 - completed),
            "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "formal_test_pt_open_count": completed * 3, "ncs_access_count": 0,
        })
        print(json.dumps({"stage": "PTEST-01", "groups": completed, "frames": completed * 3}), flush=True)
        torch.cuda.empty_cache()

    records = read_row_records(parent.ROW_SHARD_DIR)
    integrated = parent.INTEGRATED.aggregate_shards(records, output_dir=parent.METRIC_DIR, bootstrap_replicates=2000)
    sdv1 = parent.aggregate_sdv1(summaries)
    atomic_json(TEST_OUT / "baseline_final_test_aggregate_metrics.json", {
        "format": "PTEST_01_BASELINE_FINAL_TEST_AGGREGATE_V1", "run_uuid": run_uuid,
        "groups": 510, "frames": 1530, "continuous": integrated["continuous"],
        "classification": integrated["classification"], "SDV15_hotspot": integrated["SDV15_hotspot"],
        "SDV1": sdv1, "normalization_depth": 1,
    })
    shutil.copy2(str(parent.METRIC_DIR / "integrated_component_metrics.csv"), str(TEST_OUT / "baseline_final_test_component_metrics.csv"))
    atomic_csv(TEST_OUT / "baseline_final_test_sdv1_per_group.csv", sdv1["per_group"])
    baseline_task = task_metrics_from_records(
        records, parent.INTEGRATED,
        parent.METRIC_DIR / "integrated_per_group_metrics.csv",
        parent.METRIC_DIR / "integrated_sdv15_hotspot_per_group.csv",
        sdv1["per_group"],
    )
    v60_records = read_row_records(PTEST / "results/row_shards")
    v60_sdv = []
    for row in read_csv(PTEST / "v60_final_test_per_group_sufficient_statistics.csv"):
        value = {"source_group_id": row["source_group_id"]}
        value.update({key[len("SDV1_"):]: item for key, item in row.items() if key.startswith("SDV1_")})
        v60_sdv.append(value)
    v60_task = task_metrics_from_records(
        v60_records, parent.INTEGRATED,
        PTEST / "results/integrated_metrics/integrated_per_group_metrics.csv",
        PTEST / "results/integrated_metrics/integrated_sdv15_hotspot_per_group.csv",
        v60_sdv,
    )
    atomic_csv(TEST_OUT / "baseline_final_test_per_group_sufficient_statistics.csv", baseline_task)
    paired = paired_bootstrap_rows(v60_task, baseline_task, "source_group_id", scope="FORMAL_TEST_510")
    atomic_csv(TEST_OUT / "v60_baseline_final_test_paired_comparison.csv", paired)
    atomic_json(TEST_OUT / "v60_baseline_final_test_paired_bootstrap.json", {
        "format": "PTEST_01_PAIRED_SOURCE_GROUP_BOOTSTRAP_V1", "unit": "source_group_id",
        "replicates": 2000, "seed": SEED, "confidence": 0.95, "metrics": paired,
    })
    atomic_csv(TEST_OUT / "v60_baseline_final_test_paired_bootstrap.csv", paired)

    validation_paired = {row["metric"]: row for row in read_csv(VALIDATION_OUT / "v60_baseline_validation_paired_comparison.csv")}
    test_paired = {row["metric"]: row for row in paired}
    consistency = []
    for metric in sorted(set(validation_paired) & set(test_paired)):
        val = numeric(validation_paired[metric].get("v60_advantage_point"))
        test = numeric(test_paired[metric].get("v60_advantage_point"))
        if val is None or test is None:
            continue
        consistency.append({
            "metric": metric, "validation_v60_advantage": val, "test_v60_advantage": test,
            "same_sign": (val == 0.0 and test == 0.0) or (val * test > 0.0),
            "validation_status": validation_paired[metric].get("status"),
            "test_status": test_paired[metric].get("status"),
        })
    atomic_json(TEST_OUT / "validation_test_routing_consistency.json", {
        "format": "PTEST_01_VALIDATION_TEST_ROUTING_CONSISTENCY_V1", "metrics": consistency,
        "single_seed_fixed_budget_parameter_matched": True,
    })

    violations = {key: int(sum(int(summary["audit"][key]) for summary in summaries)) for key in (
        "sdv1_matrix_nonzero", "sdv14_fiber_nonzero", "sdv15_fiber_nonzero",
        "sdv13_nonone", "sdv16_nonone", "sdv1_invalid_value",
        "sdv14_range_violation", "sdv15_range_violation",
    )}
    target_access = int(sum(int(summary["prediction_target_value_access_count"]) for summary in summaries))
    peak = int(torch.cuda.max_memory_allocated())
    runtime = {
        "elapsed_seconds": time.perf_counter() - started, "model_load_peak_allocated_bytes": model_load_peak,
        "peak_allocated_bytes": peak, "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "peak_allocated_gib": peak / float(1024 ** 3), "batch_size": 1,
        "shared_trunk_forward_count": 1530, "autocast_enabled": False, "dtype": "float32",
    }
    atomic_json(TEST_OUT / "baseline_final_test_runtime_memory.json", runtime)
    passed = len(summaries) == 510 and len(records) == 1530 and all(value == 0 for value in violations.values()) and target_access == 0 and runtime["peak_allocated_gib"] < 10.0
    report = {
        "format": "PTEST_01_BASELINE_FINAL_TEST_COMPARISON_REPORT_V1", "run_uuid": run_uuid,
        "status": "PASS" if passed else "FAIL", "groups": 510, "frames": 1530,
        "checkpoint": identity(CHECKPOINT), "mask_range_violations": violations,
        "prediction_target_access_count": target_access, "formal_test_pt_open_count": 1530,
        "ncs_access_count": 0, "runtime_memory": runtime, "paired_metrics": len(paired),
        "v60_reinference_count": 0, "comparison_scope": "single-seed fixed-budget parameter-matched",
    }
    atomic_json(TEST_OUT / "final_test_model_comparison_report.json", report)
    atomic_text(TEST_OUT / "final_test_model_comparison_report.md", "# Baseline formal-test paired comparison\n\nStatus: **{}**\n\n- 510 source groups / 1530 frames\n- Paired bootstrap: 2000, seed 20260727\n- V60 was not rerun.\n".format(report["status"]))
    run_manifest.update({"status": report["status"], "completed_at_utc": utc_now(), "groups_completed": 510, "frames_completed": 1530, "formal_test_pt_open_count": 1530})
    atomic_json(manifest_path, run_manifest)
    if passed:
        payload = {"run_uuid": run_uuid, "created_at_utc": utc_now(), "groups": 510, "frames": 1530, "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256, "report_sha256": sha256_file(TEST_OUT / "final_test_model_comparison_report.json")}
        atomic_json(GATE, {"gate": GATE.stem, **payload})
        atomic_json(PAIR_GATE, {"gate": PAIR_GATE.stem, **payload})
    else:
        atomic_json(TEST_OUT / "FAIL_PTEST_01_BASELINE_FINAL_TEST_COMPARISON.gate", {"run_uuid": run_uuid, "created_at_utc": utc_now(), "report_sha256": sha256_file(TEST_OUT / "final_test_model_comparison_report.json")})
    output_manifest(TEST_OUT)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
