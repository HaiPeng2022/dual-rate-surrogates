from __future__ import annotations

import json
import shutil
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from post_training_common import *


GATE = NCS_OUT / "PASS_PNCS_03_BASELINE_NCS360_COMPLETE.gate"
PAIR_GATE = NCS_OUT / "PASS_V60_BASELINE_NCS360_PAIRED_COMPARISON.gate"
NCS_CODE = PNCS00 / "code"
INDEX = Path(r"H:\processed_generalization_360_pt\conversion_index.csv")


def summaries_at(root: Path):
    return [read_json(path) for path in sorted((root / "results/group_sufficient_statistics").glob("*.json"))]


def records_from_summaries(summaries):
    records = []
    for summary in summaries:
        for value in summary["row_metadata_paths"]:
            path = Path(value)
            record = dict(read_json(path))
            shard = Path(record["npz_path"])
            if not shard.is_file() or sha256_file(shard) != str(record["npz_sha256"]).upper():
                raise RuntimeError("frozen NCS row-shard identity drift: {}".format(path))
            # PNCS-00 predates the later metadata field but its frozen NPZ
            # shards contain the same named arrays.  Complete shape metadata
            # in memory using the compatibility path already frozen in
            # NCSStreamingRunner.records_from_summaries; never rewrite the
            # historical JSON or NPZ evidence.
            if not record.get("array_shapes"):
                with np.load(str(shard), allow_pickle=False) as arrays:
                    record["array_shapes"] = {
                        name: list(np.asarray(arrays[name]).shape)
                        for name in arrays.files
                    }
            records.append(record)
    return records


def attach_metadata(rows, index_by_number):
    result = []
    for source in rows:
        row = dict(source)
        meta = index_by_number[str(row["source_group_id"])]
        group_id = meta["group_id"]
        row.update({
            "group_id": group_id,
            "group_index": meta["group_index"],
            "governance_split": meta["calibration_or_final"],
            "benchmark_class": meta["benchmark_class"],
            "sub_class": meta["sub_class"],
            "geometry_id": meta["geometry_id"],
            "physical_case_id": group_id.rsplit("-", 1)[0] if meta["benchmark_class"] == "CROSS_MESH" else "",
            "mesh_level": meta["mesh_level"],
            "condition_id": meta["condition_id"],
            "load_stratum": ncs_common.load_stratum(float(meta["load_completion_ratio"])),
            "benchmark_qualification": meta["benchmark_qualification"],
        })
        result.append(row)
    return result


def paired_scope(v60, baseline, *, key, scope):
    return paired_bootstrap_rows(v60, baseline, key, scope=scope, replicates=2000, seed=SEED)


def select(rows, **conditions):
    return [row for row in rows if all(str(row.get(key)) == str(value) for key, value in conditions.items())]


def main() -> int:
    if GATE.is_file() and PAIR_GATE.is_file():
        return 0
    for required in (
        TEST_OUT / "PASS_PTEST_01_BASELINE_FINAL_TEST_COMPLETE.gate",
        TEST_OUT / "PASS_V60_BASELINE_FINAL_TEST_PAIRED_COMPARISON.gate",
        PNCS00 / "FINAL_EVALUATION_READY_V60_NCS.gate",
        PNCS01 / "PASS_V60_NCS_FINAL_LOCKED_ONCE_COMPLETE.gate",
        PNCS02 / "PASS_V60_NCS360_COMPLETE_REPORT.gate",
    ):
        if not required.is_file():
            raise RuntimeError("missing required frozen parent gate: {}".format(required))
    if not INDEX.is_file():
        raise FileNotFoundError(INDEX)
    NCS_OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = NCS_OUT / "pncs_03_run_manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path); run_uuid = str(manifest["run_uuid"])
    else:
        run_uuid = str(uuid.uuid4())
        manifest = {
            "format": "PNCS_03_BASELINE_NCS360_RUN_V1", "run_uuid": run_uuid,
            "started_at_utc": utc_now(), "checkpoint": identity(CHECKPOINT),
            "scientific_partition": {"FIXED_GRAPH": 200, "VARIABLE_VF": 140, "CROSS_MESH": 20},
            "governance_partition_is_not_scientific_partition": True,
            "bootstrap": {"replicates": 2000, "seed": SEED, "confidence": 0.95},
            "prediction_construction_target_access_count": 0,
        }
        atomic_json(manifest_path, manifest, replace=False)

    if str(NCS_CODE) not in sys.path:
        sys.path.insert(0, str(NCS_CODE))
    global ncs_common
    import ncs_common
    ncs_runtime = load_module(NCS_CODE / "ncs_evaluation_runtime.py", "pncs03_baseline_runtime", "PNCS03_BASELINE_RUNTIME")
    integrated = load_module(
        V60 / "07_integrated_validation/run_integrated_learned_branch_validation.py",
        "pncs03_integrated_evaluator", "PNCS03_BASELINE_RUNTIME",
    )
    import validation_output_contract

    all_index_rows = ncs_common.read_conversion_index()
    selected_rows = ncs_common.split_rows(all_index_rows, sorted(ncs_common.ALL_SPLITS))
    grouped = ncs_common.group_rows(selected_rows)
    if len(grouped) != 360 or len(selected_rows) != 1080:
        raise RuntimeError("NCS unified cardinality must be 360 groups / 1080 rows")
    class_counts = Counter(rows[0]["benchmark_class"] for rows in grouped.values())
    if class_counts != Counter({"FIXED_GRAPH": 200, "VARIABLE_VF": 140, "CROSS_MESH": 20}):
        raise RuntimeError("NCS scientific partition drift: {}".format(dict(class_counts)))

    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    loaded = load_baseline_final21("cuda:0")
    model_load_peak = int(torch.cuda.max_memory_allocated())
    ncs_runtime.load_bundle_and_contracts = lambda device="cuda:0": (
        loaded, integrated, validation_output_contract, SimpleNamespace()
    )
    runner = ncs_runtime.NCSStreamingRunner(
        out_root=NCS_OUT, allowed_splits=sorted(ncs_common.ALL_SPLITS), run_uuid=run_uuid,
    )
    started = time.perf_counter()
    summaries = []
    ordered_groups = sorted(grouped.items(), key=lambda item: int(item[1][0]["group_index"]))
    for completed, (group_id, rows) in enumerate(ordered_groups, start=1):
        summary = runner.process_group(group_id, rows)
        summaries.append(summary)
        elapsed = time.perf_counter() - started
        atomic_json(NCS_OUT / "ncs360_progress.json", {
            "run_uuid": run_uuid, "updated_at_utc": utc_now(),
            "groups_completed": completed, "groups_expected": 360,
            "frames_completed": completed * 3, "frames_expected": 1080,
            "estimated_remaining_seconds": elapsed / completed * (360 - completed),
            "prediction_target_access_count": int(runner.adapter.target_value_access_count),
            "target_rows_accessed_after_prediction": int(runner.target_reads_after_prediction),
            "peak_gpu_allocated_bytes": int(runner.peak_allocated),
            "peak_gpu_reserved_bytes": int(runner.peak_reserved),
        })
        print(json.dumps({"stage": "PNCS-03", "groups": completed, "frames": completed * 3}), flush=True)

    records = runner.records_from_summaries(summaries)
    if len(records) != 1080:
        raise RuntimeError("baseline NCS row-shard count mismatch")
    all_metrics = runner.aggregate(records, NCS_OUT / "results/integrated_metrics", 0)
    sdv1_all = ncs_runtime.combine_sdv1(summaries)
    atomic_json(NCS_OUT / "baseline_ncs360_aggregate_metrics.json", {
        "format": "PNCS_03_BASELINE_NCS360_AGGREGATE_V1", "run_uuid": run_uuid,
        "groups": 360, "frames": 1080, "continuous": all_metrics["continuous"],
        "classification": all_metrics["classification"], "SDV15_hotspot": all_metrics["SDV15_hotspot"],
        "SDV1": sdv1_all, "normalization_depth": 1,
    })

    # Frozen evaluator summaries for the three scientific categories and load strata.
    subset_reports = {}
    for label, expected in (("FIXED_GRAPH", 200), ("VARIABLE_VF", 140), ("CROSS_MESH", 20)):
        subset = [record for record in records if record["row_identity"]["benchmark_class"] == label]
        if len(subset) != expected * 3:
            raise RuntimeError("{} record cardinality drift".format(label))
        out = NCS_OUT / "results" / label.lower()
        subset_reports[label] = runner.aggregate(subset, out, 0)
    load_reports = {}
    for label in ("L0", "L1", "L2", "L3", "L4"):
        subset = [record for record in records if record["row_identity"]["load_stratum"] == label]
        if subset:
            load_reports[label] = runner.aggregate(subset, NCS_OUT / "results/load_completion" / label, 0)

    sdv1_rows = [{"source_group_id": str(row["group_index"]), **row["sdv1_pooled"]} for row in summaries]
    baseline_task = task_metrics_from_records(
        records, integrated,
        NCS_OUT / "results/integrated_metrics/integrated_per_group_metrics.csv",
        NCS_OUT / "results/integrated_metrics/integrated_sdv15_hotspot_per_group.csv",
        sdv1_rows,
    )

    # V60 is never rerun: read its frozen compact sufficient-statistics only.
    v60_summaries = summaries_at(PNCS00) + summaries_at(PNCS01)
    if len(v60_summaries) != 360:
        raise RuntimeError("frozen V60 NCS evidence must contain 360 groups")
    v60_records = records_from_summaries(v60_summaries)
    v60_cont = read_csv(PNCS00 / "results/integrated_metrics/integrated_per_group_metrics.csv") + read_csv(PNCS01 / "results/aggregate_all_locked/integrated_per_group_metrics.csv")
    v60_hot = read_csv(PNCS00 / "results/integrated_metrics/integrated_sdv15_hotspot_per_group.csv") + read_csv(PNCS01 / "results/aggregate_all_locked/integrated_sdv15_hotspot_per_group.csv")
    atomic_csv(NCS_OUT / "v60_frozen_reference_per_group_metrics.csv", v60_cont)
    atomic_csv(NCS_OUT / "v60_frozen_reference_hotspot_per_group.csv", v60_hot)
    v60_sdv = [{"source_group_id": str(row["group_index"]), **row["sdv1_pooled"]} for row in v60_summaries]
    v60_task = task_metrics_from_records(
        v60_records, integrated,
        NCS_OUT / "v60_frozen_reference_per_group_metrics.csv",
        NCS_OUT / "v60_frozen_reference_hotspot_per_group.csv",
        v60_sdv,
    )

    index_by_number = {}
    for row in all_index_rows:
        index_by_number.setdefault(str(row["group_index"]), row)
    baseline_task = attach_metadata(baseline_task, index_by_number)
    v60_task = attach_metadata(v60_task, index_by_number)
    atomic_csv(NCS_OUT / "baseline_ncs360_per_group_sufficient_statistics.csv", baseline_task)

    paired = []
    paired += paired_scope(v60_task, baseline_task, key="source_group_id", scope="NCS_ALL_360")
    fixed_v, fixed_b = select(v60_task, benchmark_class="FIXED_GRAPH"), select(baseline_task, benchmark_class="FIXED_GRAPH")
    paired += paired_scope(fixed_v, fixed_b, key="source_group_id", scope="NCS_FIXED_200")
    for sub_class in sorted({row["sub_class"] for row in fixed_b}):
        paired += paired_scope(select(fixed_v, sub_class=sub_class), select(fixed_b, sub_class=sub_class), key="source_group_id", scope="NCS_FIXED_{}".format(sub_class))
    variable_v, variable_b = select(v60_task, benchmark_class="VARIABLE_VF"), select(baseline_task, benchmark_class="VARIABLE_VF")
    paired += paired_scope(
        aggregate_rows_by_unit(variable_v, "source_group_id", "geometry_id"),
        aggregate_rows_by_unit(variable_b, "source_group_id", "geometry_id"),
        key="geometry_id", scope="NCS_VARIABLE_VF_140_GEOMETRY_MACRO",
    )
    cross_v, cross_b = select(v60_task, benchmark_class="CROSS_MESH"), select(baseline_task, benchmark_class="CROSS_MESH")
    cross_v_units = aggregate_rows_by_unit(cross_v, "source_group_id", "physical_case_id")
    cross_b_units = aggregate_rows_by_unit(cross_b, "source_group_id", "physical_case_id")
    cross_paired = paired_scope(cross_v_units, cross_b_units, key="physical_case_id", scope="NCS_CROSS_MESH_20_CASE_PAIRED")
    # No canonical reference-positive SDV1 events exist in cross-mesh evidence.
    cross_paired = [row for row in cross_paired if not str(row["metric"]).startswith("SDV1_")]
    for metric in ("SDV1_precision", "SDV1_recall", "SDV1_f1", "SDV1_iou"):
        cross_paired.append({
            "scope": "NCS_CROSS_MESH_20_CASE_PAIRED", "metric": metric,
            "unit": "physical_case_id", "unit_count": 10, "status": "NA_NO_REFERENCE_POSITIVE_EVENT",
            "reason": "cross-mesh reference contains no canonical SDV1 positive event",
            "bootstrap_replicates": 0, "bootstrap_seed": SEED,
        })
    paired += cross_paired
    for label in ("L0", "L1", "L2", "L3", "L4"):
        left, right = select(v60_task, load_stratum=label), select(baseline_task, load_stratum=label)
        if left:
            paired += paired_scope(left, right, key="source_group_id", scope="NCS_LOAD_{}".format(label))

    atomic_csv(NCS_OUT / "v60_baseline_ncs_paired_comparison.csv", paired)
    atomic_csv(NCS_OUT / "v60_baseline_ncs_paired_bootstrap.csv", paired)
    atomic_json(NCS_OUT / "v60_baseline_ncs_paired_bootstrap.json", {
        "format": "PNCS_03_UNIFIED_360_PAIRED_BOOTSTRAP_V1", "replicates": 2000,
        "seed": SEED, "confidence": 0.95,
        "statistical_units": {"fixed": "source_group_id", "variable_vf": "geometry_id", "cross_mesh": "physical_case_id"},
        "metrics": paired,
    })
    atomic_csv(NCS_OUT / "baseline_ncs_fixed_metrics.csv", [row for row in paired if str(row["scope"]).startswith("NCS_FIXED")])
    atomic_json(NCS_OUT / "baseline_ncs_fixed_metrics.json", {"groups": 200, "paired_metrics": [row for row in paired if str(row["scope"]).startswith("NCS_FIXED")]})
    atomic_csv(NCS_OUT / "baseline_ncs_variable_vf_metrics.csv", [row for row in paired if str(row["scope"]).startswith("NCS_VARIABLE")])
    atomic_json(NCS_OUT / "baseline_ncs_variable_vf_metrics.json", {"groups": 140, "unit": "geometry_id", "paired_metrics": [row for row in paired if str(row["scope"]).startswith("NCS_VARIABLE")]})
    atomic_csv(NCS_OUT / "baseline_ncs_crossmesh_metrics.csv", cross_paired)
    atomic_json(NCS_OUT / "baseline_ncs_crossmesh_metrics.json", {"groups": 20, "physical_cases": 10, "SDV1_positive_event_metrics": "NA_NO_REFERENCE_POSITIVE_EVENT", "paired_metrics": cross_paired})
    atomic_csv(NCS_OUT / "baseline_ncs_load_completion_metrics.csv", [row for row in paired if str(row["scope"]).startswith("NCS_LOAD_")])
    atomic_json(NCS_OUT / "baseline_ncs_load_completion_metrics.json", {"strata": sorted(load_reports), "paired_metrics": [row for row in paired if str(row["scope"]).startswith("NCS_LOAD_")]})

    violations = Counter()
    for summary in summaries:
        violations.update({key: int(value) for key, value in summary["exact_contract_violations"].items()})
    prediction_target_access = sum(int(row.get("prediction_target_access_count", 0)) for row in summaries)
    split_counts = Counter(row[0]["calibration_or_final"] for row in grouped.values())
    access = {
        "prediction_construction_target_access_count": prediction_target_access,
        "target_rows_accessed_after_prediction": int(runner.target_reads_after_prediction),
        "DEVELOPMENT_QC_group_access_count": int(split_counts["DEVELOPMENT_QC"]),
        "CALIBRATION_group_access_count": int(split_counts["CALIBRATION"]),
        "FINAL_LOCKED_group_access_count": int(split_counts["FINAL_LOCKED"]),
        "FINAL_LOCKED_AUDIT_group_access_count": int(split_counts["FINAL_LOCKED_AUDIT"]),
        "V60_reinference_count": 0,
    }
    atomic_json(NCS_OUT / "baseline_ncs_access_ledger.json", access)
    runtime = {
        "elapsed_seconds": time.perf_counter() - started,
        "model_load_peak_allocated_bytes": model_load_peak,
        "peak_allocated_bytes": int(runner.peak_allocated), "peak_reserved_bytes": int(runner.peak_reserved),
        "peak_allocated_gib": int(runner.peak_allocated) / float(1024 ** 3),
        "batch_size": 1, "dtype": "float32", "shared_trunk_forward_count": 1080,
    }
    atomic_json(NCS_OUT / "baseline_ncs_runtime_memory.json", runtime)
    passed = (
        len(summaries) == 360 and len(records) == 1080 and class_counts == Counter({"FIXED_GRAPH": 200, "VARIABLE_VF": 140, "CROSS_MESH": 20})
        and sum(violations.values()) == 0 and prediction_target_access == 0
        and int(runner.adapter.target_value_access_count) == 0 and runtime["peak_allocated_gib"] < 10.0
        and all(int(row["frames"]) == 3 and int(row["node_count"]) > 0 for row in summaries)
    )
    report = {
        "format": "PNCS_03_BASELINE_NCS360_COMPLETE_REPORT_V1", "run_uuid": run_uuid,
        "status": "PASS" if passed else "FAIL", "groups": 360, "frames": 1080,
        "scientific_partition": dict(class_counts), "governance_partition": dict(split_counts),
        "governance_partition_used_as_scientific_partition": False,
        "checkpoint": identity(CHECKPOINT), "exact_contract_violations": dict(violations),
        "access": access, "runtime_memory": runtime, "paired_metric_rows": len(paired),
        "cross_mesh_sdv1_positive_event_metrics": "NA_NO_REFERENCE_POSITIVE_EVENT",
        "comparison_scope": "single-seed fixed-budget parameter-matched",
    }
    atomic_json(NCS_OUT / "baseline_ncs360_complete_report.json", report)
    atomic_text(NCS_OUT / "baseline_ncs360_complete_report.md", "# Baseline NCS 360 paired comparison\n\nStatus: **{}**\n\n- Scientific partition: fixed 200 + variable-Vf 140 + cross-mesh 20.\n- Paired bootstrap: 2000, seed 20260727.\n- Cross-mesh SDV1 positive-event metrics: NA (no reference-positive event).\n- V60 was not rerun.\n".format(report["status"]))
    manifest.update({"status": report["status"], "completed_at_utc": utc_now(), "groups_completed": 360, "frames_completed": 1080})
    atomic_json(manifest_path, manifest)
    if passed:
        payload = {"run_uuid": run_uuid, "created_at_utc": utc_now(), "groups": 360, "frames": 1080, "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256, "report_sha256": sha256_file(NCS_OUT / "baseline_ncs360_complete_report.json")}
        atomic_json(GATE, {"gate": GATE.stem, **payload})
        atomic_json(PAIR_GATE, {"gate": PAIR_GATE.stem, **payload})
    else:
        atomic_json(NCS_OUT / "FAIL_PNCS_03_BASELINE_NCS360_COMPARISON.gate", {"run_uuid": run_uuid, "created_at_utc": utc_now(), "report_sha256": sha256_file(NCS_OUT / "baseline_ncs360_complete_report.json")})
    output_manifest(NCS_OUT)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
