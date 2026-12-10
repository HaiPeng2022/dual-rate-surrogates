from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch


ROOT = Path(r"C:\paper\paperThree\V20\65_dual_model_clean_reevaluation_20260812")
NCS_CODE = Path(r"C:\paper\paperThree\NCS_Extension\06_v60_ncs360_calibration_freeze\code")
POST_CODE = Path(r"C:\paper\paperThree\V20\63_clean_sharedtrunk_norouting_interleaved_seed20260727\04_post_training_routing_evidence_pipeline\code")
STAGE = ROOT / "06_ncs360"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(path: Path, payload, replace: bool = True) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(path))


def atomic_csv(path: Path, rows, fields=None, replace: bool = True) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    rows = list(rows)
    fields = list(fields) if fields is not None else (list(rows[0]) if rows else [])
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    os.replace(str(temporary), str(path))


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_v60() -> None:
    out = STAGE / "v60_runtime"
    gate = out / "PASS_P65_V60_NCS360_RUNTIME.gate"
    if gate.is_file():
        return
    if str(NCS_CODE) not in sys.path:
        sys.path.insert(0, str(NCS_CODE))
    import ncs_common
    runtime = load_module(NCS_CODE / "ncs_evaluation_runtime.py", "p65_v60_ncs_runtime")
    index_rows = ncs_common.read_conversion_index()
    selected = ncs_common.split_rows(index_rows, sorted(ncs_common.ALL_SPLITS))
    grouped = ncs_common.group_rows(selected)
    counts = Counter(rows[0]["benchmark_class"] for rows in grouped.values())
    expected = Counter({"FIXED_GRAPH": 200, "VARIABLE_VF": 140, "CROSS_MESH": 20})
    if len(grouped) != 360 or len(selected) != 1080 or counts != expected:
        raise RuntimeError("NCS360 identity/cardinality drift: {}".format(dict(counts)))
    manifest_path = out / "p65_v60_ncs360_run_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    else:
        manifest = {
            "format": "P65_V60_NCS360_RUNTIME_V1", "run_uuid": str(uuid.uuid4()),
            "started_at_utc": utc_now(), "groups_expected": 360, "frames_expected": 1080,
            "scientific_partition": dict(expected), "governance_partition_used_as_scientific_partition": False,
            "prediction_target_access_count": 0,
        }
        atomic_json(manifest_path, manifest)
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    runner = runtime.NCSStreamingRunner(out_root=out, allowed_splits=sorted(ncs_common.ALL_SPLITS), run_uuid=str(manifest["run_uuid"]))
    model_load_peak = int(torch.cuda.max_memory_allocated())
    started = time.perf_counter()
    summaries = []
    ordered = sorted(grouped.items(), key=lambda item: int(item[1][0]["group_index"]))
    for completed, (group_id, rows) in enumerate(ordered, start=1):
        summaries.append(runner.process_group(group_id, rows))
        elapsed = time.perf_counter() - started
        atomic_json(out / "progress.json", {
            "updated_at_utc": utc_now(), "run_uuid": manifest["run_uuid"],
            "groups_completed": completed, "groups_expected": 360,
            "frames_completed": completed * 3, "frames_expected": 1080,
            "estimated_remaining_seconds": elapsed / completed * (360 - completed),
            "peak_allocated_bytes": int(runner.peak_allocated), "peak_reserved_bytes": int(runner.peak_reserved),
            "prediction_target_access_count": int(runner.adapter.target_value_access_count),
        })
        print(json.dumps({"stage": "P65_NCS360", "model": "V60", "groups": completed, "frames": completed * 3}), flush=True)
    records = runner.records_from_summaries(summaries)
    if len(records) != 1080:
        raise RuntimeError("V60 NCS360 row count mismatch")
    all_metrics = runner.aggregate(records, out / "results/integrated_metrics", 0)
    sdv1 = runtime.combine_sdv1(summaries)
    subsets = {}
    for label, expected_groups in (("FIXED_GRAPH", 200), ("VARIABLE_VF", 140), ("CROSS_MESH", 20)):
        subset = [record for record in records if record["row_identity"]["benchmark_class"] == label]
        if len(subset) != expected_groups * 3:
            raise RuntimeError("{} NCS subset cardinality drift".format(label))
        subsets[label] = runner.aggregate(subset, out / "results/subsets" / label.lower(), 0)
    violations = Counter()
    for summary in summaries:
        violations.update({key: int(value) for key, value in summary["exact_contract_violations"].items()})
    split_counts = Counter(rows[0]["calibration_or_final"] for rows in grouped.values())
    prediction_target_access = sum(int(row.get("prediction_target_access_count", 0)) for row in summaries)
    peak = int(runner.peak_allocated)
    report = {
        "format": "P65_V60_NCS360_RUNTIME_REPORT_V1", "run_uuid": manifest["run_uuid"],
        "status": "PASS", "groups": len(summaries), "frames": len(records),
        "scientific_partition": dict(counts), "governance_partition": dict(split_counts),
        "governance_partition_used_as_scientific_partition": False,
        "continuous": all_metrics["continuous"], "classification": all_metrics["classification"],
        "SDV15_hotspot": all_metrics["SDV15_hotspot"], "SDV1": sdv1,
        "subset_metrics": subsets, "exact_contract_violations": dict(violations),
        "prediction_target_access_count": prediction_target_access,
        "target_rows_accessed_after_prediction": int(runner.target_reads_after_prediction),
        "normalization_depth": 1, "model_load_peak_allocated_bytes": model_load_peak,
        "peak_allocated_bytes": peak, "peak_reserved_bytes": int(runner.peak_reserved),
        "elapsed_seconds": time.perf_counter() - started,
    }
    passed = len(summaries) == 360 and len(records) == 1080 and counts == expected and sum(violations.values()) == 0 and prediction_target_access == 0 and int(runner.adapter.target_value_access_count) == 0 and peak < 10 * 1024 ** 3
    report["status"] = "PASS" if passed else "FAIL"
    atomic_json(out / "v60_ncs360_evaluation_report.json", report)
    atomic_json(out / "ncs360_access_ledger.json", {
        "prediction_target_access_count": prediction_target_access,
        "target_rows_accessed_after_prediction": int(runner.target_reads_after_prediction),
        "scientific_groups": 360, "governance_group_access": dict(split_counts),
    })
    manifest.update({"status": report["status"], "completed_at_utc": utc_now(), "groups_completed": len(summaries), "frames_completed": len(records)})
    atomic_json(manifest_path, manifest)
    final_gate = gate if passed else out / "FAIL_P65_V60_NCS360_RUNTIME.gate"
    atomic_json(final_gate, {"gate": final_gate.stem, "run_uuid": manifest["run_uuid"], "groups": len(summaries), "frames": len(records), "prediction_target_access_count": prediction_target_access})
    if not passed:
        raise RuntimeError("V60 NCS360 runtime failed")


def run_shared() -> None:
    out = STAGE / "shared_runtime"
    gate = out / "PASS_PNCS_03_BASELINE_NCS360_COMPLETE.gate"
    if gate.is_file():
        return
    if str(POST_CODE) not in sys.path:
        sys.path.insert(0, str(POST_CODE))
    module = load_module(POST_CODE / "03_run_pncs_03_ncs360.py", "p65_shared_ncs360_parent")
    module.TEST_OUT = ROOT / "05_formal_test_510/shared_runtime"
    module.NCS_OUT = out
    module.GATE = gate
    module.PAIR_GATE = out / "PASS_V60_BASELINE_NCS360_PAIRED_COMPARISON.gate"
    result = int(module.main())
    if result != 0 or not gate.is_file():
        raise RuntimeError("Shared NCS360 runtime failed with exit {}".format(result))


def main() -> int:
    if not (ROOT / "PASS_P65_FORMAL_TEST_510_REEVALUATION.gate").is_file():
        raise RuntimeError("P65 formal-test Gate missing")
    STAGE.mkdir(parents=True, exist_ok=True)
    run_v60()
    run_shared()
    v60_report = json.loads((STAGE / "v60_runtime/v60_ncs360_evaluation_report.json").read_text(encoding="utf-8-sig"))
    shared_report = json.loads((STAGE / "shared_runtime/baseline_ncs360_complete_report.json").read_text(encoding="utf-8-sig"))
    passed = v60_report["status"] == "PASS" and shared_report["status"] == "PASS"
    gate = ROOT / ("PASS_P65_NCS360_REEVALUATION.gate" if passed else "FAIL_P65_NCS360_REEVALUATION.gate")
    atomic_json(gate, {
        "gate": gate.stem, "created_at_utc": utc_now(), "status": "PASS" if passed else "FAIL",
        "v60_groups": v60_report["groups"], "shared_groups": shared_report["groups"],
        "v60_frames": v60_report["frames"], "shared_frames": shared_report["frames"],
        "scientific_partition": {"fixed": 200, "variable_vf": 140, "cross_mesh": 20},
        "governance_partition_used_as_scientific_partition": False,
        "prediction_target_access_count": int(v60_report["prediction_target_access_count"]) + int(shared_report["access"]["prediction_construction_target_access_count"]),
    })
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
