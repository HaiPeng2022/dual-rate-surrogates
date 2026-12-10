from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(r"C:\paper\paperThree\V20\65_dual_model_clean_reevaluation_20260812")
COMPARE = ROOT / "07_paired_comparison"
REPORTS = ROOT / "08_final_reports"
RELEASE = ROOT / "10_release"
REPS = 2000
SEED = 20260727

DATASETS = {
    "validation": {
        "V60": (ROOT / "04_validation_510/v60_runtime/row_shards", ROOT / "04_validation_510/v60_runtime/group_sufficient_statistics"),
        "Shared": (ROOT / "04_validation_510/shared_runtime/row_shards", ROOT / "04_validation_510/shared_runtime/group_sufficient_statistics"),
    },
    "formal_test": {
        "V60": (ROOT / "05_formal_test_510/v60_runtime/results/row_shards", ROOT / "05_formal_test_510/v60_runtime/results/group_sufficient_statistics"),
        "Shared": (ROOT / "05_formal_test_510/shared_runtime/row_shards", ROOT / "05_formal_test_510/shared_runtime/group_sufficient_statistics"),
    },
    "ncs360_all": {
        "V60": (ROOT / "06_ncs360/v60_runtime/results/row_shards", ROOT / "06_ncs360/v60_runtime/results/group_sufficient_statistics"),
        "Shared": (ROOT / "06_ncs360/shared_runtime/results/row_shards", ROOT / "06_ncs360/shared_runtime/results/group_sufficient_statistics"),
    },
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(path))


def atomic_csv(path: Path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows); fields = list(fields) if fields is not None else (list(rows[0]) if rows else [])
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    os.replace(str(temporary), str(path))


def atomic_npz(path: Path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(str(temporary), **arrays)
    with np.load(str(temporary), allow_pickle=False) as archive:
        if set(archive.files) != set(arrays):
            raise RuntimeError("damage bootstrap NPZ verification failed")
    os.replace(str(temporary), str(path))


def average_precision(truth, score):
    truth = np.asarray(truth, dtype=bool).reshape(-1)
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    positive = int(truth.sum())
    if positive == 0:
        return None
    order = np.argsort(-score, kind="mergesort")
    ranked = truth[order]
    cumulative = np.cumsum(ranked)
    return float(np.sum((cumulative / np.arange(1, len(ranked) + 1))[ranked]) / positive)


def binary_f1(truth, score, threshold=0.5):
    truth = np.asarray(truth, dtype=bool).reshape(-1)
    pred = np.asarray(score, dtype=np.float64).reshape(-1) >= threshold
    tp = int(np.count_nonzero(truth & pred)); fp = int(np.count_nonzero(~truth & pred)); fn = int(np.count_nonzero(truth & ~pred))
    return 2.0 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None


def ndcg_at_k(relevance, score, k):
    relevance = np.asarray(relevance, dtype=np.float64).reshape(-1)
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    k = min(max(int(k), 1), len(relevance))
    discount = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    observed = relevance[np.argsort(-score, kind="mergesort")[:k]]
    ideal = np.sort(relevance)[::-1][:k]
    denominator = float(np.dot(ideal, discount))
    return float(np.dot(observed, discount) / denominator) if denominator > 0 else None


def continuous_metrics(stat):
    stat = np.asarray(stat, dtype=np.float64)
    n = int(round(stat[5]))
    if n == 0:
        return {"R2": None, "NRMSE": None, "MAE": None}
    sst = max(float(stat[8] - stat[6] * stat[6] / n), 0.0)
    std = math.sqrt(sst / n); rmse = math.sqrt(max(float(stat[11]), 0.0) / n)
    return {
        "R2": 1.0 - float(stat[11]) / sst if sst > 1e-12 else None,
        "NRMSE": rmse / std if std > 1e-12 else None,
        "MAE": float(stat[12] / n),
    }


def load_group_sdv1(group_dir: Path):
    values = {}
    for path in sorted(group_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        group_id = str(payload.get("source_group_id", payload.get("group_index")))
        if group_id == "None":
            raise RuntimeError("group identity missing in {}".format(path))
        if "sdv1" in payload:
            metric = payload["sdv1"]["group_metrics"]
        else:
            metric = payload["sdv1_pooled"]
        values[group_id] = {
            "SDV1_precision": metric.get("precision"), "SDV1_recall": metric.get("recall"),
            "SDV1_F1": metric.get("f1"), "SDV1_IoU": metric.get("iou"),
            "SDV1_exact_level_agreement": metric.get("exact_level_agreement"),
        }
    return values


def collect_damage(row_dir: Path, group_dir: Path):
    buckets = defaultdict(lambda: defaultdict(list))
    meta = {}
    positive_stats = defaultdict(lambda: np.zeros(14, dtype=np.float64))
    for index, metadata_path in enumerate(sorted(row_dir.glob("*.json")), start=1):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        identity = metadata["row_identity"]; group_id = str(identity["source_group_id"])
        npz_path = Path(metadata["npz_path"])
        if not npz_path.is_file() or sha256_file(npz_path) != str(metadata["npz_sha256"]).upper():
            raise RuntimeError("damage shard identity drift: {}".format(metadata_path))
        with np.load(str(npz_path), allow_pickle=False) as shard:
            for name in (
                "SDV14_active_truth_resin", "SDV14_node_probability_resin", "SDV14_graph_truth", "SDV14_graph_probability",
                "SDV15_active_truth_resin", "SDV15_node_probability_resin", "SDV15_graph_truth", "SDV15_graph_probability",
                "SDV15_true_hotspot_resin", "SDV15_hotspot_score_resin", "SDV15_hotspot_budget", "SDV15_severity_truth_resin",
            ):
                buckets[group_id][name].append(np.asarray(shard[name]).copy())
            positive_stats[group_id] += np.asarray(shard["SDV14_positive_continuous_stats"][1], dtype=np.float64)
        item = {
            "benchmark_class": str(identity.get("benchmark_class", "")), "sub_class": str(identity.get("sub_class", "")),
            "geometry_id": str(identity.get("geometry_id", "")), "mesh_level": str(identity.get("mesh_level", "")),
            "ncs_group_id": str(identity.get("ncs_group_id", "")),
        }
        item["physical_case_id"] = item["ncs_group_id"].rsplit("-", 1)[0] if item["benchmark_class"] == "CROSS_MESH" else ""
        meta[group_id] = item
        if index % 250 == 0:
            print(json.dumps({"stage": "P65_DAMAGE_FINALIZE", "row_shards_read": index, "root": str(row_dir)}), flush=True)
    sdv1 = load_group_sdv1(group_dir)
    rows = {}
    for group_id, arrays in buckets.items():
        get = lambda name: np.concatenate([np.asarray(value).reshape(-1) for value in arrays[name]])
        t14 = get("SDV14_active_truth_resin").astype(bool); p14 = get("SDV14_node_probability_resin")
        g14 = get("SDV14_graph_truth").astype(bool); gp14 = get("SDV14_graph_probability")
        t15 = get("SDV15_active_truth_resin").astype(bool); p15 = get("SDV15_node_probability_resin")
        g15 = get("SDV15_graph_truth").astype(bool); gp15 = get("SDV15_graph_probability")
        hot_truth_parts = arrays["SDV15_true_hotspot_resin"]; hot_score_parts = arrays["SDV15_hotspot_score_resin"]
        severity_parts = arrays["SDV15_severity_truth_resin"]; budgets = [int(np.asarray(value).reshape(-1)[0]) for value in arrays["SDV15_hotspot_budget"]]
        recall = []; precision = []; iou = []; binary_ndcg = []; severity_ndcg = []; negative_activity = []
        for truth_hot, score_hot, severity, budget, active_truth, active_prob in zip(hot_truth_parts, hot_score_parts, severity_parts, budgets, arrays["SDV15_active_truth_resin"], arrays["SDV15_node_probability_resin"]):
            truth_hot = np.asarray(truth_hot, dtype=bool); score_hot = np.asarray(score_hot, dtype=np.float64); severity = np.asarray(severity, dtype=np.float64)
            selected = np.zeros(len(score_hot), dtype=bool); selected[np.argsort(-score_hot, kind="mergesort")[:min(budget, len(score_hot))]] = True
            tp = int(np.count_nonzero(selected & truth_hot)); fp = int(np.count_nonzero(selected & ~truth_hot)); fn = int(np.count_nonzero(~selected & truth_hot))
            recall.append(tp / (tp + fn) if tp + fn else None); precision.append(tp / (tp + fp) if tp + fp else None); iou.append(tp / (tp + fp + fn) if tp + fp + fn else None)
            binary_ndcg.append(ndcg_at_k(truth_hot.astype(float), score_hot, budget)); severity_ndcg.append(ndcg_at_k(severity, score_hot, budget))
            if not bool(np.any(active_truth)):
                negative_activity.append(float(np.mean(np.asarray(active_prob) >= 0.5)))
        mean_valid = lambda values: float(np.mean([value for value in values if value is not None])) if any(value is not None for value in values) else None
        positive = continuous_metrics(positive_stats[group_id])
        row = {
            "SDV14_frame_onset_AP": average_precision(g14, gp14), "SDV14_node_AP": average_precision(t14, p14),
            "SDV14_node_F1": binary_f1(t14, p14),
            "SDV14_positive_magnitude_R2": positive["R2"], "SDV14_positive_magnitude_NRMSE": positive["NRMSE"], "SDV14_positive_magnitude_MAE": positive["MAE"],
            "SDV15_frame_onset_AP": average_precision(g15, gp15), "SDV15_node_AP": average_precision(t15, p15),
            "SDV15_node_F1": binary_f1(t15, p15), "SDV15_binary_NDCG_at_5pct": mean_valid(binary_ndcg),
            "SDV15_severity_NDCG_at_5pct": mean_valid(severity_ndcg), "SDV15_hotspot_recall": mean_valid(recall),
            "SDV15_hotspot_precision": mean_valid(precision), "SDV15_hotspot_IoU": mean_valid(iou),
            "SDV15_negative_frame_FPR": mean_valid(negative_activity),
        }
        row.update(sdv1[group_id]); rows[group_id] = row
    return rows, meta


def build_units(rows, metadata, mode):
    members = defaultdict(list)
    for group_id in rows:
        if mode == "source_group_id": unit = group_id
        elif mode == "geometry_id": unit = metadata[group_id]["geometry_id"]
        elif mode == "physical_case_id": unit = metadata[group_id]["physical_case_id"]
        else: raise ValueError(mode)
        members[unit].append(group_id)
    metrics = sorted({key for row in rows.values() for key in row})
    result = {}
    for unit, groups in members.items():
        result[unit] = {}
        for metric in metrics:
            values = [float(rows[group][metric]) for group in groups if rows[group].get(metric) is not None and math.isfinite(float(rows[group][metric]))]
            result[unit][metric] = (float(np.sum(values)), len(values))
    return result


def compare_damage(dataset, left_rows, right_rows, metadata):
    if set(left_rows) != set(right_rows):
        raise RuntimeError("damage paired group identity mismatch")
    if dataset in ("validation", "formal_test", "ncs360_fixed"):
        specs = [(list(left_rows), "source_group_id")]
    elif dataset == "ncs360_variable_vf":
        specs = [(list(left_rows), "geometry_id")]
    elif dataset == "ncs360_crossmesh":
        specs = [(list(left_rows), "physical_case_id")]
    else:
        specs = [
            ([key for key in left_rows if metadata[key]["benchmark_class"] == "FIXED_GRAPH"], "source_group_id"),
            ([key for key in left_rows if metadata[key]["benchmark_class"] == "VARIABLE_VF"], "geometry_id"),
            ([key for key in left_rows if metadata[key]["benchmark_class"] == "CROSS_MESH"], "physical_case_id"),
        ]
    strata = []
    for group_ids, mode in specs:
        left = build_units({key: left_rows[key] for key in group_ids}, {key: metadata[key] for key in group_ids}, mode)
        right = build_units({key: right_rows[key] for key in group_ids}, {key: metadata[key] for key in group_ids}, mode)
        if sorted(left) != sorted(right): raise RuntimeError("damage unit mismatch")
        strata.append((sorted(left), left, right, mode))
    metrics = sorted(set.intersection(*(set(unit[next(iter(unit))]) for _names, unit, _r, _m in strata)))
    rng = np.random.RandomState(SEED)
    replicates = {metric: [] for metric in metrics}
    draw_arrays = {
        "{}_stratum_{}_draws".format(dataset, index): np.empty((REPS, len(names)), dtype=np.int32)
        for index, (names, _left, _right, _mode) in enumerate(strata)
    }
    for _ in range(REPS):
        accum = {metric: [0.0, 0, 0.0, 0] for metric in metrics}
        for stratum_index, (names, left, right, _mode) in enumerate(strata):
            selected = rng.randint(0, len(names), size=len(names))
            draw_arrays["{}_stratum_{}_draws".format(dataset, stratum_index)][_] = selected
            for index in selected:
                name = names[index]
                for metric in metrics:
                    ls, ln = left[name].get(metric, (0.0, 0)); rs, rn = right[name].get(metric, (0.0, 0))
                    accum[metric][0] += ls; accum[metric][1] += ln; accum[metric][2] += rs; accum[metric][3] += rn
        for metric, (ls, ln, rs, rn) in accum.items():
            replicates[metric].append(ls / ln - rs / rn if ln and rn else np.nan)
    rows = []
    for metric in metrics:
        left_values = []; right_values = []
        for _names, left, right, _mode in strata:
            for unit in left:
                ls, ln = left[unit].get(metric, (0.0, 0)); rs, rn = right[unit].get(metric, (0.0, 0))
                if ln: left_values.extend([ls / ln])
                if rn: right_values.extend([rs / rn])
        lv = float(np.mean(left_values)) if left_values else None; rv = float(np.mean(right_values)) if right_values else None
        finite = np.asarray([value for value in replicates[metric] if np.isfinite(value)], dtype=np.float64)
        lower_is_better = metric.endswith(("NRMSE", "MAE", "FPR"))
        rows.append({
            "dataset": dataset, "metric": metric, "V60": lv, "Shared": rv,
            "delta_V60_minus_Shared": lv - rv if lv is not None and rv is not None else None,
            "ci_low": float(np.percentile(finite, 2.5)) if len(finite) else None,
            "ci_high": float(np.percentile(finite, 97.5)) if len(finite) else None,
            "bootstrap_replicates": REPS, "bootstrap_seed": SEED,
            "unit": {
                "ncs360_all": "stratified_fixed_group_variable_geometry_crossmesh_case",
                "ncs360_variable_vf": "geometry_id",
                "ncs360_crossmesh": "physical_case_id",
            }.get(dataset, "source_group_id"),
            "aggregation": "MACRO_DAMAGE_METRIC_WITH_CLUSTER_RESAMPLING",
            "interpretation": "negative favors V60" if lower_is_better else "positive favors V60",
            "status": "NA_NO_REFERENCE_POSITIVE_EVENT" if lv is None or rv is None else "ESTIMATED",
        })
    payload = dict(draw_arrays)
    for metric, values in replicates.items():
        safe_metric = "".join(char if char.isalnum() else "_" for char in metric).strip("_").lower()
        payload["{}_metric_{}_delta".format(dataset, safe_metric)] = np.asarray(values, dtype=np.float64)
    contract = {
        "dataset": dataset,
        "seed": SEED,
        "replicates": REPS,
        "rng": "numpy.random.RandomState(MT19937)",
        "metrics": metrics,
        "strata": [
            {
                "index": index,
                "mode": mode,
                "unit_names": names,
                "draw_array_key": "{}_stratum_{}_draws".format(dataset, index),
                "draw_shape": [REPS, len(names)],
            }
            for index, (names, _left, _right, mode) in enumerate(strata)
        ],
    }
    return rows, payload, contract


def write_zip(path: Path, files):
    temporary = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(str(temporary), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for item in sorted(set(files)):
            if item.is_file(): archive.write(str(item), item.relative_to(ROOT).as_posix())
    os.replace(str(temporary), str(path))
    with zipfile.ZipFile(str(path), "r") as archive:
        if archive.testzip() is not None: raise RuntimeError("release zip verification failed")


def main():
    for gate in (ROOT / "PASS_P65_96_ROW_COMPONENT_TABLE_FROZEN.gate", ROOT / "PASS_P65_CONTINUOUS_PAIRED_BOOTSTRAP_COMPLETE.gate"):
        if not gate.is_file(): raise RuntimeError("required preliminary Gate missing: {}".format(gate))
    collected = {}; absolute_rows = []; paired_rows = []
    damage_bootstrap_arrays = {}
    damage_draw_contracts = []
    for dataset, models in DATASETS.items():
        collected[dataset] = {}
        for model, (row_dir, group_dir) in models.items():
            rows, meta = collect_damage(row_dir, group_dir)
            expected = 360 if dataset == "ncs360_all" else 510
            if len(rows) != expected: raise RuntimeError("damage group count drift {} {}".format(dataset, model))
            collected[dataset][model] = (rows, meta)
            for group_id, values in rows.items():
                for metric, value in values.items():
                    absolute_rows.append({"dataset": dataset, "model": model, "source_group_id": group_id, "metric": metric, "value": value, "aggregation": "PER_GROUP"})
        comparison_rows, replicate_payload, draw_contract = compare_damage(
            dataset, collected[dataset]["V60"][0], collected[dataset]["Shared"][0], collected[dataset]["V60"][1]
        )
        paired_rows.extend(comparison_rows)
        damage_bootstrap_arrays.update(replicate_payload)
        damage_draw_contracts.append(draw_contract)
    ncs_left, ncs_meta = collected["ncs360_all"]["V60"]
    ncs_right, _ = collected["ncs360_all"]["Shared"]
    ncs_scope_filters = {
        "ncs360_fixed": lambda item: item["benchmark_class"] == "FIXED_GRAPH",
        "ncs360_variable_vf": lambda item: item["benchmark_class"] == "VARIABLE_VF",
        "ncs360_crossmesh": lambda item: item["benchmark_class"] == "CROSS_MESH",
    }
    for dataset, predicate in ncs_scope_filters.items():
        keys = [key for key, item in ncs_meta.items() if predicate(item)]
        left = {key: ncs_left[key] for key in keys}
        right = {key: ncs_right[key] for key in keys}
        metadata = {key: ncs_meta[key] for key in keys}
        comparison_rows, replicate_payload, draw_contract = compare_damage(dataset, left, right, metadata)
        paired_rows.extend(comparison_rows)
        damage_bootstrap_arrays.update(replicate_payload)
        damage_draw_contracts.append(draw_contract)
    atomic_csv(COMPARE / "dual_model_damage_per_group_metrics.csv", absolute_rows)
    paired_path = COMPARE / "v60_shared_paired_damage_comparison.csv"
    atomic_csv(paired_path, paired_rows)
    damage_replicates_path = COMPARE / "p65_damage_bootstrap_replicates.npz"
    atomic_npz(damage_replicates_path, damage_bootstrap_arrays)
    atomic_json(COMPARE / "p65_damage_bootstrap_draws.json", {
        "contract": "P65_DAMAGE_PAIRED_BOOTSTRAP_DRAWS_V1",
        "created_at_utc": utc_now(),
        "seed": SEED,
        "replicates": REPS,
        "datasets": damage_draw_contracts,
        "replicate_archive": str(damage_replicates_path),
        "replicate_archive_sha256": sha256_file(damage_replicates_path),
    })
    atomic_json(ROOT / "PASS_P65_PAIRED_BOOTSTRAP_COMPLETE.gate", {
        "gate": "PASS_P65_PAIRED_BOOTSTRAP_COMPLETE", "created_at_utc": utc_now(),
        "replicates": REPS, "seed": SEED, "confidence": 0.95,
        "continuous_component_gate": sha256_file(ROOT / "PASS_P65_CONTINUOUS_PAIRED_BOOTSTRAP_COMPLETE.gate"),
        "damage_metric_rows": len(paired_rows), "damage_comparison_sha256": sha256_file(paired_path),
        "damage_replicate_archive": str(damage_replicates_path),
        "damage_replicate_archive_sha256": sha256_file(damage_replicates_path),
        "all360_stratified_units": {"fixed": "source_group_id", "variable_vf": "geometry_id", "cross_mesh": "physical_case_id"},
    })
    # Rebuild lightweight releases after the damage bootstrap is frozen.
    RELEASE.mkdir(parents=True, exist_ok=True)
    result_files = [path for path in list(COMPARE.glob("*.csv")) + list(COMPARE.glob("*.md")) + list(REPORTS.glob("*")) + list((ROOT / "00_contract").glob("FINAL_*")) if path.is_file()]
    source_files = [path for path in result_files if path.suffix.lower() in (".csv", ".json", ".md")]
    provenance = [path for path in (ROOT / "FINAL_PARENT_IDENTITY_REGISTRY.csv", ROOT / "FINAL_DEPENDENCY_CLOSURE.csv", ROOT / "run_manifest.json", ROOT / "environment_capture.json", ROOT / "disk_preflight.json") if path.is_file()]
    write_zip(RELEASE / "paperThree_dual_model_final_results_v1.zip", result_files)
    write_zip(RELEASE / "paperThree_dual_model_source_data_v1.zip", source_files)
    write_zip(RELEASE / "paperThree_dual_model_provenance_v1.zip", provenance)
    release_rows = [{"file": path.name, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in sorted(RELEASE.glob("*.zip"))]
    atomic_csv(RELEASE / "release_manifest.csv", release_rows)
    (RELEASE / "release_sha256.txt").write_text("".join("{}  {}\n".format(row["sha256"], row["file"]) for row in release_rows), encoding="utf-8")
    atomic_json(ROOT / "PASS_P65_FINAL_RESULTS_PACKAGE_FROZEN.gate", {
        "gate": "PASS_P65_FINAL_RESULTS_PACKAGE_FROZEN", "created_at_utc": utc_now(),
        "release_files": len(release_rows), "release_manifest_sha256": sha256_file(RELEASE / "release_manifest.csv"),
        "paired_damage_bootstrap_included": True, "retraining": False,
    })
    print(json.dumps({"status": "PASS", "paired_damage_rows": len(paired_rows), "release_files": release_rows}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
