from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(r"C:\paper\paperThree\V20\65_dual_model_clean_reevaluation_20260812")
MATCHED = Path(r"H:\14_matched_crossmesh_dual_model_final_evaluation_v1")
LEGACY = Path(r"C:\paper\paperThree\NCS_Extension\10_routing_comparison_evidence_package_20260806")
STAT_NAMES = (
    "total_count", "scope_count", "valid_count", "invalid_truth_count",
    "invalid_prediction_count", "n", "sum_truth", "sum_prediction",
    "sum_truth_squared", "sum_prediction_squared", "sum_truth_prediction",
    "sum_squared_error", "sum_absolute_error", "sum_error",
)
COMPONENT_SPECS = (
    ("U_continuous_stats", 1, "U", "U1"),
    ("U_continuous_stats", 2, "U", "U2"),
    ("U_continuous_stats", 3, "U", "U3"),
    ("S6_continuous_stats", 1, "S6", "S11"),
    ("S6_continuous_stats", 2, "S6", "S22"),
    ("S6_continuous_stats", 3, "S6", "S33"),
    ("S6_continuous_stats", 4, "S6", "S12"),
    ("S6_continuous_stats", 5, "S6", "S13"),
    ("S6_continuous_stats", 6, "S6", "S23"),
    ("Mises_continuous_stats", 1, "Mises", "Mises"),
    ("LE_continuous_stats", 1, "LE", "LE11"),
    ("LE_continuous_stats", 2, "LE", "LE22"),
    ("LE_continuous_stats", 3, "LE", "LE33"),
    ("LE_continuous_stats", 4, "LE", "LE12"),
    ("LE_continuous_stats", 5, "LE", "LE13"),
    ("LE_continuous_stats", 6, "LE", "LE23"),
)
COMPONENTS = tuple(item[3] for item in COMPONENT_SPECS)
FAMILIES = ("U", "LE", "S6", "Mises")
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20260727

DATASETS = {
    "validation": {
        "gate": ROOT / "PASS_P65_VALIDATION_510_REEVALUATION.gate",
        "stage": ROOT / "04_validation_510",
        "models": {
            "V60": ROOT / "04_validation_510/v60_runtime/row_shards",
            "Shared": ROOT / "04_validation_510/shared_runtime/row_shards",
        },
        "reports": {
            "V60": ROOT / "04_validation_510/v60_runtime/v60_validation_evaluation_report.json",
            "Shared": ROOT / "04_validation_510/shared_runtime/baseline_validation_aggregate_metrics.json",
        },
    },
    "formal_test": {
        "gate": ROOT / "PASS_P65_FORMAL_TEST_510_REEVALUATION.gate",
        "stage": ROOT / "05_formal_test_510",
        "models": {
            "V60": ROOT / "05_formal_test_510/v60_runtime/results/row_shards",
            "Shared": ROOT / "05_formal_test_510/shared_runtime/row_shards",
        },
        "reports": {
            "V60": ROOT / "05_formal_test_510/v60_runtime/v60_final_test_aggregate_metrics.json",
            "Shared": ROOT / "05_formal_test_510/shared_runtime/baseline_final_test_aggregate_metrics.json",
        },
    },
    "ncs360_all": {
        "gate": ROOT / "PASS_P65_NCS360_REEVALUATION.gate",
        "stage": ROOT / "06_ncs360",
        "models": {
            "V60": ROOT / "06_ncs360/v60_runtime/results/row_shards",
            "Shared": ROOT / "06_ncs360/shared_runtime/results/row_shards",
        },
        "reports": {
            "V60": ROOT / "06_ncs360/v60_runtime/v60_ncs360_evaluation_report.json",
            "Shared": ROOT / "06_ncs360/shared_runtime/baseline_ncs360_aggregate_metrics.json",
        },
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(path))


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(str(temporary), str(path))


def atomic_csv(path: Path, rows, fields=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = list(fields) if fields is not None else (list(rows[0]) if rows else [])
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    os.replace(str(temporary), str(path))


def atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(str(temporary), **arrays)
    with np.load(str(temporary), allow_pickle=False) as archive:
        if set(archive.files) != set(arrays):
            raise RuntimeError("bootstrap NPZ verification failed")
    os.replace(str(temporary), str(path))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def metrics(stats: np.ndarray) -> dict:
    value = np.asarray(stats, dtype=np.float64)
    n = int(round(float(value[5])))
    result = {
        "valid_count": n, "sum_y": float(value[6]), "sum_y2": float(value[8]),
        "sum_pred": float(value[7]), "sum_pred2": float(value[9]),
        "sum_y_pred": float(value[10]), "sse": float(max(value[11], 0.0)),
        "sum_absolute_error": float(value[12]), "sum_error": float(value[13]),
        "sst": None, "target_mean": None, "target_std": None,
        "prediction_mean": None, "bias": None, "pooled_conventional_r2": None,
        "rmse": None, "nrmse": None, "mae": None,
        "pearson_r_supplementary": None,
        "finite_count": n, "nan_count": 0, "inf_count": 0,
    }
    if n == 0:
        return result
    sst = max(float(value[8] - value[6] * value[6] / n), 0.0)
    pred_ss = max(float(value[9] - value[7] * value[7] / n), 0.0)
    covariance = float(value[10] - value[6] * value[7] / n)
    target_std = math.sqrt(sst / n)
    rmse = math.sqrt(max(float(value[11]), 0.0) / n)
    result.update({
        "sst": sst, "target_mean": float(value[6] / n),
        "target_std": target_std, "prediction_mean": float(value[7] / n),
        "bias": float(value[13] / n), "rmse": rmse,
        "nrmse": rmse / target_std if target_std > 1e-12 else None,
        "mae": float(value[12] / n),
        "pooled_conventional_r2": 1.0 - float(value[11]) / sst if sst > 1e-12 else None,
        "pearson_r_supplementary": covariance / math.sqrt(sst * pred_ss) if sst > 1e-12 and pred_ss > 1e-12 else None,
    })
    return result


def collect_model(row_dir: Path) -> tuple[dict, dict]:
    metadata_paths = sorted(row_dir.glob("*.json"))
    if not metadata_paths:
        raise RuntimeError("no row metadata at {}".format(row_dir))
    group_stats = defaultdict(lambda: {component: np.zeros(len(STAT_NAMES), dtype=np.float64) for component in COMPONENTS})
    group_meta = {}
    for index, metadata_path in enumerate(metadata_paths, start=1):
        metadata = read_json(metadata_path)
        identity = metadata["row_identity"]
        group_id = str(identity["source_group_id"])
        npz_path = Path(metadata["npz_path"])
        if not npz_path.is_file() or sha256_file(npz_path) != str(metadata["npz_sha256"]).upper():
            raise RuntimeError("row shard identity drift: {}".format(metadata_path))
        with np.load(str(npz_path), allow_pickle=False) as shard:
            for array_name, row_index, _family, component in COMPONENT_SPECS:
                group_stats[group_id][component] += np.asarray(shard[array_name][row_index], dtype=np.float64)
        current = {
            "source_group_id": group_id,
            "benchmark_class": str(identity.get("benchmark_class", "")),
            "sub_class": str(identity.get("sub_class", "")),
            "geometry_id": str(identity.get("geometry_id", "")),
            "mesh_level": str(identity.get("mesh_level", "")),
            "ncs_group_id": str(identity.get("ncs_group_id", "")),
        }
        if current["benchmark_class"] == "CROSS_MESH":
            current["physical_case_id"] = current["ncs_group_id"].rsplit("-", 1)[0]
        else:
            current["physical_case_id"] = ""
        if group_id in group_meta and group_meta[group_id] != current:
            raise RuntimeError("group metadata drift for {}".format(group_id))
        group_meta[group_id] = current
        if index % 250 == 0:
            print(json.dumps({"stage": "P65_FINALIZE", "row_shards_read": index, "root": str(row_dir)}), flush=True)
    return dict(group_stats), group_meta


def aggregate_components(groups: dict, selected=None) -> dict:
    keys = list(groups) if selected is None else list(selected)
    if not keys:
        return {component: np.zeros(len(STAT_NAMES), dtype=np.float64) for component in COMPONENTS}
    return {component: np.sum([groups[key][component] for key in keys], axis=0) for component in COMPONENTS}


def aggregate_families(component_stats: dict) -> dict:
    return {
        family: np.sum([component_stats[component] for _a, _i, fam, component in COMPONENT_SPECS if fam == family], axis=0)
        for family in FAMILIES
    }


def sufficient_rows(groups: dict, metadata: dict) -> list[dict]:
    rows = []
    for group_id in sorted(groups, key=lambda value: int(value)):
        for _a, _i, family, component in COMPONENT_SPECS:
            stats = groups[group_id][component]
            row = {**metadata[group_id], "family": family, "component": component}
            row.update(dict(zip(STAT_NAMES, stats.tolist())))
            rows.append(row)
    return rows


def absolute_rows(dataset: str, model: str, component_stats: dict, source_report: Path) -> list[dict]:
    rows = []
    report_sha = sha256_file(source_report)
    for _a, _i, family, component in COMPONENT_SPECS:
        row = {"dataset": dataset, "model": model, "family": family, "component": component}
        row.update(metrics(component_stats[component]))
        row.update({"source_report": str(source_report.resolve()), "source_sha256": report_sha})
        rows.append(row)
    return rows


def family_rows(dataset: str, model: str, component_stats: dict, source_report: Path) -> list[dict]:
    rows = []
    for family, stats in aggregate_families(component_stats).items():
        row = {"dataset": dataset, "model": model, "family": family, "aggregation": "POOLED_FROM_ADDITIVE_SUFFICIENT_STATISTICS", "role": "SECONDARY_DESCRIPTIVE"}
        row.update(metrics(stats)); row.update({"source_report": str(source_report.resolve()), "source_sha256": sha256_file(source_report)})
        rows.append(row)
    return rows


def flatten_numeric(value, prefix=""):
    rows = []
    if isinstance(value, dict):
        for key, child in value.items():
            name = "{}.{}".format(prefix, key) if prefix else str(key)
            rows.extend(flatten_numeric(child, name))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        rows.append((prefix, value))
    return rows


def damage_rows(dataset: str, model: str, report_path: Path) -> list[dict]:
    payload = read_json(report_path)
    rows = []
    for section in ("classification", "SDV15_hotspot", "SDV1"):
        section_value = payload.get(section)
        if section_value is None and "aggregate_metrics" in payload:
            section_value = payload["aggregate_metrics"].get(section)
        if section_value is None:
            continue
        for metric_path, value in flatten_numeric(section_value, section):
            rows.append({
                "dataset": dataset, "model": model, "metric_path": metric_path,
                "value": value, "source_report": str(report_path.resolve()),
                "source_sha256": sha256_file(report_path),
                "aggregation": "AS_REGISTERED_BY_COMMON_FROZEN_EVALUATOR",
            })
    return rows


def unit_arrays(groups: dict, metadata: dict, mode: str):
    units = defaultdict(list)
    if mode == "source_group_id":
        for group_id in groups:
            units[group_id].append(group_id)
    elif mode == "geometry_id":
        for group_id in groups:
            units[metadata[group_id]["geometry_id"]].append(group_id)
    elif mode == "physical_case_id":
        for group_id in groups:
            units[metadata[group_id]["physical_case_id"]].append(group_id)
    else:
        raise ValueError(mode)
    names = sorted(units)
    matrix = np.zeros((len(names), len(COMPONENTS), len(STAT_NAMES)), dtype=np.float64)
    for ui, name in enumerate(names):
        for ci, component in enumerate(COMPONENTS):
            matrix[ui, ci] = np.sum([groups[group_id][component] for group_id in units[name]], axis=0)
    return names, matrix


def metric_vector(stats: np.ndarray, metric_name: str) -> np.ndarray:
    n = stats[:, 5]
    sst = np.maximum(stats[:, 8] - stats[:, 6] * stats[:, 6] / np.maximum(n, 1.0), 0.0)
    sse = np.maximum(stats[:, 11], 0.0)
    if metric_name == "R2":
        return np.where(sst > 1e-12, 1.0 - sse / sst, np.nan)
    rmse = np.sqrt(sse / np.maximum(n, 1.0))
    if metric_name == "NRMSE":
        std = np.sqrt(sst / np.maximum(n, 1.0))
        return np.where(std > 1e-12, rmse / std, np.nan)
    if metric_name == "MAE":
        return stats[:, 12] / np.maximum(n, 1.0)
    raise ValueError(metric_name)


def bootstrap_comparison(dataset: str, v60_groups: dict, shared_groups: dict, metadata: dict) -> tuple[list[dict], list[dict], dict, dict]:
    if set(v60_groups) != set(shared_groups):
        raise RuntimeError("paired group identity mismatch for {}".format(dataset))
    if dataset in ("validation", "formal_test", "ncs360_fixed"):
        strata_modes = [(list(v60_groups), "source_group_id")]
    elif dataset == "ncs360_variable_vf":
        strata_modes = [(list(v60_groups), "geometry_id")]
    elif dataset == "ncs360_crossmesh":
        strata_modes = [(list(v60_groups), "physical_case_id")]
    else:
        fixed = [key for key in v60_groups if metadata[key]["benchmark_class"] == "FIXED_GRAPH"]
        variable = [key for key in v60_groups if metadata[key]["benchmark_class"] == "VARIABLE_VF"]
        cross = [key for key in v60_groups if metadata[key]["benchmark_class"] == "CROSS_MESH"]
        strata_modes = [(fixed, "source_group_id"), (variable, "geometry_id"), (cross, "physical_case_id")]
    strata = []
    for subset, mode in strata_modes:
        left = {key: v60_groups[key] for key in subset}; right = {key: shared_groups[key] for key in subset}
        meta = {key: metadata[key] for key in subset}
        names_l, array_l = unit_arrays(left, meta, mode)
        names_r, array_r = unit_arrays(right, meta, mode)
        if names_l != names_r:
            raise RuntimeError("paired unit identity mismatch")
        strata.append((names_l, array_l, array_r, mode))
    point_v = np.sum([np.sum(item[1], axis=0) for item in strata], axis=0)
    point_s = np.sum([np.sum(item[2], axis=0) for item in strata], axis=0)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    replicates_v = np.zeros((BOOTSTRAP_REPLICATES, len(COMPONENTS), len(STAT_NAMES)), dtype=np.float64)
    replicates_s = np.zeros_like(replicates_v)
    draw_arrays = {
        "{}_stratum_{}_draws".format(dataset, index): np.empty(
            (BOOTSTRAP_REPLICATES, len(names)), dtype=np.int32
        )
        for index, (names, _left, _right, _mode) in enumerate(strata)
    }
    for replicate in range(BOOTSTRAP_REPLICATES):
        for stratum_index, (names, left, right, _mode) in enumerate(strata):
            indices = rng.randint(0, len(names), size=len(names))
            draw_arrays["{}_stratum_{}_draws".format(dataset, stratum_index)][replicate] = indices
            replicates_v[replicate] += left[indices].sum(axis=0)
            replicates_s[replicate] += right[indices].sum(axis=0)
    component_rows = []
    replicate_payload = {
        "{}_v60_additive_stats".format(dataset): replicates_v,
        "{}_shared_additive_stats".format(dataset): replicates_s,
    }
    replicate_payload.update(draw_arrays)
    for metric_name in ("R2", "NRMSE", "MAE"):
        v_values = np.vstack([metric_vector(replicates_v[index], metric_name) for index in range(BOOTSTRAP_REPLICATES)])
        s_values = np.vstack([metric_vector(replicates_s[index], metric_name) for index in range(BOOTSTRAP_REPLICATES)])
        deltas = v_values - s_values
        replicate_payload["{}_component_{}_delta".format(dataset, metric_name.lower())] = deltas
        point_vm = metric_vector(point_v, metric_name); point_sm = metric_vector(point_s, metric_name)
        for ci, component in enumerate(COMPONENTS):
            finite = deltas[:, ci][np.isfinite(deltas[:, ci])]
            component_rows.append({
                "dataset": dataset, "family": next(spec[2] for spec in COMPONENT_SPECS if spec[3] == component),
                "component": component, "metric": metric_name,
                "V60": point_vm[ci], "Shared": point_sm[ci], "delta_V60_minus_Shared": point_vm[ci] - point_sm[ci],
                "ci_low": float(np.percentile(finite, 2.5)) if len(finite) else None,
                "ci_high": float(np.percentile(finite, 97.5)) if len(finite) else None,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
                "unit": {
                    "ncs360_all": "stratified_fixed_group_variable_geometry_crossmesh_case",
                    "ncs360_variable_vf": "geometry_id",
                    "ncs360_crossmesh": "physical_case_id",
                }.get(dataset, "source_group_id"),
                "interpretation": "positive favors V60" if metric_name == "R2" else "negative favors V60",
            })
    family_rows_out = []
    family_indices = {family: [index for index, spec in enumerate(COMPONENT_SPECS) if spec[2] == family] for family in FAMILIES}
    for family, indices in family_indices.items():
        rep_v = replicates_v[:, indices, :].sum(axis=1); rep_s = replicates_s[:, indices, :].sum(axis=1)
        p_v = point_v[indices].sum(axis=0)[None, :]; p_s = point_s[indices].sum(axis=0)[None, :]
        for metric_name in ("R2", "NRMSE", "MAE"):
            vv = metric_vector(rep_v, metric_name); ss = metric_vector(rep_s, metric_name); delta = vv - ss
            replicate_payload["{}_family_{}_{}_delta".format(dataset, family.lower(), metric_name.lower())] = delta
            pv = float(metric_vector(p_v, metric_name)[0]); ps = float(metric_vector(p_s, metric_name)[0])
            finite = delta[np.isfinite(delta)]
            family_rows_out.append({
                "dataset": dataset, "family": family, "metric": metric_name,
                "V60": pv, "Shared": ps, "delta_V60_minus_Shared": pv - ps,
                "ci_low": float(np.percentile(finite, 2.5)) if len(finite) else None,
                "ci_high": float(np.percentile(finite, 97.5)) if len(finite) else None,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
                "unit": {
                    "ncs360_all": "stratified_fixed_group_variable_geometry_crossmesh_case",
                    "ncs360_variable_vf": "geometry_id",
                    "ncs360_crossmesh": "physical_case_id",
                }.get(dataset, "source_group_id"),
                "aggregation": "POOLED_FROM_RESAMPLED_ADDITIVE_SUFFICIENT_STATISTICS",
                "interpretation": "positive favors V60" if metric_name == "R2" else "negative favors V60",
            })
    draw_contract = {
        "dataset": dataset,
        "seed": BOOTSTRAP_SEED,
        "replicates": BOOTSTRAP_REPLICATES,
        "rng": "numpy.random.RandomState(MT19937)",
        "strata": [
            {
                "index": index,
                "mode": mode,
                "unit_names": names,
                "draw_array_key": "{}_stratum_{}_draws".format(dataset, index),
                "draw_shape": [BOOTSTRAP_REPLICATES, len(names)],
            }
            for index, (names, _left, _right, mode) in enumerate(strata)
        ],
    }
    return component_rows, family_rows_out, replicate_payload, draw_contract


def ncs_subgroup_rows(model: str, groups: dict, metadata: dict, report: Path) -> list[dict]:
    scopes = {
        "all360": list(groups),
        "fixed200": [key for key in groups if metadata[key]["benchmark_class"] == "FIXED_GRAPH"],
        "variable_vf140": [key for key in groups if metadata[key]["benchmark_class"] == "VARIABLE_VF"],
        "crossmesh20_realized": [key for key in groups if metadata[key]["benchmark_class"] == "CROSS_MESH"],
        "crossmesh_coarse": [key for key in groups if metadata[key]["benchmark_class"] == "CROSS_MESH" and metadata[key]["mesh_level"] == "COARSE"],
        "crossmesh_fine": [key for key in groups if metadata[key]["benchmark_class"] == "CROSS_MESH" and metadata[key]["mesh_level"] == "FINE"],
    }
    for subclass in sorted({metadata[key]["sub_class"] for key in scopes["fixed200"]}):
        scopes["fixed_{}".format(subclass.lower())] = [key for key in scopes["fixed200"] if metadata[key]["sub_class"] == subclass]
    for geometry in sorted({metadata[key]["geometry_id"] for key in scopes["variable_vf140"]}):
        scopes["geometry_{}".format(geometry)] = [key for key in scopes["variable_vf140"] if metadata[key]["geometry_id"] == geometry]
    for case in sorted({metadata[key]["physical_case_id"] for key in scopes["crossmesh20_realized"]}):
        scopes["case_{}".format(case)] = [key for key in scopes["crossmesh20_realized"] if metadata[key]["physical_case_id"] == case]
    rows = []
    for scope, keys in scopes.items():
        stats = aggregate_components(groups, keys)
        for row in absolute_rows("ncs360_{}".format(scope), model, stats, report):
            row["scope"] = scope; row["group_count"] = len(keys); rows.append(row)
    return rows


def write_zip(path: Path, files: list[Path], base: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(str(temporary), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for item in sorted(set(files)):
            if item.is_file():
                archive.write(str(item), item.relative_to(base).as_posix())
    os.replace(str(temporary), str(path))
    with zipfile.ZipFile(str(path), "r") as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError("release zip corruption: {}".format(bad))


def main() -> int:
    for config in DATASETS.values():
        if not config["gate"].is_file():
            raise RuntimeError("required stage Gate missing: {}".format(config["gate"]))
    collected = {}
    all_absolute = []
    all_family = []
    all_damage = []
    for dataset, config in DATASETS.items():
        collected[dataset] = {}
        stage_component_rows = []; stage_family_rows = []; stage_damage_rows = []
        for model in ("V60", "Shared"):
            groups, metadata = collect_model(config["models"][model])
            expected_groups = 360 if dataset == "ncs360_all" else 510
            if len(groups) != expected_groups:
                raise RuntimeError("{} {} group count drift: {}".format(dataset, model, len(groups)))
            collected[dataset][model] = {"groups": groups, "metadata": metadata}
            suff_name = ("v60_" if model == "V60" else "shared_") + ("ncs360" if dataset == "ncs360_all" else ("test" if dataset == "formal_test" else "validation")) + "_sufficient_stats.csv"
            atomic_csv(config["stage"] / suff_name, sufficient_rows(groups, metadata))
            component_stats = aggregate_components(groups)
            component_rows = absolute_rows(dataset, model, component_stats, config["reports"][model])
            families = family_rows(dataset, model, component_stats, config["reports"][model])
            damages = damage_rows(dataset, model, config["reports"][model])
            stage_component_rows.extend(component_rows); stage_family_rows.extend(families); stage_damage_rows.extend(damages)
            all_absolute.extend(component_rows); all_family.extend(families); all_damage.extend(damages)
        prefix = "dual_model_ncs360" if dataset == "ncs360_all" else ("dual_model_test" if dataset == "formal_test" else "dual_model_validation")
        atomic_csv(config["stage"] / (prefix + "_component_metrics.csv"), stage_component_rows)
        atomic_csv(config["stage"] / (prefix + "_family_metrics.csv"), stage_family_rows)
        atomic_csv(config["stage"] / (prefix + "_damage_metrics.csv"), stage_damage_rows)

    if len(all_absolute) != 96:
        raise RuntimeError("authoritative component table must contain 96 rows, got {}".format(len(all_absolute)))
    compare_dir = ROOT / "07_paired_comparison"
    compare_dir.mkdir(parents=True, exist_ok=True)
    absolute_path = compare_dir / "dual_model_pooled_component_metrics.csv"
    fields = [
        "dataset", "model", "family", "component", "valid_count", "sum_y", "sum_y2",
        "sum_pred", "sum_pred2", "sum_y_pred", "sse", "sst", "target_mean", "target_std",
        "prediction_mean", "bias", "pooled_conventional_r2", "rmse", "nrmse", "mae",
        "pearson_r_supplementary", "finite_count", "nan_count", "inf_count", "source_report", "source_sha256",
    ]
    atomic_csv(absolute_path, all_absolute, fields)
    atomic_csv(compare_dir / "dual_model_pooled_family_metrics.csv", all_family)
    atomic_csv(compare_dir / "dual_model_damage_metrics.csv", all_damage)
    atomic_json(ROOT / "PASS_P65_96_ROW_COMPONENT_TABLE_FROZEN.gate", {
        "gate": "PASS_P65_96_ROW_COMPONENT_TABLE_FROZEN", "created_at_utc": utc_now(),
        "rows": len(all_absolute), "models": 2, "datasets": 3, "components": 16,
        "table_sha256": sha256_file(absolute_path), "aggregation": "POOLED_FROM_ADDITIVE_SUFFICIENT_STATISTICS",
    })

    paired_components = []; paired_families = []
    continuous_bootstrap_arrays = {}
    continuous_draw_contracts = []
    for dataset in ("validation", "formal_test", "ncs360_all"):
        v = collected[dataset]["V60"]; s = collected[dataset]["Shared"]
        rows_c, rows_f, replicate_payload, draw_contract = bootstrap_comparison(
            dataset, v["groups"], s["groups"], v["metadata"]
        )
        paired_components.extend(rows_c); paired_families.extend(rows_f)
        continuous_bootstrap_arrays.update(replicate_payload)
        continuous_draw_contracts.append(draw_contract)
    ncs_v = collected["ncs360_all"]["V60"]
    ncs_s = collected["ncs360_all"]["Shared"]
    ncs_scope_filters = {
        "ncs360_fixed": lambda item: item["benchmark_class"] == "FIXED_GRAPH",
        "ncs360_variable_vf": lambda item: item["benchmark_class"] == "VARIABLE_VF",
        "ncs360_crossmesh": lambda item: item["benchmark_class"] == "CROSS_MESH",
    }
    for dataset, predicate in ncs_scope_filters.items():
        keys = [key for key, item in ncs_v["metadata"].items() if predicate(item)]
        left = {key: ncs_v["groups"][key] for key in keys}
        right = {key: ncs_s["groups"][key] for key in keys}
        metadata = {key: ncs_v["metadata"][key] for key in keys}
        rows_c, rows_f, replicate_payload, draw_contract = bootstrap_comparison(dataset, left, right, metadata)
        paired_components.extend(rows_c); paired_families.extend(rows_f)
        continuous_bootstrap_arrays.update(replicate_payload)
        continuous_draw_contracts.append(draw_contract)
    atomic_csv(compare_dir / "v60_shared_paired_component_comparison.csv", paired_components)
    atomic_csv(compare_dir / "v60_shared_paired_family_comparison.csv", paired_families)
    continuous_replicates_path = compare_dir / "p65_continuous_bootstrap_replicates.npz"
    atomic_npz(continuous_replicates_path, continuous_bootstrap_arrays)
    atomic_json(compare_dir / "p65_continuous_bootstrap_draws.json", {
        "contract": "P65_CONTINUOUS_PAIRED_BOOTSTRAP_DRAWS_V1",
        "created_at_utc": utc_now(),
        "seed": BOOTSTRAP_SEED,
        "replicates": BOOTSTRAP_REPLICATES,
        "component_order": list(COMPONENTS),
        "statistic_order": list(STAT_NAMES),
        "datasets": continuous_draw_contracts,
        "replicate_archive": str(continuous_replicates_path),
        "replicate_archive_sha256": sha256_file(continuous_replicates_path),
    })
    # Damage point estimates remain explicitly separate from the continuous
    # pooled-statistics bootstrap; registered evaluator aggregation is retained.
    damage_pairs = []
    by_damage = {(row["dataset"], row["model"], row["metric_path"]): row for row in all_damage}
    for dataset in ("validation", "formal_test", "ncs360_all"):
        paths = sorted({key[2] for key in by_damage if key[0] == dataset})
        for metric_path in paths:
            left = by_damage.get((dataset, "V60", metric_path)); right = by_damage.get((dataset, "Shared", metric_path))
            if left and right:
                damage_pairs.append({
                    "dataset": dataset, "metric_path": metric_path,
                    "V60": left["value"], "Shared": right["value"],
                    "delta_V60_minus_Shared": float(left["value"]) - float(right["value"]),
                    "aggregation": left["aggregation"],
                    "ci_status": "NOT_RECOMPUTED_HERE_USE_REGISTERED_DAMAGE_BOOTSTRAP_ASSET",
                })
    atomic_csv(compare_dir / "v60_shared_paired_damage_comparison.csv", damage_pairs)
    atomic_json(ROOT / "PASS_P65_CONTINUOUS_PAIRED_BOOTSTRAP_COMPLETE.gate", {
        "gate": "PASS_P65_CONTINUOUS_PAIRED_BOOTSTRAP_COMPLETE", "created_at_utc": utc_now(),
        "replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED, "confidence": 0.95,
        "continuous_component_rows": len(paired_components), "continuous_family_rows": len(paired_families),
        "continuous_reaggregated_from_sufficient_statistics": True,
        "replicate_archive": str(continuous_replicates_path),
        "replicate_archive_sha256": sha256_file(continuous_replicates_path),
        "all360_stratified_cluster_units": {"fixed": "source_group_id", "variable_vf": "geometry_id", "cross_mesh": "physical_case_id"},
    })

    ncs_rows = []
    for model in ("V60", "Shared"):
        item = collected["ncs360_all"][model]
        ncs_rows.extend(ncs_subgroup_rows(model, item["groups"], item["metadata"], DATASETS["ncs360_all"]["reports"][model]))
    atomic_csv(ROOT / "06_ncs360/fixed200_metrics.csv", [row for row in ncs_rows if str(row["scope"]).startswith("fixed")])
    atomic_csv(ROOT / "06_ncs360/variable_vf140_metrics.csv", [row for row in ncs_rows if row["scope"] == "variable_vf140"])
    atomic_csv(ROOT / "06_ncs360/variable_vf14_geometry_metrics.csv", [row for row in ncs_rows if str(row["scope"]).startswith("geometry_")])
    atomic_csv(ROOT / "06_ncs360/crossmesh20_realized_state_metrics.csv", [row for row in ncs_rows if str(row["scope"]).startswith("crossmesh") or str(row["scope"]).startswith("case_")])

    matched_gate = MATCHED / "PASS_MATCHED_LOAD_DUAL_MODEL_CROSSMESH_ANALYSIS_COMPLETE.gate"
    if not matched_gate.is_file():
        raise FileNotFoundError(matched_gate)
    matched_files = [path for path in (
        MATCHED / "final_report.json", MATCHED / "matched_family_metrics.csv",
        MATCHED / "matched_v60_baseline_paired_metrics.csv", MATCHED / "matched_bootstrap_summary.csv",
    ) if path.is_file()]
    atomic_json(ROOT / "06_ncs360/matched_load_result_identity.json", {
        "role": "NCS_CROSS_MESH_SUPPLEMENTARY_ANALYSIS_NOT_A_FOURTH_PRIMARY_DATASET",
        "reevaluated_in_p65": False, "gate": {"path": str(matched_gate), "sha256": sha256_file(matched_gate)},
        "assets": [{"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in matched_files],
    })
    matched_summary = []
    for path in matched_files:
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    matched_summary.append({"source_file": str(path), **row})
    atomic_csv(ROOT / "06_ncs360/matched_load_result_summary.csv", matched_summary)

    legacy_rows = []
    legacy_master = LEGACY / "routing_comparison_master_table.csv"
    if legacy_master.is_file():
        with legacy_master.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                legacy_rows.append({
                    "old_source": str(legacy_master), "old_metric_name": row.get("metric", row.get("metric_name", "")),
                    "old_value": row.get("V60", row.get("v60", row.get("value", ""))),
                    "old_aggregation": "LEGACY_REGISTERED_SCOPE_SEE_SOURCE",
                    "new_value": "SEE_dual_model_pooled_component_metrics.csv",
                    "new_aggregation": "POOLED_FROM_ADDITIVE_SUFFICIENT_STATISTICS",
                    "absolute_difference": "NOT_DIRECTLY_COMPARABLE_UNLESS_SCOPE_AND_COMPONENT_MATCH",
                    "reason": "final contract separates pooled R2, group-macro R2, geometry-macro R2, Pearson r, pooled/macro AP, and realized/matched cross-mesh",
                    "scientific_impact": "prevents aggregation-label ambiguity; historical evidence is retained",
                    "superseded_status": "SUPERSEDED_BY_FINAL_POOLED_STATISTICS_CONTRACT",
                })
    atomic_csv(compare_dir / "legacy_metric_reconciliation.csv", legacy_rows)
    atomic_text(compare_dir / "legacy_claim_reconciliation.md", "# Legacy metric reconciliation\n\nHistorical results are retained as provenance and are not described as fabricated. Where aggregation labels differ, they are superseded by the final pooled-statistics contract. Pooled R², group-macro R², geometry-macro R², Pearson r, pooled AP, macro AP, realized-state cross-mesh and matched-load cross-mesh are distinct quantities.\n")

    report_dir = ROOT / "08_final_reports"; report_dir.mkdir(parents=True, exist_ok=True)
    evidence_rows = []
    for row in all_absolute:
        evidence_rows.append({
            "evidence_id": "P65_{}_{}_{}".format(row["dataset"], row["model"], row["component"]),
            "claim_scope": "ABSOLUTE_COMPONENT_PERFORMANCE", "dataset": row["dataset"], "model": row["model"],
            "family": row["family"], "component": row["component"], "metric": "pooled_conventional_r2",
            "point_estimate": row["pooled_conventional_r2"], "aggregation": "POOLED_FROM_ADDITIVE_SUFFICIENT_STATISTICS",
            "source_file": str(absolute_path), "source_sha256": sha256_file(absolute_path),
        })
    atomic_csv(report_dir / "FINAL_MANUSCRIPT_EVIDENCE_REGISTRY.csv", evidence_rows)
    claim_rows = [
        {"claim": "Both frozen models are evaluated on validation, formal test and all NCS360 groups.", "status": "SUPPORTED", "boundary": "single-seed fixed-budget parameter-matched comparison"},
        {"claim": "Representation effects are task-dependent.", "status": "SUPPORTED_ONLY_WHERE_PAIRED_CI_AND_POINT_ESTIMATE_AGREE", "boundary": "no universal superiority claim"},
        {"claim": "Matched-load and realized-state cross-mesh answer distinct questions.", "status": "SUPPORTED", "boundary": "matched-load is supplementary, not a fourth primary dataset"},
    ]
    atomic_csv(report_dir / "FINAL_CLAIM_EVIDENCE_MATRIX.csv", claim_rows)
    atomic_text(report_dir / "FINAL_PROHIBITED_CLAIMS.md", "# Prohibited claims\n\n- routing superiority\n- shared universal superiority\n- mesh invariance\n- cross-seed stability\n- exact SDV15 damage reconstruction\n- full UMAT history recovery\n- hardware-independent equivalence\n- real-time or Abaqus speedup\n")
    best = []
    for row in paired_families:
        if row["metric"] == "R2":
            best.append(row)
    atomic_text(report_dir / "FINAL_RESULTS_SUMMARY.md", "# Final P65 results summary\n\nThe authoritative absolute table contains 96 rows (2 frozen models × 3 primary datasets × 16 continuous components). All R² values are pooled conventional R² reconstructed from additive sufficient statistics. Representation effects are reported as task-dependent under a single-seed, fixed-budget, parameter-matched comparison. See `v60_shared_paired_family_comparison.csv` for point estimates and 2,000-replicate cluster-bootstrap intervals.\n")
    atomic_text(report_dir / "FINAL_METHODS_IDENTITY.md", "# Final methods identity\n\nPrediction used each model's frozen implementation with the common canonical physical adapter, target-free prediction construction, target-only evaluation, single CUDA FP32, batch size 1 and normalization depth 1. R² = 1 - SSE/SST was computed after pooling additive sufficient statistics over all valid nodes.\n")
    atomic_csv(report_dir / "FINAL_TABLE1_SOURCE.csv", all_family + best)
    atomic_csv(report_dir / "FINAL_FIGURE_SOURCE_DATA_INDEX.csv", [
        {"asset": "absolute_component_metrics", "path": str(absolute_path), "sha256": sha256_file(absolute_path)},
        {"asset": "paired_component_bootstrap", "path": str(compare_dir / "v60_shared_paired_component_comparison.csv"), "sha256": sha256_file(compare_dir / "v60_shared_paired_component_comparison.csv")},
        {"asset": "matched_load_identity", "path": str(ROOT / "06_ncs360/matched_load_result_identity.json"), "sha256": sha256_file(ROOT / "06_ncs360/matched_load_result_identity.json")},
    ])
    atomic_csv(report_dir / "FINAL_SUPPLEMENTARY_TABLE_INDEX.csv", [
        {"table": "96-row component table", "path": str(absolute_path)},
        {"table": "NCS subgroup component metrics", "path": str(ROOT / "06_ncs360")},
        {"table": "legacy reconciliation", "path": str(compare_dir / "legacy_metric_reconciliation.csv")},
    ])

    release = ROOT / "10_release"; release.mkdir(parents=True, exist_ok=True)
    result_files = [path for path in list(compare_dir.glob("*.csv")) + list(report_dir.glob("*")) + list((ROOT / "00_contract").glob("FINAL_*")) if path.is_file()]
    source_files = [path for path in result_files if path.suffix.lower() in (".csv", ".json", ".md")]
    provenance_files = [ROOT / "FINAL_PARENT_IDENTITY_REGISTRY.csv", ROOT / "FINAL_DEPENDENCY_CLOSURE.csv", ROOT / "run_manifest.json", ROOT / "environment_capture.json", ROOT / "disk_preflight.json"]
    write_zip(release / "paperThree_dual_model_final_results_v1.zip", result_files, ROOT)
    write_zip(release / "paperThree_dual_model_source_data_v1.zip", source_files, ROOT)
    write_zip(release / "paperThree_dual_model_provenance_v1.zip", [path for path in provenance_files if path.is_file()], ROOT)
    release_rows = []
    for path in sorted(release.glob("*.zip")):
        release_rows.append({"file": path.name, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    atomic_csv(release / "release_manifest.csv", release_rows)
    atomic_text(release / "release_sha256.txt", "".join("{}  {}\n".format(row["sha256"], row["file"]) for row in release_rows))
    atomic_json(ROOT / "PASS_P65_PRELIMINARY_RESULTS_PACKAGE_BUILT.gate", {
        "gate": "PASS_P65_PRELIMINARY_RESULTS_PACKAGE_BUILT", "created_at_utc": utc_now(),
        "release_files": len(release_rows), "release_manifest_sha256": sha256_file(release / "release_manifest.csv"),
        "scientific_retraining": False, "matched_load_reevaluation": False,
    })
    print(json.dumps({"status": "PASS", "component_rows": 96, "paired_component_rows": len(paired_components), "release": release_rows}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
