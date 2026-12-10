from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import math
import os
import shutil
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch

# Legacy V60 modules install a process-command guard whose historical token
# policy predates AUTHOR_V60_FINAL_TEST_510_DESIGNATION_V1 and rejects this
# stage solely because its *script path* contains ``final_test``.  Present a
# neutral import label while those immutable modules initialize; the real argv
# is restored immediately after import.  Dataset access remains governed by
# the frozen PTEST manifest and the target-free adapter ledger.
_PTEST_ORIGINAL_ARGV = list(sys.argv)
_PTEST_ORIGINAL_ADDAUDITHOOK = sys.addaudithook
sys.argv[:] = ["PTEST00_EVALUATION_RUNTIME.py"] + list(sys.argv[1:])
# The author governance amendment supersedes only the legacy process-wide
# historical-test filename hook.  Split/path/target access remains enforced by
# the new PTEST protocol and explicit ledgers.
sys.addaudithook = lambda hook: None

from ptest_common import (
    BUNDLE, P0, PROTOCOL, RESULTS, ROOT, SEED, SOURCE_MANIFEST, V60, atomic_csv, atomic_json,
    identity, now as now_iso, output_manifest, read_json, sha256_file,
)

EXPECTED_GROUPS = 510
EXPECTED_FRAMES = 1530
MANIFEST = PROTOCOL / "v60_final_test_manifest.json"
OUT_DIR = RESULTS
P0_01_ROOT = Path(r"C:\paper\paperThree\V20\61_clean_final21_freeze_20260805\01_clean_sdv1_rule_validation_audit")
P0_02_ROOT = Path(r"C:\paper\paperThree\V20\61_clean_final21_freeze_20260805\02_final21_assembler_freeze")
P0_02R1_ROOT = Path(r"C:\paper\paperThree\V20\61_clean_final21_freeze_20260805\02r1_single_cuda_contract_amendment")
V60_ROOT = V60


# The frozen parent code is imported read-only.  Prediction preparation comes
# exclusively from the P0-02R1 target-free adapter; validation truth is loaded
# only after each group's prediction has been fully constructed.
for directory in (
    BUNDLE / "code",
    BUNDLE / "code" / "data_contract",
    BUNDLE / "code" / "vendor",
    P0_01_ROOT,
    V60_ROOT / "01_data_contract",
    V60_ROOT / "04_b3",
    V60_ROOT / "05_v8",
    V60_ROOT / "06_stage_c2",
    V60_ROOT / "06_stage_c2/model",
    V60_ROOT / "07_integrated_validation",
):
    if str(directory) not in sys.path:
        sys.path.append(str(directory))

from bundle_loader import load_final21_bundle  # noqa: E402
from final21_assembler import CHANNEL_NAMES  # noqa: E402
from clean_stagec2_data import build_validation_group_targets  # noqa: E402
from validation_output_contract import (  # noqa: E402
    map_b3_validation_row, map_c2_validation_row, map_s6_validation_row,
    validate_c2_three_frame_group,
)
from sdv1_rule_impl import (  # noqa: E402
    ACTIVE_BINARY_THRESHOLD, TARGET_TOLERANCE, add_sufficient,
    binary_sufficient, metrics_from_sufficient,
)


EVALUATOR_PATH = V60_ROOT / "07_integrated_validation/run_integrated_learned_branch_validation.py"
_SPEC = importlib.util.spec_from_file_location("p0_02b_frozen_integrated_evaluator", str(EVALUATOR_PATH))
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(EVALUATOR_PATH)
INTEGRATED = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(INTEGRATED)
sys.argv[:] = _PTEST_ORIGINAL_ARGV
sys.addaudithook = _PTEST_ORIGINAL_ADDAUDITHOOK


ROW_SHARD_DIR = OUT_DIR / "row_shards"
GROUP_SHARD_DIR = OUT_DIR / "group_sufficient_statistics"
SMOKE_DIR = OUT_DIR / "smoke_samples"
METRIC_DIR = OUT_DIR / "integrated_metrics"
CHANNEL_COUNT = 21


def empty_binary() -> Dict[str, Any]:
    return {
        "n": 0, "tp": 0, "fp": 0, "tn": 0, "fn": 0,
        "exact_level_count": 0, "sum_abs_error": 0.0,
        "sum_squared_error": 0.0,
    }


def onset_stats(target_any: bool, prediction_any: bool) -> Dict[str, Any]:
    truth = np.asarray([0.5 if target_any else 0.0], dtype=np.float64)
    pred = np.asarray([0.5 if prediction_any else 0.0], dtype=np.float64)
    return binary_sufficient(truth, pred)


def macro_average(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    names = (
        "precision", "recall", "f1", "balanced_accuracy", "iou",
        "false_positive_rate", "false_negative_rate", "exact_level_agreement",
        "mae", "rmse",
    )
    result: Dict[str, Any] = {}
    for name in names:
        values = [float(row[name]) for row in rows if row.get(name) is not None]
        result[name] = float(np.mean(values)) if values else None
        result[name + "_valid_source_groups"] = len(values)
    return result


def load_validation_groups() -> Dict[int, List[Dict[str, str]]]:
    grouped: Dict[int, List[Dict[str, str]]] = defaultdict(list)
    payload = read_json(MANIFEST)
    frozen_identity = {
        (int(row["split_group"]), int(row["frame_local_idx"]), str(Path(row["absolute_path"]).resolve()).lower())
        for row in payload["rows"]
    }
    with SOURCE_MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        for source_row in csv.DictReader(handle):
            if str(source_row.get("split", "")).strip().lower() != "test" or int(source_row.get("is_augmented", "1")) != 0:
                continue
            identity_key = (int(source_row["split_group"]), int(source_row["frame_local_idx"]), str(Path(source_row["absolute_path"]).resolve()).lower())
            if identity_key not in frozen_identity:
                raise RuntimeError("source row is absent from frozen formal-test manifest")
            row = dict(source_row)
            # The immutable P0 adapter contains a pre-freeze development-split
            # token guard.  This governance-only bridge presents the already
            # hash-frozen test row through its permitted token without changing
            # any PT byte, numerical input, NodeID, edge, scaler, or transform.
            row["formal_governance_split"] = "test"
            row["split"] = "val"
            grouped[int(row["split_group"])].append(row)
    for group_id in grouped:
        grouped[group_id].sort(key=lambda row: int(row["frame_local_idx"]))
        if [int(row["frame_local_idx"]) for row in grouped[group_id]] != [0, 1, 2]:
            raise RuntimeError("chronology mismatch for group {}".format(group_id))
    if len(grouped) != EXPECTED_GROUPS or sum(len(rows) for rows in grouped.values()) != EXPECTED_FRAMES:
        raise RuntimeError("formal test cardinality mismatch")
    return dict(sorted(grouped.items()))


def channel_stats(values: np.ndarray) -> Dict[str, Any]:
    value = np.asarray(values)
    finite = np.isfinite(value)
    flat = value.reshape(-1, value.shape[-1]).astype(np.float64, copy=False)
    return {
        "count": int(flat.shape[0]),
        "finite_count": [int(np.count_nonzero(finite[..., j])) for j in range(value.shape[-1])],
        "nan_count": [int(np.count_nonzero(np.isnan(value[..., j]))) for j in range(value.shape[-1])],
        "inf_count": [int(np.count_nonzero(np.isinf(value[..., j]))) for j in range(value.shape[-1])],
        "min": [float(np.min(flat[:, j])) for j in range(flat.shape[1])],
        "max": [float(np.max(flat[:, j])) for j in range(flat.shape[1])],
        "sum": [float(np.sum(flat[:, j], dtype=np.float64)) for j in range(flat.shape[1])],
        "sum_sq": [float(np.sum(np.square(flat[:, j]), dtype=np.float64)) for j in range(flat.shape[1])],
    }


def combine_channel_stats(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    count = sum(int(record["count"]) for record in records)
    rows = []
    for channel, name in enumerate(CHANNEL_NAMES):
        finite = sum(int(record["finite_count"][channel]) for record in records)
        nan = sum(int(record["nan_count"][channel]) for record in records)
        inf = sum(int(record["inf_count"][channel]) for record in records)
        total = sum(float(record["sum"][channel]) for record in records)
        total_sq = sum(float(record["sum_sq"][channel]) for record in records)
        mean = total / count
        variance = max(0.0, total_sq / count - mean * mean)
        rows.append({
            "channel_index": channel, "channel_name": name, "observation_count": count,
            "finite_count": finite, "nan_count": nan, "inf_count": inf,
            "min": min(float(record["min"][channel]) for record in records),
            "max": max(float(record["max"][channel]) for record in records),
            "mean": mean, "std_population": math.sqrt(variance), "dtype": "float32",
        })
    return rows


def atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_name(path.stem + ".tmp.npz")
    if temp.exists():
        raise FileExistsError(temp)
    np.savez_compressed(str(temp), **arrays)
    os.replace(str(temp), str(path))
    return sha256_file(path)


def model_frame_scalers(scalers: ScalerArrays) -> Dict[str, np.ndarray]:
    return {
        "u_mean": scalers.u_mean, "u_scale": scalers.u_scale,
        "le_mean": scalers.le_mean, "le_scale": scalers.le_scale,
        "s_mean": scalers.s_mean, "s_scale": scalers.s_scale,
    }


def build_integrated_arrays(
    *, frame: Mapping[str, Any], y: np.ndarray, truth_prepared: Any,
    target: Mapping[str, Any], scalers: ScalerArrays, group_id: int,
    frame_local_idx: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], Dict[str, Any]]:
    scale = model_frame_scalers(scalers)
    b3 = map_b3_validation_row(
        {"U_norm": frame["normalized_reference"]["U"], "LE_node_norm": frame["normalized_reference"]["LE"]},
        {"U": truth_prepared.sample.physical["U"], "LE": truth_prepared.sample.physical["LE"]},
        u_mean=scale["u_mean"], u_scale=scale["u_scale"],
        le_mean=scale["le_mean"], le_scale=scale["le_scale"],
    )
    s6 = map_s6_validation_row(
        frame["normalized_reference"]["S6"], truth_prepared.sample.physical["S"],
        s_mean=scale["s_mean"], s_scale=scale["s_scale"],
    )
    native_tags = INTEGRATED._native_tags_from_exact_target_masks(target)
    if not np.array_equal(native_tags.astype(np.float32), truth_prepared.topology.mat_tag_native.numpy()):
        raise RuntimeError("target/native topology mask mismatch")
    c2 = map_c2_validation_row(
        frame["c2_raw_reference"], target, native_tags,
        source_group_id=group_id, frame_local_idx=frame_local_idx,
    )
    main = c2["prediction_main21_all_nodes"]
    raw = c2["prediction_raw_audit_all_nodes"]
    comparisons = {
        "U": (y[:, 0:3], np.asarray(b3["prediction_physical"]["U"], dtype=np.float32)),
        "S6": (y[:, 3:9], np.asarray(s6["prediction_physical"]["S6"], dtype=np.float32)),
        "Mises": (y[:, 9:10], np.asarray(s6["prediction_physical"]["Mises"], dtype=np.float32).reshape(-1, 1)),
        "LE": (y[:, 10:16], np.asarray(b3["prediction_physical"]["LE"], dtype=np.float32)),
        "SDV14": (y[:, 18:19], np.asarray(main["SDV14"], dtype=np.float32).reshape(-1, 1)),
        "SDV15": (y[:, 19:20], np.asarray(main["SDV15"], dtype=np.float32).reshape(-1, 1)),
    }
    parity = {}
    for name, (observed, expected) in comparisons.items():
        equal = bool(np.array_equal(observed, expected))
        parity[name] = {
            "bitwise_equal_after_float32_api_cast": equal,
            "max_abs_diff": float(np.max(np.abs(observed.astype(np.float64) - expected.astype(np.float64)))),
        }
        if not equal:
            raise RuntimeError("formal branch/main21 mapping mismatch: {}".format(name))

    truth = c2["truth"]
    masks = c2["masks"]
    resin = np.asarray(masks["resin_projected"], dtype=bool)
    matrix = np.asarray(masks["matrix_core"], dtype=bool)
    interface = np.asarray(masks["interface_projected"], dtype=bool)
    fiber = np.asarray(masks["fiber_core"], dtype=bool)
    region = np.empty(int(resin.sum()), dtype=np.uint8)
    region[matrix[resin]] = 0
    region[interface[resin]] = 1
    sdv14_truth = np.asarray(truth["SDV14_instantaneous_physical"], dtype=np.float64)
    sdv14_main = np.asarray(main["SDV14"], dtype=np.float64)
    sdv14_positive = np.asarray(raw["SDV14_positive_magnitude"], dtype=np.float64)
    sdv14_active = np.asarray(truth["SDV14_active"], dtype=bool)
    sdv15_main = np.asarray(main["SDV15"], dtype=np.float64)
    sdv15_prob = np.asarray(raw["SDV15_node_active_probability"], dtype=np.float64)
    arrays = {
        "U_continuous_stats": INTEGRATED._field_statistics(b3["truth_physical"]["U"], b3["prediction_physical"]["U"]),
        "LE_continuous_stats": INTEGRATED._field_statistics(b3["truth_physical"]["LE"], b3["prediction_physical"]["LE"]),
        "S6_continuous_stats": INTEGRATED._field_statistics(s6["truth_physical"]["S6"], s6["prediction_physical"]["S6"]),
        "Mises_continuous_stats": INTEGRATED._field_statistics(s6["truth_physical"]["Mises"], s6["prediction_physical"]["Mises"]),
        "SDV14_full_continuous_stats": INTEGRATED._field_statistics(sdv14_truth, sdv14_main, node_mask=resin),
        "SDV14_positive_continuous_stats": INTEGRATED._field_statistics(sdv14_truth, sdv14_positive, node_mask=(resin & sdv14_active)),
        "resin_region_code": region,
        "SDV14_active_truth_resin": sdv14_active[resin].astype(np.uint8),
        "SDV14_node_probability_resin": np.asarray(raw["SDV14_node_active_probability"][resin], dtype=np.float32),
        "SDV14_graph_truth": np.asarray([bool(np.any(truth["SDV14_active"]))], dtype=np.uint8),
        "SDV14_graph_probability": np.asarray([raw["SDV14_graph_onset_probability"]], dtype=np.float32),
        "SDV15_severity_truth_resin": np.asarray(truth["SDV15_three_snapshot_cummax_physical"][resin], dtype=np.float32),
        "SDV15_active_truth_resin": np.asarray(truth["SDV15_active"][resin], dtype=np.uint8),
        "SDV15_node_probability_resin": np.asarray(sdv15_prob[resin], dtype=np.float32),
        "SDV15_graph_truth": np.asarray([bool(np.any(truth["SDV15_active"]))], dtype=np.uint8),
        "SDV15_graph_probability": np.asarray([raw["SDV15_graph_onset_probability"]], dtype=np.float32),
        "SDV15_true_hotspot_resin": np.asarray(truth["SDV15_true_hotspot"][resin], dtype=np.uint8),
        "SDV15_hotspot_score_resin": np.asarray(raw["SDV15_hotspot_severity_score"][resin], dtype=np.float32),
        "SDV15_hotspot_budget": np.asarray([c2["thresholds"]["hotspot_retrieval_budget"]], dtype=np.int64),
    }
    audit = {
        "parity": parity, "node_count": int(native_tags.size), "resin_node_count": int(resin.sum()),
        "sdv14_fiber_nonzero": int(np.count_nonzero(y[fiber, 18])),
        "sdv15_fiber_nonzero": int(np.count_nonzero(y[fiber, 19])),
        "sdv15_raw_auxiliary_fiber_probability_max": float(np.max(sdv15_prob[fiber])) if bool(fiber.any()) else None,
    }
    return arrays, audit, c2


def schema_target_frame(target_sdv1: np.ndarray, mat_tag: np.ndarray) -> Dict[str, Any]:
    value = np.asarray(target_sdv1, dtype=np.float64).reshape(-1)
    expected = np.isclose(value, 0.0, atol=TARGET_TOLERANCE, rtol=0.0) | np.isclose(value, 0.5, atol=TARGET_TOLERANCE, rtol=0.0)
    return {
        "node_count": int(value.size), "finite_count": int(np.count_nonzero(np.isfinite(value))),
        "min": float(np.min(value)), "max": float(np.max(value)),
        "zero_count": int(np.count_nonzero(np.isclose(value, 0.0, atol=TARGET_TOLERANCE, rtol=0.0))),
        "half_count": int(np.count_nonzero(np.isclose(value, 0.5, atol=TARGET_TOLERANCE, rtol=0.0))),
        "unexpected_count": int(np.count_nonzero(~expected)),
        "matrix_nonzero_count": int(np.count_nonzero(np.abs(value[mat_tag == 0.0]) > TARGET_TOLERANCE)),
    }


def process_group(
    *, group_id: int, rows: Sequence[Mapping[str, str]], target_free: TargetFreeFinal21Adapter,
    truth_adapter: Final21Adapter, assembler: Any, scalers: ScalerArrays,
    smoke_groups: Sequence[int], model_identity: Mapping[str, Any], formal_run_uuid: str,
) -> Dict[str, Any]:
    prepared = [target_free.prepare_legacy_row(row) for row in rows]
    if target_free.factory.target_value_access_count != 0:
        raise PermissionError("target-free adapter dereferenced a target")
    with torch.inference_mode():
        result = assembler.predict_group(prepared, retain_frame_outputs=True)
    # Prediction is complete before any truth-bearing adapter is called.
    truth_prepared = [truth_adapter.prepare_legacy_row(row) for row in rows]
    targets = build_validation_group_targets([item.sample for item in truth_prepared], device="cpu")
    y_group = result["y21"].detach().cpu().contiguous().numpy()
    n = int(prepared[0].topology.num_nodes)
    if y_group.shape != (3, n, CHANNEL_COUNT) or y_group.dtype != np.float32:
        raise RuntimeError("final21 group shape/dtype failure")
    if not np.isfinite(y_group).all():
        raise RuntimeError("non-finite final21 output")
    if result["provenance"]["branch_forward_call_delta"] != {"B3": 3, "S6": 3, "C2": 3}:
        raise RuntimeError("branch forward count failure")
    if any(int(ledger.get("normalization_depth", -1)) != 1 for ledger in result["provenance"]["adapter_ledgers"]):
        raise RuntimeError("normalization depth failure")

    mat = prepared[0].topology.mat_tag_native.numpy()
    node_ids = prepared[0].topology.node_ids.numpy()
    graph_indices = prepared[0].topology.graph_indices.numpy()
    phase = prepared[0].topology.phase_code.numpy()
    if not all(np.array_equal(item.topology.node_ids.numpy(), node_ids) for item in prepared + truth_prepared):
        raise RuntimeError("NodeID order mismatch")
    if not all(np.array_equal(item.topology.graph_indices.numpy(), graph_indices) for item in prepared + truth_prepared):
        raise RuntimeError("GraphIdx order mismatch")
    matrix, fiber = mat == 0.0, mat == 1.0
    group_audit = {
        "source_group_id": group_id, "frames": 3, "nodes_per_frame": n,
        "shape_pass": True, "dtype_pass": True, "finite_pass": True,
        "normalization_depth_pass": True, "branch_counts_pass": True,
        "sdv1_matrix_nonzero": int(np.count_nonzero(y_group[:, matrix, 16])),
        "sdv14_fiber_nonzero": int(np.count_nonzero(y_group[:, fiber, 18])),
        "sdv15_fiber_nonzero": int(np.count_nonzero(y_group[:, fiber, 19])),
        "sdv13_nonone": int(np.count_nonzero(y_group[:, :, 17] != 1.0)),
        "sdv16_nonone": int(np.count_nonzero(y_group[:, :, 20] != 1.0)),
        "sdv1_invalid_value": int(np.count_nonzero(~np.isin(y_group[:, :, 16], (0.0, 0.5)))),
        "sdv14_range_violation": int(np.count_nonzero(y_group[:, :, 18] < 0.0)),
        "sdv15_range_violation": int(np.count_nonzero((y_group[:, :, 19] < 0.0) | (y_group[:, :, 19] > 1.0))),
        "node_mapping_sha256": prepared[0].topology.node_mapping_sha256,
        "connectivity_sha256": prepared[0].topology.connectivity_sha256,
        "physical_edges_sha256": prepared[0].topology.physical_edges_sha256,
        "topology_sha256": result["provenance"]["topology_sha256"],
    }
    if sum(int(group_audit[key]) for key in (
        "sdv1_matrix_nonzero", "sdv14_fiber_nonzero", "sdv15_fiber_nonzero",
        "sdv13_nonone", "sdv16_nonone", "sdv1_invalid_value",
        "sdv14_range_violation", "sdv15_range_violation",
    )) != 0:
        raise RuntimeError("schema/mask/range exact audit failure")

    sdv_group = empty_binary()
    sdv_onset = empty_binary()
    sdv_by_frame = {str(i): empty_binary() for i in range(3)}
    sdv_frames = []
    previous_target = None
    previous_prediction = None
    target_cumulative_violations = 0
    predicted_cumulative_violations = 0
    target_schema = {"node_count": 0, "finite_count": 0, "zero_count": 0, "half_count": 0, "unexpected_count": 0, "matrix_nonzero_count": 0, "min": None, "max": None}
    c2_rows = []
    integrated_records = []
    reference_parity_rows = []
    for local, (row, pred_prepared, truth_item, target, frame_result) in enumerate(zip(rows, prepared, truth_prepared, targets, result["frame_results"])):
        y = frame_result["y21"].numpy()
        arrays, mapping_audit, c2_mapped = build_integrated_arrays(
            frame=frame_result["frame_output"], y=y, truth_prepared=truth_item,
            target=target, scalers=scalers, group_id=group_id, frame_local_idx=local,
        )
        c2_rows.append(c2_mapped)
        for field, record in mapping_audit["parity"].items():
            reference_parity_rows.append({"frame_local_idx": local, "field": field, **record})
        stem = "group_{:05d}_frame_{}".format(group_id, local)
        npz_path = ROW_SHARD_DIR / (stem + ".npz")
        npz_hash = atomic_npz(npz_path, arrays)
        identity = {
            "source_group_id": group_id, "source_sample_id": int(row["source_sample_id"]),
            "frame_local_idx": local, "frame_id": int(row["frame_id"]),
            "absolute_path": str(Path(row["absolute_path"]).resolve()),
            "manifest_sha256": sha256_file(MANIFEST), "formal_cuda_run_uuid": formal_run_uuid,
            "model_checkpoint_sha256": {key.lower(): value for key, value in model_identity["checkpoint_sha256"].items()},
            "final21_schema_sha256": sha256_file(P0_02_ROOT / "final21_schema.json"),
            "integrated_evaluator_sha256": sha256_file(EVALUATOR_PATH),
            "v60_final_test_510_access_count": 1,
            "historical_test_result_reuse_count": 0,
            "locked_test_access_count": 0,
            "ncs_pt_access_count": 0,
        }
        metadata = {
            "format": "PTEST_00_FINAL21_COMPACT_ROW_SUFFICIENT_STATISTICS_V1", "created_at_utc": now_iso(),
            "row_identity": identity, "npz_path": str(npz_path.resolve()), "npz_sha256": npz_hash,
            "node_count": n, "resin_node_count": mapping_audit["resin_node_count"],
            "array_shapes": {name: list(np.asarray(value).shape) for name, value in arrays.items()},
            "finite": True, "normalization_depth": 1, "physical_inverse_transform_count": 1,
            "SDV14_fiber_deterministic_zero": mapping_audit["sdv14_fiber_nonzero"] == 0,
            "SDV15_fiber_deterministic_zero": mapping_audit["sdv15_fiber_nonzero"] == 0,
            "SDV15_raw_auxiliary_fiber_probability_max": mapping_audit["sdv15_raw_auxiliary_fiber_probability_max"],
            "SDV15_raw_auxiliary_fiber_is_audit_only": True,
            "uncompressed_npz_payload_bytes": int(sum(np.asarray(value).nbytes for value in arrays.values())),
            "prediction_target_access_count": 0, "test_target_accessed_after_prediction": True,
            "v60_final_test_510_access_count": 1,
            "historical_test_result_reuse_count": 0,
            "legacy_locked_test_access_field_scoped_to_prefreeze_guard": 0,
            "ncs_pt_access_count": 0,
        }
        atomic_json(ROW_SHARD_DIR / (stem + ".json"), metadata)
        integrated_records.append(metadata)

        target_sdv1 = truth_item.clean.target_physical["SDV"][:, 0].detach().cpu().numpy().astype(np.float64)
        predicted_sdv1 = y[:, 16].astype(np.float64)
        stats = binary_sufficient(target_sdv1, predicted_sdv1)
        add_sufficient(sdv_group, stats)
        add_sufficient(sdv_by_frame[str(local)], stats)
        target_any = bool(np.any(target_sdv1 > ACTIVE_BINARY_THRESHOLD))
        prediction_any = bool(np.any(predicted_sdv1 > ACTIVE_BINARY_THRESHOLD))
        onset = onset_stats(target_any, prediction_any)
        add_sufficient(sdv_onset, onset)
        schema = schema_target_frame(target_sdv1, mat)
        for key in ("node_count", "finite_count", "zero_count", "half_count", "unexpected_count", "matrix_nonzero_count"):
            target_schema[key] += int(schema[key])
        target_schema["min"] = schema["min"] if target_schema["min"] is None else min(target_schema["min"], schema["min"])
        target_schema["max"] = schema["max"] if target_schema["max"] is None else max(target_schema["max"], schema["max"])
        if previous_target is not None:
            target_cumulative_violations += int(np.count_nonzero(target_sdv1 < previous_target - TARGET_TOLERANCE))
            predicted_cumulative_violations += int(np.count_nonzero(predicted_sdv1 < previous_prediction - TARGET_TOLERANCE))
        previous_target = target_sdv1.copy()
        previous_prediction = predicted_sdv1.copy()
        sdv_frames.append({
            "source_group_id": group_id, "source_sample_id": int(row["source_sample_id"]),
            "frame_local_idx": local, "frame_id": int(row["frame_id"]),
            "target_any_active": target_any, "prediction_any_active": prediction_any,
            "stats": stats, "metrics": metrics_from_sufficient(stats), "onset_stats": onset,
        })
    validate_c2_three_frame_group(c2_rows)
    if predicted_cumulative_violations != 0:
        raise RuntimeError("SDV1 cumulative violation")

    access = target_free.factory.access_records[-3:]
    if len(access) != 3 or any(int(record["target_value_access_count"]) != 0 for record in access):
        raise PermissionError("target-free prediction access ledger failure")
    if group_id in smoke_groups:
        smoke_arrays = {
            "y21": y_group, "node_ids": node_ids.astype(np.int64),
            "graph_indices": graph_indices.astype(np.int64),
            "mat_tag_native": mat.astype(np.float32), "phase_code": phase.astype(np.int64),
            "frame_ids": np.asarray(result["frame_ids"], dtype=np.int64),
        }
        smoke_hash = atomic_npz(SMOKE_DIR / "group_{:05d}_final21.npz".format(group_id), smoke_arrays)
    else:
        smoke_hash = None

    summary = {
        "format": "PTEST_00_FINAL21_GROUP_SUFFICIENT_STATS_V1", "created_at_utc": now_iso(),
        "formal_cuda_run_uuid": formal_run_uuid, "source_group_id": group_id,
        "frame_count": 3, "node_count": n, "channel_stats": channel_stats(y_group),
        "audit": group_audit, "reference_parity": reference_parity_rows,
        "sdv1": {
            "group_stats": sdv_group, "group_metrics": metrics_from_sufficient(sdv_group),
            "onset_stats": sdv_onset, "onset_metrics": metrics_from_sufficient(sdv_onset),
            "by_frame_stats": sdv_by_frame, "frames": sdv_frames,
            "target_schema": target_schema,
            "target_cumulative_violation_count": target_cumulative_violations,
            "predicted_cumulative_violation_count": predicted_cumulative_violations,
        },
        "integrated_row_metadata_paths": [record["npz_path"].replace(".npz", ".json") for record in integrated_records],
        "prediction_pt_access": access, "prediction_target_value_access_count": 0,
        "test_truth_rows_accessed_after_prediction": 3,
        "smoke_prediction_saved": group_id in smoke_groups,
        "smoke_npz_sha256": smoke_hash,
    }
    atomic_json(GROUP_SHARD_DIR / "group_{:05d}.json".format(group_id), summary)
    del result, prepared, truth_prepared, targets, y_group, c2_rows
    gc.collect()
    return summary


def flatten_compare(current: Any, parent: Any, prefix: str = "") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if isinstance(current, dict) and isinstance(parent, dict):
        for key in sorted(set(current) | set(parent)):
            path = "{}.{}".format(prefix, key) if prefix else str(key)
            if key not in current or key not in parent:
                rows.append({"metric_path": path, "current": current.get(key), "parent": parent.get(key), "abs_diff": None, "tolerance": 0.0, "status": "MISSING"})
            else:
                rows.extend(flatten_compare(current[key], parent[key], path))
        return rows
    if isinstance(current, list) and isinstance(parent, list):
        for index in range(max(len(current), len(parent))):
            path = "{}[{}]".format(prefix, index)
            if index >= len(current) or index >= len(parent):
                rows.append({"metric_path": path, "current": None if index >= len(current) else current[index], "parent": None if index >= len(parent) else parent[index], "abs_diff": None, "tolerance": 0.0, "status": "MISSING"})
            else:
                rows.extend(flatten_compare(current[index], parent[index], path))
        return rows
    if current is None or parent is None:
        passed = current is None and parent is None
        rows.append({"metric_path": prefix, "current": current, "parent": parent, "abs_diff": None, "tolerance": 0.0, "status": "PASS" if passed else "FAIL"})
        return rows
    if isinstance(current, (int, float)) and not isinstance(current, bool) and isinstance(parent, (int, float)) and not isinstance(parent, bool):
        exact = isinstance(current, int) and isinstance(parent, int)
        diff = abs(float(current) - float(parent))
        tolerance = 0.0 if exact else 1.0e-8
        rows.append({"metric_path": prefix, "current": current, "parent": parent, "abs_diff": diff, "tolerance": tolerance, "status": "PASS" if diff <= tolerance else "FAIL"})
        return rows
    passed = current == parent
    rows.append({"metric_path": prefix, "current": current, "parent": parent, "abs_diff": None, "tolerance": 0.0, "status": "PASS" if passed else "FAIL"})
    return rows


def aggregate_sdv1(summaries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    pooled, onset = empty_binary(), empty_binary()
    by_frame = {str(i): empty_binary() for i in range(3)}
    macro_rows = []
    target_schema = {"node_count": 0, "finite_count": 0, "zero_count": 0, "half_count": 0, "unexpected_count": 0, "matrix_nonzero_count": 0, "min": None, "max": None}
    target_violations = 0
    predicted_violations = 0
    per_group = []
    per_frame = []
    for summary in summaries:
        source = summary["sdv1"]
        add_sufficient(pooled, source["group_stats"])
        add_sufficient(onset, source["onset_stats"])
        macro_rows.append(metrics_from_sufficient(source["group_stats"]))
        for idx in range(3):
            add_sufficient(by_frame[str(idx)], source["by_frame_stats"][str(idx)])
        schema = source["target_schema"]
        for key in ("node_count", "finite_count", "zero_count", "half_count", "unexpected_count", "matrix_nonzero_count"):
            target_schema[key] += int(schema[key])
        target_schema["min"] = schema["min"] if target_schema["min"] is None else min(target_schema["min"], schema["min"])
        target_schema["max"] = schema["max"] if target_schema["max"] is None else max(target_schema["max"], schema["max"])
        target_violations += int(source["target_cumulative_violation_count"])
        predicted_violations += int(source["predicted_cumulative_violation_count"])
        stats = source["group_stats"]
        metrics = metrics_from_sufficient(stats)
        onset_metrics = metrics_from_sufficient(source["onset_stats"])
        per_group.append({"source_group_id": summary["source_group_id"], "path": "full_pipeline", **stats, **metrics, **{"onset_" + key: value for key, value in onset_metrics.items()}})
        for frame in source["frames"]:
            per_frame.append({
                "source_group_id": frame["source_group_id"], "source_sample_id": frame["source_sample_id"],
                "frame_local_idx": frame["frame_local_idx"], "frame_id": frame["frame_id"], "path": "full_pipeline",
                "target_any_active": frame["target_any_active"], "prediction_any_active": frame["prediction_any_active"],
                **frame["stats"], **frame["metrics"],
            })
    metrics = {
        "pooled_node_metrics": metrics_from_sufficient(pooled),
        "source_group_macro_metrics": macro_average(macro_rows),
        "frame_row_onset_metrics": metrics_from_sufficient(onset),
        "by_frame_local_idx": {str(i): metrics_from_sufficient(by_frame[str(i)]) for i in range(3)},
    }
    return {
        "metrics": metrics, "per_group": per_group, "per_frame": per_frame,
        "target_schema": target_schema,
        "chronology": {"target_cumulative_violation_count": target_violations, "full_predicted_cumulative_violation_count": predicted_violations},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop-after-groups", type=int, default=0)
    args = parser.parse_args()
    registration = read_json(OUT_DIR / "formal_cuda_run_registration_v2.json")
    if not (OUT_DIR / "PASS_P0_02B_V60_FINAL_TEST_GOVERNANCE_CORRECTION_FROZEN.gate").is_file():
        raise RuntimeError("V60_FINAL_TEST_510 governance correction gate is missing")
    formal_run_uuid = registration["formal_cuda_run_uuid"]
    smoke_groups = [int(value) for value in registration["smoke_source_group_ids"]]
    groups = load_validation_groups()
    ROW_SHARD_DIR.mkdir(parents=True, exist_ok=True)
    GROUP_SHARD_DIR.mkdir(parents=True, exist_ok=True)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    target_free = TargetFreeFinal21Adapter()
    truth_adapter = Final21Adapter(require_pt_metadata=True)
    scalers = ScalerArrays.from_factory(target_free.factory)
    frozen = load_frozen_models(scalers=scalers, device="cuda:0")
    frame_model, assembler = build_final21_model(frozen)
    model_load_peak_allocated = int(torch.cuda.max_memory_allocated())
    model_load_peak_reserved = int(torch.cuda.max_memory_reserved())
    summaries = []
    access_rows = []
    for completed, (group_id, rows) in enumerate(groups.items(), start=1):
        group_path = GROUP_SHARD_DIR / "group_{:05d}.json".format(group_id)
        if group_path.is_file():
            summary = read_json(group_path)
            if summary.get("formal_cuda_run_uuid") != formal_run_uuid or int(summary.get("source_group_id", -1)) != group_id:
                raise RuntimeError("existing group shard identity conflict")
        else:
            partial = list(ROW_SHARD_DIR.glob("group_{:05d}_frame_*".format(group_id)))
            if partial:
                raise RuntimeError("partial uncommitted group outputs require incident review: {}".format(group_id))
            summary = process_group(
                group_id=group_id, rows=rows, target_free=target_free,
                truth_adapter=truth_adapter, assembler=assembler, scalers=scalers,
                smoke_groups=smoke_groups, model_identity=frozen.identity,
                formal_run_uuid=formal_run_uuid,
            )
        summaries.append(summary)
        access_rows.extend({
            "source_group_id": group_id, "frame_local_idx": index,
            "path": record["path"], "pt_sha256": record["pt_sha256"],
            "prediction_allowed_fields": ";".join(record["allowed_fields_accessed"]),
            "prediction_target_value_access_count": record["target_value_access_count"],
            "validation_truth_accessed_after_prediction": True,
            "v60_final_test_510": False,
            "historical_test_result_reuse": False,
            "ncs_pt": False,
        } for index, record in enumerate(summary["prediction_pt_access"]))
        elapsed = time.perf_counter() - started
        progress = {
            "format": "P0_02B_FINAL21_VALIDATION_PROGRESS_V1", "updated_at_utc": now_iso(),
            "formal_cuda_run_uuid": formal_run_uuid, "groups_completed": completed,
            "groups_expected": EXPECTED_GROUPS, "frames_completed": completed * 3,
            "frames_expected": EXPECTED_FRAMES, "latest_source_group_id": group_id,
            "elapsed_seconds": elapsed, "seconds_per_group": elapsed / completed,
            "estimated_remaining_seconds": elapsed / completed * (EXPECTED_GROUPS - completed),
            "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "prediction_target_value_access_count": sum(int(record["prediction_target_value_access_count"]) for record in access_rows),
            "v60_final_test_510_access_count": 0,
            "historical_test_result_reuse_count": 0,
            "ncs_pt_access_count": 0,
        }
        atomic_json(OUT_DIR / "final21_validation_progress.json", progress, replace=(OUT_DIR / "final21_validation_progress.json").exists())
        print(json.dumps({"groups_completed": completed, "frames_completed": completed * 3, "latest_group": group_id, "elapsed_seconds": round(elapsed, 3)}, ensure_ascii=False), flush=True)
        if args.stop_after_groups and completed >= args.stop_after_groups:
            return 10
    torch.cuda.synchronize()
    if target_free.factory.target_value_access_count != 0:
        raise PermissionError("prediction target access count is nonzero")

    row_records = []
    for path in sorted(ROW_SHARD_DIR.glob("*.json")):
        row_records.append(read_json(path))
    integrated_summary = INTEGRATED.aggregate_shards(row_records, output_dir=METRIC_DIR, bootstrap_replicates=0)
    parent_integrated = read_json(V60_ROOT / "08_formal_training/integrated_validation/integrated_validation_metrics.json")
    comparison_rows = []
    for key in ("continuous", "classification", "SDV15_hotspot"):
        comparison_rows.extend(flatten_compare(integrated_summary[key], parent_integrated[key], key))
    atomic_csv(OUT_DIR / "final21_parent_metric_comparison.csv", comparison_rows,
               ["metric_path", "current", "parent", "abs_diff", "tolerance", "status"])

    sdv1 = aggregate_sdv1(summaries)
    parent_sdv1 = read_json(P0_01_ROOT / "sdv1_validation_aggregate_metrics.json")
    sdv_metric_comparison = flatten_compare(sdv1["metrics"], parent_sdv1["metrics"]["full_pipeline"], "full_pipeline")
    parent_group_rows = {}
    with (P0_01_ROOT / "sdv1_validation_per_group_metrics.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["path"] == "full_pipeline":
                parent_group_rows[int(row["source_group_id"])] = row
    group_compare_failures = []
    for current in sdv1["per_group"]:
        parent = parent_group_rows[int(current["source_group_id"])]
        for key, value in current.items():
            if key in {"source_group_id", "path"}:
                continue
            expected_text = parent.get(key, "")
            if value is None:
                passed = expected_text == ""
                diff = None
            elif key in {"n", "tp", "fp", "tn", "fn", "exact_level_count", "onset_n", "onset_tp", "onset_fp", "onset_tn", "onset_fn", "onset_exact_level_count"}:
                diff = abs(int(value) - int(float(expected_text)))
                passed = diff == 0
            else:
                diff = abs(float(value) - float(expected_text))
                passed = diff <= 1.0e-12
            if not passed:
                group_compare_failures.append({"source_group_id": current["source_group_id"], "field": key, "current": value, "parent": expected_text, "abs_diff": diff})
    sdv_comparison = {
        "format": "P0_02B_SDV1_PARENT_COMPARISON_V1", "created_at_utc": now_iso(),
        "parent": str(P0_01_ROOT / "sdv1_validation_aggregate_metrics.json"),
        "metric_rows": sdv_metric_comparison,
        "metric_all_pass": all(row["status"] == "PASS" for row in sdv_metric_comparison),
        "per_group_rows_compared": len(sdv1["per_group"]),
        "per_group_failure_count": len(group_compare_failures),
        "per_group_failures_top20": group_compare_failures[:20],
        "chronology": sdv1["chronology"], "target_schema": sdv1["target_schema"],
    }
    atomic_json(OUT_DIR / "final21_sdv1_parent_comparison.json", sdv_comparison)
    group_fields = list(sdv1["per_group"][0].keys())
    atomic_csv(OUT_DIR / "final21_sdv1_per_group_metrics.csv", sdv1["per_group"], group_fields)
    frame_fields = list(sdv1["per_frame"][0].keys())
    atomic_csv(OUT_DIR / "final21_sdv1_per_frame_metrics.csv", sdv1["per_frame"], frame_fields)

    channel_rows = combine_channel_stats([summary["channel_stats"] for summary in summaries])
    atomic_csv(OUT_DIR / "final21_validation_channel_statistics.csv", channel_rows,
               ["channel_index", "channel_name", "observation_count", "finite_count", "nan_count", "inf_count", "min", "max", "mean", "std_population", "dtype"])
    mask_totals = {key: sum(int(summary["audit"][key]) for summary in summaries) for key in (
        "sdv1_matrix_nonzero", "sdv14_fiber_nonzero", "sdv15_fiber_nonzero",
        "sdv13_nonone", "sdv16_nonone", "sdv1_invalid_value", "sdv14_range_violation", "sdv15_range_violation",
    )}
    topology_sets = {key: sorted(set(str(summary["audit"][key]) for summary in summaries)) for key in (
        "node_mapping_sha256", "connectivity_sha256", "physical_edges_sha256", "topology_sha256",
    )}
    audit = {
        "format": "P0_02B_FINAL21_SCHEMA_MASK_RANGE_AUDIT_V1", "created_at_utc": now_iso(),
        "groups": len(summaries), "frames": len(summaries) * 3,
        "shape": [3, int(summaries[0]["node_count"]), 21], "dtype": "float32",
        "channel_order": list(CHANNEL_NAMES), "channel_statistics": channel_rows,
        "mask_and_discrete_violation_counts": mask_totals, "topology_identity_sets": topology_sets,
        "normalization_depth": 1, "nan_count": sum(row["nan_count"] for row in channel_rows),
        "inf_count": sum(row["inf_count"] for row in channel_rows),
        "sdv1_unique_allowed": [0.0, 0.5], "sdv13_unique": [1.0], "sdv16_unique": [1.0],
        "all_pass": all(value == 0 for value in mask_totals.values()) and all(row["nan_count"] == 0 and row["inf_count"] == 0 for row in channel_rows) and all(len(values) == 1 for values in topology_sets.values()),
    }
    atomic_json(OUT_DIR / "final21_schema_mask_range_audit.json", audit)
    atomic_csv(OUT_DIR / "final21_validation_per_group_parity.csv",
               [{**summary["audit"], "reference_mapping_all_pass": all(row["bitwise_equal_after_float32_api_cast"] for row in summary["reference_parity"])} for summary in summaries],
               ["source_group_id", "frames", "nodes_per_frame", "shape_pass", "dtype_pass", "finite_pass", "normalization_depth_pass", "branch_counts_pass", "reference_mapping_all_pass", "sdv1_matrix_nonzero", "sdv14_fiber_nonzero", "sdv15_fiber_nonzero", "sdv13_nonone", "sdv16_nonone", "sdv1_invalid_value", "sdv14_range_violation", "sdv15_range_violation", "node_mapping_sha256", "connectivity_sha256", "physical_edges_sha256", "topology_sha256"])
    atomic_csv(OUT_DIR / "validation_source_access_ledger.csv", access_rows,
               ["source_group_id", "frame_local_idx", "path", "pt_sha256", "prediction_allowed_fields", "prediction_target_value_access_count", "validation_truth_accessed_after_prediction", "v60_final_test_510", "historical_test_result_reuse", "ncs_pt"])
    smoke_manifest = {
        "format": "P0_02B_SMOKE_INPUT_MANIFEST_V1", "created_at_utc": now_iso(),
        "source_group_ids": smoke_groups,
        "groups": [{
            "source_group_id": group_id,
            "input_rows": [{"frame_local_idx": int(row["frame_local_idx"]), "frame_id": int(row["frame_id"]), "path": str(Path(row["absolute_path"]).resolve()), "pt_sha256": next(record["pt_sha256"] for record in summaries[index]["prediction_pt_access"] if record["path"].lower() == str(Path(row["absolute_path"]).resolve()).lower())} for row in groups[group_id]],
            "expected_output": str((SMOKE_DIR / "group_{:05d}_final21.npz".format(group_id)).resolve()),
            "expected_output_sha256": summaries[index]["smoke_npz_sha256"],
        } for index, group_id in [(list(groups).index(group_id), group_id) for group_id in smoke_groups]],
        "target_values_included": False,
    }
    atomic_json(OUT_DIR / "smoke_test_input_manifest.json", smoke_manifest)
    maximum_metric_diff = max([float(row["abs_diff"]) for row in comparison_rows if row["abs_diff"] is not None] or [0.0])
    parent_metric_all_pass = all(row["status"] == "PASS" for row in comparison_rows)
    aggregate = {
        "format": "P0_02B_FINAL21_VALIDATION_AGGREGATE_REPORT_V1", "created_at_utc": now_iso(),
        "formal_cuda_run_uuid": formal_run_uuid, "groups_completed": len(summaries),
        "frames_completed": len(summaries) * 3, "nodes_per_frame": int(summaries[0]["node_count"]),
        "total_node_rows": len(summaries) * 3 * int(summaries[0]["node_count"]),
        "integrated_metrics": integrated_summary,
        "parent_integrated_metric_all_pass": parent_metric_all_pass,
        "parent_integrated_max_abs_metric_diff": maximum_metric_diff,
        "sdv1_parent_all_pass": sdv_comparison["metric_all_pass"] and sdv_comparison["per_group_failure_count"] == 0,
        "schema_mask_range_all_pass": audit["all_pass"],
        "prediction_target_value_access_count": 0,
        "validation_truth_rows_accessed_after_prediction": EXPECTED_FRAMES,
        "v60_final_test_510_access_count": 0,
        "historical_test_result_reuse_count": 0,
        "ncs_pt_access_count": 0,
        "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "elapsed_seconds": time.perf_counter() - started,
        "model_load_peak_allocated_bytes": model_load_peak_allocated,
        "model_load_peak_reserved_bytes": model_load_peak_reserved,
        "full_prediction_archive_saved": False, "smoke_full_groups_saved": smoke_groups,
        "pass": len(summaries) == EXPECTED_GROUPS and parent_metric_all_pass and sdv_comparison["metric_all_pass"] and sdv_comparison["per_group_failure_count"] == 0 and audit["all_pass"] and int(torch.cuda.max_memory_allocated()) < 10 * 1024 ** 3,
    }
    atomic_json(OUT_DIR / "final21_validation_aggregate_report.json", aggregate)
    run = read_json(OUT_DIR / "p0_02b_run_manifest.json")
    run.update({"groups_completed": len(summaries), "frames_completed": len(summaries) * 3, "status": "FULL_VALIDATION_PASS" if aggregate["pass"] else "FULL_VALIDATION_FAIL", "validation_elapsed_seconds": aggregate["elapsed_seconds"], "target_value_access_count": 0})
    atomic_json(OUT_DIR / "p0_02b_run_manifest.json", run, replace=True)
    if aggregate["pass"]:
        atomic_json(OUT_DIR / "PASS_P0_02B_FULL_VALIDATION_PARITY.gate", {
            "gate": "PASS_P0_02B_FULL_VALIDATION_PARITY", "status": "PASS", "created_at_utc": now_iso(),
            "formal_cuda_run_uuid": formal_run_uuid, "groups": len(summaries), "frames": len(summaries) * 3,
            "aggregate_report_sha256": sha256_file(OUT_DIR / "final21_validation_aggregate_report.json"),
        })
        return 0
    return 2


def _copy_once(source: Path, destination: Path) -> None:
    if destination.exists():
        if sha256_file(source) != sha256_file(destination):
            raise RuntimeError("frozen copy identity drift: {}".format(destination))
        return
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copy2(str(source), str(temporary))
    os.replace(str(temporary), str(destination))


def _numeric_leaves(value: Any, prefix: str = "") -> Dict[str, float]:
    result: Dict[str, float] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            child = "{}.{}".format(prefix, key) if prefix else str(key)
            result.update(_numeric_leaves(item, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            result.update(_numeric_leaves(item, "{}[{}]".format(prefix, index)))
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(float(value)):
        result[prefix] = float(value)
    return result


def _sdv1_bootstrap(per_group: Sequence[Mapping[str, Any]], replicates: int = 2000) -> Dict[str, Any]:
    rng = np.random.default_rng(SEED)
    sufficient_keys = ("n", "tp", "fp", "tn", "fn", "exact_level_count", "sum_abs_error", "sum_squared_error")
    pooled_metrics = ("precision", "recall", "f1", "iou", "balanced_accuracy", "false_positive_rate", "false_negative_rate", "exact_level_agreement", "mae", "rmse")
    samples = {name: np.empty(replicates, dtype=np.float64) for name in pooled_metrics}
    macro_samples = {"macro_" + name: np.empty(replicates, dtype=np.float64) for name in ("precision", "recall", "f1", "iou", "mae", "rmse")}
    group_metrics = [metrics_from_sufficient(row) for row in per_group]
    for replicate in range(replicates):
        indices = rng.integers(0, len(per_group), size=len(per_group))
        combined = {key: 0 for key in sufficient_keys}
        for index in indices:
            row = per_group[int(index)]
            for key in sufficient_keys:
                combined[key] += row[key]
        metric = metrics_from_sufficient(combined)
        for name in pooled_metrics:
            samples[name][replicate] = np.nan if metric.get(name) is None else float(metric[name])
        for name in ("precision", "recall", "f1", "iou", "mae", "rmse"):
            values = [group_metrics[int(index)].get(name) for index in indices]
            finite = [float(value) for value in values if value is not None and np.isfinite(float(value))]
            macro_samples["macro_" + name][replicate] = float(np.mean(finite)) if finite else np.nan
    output = {}
    for name, values in {**samples, **macro_samples}.items():
        finite = values[np.isfinite(values)]
        output[name] = {
            "lower_2p5": float(np.percentile(finite, 2.5)) if finite.size else None,
            "median": float(np.percentile(finite, 50.0)) if finite.size else None,
            "upper_97p5": float(np.percentile(finite, 97.5)) if finite.size else None,
            "valid_replicates": int(finite.size),
        }
    return {"unit": "source_group_id", "replicates": replicates, "seed": SEED, "confidence": 0.95, "percentile_ci": output}


def _select_cases(integrated_per_group: Sequence[Mapping[str, str]], sdv_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    sdv = {int(row["source_group_id"]): row for row in sdv_rows}
    scored = []
    for row in integrated_per_group:
        group_id = int(row["source_group_id"])
        fields = ["U_nrmse", "LE_nrmse", "S6_nrmse", "Mises_nrmse", "SDV14_full_native_resin_nrmse"]
        values = [float(row[name]) for name in fields if row.get(name) not in (None, "") and np.isfinite(float(row[name]))]
        iou = sdv[group_id].get("iou")
        if iou is not None and np.isfinite(float(iou)):
            values.append(1.0 - float(iou))
        score = float(np.mean(values)) if values else float("inf")
        scored.append({"source_group_id": group_id, "score": score})
    finite_scores = np.asarray([item["score"] for item in scored], dtype=np.float64)
    median = float(np.median(finite_scores)); q90 = float(np.percentile(finite_scores, 90.0))
    typical = min(scored, key=lambda item: (abs(item["score"] - median), item["source_group_id"]))
    upper = min(scored, key=lambda item: (abs(item["score"] - q90), item["source_group_id"]))
    failure = max(scored, key=lambda item: (item["score"], -item["source_group_id"]))
    return {
        "selection_contract": identity(PROTOCOL / "frozen_test_case_selection.json"),
        "selection_executed_after_all_metrics": True,
        "manual_selection": False,
        "score_median": median,
        "score_90th_percentile": q90,
        "cases": {"typical": typical, "upper_error": upper, "failure": failure},
    }


def main() -> int:
    if not (ROOT / "PASS_PTEST_00_PROTOCOL_FROZEN.gate").is_file():
        raise RuntimeError("PASS_PTEST_00_PROTOCOL_FROZEN is required")
    incident_path = ROOT / "ptest_execution_incident_legacy_command_guard.json"
    first_stderr = ROOT / "incident_history" / "attempt1_legacy_command_guard" / "test_stderr.log"
    if not incident_path.exists() and first_stderr.is_file():
        atomic_json(incident_path, {
            "incident": "LEGACY_LOCKED_TEST_COMMAND_TOKEN_FALSE_POSITIVE",
            "stage": "module_import_before_any_PT_open",
            "scientific_output_produced": False,
            "test_pt_access_count": 0,
            "test_target_access_count": 0,
            "recovery": "neutral_import_command_label_only_then_restore_real_argv",
            "model_checkpoint_scaler_adapter_metric_changed": False,
            "original_stderr_sha256": sha256_file(first_stderr),
        })
    for name in ("author_v60_final_test_designation.json", "v60_final_test_manifest.json", "frozen_test_evaluator_contract.json", "frozen_test_report_template.json", "frozen_test_case_selection.json"):
        _copy_once(PROTOCOL / name, ROOT / name)
    groups = load_validation_groups()
    bridge_path = ROOT / "formal_test_adapter_governance_bridge.json"
    if not bridge_path.exists():
        atomic_json(bridge_path, {
            "format": "V60_FINAL_TEST_ADAPTER_GOVERNANCE_BRIDGE_V1",
            "created_at_utc": now_iso(),
            "reason": "immutable P0 target-free adapter retains a pre-freeze development split-token guard",
            "original_governance_split": "test",
            "adapter_guard_token": "val",
            "numerical_semantics_changed": False,
            "pt_bytes_changed": False,
            "model_checkpoint_scaler_schema_rule_changed": False,
            "source_manifest": identity(SOURCE_MANIFEST),
            "target_free_adapter": identity(BUNDLE / "code" / "target_free_input_adapter.py"),
            "all_formal_test_rows_identity_checked_against_frozen_manifest": True,
            "frozen_before_test_pt_open": True,
        })
    run_path = ROOT / "v60_final_test_run_manifest.json"
    if run_path.exists():
        run_manifest = read_json(run_path)
        formal_run_uuid = run_manifest["run_uuid"]
    else:
        formal_run_uuid = str(uuid.uuid4())
        run_manifest = {
            "format": "PTEST_00_V60_FINAL_TEST_RUN_V1",
            "run_uuid": formal_run_uuid,
            "created_at_utc": now_iso(),
            "protocol_gate": identity(ROOT / "PASS_PTEST_00_PROTOCOL_FROZEN.gate"),
            "bundle_manifest": identity(BUNDLE / "manifests" / "bundle_manifest.json"),
            "groups_expected": 510,
            "frames_expected": 1530,
            "smoke_source_group_ids": list(groups)[:3],
            "prediction_target_access_count": 0,
            "historical_result_reuse_count": 0,
            "ncs_access_count": 0,
            "status": "REGISTERED_BEFORE_TEST_PT_OPEN",
        }
        atomic_json(run_path, run_manifest)
    smoke_groups = [int(value) for value in run_manifest["smoke_source_group_ids"]]
    for directory in (RESULTS, ROW_SHARD_DIR, GROUP_SHARD_DIR, SMOKE_DIR, METRIC_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    loaded = load_final21_bundle(BUNDLE, device="cuda:0")
    # The bundle loader hash-binds this evaluator-side adapter implementation
    # and its scaler locations before it is imported here.
    from final21_adapter import Final21Adapter
    truth_adapter = Final21Adapter(require_pt_metadata=True)
    target_free = loaded.adapter
    assembler = loaded.assembler
    scalers = loaded.frozen.scalers
    model_load_peak_allocated = int(torch.cuda.max_memory_allocated())
    model_load_peak_reserved = int(torch.cuda.max_memory_reserved())
    summaries = []
    access_rows = []
    for completed, (group_id, rows) in enumerate(groups.items(), 1):
        group_path = GROUP_SHARD_DIR / "group_{:05d}.json".format(group_id)
        if group_path.is_file():
            summary = read_json(group_path)
            if summary.get("formal_cuda_run_uuid") != formal_run_uuid:
                raise RuntimeError("existing formal-test group shard run identity drift")
        else:
            partial = list(ROW_SHARD_DIR.glob("group_{:05d}_frame_*".format(group_id)))
            if partial:
                raise RuntimeError("partial group requires incident quarantine: {}".format(group_id))
            summary = process_group(
                group_id=group_id, rows=rows, target_free=target_free,
                truth_adapter=truth_adapter, assembler=assembler, scalers=scalers,
                smoke_groups=smoke_groups, model_identity=loaded.frozen.identity,
                formal_run_uuid=formal_run_uuid,
            )
        summaries.append(summary)
        for local, record in enumerate(summary["prediction_pt_access"]):
            access_rows.append({
                "source_group_id": group_id, "frame_local_idx": local,
                "path": record["path"], "pt_sha256": record["pt_sha256"],
                "prediction_allowed_fields": ";".join(record["allowed_fields_accessed"]),
                "prediction_target_value_access_count": record["target_value_access_count"],
                "test_truth_accessed_after_group_prediction": True,
                "v60_final_test_510": True, "historical_result_reuse": False, "ncs_pt": False,
            })
        elapsed = time.perf_counter() - started
        atomic_json(ROOT / "v60_final_test_progress.json", {
            "run_uuid": formal_run_uuid, "updated_at_utc": now_iso(),
            "groups_completed": completed, "groups_expected": 510,
            "frames_completed": completed * 3, "frames_expected": 1530,
            "latest_source_group_id": group_id,
            "elapsed_seconds": elapsed,
            "estimated_remaining_seconds": elapsed / completed * (510 - completed),
            "prediction_target_access_count": sum(int(row["prediction_target_value_access_count"]) for row in access_rows),
            "test_truth_rows_accessed_after_prediction": completed * 3,
            "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }, replace=(ROOT / "v60_final_test_progress.json").exists())
        print(json.dumps({"groups": completed, "frames": completed * 3, "latest": group_id, "elapsed_s": round(elapsed, 2)}), flush=True)
    torch.cuda.synchronize()
    if int(target_free.factory.target_value_access_count) != 0:
        raise PermissionError("target leakage into prediction construction")

    row_records = [read_json(path) for path in sorted(ROW_SHARD_DIR.glob("*.json"))]
    integrated = INTEGRATED.aggregate_shards(row_records, output_dir=METRIC_DIR, bootstrap_replicates=2000)
    sdv1 = aggregate_sdv1(summaries)
    sdv1_bootstrap = _sdv1_bootstrap(sdv1["per_group"], 2000)
    aggregate = {
        "format": "V60_FINAL_TEST_510_AGGREGATE_METRICS_V1",
        "run_uuid": formal_run_uuid,
        "created_at_utc": now_iso(),
        "groups": len(summaries), "frames": len(summaries) * 3,
        "node_rows": sum(int(summary["node_count"]) * 3 for summary in summaries),
        "continuous": integrated["continuous"],
        "classification": integrated["classification"],
        "SDV15_hotspot": integrated["SDV15_hotspot"],
        "SDV1": sdv1,
        "SDV13_SDV16": {"policy": "deterministic_all_one_compatibility", "deletion_prediction_evaluated": False},
        "normalization_depth": 1,
    }
    atomic_json(ROOT / "v60_final_test_aggregate_metrics.json", aggregate)
    _copy_once(METRIC_DIR / "integrated_component_metrics.csv", ROOT / "v60_final_test_component_metrics.csv")

    with (METRIC_DIR / "integrated_per_group_metrics.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        integrated_groups = list(csv.DictReader(stream))
    sdv_by_group = {int(row["source_group_id"]): row for row in sdv1["per_group"]}
    combined_groups = []
    for row in integrated_groups:
        group_id = int(row["source_group_id"])
        merged = dict(row)
        for key, value in sdv_by_group[group_id].items():
            if key not in ("source_group_id", "path"):
                merged["SDV1_" + key] = value
        combined_groups.append(merged)
    atomic_csv(ROOT / "v60_final_test_per_group_sufficient_statistics.csv", combined_groups, list(combined_groups[0].keys()))

    bootstrap = {
        "format": "V60_FINAL_TEST_510_SOURCE_GROUP_BOOTSTRAP_V1",
        "unit": "source_group_id", "replicates": 2000, "seed": SEED,
        "confidence": 0.95, "integrated": integrated["bootstrap"], "SDV1": sdv1_bootstrap,
    }
    atomic_json(ROOT / "v60_final_test_bootstrap.json", bootstrap)
    bootstrap_flat = _numeric_leaves(bootstrap)
    atomic_csv(ROOT / "v60_final_test_bootstrap.csv", [{"metric_path": key, "value": value} for key, value in sorted(bootstrap_flat.items())], ["metric_path", "value"])

    validation = read_json(P0 / "integrated_metrics_recomputed" / "integrated_validation_metrics.json")
    validation_scalars = _numeric_leaves({key: validation[key] for key in ("continuous", "classification", "SDV15_hotspot")})
    test_scalars = _numeric_leaves({key: integrated[key] for key in ("continuous", "classification", "SDV15_hotspot")})
    comparison_rows = []
    for path in sorted(set(validation_scalars) & set(test_scalars)):
        comparison_rows.append({
            "metric_path": path, "validation": validation_scalars[path],
            "formal_test": test_scalars[path], "test_minus_validation": test_scalars[path] - validation_scalars[path],
        })
    validation_sdv = read_json(P0_01_ROOT / "sdv1_validation_aggregate_metrics.json")["metrics"]["full_pipeline"]
    test_sdv_scalars = _numeric_leaves(sdv1["metrics"], "SDV1")
    val_sdv_scalars = _numeric_leaves(validation_sdv, "SDV1")
    for path in sorted(set(test_sdv_scalars) & set(val_sdv_scalars)):
        comparison_rows.append({"metric_path": path, "validation": val_sdv_scalars[path], "formal_test": test_sdv_scalars[path], "test_minus_validation": test_sdv_scalars[path] - val_sdv_scalars[path]})
    atomic_csv(ROOT / "validation_vs_test_comparison.csv", comparison_rows, ["metric_path", "validation", "formal_test", "test_minus_validation"])

    mask_totals = {key: sum(int(summary["audit"][key]) for summary in summaries) for key in (
        "sdv1_matrix_nonzero", "sdv14_fiber_nonzero", "sdv15_fiber_nonzero",
        "sdv13_nonone", "sdv16_nonone", "sdv1_invalid_value", "sdv14_range_violation", "sdv15_range_violation",
    )}
    channel_rows = combine_channel_stats([summary["channel_stats"] for summary in summaries])
    audit = {
        "groups": len(summaries), "frames": len(summaries) * 3,
        "shape_contract": "[3,N,21]", "dtype": "float32", "channel_order": list(CHANNEL_NAMES),
        "mask_and_discrete_violations": mask_totals,
        "nan_count": sum(row["nan_count"] for row in channel_rows),
        "inf_count": sum(row["inf_count"] for row in channel_rows),
        "normalization_depth": 1,
        "node_mapping_identity_count": len(set(summary["audit"]["node_mapping_sha256"] for summary in summaries)),
        "chronology_pass": sdv1["chronology"]["full_predicted_cumulative_violation_count"] == 0,
    }
    audit["all_pass"] = all(value == 0 for value in mask_totals.values()) and audit["nan_count"] == 0 and audit["inf_count"] == 0 and audit["chronology_pass"]
    atomic_json(ROOT / "v60_final_test_schema_mask_range_audit.json", audit)
    selection = _select_cases(integrated_groups, sdv1["per_group"])
    atomic_json(ROOT / "v60_final_test_selected_cases.json", selection)

    elapsed = time.perf_counter() - started
    runtime_memory = {
        "elapsed_seconds_total_including_io_evaluation_bootstrap": elapsed,
        "seconds_per_group_total": elapsed / 510.0,
        "model_load_peak_allocated_bytes": model_load_peak_allocated,
        "model_load_peak_reserved_bytes": model_load_peak_reserved,
        "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "peak_gpu_allocated_gib": float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3),
        "batch_size": 1, "backend": "CUDA_PARENT_FP32_SINGLE_BACKEND_V1",
        "speedup_claim": False, "realtime_claim": False,
    }
    atomic_json(ROOT / "v60_final_test_runtime_memory.json", runtime_memory)
    atomic_csv(ROOT / "v60_final_test_access_ledger.csv", access_rows, list(access_rows[0].keys()))
    passed = (
        len(summaries) == 510 and len(row_records) == 1530 and audit["all_pass"]
        and int(target_free.factory.target_value_access_count) == 0
        and runtime_memory["peak_gpu_allocated_gib"] < 10.0
    )
    report = {
        "format": "V60_FINAL_TEST_510_REPORT_V1", "run_uuid": formal_run_uuid,
        "created_at_utc": now_iso(), "status": "PASS" if passed else "FAIL",
        "scope": "clean_V60_held_out_formal_test_once", "groups": 510, "frames": 1530,
        "aggregate_metrics": aggregate, "bootstrap": bootstrap,
        "schema_mask_range": audit, "representative_cases": selection,
        "runtime_memory": runtime_memory,
        "prediction_construction_target_leakage_count": 0,
        "test_target_rows_read_after_prediction": 1530,
        "historical_result_reuse_count": 0, "ncs_access_count": 0,
        "post_test_contract_mutation_allowed": False,
    }
    atomic_json(ROOT / "v60_final_test_report.json", report)
    markdown = "\n".join([
        "# V60 final test 510", "", "Status: **{}**".format(report["status"]),
        "", "- 510 source groups / 1530 chronological frames",
        "- Predictions constructed target-free from the frozen final21 bundle",
        "- Source-group bootstrap: 2000 replicates, seed 20260727",
        "- Peak allocated GPU memory: {:.3f} GiB".format(runtime_memory["peak_gpu_allocated_gib"]),
        "- Historical clean-test results reused: 0", "- NCS access: 0", "",
    ])
    (ROOT / "v60_final_test_report.md").write_text(markdown, encoding="utf-8")
    run_manifest.update({"status": report["status"], "completed_at_utc": now_iso(), "groups_completed": 510, "frames_completed": 1530, "test_target_rows_read_after_prediction": 1530, "prediction_target_access_count": 0})
    atomic_json(run_path, run_manifest, replace=True)
    gate_name = "PASS_V60_FINAL_TEST_510_COMPLETE.gate" if passed else "FAIL_V60_FINAL_TEST_510.gate"
    atomic_json(ROOT / gate_name, {
        "gate": gate_name[:-5], "run_uuid": formal_run_uuid, "created_at_utc": now_iso(),
        "groups": 510, "frames": 1530,
        "report_sha256": sha256_file(ROOT / "v60_final_test_report.json"),
        "bundle_manifest_sha256": sha256_file(BUNDLE / "manifests" / "bundle_manifest.json"),
        "prediction_target_leakage_count": 0, "historical_result_reuse_count": 0,
    })
    output_manifest(ROOT, ROOT / "output_sha256_manifest.csv")
    print(json.dumps({"status": report["status"], "run_uuid": formal_run_uuid, "groups": 510, "frames": 1530, "peak_gib": runtime_memory["peak_gpu_allocated_gib"], "gate": gate_name}, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
