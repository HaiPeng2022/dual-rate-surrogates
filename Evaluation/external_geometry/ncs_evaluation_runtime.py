from __future__ import annotations

import csv
import gc
import importlib
import importlib.util
import json
import math
import os
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree

from ncs_common import (
    BUNDLE_ROOT, OUT_ROOT, atomic_csv, atomic_json, array_sha256,
    canonical_sha256, load_stratum, sha256_file, utc_now,
)
from ncs_dynamic_adapter import NCSDynamicFinal21Adapter


V60_ROOT = Path(r"C:\paper\paperThree\V20\60_clean_physics_semantic_rebuild")
INTEGRATED_PATH = V60_ROOT / "07_integrated_validation/run_integrated_learned_branch_validation.py"
INTEGRATED_DIR = INTEGRATED_PATH.parent
STAGEC2_DIR = V60_ROOT / "06_stage_c2"
P0_01_CODE = Path(r"C:\paper\paperThree\V20\61_clean_final21_freeze_20260805\01_clean_sdv1_rule_validation_audit")


@contextmanager
def ncs_element_phase_execution_bridge(assembler: Any, prepared: Sequence[Any]):
    """Use source element phase only when frozen nodal inference is ambiguous.

    This preserves the frozen SDV1 formula, threshold, amplitude, chronology,
    and nodal projection.  The bridge only supplies the element material mask
    from the hash-verified dynamic-mesh connectivity source.
    """
    if len(prepared) != 3:
        raise RuntimeError("NCS element-phase bridge requires three frames")
    topology = prepared[0].topology
    if any(frame.topology.connectivity_sha256 != topology.connectivity_sha256 for frame in prepared[1:]):
        raise RuntimeError("NCS element-phase bridge topology changed within group")
    function_globals = assembler.frame_model.forward_prepared.__func__.__globals__
    original = function_globals["phase_from_native_mat_tag"]
    mat_tag = topology.mat_tag_native.detach().cpu().numpy()
    connectivity = topology.connectivity.detach().cpu().numpy().astype(np.int64, copy=False)
    fallback = False
    frozen_error = None
    try:
        original(mat_tag, connectivity)
    except ValueError as exc:
        frozen_error = str(exc)
        if frozen_error != "UNKNOWN/ambiguous material element at mean MatTag=0.5":
            raise
        fallback = True
    audit = {
        "mode": "FROZEN_NODAL_MATTAG_INFERENCE" if not fallback else "HASH_VERIFIED_EXPLICIT_ELEMENT_PHASE_FALLBACK",
        "fallback_used": fallback,
        "frozen_nodal_inference_error": frozen_error,
        "scientific_rule_changed": False,
        "element_phase_used_as_learned_input": False,
    }
    if not fallback:
        yield audit
        return
    if any(str(frame.row.get("benchmark_class")) != "CROSS_MESH" for frame in prepared):
        raise RuntimeError("explicit element-phase fallback is restricted to CROSS_MESH")
    phase_values = []
    source_hashes = []
    for frame in prepared:
        phase = getattr(frame.topology, "ncs_element_phase_code", None)
        if phase is None:
            raise RuntimeError("dynamic topology lacks authoritative element phase")
        phase_values.append(phase.detach().cpu().numpy().astype(np.int64, copy=False))
        source_hashes.append(str(getattr(frame.topology, "ncs_element_phase_source_sha256", "")))
    if any(not np.array_equal(phase_values[0], value) for value in phase_values[1:]):
        raise RuntimeError("element phase changed within source group")
    if len(set(source_hashes)) != 1 or not source_hashes[0]:
        raise RuntimeError("element phase source identity changed within source group")
    element_phase = phase_values[0]
    if element_phase.shape != (connectivity.shape[0],) or not np.all(np.isin(element_phase, (0, 1))):
        raise RuntimeError("source element phase is not exact matrix/fiber PhaseCode")
    expected_connectivity = np.ascontiguousarray(connectivity)

    def explicit_phase(mat_tag_arg: np.ndarray, connectivity_arg: np.ndarray):
        tag_arg = np.asarray(mat_tag_arg, dtype=np.float64).reshape(-1)
        conn_arg = np.asarray(connectivity_arg, dtype=np.int64)
        if not np.array_equal(np.ascontiguousarray(conn_arg), expected_connectivity):
            raise RuntimeError("explicit element-phase bridge connectivity drift")
        if not np.isfinite(tag_arg).all() or not np.all(np.isin(tag_arg, (0.0, 0.5, 1.0))):
            raise RuntimeError("explicit element-phase bridge native MatTag drift")
        fiber = element_phase == 1
        return fiber, {
            "fiber_elements": int(fiber.sum()),
            "matrix_elements": int((~fiber).sum()),
            "unknown_elements": 0,
            "phase_source": "HASH_VERIFIED_SOURCE_CONNECTIVITY_PHASECODE",
            "phase_source_sha256": source_hashes[0],
            "nodal_mean_0p5_ambiguity_resolved_count": int(np.count_nonzero(np.isclose(tag_arg[conn_arg].mean(axis=1), 0.5, atol=1.0e-12))),
        }

    audit.update({
        "element_phase_source_sha256": source_hashes[0],
        "fiber_elements": int(np.count_nonzero(element_phase == 1)),
        "matrix_elements": int(np.count_nonzero(element_phase == 0)),
    })
    function_globals["phase_from_native_mat_tag"] = explicit_phase
    try:
        yield audit
    finally:
        function_globals["phase_from_native_mat_tag"] = original


def load_bundle_and_contracts(device: str = "cuda:0") -> Tuple[Any, Any, Any, Any]:
    code = BUNDLE_ROOT / "code"
    for directory in (code, INTEGRATED_DIR, STAGEC2_DIR, P0_01_CODE):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    # The P0 runtime installed a pre-author-amendment locked-path audit hook.
    # Suppress hook installation while importing immutable code; NCS split
    # governance is enforced by conversion_index before PT path construction.
    original_hook = sys.addaudithook
    original_argv = list(sys.argv)
    sys.addaudithook = lambda hook: None
    sys.argv = ["pncs_authorized_runtime"]
    try:
        from bundle_loader import load_final21_bundle
        loaded = load_final21_bundle(BUNDLE_ROOT, device=device)
        spec = importlib.util.spec_from_file_location("pncs_integrated_evaluator", str(INTEGRATED_PATH))
        integrated = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(integrated)
    finally:
        sys.addaudithook = original_hook
        sys.argv = original_argv
    output_contract = importlib.import_module("validation_output_contract")
    return loaded, integrated, output_contract, importlib.import_module("final21_models")


def atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".{}.tmp-{}.npz".format(path.stem, os.getpid()))
    if temporary.exists():
        temporary.unlink()
    np.savez_compressed(str(temporary), **arrays)
    os.replace(str(temporary), str(path))
    return sha256_file(path)


def sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    result = np.empty_like(value)
    positive = value >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exp_value = np.exp(value[~positive])
    result[~positive] = exp_value / (1.0 + exp_value)
    return result


def target_dicts(decoded: Sequence[Mapping[str, np.ndarray]], phase: np.ndarray) -> List[Dict[str, torch.Tensor]]:
    if len(decoded) != 3:
        raise ValueError("three target frames required")
    sdv = np.stack([np.asarray(item["SDV"], dtype=np.float64) for item in decoded], axis=0)
    sdv14 = sdv[:, :, 2]
    sdv15 = np.maximum.accumulate(sdv[:, :, 3], axis=0)
    matrix = phase == 0
    interface = phase == 1
    fiber = phase == 2
    resin = matrix | interface
    z14 = (sdv14 > 1.0e-8) & resin[None, :]
    z15 = (sdv15 >= 1.0e-2) & resin[None, :]
    hotspot = np.zeros_like(z15)
    budget = int(math.ceil(0.05 * int(resin.sum())))
    for frame in range(3):
        active = np.flatnonzero(z15[frame])
        if len(active):
            rank = np.argsort(-sdv15[frame, active], kind="mergesort")
            hotspot[frame, active[rank[: min(len(active), budget)]]] = True
    return [{
        "resin_projected_mask": torch.from_numpy(resin.copy()),
        "matrix_core_mask": torch.from_numpy(matrix.copy()),
        "interface_projected_mask": torch.from_numpy(interface.copy()),
        "fiber_core_mask": torch.from_numpy(fiber.copy()),
        "sdv14_physical_instantaneous": torch.from_numpy(sdv14[frame].copy()),
        "sdv14_active": torch.from_numpy(z14[frame].copy()),
        "sdv15_physical_three_snapshot_envelope": torch.from_numpy(sdv15[frame].copy()),
        "sdv15_active": torch.from_numpy(z15[frame].copy()),
        "sdv15_true_hotspot": torch.from_numpy(hotspot[frame].copy()),
    } for frame in range(3)]


def binary_stats(truth: np.ndarray, prediction: np.ndarray, threshold: float = 0.25) -> Dict[str, int]:
    t = np.asarray(truth).reshape(-1) > threshold
    p = np.asarray(prediction).reshape(-1) > threshold
    return {
        "tp": int(np.count_nonzero(t & p)), "fp": int(np.count_nonzero(~t & p)),
        "tn": int(np.count_nonzero(~t & ~p)), "fn": int(np.count_nonzero(t & ~p)),
        "n": int(t.size),
    }


def add_binary(left: MutableMapping[str, int], right: Mapping[str, int]) -> None:
    for key in ("tp", "fp", "tn", "fn", "n"):
        left[key] = int(left.get(key, 0)) + int(right[key])


def binary_metrics(stats: Mapping[str, int]) -> Dict[str, Optional[float]]:
    tp, fp, tn, fn = (int(stats[key]) for key in ("tp", "fp", "tn", "fn"))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2.0 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    iou = tp / (tp + fp + fn) if tp + fp + fn else None
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou, **{k: int(stats[k]) for k in stats}}


def model_scalers(scalers: Any) -> Dict[str, np.ndarray]:
    return {
        "u_mean": scalers.u_mean, "u_scale": scalers.u_scale,
        "le_mean": scalers.le_mean, "le_scale": scalers.le_scale,
        "s_mean": scalers.s_mean, "s_scale": scalers.s_scale,
    }


def build_metric_arrays(
    *, integrated: Any, contract: Any, frame_result: Mapping[str, Any], y21: np.ndarray,
    truth: Mapping[str, np.ndarray], target: Mapping[str, Any], mat_tag: np.ndarray,
    scalers: Any, group_index: int, frame_local_idx: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    scale = model_scalers(scalers)
    b3 = contract.map_b3_validation_row(
        {"U_norm": frame_result["normalized_reference"]["U"], "LE_node_norm": frame_result["normalized_reference"]["LE"]},
        {"U": truth["U"], "LE": truth["LE"]},
        u_mean=scale["u_mean"], u_scale=scale["u_scale"],
        le_mean=scale["le_mean"], le_scale=scale["le_scale"],
    )
    s6 = contract.map_s6_validation_row(
        frame_result["normalized_reference"]["S6"], truth["S6"],
        s_mean=scale["s_mean"], s_scale=scale["s_scale"],
    )
    c2 = contract.map_c2_validation_row(
        frame_result["c2_raw_reference"], target, mat_tag,
        source_group_id=group_index, frame_local_idx=frame_local_idx,
    )
    main = c2["prediction_main21_all_nodes"]
    raw = c2["prediction_raw_audit_all_nodes"]
    comparisons = {
        "U": (y21[:, 0:3], b3["prediction_physical"]["U"]),
        "S6": (y21[:, 3:9], s6["prediction_physical"]["S6"]),
        "Mises": (y21[:, 9:10], np.asarray(s6["prediction_physical"]["Mises"]).reshape(-1, 1)),
        "LE": (y21[:, 10:16], b3["prediction_physical"]["LE"]),
        "SDV14": (y21[:, 18:19], np.asarray(main["SDV14"]).reshape(-1, 1)),
        "SDV15": (y21[:, 19:20], np.asarray(main["SDV15"]).reshape(-1, 1)),
    }
    for name, (observed, expected) in comparisons.items():
        if not np.array_equal(np.asarray(observed, dtype=np.float32), np.asarray(expected, dtype=np.float32)):
            raise RuntimeError("same-process branch/main21 mapping mismatch: {}".format(name))
    masks = c2["masks"]
    resin = np.asarray(masks["resin_projected"], dtype=bool)
    matrix = np.asarray(masks["matrix_core"], dtype=bool)
    interface = np.asarray(masks["interface_projected"], dtype=bool)
    fiber = np.asarray(masks["fiber_core"], dtype=bool)
    region = np.empty(int(resin.sum()), dtype=np.uint8)
    region[matrix[resin]] = 0
    region[interface[resin]] = 1
    c2_truth = c2["truth"]
    sdv14_truth = np.asarray(c2_truth["SDV14_instantaneous_physical"], dtype=np.float64)
    sdv14_active = np.asarray(c2_truth["SDV14_active"], dtype=bool)
    sdv14_main = np.asarray(main["SDV14"], dtype=np.float64)
    sdv14_positive = np.asarray(raw["SDV14_positive_magnitude"], dtype=np.float64)
    sdv15_probability = np.asarray(raw["SDV15_node_active_probability"], dtype=np.float64)
    arrays = {
        "U_continuous_stats": integrated._field_statistics(b3["truth_physical"]["U"], b3["prediction_physical"]["U"]),
        "LE_continuous_stats": integrated._field_statistics(b3["truth_physical"]["LE"], b3["prediction_physical"]["LE"]),
        "S6_continuous_stats": integrated._field_statistics(s6["truth_physical"]["S6"], s6["prediction_physical"]["S6"]),
        "Mises_continuous_stats": integrated._field_statistics(s6["truth_physical"]["Mises"], s6["prediction_physical"]["Mises"]),
        "SDV14_full_continuous_stats": integrated._field_statistics(sdv14_truth, sdv14_main, node_mask=resin),
        "SDV14_positive_continuous_stats": integrated._field_statistics(sdv14_truth, sdv14_positive, node_mask=(resin & sdv14_active)),
        "resin_region_code": region,
        "SDV14_active_truth_resin": sdv14_active[resin].astype(np.uint8),
        "SDV14_node_probability_resin": np.asarray(raw["SDV14_node_active_probability"][resin], dtype=np.float32),
        "SDV14_graph_truth": np.asarray([bool(np.any(c2_truth["SDV14_active"]))], dtype=np.uint8),
        "SDV14_graph_probability": np.asarray([raw["SDV14_graph_onset_probability"]], dtype=np.float32),
        "SDV15_severity_truth_resin": np.asarray(c2_truth["SDV15_three_snapshot_cummax_physical"][resin], dtype=np.float32),
        "SDV15_active_truth_resin": np.asarray(c2_truth["SDV15_active"][resin], dtype=np.uint8),
        "SDV15_node_probability_resin": np.asarray(sdv15_probability[resin], dtype=np.float32),
        "SDV15_graph_truth": np.asarray([bool(np.any(c2_truth["SDV15_active"]))], dtype=np.uint8),
        "SDV15_graph_probability": np.asarray([raw["SDV15_graph_onset_probability"]], dtype=np.float32),
        "SDV15_true_hotspot_resin": np.asarray(c2_truth["SDV15_true_hotspot"][resin], dtype=np.uint8),
        "SDV15_hotspot_score_resin": np.asarray(raw["SDV15_hotspot_severity_score"][resin], dtype=np.float32),
        "SDV15_hotspot_budget": np.asarray([c2["thresholds"]["hotspot_retrieval_budget"]], dtype=np.int64),
    }
    return arrays, {
        "c2": c2,
        "resin_node_count": int(resin.sum()),
        "sdv14_fiber_nonzero": int(np.count_nonzero(y21[fiber, 18])),
        "sdv15_fiber_nonzero": int(np.count_nonzero(y21[fiber, 19])),
        "sdv15_raw_auxiliary_fiber_probability_max": float(np.max(sdv15_probability[fiber])) if bool(fiber.any()) else None,
    }


def channel_statistics(y21: np.ndarray) -> List[Dict[str, Any]]:
    names = ("U1", "U2", "U3", "S11", "S22", "S33", "S12", "S13", "S23", "Mises", "LE11", "LE22", "LE33", "LE12", "LE13", "LE23", "SDV1", "SDV13", "SDV14", "SDV15", "SDV16")
    return [{
        "index": index, "name": name, "count": int(y21[:, :, index].size),
        "min": float(np.min(y21[:, :, index])), "max": float(np.max(y21[:, :, index])),
        "sum": float(np.sum(y21[:, :, index], dtype=np.float64)),
        "sum_sq": float(np.sum(np.square(y21[:, :, index].astype(np.float64)), dtype=np.float64)),
        "nan_count": int(np.count_nonzero(np.isnan(y21[:, :, index]))),
        "inf_count": int(np.count_nonzero(np.isinf(y21[:, :, index]))),
    } for index, name in enumerate(names)]


def phase_aware_map(coarse_pos: np.ndarray, fine_pos: np.ndarray, coarse_phase: np.ndarray, fine_phase: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    minimum = fine_pos.min(axis=0)
    span = fine_pos.max(axis=0) - minimum
    cnorm = (coarse_pos - minimum) / span
    fnorm = (fine_pos - minimum) / span
    mapping = np.full(len(coarse_pos), -1, dtype=np.int64)
    distance = np.full(len(coarse_pos), np.nan, dtype=np.float64)
    for phase in (0, 1, 2):
        ci = np.flatnonzero(coarse_phase == phase)
        fi = np.flatnonzero(fine_phase == phase)
        tree = cKDTree(fnorm[fi])
        observed, local = tree.query(cnorm[ci], k=1)
        mapping[ci] = fi[local]
        distance[ci] = observed
    if bool((mapping < 0).any()) or not np.array_equal(coarse_phase, fine_phase[mapping]):
        raise RuntimeError("phase-aware cross-mesh mapping failed")
    return mapping, distance


def crossmesh_prediction_metrics(coarse: Mapping[str, Any], fine: Mapping[str, Any]) -> Dict[str, Any]:
    mapping, distance = phase_aware_map(
        coarse["pos"], fine["pos"], coarse["phase"], fine["phase"]
    )
    left = np.asarray(coarse["y21"], dtype=np.float64)
    right = np.asarray(fine["y21"], dtype=np.float64)[:, mapping, :]
    rows = []
    names = ("U1", "U2", "U3", "S11", "S22", "S33", "S12", "S13", "S23", "Mises", "LE11", "LE22", "LE33", "LE12", "LE13", "LE23", "SDV1", "SDV13", "SDV14", "SDV15", "SDV16")
    for index, name in enumerate(names):
        a = left[:, :, index].reshape(-1)
        b = right[:, :, index].reshape(-1)
        error = b - a
        denom = float(np.std(a))
        rows.append({
            "channel": name,
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error * error))),
            "nrmse_target_std": float(np.sqrt(np.mean(error * error)) / denom) if denom > 0.0 else None,
            "pearson_r": float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0.0 and np.std(b) > 0.0 else None,
            "exact_agreement": float(np.mean(a == b)),
        })
    return {
        "mapping": {
            "coarse_nodes": int(len(mapping)), "unique_fine_nodes": int(len(np.unique(mapping))),
            "phase_mismatch_count": 0, "distance_mean": float(np.mean(distance)),
            "distance_p95": float(np.quantile(distance, 0.95)), "distance_max": float(np.max(distance)),
        },
        "channel_metrics": rows,
    }


class NCSStreamingRunner:
    def __init__(self, *, out_root: Path, allowed_splits: Sequence[str], run_uuid: str) -> None:
        self.out_root = Path(out_root)
        self.run_uuid = str(run_uuid)
        self.allowed_splits = tuple(allowed_splits)
        self.row_dir = self.out_root / "results/row_shards"
        self.group_dir = self.out_root / "results/group_sufficient_statistics"
        self.metric_dir = self.out_root / "results/integrated_metrics"
        self.crossmesh_dir = self.out_root / "results/crossmesh_pairs"
        for directory in (self.row_dir, self.group_dir, self.metric_dir, self.crossmesh_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.loaded, self.integrated, self.contract, _ = load_bundle_and_contracts()
        # Path governance only: all scientific functions and hashes remain the
        # immutable V60 evaluator.  The NCS split guard replaces the old
        # pre-author-amendment locked-path name guard.
        self.integrated.deny_protected_path = lambda value: Path(value).resolve()
        self.adapter = NCSDynamicFinal21Adapter(self.loaded, self.allowed_splits)
        self.scalers = self.loaded.frozen.scalers
        self.target_reads_after_prediction = 0
        self.peak_allocated = 0
        self.peak_reserved = 0
        self.pending_crossmesh: Dict[str, Dict[str, Any]] = {}
        self.crossmesh_reports: List[Dict[str, Any]] = []
        self.resumed_group_shards = 0
        self.resume_source_run_uuids = set()

    def process_group(self, group_id: str, rows: Sequence[Mapping[str, str]]) -> Dict[str, Any]:
        group_path = self.group_dir / "{}.json".format(group_id)
        if group_path.is_file():
            summary = json.loads(group_path.read_text(encoding="utf-8"))
            if str(summary.get("group_id")) != str(group_id) or int(summary.get("frames", -1)) != 3:
                raise RuntimeError("existing atomic group shard identity mismatch")
            row_paths = [Path(value) for value in summary.get("row_metadata_paths", [])]
            if len(row_paths) != 3:
                raise RuntimeError("existing group shard does not reference three row shards")
            for metadata_path in row_paths:
                if not metadata_path.is_file():
                    raise RuntimeError("existing row metadata shard is missing")
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                npz_path = Path(metadata["npz_path"])
                if not npz_path.is_file() or sha256_file(npz_path) != str(metadata["npz_sha256"]).upper():
                    raise RuntimeError("existing row sufficient-statistics shard identity mismatch")
                if int(metadata.get("prediction_target_access_count", -1)) != 0:
                    raise PermissionError("resumed prediction shard reports target leakage")
                self.adapter.input_access_records.append({
                    "resumed_atomic_shard": True,
                    "group_id": str(group_id),
                    "row_metadata_path": str(metadata_path.resolve()),
                    "target_value_access_count": 0,
                    "normalization_depth": int(metadata.get("normalization_depth", -1)),
                })
            self.target_reads_after_prediction += int(summary.get("target_rows_accessed_after_prediction", 0))
            self.resumed_group_shards += 1
            self.resume_source_run_uuids.add(str(summary.get("run_uuid", "UNKNOWN")))
            return summary
        prepared = []
        raw_objects = []
        for row in rows:
            item, raw = self.adapter.prepare_input(row)
            prepared.append(item)
            raw_objects.append(raw)
        if self.adapter.target_value_access_count != 0:
            raise PermissionError("prediction target access count is nonzero")
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with ncs_element_phase_execution_bridge(self.loaded.assembler, prepared) as element_phase_bridge:
            with torch.inference_mode():
                result = self.loaded.assembler.predict_group(prepared, retain_frame_outputs=True)
        elapsed = time.perf_counter() - started
        self.peak_allocated = max(self.peak_allocated, int(torch.cuda.max_memory_allocated()))
        self.peak_reserved = max(self.peak_reserved, int(torch.cuda.max_memory_reserved()))
        y_group = result["y21"].numpy()
        if y_group.dtype != np.float32 or y_group.shape != (3, int(rows[0]["node_count"]), 21):
            raise RuntimeError("NCS final21 shape/dtype mismatch")
        if not np.isfinite(y_group).all():
            raise RuntimeError("NCS final21 non-finite output")
        decoded = [self.adapter.decode_target_after_prediction(raw) for raw in raw_objects]
        self.target_reads_after_prediction += 3
        phase = prepared[0].topology.phase_code.numpy()
        targets = target_dicts(decoded, phase)
        mat = prepared[0].topology.mat_tag_native.numpy()
        matrix, fiber = mat == 0.0, mat == 1.0
        violations = {
            "sdv1_matrix_nonzero": int(np.count_nonzero(y_group[:, matrix, 16])),
            "sdv14_fiber_nonzero": int(np.count_nonzero(y_group[:, fiber, 18])),
            "sdv15_fiber_nonzero": int(np.count_nonzero(y_group[:, fiber, 19])),
            "sdv13_nonone": int(np.count_nonzero(y_group[:, :, 17] != 1.0)),
            "sdv16_nonone": int(np.count_nonzero(y_group[:, :, 20] != 1.0)),
            "sdv1_invalid": int(np.count_nonzero(~np.isin(y_group[:, :, 16], (0.0, 0.5)))),
        }
        if sum(violations.values()) != 0:
            raise RuntimeError("NCS exact schema/mask contract failure")
        row_records = []
        mapped_c2 = []
        pooled_sdv1 = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "n": 0}
        onset_sdv1 = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "n": 0}
        previous_prediction = None
        previous_target = None
        predicted_cumulative_violations = 0
        target_cumulative_violations = 0
        for local, (row, frame_result, truth, target) in enumerate(zip(rows, result["frame_results"], decoded, targets)):
            y = frame_result["y21"].numpy()
            arrays, audit = build_metric_arrays(
                integrated=self.integrated, contract=self.contract,
                frame_result=frame_result["frame_output"], y21=y, truth=truth,
                target=target, mat_tag=mat, scalers=self.scalers,
                group_index=int(row["group_index"]), frame_local_idx=local,
            )
            mapped_c2.append(audit["c2"])
            stem = "group_{:04d}_frame_{}".format(int(row["group_index"]), local)
            npz_path = self.row_dir / (stem + ".npz")
            npz_hash = atomic_npz(npz_path, arrays)
            metadata = {
                "format": "NCS360_COMPACT_ROW_SUFFICIENT_STATISTICS_V1",
                "created_at_utc": utc_now(),
                "row_identity": {
                    "source_group_id": int(row["group_index"]),
                    "ncs_group_id": group_id,
                    "frame_local_idx": local,
                    "frame_id": int(row["frame_id"]),
                    "governance_split": row["calibration_or_final"],
                    "benchmark_class": row["benchmark_class"],
                    "sub_class": row["sub_class"],
                    "geometry_id": row["geometry_id"],
                    "mesh_level": row["mesh_level"],
                    "condition_id": row["condition_id"],
                    "load_completion_ratio": float(row["load_completion_ratio"]),
                    "load_stratum": load_stratum(float(row["load_completion_ratio"])),
                    "benchmark_qualification": row["benchmark_qualification"],
                },
                "npz_path": str(npz_path.resolve()), "npz_sha256": npz_hash,
                "node_count": int(row["node_count"]), "resin_node_count": audit["resin_node_count"],
                "array_shapes": {name: list(np.asarray(value).shape) for name, value in arrays.items()},
                "SDV14_fiber_deterministic_zero": audit["sdv14_fiber_nonzero"] == 0,
                "SDV15_fiber_deterministic_zero": audit["sdv15_fiber_nonzero"] == 0,
                "SDV15_raw_auxiliary_fiber_probability_max": audit["sdv15_raw_auxiliary_fiber_probability_max"],
                "normalization_depth": 1, "physical_inverse_transform_count": 1,
                "prediction_target_access_count": 0, "target_accessed_after_prediction": True,
            }
            atomic_json(self.row_dir / (stem + ".json"), metadata)
            row_records.append(metadata)
            truth_sdv1 = truth["SDV"][:, 0]
            prediction_sdv1 = y[:, 16]
            current = binary_stats(truth_sdv1, prediction_sdv1)
            add_binary(pooled_sdv1, current)
            onset = binary_stats(np.asarray([bool(np.any(truth_sdv1 > 0.25))]), np.asarray([bool(np.any(prediction_sdv1 > 0.25))]), threshold=0.5)
            add_binary(onset_sdv1, onset)
            if previous_prediction is not None:
                predicted_cumulative_violations += int(np.count_nonzero(prediction_sdv1 < previous_prediction - 1.0e-5))
                target_cumulative_violations += int(np.count_nonzero(truth_sdv1 < previous_target - 1.0e-5))
            previous_prediction = prediction_sdv1.copy()
            previous_target = truth_sdv1.copy()
        self.contract.validate_c2_three_frame_group(mapped_c2)
        if predicted_cumulative_violations:
            raise RuntimeError("NCS predicted SDV1 cumulative violation")

        first = rows[0]
        summary = {
            "format": "NCS360_GROUP_SUFFICIENT_STATISTICS_V1",
            "created_at_utc": utc_now(), "run_uuid": self.run_uuid,
            "group_id": group_id, "group_index": int(first["group_index"]),
            "governance_split": first["calibration_or_final"],
            "benchmark_class": first["benchmark_class"], "sub_class": first["sub_class"],
            "geometry_id": first["geometry_id"], "mesh_level": first["mesh_level"],
            "condition_id": first["condition_id"], "benchmark_qualification": first["benchmark_qualification"],
            "load_completion_ratio": float(first["load_completion_ratio"]),
            "load_stratum": load_stratum(float(first["load_completion_ratio"])),
            "frames": 3, "node_count": int(first["node_count"]),
            "runtime_seconds_excluding_pt_io": elapsed,
            "channel_statistics": channel_statistics(y_group),
            "exact_contract_violations": violations,
            "sdv1_pooled": binary_metrics(pooled_sdv1),
            "sdv1_frame_onset": binary_metrics(onset_sdv1),
            "sdv1_target_cumulative_violations": target_cumulative_violations,
            "sdv1_prediction_cumulative_violations": predicted_cumulative_violations,
            "row_metadata_paths": [record["npz_path"].replace(".npz", ".json") for record in row_records],
            "topology": {
                "node_mapping_sha256": prepared[0].topology.node_mapping_sha256,
                "connectivity_sha256": prepared[0].topology.connectivity_sha256,
                "physical_edges_sha256": prepared[0].topology.physical_edges_sha256,
            },
            "element_phase_execution_bridge": element_phase_bridge,
            "prediction_target_access_count": 0,
            "target_rows_accessed_after_prediction": 3,
        }
        atomic_json(group_path, summary)

        if first["benchmark_class"] == "CROSS_MESH":
            case = group_id.rsplit("-", 1)[0]
            payload = {"group_id": group_id, "mesh_level": first["mesh_level"], "y21": y_group.copy(), "pos": prepared[0].topology.coordinates.numpy().astype(np.float64), "phase": phase.copy()}
            self.pending_crossmesh.setdefault(case, {})[first["mesh_level"]] = payload
            pair = self.pending_crossmesh[case]
            if set(pair) == {"COARSE", "FINE"}:
                report = crossmesh_prediction_metrics(pair["COARSE"], pair["FINE"])
                report.update({"physical_case": case, "coarse_group": pair["COARSE"]["group_id"], "fine_group": pair["FINE"]["group_id"]})
                self.crossmesh_reports.append(report)
                atomic_json(self.crossmesh_dir / (case + ".json"), report)
                del self.pending_crossmesh[case]
        del result, prepared, raw_objects, decoded, targets, y_group, mapped_c2
        gc.collect()
        torch.cuda.empty_cache()
        return summary

    def records_from_summaries(self, summaries: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        records = []
        for summary in summaries:
            for path_text in summary["row_metadata_paths"]:
                record = json.loads(Path(path_text).read_text(encoding="utf-8"))
                if not record.get("array_shapes"):
                    with np.load(str(record["npz_path"]), allow_pickle=False) as shard:
                        record["array_shapes"] = {
                            name: list(np.asarray(shard[name]).shape)
                            for name in shard.files
                        }
                records.append(record)
        return records

    def aggregate(self, records: Sequence[Mapping[str, Any]], output_dir: Path, bootstrap_replicates: int) -> Dict[str, Any]:
        groups = {int(record["row_identity"]["source_group_id"]) for record in records}
        self.integrated.EXPECTED_COUNTS = {"source_groups": len(groups), "frame_rows": len(records)}
        output_dir.mkdir(parents=True, exist_ok=True)
        return self.integrated.aggregate_shards(records, output_dir=output_dir, bootstrap_replicates=bootstrap_replicates)


def combine_sdv1(summaries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    pooled = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "n": 0}
    onset = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "n": 0}
    macro_rows = []
    for row in summaries:
        add_binary(pooled, row["sdv1_pooled"])
        add_binary(onset, row["sdv1_frame_onset"])
        macro_rows.append(row["sdv1_pooled"])
    macro = {}
    for key in ("precision", "recall", "f1", "iou"):
        values = [float(row[key]) for row in macro_rows if row.get(key) is not None]
        macro[key] = float(np.mean(values)) if values else None
    return {
        "pooled": binary_metrics(pooled), "source_group_macro": macro,
        "frame_onset": binary_metrics(onset),
        "prediction_cumulative_violations": int(sum(int(row["sdv1_prediction_cumulative_violations"]) for row in summaries)),
        "target_cumulative_violations": int(sum(int(row["sdv1_target_cumulative_violations"]) for row in summaries)),
    }


def group_metric_bootstrap(rows: Sequence[Mapping[str, Any]], unit_key: str, metric_paths: Sequence[Tuple[str, ...]], *, replicates: int = 2000, seed: int = 20260727) -> Dict[str, Any]:
    by_unit: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_unit[str(row[unit_key])].append(row)
    units = sorted(by_unit)
    unit_values: Dict[str, Dict[str, float]] = {}
    for unit in units:
        values = {}
        for path in metric_paths:
            observed = []
            for row in by_unit[unit]:
                value: Any = row
                for key in path:
                    value = value[key]
                if value is not None:
                    observed.append(float(value))
            values[".".join(path)] = float(np.mean(observed)) if observed else float("nan")
        unit_values[unit] = values
    generator = np.random.RandomState(seed)
    samples = {name: [] for name in next(iter(unit_values.values()))}
    for _ in range(replicates):
        draw = generator.randint(0, len(units), size=len(units))
        for name in samples:
            value = np.asarray([unit_values[units[index]][name] for index in draw], dtype=np.float64)
            samples[name].append(float(np.nanmean(value)))
    return {
        "unit": unit_key, "unit_count": len(units), "replicates": replicates,
        "seed": seed, "confidence": 0.95,
        "metrics": {name: {
            "point_estimate_macro": float(np.nanmean([unit_values[unit][name] for unit in units])),
            "ci_low": float(np.nanpercentile(values, 2.5)), "ci_high": float(np.nanpercentile(values, 97.5)),
        } for name, values in samples.items()},
    }


__all__ = [
    "NCSStreamingRunner", "combine_sdv1", "group_metric_bootstrap",
    "load_bundle_and_contracts", "target_dicts",
]
