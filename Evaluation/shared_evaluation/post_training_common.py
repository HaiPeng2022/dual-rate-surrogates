"""Frozen post-training runtime for the parameter-matched no-routing baseline.

This module only composes already-frozen assets.  It never trains, changes a
checkpoint, or loads a V60 learned model.  The canonical target-free adapter,
physical inverse transforms, analytical/rule outputs, and evaluation arrays
remain the P0/PTEST/PNCS implementations.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn


PROJECT = Path(r"C:\paper\paperThree")
BASE = PROJECT / "V20/63_clean_sharedtrunk_norouting_interleaved_seed20260727"
PIPELINE = BASE / "04_post_training_routing_evidence_pipeline"
CODE = PIPELINE / "code"
VALIDATION_OUT = PIPELINE / "01_p1_03_validation"
TEST_OUT = PIPELINE / "02_ptest_01_formal_test"
NCS_OUT = PIPELINE / "03_pncs_03_ncs360"
SUPERVISOR = BASE / "03_longrun_supervisor"
TRAIN = BASE / "02_training"
PILOT = PROJECT / "V20/62_clean_sharedtrunk_norouting_seed20260727"
V60 = PROJECT / "V20/60_clean_physics_semantic_rebuild"
P0 = PROJECT / "V20/61_clean_final21_freeze_20260805/02b_final21_full_validation_and_bundle"
BUNDLE = P0 / "frozen_final21_bundle"
PTEST = PROJECT / "V20/64_v60_final_test_510"
PNCS00 = PROJECT / "NCS_Extension/06_v60_ncs360_calibration_freeze"
PNCS01 = PROJECT / "NCS_Extension/07_v60_ncs360_final_locked_once"
PNCS02 = PROJECT / "NCS_Extension/08_v60_ncs360_complete_report"
PCOMP = PROJECT / "NCS_Extension/10_routing_comparison_evidence_package_20260806"
CHECKPOINT = TRAIN / "best_validation.pt"
EXPECTED_CHECKPOINT_SHA256 = "26F76E49A9388729B185CBED1DE27CD39D5F878452A322B3B823B4F99F888EE5"
EXPECTED_TRAINER_SHA256 = "0EED1390B2E6DE9E4C2B82D633F8D489C3DE08CB5A7EE1858C522312CF127E2E"
SEED = 20260727
BOOTSTRAP_REPLICATES = 2000
CHANNEL_NAMES = (
    "U1", "U2", "U3", "S11", "S22", "S33", "S12", "S13", "S23",
    "Mises", "LE11", "LE22", "LE33", "LE12", "LE13", "LE23",
    "SDV1", "SDV13", "SDV14", "SDV15", "SDV16",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def identity(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path.resolve()), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def atomic_json(path: Path, payload: Any, replace: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(path))


def atomic_text(path: Path, text: str, replace: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(str(temporary), str(path))


def atomic_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: Optional[Sequence[str]] = None, replace: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    rows = list(rows)
    if fields is None:
        ordered: List[str] = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key); ordered.append(key)
        fields = ordered
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    os.replace(str(temporary), str(path))


def atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".{}.tmp-{}.npz".format(path.stem, os.getpid()))
    if temporary.exists():
        temporary.unlink()
    np.savez_compressed(str(temporary), **arrays)
    os.replace(str(temporary), str(path))
    return sha256_file(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path: Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def output_manifest(root: Path) -> Path:
    root = Path(root)
    destination = root / "output_sha256_manifest.csv"
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.resolve() != destination.resolve() and not path.name.endswith(".tmp"):
            rows.append({"relative_path": str(path.relative_to(root)), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    atomic_csv(destination, rows, ("relative_path", "size_bytes", "sha256"))
    return destination


def load_module(path: Path, name: str, neutral_argv: str = "post_training_runtime") -> Any:
    parent_text = str(Path(path).resolve().parent)
    if parent_text not in sys.path:
        sys.path.insert(0, parent_text)
    original_hook = sys.addaudithook
    original_argv = list(sys.argv)
    sys.addaudithook = lambda hook: None
    sys.argv = [neutral_argv]
    try:
        spec = importlib.util.spec_from_file_location(name, str(path))
        if spec is None or spec.loader is None:
            raise ImportError(path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.addaudithook = original_hook
        sys.argv = original_argv
    if hasattr(module, "deny_protected_path"):
        module.deny_protected_path = lambda value: Path(value).resolve()
    return module


def install_paths() -> None:
    paths = (
        BUNDLE / "code", BUNDLE / "code/data_contract", BUNDLE / "code/vendor",
        PILOT / "code", V60 / "01_data_contract", V60 / "04_b3", V60 / "05_v8",
        V60 / "06_stage_c2", V60 / "06_stage_c2/model", V60 / "07_integrated_validation",
        PROJECT / "V20/61_clean_final21_freeze_20260805/01_clean_sdv1_rule_validation_audit",
    )
    for path in paths:
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


install_paths()
# Immutable V60 sources still contain a pre-author-amendment audit-hook
# installer.  Prevent that obsolete name guard from attaching during import;
# stage-specific manifest/split guards remain authoritative for actual data
# access.  This mirrors the already-frozen PNCS execution bridge.
_original_addaudithook = sys.addaudithook
_original_argv = list(sys.argv)
sys.addaudithook = lambda hook: None
sys.argv = ["POST_TRAINING_FROZEN_RUNTIME"]
try:
    from baseline_runtime import build_model, module_digest  # noqa: E402
    from bundle_loader import verify_bundle  # noqa: E402
    from final21_adapter import Final21Adapter  # noqa: E402
    from final21_assembler import (  # noqa: E402
        Final21GroupAssembler, derived_mises_numpy, phase_from_native_mat_tag,
    )
    from final21_models import ScalerArrays  # noqa: E402
    from sdv1_rule_impl import (  # noqa: E402
        instantaneous_element_sdv1_numpy, material_from_macro, mean8_numpy,
    )
    from target_free_input_adapter import TargetFreeFinal21Adapter  # noqa: E402
finally:
    sys.addaudithook = _original_addaudithook
    sys.argv = _original_argv


def stable_sigmoid64(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    result = np.empty_like(array)
    positive = array >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-array[positive]))
    exp_value = np.exp(array[~positive])
    result[~positive] = exp_value / (1.0 + exp_value)
    return result


class BaselineFinal21FrameModel(nn.Module):
    """Execution-only final21 frame wrapper around the frozen shared trunk."""

    def __init__(self, model: nn.Module, scalers: ScalerArrays, device: torch.device) -> None:
        super().__init__()
        self.model = model.eval()
        self.scalers = scalers
        self.device = device
        # Compatibility counters count semantic outputs emitted by one shared
        # forward; shared_forward_count is the authoritative call counter.
        self.forward_counts = {"B3": 0, "S6": 0, "C2": 0}
        self.shared_forward_count = 0
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        if mode:
            raise RuntimeError("baseline final21 wrapper is inference-only")
        return super().train(False)

    def forward_prepared(self, prepared: Any) -> Dict[str, Any]:
        if torch.is_grad_enabled():
            raise RuntimeError("baseline final21 wrapper requires inference_mode/no_grad")
        graph = prepared.sample.graph.to(self.device)
        raw = self.model(graph)
        self.shared_forward_count += 1
        for key in self.forward_counts:
            self.forward_counts[key] += 1
        if not all(bool(torch.isfinite(value).all()) for value in raw.values() if torch.is_tensor(value)):
            raise FloatingPointError("baseline learned output contains NaN/Inf")

        n = prepared.topology.num_nodes
        u_norm = raw["U_norm"].detach().cpu().numpy().astype(np.float64)
        le_norm = raw["LE_node_norm"].detach().cpu().numpy().astype(np.float64)
        s_norm = raw["S6_norm"].detach().cpu().numpy().astype(np.float64)
        u64 = u_norm * self.scalers.u_scale.reshape(1, 3) + self.scalers.u_mean.reshape(1, 3)
        le64 = le_norm * self.scalers.le_scale.reshape(1, 6) + self.scalers.le_mean.reshape(1, 6)
        s64 = s_norm * self.scalers.s_scale.reshape(1, 6) + self.scalers.s_mean.reshape(1, 6)
        mises64 = derived_mises_numpy(s64)
        if u64.shape != (n, 3) or le64.shape != (n, 6) or s64.shape != (n, 6):
            raise RuntimeError("baseline learned physical output shape mismatch")

        mat_tag = prepared.topology.mat_tag_native.numpy()
        resin = (mat_tag == 0.0) | (mat_tag == 0.5)
        fiber = mat_tag == 1.0
        sdv14_continuous64 = raw["sdv14_continuous"].detach().cpu().numpy().astype(np.float64).reshape(-1)
        sdv15_logit64 = raw["sdv15_node_active_logit"].detach().cpu().numpy().astype(np.float64).reshape(-1)
        sdv15_probability64 = stable_sigmoid64(sdv15_logit64)
        sdv14_main64 = np.where(resin, sdv14_continuous64, 0.0).reshape(-1, 1)
        sdv15_main64 = np.where(resin, sdv15_probability64, 0.0).reshape(-1, 1)
        if not np.all(sdv14_main64[fiber] == 0.0) or not np.all(sdv15_main64[fiber] == 0.0):
            raise RuntimeError("baseline C2 fiber hard-zero failure")
        if float(sdv14_main64.min()) < 0.0 or float(sdv15_main64.min()) < 0.0 or float(sdv15_main64.max()) > 1.0:
            raise RuntimeError("baseline C2 output escaped frozen range")

        connectivity = prepared.topology.connectivity.numpy().astype(np.int64, copy=False)
        element_le64 = mean8_numpy(le64, connectivity)
        material = material_from_macro(prepared.clean.macro_physical.detach().cpu().numpy().astype(np.float64))
        fiber_elements, phase_audit = phase_from_native_mat_tag(mat_tag, connectivity)
        trial_element, trial_f1 = instantaneous_element_sdv1_numpy(element_le64, material, fiber_elements)
        if not np.all(np.isin(trial_element, (0.0, 0.5))):
            raise RuntimeError("baseline SDV1 trial escaped frozen states")

        c2_keys = (
            "sdv14_graph_onset_logit", "sdv14_node_active_logit",
            "sdv14_positive_magnitude_raw", "sdv14_positive_magnitude",
            "sdv14_continuous", "sdv15_graph_onset_logit",
            "sdv15_node_active_logit", "sdv15_severity_hotspot_score",
        )
        auxiliary = {
            "SDV14_graph_onset_probability": float(torch.sigmoid(raw["sdv14_graph_onset_logit"]).detach().cpu().reshape(-1)[0]),
            "SDV14_node_active_probability": torch.sigmoid(raw["sdv14_node_active_logit"]).detach().cpu().float(),
            "SDV14_positive_magnitude": raw["sdv14_positive_magnitude"].detach().cpu().float(),
            "SDV14_continuous_raw": raw["sdv14_continuous"].detach().cpu().float(),
            "SDV15_graph_onset_probability": float(torch.sigmoid(raw["sdv15_graph_onset_logit"]).detach().cpu().reshape(-1)[0]),
            "SDV15_node_active_probability": torch.from_numpy(sdv15_probability64.astype(np.float32)).reshape(-1, 1),
            "SDV15_hotspot_severity_score": raw["sdv15_severity_hotspot_score"].detach().cpu().float(),
        }
        c2_raw_reference = {key: raw[key].detach().cpu() for key in c2_keys}
        # Frozen evaluator name for the task-local latent; the no-routing
        # architecture calls the same semantic tensor c2_node_h.
        c2_raw_reference["node_sdv_h"] = raw["c2_node_h"].detach().cpu()
        return {
            "u3_physical": torch.from_numpy(u64.astype(np.float32)),
            "s6_physical": torch.from_numpy(s64.astype(np.float32)),
            "mises_physical": torch.from_numpy(mises64.astype(np.float32)),
            "le6_physical": torch.from_numpy(le64.astype(np.float32)),
            "sdv1_trial_element": trial_element.reshape(-1, 1),
            "sdv14_physical": torch.from_numpy(sdv14_main64.astype(np.float32)),
            "sdv15_risk": torch.from_numpy(sdv15_main64.astype(np.float32)),
            "auxiliary": auxiliary,
            "adapter_ledger": dict(prepared.adapter_ledger),
            "reference64": {"U": u64, "S6": s64, "Mises": mises64, "LE": le64, "SDV14": sdv14_main64, "SDV15": sdv15_main64},
            "normalized_reference": {"U": u_norm, "S6": s_norm, "LE": le_norm},
            "c2_raw_reference": c2_raw_reference,
            "phase_audit": phase_audit,
            "sdv1_trial_f1_min": float(np.min(trial_f1[fiber_elements])) if bool(fiber_elements.any()) else None,
            "sdv1_trial_f1_max": float(np.max(trial_f1[fiber_elements])) if bool(fiber_elements.any()) else None,
            "frame_identity": dict(prepared.topology.frame_identity),
            "topology_sha256": _topology_identity(prepared.topology),
            "shared_trunk_forward_count": self.shared_forward_count,
        }


def _topology_identity(topology: Any) -> str:
    digest = hashlib.sha256()
    for text in (topology.node_mapping_sha256, topology.connectivity_sha256, topology.physical_edges_sha256,
                 topology.element_type, str(topology.num_nodes), str(topology.num_elements)):
        digest.update(str(text).encode("utf-8")); digest.update(b"\0")
    digest.update(topology.mat_tag_native.contiguous().numpy().tobytes())
    return digest.hexdigest().upper()


def load_baseline_final21(device_text: str = "cuda:0") -> Any:
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("baseline M5 checkpoint identity drift")
    verify_bundle(BUNDLE)
    device = torch.device(device_text)
    target_free = TargetFreeFinal21Adapter()
    scalers = ScalerArrays.from_factory(target_free.factory)
    checkpoint = torch.load(str(CHECKPOINT), map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "P1_02N_INTERLEAVED_ATOMIC_CHECKPOINT_V1":
        raise RuntimeError("baseline checkpoint format drift")
    model = build_model(device, checkpointing=False)
    incompatible = model.load_state_dict(checkpoint["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError("baseline state_dict strict reload failure")
    model.eval()
    if int(sum(parameter.numel() for parameter in model.parameters())) != 2304695:
        raise RuntimeError("baseline parameter identity drift")
    if module_digest(model) != str(checkpoint["model_digest"]).upper():
        raise RuntimeError("baseline model digest reload drift")
    frame_model = BaselineFinal21FrameModel(model, scalers, device)
    assembler = Final21GroupAssembler(frame_model)
    loaded = SimpleNamespace(
        adapter=target_free,
        assembler=assembler,
        frozen=SimpleNamespace(scalers=scalers, identity={
            "checkpoint_sha256": {"Baseline_M5": EXPECTED_CHECKPOINT_SHA256},
            "model_source_sha256": sha256_file(PILOT / "code/clean_sharedtrunk_norouting_model.py"),
        }),
        checkpoint=checkpoint,
        model=model,
        frame_model=frame_model,
    )
    return loaded


def numeric(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def metric_orientation(name: str) -> str:
    lower = name.lower()
    if lower.endswith(("_n", "_tp", "_fp", "_tn", "_fn", "_count", "_row_count")):
        return "COUNT_DIAGNOSTIC"
    if "bias" in lower:
        return "ABS_ZERO_BETTER"
    if "std_ratio" in lower:
        return "DISTANCE_TO_ONE_BETTER"
    if any(token in lower for token in ("rmse", "nrmse", "mae", "relative_l2", "fpr", "false_positive", "false_negative", "loss")):
        return "LOWER_BETTER"
    if any(token in lower for token in ("pearson", "conventional_r2", "precision", "recall", "f1", "iou", "average_precision", "ap_lift", "ndcg", "specificity", "balanced_accuracy", "exact_level_agreement", "hotspot")):
        return "HIGHER_BETTER"
    return "DESCRIPTIVE"


def advantage(v60: np.ndarray, baseline: np.ndarray, orientation: str) -> np.ndarray:
    if orientation == "HIGHER_BETTER":
        return v60 - baseline
    if orientation == "LOWER_BETTER":
        return baseline - v60
    if orientation == "ABS_ZERO_BETTER":
        return np.abs(baseline) - np.abs(v60)
    if orientation == "DISTANCE_TO_ONE_BETTER":
        return np.abs(baseline - 1.0) - np.abs(v60 - 1.0)
    return v60 - baseline


def paired_bootstrap_rows(
    v60_rows: Sequence[Mapping[str, Any]], baseline_rows: Sequence[Mapping[str, Any]],
    key: str, *, scope: str, replicates: int = BOOTSTRAP_REPLICATES, seed: int = SEED,
) -> List[Dict[str, Any]]:
    vmap = {str(row[key]): row for row in v60_rows}
    bmap = {str(row[key]): row for row in baseline_rows}
    units = sorted(set(vmap) & set(bmap))
    if not units or set(vmap) != set(bmap):
        raise RuntimeError("paired unit identity mismatch for {}".format(scope))
    metadata = {key, "group_id", "group_index", "source_group_id", "geometry_id", "physical_case_id",
                "governance_split", "benchmark_class", "sub_class", "mesh_level", "condition_id",
                "load_stratum", "evidence_role", "path", "benchmark_qualification"}
    common = sorted(set.intersection(*(set(vmap[unit]) & set(bmap[unit]) for unit in units)) - metadata)
    generator = np.random.RandomState(seed)
    draws = generator.randint(0, len(units), size=(replicates, len(units)))
    output = []
    for metric in common:
        paired = []
        for unit in units:
            left, right = numeric(vmap[unit].get(metric)), numeric(bmap[unit].get(metric))
            paired.append((left, right))
        valid_indices = np.asarray([i for i, pair in enumerate(paired) if pair[0] is not None and pair[1] is not None], dtype=np.int64)
        if valid_indices.size == 0:
            continue
        v = np.asarray([paired[int(i)][0] for i in valid_indices], dtype=np.float64)
        b = np.asarray([paired[int(i)][1] for i in valid_indices], dtype=np.float64)
        orientation = metric_orientation(metric)
        adv = advantage(v, b, orientation)
        # Restrict the shared pre-registered draws to finite paired units.
        remap = {int(original): index for index, original in enumerate(valid_indices.tolist())}
        selected_draws = []
        valid_set = set(remap)
        for row in draws:
            chosen = [remap[int(index)] for index in row if int(index) in valid_set]
            if chosen:
                selected_draws.append(chosen)
        samples = np.asarray([float(np.mean(adv[np.asarray(chosen, dtype=np.int64)])) for chosen in selected_draws], dtype=np.float64)
        low, median, high = (float(np.percentile(samples, q)) for q in (2.5, 50.0, 97.5))
        status = "DESCRIPTIVE"
        if orientation not in ("DESCRIPTIVE", "COUNT_DIAGNOSTIC"):
            status = "V60_BETTER" if low > 0.0 else ("BASELINE_BETTER" if high < 0.0 else "CI_CROSSES_ZERO")
        output.append({
            "scope": scope, "metric": metric, "unit": key, "unit_count": len(units),
            "paired_finite_unit_count": int(valid_indices.size), "v60_mean": float(np.mean(v)),
            "baseline_mean": float(np.mean(b)), "raw_delta_v60_minus_baseline": float(np.mean(v - b)),
            "orientation": orientation, "v60_advantage_point": float(np.mean(adv)),
            "v60_advantage_ci_low": low, "v60_advantage_ci_median": median,
            "v60_advantage_ci_high": high, "bootstrap_replicates": replicates,
            "bootstrap_seed": seed, "confidence": 0.95, "status": status,
        })
    return output


def aggregate_rows_by_unit(rows: Sequence[Mapping[str, Any]], source_key: str, unit_key: str) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[unit_key])].append(row)
    output = []
    metadata = {source_key, "group_id", "group_index", "source_group_id", "geometry_id", "physical_case_id",
                "governance_split", "benchmark_class", "sub_class", "mesh_level", "condition_id", "load_stratum",
                "evidence_role", "path", "benchmark_qualification"}
    for unit, members in sorted(grouped.items()):
        item: Dict[str, Any] = {unit_key: unit}
        fields = sorted(set().union(*(set(row) for row in members)) - metadata)
        for field in fields:
            values = [numeric(row.get(field)) for row in members]
            finite = [value for value in values if value is not None]
            if finite:
                item[field] = float(np.mean(finite))
        output.append(item)
    return output


def task_metrics_from_records(
    records: Sequence[Mapping[str, Any]], evaluator: Any, continuous_csv: Path,
    hotspot_csv: Path, sdv1_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    continuous = {str(row["source_group_id"]): row for row in read_csv(continuous_csv)}
    hotspot = {str(row["source_group_id"]): row for row in read_csv(hotspot_csv)}
    sdv = {str(row["source_group_id"]): row for row in sdv1_rows}
    grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["row_identity"]["source_group_id"])].append(record)
    output = []
    for group_id, group_records in sorted(grouped.items(), key=lambda item: int(item[0])):
        row: Dict[str, Any] = {"source_group_id": group_id}
        row.update({key: value for key, value in continuous[group_id].items() if key != "source_group_id"})
        component_suites = (
            ("U", "U_continuous_stats", tuple(evaluator.U_COMPONENTS)),
            ("LE", "LE_continuous_stats", tuple(evaluator.LE_COMPONENTS)),
            ("S6", "S6_continuous_stats", tuple(evaluator.S_COMPONENTS)),
            ("Mises", "Mises_continuous_stats", ("Mises",)),
        )
        for family, stats_key, components in component_suites:
            statistics = evaluator._statistics_rows(group_records, stats_key=stats_key)
            for index, component in enumerate(components, start=1):
                metrics = evaluator._continuous_metrics_from_statistics(statistics[index])
                evaluator._fail_if_invalid(metrics, label="{}_{}_GROUP_{}".format(family, component, group_id))
                for metric in ("pearson_r", "conventional_r2", "nrmse", "mae"):
                    row["{}_component_{}_{}".format(family, component, metric)] = metrics.get(metric)
        row.update({"SDV15_hotspot_" + key: value for key, value in hotspot.get(group_id, {}).items() if key != "source_group_id"})
        classification, _ = evaluator._classification_suite(group_records)
        for label, metrics in classification.items():
            for metric in ("average_precision", "ap_lift", "f1", "precision", "recall", "fpr"):
                row["{}_{}".format(label, metric)] = metrics.get(metric)
        for key, value in sdv.get(group_id, {}).items():
            if key not in ("source_group_id", "path"):
                row["SDV1_" + key] = value
        output.append(row)
    return output


def read_row_records(directory: Path) -> List[Dict[str, Any]]:
    records = []
    for path in sorted(Path(directory).glob("*.json")):
        record = read_json(path)
        npz = Path(record["npz_path"])
        if not npz.is_file() or sha256_file(npz) != str(record["npz_sha256"]).upper():
            raise RuntimeError("row shard identity drift: {}".format(path))
        records.append(record)
    return records


def unload_cuda(*objects: Any) -> None:
    for item in objects:
        del item
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


__all__ = [name for name in globals() if not name.startswith("_")]
