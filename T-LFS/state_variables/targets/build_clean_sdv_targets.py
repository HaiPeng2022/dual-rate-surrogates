"""Build physical-space SDV14/SDV15 targets for the V60 clean Stage C2.

Only original train rows are accepted by the command-line audit.  This module
does not define or fit a generic SDV scaler:

* SDV14 is the instantaneous physical value from each selected snapshot.
* SDV15 is the per-node cumulative maximum over the authoritative three-frame
  chronology of a source group.
* activity and hotspot labels are defined only on native resin-projected nodes
  (MatTag 0 or 0.5; fiber MatTag 1 is excluded).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


sys.dont_write_bytecode = True
PROJECT_ROOT = Path(r"C:\paper\paperThree")
TARGET_ROOT = (
    PROJECT_ROOT
    / "V20"
    / "60_clean_physics_semantic_rebuild"
    / "06_stage_c2"
    / "targets"
)
ADAPTER_ROOT = PROJECT_ROOT / "V20" / "04_physical_data_adapter"
if str(ADAPTER_ROOT) not in sys.path:
    sys.path.insert(0, str(ADAPTER_ROOT))

from v20_physical_adapter import (  # noqa: E402
    load_legacy_scalers,
    recover_physical_graph,
    sha256_file,
)


DEFAULT_MANIFEST = (
    PROJECT_ROOT
    / "V20"
    / "60_clean_physics_semantic_rebuild"
    / "00_governance"
    / "clean_dev_manifest.csv"
)
DEFAULT_LEGACY_DIR = Path(r"H:\processed_dataset_all_models\scalers")
EPS14 = 1.0e-8
EPS15 = 1.0e-2
POLICY_ID = "V60_SDV14_INSTANTANEOUS_SDV15_THREE_SNAPSHOT_CUMMAX_V1"
AUTHORITATIVE_POLICY_PATH = (
    PROJECT_ROOT
    / "V20/47_stageC2_semantic_sdv"
    / "outputs_stageC2_policyA_20260714_031423"
    / "stageC2_target_policy_A.json"
)
AUTHORITATIVE_POLICY_ID = (
    "STAGEC2_POLICY_A_LABEL_BUCKETS_SDV15_3FRAME_CUMMAX_V1"
)
AUTHORITATIVE_POLICY_SHA256 = (
    "332A3F1D769A26E1686DFC642799303C193FD57B95E7B1AEEE69216341184449"
)
AUTHORITATIVE_POLICY_FILE_SHA256 = (
    "C7E3B0990D32BD90FD5BCCB57570DF557A5B4F6D8FE35876E496CABF10942746"
)
MAT_TAG_NATIVE_VALUES = (0.0, 0.5, 1.0)
SDV14_COLUMN = 2
SDV15_COLUMN = 3

GOVERNANCE_ROOT = (
    PROJECT_ROOT / "V20" / "60_clean_physics_semantic_rebuild" / "00_governance"
)
if str(GOVERNANCE_ROOT) not in sys.path:
    sys.path.insert(0, str(GOVERNANCE_ROOT))
from locked_test_guard import deny_protected_path  # noqa: E402


class SDVTargetContractError(ValueError):
    pass


def validate_authoritative_policy_a() -> dict[str, Any]:
    """Bind clean targets to the user-frozen label-derived Policy A."""

    path = deny_protected_path(AUTHORITATIVE_POLICY_PATH)
    if not path.is_file():
        raise SDVTargetContractError(
            f"authoritative Stage C2 Policy A is missing: {path}"
        )
    actual_file_sha256 = sha256_file(path).upper()
    if actual_file_sha256 != AUTHORITATIVE_POLICY_FILE_SHA256:
        raise SDVTargetContractError(
            "authoritative Stage C2 Policy A file SHA256 drift: "
            f"{actual_file_sha256}"
        )
    policy = json.loads(path.read_text(encoding="utf-8"))
    observed_policy_sha256 = str(
        (policy.get("validation") or {}).get("policy_hash", "")
    ).upper()
    required = {
        "policy_id": policy.get("policy_id") == AUTHORITATIVE_POLICY_ID,
        "policy_sha256": (
            observed_policy_sha256 == AUTHORITATIVE_POLICY_SHA256
        ),
        "explicit_user_approval": policy.get("explicit_user_approval") is True,
        "training_allowed": policy.get("training_allowed") is True,
        "failed_frame_semantics_preserved": (
            policy.get("frame_semantics_audit_verdict_preserved")
            == "FAIL_STAGEC_FRAME_SEMANTICS"
        ),
        "frame_role": (
            policy.get("frame_role")
            == "chronological_audit_and_sampling_only"
        ),
        "sdv14_target": (
            policy.get("sdv14_target") == "instantaneous_legacy_nodal"
        ),
        "sdv15_target": (
            policy.get("sdv15_target")
            == "within_group_three_selected_frame_cumulative_maximum"
        ),
        "bucket_rule": (
            policy.get("bucket_rule")
            == "label_derived_g14_g15_never_fixed_stage"
        ),
        "eps14": float(policy.get("eps14", -1.0)) == EPS14,
        "eps15": float(policy.get("eps15", -1.0)) == EPS15,
        "test_locked": policy.get("test_locked") is True,
        "official_test_target_rows_read": (
            int(policy.get("official_test_target_rows_read", -1)) == 0
        ),
    }
    failed = sorted(name for name, passed in required.items() if not passed)
    if failed:
        raise SDVTargetContractError(
            "authoritative Stage C2 Policy A contract failed: "
            + ", ".join(failed)
        )
    return {
        "path": str(path.resolve()),
        "file_sha256": actual_file_sha256,
        "policy_id": AUTHORITATIVE_POLICY_ID,
        "policy_sha256": AUTHORITATIVE_POLICY_SHA256,
        "frame_semantics_audit_verdict_preserved": (
            "FAIL_STAGEC_FRAME_SEMANTICS"
        ),
        "frame_role": "chronological_audit_and_sampling_only",
        "bucket_rule": "label_derived_g14_g15_never_fixed_stage",
        "fixed_stage_semantics_used": False,
        "state0_elastic_or_damage_free_claim_allowed": False,
        "locked_test_access_count": 0,
    }


@dataclass(frozen=True)
class PhysicalSDVFrame:
    source_group_id: int
    model_id: int
    sample_id: int
    frame_id: int
    frame_local_idx: int
    path: Path
    pos: np.ndarray
    mat_tag_native: np.ndarray
    node_type: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    sdv_physical: np.ndarray


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def sha256_json(value: Any) -> str:
    return sha256_bytes(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    )


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def load_original_train_rows(manifest_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    manifest_path = deny_protected_path(manifest_path)
    required = [
        "pt_file",
        "absolute_path",
        "data_source",
        "source_sample_id",
        "model_id",
        "sample_id",
        "frame_id",
        "frame_local_idx",
        "split_group",
        "split",
        "include_in_training",
    ]
    frame = pd.read_csv(manifest_path, usecols=required, low_memory=False)
    selected = frame.loc[
        bool_series(frame["include_in_training"])
        & frame["split"].astype(str).str.lower().eq("train")
        & frame["data_source"].astype(str).str.lower().eq("original")
    ].copy()
    for name in (
        "source_sample_id",
        "model_id",
        "sample_id",
        "frame_id",
        "frame_local_idx",
        "split_group",
    ):
        selected[name] = pd.to_numeric(selected[name], errors="raise").astype(int)
    if not bool((selected["source_sample_id"] == selected["split_group"]).all()):
        raise SDVTargetContractError(
            "source_sample_id and split_group must identify the same source group"
        )
    selected = selected.sort_values(
        ["split_group", "frame_local_idx", "frame_id", "pt_file"],
        kind="mergesort",
    ).reset_index(drop=True)
    counts = selected.groupby("split_group").size()
    if len(selected) != 12240 or len(counts) != 4080 or not bool((counts == 3).all()):
        raise SDVTargetContractError(
            f"train scope must be 4,080 groups/12,240 rows/3 frames; "
            f"observed {len(counts)}/{len(selected)}"
        )
    local_indices = (
        selected.groupby("split_group")["frame_local_idx"]
        .apply(lambda values: tuple(sorted(values.tolist())))
    )
    if not bool(local_indices.map(lambda value: value == (0, 1, 2)).all()):
        raise SDVTargetContractError("each train group must contain frame_local_idx 0,1,2")
    groups = sorted(int(value) for value in selected["split_group"].unique())
    return selected, {
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path).upper(),
        "fit_split": "train",
        "original_only": True,
        "row_count": int(len(selected)),
        "group_count": int(len(groups)),
        "group_ids_sha256": sha256_json(groups),
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }


def native_resin_mask(mat_tag_native: np.ndarray, atol: float = 0.0) -> np.ndarray:
    values = np.asarray(mat_tag_native, dtype=np.float64)
    if float(atol) != 0.0:
        raise SDVTargetContractError(
            "FAIL_V60_C2_NATIVE_DOMAIN_EXACT: nonzero MatTag tolerance is forbidden"
        )
    if values.ndim != 1 or not np.isfinite(values).all():
        raise SDVTargetContractError("MatTag must be a finite one-dimensional array")
    matrix = values == 0.0
    interface = values == 0.5
    fiber = values == 1.0
    if not bool((matrix | interface | fiber).all()):
        unknown = np.unique(values[~(matrix | interface | fiber)]).tolist()
        raise SDVTargetContractError(
            f"MatTag is not native 0/0.5/1; unknown={unknown[:10]}"
        )
    return matrix | interface


def exact_native_domain_audit(
    mat_tag_native: np.ndarray,
    node_type: np.ndarray,
    *,
    source_path: str | Path,
) -> dict[str, Any]:
    """Fail closed on the two categorical source domains.

    MatTag and NodeType are categorical source fields, not approximately
    continuous quantities.  The formal cache therefore accepts only their
    exact finite stored values and records the source path in every failure.
    """

    path = str(Path(source_path))
    mat_tag = np.asarray(mat_tag_native, dtype=np.float64)
    node = np.asarray(node_type, dtype=np.float64)
    if mat_tag.ndim != 1 or node.ndim != 1 or mat_tag.shape != node.shape:
        raise SDVTargetContractError(
            "FAIL_V60_C2_NATIVE_DOMAIN_SHAPE: "
            f"source={path} MatTag={mat_tag.shape} NodeType={node.shape}"
        )
    mat_finite = np.isfinite(mat_tag)
    node_finite = np.isfinite(node)
    mat_valid = mat_finite & np.isin(mat_tag, (0.0, 0.5, 1.0))
    node_valid = node_finite & np.isin(node, (0.0, 1.0))
    invalid_mat_count = int((~mat_valid).sum())
    invalid_node_count = int((~node_valid).sum())
    if invalid_mat_count or invalid_node_count:
        invalid_mat = np.unique(mat_tag[~mat_valid])[:10].tolist()
        invalid_node = np.unique(node[~node_valid])[:10].tolist()
        raise SDVTargetContractError(
            "FAIL_V60_C2_NATIVE_DOMAIN_EXACT: "
            f"source={path} invalid_MatTag_count={invalid_mat_count} "
            f"invalid_NodeType_count={invalid_node_count} "
            f"invalid_MatTag_examples={invalid_mat} "
            f"invalid_NodeType_examples={invalid_node}"
        )
    return {
        "source_path": path,
        "node_count": int(mat_tag.size),
        "mat_tag_value_counts": {
            "0": int((mat_tag == 0.0).sum()),
            "0.5": int((mat_tag == 0.5).sum()),
            "1": int((mat_tag == 1.0).sum()),
        },
        "node_type_value_counts": {
            "0": int((node == 0.0).sum()),
            "1": int((node == 1.0).sum()),
        },
        "invalid_mat_tag_count": 0,
        "invalid_node_type_count": 0,
        "finite": True,
        "exact_domain": True,
    }


def _hash_array(digest: "hashlib._Hash", name: str, array: np.ndarray) -> None:
    canonical = np.ascontiguousarray(array)
    digest.update(name.encode("utf-8"))
    digest.update(str(canonical.shape).encode("ascii"))
    digest.update(canonical.dtype.str.encode("ascii"))
    digest.update(canonical.tobytes())


def node_order_hash(frame: PhysicalSDVFrame) -> str:
    digest = hashlib.sha256()
    implicit_node_index = np.arange(len(frame.pos), dtype=np.int64)
    _hash_array(digest, "implicit_node_index", implicit_node_index)
    _hash_array(digest, "pos", np.asarray(frame.pos, dtype=np.float64))
    _hash_array(
        digest, "mat_tag_native", np.asarray(frame.mat_tag_native, dtype=np.float64)
    )
    _hash_array(digest, "node_type", np.asarray(frame.node_type, dtype=np.float64))
    _hash_array(digest, "edge_index", np.asarray(frame.edge_index, dtype=np.int64))
    _hash_array(digest, "edge_attr", np.asarray(frame.edge_attr, dtype=np.float64))
    return digest.hexdigest().upper()


def assert_three_frame_alignment(frames: Sequence[PhysicalSDVFrame]) -> list[PhysicalSDVFrame]:
    if len(frames) != 3:
        raise SDVTargetContractError(f"expected exactly three frames, got {len(frames)}")
    ordered = sorted(frames, key=lambda frame: frame.frame_local_idx)
    if [frame.frame_local_idx for frame in ordered] != [0, 1, 2]:
        raise SDVTargetContractError("authoritative frame_local_idx must be 0,1,2")
    frame_ids = [frame.frame_id for frame in ordered]
    if len(set(frame_ids)) != 3 or not (
        frame_ids[0] < frame_ids[1] < frame_ids[2]
    ):
        raise SDVTargetContractError(
            "authoritative FrameID values must be unique and strictly "
            f"increasing in frame_local_idx order; observed={frame_ids}"
        )
    groups = {frame.source_group_id for frame in ordered}
    samples = {frame.sample_id for frame in ordered}
    models = {frame.model_id for frame in ordered}
    if len(groups) != 1 or len(samples) != 1 or len(models) != 1:
        raise SDVTargetContractError("three frames do not belong to one source group")
    reference = ordered[0]
    reference_hash = node_order_hash(reference)
    for frame in ordered[1:]:
        if node_order_hash(frame) != reference_hash:
            raise SDVTargetContractError(
                f"node/order/graph alignment differs at frame_local_idx={frame.frame_local_idx}"
            )
    return ordered


def build_hotspot_labels(
    corrected_sdv15: np.ndarray,
    resin_mask: np.ndarray,
    *,
    eps15: float = EPS15,
    budget_fraction: float = 0.05,
) -> tuple[np.ndarray, dict[str, Any]]:
    values = np.asarray(corrected_sdv15, dtype=np.float64)
    resin = np.asarray(resin_mask, dtype=bool)
    if values.ndim != 1 or values.shape != resin.shape:
        raise SDVTargetContractError("hotspot values/mask shape mismatch")
    active = resin & (values >= eps15)
    labels = np.zeros(len(values), dtype=bool)
    active_indices = np.flatnonzero(active)
    resin_count = int(resin.sum())
    retrieval_budget = int(np.ceil(budget_fraction * resin_count))
    if len(active_indices):
        true_hotspot_count = min(len(active_indices), retrieval_budget)
        ranked_local = np.argsort(-values[active_indices], kind="mergesort")
        labels[active_indices[ranked_local[:true_hotspot_count]]] = True
    else:
        true_hotspot_count = 0
    return labels, {
        "graph_damage_active": bool(len(active_indices) > 0),
        "resin_node_count": resin_count,
        "active_node_count": int(len(active_indices)),
        "retrieval_budget": retrieval_budget,
        "true_hotspot_count": int(true_hotspot_count),
        "zero_nodes_used_to_pad_hotspot": 0,
    }


def build_group_targets(
    frames: Sequence[PhysicalSDVFrame],
    *,
    eps14: float = EPS14,
    eps15: float = EPS15,
) -> dict[str, Any]:
    native_domain_by_object = {
        id(frame): exact_native_domain_audit(
            frame.mat_tag_native,
            frame.node_type,
            source_path=frame.path,
        )
        for frame in frames
    }
    ordered = assert_three_frame_alignment(frames)
    native_domain_audits = [
        native_domain_by_object[id(frame)] for frame in ordered
    ]
    reference = ordered[0]
    resin = native_resin_mask(reference.mat_tag_native)
    sdv = np.stack(
        [np.asarray(frame.sdv_physical, dtype=np.float64) for frame in ordered],
        axis=0,
    )
    if sdv.ndim != 3 or sdv.shape[2] != 5:
        raise SDVTargetContractError(f"physical SDV shape must be [3,N,5], got {sdv.shape}")
    if not np.isfinite(sdv).all():
        raise SDVTargetContractError("physical SDV contains NaN/Inf")

    sdv14_instantaneous = sdv[:, :, SDV14_COLUMN].copy()
    sdv15_raw = sdv[:, :, SDV15_COLUMN].copy()
    sdv15_envelope = np.maximum.accumulate(sdv15_raw, axis=0)
    if not np.array_equal(sdv14_instantaneous, sdv[:, :, SDV14_COLUMN]):
        raise SDVTargetContractError("SDV14 instantaneous target was modified")
    if np.any(np.diff(sdv15_envelope, axis=0) < -1e-12):
        raise SDVTargetContractError("SDV15 envelope is not monotone")

    z14 = (sdv14_instantaneous > eps14) & resin[None, :]
    z15 = (sdv15_envelope >= eps15) & resin[None, :]
    hotspot = np.zeros_like(z15, dtype=bool)
    hotspot_metadata: list[dict[str, Any]] = []
    for frame_index in range(3):
        hotspot[frame_index], metadata = build_hotspot_labels(
            sdv15_envelope[frame_index], resin, eps15=eps15
        )
        metadata["frame_local_idx"] = frame_index
        hotspot_metadata.append(metadata)

    return {
        "source_group_id": reference.source_group_id,
        "model_id": reference.model_id,
        "sample_id": reference.sample_id,
        "frame_ids": np.asarray([frame.frame_id for frame in ordered], dtype=np.int64),
        "frame_local_indices": np.asarray([0, 1, 2], dtype=np.int64),
        "implicit_node_id": np.arange(len(reference.pos), dtype=np.int64),
        "node_order_hash": node_order_hash(reference),
        "pos": np.asarray(reference.pos, dtype=np.float64),
        "mat_tag_native": np.asarray(reference.mat_tag_native, dtype=np.float64),
        "node_type": np.asarray(reference.node_type, dtype=np.float64),
        "resin_projected_mask": resin,
        "sdv14_physical_instantaneous": sdv14_instantaneous,
        "sdv14_active": z14,
        "sdv15_physical_raw": sdv15_raw,
        "sdv15_physical_three_snapshot_envelope": sdv15_envelope,
        "sdv15_active": z15,
        "sdv15_true_hotspot": hotspot,
        "hotspot_metadata": hotspot_metadata,
        "native_domain_audits": native_domain_audits,
        "eps14": eps14,
        "eps15": eps15,
    }


def frame_from_graph(row: pd.Series, physical: Any) -> PhysicalSDVFrame:
    return PhysicalSDVFrame(
        source_group_id=int(row["split_group"]),
        model_id=int(row["model_id"]),
        sample_id=int(row["sample_id"]),
        frame_id=int(row["frame_id"]),
        frame_local_idx=int(row["frame_local_idx"]),
        path=Path(str(row["absolute_path"])),
        pos=np.asarray(physical.pos, dtype=np.float64),
        mat_tag_native=np.asarray(physical.mat_tag, dtype=np.float64),
        node_type=np.asarray(physical.node_type, dtype=np.float64),
        edge_index=np.asarray(physical.edge_index, dtype=np.int64),
        edge_attr=np.asarray(physical.edge_attr, dtype=np.float64),
        sdv_physical=np.asarray(physical.sdv, dtype=np.float64),
    )


def assert_manifest_physical_identity(
    row: pd.Series | Mapping[str, Any],
    physical: Any,
) -> None:
    """Bind a decoded PT to its exact train-manifest and macro-row identity."""

    expected_path = Path(str(row["absolute_path"])).resolve()
    observed_path = Path(str(physical.path)).resolve()
    expected_macro_row = (
        int(row["source_sample_id"]) * 3
        + int(row["frame_local_idx"])
    )
    expected_metadata = {
        "model_id": int(row["model_id"]),
        "sample_id": int(row["sample_id"]),
        "frame_local_idx": int(row["frame_local_idx"]),
        "frame_id": int(row["frame_id"]),
        "macro_row": expected_macro_row,
    }
    mismatches = {
        name: {
            "expected": expected,
            "observed": physical.metadata.get(name),
        }
        for name, expected in expected_metadata.items()
        if physical.metadata.get(name) != expected
    }
    if observed_path != expected_path:
        mismatches["absolute_path"] = {
            "expected": str(expected_path),
            "observed": str(observed_path),
        }
    if mismatches:
        raise SDVTargetContractError(
            "PT metadata differs from train manifest: "
            + json.dumps(mismatches, sort_keys=True)
        )


def group_summary(targets: dict[str, Any]) -> dict[str, Any]:
    sdv15_raw = targets["sdv15_physical_raw"]
    corrected = targets["sdv15_physical_three_snapshot_envelope"]
    resin = targets["resin_projected_mask"]
    return {
        "source_group_id": int(targets["source_group_id"]),
        "model_id": int(targets["model_id"]),
        "sample_id": int(targets["sample_id"]),
        "node_count": int(len(resin)),
        "resin_node_count": int(resin.sum()),
        "node_order_hash": targets["node_order_hash"],
        "sdv14_active_counts": [
            int(values.sum()) for values in targets["sdv14_active"]
        ],
        "sdv15_raw_active_counts": [
            int(((values >= targets["eps15"]) & resin).sum()) for values in sdv15_raw
        ],
        "sdv15_corrected_active_counts": [
            int(values.sum()) for values in targets["sdv15_active"]
        ],
        "sdv15_modified_counts": [
            int((np.abs(corrected[index] - sdv15_raw[index]) > 0).sum())
            for index in range(3)
        ],
        "sdv15_corrected_monotonic_violations": int(
            (np.diff(corrected, axis=0) < -1e-12).sum()
        ),
        "hotspot": targets["hotspot_metadata"],
    }


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    rows, manifest_audit = load_original_train_rows(Path(args.manifest))
    groups = sorted(int(value) for value in rows["split_group"].unique())
    selected_groups = groups[: int(args.audit_groups)]
    if not selected_groups:
        raise SDVTargetContractError("--audit_groups must be positive")
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else TARGET_ROOT / "audit_outputs" / f"groups_{len(selected_groups)}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    legacy_dir = Path(args.legacy_scaler_dir)
    legacy = load_legacy_scalers(
        legacy_dir / "macro_scaler.pkl",
        legacy_dir / "micro_u_scaler.pkl",
        legacy_dir / "micro_s_scaler.pkl",
        legacy_dir / "micro_le_scaler.pkl",
    )
    summaries: list[dict[str, Any]] = []
    for group in selected_groups:
        group_rows = rows.loc[rows["split_group"] == group].sort_values(
            "frame_local_idx", kind="mergesort"
        )
        frames: list[PhysicalSDVFrame] = []
        for _, row in group_rows.iterrows():
            physical = recover_physical_graph(
                deny_protected_path(Path(str(row["absolute_path"]))),
                legacy,
                require_metadata=True,
            )
            assert_manifest_physical_identity(row, physical)
            frames.append(frame_from_graph(row, physical))
        targets = build_group_targets(frames)
        summary = group_summary(targets)
        summaries.append(summary)
        atomic_npz(
            output_dir / f"group_{group}_physical_sdv_targets.npz",
            frame_ids=targets["frame_ids"],
            frame_local_indices=targets["frame_local_indices"],
            implicit_node_id=targets["implicit_node_id"],
            pos=targets["pos"],
            mat_tag_native=targets["mat_tag_native"],
            node_type=targets["node_type"],
            resin_projected_mask=targets["resin_projected_mask"],
            sdv14_physical_instantaneous=targets["sdv14_physical_instantaneous"],
            sdv14_active=targets["sdv14_active"],
            sdv15_physical_raw=targets["sdv15_physical_raw"],
            sdv15_physical_three_snapshot_envelope=targets[
                "sdv15_physical_three_snapshot_envelope"
            ],
            sdv15_active=targets["sdv15_active"],
            sdv15_true_hotspot=targets["sdv15_true_hotspot"],
        )
        atomic_json(output_dir / f"group_{group}_summary.json", summary)

    csv_path = output_dir / "sdv_target_group_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "source_group_id",
            "model_id",
            "sample_id",
            "node_count",
            "resin_node_count",
            "node_order_hash",
            "sdv14_active_counts",
            "sdv15_raw_active_counts",
            "sdv15_corrected_active_counts",
            "sdv15_modified_counts",
            "sdv15_corrected_monotonic_violations",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(
                {
                    key: (
                        json.dumps(summary[key])
                        if isinstance(summary[key], list)
                        else summary[key]
                    )
                    for key in fields
                }
            )
    formal_complete = len(selected_groups) == int(manifest_audit["group_count"])
    report = {
        "verdict": (
            "PASS_V60_CLEAN_SDV_TARGET_AUDIT"
            if formal_complete
            else "PASS_V60_CLEAN_SDV_TARGET_AUDIT_PARTIAL"
        ),
        "formal_complete": formal_complete,
        "policy_id": POLICY_ID,
        "target_semantics": {
            "SDV14": "PHYSICAL_INSTANTANEOUS",
            "SDV15": "PHYSICAL_THREE_SNAPSHOT_CUMULATIVE_ENVELOPE",
            "cummax_axis": "authoritative_frame_local_idx_0_1_2",
            "value_sorting": False,
        },
        "eps14": EPS14,
        "eps15": EPS15,
        "resin_mask": "native MatTag == 0 or 0.5",
        "fiber_excluded": True,
        "no_damage_graph_hotspot": "ALL_ZERO_AND_RETRIEVAL_METRICS_NA",
        "manifest_audit": manifest_audit,
        "audit_group_count": len(selected_groups),
        "audit_group_ids": selected_groups,
        "audit_group_ids_sha256": sha256_json(selected_groups),
        "group_summaries": summaries,
        "legacy_decoder_sha256": {
            key: value.upper() for key, value in legacy.sha256.items()
        },
        "physical_adapter_sha256": sha256_file(
            ADAPTER_ROOT / "v20_physical_adapter.py"
        ).upper(),
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
        "cache_contract": (
            "one compressed, node-order-hashed physical semantic target file "
            "per train source group; no validation/test targets"
        ),
        "completed_at_utc": utc_now(),
    }
    atomic_json(output_dir / "clean_sdv_target_audit.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--legacy_scaler_dir", type=Path, default=DEFAULT_LEGACY_DIR)
    parser.add_argument("--audit_groups", type=int, default=1)
    parser.add_argument("--output_dir", type=Path)
    args = parser.parse_args()
    if args.audit_groups <= 0:
        parser.error("--audit_groups must be positive")
    return args


if __name__ == "__main__":
    print(json.dumps(run_audit(parse_args()), indent=2), flush=True)
