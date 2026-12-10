"""Strict data/target adapters for clean Stage C2 training and validation."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


V60_ROOT = Path(__file__).resolve().parents[1]
GOVERNANCE = V60_ROOT / "00_governance"
DATA_CONTRACT = V60_ROOT / "01_data_contract"
TARGETS_DIR = Path(__file__).resolve().parent / "targets"
for directory in (GOVERNANCE, DATA_CONTRACT, TARGETS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from locked_test_guard import (  # noqa: E402
    assert_allowed_split,
    assert_zero_locked_test_access,
    deny_protected_command,
    deny_protected_path,
    install_python_open_audit_hook,
)

install_python_open_audit_hook()
deny_protected_command(sys.argv)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from build_clean_sdv_targets import (  # noqa: E402
    AUTHORITATIVE_POLICY_FILE_SHA256,
    AUTHORITATIVE_POLICY_ID,
    AUTHORITATIVE_POLICY_SHA256,
    EPS14,
    EPS15,
    build_hotspot_labels,
    sha256_json,
    validate_authoritative_policy_a,
)
from stagec2_target_schema import (  # noqa: E402
    validate_stagec2_target_keys,
)
from run_formal_clean_sdv_target_cache import (  # noqa: E402
    CACHE_FORMAT,
    FORMAL_VERDICT,
    POLICY_ID,
    SDV14_TRANSFORM_FORMAT,
    cache_paths,
)


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _require_sha256(value: Any, *, field: str) -> str:
    observed = str(value or "").upper()
    if len(observed) != 64 or any(
        character not in "0123456789ABCDEF" for character in observed
    ):
        raise RuntimeError(
            f"FAIL_CLEAN_STAGEC2_TARGET_CACHE_INVALID_SHA256: {field}"
        )
    return observed


def _same_resolved_path(left: str | Path, right: str | Path) -> bool:
    return deny_protected_path(left).resolve() == deny_protected_path(right).resolve()


def _bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def load_clean_dev_rows(manifest_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = deny_protected_path(manifest_path)
    frame = pd.read_csv(path, low_memory=False)
    required = {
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
        "orientation_file",
        "orientation_hash",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"clean dev manifest missing columns: {sorted(missing)}")
    selected = frame.loc[
        _bool_series(frame["include_in_training"])
        & frame["data_source"].astype(str).str.lower().eq("original")
    ].copy()
    selected["split"] = selected["split"].map(assert_allowed_split)
    for name in (
        "source_sample_id",
        "model_id",
        "sample_id",
        "frame_id",
        "frame_local_idx",
        "split_group",
    ):
        selected[name] = pd.to_numeric(selected[name], errors="raise").astype(int)
    train = selected.loc[selected["split"].eq("train")].copy()
    validation = selected.loc[selected["split"].eq("val")].copy()
    for subset, expected_groups, expected_rows, name in (
        (train, 4080, 12240, "train"),
        (validation, 510, 1530, "validation"),
    ):
        counts = subset.groupby("split_group").size()
        if (
            len(subset) != expected_rows
            or len(counts) != expected_groups
            or not bool((counts == 3).all())
        ):
            raise RuntimeError(
                f"clean {name} scope mismatch: groups={len(counts)}, "
                f"rows={len(subset)}"
            )
        chronology = subset.groupby("split_group")["frame_local_idx"].apply(
            lambda values: tuple(sorted(int(value) for value in values))
        )
        if not bool(chronology.map(lambda value: value == (0, 1, 2)).all()):
            raise RuntimeError(f"clean {name} chronology is not 0/1/2")
        for group_id, group_rows in subset.groupby(
            "split_group", sort=False
        ):
            ordered = group_rows.sort_values(
                "frame_local_idx", kind="mergesort"
            )
            frame_ids = tuple(int(value) for value in ordered["frame_id"])
            if any(
                right <= left
                for left, right in zip(frame_ids, frame_ids[1:])
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_MANIFEST_FRAME_ID_CHRONOLOGY: "
                    f"split={name} group={group_id} frame_ids={frame_ids}"
                )
            for identity_name in (
                "source_sample_id",
                "model_id",
                "sample_id",
            ):
                if ordered[identity_name].nunique(dropna=False) != 1:
                    raise RuntimeError(
                        "FAIL_CLEAN_STAGEC2_MANIFEST_GROUP_IDENTITY: "
                        f"split={name} group={group_id} "
                        f"field={identity_name}"
                    )
            if int(ordered["source_sample_id"].iloc[0]) != int(group_id):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_MANIFEST_SOURCE_GROUP_IDENTITY: "
                    f"split={name} group={group_id}"
                )
    overlap = set(train["split_group"]).intersection(validation["split_group"])
    if overlap:
        raise RuntimeError(f"train/validation group leakage: {sorted(overlap)[:5]}")
    train.sort_values(
        ["split_group", "frame_local_idx"], kind="mergesort", inplace=True
    )
    validation.sort_values(
        ["split_group", "frame_local_idx"], kind="mergesort", inplace=True
    )
    return train.reset_index(drop=True), validation.reset_index(drop=True)


class FormalTrainTargetCache:
    """No-memory-cache reader for the completed 4,080-group target cache."""

    def __init__(self, formal_report_path: str | Path) -> None:
        self.report_path = deny_protected_path(formal_report_path)
        self.authoritative_policy = validate_authoritative_policy_a()
        report = json.loads(self.report_path.read_text(encoding="utf-8"))
        assert_zero_locked_test_access(report.get("locked_test_access_count"))
        if report.get("verdict") != FORMAL_VERDICT or not bool(
            report.get("formal_complete")
        ):
            raise RuntimeError("FAIL_CLEAN_STAGEC2_FORMAL_TARGET_CACHE_INCOMPLETE")
        if (
            int(report.get("requested_group_count", -1)) != 4080
            or int(report.get("row_count", -1)) != 12240
            or int(report.get("corrected_monotonic_violation_count", -1)) != 0
            or int(report.get("no_damage_hotspot_violation_count", -1)) != 0
        ):
            raise RuntimeError("FAIL_CLEAN_STAGEC2_FORMAL_TARGET_CACHE_GATE")
        native_domain_audit = report.get("native_domain_audit") or {}
        if (
            native_domain_audit.get("verdict")
            != "PASS_V60_C2_FULL_TRAIN_NATIVE_DOMAINS"
            or int(native_domain_audit.get("group_count", -1)) != 4080
            or int(native_domain_audit.get("source_row_count", -1)) != 12240
            or int(native_domain_audit.get("invalid_mat_tag_count", -1)) != 0
            or int(native_domain_audit.get("invalid_node_type_count", -1))
            != 0
            or native_domain_audit.get("mat_tag_contract")
            != "FINITE_EXACT_SET_{0,0.5,1}"
            or native_domain_audit.get("node_type_contract")
            != "FINITE_EXACT_SET_{0,1}"
            or native_domain_audit.get("repair_applied") is not False
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_FORMAL_NATIVE_CATEGORICAL_DOMAIN"
            )
        if report.get("cache_format") != CACHE_FORMAT:
            raise RuntimeError("FAIL_CLEAN_STAGEC2_TARGET_CACHE_FORMAT")
        if report.get("policy_id") != POLICY_ID:
            raise RuntimeError("FAIL_CLEAN_STAGEC2_TARGET_POLICY")
        cache_root = self.report_path.parent
        provenance_path = cache_root / "execution_provenance_v2.json"
        provenance_gate_path = (
            cache_root / "PASS_V60_FORMAL_TARGET_CACHE_V2_PROVENANCE.gate"
        )
        if not provenance_path.is_file() or not provenance_gate_path.is_file():
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_V2_PROVENANCE_MISSING"
            )
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        provenance_gate = json.loads(
            provenance_gate_path.read_text(encoding="utf-8")
        )
        provenance_verdict = "PASS_V60_FORMAL_TARGET_CACHE_V2_PROVENANCE"
        if (
            provenance.get("verdict") != provenance_verdict
            or provenance_gate.get("verdict") != provenance_verdict
            or str(provenance.get("formal_report_sha256", "")).upper()
            != sha256_file(self.report_path)
            or str(provenance_gate.get("provenance_sha256", "")).upper()
            != sha256_file(provenance_path)
            or provenance.get("native_domain_audit") != native_domain_audit
            or provenance_gate.get("native_domain_audit")
            != native_domain_audit
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_V2_PROVENANCE_GATE"
            )
        artifact_path = deny_protected_path(
            provenance.get("artifact_manifest_path", "")
        )
        cache_index_path = deny_protected_path(
            report.get("cache_index_path", "")
        )
        if not artifact_path.is_file() or not cache_index_path.is_file():
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_V2_ARTIFACT_MISSING"
            )
        artifact_sha256 = sha256_file(artifact_path)
        cache_index_sha256 = sha256_file(cache_index_path)
        artifact_manifest = json.loads(artifact_path.read_text(encoding="utf-8"))
        if (
            artifact_sha256
            != str(provenance.get("artifact_manifest_sha256", "")).upper()
            or artifact_sha256
            != str(
                provenance_gate.get("artifact_manifest_sha256", "")
            ).upper()
            or cache_index_sha256
            != str(report.get("cache_index_sha256", "")).upper()
            or cache_index_sha256
            != str(artifact_manifest.get("cache_index_sha256", "")).upper()
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_V2_ARTIFACT_HASH"
            )

        output_files = report.get("output_files") or {}
        transform_report = report.get("transform_report") or {}
        if not bool(transform_report.get("formal_complete")):
            raise RuntimeError("FAIL_CLEAN_STAGEC2_SDV14_TRANSFORM_INCOMPLETE")
        transform_path = deny_protected_path(
            transform_report.get("transform_path", "")
        )
        transform_report_path = (
            cache_root / "sdv14_positive_transform_report.json"
        )
        expected_artifact_paths = {
            "formal_report": self.report_path,
            "cache_index": cache_index_path,
            "group_cache_index_csv": (
                cache_root / "stageC2_group_cache_index.csv"
            ),
            "group_buckets": deny_protected_path(
                output_files.get("group_buckets", "")
            ),
            "row_buckets": deny_protected_path(
                output_files.get("row_buckets", "")
            ),
            "class_region_state_family_counts": deny_protected_path(
                output_files.get("class_region_state_family_counts", "")
            ),
            "sdv14_positive_transform_report": transform_report_path,
            "sdv14_positive_transform": transform_path,
        }
        artifact_entries = artifact_manifest.get("artifacts")
        if (
            artifact_manifest.get("verdict") != FORMAL_VERDICT
            or artifact_manifest.get("formal_complete") is not True
            or str(artifact_manifest.get("manifest_sha256", "")).upper()
            != str(report["manifest_audit"]["manifest_sha256"]).upper()
            or not isinstance(artifact_entries, Mapping)
            or set(artifact_entries) != set(expected_artifact_paths)
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_V2_ARTIFACT_MANIFEST"
            )
        verified_artifact_hashes: dict[str, str] = {}
        for name, expected_path in expected_artifact_paths.items():
            entry = artifact_entries.get(name)
            if not isinstance(entry, Mapping):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_TARGET_CACHE_V2_ARTIFACT_ENTRY: "
                    f"{name}"
                )
            entry_path = deny_protected_path(entry.get("path", ""))
            if (
                not _same_resolved_path(entry_path, expected_path)
                or not entry_path.is_file()
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_TARGET_CACHE_V2_ARTIFACT_PATH: "
                    f"{name}"
                )
            expected_sha256 = _require_sha256(
                entry.get("sha256"), field=f"artifacts.{name}.sha256"
            )
            observed_sha256 = sha256_file(entry_path)
            if observed_sha256 != expected_sha256:
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_TARGET_CACHE_V2_ARTIFACT_CONTENT: "
                    f"{name}"
                )
            verified_artifact_hashes[name] = observed_sha256
        if (
            verified_artifact_hashes["formal_report"]
            != sha256_file(self.report_path)
            or verified_artifact_hashes["cache_index"] != cache_index_sha256
            or verified_artifact_hashes["sdv14_positive_transform"]
            != _require_sha256(
                transform_report.get("transform_sha256"),
                field="transform_report.transform_sha256",
            )
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_V2_ARTIFACT_CROSS_BINDING"
            )
        saved_transform_report = json.loads(
            transform_report_path.read_text(encoding="utf-8")
        )
        if saved_transform_report != transform_report:
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_SDV14_TRANSFORM_REPORT_DRIFT"
            )

        cache_index = json.loads(cache_index_path.read_text(encoding="utf-8"))
        entries = cache_index.get("entries")
        if (
            cache_index.get("cache_format") != CACHE_FORMAT
            or cache_index.get("policy_id") != POLICY_ID
            or cache_index.get("formal_complete") is not True
            or int(cache_index.get("group_count", -1)) != 4080
            or int(cache_index.get("row_count", -1)) != 12240
            or str(cache_index.get("manifest_sha256", "")).upper()
            != str(report["manifest_audit"]["manifest_sha256"]).upper()
            or not isinstance(entries, list)
            or len(entries) != 4080
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_IMMUTABLE_INDEX_STRUCTURE"
            )
        if sha256_json(entries) != _require_sha256(
            cache_index.get("entries_sha256"),
            field="cache_index.entries_sha256",
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_IMMUTABLE_INDEX_ENTRIES_SHA256"
            )
        index_entries: dict[int, dict[str, Any]] = {}
        ordered_group_ids: list[int] = []
        required_entry_fields = {
            "source_group_id",
            "node_order_hash",
            "semantic_payload_sha256",
            "cache_npz_sha256",
            "metadata_sha256",
        }
        for position, entry in enumerate(entries):
            if not isinstance(entry, Mapping) or not required_entry_fields.issubset(
                entry
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_TARGET_CACHE_IMMUTABLE_INDEX_ENTRY: "
                    f"{position}"
                )
            group_id = int(entry["source_group_id"])
            if group_id in index_entries:
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_TARGET_CACHE_IMMUTABLE_INDEX_DUPLICATE: "
                    f"{group_id}"
                )
            normalized = dict(entry)
            for field in (
                "node_order_hash",
                "semantic_payload_sha256",
                "cache_npz_sha256",
                "metadata_sha256",
            ):
                normalized[field] = _require_sha256(
                    entry.get(field),
                    field=f"cache_index.entries[{position}].{field}",
                )
            index_entries[group_id] = normalized
            ordered_group_ids.append(group_id)
        if ordered_group_ids != sorted(ordered_group_ids):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_IMMUTABLE_INDEX_ORDER"
            )
        group_ids_sha256 = sha256_json(ordered_group_ids)
        if (
            group_ids_sha256
            != _require_sha256(
                cache_index.get("group_ids_sha256"),
                field="cache_index.group_ids_sha256",
            )
            or group_ids_sha256
            != _require_sha256(
                report["manifest_audit"].get("group_ids_sha256"),
                field="manifest_audit.group_ids_sha256",
            )
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_IMMUTABLE_INDEX_GROUPS"
            )
        self._cache_index_entries = index_entries
        self.provenance_binding = {
            "verdict": provenance_verdict,
            "provenance_path": str(provenance_path.resolve()),
            "provenance_sha256": sha256_file(provenance_path),
            "provenance_gate_path": str(provenance_gate_path.resolve()),
            "provenance_gate_sha256": sha256_file(provenance_gate_path),
            "artifact_manifest_path": str(artifact_path.resolve()),
            "artifact_manifest_sha256": artifact_sha256,
            "artifact_hashes": verified_artifact_hashes,
            "cache_index_path": str(cache_index_path.resolve()),
            "cache_index_sha256": cache_index_sha256,
            "cache_index_entries_sha256": str(
                cache_index["entries_sha256"]
            ).upper(),
            "cache_index_group_count": len(index_entries),
        }
        policy = report.get("authoritative_policy") or {}
        if (
            policy.get("policy_id") != AUTHORITATIVE_POLICY_ID
            or str(policy.get("policy_sha256", "")).upper()
            != AUTHORITATIVE_POLICY_SHA256
            or str(policy.get("file_sha256", "")).upper()
            != AUTHORITATIVE_POLICY_FILE_SHA256
            or policy.get("frame_role")
            != "chronological_audit_and_sampling_only"
            or policy.get("bucket_rule")
            != "label_derived_g14_g15_never_fixed_stage"
            or policy.get("state0_elastic_or_damage_free_claim_allowed")
            is not False
        ):
            raise RuntimeError("FAIL_CLEAN_STAGEC2_AUTHORITATIVE_POLICY_A")
        self.report = report
        self.cache_dir = deny_protected_path(report["cache_dir"])
        if not _same_resolved_path(self.cache_dir, cache_root / "group_cache"):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_V2_CACHE_DIR_PATH"
            )
        self.group_buckets_path = deny_protected_path(
            report["output_files"]["group_buckets"]
        )
        self.row_buckets_path = deny_protected_path(
            report["output_files"]["row_buckets"]
        )
        self.transform_path = transform_path
        transform_artifact = joblib.load(self.transform_path)
        assert_zero_locked_test_access(
            transform_artifact.get("locked_test_access_count")
        )
        if (
            transform_artifact.get("format") != SDV14_TRANSFORM_FORMAT
            or transform_artifact.get("entity") != "SDV14_POSITIVE_MAGNITUDE"
            or transform_artifact.get("fit_scope")
            != "ORIGINAL_TRAIN_RESIN_POSITIVE_ONLY"
            or str(transform_artifact.get("manifest_sha256", "")).upper()
            != str(report["manifest_audit"]["manifest_sha256"]).upper()
            or str(transform_artifact.get("group_ids_sha256", "")).upper()
            != group_ids_sha256
            or not _same_resolved_path(
                transform_artifact.get("target_cache_dir", ""),
                self.cache_dir,
            )
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_SDV14_TRANSFORM_IDENTITY"
            )
        scaler = transform_artifact.get("scaler")
        if scaler is None:
            raise RuntimeError("FAIL_CLEAN_STAGEC2_SDV14_TRANSFORM_SCALER_MISSING")
        self.sdv14_log1p_mean = float(np.asarray(scaler.mean_).reshape(-1)[0])
        self.sdv14_log1p_scale = float(np.asarray(scaler.scale_).reshape(-1)[0])
        if not np.isfinite(
            [self.sdv14_log1p_mean, self.sdv14_log1p_scale]
        ).all() or self.sdv14_log1p_scale <= 0:
            raise RuntimeError("FAIL_CLEAN_STAGEC2_SDV14_TRANSFORM_INVALID")
        self.pos_weights = self._derive_pos_weights()
        self.sample_cache_size = 0
        self.read_count = 0

    def _derive_pos_weights(self) -> dict[str, float]:
        rows = pd.read_csv(self.row_buckets_path, low_memory=False)
        if len(rows) != 12240:
            raise RuntimeError("FAIL_CLEAN_STAGEC2_ROW_BUCKET_COUNT")
        required = {
            "source_group_id",
            "frame_local_idx",
            "node_order_hash",
            "cache_npz_sha256",
            "sdv14_graph_active",
            "sdv15_graph_active",
            "sdv14_active_node_count",
            "sdv15_active_node_count",
            "sdv15_true_hotspot_node_count",
            "resin_node_count",
        }
        missing = required.difference(rows.columns)
        if missing:
            raise RuntimeError(
                f"formal row bucket summary missing {sorted(missing)}"
            )
        rows["source_group_id"] = pd.to_numeric(
            rows["source_group_id"], errors="raise"
        ).astype(int)
        rows["frame_local_idx"] = pd.to_numeric(
            rows["frame_local_idx"], errors="raise"
        ).astype(int)
        grouped_frames = rows.groupby("source_group_id")["frame_local_idx"].apply(
            lambda values: tuple(sorted(int(value) for value in values))
        )
        if (
            set(int(value) for value in grouped_frames.index)
            != set(self._cache_index_entries)
            or not bool(
                grouped_frames.map(lambda value: value == (0, 1, 2)).all()
            )
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_ROW_BUCKET_IMMUTABLE_INDEX_GROUPS"
            )
        for group_id, group_rows in rows.groupby(
            "source_group_id", sort=False
        ):
            entry = self._cache_index_entries[int(group_id)]
            if (
                group_rows["node_order_hash"].astype(str).str.upper().nunique()
                != 1
                or group_rows["cache_npz_sha256"].astype(str).str.upper().nunique()
                != 1
                or str(group_rows["node_order_hash"].iloc[0]).upper()
                != entry["node_order_hash"]
                or str(group_rows["cache_npz_sha256"].iloc[0]).upper()
                != entry["cache_npz_sha256"]
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_ROW_BUCKET_IMMUTABLE_INDEX_BINDING: "
                    f"{int(group_id)}"
                )
        graph14_pos = int(rows["sdv14_graph_active"].sum())
        graph15_pos = int(rows["sdv15_graph_active"].sum())
        resin_total = int(rows["resin_node_count"].sum())
        node14_pos = int(rows["sdv14_active_node_count"].sum())
        node15_pos = int(rows["sdv15_active_node_count"].sum())
        damage = rows["sdv15_graph_active"].astype(int).eq(1)
        hotspot_domain = int(rows.loc[damage, "resin_node_count"].sum())
        hotspot_pos = int(rows.loc[damage, "sdv15_true_hotspot_node_count"].sum())

        def ratio(total: int, positive: int, name: str) -> float:
            if positive <= 0 or positive >= total:
                raise RuntimeError(
                    f"FAIL_CLEAN_STAGEC2_INVALID_CLASS_COUNTS_{name}: "
                    f"{positive}/{total}"
                )
            return float((total - positive) / positive)

        return {
            "sdv14_graph": ratio(len(rows), graph14_pos, "SDV14_GRAPH"),
            "sdv14_node": ratio(resin_total, node14_pos, "SDV14_NODE"),
            "sdv15_graph": ratio(len(rows), graph15_pos, "SDV15_GRAPH"),
            "sdv15_node": ratio(resin_total, node15_pos, "SDV15_NODE"),
            "sdv15_hotspot": ratio(
                hotspot_domain, hotspot_pos, "SDV15_HOTSPOT"
            ),
        }

    def get(
        self,
        source_group_id: int,
        frame_local_idx: int,
        *,
        graph: Any | None = None,
        device: str | torch.device = "cpu",
    ) -> dict[str, torch.Tensor]:
        if frame_local_idx not in (0, 1, 2):
            raise ValueError("frame_local_idx must be 0,1,2")
        immutable_entry = self._cache_index_entries.get(int(source_group_id))
        if immutable_entry is None:
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_GROUP_NOT_IN_IMMUTABLE_INDEX: "
                f"{int(source_group_id)}"
            )
        npz_path, metadata_path = cache_paths(
            self.cache_dir, int(source_group_id)
        )
        if not npz_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"formal train target cache missing group {source_group_id}"
            )
        metadata_sha256 = sha256_file(metadata_path)
        npz_sha256 = sha256_file(npz_path)
        if metadata_sha256 != immutable_entry["metadata_sha256"]:
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_METADATA_IMMUTABLE_SHA256: "
                f"{int(source_group_id)}"
            )
        if npz_sha256 != immutable_entry["cache_npz_sha256"]:
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_TARGET_CACHE_NPZ_IMMUTABLE_SHA256: "
                f"{int(source_group_id)}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            int(metadata.get("source_group_id", -1)) != int(source_group_id)
            or metadata.get("cache_format") != CACHE_FORMAT
            or metadata.get("policy_id") != POLICY_ID
            or metadata.get("authoritative_policy_id")
            != AUTHORITATIVE_POLICY_ID
            or str(metadata.get("authoritative_policy_sha256", "")).upper()
            != AUTHORITATIVE_POLICY_SHA256
            or str(
                metadata.get("authoritative_policy_file_sha256", "")
            ).upper()
            != AUTHORITATIVE_POLICY_FILE_SHA256
            or str(metadata.get("manifest_sha256", "")).upper()
            != str(self.report["manifest_audit"]["manifest_sha256"]).upper()
            or str(metadata.get("node_order_hash", "")).upper()
            != immutable_entry["node_order_hash"]
            or str(metadata.get("semantic_payload_sha256", "")).upper()
            != immutable_entry["semantic_payload_sha256"]
            or str(metadata.get("cache_npz_sha256", "")).upper()
            != immutable_entry["cache_npz_sha256"]
            or not _same_resolved_path(
                metadata.get("cache_npz_path", ""), npz_path
            )
        ):
            raise RuntimeError("FAIL_CLEAN_STAGEC2_TARGET_CACHE_IDENTITY")
        with np.load(npz_path, allow_pickle=False) as payload:
            group_observed = int(np.asarray(payload["source_group_id"]).item())
            frame_order = np.asarray(payload["frame_local_indices"], dtype=np.int64)
            if group_observed != int(source_group_id) or not np.array_equal(
                frame_order, [0, 1, 2]
            ):
                raise RuntimeError("FAIL_CLEAN_STAGEC2_TARGET_CACHE_CHRONOLOGY")
            pos = np.asarray(payload["pos"], dtype=np.float64)
            mat_tag = np.asarray(payload["mat_tag_native"], dtype=np.float64)
            node_type = np.asarray(payload["node_type"], dtype=np.float64)
            resin = np.asarray(payload["resin_projected_mask"], dtype=bool)
            if (
                mat_tag.ndim != 1
                or node_type.shape != mat_tag.shape
                or not np.isfinite(mat_tag).all()
                or not np.isfinite(node_type).all()
                or not bool(np.isin(mat_tag, (0.0, 0.5, 1.0)).all())
                or not bool(np.isin(node_type, (0.0, 1.0)).all())
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_TARGET_NATIVE_CATEGORICAL_DOMAIN"
                )
            phase = np.rint(2.0 * mat_tag).astype(np.int64)
            matrix = phase == 0
            interface = phase == 1
            fiber = phase == 2
            if not np.array_equal(resin, matrix | interface):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_TARGET_RESIN_NATIVE_PHASE_MISMATCH"
                )
            target = {
                "resin_projected_mask": resin.copy(),
                "matrix_core_mask": matrix.copy(),
                "interface_projected_mask": interface.copy(),
                "fiber_core_mask": fiber.copy(),
                "sdv14_physical_instantaneous": np.asarray(
                    payload["sdv14_physical_instantaneous"][frame_local_idx],
                    dtype=np.float64,
                ).copy(),
                "sdv14_active": np.asarray(
                    payload["sdv14_active"][frame_local_idx], dtype=bool
                ).copy(),
                "sdv15_physical_three_snapshot_envelope": np.asarray(
                    payload[
                        "sdv15_physical_three_snapshot_envelope"
                    ][frame_local_idx],
                    dtype=np.float64,
                ).copy(),
                "sdv15_active": np.asarray(
                    payload["sdv15_active"][frame_local_idx], dtype=bool
                ).copy(),
                "sdv15_true_hotspot": np.asarray(
                    payload["sdv15_true_hotspot"][frame_local_idx], dtype=bool
                ).copy(),
            }
        if graph is not None:
            observed_pos = graph.coordinates.detach().cpu().numpy()
            observed_phase = graph.mat_category.detach().cpu().numpy()
            expected_phase = phase
            if (
                observed_pos.shape != pos.shape
                or not np.allclose(observed_pos, pos, rtol=0.0, atol=1.0e-6)
                or not np.array_equal(observed_phase, expected_phase)
            ):
                raise RuntimeError(
                    "FAIL_CLEAN_STAGEC2_TARGET_GRAPH_NODE_ALIGNMENT"
                )
        self.read_count += 1
        validate_stagec2_target_keys(target, exact=True)
        return {
            name: torch.as_tensor(value, device=device)
            for name, value in target.items()
        }

    def contract_report(self) -> dict[str, Any]:
        return {
            "formal_report_path": str(self.report_path.resolve()),
            "formal_report_sha256": sha256_file(self.report_path),
            "authoritative_policy": dict(self.authoritative_policy),
            "target_cache_v2_provenance": dict(self.provenance_binding),
            "cache_dir": str(self.cache_dir.resolve()),
            "group_buckets_path": str(self.group_buckets_path.resolve()),
            "row_buckets_path": str(self.row_buckets_path.resolve()),
            "sdv14_transform_path": str(self.transform_path.resolve()),
            "sdv14_transform_sha256": sha256_file(self.transform_path),
            "sdv14_log1p_mean": self.sdv14_log1p_mean,
            "sdv14_log1p_scale": self.sdv14_log1p_scale,
            "pos_weights_train_only_raw": self.pos_weights,
            "sample_cache_size": 0,
            "target_read_count": self.read_count,
            "validation_pt_reads": 0,
            "test_pt_reads": 0,
            "locked_test_access_count": 0,
        }


def build_validation_group_targets(
    samples: Sequence[Any],
    *,
    device: str | torch.device,
) -> list[dict[str, torch.Tensor]]:
    """Build validation-only semantic targets from one aligned 3-frame group."""

    if len(samples) != 3:
        raise ValueError("validation target builder requires exactly three frames")
    identities: list[dict[str, Any]] = []
    for position, sample in enumerate(samples):
        metadata = getattr(sample, "meta", None)
        if not isinstance(metadata, Mapping):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_VALIDATION_SAMPLE_IDENTITY_MISSING"
            )
        verified = metadata.get("verified_pt_identity")
        if not isinstance(verified, Mapping):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_VALIDATION_PT_IDENTITY_MISSING"
            )
        try:
            identity = {
                "source_group_id": int(metadata["source_group_id"]),
                "model_id": int(verified["model_id"]),
                "sample_id": int(verified["sample_id"]),
                "frame_id": int(verified["frame_id"]),
                "frame_local_idx": int(verified["frame_local_idx"]),
                "macro_row": int(verified["macro_row"]),
                "absolute_path": str(verified["absolute_path"]),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_VALIDATION_SAMPLE_IDENTITY_INVALID"
            ) from exc
        metadata_local = int(metadata.get("frame_order_metadata_only", -1))
        metadata_frame = int(metadata.get("frame_id_metadata_only", -1))
        if (
            identity["frame_local_idx"] != position
            or metadata_local != position
            or metadata_frame != identity["frame_id"]
        ):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_VALIDATION_CALLER_FRAME_ORDER: "
                f"position={position} identity={identity}"
            )
        identities.append(identity)
    if (
        len({item["source_group_id"] for item in identities}) != 1
        or len({item["model_id"] for item in identities}) != 1
        or len({item["sample_id"] for item in identities}) != 1
        or len({item["absolute_path"] for item in identities}) != 3
    ):
        raise RuntimeError(
            "FAIL_CLEAN_STAGEC2_VALIDATION_GROUP_IDENTITY"
        )
    frame_ids = [item["frame_id"] for item in identities]
    if any(
        right <= left for left, right in zip(frame_ids, frame_ids[1:])
    ):
        raise RuntimeError(
            "FAIL_CLEAN_STAGEC2_VALIDATION_FRAME_ID_CHRONOLOGY"
        )
    source_group_id = identities[0]["source_group_id"]
    expected_macro_rows = [
        source_group_id * 3 + frame_local_idx
        for frame_local_idx in range(3)
    ]
    if [item["macro_row"] for item in identities] != expected_macro_rows:
        raise RuntimeError(
            "FAIL_CLEAN_STAGEC2_VALIDATION_MACRO_ROW_CHRONOLOGY"
        )
    reference = samples[0]
    coordinates = reference.graph.coordinates.detach().cpu().numpy()
    phase = reference.graph.mat_category.detach().cpu().numpy()
    if not bool(np.isin(phase, (0, 1, 2)).all()):
        raise RuntimeError(
            "FAIL_CLEAN_STAGEC2_VALIDATION_NATIVE_PHASE_VALUES"
        )
    sdv_values = []
    for index, sample in enumerate(samples):
        if (
            sample.graph.coordinates.shape != reference.graph.coordinates.shape
            or not torch.equal(
                sample.graph.mat_category.cpu(),
                reference.graph.mat_category.cpu(),
            )
            or not torch.equal(
                sample.graph.node_type_category.cpu(),
                reference.graph.node_type_category.cpu(),
            )
            or not torch.equal(
                sample.graph.connectivity.cpu(),
                reference.graph.connectivity.cpu(),
            )
            or not torch.equal(
                sample.graph.physical_edges.cpu(),
                reference.graph.physical_edges.cpu(),
            )
            or not torch.allclose(
                sample.graph.coordinates.cpu(),
                reference.graph.coordinates.cpu(),
                rtol=0.0,
                atol=1.0e-6,
            )
        ):
            raise RuntimeError(
                f"FAIL_CLEAN_STAGEC2_VALIDATION_NODE_ALIGNMENT_STATE_{index}"
            )
        sdv = sample.physical["SDV"].detach().cpu().numpy()
        if sdv.ndim != 2 or sdv.shape[1] != 5:
            raise RuntimeError("validation physical SDV must be [N,5]")
        sdv_values.append(np.asarray(sdv, dtype=np.float64))
    stacked = np.stack(sdv_values, axis=0)
    sdv14 = stacked[:, :, 2].copy()
    sdv15 = np.maximum.accumulate(stacked[:, :, 3], axis=0)
    matrix = phase == 0
    interface = phase == 1
    fiber = phase == 2
    resin = matrix | interface
    z14 = (sdv14 > EPS14) & resin[None, :]
    z15 = (sdv15 >= EPS15) & resin[None, :]
    hotspot = np.zeros_like(z15)
    for state in range(3):
        hotspot[state], metadata = build_hotspot_labels(
            sdv15[state], resin, eps15=EPS15
        )
        if not metadata["graph_damage_active"] and bool(hotspot[state].any()):
            raise RuntimeError(
                "FAIL_CLEAN_STAGEC2_VALIDATION_FAKE_NO_DAMAGE_HOTSPOT"
            )
    if int((np.diff(sdv15, axis=0) < -1.0e-12).sum()) != 0:
        raise RuntimeError("FAIL_CLEAN_STAGEC2_VALIDATION_CUMMAX")
    if not np.isfinite(coordinates).all():
        raise RuntimeError("validation coordinates contain NaN/Inf")
    targets = []
    for state in range(3):
        target = {
                "resin_projected_mask": torch.as_tensor(
                    resin, device=device
                ),
                "matrix_core_mask": torch.as_tensor(
                    matrix, device=device
                ),
                "interface_projected_mask": torch.as_tensor(
                    interface, device=device
                ),
                "fiber_core_mask": torch.as_tensor(
                    fiber, device=device
                ),
                "sdv14_physical_instantaneous": torch.as_tensor(
                    sdv14[state], device=device
                ),
                "sdv14_active": torch.as_tensor(z14[state], device=device),
                "sdv15_physical_three_snapshot_envelope": torch.as_tensor(
                    sdv15[state], device=device
                ),
                "sdv15_active": torch.as_tensor(z15[state], device=device),
                "sdv15_true_hotspot": torch.as_tensor(
                    hotspot[state], device=device
                ),
            }
        validate_stagec2_target_keys(target, exact=True)
        targets.append(target)
    return targets


__all__ = [
    "FormalTrainTargetCache",
    "build_validation_group_targets",
    "load_clean_dev_rows",
    "sha256_file",
]
