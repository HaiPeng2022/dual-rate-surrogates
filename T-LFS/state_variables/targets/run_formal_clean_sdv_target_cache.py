"""Resume-safe train-only target-cache orchestration for clean Stage C2.

The formal run consumes exactly the 4,080 original training source groups
(12,240 rows) in ``clean_dev_manifest.csv``.  It never opens validation or
test PT targets.  Each source group is decoded independently, checked for
three-frame node alignment, and written atomically as one compressed NPZ plus
one provenance JSON.  Existing cache entries are reused only after their file,
semantic-payload, node-order, policy, and manifest hashes pass verification.

The module intentionally supports a small ``--audit_groups`` mode.  A formal
run is requested explicitly with ``--audit_groups 4080``; the default is one
group so importing or smoke-testing this module cannot accidentally start the
large H-drive scan.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from build_clean_sdv_targets import (
    DEFAULT_LEGACY_DIR,
    DEFAULT_MANIFEST,
    EPS14,
    EPS15,
    POLICY_ID,
    TARGET_ROOT,
    SDVTargetContractError,
    assert_manifest_physical_identity,
    atomic_json,
    atomic_npz,
    build_group_targets,
    build_hotspot_labels,
    deny_protected_path,
    exact_native_domain_audit,
    frame_from_graph,
    load_original_train_rows,
    native_resin_mask,
    sha256_json,
    validate_authoritative_policy_a,
)
from fit_sdv14_positive_transform import (
    FORMAT as SDV14_TRANSFORM_FORMAT,
    atomic_joblib,
    inverse_positive,
    positive_log1p,
    transform_positive,
)


sys.dont_write_bytecode = True
PROJECT_ROOT = Path(r"C:\paper\paperThree")
ADAPTER_ROOT = PROJECT_ROOT / "V20" / "04_physical_data_adapter"
if str(ADAPTER_ROOT) not in sys.path:
    sys.path.insert(0, str(ADAPTER_ROOT))

from v20_physical_adapter import (  # noqa: E402
    load_legacy_scalers,
    recover_physical_graph,
    sha256_file,
)


CACHE_FORMAT = "V60_CLEAN_STAGEC2_GROUP_TARGET_CACHE_V1"
FORMAL_GROUP_COUNT = 4080
FORMAL_ROW_COUNT = 12240
STATE_NAMES = ("selected_state_1", "selected_state_2", "selected_state_3")
REGION_NAMES = (
    "resin_projected",
    "matrix_core",
    "interface_projected",
    "fiber_core_excluded",
)
REQUIRED_CACHE_ARRAYS = (
    "source_group_id",
    "model_id",
    "sample_id",
    "frame_ids",
    "frame_local_indices",
    "implicit_node_id",
    "node_order_hash",
    "pos",
    "mat_tag_native",
    "node_type",
    "resin_projected_mask",
    "matrix_core_mask",
    "interface_projected_mask",
    "fiber_core_mask",
    "sdv14_physical_instantaneous",
    "sdv14_active",
    "sdv15_physical_raw",
    "sdv15_physical_three_snapshot_envelope",
    "sdv15_active",
    "sdv15_true_hotspot",
)
FORMAL_VERDICT = "PASS_V60_FORMAL_CLEAN_SDV_TARGET_CACHE"
PARTIAL_VERDICT = "PASS_V60_CLEAN_SDV_TARGET_CACHE_AUDIT_PARTIAL"


class CacheIntegrityError(RuntimeError):
    """Raised when an existing cache entry cannot be safely resumed."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_scalar(value: np.ndarray) -> Any:
    array = np.asarray(value)
    if array.size != 1:
        raise CacheIntegrityError(f"expected scalar cache field, got {array.shape}")
    return array.reshape(-1)[0].item()


def _hash_array(digest: "hashlib._Hash", name: str, array: np.ndarray) -> None:
    canonical = np.ascontiguousarray(array)
    digest.update(name.encode("utf-8"))
    digest.update(str(canonical.shape).encode("ascii"))
    digest.update(canonical.dtype.str.encode("ascii"))
    digest.update(canonical.tobytes())


def semantic_payload_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    """Hash the semantic arrays independently of NPZ compression metadata."""

    digest = hashlib.sha256()
    for name in REQUIRED_CACHE_ARRAYS:
        if name not in arrays:
            raise CacheIntegrityError(f"cache payload is missing {name}")
        _hash_array(digest, name, np.asarray(arrays[name]))
    return digest.hexdigest().upper()


def cache_paths(cache_dir: Path, group_id: int) -> tuple[Path, Path]:
    stem = f"group_{int(group_id)}_physical_sdv_targets"
    return cache_dir / f"{stem}.npz", cache_dir / f"{stem}.json"


def graph_family(model_id: int, sample_id: int) -> str:
    """Return the frozen base/last100 family and reject inconsistent IDs."""

    by_model = int(model_id) == 50
    by_sample = int(sample_id) >= 5000
    if by_model != by_sample:
        raise SDVTargetContractError(
            f"graph-family identifiers disagree: model_id={model_id}, "
            f"sample_id={sample_id}"
        )
    return "last100" if by_sample else "base"


def source_rows_sha256(group_rows: pd.DataFrame) -> str:
    records = []
    for row in group_rows.sort_values("frame_local_idx", kind="mergesort").itertuples():
        records.append(
            {
                "split_group": int(row.split_group),
                "model_id": int(row.model_id),
                "sample_id": int(row.sample_id),
                "frame_id": int(row.frame_id),
                "frame_local_idx": int(row.frame_local_idx),
                "absolute_path": str(Path(str(row.absolute_path)).resolve()),
            }
        )
    return sha256_json(records)


def targets_to_cache_arrays(targets: Mapping[str, Any]) -> dict[str, np.ndarray]:
    mat_tag = np.asarray(targets["mat_tag_native"], dtype=np.float64)
    resin = native_resin_mask(mat_tag)
    matrix = mat_tag == 0.0
    interface = mat_tag == 0.5
    fiber = mat_tag == 1.0
    arrays = {
        "source_group_id": np.asarray(int(targets["source_group_id"]), dtype=np.int64),
        "model_id": np.asarray(int(targets["model_id"]), dtype=np.int64),
        "sample_id": np.asarray(int(targets["sample_id"]), dtype=np.int64),
        "frame_ids": np.asarray(targets["frame_ids"], dtype=np.int64),
        "frame_local_indices": np.asarray(
            targets["frame_local_indices"], dtype=np.int64
        ),
        "implicit_node_id": np.asarray(targets["implicit_node_id"], dtype=np.int64),
        "node_order_hash": np.asarray(str(targets["node_order_hash"]), dtype="U64"),
        "pos": np.asarray(targets["pos"], dtype=np.float64),
        "mat_tag_native": mat_tag,
        "node_type": np.asarray(targets["node_type"], dtype=np.float64),
        "resin_projected_mask": resin.astype(bool, copy=False),
        "matrix_core_mask": matrix.astype(bool, copy=False),
        "interface_projected_mask": interface.astype(bool, copy=False),
        "fiber_core_mask": fiber.astype(bool, copy=False),
        "sdv14_physical_instantaneous": np.asarray(
            targets["sdv14_physical_instantaneous"], dtype=np.float64
        ),
        "sdv14_active": np.asarray(targets["sdv14_active"], dtype=bool),
        "sdv15_physical_raw": np.asarray(
            targets["sdv15_physical_raw"], dtype=np.float64
        ),
        "sdv15_physical_three_snapshot_envelope": np.asarray(
            targets["sdv15_physical_three_snapshot_envelope"], dtype=np.float64
        ),
        "sdv15_active": np.asarray(targets["sdv15_active"], dtype=bool),
        "sdv15_true_hotspot": np.asarray(
            targets["sdv15_true_hotspot"], dtype=bool
        ),
    }
    return arrays


def validate_cache_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    expected_group_id: int | None = None,
    source_path: str | Path | None = None,
) -> dict[str, Any]:
    missing = [name for name in REQUIRED_CACHE_ARRAYS if name not in arrays]
    if missing:
        raise CacheIntegrityError(f"cache arrays missing: {missing}")

    group_id = int(_as_scalar(np.asarray(arrays["source_group_id"])))
    if expected_group_id is not None and group_id != int(expected_group_id):
        raise CacheIntegrityError(
            f"cache group mismatch: expected {expected_group_id}, got {group_id}"
        )
    model_id = int(_as_scalar(np.asarray(arrays["model_id"])))
    sample_id = int(_as_scalar(np.asarray(arrays["sample_id"])))
    family = graph_family(model_id, sample_id)
    frame_ids = np.asarray(arrays["frame_ids"], dtype=np.int64)
    frame_local = np.asarray(arrays["frame_local_indices"], dtype=np.int64)
    if frame_ids.shape != (3,) or not np.array_equal(frame_local, [0, 1, 2]):
        raise CacheIntegrityError("cache chronology is not exactly three states 0,1,2")

    pos = np.asarray(arrays["pos"], dtype=np.float64)
    node_count = len(pos)
    if pos.ndim != 2 or pos.shape[1] != 3 or not np.isfinite(pos).all():
        raise CacheIntegrityError("cache coordinates are invalid")
    implicit_id = np.asarray(arrays["implicit_node_id"], dtype=np.int64)
    if not np.array_equal(implicit_id, np.arange(node_count, dtype=np.int64)):
        raise CacheIntegrityError("cache implicit node order is invalid")
    node_hash = str(_as_scalar(np.asarray(arrays["node_order_hash"])))
    if len(node_hash) != 64:
        raise CacheIntegrityError("cache node_order_hash is invalid")

    mat_tag = np.asarray(arrays["mat_tag_native"], dtype=np.float64)
    node_type = np.asarray(arrays["node_type"], dtype=np.float64)
    native_domain = exact_native_domain_audit(
        mat_tag,
        node_type,
        source_path=(
            source_path
            if source_path is not None
            else f"derived_cache_group_{group_id}"
        ),
    )
    resin = native_resin_mask(mat_tag)
    matrix = mat_tag == 0.0
    interface = mat_tag == 0.5
    fiber = mat_tag == 1.0
    expected_masks = {
        "resin_projected_mask": resin,
        "matrix_core_mask": matrix,
        "interface_projected_mask": interface,
        "fiber_core_mask": fiber,
    }
    for name, expected in expected_masks.items():
        observed = np.asarray(arrays[name], dtype=bool)
        if observed.shape != (node_count,) or not np.array_equal(observed, expected):
            raise CacheIntegrityError(f"native region mask mismatch: {name}")

    sdv14 = np.asarray(arrays["sdv14_physical_instantaneous"], dtype=np.float64)
    z14 = np.asarray(arrays["sdv14_active"], dtype=bool)
    raw15 = np.asarray(arrays["sdv15_physical_raw"], dtype=np.float64)
    corrected15 = np.asarray(
        arrays["sdv15_physical_three_snapshot_envelope"], dtype=np.float64
    )
    z15 = np.asarray(arrays["sdv15_active"], dtype=bool)
    hotspot = np.asarray(arrays["sdv15_true_hotspot"], dtype=bool)
    for name, values in (
        ("sdv14", sdv14),
        ("sdv15_raw", raw15),
        ("sdv15_corrected", corrected15),
    ):
        if values.shape != (3, node_count) or not np.isfinite(values).all():
            raise CacheIntegrityError(f"{name} cache shape/finite contract failed")
    physical_nonnegative_audit = {}
    for name, values in (
        ("sdv14_physical_instantaneous", sdv14),
        ("sdv15_physical_raw", raw15),
        ("sdv15_physical_three_snapshot_envelope", corrected15),
    ):
        minimum = float(np.min(values))
        negative_count = int(np.count_nonzero(values < 0.0))
        physical_nonnegative_audit[name] = {
            "minimum": minimum,
            "negative_count": negative_count,
        }
        if negative_count:
            raise CacheIntegrityError(
                f"{name} physical nonnegative contract failed: "
                f"minimum={minimum} negative_count={negative_count}"
            )
    for name, values in (("sdv14_active", z14), ("sdv15_active", z15), ("hotspot", hotspot)):
        if values.shape != (3, node_count):
            raise CacheIntegrityError(f"{name} cache shape contract failed")
    if not np.array_equal(z14, (sdv14 > EPS14) & resin[None, :]):
        raise CacheIntegrityError("cached SDV14 activity does not match instantaneous target")
    expected_corrected = np.maximum.accumulate(raw15, axis=0)
    if not np.array_equal(corrected15, expected_corrected):
        raise CacheIntegrityError("cached SDV15 is not exact chronological cummax")
    if int((np.diff(corrected15, axis=0) < -1.0e-12).sum()) != 0:
        raise CacheIntegrityError("cached SDV15 has monotonic violations")
    if not np.array_equal(z15, (corrected15 >= EPS15) & resin[None, :]):
        raise CacheIntegrityError("cached SDV15 activity does not match envelope")
    no_damage_hotspot_violations = 0
    for state in range(3):
        expected_hotspot, hotspot_meta = build_hotspot_labels(
            corrected15[state], resin, eps15=EPS15
        )
        if not np.array_equal(hotspot[state], expected_hotspot):
            raise CacheIntegrityError(f"cached hotspot mismatch at state {state}")
        if not hotspot_meta["graph_damage_active"] and bool(hotspot[state].any()):
            no_damage_hotspot_violations += 1
    if no_damage_hotspot_violations:
        raise CacheIntegrityError("no-damage graph contains a nonzero hotspot")

    return {
        "source_group_id": group_id,
        "model_id": model_id,
        "sample_id": sample_id,
        "graph_family": family,
        "frame_ids": frame_ids.tolist(),
        "node_count": node_count,
        "node_order_hash": node_hash,
        "corrected_monotonic_violation_count": 0,
        "no_damage_hotspot_violation_count": 0,
        "semantic_payload_sha256": semantic_payload_sha256(arrays),
        "native_domain_audit": native_domain,
        "physical_nonnegative_audit": physical_nonnegative_audit,
    }


def write_group_cache(
    *,
    cache_dir: Path,
    targets: Mapping[str, Any],
    manifest_sha256: str,
    source_rows_hash: str,
    source_paths: Sequence[str],
    authoritative_policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write one derived cache entry without touching source PTs."""

    policy_binding = dict(
        authoritative_policy or validate_authoritative_policy_a()
    )
    group_id = int(targets["source_group_id"])
    npz_path, metadata_path = cache_paths(cache_dir, group_id)
    arrays = targets_to_cache_arrays(targets)
    audit = validate_cache_arrays(
        arrays,
        expected_group_id=group_id,
        source_path="|".join(str(value) for value in source_paths),
    )
    source_domain_audits = list(targets.get("native_domain_audits") or [])
    if (
        len(source_domain_audits) != 3
        or any(
            item.get("exact_domain") is not True
            or int(item.get("invalid_mat_tag_count", -1)) != 0
            or int(item.get("invalid_node_type_count", -1)) != 0
            for item in source_domain_audits
        )
    ):
        raise CacheIntegrityError(
            f"group {group_id} source native-domain audit is incomplete"
        )
    atomic_npz(npz_path, **arrays)
    npz_sha256 = sha256_file(npz_path).upper()
    metadata = {
        "cache_format": CACHE_FORMAT,
        "policy_id": POLICY_ID,
        "authoritative_policy_id": policy_binding["policy_id"],
        "authoritative_policy_sha256": policy_binding["policy_sha256"],
        "authoritative_policy_file_sha256": policy_binding["file_sha256"],
        "source_group_id": group_id,
        "model_id": audit["model_id"],
        "sample_id": audit["sample_id"],
        "graph_family": audit["graph_family"],
        "frame_ids": audit["frame_ids"],
        "frame_local_indices": [0, 1, 2],
        "node_count": audit["node_count"],
        "node_order_hash": audit["node_order_hash"],
        "native_domain_audit": audit["native_domain_audit"],
        "source_native_domain_audits": source_domain_audits,
        "physical_nonnegative_audit": audit["physical_nonnegative_audit"],
        "manifest_sha256": str(manifest_sha256).upper(),
        "source_rows_sha256": str(source_rows_hash).upper(),
        "source_paths": [str(value) for value in source_paths],
        "source_pt_modified": False,
        "target_semantics": {
            "SDV14": "PHYSICAL_INSTANTANEOUS",
            "SDV15": "PHYSICAL_THREE_SNAPSHOT_CHRONOLOGICAL_CUMMAX",
            "SDV15_operation": "np.maximum.accumulate(axis=time)",
            "value_sorting": False,
        },
        "native_resin_mask": "MatTag == 0 or MatTag == 0.5",
        "fiber_excluded": True,
        "eps14": EPS14,
        "eps15": EPS15,
        "no_damage_hotspot": "ALL_ZERO",
        "semantic_payload_sha256": audit["semantic_payload_sha256"],
        "cache_npz_path": str(npz_path.resolve()),
        "cache_npz_sha256": npz_sha256,
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
        "created_at_utc": utc_now(),
    }
    atomic_json(metadata_path, metadata)
    return metadata


def load_validated_group_cache(
    *,
    cache_dir: Path,
    group_id: int,
    manifest_sha256: str,
    expected_source_rows_sha256: str | None = None,
    authoritative_policy: Mapping[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    policy_binding = dict(
        authoritative_policy or validate_authoritative_policy_a()
    )
    npz_path, metadata_path = cache_paths(cache_dir, group_id)
    if not npz_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"incomplete cache pair for group {group_id}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    required_meta = {
        "cache_format": CACHE_FORMAT,
        "policy_id": POLICY_ID,
        "authoritative_policy_id": policy_binding["policy_id"],
        "authoritative_policy_sha256": policy_binding["policy_sha256"],
        "authoritative_policy_file_sha256": policy_binding["file_sha256"],
        "source_group_id": int(group_id),
        "manifest_sha256": str(manifest_sha256).upper(),
        "locked_test_access_count": 0,
    }
    for name, expected in required_meta.items():
        if metadata.get(name) != expected:
            raise CacheIntegrityError(
                f"group {group_id} cache metadata mismatch for {name}: "
                f"{metadata.get(name)!r} != {expected!r}"
            )
    source_domain_audits = metadata.get("source_native_domain_audits")
    if (
        not isinstance(source_domain_audits, list)
        or len(source_domain_audits) != 3
        or any(
            not isinstance(item, Mapping)
            or item.get("exact_domain") is not True
            or int(item.get("invalid_mat_tag_count", -1)) != 0
            or int(item.get("invalid_node_type_count", -1)) != 0
            for item in source_domain_audits
        )
    ):
        raise CacheIntegrityError(
            f"group {group_id} source native-domain audit is invalid"
        )
    if expected_source_rows_sha256 is not None and metadata.get(
        "source_rows_sha256"
    ) != str(expected_source_rows_sha256).upper():
        raise CacheIntegrityError(f"group {group_id} source-row hash mismatch")
    if sha256_file(npz_path).upper() != metadata.get("cache_npz_sha256"):
        raise CacheIntegrityError(f"group {group_id} NPZ SHA256 mismatch")
    with np.load(npz_path, allow_pickle=False) as payload:
        arrays = {name: np.asarray(payload[name]) for name in payload.files}
    audit = validate_cache_arrays(
        arrays,
        expected_group_id=group_id,
        source_path="|".join(
            str(value) for value in metadata.get("source_paths", [])
        ),
    )
    if audit["semantic_payload_sha256"] != metadata.get("semantic_payload_sha256"):
        raise CacheIntegrityError(f"group {group_id} semantic payload hash mismatch")
    if audit["node_order_hash"] != metadata.get("node_order_hash"):
        raise CacheIntegrityError(f"group {group_id} node-order hash mismatch")
    if audit["physical_nonnegative_audit"] != metadata.get(
        "physical_nonnegative_audit"
    ):
        raise CacheIntegrityError(
            f"group {group_id} physical nonnegative audit mismatch"
        )
    return arrays, metadata, audit


def _decode_group(
    group_rows: pd.DataFrame,
    legacy: Any,
) -> dict[str, Any]:
    frames = []
    for _, row in group_rows.sort_values("frame_local_idx", kind="mergesort").iterrows():
        pt_path = deny_protected_path(Path(str(row["absolute_path"])))
        physical = recover_physical_graph(pt_path, legacy, require_metadata=True)
        assert_manifest_physical_identity(row, physical)
        frames.append(frame_from_graph(row, physical))
    return build_group_targets(frames)


def row_bucket(plastic_active: bool, damage_active: bool) -> str:
    if damage_active:
        return "damage-active"
    if plastic_active:
        return "plastic-only"
    return "clean"


def summarize_cache_group(
    arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    group_id = int(_as_scalar(np.asarray(arrays["source_group_id"])))
    family = str(metadata["graph_family"])
    frame_ids = np.asarray(arrays["frame_ids"], dtype=np.int64)
    sdv14 = np.asarray(arrays["sdv14_physical_instantaneous"], dtype=np.float64)
    z14 = np.asarray(arrays["sdv14_active"], dtype=bool)
    raw15 = np.asarray(arrays["sdv15_physical_raw"], dtype=np.float64)
    corrected15 = np.asarray(
        arrays["sdv15_physical_three_snapshot_envelope"], dtype=np.float64
    )
    z15 = np.asarray(arrays["sdv15_active"], dtype=bool)
    hotspot = np.asarray(arrays["sdv15_true_hotspot"], dtype=bool)
    region_masks = {
        name: np.asarray(arrays[f"{name}_mask"], dtype=bool)
        for name in ("matrix_core", "interface_projected", "fiber_core")
    }
    region_masks["fiber_core_excluded"] = region_masks.pop("fiber_core")
    region_masks["resin_projected"] = np.asarray(
        arrays["resin_projected_mask"], dtype=bool
    )

    row_records: list[dict[str, Any]] = []
    count_records: list[dict[str, Any]] = []
    for state in range(3):
        plastic = bool(z14[state].any())
        damage = bool(z15[state].any())
        bucket = row_bucket(plastic, damage)
        row_records.append(
            {
                "source_group_id": group_id,
                "model_id": int(_as_scalar(np.asarray(arrays["model_id"]))),
                "sample_id": int(_as_scalar(np.asarray(arrays["sample_id"]))),
                "graph_family": family,
                "frame_local_idx": state,
                "physical_state": STATE_NAMES[state],
                "frame_id": int(frame_ids[state]),
                "bucket": bucket,
                "sdv14_graph_active": int(plastic),
                "sdv15_graph_active": int(damage),
                "sdv14_active_node_count": int(z14[state].sum()),
                "sdv15_active_node_count": int(z15[state].sum()),
                "sdv15_true_hotspot_node_count": int(hotspot[state].sum()),
                "sdv15_cummax_modified_node_count": int(
                    (corrected15[state] != raw15[state]).sum()
                ),
                "node_count": int(len(z14[state])),
                "resin_node_count": int(
                    np.asarray(arrays["resin_projected_mask"], dtype=bool).sum()
                ),
                "node_order_hash": str(
                    _as_scalar(np.asarray(arrays["node_order_hash"]))
                ),
                "cache_npz_sha256": str(metadata["cache_npz_sha256"]),
            }
        )
        for region, mask in region_masks.items():
            count_records.append(
                {
                    "graph_family": family,
                    "frame_local_idx": state,
                    "physical_state": STATE_NAMES[state],
                    "region": region,
                    "bucket": bucket,
                    "row_count": 1,
                    "node_count": int(mask.sum()),
                    "sdv14_target_positive_count": int((z14[state] & mask).sum()),
                    "sdv14_raw_positive_count": int(
                        ((sdv14[state] > EPS14) & mask).sum()
                    ),
                    "sdv15_target_positive_count": int((z15[state] & mask).sum()),
                    "sdv15_raw_positive_count": int(
                        ((raw15[state] >= EPS15) & mask).sum()
                    ),
                    "sdv15_corrected_positive_count": int(
                        ((corrected15[state] >= EPS15) & mask).sum()
                    ),
                    "sdv15_true_hotspot_count": int((hotspot[state] & mask).sum()),
                }
            )
    group_plastic = bool(z14.any())
    group_damage = bool(z15.any())
    group_record = {
        "source_group_id": group_id,
        "model_id": int(_as_scalar(np.asarray(arrays["model_id"]))),
        "sample_id": int(_as_scalar(np.asarray(arrays["sample_id"]))),
        "graph_family": family,
        "bucket": row_bucket(group_plastic, group_damage),
        "sdv14_any_active": int(group_plastic),
        "sdv15_any_active": int(group_damage),
        "node_count": int(z14.shape[1]),
        "node_order_hash": str(_as_scalar(np.asarray(arrays["node_order_hash"]))),
        "cache_npz_sha256": str(metadata["cache_npz_sha256"]),
    }
    return group_record, row_records, count_records


def write_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise RuntimeError(f"refusing to write empty CSV: {path}")
    temporary = path.with_name(path.name + ".tmp")
    fields = list(records[0].keys())
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, path)


def aggregate_count_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    dimensions = ("graph_family", "frame_local_idx", "physical_state", "region", "bucket")
    metrics = (
        "row_count",
        "node_count",
        "sdv14_target_positive_count",
        "sdv14_raw_positive_count",
        "sdv15_target_positive_count",
        "sdv15_raw_positive_count",
        "sdv15_corrected_positive_count",
        "sdv15_true_hotspot_count",
    )
    aggregated: dict[tuple[Any, ...], dict[str, int]] = defaultdict(
        lambda: {name: 0 for name in metrics}
    )
    for record in records:
        key = tuple(record[name] for name in dimensions)
        for metric in metrics:
            aggregated[key][metric] += int(record[metric])
    output = []
    for key in sorted(aggregated, key=lambda value: tuple(str(item) for item in value)):
        row = dict(zip(dimensions, key))
        row.update(aggregated[key])
        output.append(row)
    return output


def fit_positive_transform_single_cache_pass(
    *,
    group_ids: Sequence[int],
    cache_dir: Path,
    output_dir: Path,
    manifest_audit: Mapping[str, Any],
    source_hashes: Mapping[int, str],
    formal_complete: bool,
    authoritative_policy: Mapping[str, Any] | None = None,
    roundtrip_sample_limit: int = 4096,
) -> dict[str, Any]:
    """Fit the positive SDV14 transform in exactly one cache traversal."""

    scaler = StandardScaler(copy=True, with_mean=True, with_std=True)
    positive_count = 0
    roundtrip_samples: list[np.ndarray] = []
    sampled_count = 0
    group_positive_counts: list[dict[str, Any]] = []
    cache_files_read = 0
    for group_id in group_ids:
        arrays, _, _ = load_validated_group_cache(
            cache_dir=cache_dir,
            group_id=group_id,
            manifest_sha256=str(manifest_audit["manifest_sha256"]),
            expected_source_rows_sha256=source_hashes[group_id],
            authoritative_policy=authoritative_policy,
        )
        cache_files_read += 1
        physical = np.asarray(
            arrays["sdv14_physical_instantaneous"], dtype=np.float64
        )
        active = np.asarray(arrays["sdv14_active"], dtype=bool)
        positive = physical[active]
        if len(positive):
            scaler.partial_fit(positive_log1p(positive))
            remaining = roundtrip_sample_limit - sampled_count
            if remaining > 0:
                take = positive[:remaining].copy()
                roundtrip_samples.append(take)
                sampled_count += len(take)
        positive_count += int(len(positive))
        group_positive_counts.append(
            {
                "source_group_id": int(group_id),
                "positive_observation_count": int(len(positive)),
            }
        )
    if positive_count == 0:
        raise RuntimeError("FAIL_V60_SDV14_NO_POSITIVE_MAGNITUDES_IN_CACHE")

    transform_name = (
        "v60_sdv14_positive_train_only_transform.joblib"
        if formal_complete
        else "v60_sdv14_positive_transform_audit_partial.joblib"
    )
    transform_path = output_dir / transform_name
    artifact = {
        "format": SDV14_TRANSFORM_FORMAT,
        "entity": "SDV14_POSITIVE_MAGNITUDE",
        "fit_scope": "ORIGINAL_TRAIN_RESIN_POSITIVE_ONLY",
        "transform": "StandardScaler(log1p(physical_SDV14_positive))",
        "inverse_transform": "expm1(StandardScaler.inverse_transform(value))",
        "eps14": EPS14,
        "manifest_path": str(Path(manifest_audit["manifest_path"]).resolve()),
        "manifest_sha256": str(manifest_audit["manifest_sha256"]).upper(),
        "group_ids_sha256": sha256_json([int(value) for value in group_ids]),
        "target_cache_dir": str(cache_dir.resolve()),
        "cache_pass_count": 1,
        "scaler": scaler,
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    atomic_joblib(transform_path, artifact)
    sample = (
        np.concatenate(roundtrip_samples)
        if roundtrip_samples
        else np.empty(0, dtype=np.float64)
    )
    if len(sample):
        reconstructed = inverse_positive(transform_positive(sample, scaler), scaler)
        max_roundtrip = float(
            np.max(np.abs(reconstructed.reshape(-1) - sample.reshape(-1)))
        )
    else:
        max_roundtrip = None
    report = {
        "verdict": (
            "PASS_V60_SDV14_POSITIVE_TRANSFORM"
            if formal_complete
            else "PASS_V60_SDV14_POSITIVE_TRANSFORM_AUDIT_PARTIAL"
        ),
        "formal_complete": bool(formal_complete),
        "format": SDV14_TRANSFORM_FORMAT,
        "fit_scope": "ORIGINAL_TRAIN_RESIN_POSITIVE_ONLY",
        "cache_pass_count": 1,
        "cache_files_read": cache_files_read,
        "group_count": len(group_ids),
        "positive_observation_count": positive_count,
        "inactive_nodes_used": 0,
        "fiber_nodes_used": 0,
        "generic_raw_sdv_scaler_used": False,
        "transform_path": str(transform_path.resolve()),
        "transform_sha256": sha256_file(transform_path).upper(),
        "mean": np.asarray(scaler.mean_).tolist(),
        "scale": np.asarray(scaler.scale_).tolist(),
        "n_samples_seen": int(np.asarray(scaler.n_samples_seen_).min()),
        "roundtrip_validation_sample_count": int(len(sample)),
        "max_roundtrip_abs_error": max_roundtrip,
        "group_positive_counts": group_positive_counts,
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    atomic_json(output_dir / "sdv14_positive_transform_report.json", report)
    return report


def _load_legacy(legacy_dir: Path) -> Any:
    legacy_dir = deny_protected_path(legacy_dir)
    return load_legacy_scalers(
        legacy_dir / "macro_scaler.pkl",
        legacy_dir / "micro_u_scaler.pkl",
        legacy_dir / "micro_s_scaler.pkl",
        legacy_dir / "micro_le_scaler.pkl",
    )


def recommended_full_command() -> str:
    python = Path(r"C:\ProgramData\anaconda3\envs\fiber\python.exe")
    script = TARGET_ROOT / "run_formal_clean_sdv_target_cache.py"
    output = TARGET_ROOT / "formal_clean_sdv_target_cache"
    cache = output / "group_cache"
    return (
        f'& "{python}" "{script}" '
        f'--manifest "{DEFAULT_MANIFEST}" '
        f'--legacy_scaler_dir "{DEFAULT_LEGACY_DIR}" '
        f'--output_dir "{output}" '
        f'--target_cache_dir "{cache}" '
        f"--audit_groups {FORMAL_GROUP_COUNT} --resume 1 "
        f"--fit_positive_transform 1 --rebuild_invalid_cache 0"
    )


def _write_recommended_command(output_dir: Path) -> None:
    value = recommended_full_command() + "\n"
    path = output_dir / "recommended_full_command.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")
    (TARGET_ROOT / "recommended_full_command.txt").write_text(value, encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    start = time.perf_counter()
    authoritative_policy = validate_authoritative_policy_a()
    rows, manifest_audit = load_original_train_rows(Path(args.manifest))
    all_groups = sorted(int(value) for value in rows["split_group"].unique())
    requested = int(args.audit_groups)
    if requested <= 0 or requested > len(all_groups):
        raise SDVTargetContractError(
            f"--audit_groups must be in [1,{len(all_groups)}], got {requested}"
        )
    group_ids = all_groups[:requested]
    formal_complete = (
        len(group_ids) == FORMAL_GROUP_COUNT
        and int(manifest_audit["group_count"]) == FORMAL_GROUP_COUNT
        and int(manifest_audit["row_count"]) == FORMAL_ROW_COUNT
    )
    output_dir = deny_protected_path(Path(args.output_dir))
    cache_dir = deny_protected_path(Path(args.target_cache_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    _write_recommended_command(output_dir)

    source_hashes: dict[int, str] = {}
    grouped_rows: dict[int, pd.DataFrame] = {}
    for group_id in group_ids:
        group_rows = rows.loc[rows["split_group"] == group_id].copy()
        grouped_rows[group_id] = group_rows
        source_hashes[group_id] = source_rows_sha256(group_rows)

    legacy = None
    built_count = 0
    resumed_count = 0
    group_records: list[dict[str, Any]] = []
    row_records: list[dict[str, Any]] = []
    raw_count_records: list[dict[str, Any]] = []
    cache_index_records: list[dict[str, Any]] = []
    corrected_violations = 0
    no_damage_hotspot_violations = 0
    group_mat_tag_counts: Counter[str] = Counter()
    group_node_type_counts: Counter[str] = Counter()
    source_row_mat_tag_counts: Counter[str] = Counter()
    source_row_node_type_counts: Counter[str] = Counter()
    native_domain_source_paths: list[str] = []
    physical_global_min = {
        "sdv14_physical_instantaneous": float("inf"),
        "sdv15_physical_raw": float("inf"),
        "sdv15_physical_three_snapshot_envelope": float("inf"),
    }
    physical_negative_counts = {name: 0 for name in physical_global_min}
    for index, group_id in enumerate(group_ids, start=1):
        npz_path, metadata_path = cache_paths(cache_dir, group_id)
        complete_pair = npz_path.is_file() and metadata_path.is_file()
        incomplete_pair = npz_path.is_file() != metadata_path.is_file()
        arrays: dict[str, np.ndarray]
        metadata: dict[str, Any]
        audit: dict[str, Any]
        if bool(args.resume) and complete_pair:
            try:
                arrays, metadata, audit = load_validated_group_cache(
                    cache_dir=cache_dir,
                    group_id=group_id,
                    manifest_sha256=str(manifest_audit["manifest_sha256"]),
                    expected_source_rows_sha256=source_hashes[group_id],
                    authoritative_policy=authoritative_policy,
                )
                resumed_count += 1
            except Exception:
                if not bool(args.rebuild_invalid_cache):
                    raise
                complete_pair = False
        if not (bool(args.resume) and complete_pair):
            if incomplete_pair and not bool(args.rebuild_invalid_cache):
                # An interrupted atomic pair is safe to rebuild; no original PT
                # is ever modified.  A complete but invalid pair requires the
                # explicit rebuild flag above.
                pass
            if legacy is None:
                legacy = _load_legacy(Path(args.legacy_scaler_dir))
            group_rows = grouped_rows[group_id]
            targets = _decode_group(group_rows, legacy)
            metadata = write_group_cache(
                cache_dir=cache_dir,
                targets=targets,
                manifest_sha256=str(manifest_audit["manifest_sha256"]),
                source_rows_hash=source_hashes[group_id],
                source_paths=[
                    str(Path(str(value)).resolve())
                    for value in group_rows.sort_values(
                        "frame_local_idx", kind="mergesort"
                    )["absolute_path"]
                ],
                authoritative_policy=authoritative_policy,
            )
            arrays, metadata, audit = load_validated_group_cache(
                cache_dir=cache_dir,
                group_id=group_id,
                manifest_sha256=str(manifest_audit["manifest_sha256"]),
                expected_source_rows_sha256=source_hashes[group_id],
                authoritative_policy=authoritative_policy,
            )
            built_count += 1

        group_record, group_rows_summary, group_counts = summarize_cache_group(
            arrays, metadata
        )
        group_records.append(group_record)
        row_records.extend(group_rows_summary)
        raw_count_records.extend(group_counts)
        cache_index_records.append(
            {
                "source_group_id": int(group_id),
                "node_order_hash": audit["node_order_hash"],
                "semantic_payload_sha256": audit["semantic_payload_sha256"],
                "cache_npz_sha256": metadata["cache_npz_sha256"],
                "metadata_sha256": sha256_file(metadata_path).upper(),
            }
        )
        native_group = audit["native_domain_audit"]
        group_mat_tag_counts.update(native_group["mat_tag_value_counts"])
        group_node_type_counts.update(native_group["node_type_value_counts"])
        for source_audit in metadata["source_native_domain_audits"]:
            source_row_mat_tag_counts.update(
                source_audit["mat_tag_value_counts"]
            )
            source_row_node_type_counts.update(
                source_audit["node_type_value_counts"]
            )
            native_domain_source_paths.append(
                str(source_audit["source_path"])
            )
        corrected_violations += int(audit["corrected_monotonic_violation_count"])
        no_damage_hotspot_violations += int(
            audit["no_damage_hotspot_violation_count"]
        )
        for name, item in audit["physical_nonnegative_audit"].items():
            physical_global_min[name] = min(
                physical_global_min[name], float(item["minimum"])
            )
            physical_negative_counts[name] += int(item["negative_count"])
        atomic_json(
            output_dir / "cache_build_state.json",
            {
                "status": "RUNNING",
                "completed_group_count": index,
                "requested_group_count": len(group_ids),
                "last_completed_group": int(group_id),
                "built_group_count": built_count,
                "resumed_group_count": resumed_count,
                "manifest_sha256": manifest_audit["manifest_sha256"],
                "validation_pt_reads": 0,
                "test_pt_reads": 0,
                "locked_test_access_count": 0,
                "updated_at_utc": utc_now(),
            },
        )

    aggregate_counts = aggregate_count_records(raw_count_records)
    write_csv(output_dir / "stageC2_group_buckets.csv", group_records)
    write_csv(output_dir / "stageC2_dataset_buckets.csv", row_records)
    write_csv(
        output_dir / "stageC2_class_region_state_family_counts.csv",
        aggregate_counts,
    )
    write_csv(output_dir / "stageC2_group_cache_index.csv", cache_index_records)

    cache_index = {
        "cache_format": CACHE_FORMAT,
        "policy_id": POLICY_ID,
        "authoritative_policy": authoritative_policy,
        "manifest_sha256": manifest_audit["manifest_sha256"],
        "formal_complete": formal_complete,
        "group_count": len(group_ids),
        "row_count": len(row_records),
        "group_ids_sha256": sha256_json(group_ids),
        "entries": cache_index_records,
        "entries_sha256": sha256_json(cache_index_records),
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    atomic_json(output_dir / "stageC2_group_cache_index.json", cache_index)
    cache_index_file_hash = sha256_file(
        output_dir / "stageC2_group_cache_index.json"
    ).upper()

    transform_report = None
    if bool(args.fit_positive_transform):
        transform_report = fit_positive_transform_single_cache_pass(
            group_ids=group_ids,
            cache_dir=cache_dir,
            output_dir=output_dir,
            manifest_audit=manifest_audit,
            source_hashes=source_hashes,
            formal_complete=formal_complete,
            authoritative_policy=authoritative_policy,
        )

    row_bucket_counts = Counter(record["bucket"] for record in row_records)
    group_bucket_counts = Counter(record["bucket"] for record in group_records)
    family_group_counts = Counter(record["graph_family"] for record in group_records)
    native_domain_audit = {
        "verdict": "PASS_V60_C2_FULL_TRAIN_NATIVE_DOMAINS",
        "scope": "ORIGINAL_TRAIN_ONLY",
        "group_count": len(group_ids),
        "source_row_count": len(native_domain_source_paths),
        "expected_group_count": FORMAL_GROUP_COUNT,
        "expected_source_row_count": FORMAL_ROW_COUNT,
        "mat_tag_contract": "FINITE_EXACT_SET_{0,0.5,1}",
        "node_type_contract": "FINITE_EXACT_SET_{0,1}",
        "group_static_mat_tag_value_counts": dict(
            sorted(group_mat_tag_counts.items())
        ),
        "group_static_node_type_value_counts": dict(
            sorted(group_node_type_counts.items())
        ),
        "source_row_mat_tag_value_counts": dict(
            sorted(source_row_mat_tag_counts.items())
        ),
        "source_row_node_type_value_counts": dict(
            sorted(source_row_node_type_counts.items())
        ),
        "source_paths_sha256": sha256_json(native_domain_source_paths),
        "invalid_mat_tag_count": 0,
        "invalid_node_type_count": 0,
        "invalid_source_paths": [],
        "repair_applied": False,
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    physical_nonnegative_audit = {
        "verdict": "PASS_V60_C2_FULL_TRAIN_PHYSICAL_NONNEGATIVE_TARGETS",
        "scope": "ORIGINAL_TRAIN_ONLY",
        "contract": "SDV14_AND_SDV15_PHYSICAL_VALUES_MUST_BE_FINITE_AND_GE_ZERO",
        "repair_or_clamp_applied": False,
        "fields": {
            name: {
                "global_minimum": float(physical_global_min[name]),
                "negative_count": int(physical_negative_counts[name]),
            }
            for name in physical_global_min
        },
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    # Validation above is intentionally strict; the summary counters make the
    # formal gate explicit without an additional cache or source-PT pass.
    report = {
        "verdict": FORMAL_VERDICT if formal_complete else PARTIAL_VERDICT,
        "formal_complete": formal_complete,
        "cache_format": CACHE_FORMAT,
        "policy_id": POLICY_ID,
        "authoritative_policy": authoritative_policy,
        "manifest_audit": manifest_audit,
        "requested_group_count": len(group_ids),
        "expected_formal_group_count": FORMAL_GROUP_COUNT,
        "row_count": len(row_records),
        "expected_formal_row_count": FORMAL_ROW_COUNT,
        "three_rows_per_group": len(row_records) == 3 * len(group_ids),
        "built_group_count": built_count,
        "resumed_group_count": resumed_count,
        "group_bucket_counts": dict(sorted(group_bucket_counts.items())),
        "row_bucket_counts": dict(sorted(row_bucket_counts.items())),
        "family_group_counts": dict(sorted(family_group_counts.items())),
        "target_semantics": {
            "SDV14": "PHYSICAL_INSTANTANEOUS",
            "SDV15": "PHYSICAL_THREE_SNAPSHOT_CHRONOLOGICAL_CUMMAX",
            "value_sorting": False,
            "frame_role": "chronological_audit_and_sampling_only",
            "bucket_rule": "label_derived_g14_g15_never_fixed_stage",
            "state0_elastic_or_damage_free_claim_allowed": False,
        },
        "native_resin_mask": "MatTag == 0 or MatTag == 0.5",
        "fiber_excluded": True,
        "no_damage_hotspot": "ALL_ZERO",
        "corrected_monotonic_violation_count": corrected_violations,
        "no_damage_hotspot_violation_count": no_damage_hotspot_violations,
        "native_domain_audit": native_domain_audit,
        "physical_nonnegative_audit": physical_nonnegative_audit,
        "cache_dir": str(cache_dir.resolve()),
        "cache_index_path": str(
            (output_dir / "stageC2_group_cache_index.json").resolve()
        ),
        "cache_index_sha256": cache_index_file_hash,
        "transform_report": transform_report,
        "output_files": {
            "group_buckets": str(
                (output_dir / "stageC2_group_buckets.csv").resolve()
            ),
            "row_buckets": str(
                (output_dir / "stageC2_dataset_buckets.csv").resolve()
            ),
            "class_region_state_family_counts": str(
                (
                    output_dir
                    / "stageC2_class_region_state_family_counts.csv"
                ).resolve()
            ),
        },
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
        "source_pt_files_modified": 0,
        "elapsed_seconds": time.perf_counter() - start,
        "completed_at_utc": utc_now(),
    }
    if formal_complete:
        if len(group_ids) != FORMAL_GROUP_COUNT or len(row_records) != FORMAL_ROW_COUNT:
            raise RuntimeError("formal scope count gate failed")
        if transform_report is None or not transform_report["formal_complete"]:
            raise RuntimeError("formal SDV14 positive transform gate failed")
        if corrected_violations != 0:
            raise RuntimeError("formal corrected monotonicity gate failed")
        if no_damage_hotspot_violations != 0:
            raise RuntimeError("formal no-damage hotspot gate failed")
        if (
            native_domain_audit["group_count"] != FORMAL_GROUP_COUNT
            or native_domain_audit["source_row_count"] != FORMAL_ROW_COUNT
            or native_domain_audit["invalid_mat_tag_count"] != 0
            or native_domain_audit["invalid_node_type_count"] != 0
        ):
            raise RuntimeError("formal native categorical-domain gate failed")
        if any(
            int(item["negative_count"]) != 0
            or not np.isfinite(float(item["global_minimum"]))
            or float(item["global_minimum"]) < 0.0
            for item in physical_nonnegative_audit["fields"].values()
        ):
            raise RuntimeError("formal physical nonnegative-target gate failed")
    report_path = output_dir / "formal_clean_sdv_target_cache_report.json"
    atomic_json(report_path, report)
    artifact_paths = {
        "formal_report": report_path,
        "cache_index": output_dir / "stageC2_group_cache_index.json",
        "group_cache_index_csv": output_dir / "stageC2_group_cache_index.csv",
        "group_buckets": output_dir / "stageC2_group_buckets.csv",
        "row_buckets": output_dir / "stageC2_dataset_buckets.csv",
        "class_region_state_family_counts": (
            output_dir / "stageC2_class_region_state_family_counts.csv"
        ),
        "sdv14_positive_transform_report": (
            output_dir / "sdv14_positive_transform_report.json"
        ),
    }
    if transform_report is not None:
        artifact_paths["sdv14_positive_transform"] = Path(
            transform_report["transform_path"]
        )
    artifact_hash_manifest = {
        "verdict": report["verdict"],
        "formal_complete": formal_complete,
        "manifest_sha256": manifest_audit["manifest_sha256"],
        "cache_index_sha256": cache_index_file_hash,
        "artifacts": {
            name: {
                "path": str(path.resolve()),
                "sha256": sha256_file(path).upper(),
            }
            for name, path in artifact_paths.items()
            if path.is_file()
        },
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
        "created_at_utc": utc_now(),
    }
    artifact_manifest_path = (
        output_dir / "formal_clean_sdv_target_cache_artifact_hashes.json"
    )
    atomic_json(artifact_manifest_path, artifact_hash_manifest)
    (
        output_dir / "formal_clean_sdv_target_cache_artifact_hashes.sha256"
    ).write_text(
        sha256_file(artifact_manifest_path).upper()
        + "  "
        + artifact_manifest_path.name
        + "\n",
        encoding="ascii",
    )
    atomic_json(
        output_dir / "cache_build_state.json",
        {
            "status": "COMPLETE",
            "verdict": report["verdict"],
            "completed_group_count": len(group_ids),
            "built_group_count": built_count,
            "resumed_group_count": resumed_count,
            "cache_index_sha256": cache_index_file_hash,
            "validation_pt_reads": 0,
            "test_pt_reads": 0,
            "locked_test_access_count": 0,
            "completed_at_utc": utc_now(),
        },
    )
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build resume-safe clean Stage C2 targets from original train groups only"
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--legacy_scaler_dir", type=Path, default=DEFAULT_LEGACY_DIR)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=TARGET_ROOT / "audit_outputs" / "formal_cache_audit_1group",
    )
    parser.add_argument(
        "--target_cache_dir",
        type=Path,
        default=TARGET_ROOT
        / "audit_outputs"
        / "formal_cache_audit_1group"
        / "group_cache",
    )
    parser.add_argument(
        "--audit_groups",
        type=int,
        default=1,
        help=f"Number of leading train groups; use {FORMAL_GROUP_COUNT} for formal",
    )
    parser.add_argument("--resume", type=int, choices=(0, 1), default=1)
    parser.add_argument(
        "--fit_positive_transform", type=int, choices=(0, 1), default=1
    )
    parser.add_argument(
        "--rebuild_invalid_cache",
        type=int,
        choices=(0, 1),
        default=0,
        help="Explicitly permit replacing a complete but invalid derived cache pair",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2, ensure_ascii=False), flush=True)
