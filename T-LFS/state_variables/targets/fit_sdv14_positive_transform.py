"""Fit the SDV14 positive-magnitude transform on train resin nodes only.

This is intentionally separate from the macro/U/S6/LE scalers.  SDV14 uses a
positive-only ``log1p`` magnitude representation followed by a train-only
StandardScaler. Inactive and fiber nodes never enter the magnitude fit.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from build_clean_sdv_targets import (
    DEFAULT_LEGACY_DIR,
    DEFAULT_MANIFEST,
    EPS14,
    TARGET_ROOT,
    atomic_json,
    build_group_targets,
    deny_protected_path,
    frame_from_graph,
    load_original_train_rows,
    sha256_json,
)

import sys

PROJECT_ROOT = Path(r"C:\paper\paperThree")
ADAPTER_ROOT = PROJECT_ROOT / "V20" / "04_physical_data_adapter"
if str(ADAPTER_ROOT) not in sys.path:
    sys.path.insert(0, str(ADAPTER_ROOT))
from v20_physical_adapter import (  # noqa: E402
    load_legacy_scalers,
    recover_physical_graph,
    sha256_file,
)


FORMAT = "V60_SDV14_POSITIVE_LOG1P_STANDARD_V1"


def atomic_joblib(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(payload, temporary, compress=3)
    os.replace(temporary, path)


def positive_log1p(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if np.any(values <= EPS14) or not np.isfinite(values).all():
        raise ValueError("SDV14 magnitude transform accepts finite positive values only")
    return np.log1p(values).reshape(-1, 1)


def transform_positive(values: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(positive_log1p(values))


def inverse_positive(values: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    log_values = scaler.inverse_transform(np.asarray(values, dtype=np.float64))
    physical = np.expm1(log_values)
    if not np.isfinite(physical).all():
        raise ValueError("inverse SDV14 magnitude contains NaN/Inf")
    return physical


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    rows, manifest_audit = load_original_train_rows(Path(args.manifest))
    group_ids = sorted(int(value) for value in rows["split_group"].unique())[
        : int(args.audit_groups)
    ]
    if not group_ids:
        raise ValueError("--audit_groups must be positive")
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else TARGET_ROOT / "audit_outputs" / f"sdv14_transform_groups_{len(group_ids)}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    legacy_dir = Path(args.legacy_scaler_dir)
    legacy = load_legacy_scalers(
        legacy_dir / "macro_scaler.pkl",
        legacy_dir / "micro_u_scaler.pkl",
        legacy_dir / "micro_s_scaler.pkl",
        legacy_dir / "micro_le_scaler.pkl",
    )
    scaler = StandardScaler(copy=True, with_mean=True, with_std=True)
    positive_count = 0
    per_group: list[dict[str, Any]] = []

    def positive_from_group(group_id: int) -> np.ndarray:
        if args.target_cache_dir:
            cache_path = (
                Path(args.target_cache_dir)
                / f"group_{group_id}_physical_sdv_targets.npz"
            )
            cache_path = deny_protected_path(cache_path)
            if not cache_path.is_file():
                raise FileNotFoundError(cache_path)
            with np.load(cache_path, allow_pickle=False) as payload:
                values = np.asarray(
                    payload["sdv14_physical_instantaneous"], dtype=np.float64
                )
                active = np.asarray(payload["sdv14_active"], dtype=bool)
            if values.shape != active.shape or values.ndim != 2:
                raise ValueError(
                    f"invalid cached SDV14 target shape for group {group_id}"
                )
            return values[active]

        frames = []
        group_rows = rows.loc[rows["split_group"] == group_id].sort_values(
            "frame_local_idx", kind="mergesort"
        )
        for _, row in group_rows.iterrows():
            physical = recover_physical_graph(
                deny_protected_path(Path(str(row["absolute_path"]))),
                legacy,
                require_metadata=True,
            )
            frames.append(frame_from_graph(row, physical))
        targets = build_group_targets(frames)
        return targets["sdv14_physical_instantaneous"][
            targets["sdv14_active"]
        ]

    for group_id in group_ids:
        positive = positive_from_group(group_id)
        if len(positive):
            scaler.partial_fit(positive_log1p(positive))
        positive_count += int(len(positive))
        per_group.append(
            {
                "source_group_id": group_id,
                "positive_count": int(len(positive)),
                "minimum_positive": float(np.min(positive)) if len(positive) else None,
                "maximum_positive": float(np.max(positive)) if len(positive) else None,
            }
        )
    if positive_count == 0:
        raise RuntimeError("FAIL_V60_SDV14_NO_POSITIVE_MAGNITUDES_IN_AUDIT")
    formal_complete = len(group_ids) == int(manifest_audit["group_count"])
    scaler_path = output_dir / (
        "v60_sdv14_positive_train_only_transform.joblib"
        if formal_complete
        else "sdv14_positive_log1p_scaler.joblib"
    )
    artifact: Any
    if formal_complete:
        artifact = {
            "format": FORMAT,
            "entity": "SDV14_POSITIVE_MAGNITUDE",
            "fit_scope": "ORIGINAL_TRAIN_RESIN_POSITIVE_ONLY",
            "transform": "StandardScaler(log1p(physical_SDV14_positive))",
            "inverse_transform": "expm1(StandardScaler.inverse_transform(value))",
            "eps14": EPS14,
            "manifest_path": str(Path(args.manifest).resolve()),
            "manifest_sha256": manifest_audit["manifest_sha256"],
            "group_ids_sha256": sha256_json(group_ids),
            "target_cache_dir": (
                str(Path(args.target_cache_dir).resolve())
                if args.target_cache_dir
                else None
            ),
            "scaler": scaler,
            "locked_test_access_count": 0,
        }
    else:
        artifact = scaler
    atomic_joblib(scaler_path, artifact)

    # Re-read only the already selected train groups to validate the transform.
    max_roundtrip = 0.0
    for group_id in group_ids:
        positive = positive_from_group(group_id)
        if len(positive):
            reconstructed = inverse_positive(transform_positive(positive, scaler), scaler)
            max_roundtrip = max(
                max_roundtrip,
                float(np.max(np.abs(reconstructed.reshape(-1) - positive))),
            )
    report = {
        "verdict": (
            "PASS_V60_SDV14_POSITIVE_TRANSFORM"
            if formal_complete
            else "PASS_V60_SDV14_POSITIVE_TRANSFORM_AUDIT_PARTIAL"
        ),
        "format": FORMAT,
        "formal_complete": formal_complete,
        "fit_scope": "ORIGINAL_TRAIN_RESIN_POSITIVE_ONLY",
        "eps14": EPS14,
        "forward_transform": "StandardScaler(log1p(physical_SDV14_positive))",
        "inverse_transform": "expm1(StandardScaler.inverse_transform(value))",
        "generic_raw_sdv_scaler_used": False,
        "inactive_nodes_used": 0,
        "fiber_nodes_used": 0,
        "audit_group_ids": group_ids,
        "audit_group_ids_sha256": sha256_json(group_ids),
        "positive_observation_count": positive_count,
        "scaler_path": str(scaler_path),
        "scaler_sha256": sha256_file(scaler_path).upper(),
        "n_features_in": int(scaler.n_features_in_),
        "n_samples_seen": int(np.asarray(scaler.n_samples_seen_).min()),
        "mean": np.asarray(scaler.mean_).tolist(),
        "scale": np.asarray(scaler.scale_).tolist(),
        "max_roundtrip_abs_error": max_roundtrip,
        "manifest_audit": manifest_audit,
        "per_group": per_group,
        "target_cache_dir": (
            str(Path(args.target_cache_dir).resolve())
            if args.target_cache_dir
            else None
        ),
        "target_cache_used": bool(args.target_cache_dir),
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    atomic_json(output_dir / "sdv14_positive_transform_audit.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--legacy_scaler_dir", type=Path, default=DEFAULT_LEGACY_DIR)
    parser.add_argument("--audit_groups", type=int, default=1)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--target_cache_dir", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run_audit(parse_args()), indent=2), flush=True)
