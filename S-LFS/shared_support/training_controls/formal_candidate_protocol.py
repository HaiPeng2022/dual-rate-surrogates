"""Immutable, commit-only formal-validation checkpoint retention.

Every checkpoint evaluated on a full formal validation is retained as an
immutable committed generation.  The training ``last.pt`` generation is the
only permitted source; compatibility mirrors are never trusted.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from checkpoint_transaction import (
    checkpoint_commit_path,
    commit_checkpoint_generation,
    resolve_committed_checkpoint,
)


FORMAT = "V60_FORMAL_VALIDATION_CANDIDATE_V1"
MANIFEST_FORMAT = "V60_FORMAL_VALIDATION_CANDIDATE_MANIFEST_V1"


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest().upper()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(
                dict(value),
                handle,
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with temporary.open("x", encoding="ascii", newline="\n") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _immutable_json(path: Path, value: Mapping[str, Any]) -> None:
    """Create once; an existing byte-different record is a fatal conflict."""

    encoded = (
        json.dumps(
            dict(value),
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        if path.read_bytes() != encoded:
            raise RuntimeError(
                "FAIL_FORMAL_CANDIDATE_IMMUTABLE_METADATA_CONFLICT"
            )


def require_component_health(
    component_health: Mapping[str, Mapping[str, Any]],
    *,
    required_components: Sequence[str],
) -> dict[str, Any]:
    """Fail closed on missing, nonfinite, or zero-variance model outputs."""

    required = tuple(str(name) for name in required_components)
    if not required:
        raise RuntimeError("FAIL_FORMAL_CANDIDATE_REQUIRED_COMPONENTS_EMPTY")
    if set(component_health) != set(required):
        raise RuntimeError("FAIL_FORMAL_CANDIDATE_COMPONENT_KEY_DRIFT")
    normalized: dict[str, dict[str, Any]] = {}
    for name in required:
        row = dict(component_health[name])
        count = int(row.get("count", -1))
        std = float(row.get("std", math.nan))
        minimum = float(row.get("min", math.nan))
        maximum = float(row.get("max", math.nan))
        finite = row.get("finite") is True and all(
            math.isfinite(value) for value in (std, minimum, maximum)
        )
        noncollapsed = bool(
            finite
            and count > 1
            and std > 1.0e-8
            and maximum > minimum
            and row.get("noncollapsed") is True
        )
        if not noncollapsed:
            raise RuntimeError(
                f"FAIL_FORMAL_CANDIDATE_COMPONENT_COLLAPSE:{name}"
            )
        normalized[name] = {
            "count": count,
            "std": std,
            "min": minimum,
            "max": maximum,
            "finite": True,
            "noncollapsed": True,
        }
    return {
        "required_components": list(required),
        "components": normalized,
        "all_components_finite": True,
        "all_components_noncollapsed": True,
    }


def _resolve_commit_only(path: Path) -> dict[str, Any]:
    if not checkpoint_commit_path(path).is_file():
        raise RuntimeError(
            "FAIL_FORMAL_CANDIDATE_SOURCE_COMMIT_POINTER_MISSING"
        )
    resolved = dict(resolve_committed_checkpoint(path))
    if resolved.get("legacy_single_file") is not False:
        raise RuntimeError("FAIL_FORMAL_CANDIDATE_LEGACY_SOURCE_FORBIDDEN")
    generation = Path(str(resolved["generation_path"]))
    if not generation.is_file():
        raise RuntimeError("FAIL_FORMAL_CANDIDATE_SOURCE_GENERATION_MISSING")
    if sha256_file(generation) != str(resolved["sha256"]).upper():
        raise RuntimeError("FAIL_FORMAL_CANDIDATE_SOURCE_REHASH")
    return resolved


def retain_formal_candidate(
    *,
    output_dir: str | Path,
    branch: str,
    epoch: int,
    last_path: str | Path,
    validation: Mapping[str, Any],
    selection_metric_name: str,
    selection_metric_value: float,
    component_health: Mapping[str, Mapping[str, Any]],
    required_components: Sequence[str],
) -> dict[str, Any]:
    """Retain the exact committed epoch evaluated by formal validation."""

    output = Path(output_dir)
    epoch_i = int(epoch)
    if epoch_i <= 0:
        raise RuntimeError("FAIL_FORMAL_CANDIDATE_EPOCH")
    metric = float(selection_metric_value)
    if not math.isfinite(metric):
        raise RuntimeError("FAIL_FORMAL_CANDIDATE_SELECTION_METRIC_NONFINITE")
    health = require_component_health(
        component_health,
        required_components=required_components,
    )
    source = _resolve_commit_only(Path(last_path))
    source_generation = Path(str(source["generation_path"]))
    candidates = output / "formal_candidates"
    logical_candidate = candidates / f"epoch_{epoch_i:04d}.pt"
    metadata_path = candidates / f"epoch_{epoch_i:04d}.json"

    if checkpoint_commit_path(logical_candidate).is_file():
        committed_candidate = _resolve_commit_only(logical_candidate)
        if (
            str(committed_candidate["sha256"]).upper()
            != str(source["sha256"]).upper()
        ):
            raise RuntimeError(
                "FAIL_FORMAL_CANDIDATE_IMMUTABLE_CHECKPOINT_CONFLICT"
            )
    else:
        if logical_candidate.exists():
            raise RuntimeError(
                "FAIL_FORMAL_CANDIDATE_UNCOMMITTED_LEGACY_FILE"
            )

        def _copy_source(temporary: Path) -> None:
            with source_generation.open("rb") as reader, temporary.open(
                "wb"
            ) as writer:
                shutil.copyfileobj(reader, writer, 8 * 1024 * 1024)
                writer.flush()
                os.fsync(writer.fileno())

        committed_candidate = dict(
            commit_checkpoint_generation(
                logical_candidate,
                write_payload=_copy_source,
            )
        )
        if (
            str(committed_candidate["sha256"]).upper()
            != str(source["sha256"]).upper()
        ):
            raise RuntimeError("FAIL_FORMAL_CANDIDATE_COPY_SHA256")

    validation_payload = dict(validation)
    metadata = {
        "format": FORMAT,
        "branch": str(branch),
        "epoch": epoch_i,
        "checkpoint": {
            "logical_path": str(logical_candidate.resolve()),
            "commit_manifest": str(
                checkpoint_commit_path(logical_candidate).resolve()
            ),
            "generation_path": str(
                committed_candidate["generation_path"]
            ),
            "sha256": str(committed_candidate["sha256"]).upper(),
            "source_last_logical_path": str(Path(last_path).resolve()),
            "source_last_generation_path": str(source["generation_path"]),
            "source_last_generation_id": source.get("generation_id"),
            "source_last_sha256": str(source["sha256"]).upper(),
            "byte_identical_to_committed_last": True,
            "commit_only_authority": True,
        },
        "selection": {
            "metric_name": str(selection_metric_name),
            "metric_value": metric,
            "rule_changed": False,
        },
        "health": health,
        "validation_sha256": canonical_json_sha256(validation_payload),
        "validation": validation_payload,
        "locked_test_access_count": 0,
    }
    _immutable_json(metadata_path, metadata)

    records = []
    for path in sorted(
        candidates.glob("epoch_[0-9][0-9][0-9][0-9].json")
    ):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("format") != FORMAT:
            raise RuntimeError("FAIL_FORMAL_CANDIDATE_METADATA_FORMAT")
        candidate_checkpoint = Path(
            str((payload.get("checkpoint") or {}).get("logical_path", ""))
        )
        resolved = _resolve_commit_only(candidate_checkpoint)
        if (
            str(resolved["sha256"]).upper()
            != str((payload.get("checkpoint") or {}).get("sha256", "")).upper()
        ):
            raise RuntimeError("FAIL_FORMAL_CANDIDATE_MANIFEST_REHASH")
        records.append(payload)
    epochs = [int(row["epoch"]) for row in records]
    if len(epochs) != len(set(epochs)):
        raise RuntimeError("FAIL_FORMAL_CANDIDATE_DUPLICATE_EPOCH")
    manifest = {
        "format": MANIFEST_FORMAT,
        "branch": str(branch),
        "candidate_count": len(records),
        "epochs": epochs,
        "candidates": records,
        "all_commit_only": True,
        "all_health_gates_passed": True,
        "selection_rule_changed": False,
        "locked_test_access_count": 0,
    }
    manifest_path = candidates / "formal_candidate_manifest.json"
    _atomic_json(manifest_path, manifest)
    manifest_sha256 = sha256_file(manifest_path)
    _atomic_text(
        candidates / "formal_candidate_manifest.sha256",
        f"{manifest_sha256}  {manifest_path.name}\n",
    )
    return {
        "candidate_path": str(logical_candidate.resolve()),
        "candidate_sha256": str(committed_candidate["sha256"]).upper(),
        "candidate_metadata_path": str(metadata_path.resolve()),
        "candidate_metadata_sha256": sha256_file(metadata_path),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": manifest_sha256,
        "health_gate": True,
        "commit_only_authority": True,
    }
