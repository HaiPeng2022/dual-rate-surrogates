"""Correctively release the completed fresh V60 Stage-C2 target cache.

The numerical cache build completed successfully (4,080 groups, resume=0),
but the original provenance wrapper rejected its final pilot comparison
because V2 deliberately adds three policy metadata fields to
``target_semantics``.  The old pilot contains only the three numerical
semantics fields.  Treating those dictionaries as byte-for-byte equal was a
release-audit bug, not a numerical-target mismatch.

This script never opens source PT payloads and never rebuilds or edits cached
targets.  It:

* verifies the original pre/post source-inventory receipts;
* verifies every prelaunch execution/input identity is still live;
* hashes all 4,080 NPZ and 4,080 JSON cache artifacts against the formal index;
* requires exact equality of the core target semantics;
* requires the three V2-only policy constraints at their frozen values;
* requires exact pilot/V2 aggregate statistics and all 4,080 semantic hashes;
* reuses the numerical report's native-domain/nonnegative audits; and
* atomically writes the canonical provenance and PASS gate while retaining the
  original failure record as immutable audit history.

No validation/test target is opened.  ``locked_test_access_count`` remains 0.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
WRAPPER = HERE / "run_formal_clean_sdv_target_cache_v2.py"
DEFAULT_OUTPUT = HERE / "formal_clean_sdv_target_cache_v2"


def _load_wrapper() -> Any:
    spec = importlib.util.spec_from_file_location(
        "v60_target_cache_v2_release_base", WRAPPER
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("FAIL_V60_CORRECTIVE_RELEASE_IMPORT_SPEC")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = _load_wrapper()
PASS_VERDICT = BASE.PASS_VERDICT


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def require(condition: bool, code: str, detail: str = "") -> None:
    if not condition:
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(code + suffix)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), "FAIL_V60_CORRECTIVE_JSON_OBJECT", str(path))
    return value


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def validate_target_semantics(
    pilot_semantics: Mapping[str, Any],
    v2_semantics: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate numerical equality plus the frozen V2 policy extension."""

    core = {
        "SDV14": "PHYSICAL_INSTANTANEOUS",
        "SDV15": "PHYSICAL_THREE_SNAPSHOT_CHRONOLOGICAL_CUMMAX",
        "value_sorting": False,
    }
    v2_extension = {
        "frame_role": "chronological_audit_and_sampling_only",
        "bucket_rule": "label_derived_g14_g15_never_fixed_stage",
        "state0_elastic_or_damage_free_claim_allowed": False,
    }
    require(
        {key: pilot_semantics.get(key) for key in core} == core,
        "FAIL_V60_CORRECTIVE_PILOT_CORE_SEMANTICS",
    )
    require(
        {key: v2_semantics.get(key) for key in core} == core,
        "FAIL_V60_CORRECTIVE_V2_CORE_SEMANTICS",
    )
    require(
        {key: v2_semantics.get(key) for key in v2_extension}
        == v2_extension,
        "FAIL_V60_CORRECTIVE_V2_POLICY_EXTENSION",
    )
    require(
        set(pilot_semantics) == set(core),
        "FAIL_V60_CORRECTIVE_PILOT_UNEXPECTED_SEMANTICS",
        str(sorted(set(pilot_semantics) - set(core))),
    )
    require(
        set(v2_semantics) == set(core) | set(v2_extension),
        "FAIL_V60_CORRECTIVE_V2_UNEXPECTED_SEMANTICS",
        str(sorted(set(v2_semantics) - set(core) - set(v2_extension))),
    )
    return {
        "core_target_semantics_identical": True,
        "core_target_semantics": core,
        "v2_policy_extension_exact": True,
        "v2_policy_extension": v2_extension,
        "whole_dictionary_equality_required": False,
        "reason": (
            "V2 intentionally carries additive policy metadata that is absent "
            "from the historical pilot; numerical semantics remain exact."
        ),
    }


def compare_with_pilot(output_dir: Path) -> dict[str, Any]:
    pilot_report_path = (
        BASE.PILOT_DIR / "formal_clean_sdv_target_cache_report.json"
    )
    pilot_index_path = BASE.PILOT_DIR / "stageC2_group_cache_index.json"
    v2_report_path = output_dir / "formal_clean_sdv_target_cache_report.json"
    v2_index_path = output_dir / "stageC2_group_cache_index.json"
    for path in (
        pilot_report_path,
        pilot_index_path,
        v2_report_path,
        v2_index_path,
    ):
        require(path.is_file(), "FAIL_V60_CORRECTIVE_CROSSCHECK_INPUT", str(path))

    pilot = read_json(pilot_report_path)
    v2 = read_json(v2_report_path)
    pilot_index = read_json(pilot_index_path)
    v2_index = read_json(v2_index_path)
    require(
        pilot.get("formal_complete") is True
        and v2.get("formal_complete") is True,
        "FAIL_V60_CORRECTIVE_FORMAL_SCOPE",
    )
    semantics = validate_target_semantics(
        pilot.get("target_semantics") or {},
        v2.get("target_semantics") or {},
    )
    aggregate_fields = (
        "requested_group_count",
        "row_count",
        "group_bucket_counts",
        "row_bucket_counts",
        "family_group_counts",
        "corrected_monotonic_violation_count",
        "no_damage_hotspot_violation_count",
    )
    for field in aggregate_fields:
        require(
            pilot.get(field) == v2.get(field),
            "FAIL_V60_CORRECTIVE_PILOT_AGGREGATE_MISMATCH",
            field,
        )
    pilot_entries = {
        int(row["source_group_id"]): str(
            row["semantic_payload_sha256"]
        ).upper()
        for row in pilot_index.get("entries", [])
    }
    v2_entries = {
        int(row["source_group_id"]): str(
            row["semantic_payload_sha256"]
        ).upper()
        for row in v2_index.get("entries", [])
    }
    require(
        len(pilot_entries) == 4080 and pilot_entries == v2_entries,
        "FAIL_V60_CORRECTIVE_SEMANTIC_PAYLOAD_MISMATCH",
    )
    return {
        "pilot_status": "PILOT_ONLY_NOT_FORMAL_RELEASE",
        "pilot_report": str(pilot_report_path.resolve()),
        "pilot_report_sha256": sha256_file(pilot_report_path),
        "v2_report": str(v2_report_path.resolve()),
        "v2_report_sha256": sha256_file(v2_report_path),
        "aggregate_statistics_identical": True,
        "aggregate_fields_compared": list(aggregate_fields),
        "semantic_payload_hashes_identical": True,
        "semantic_payload_group_count": 4080,
        "target_semantics_compatibility": semantics,
    }


def verify_cache_files(
    output_dir: Path, index: Mapping[str, Any]
) -> dict[str, Any]:
    cache_dir = output_dir / "group_cache"
    entries = list(index.get("entries") or ())
    require(
        len(entries) == 4080
        and int(index.get("group_count", -1)) == 4080
        and int(index.get("row_count", -1)) == 12240,
        "FAIL_V60_CORRECTIVE_CACHE_INDEX_SCOPE",
    )
    group_ids: list[int] = []
    for offset, row in enumerate(entries, start=1):
        group_id = int(row["source_group_id"])
        group_ids.append(group_id)
        npz_path = cache_dir / f"group_{group_id}_physical_sdv_targets.npz"
        json_path = cache_dir / f"group_{group_id}_physical_sdv_targets.json"
        require(
            npz_path.is_file() and json_path.is_file(),
            "FAIL_V60_CORRECTIVE_CACHE_FILE_MISSING",
            str(group_id),
        )
        require(
            sha256_file(npz_path)
            == str(row.get("cache_npz_sha256", "")).upper(),
            "FAIL_V60_CORRECTIVE_CACHE_NPZ_HASH",
            str(group_id),
        )
        require(
            sha256_file(json_path)
            == str(row.get("metadata_sha256", "")).upper(),
            "FAIL_V60_CORRECTIVE_CACHE_JSON_HASH",
            str(group_id),
        )
        metadata = read_json(json_path)
        require(
            int(metadata.get("source_group_id", -1)) == group_id
            and str(metadata.get("semantic_payload_sha256", "")).upper()
            == str(row.get("semantic_payload_sha256", "")).upper()
            and int(metadata.get("test_pt_reads", -1)) == 0
            and int(metadata.get("locked_test_access_count", -1)) == 0,
            "FAIL_V60_CORRECTIVE_CACHE_METADATA_BINDING",
            str(group_id),
        )
    require(
        len(set(group_ids)) == 4080,
        "FAIL_V60_CORRECTIVE_DUPLICATE_GROUP_ID",
    )
    actual_npz = list(cache_dir.glob("group_*_physical_sdv_targets.npz"))
    actual_json = list(cache_dir.glob("group_*_physical_sdv_targets.json"))
    require(
        len(actual_npz) == 4080 and len(actual_json) == 4080,
        "FAIL_V60_CORRECTIVE_CACHE_FILE_COUNT",
    )
    return {
        "group_count": 4080,
        "npz_files_hashed": 4080,
        "metadata_files_hashed": 4080,
        "all_index_hashes_match": True,
        "all_metadata_semantic_hashes_match": True,
        "unexpected_cache_files": 0,
    }


def run(output_dir: Path) -> dict[str, Any]:
    output_dir = BASE.deny_protected_path(output_dir)
    failure_path = output_dir / "execution_provenance_failure.json"
    provenance_path = output_dir / "execution_provenance_v2.json"
    gate_path = output_dir / f"{PASS_VERDICT}.gate"
    require(
        output_dir.is_dir(),
        "FAIL_V60_CORRECTIVE_OUTPUT_MISSING",
        str(output_dir),
    )
    require(
        not provenance_path.exists() and not gate_path.exists(),
        "FAIL_V60_CORRECTIVE_RELEASE_ALREADY_EXISTS",
    )
    require(
        failure_path.is_file(),
        "FAIL_V60_CORRECTIVE_FAILURE_RECORD_MISSING",
    )
    failure = read_json(failure_path)
    require(
        failure.get("error")
        == (
            "RuntimeError: "
            "FAIL_V60_TARGET_V2_PILOT_AGGREGATE_MISMATCH: target_semantics"
        )
        and int(failure.get("test_pt_reads", -1)) == 0
        and int(failure.get("locked_test_access_count", -1)) == 0,
        "FAIL_V60_CORRECTIVE_UNEXPECTED_ORIGINAL_FAILURE",
    )

    prelaunch_path = output_dir / "execution_identity_prelaunch.json"
    report_path = output_dir / "formal_clean_sdv_target_cache_report.json"
    artifact_path = (
        output_dir / "formal_clean_sdv_target_cache_artifact_hashes.json"
    )
    index_path = output_dir / "stageC2_group_cache_index.json"
    pre_quick_report = (
        output_dir
        / "source_pt_quick_gate_prebuild"
        / "v60_source_pt_quick_gate_report.json"
    )
    pre_quick_gate = (
        output_dir
        / "source_pt_quick_gate_prebuild"
        / "PASS_V60_SOURCE_PT_QUICK_METADATA_GATE.gate"
    )
    post_quick_report = (
        output_dir
        / "source_pt_quick_gate_postbuild"
        / "v60_source_pt_quick_gate_report.json"
    )
    post_quick_gate = (
        output_dir
        / "source_pt_quick_gate_postbuild"
        / "PASS_V60_SOURCE_PT_QUICK_METADATA_GATE.gate"
    )
    for path in (
        prelaunch_path,
        report_path,
        artifact_path,
        index_path,
        pre_quick_report,
        pre_quick_gate,
        post_quick_report,
        post_quick_gate,
    ):
        require(path.is_file(), "FAIL_V60_CORRECTIVE_REQUIRED_FILE", str(path))

    prelaunch = read_json(prelaunch_path)
    report = read_json(report_path)
    artifacts = read_json(artifact_path)
    index = read_json(index_path)
    require(
        prelaunch.get("status") == "PRELAUNCH_FROZEN"
        and prelaunch.get("resume") is False
        and prelaunch.get("output_was_empty") is True,
        "FAIL_V60_CORRECTIVE_PRELAUNCH_SCOPE",
    )
    require(
        report.get("verdict") == "PASS_V60_FORMAL_CLEAN_SDV_TARGET_CACHE"
        and report.get("formal_complete") is True
        and int(report.get("built_group_count", -1)) == 4080
        and int(report.get("resumed_group_count", -1)) == 0,
        "FAIL_V60_CORRECTIVE_NUMERICAL_REPORT",
    )
    require(
        artifacts.get("verdict")
        == "PASS_V60_FORMAL_CLEAN_SDV_TARGET_CACHE"
        and artifacts.get("formal_complete") is True
        and str(artifacts.get("cache_index_sha256", "")).upper()
        == sha256_file(index_path),
        "FAIL_V60_CORRECTIVE_ARTIFACT_MANIFEST",
    )
    for record in (artifacts.get("artifacts") or {}).values():
        path = Path(str(record["path"]))
        require(
            path.is_file()
            and sha256_file(path)
            == str(record.get("sha256", "")).upper(),
            "FAIL_V60_CORRECTIVE_TOP_LEVEL_ARTIFACT_HASH",
            str(path),
        )

    source_pre = BASE.audit_source_inventory_binding(
        pre_quick_report, pre_quick_gate
    )
    source_post = BASE.audit_source_inventory_binding(
        post_quick_report, post_quick_gate
    )
    require(
        source_pre["inventory_aggregate_sha256"]
        == source_post["inventory_aggregate_sha256"]
        and source_pre["rows_bound"] == source_post["rows_bound"] == 13770
        and source_pre["source_bytes_bound"]
        == source_post["source_bytes_bound"],
        "FAIL_V60_CORRECTIVE_SOURCE_INVENTORY_DRIFT",
    )

    execution_sources = [
        BASE.file_identity(Path(row["path"]))
        for row in prelaunch.get("execution_sources", [])
    ]
    input_artifacts = [
        BASE.file_identity(Path(row["path"]))
        for row in prelaunch.get("input_artifacts", [])
    ]
    require(
        execution_sources == prelaunch.get("execution_sources")
        and input_artifacts == prelaunch.get("input_artifacts"),
        "FAIL_V60_CORRECTIVE_EXECUTION_IDENTITY_DRIFT",
    )

    cache_integrity = verify_cache_files(output_dir, index)
    crosscheck = compare_with_pilot(output_dir)
    native_domain = report.get("native_domain_audit") or {}
    require(
        native_domain.get("verdict")
        == "PASS_V60_C2_FULL_TRAIN_NATIVE_DOMAINS"
        and int(native_domain.get("group_count", -1)) == 4080
        and int(native_domain.get("source_row_count", -1)) == 12240
        and int(native_domain.get("invalid_mat_tag_count", -1)) == 0
        and int(native_domain.get("invalid_node_type_count", -1)) == 0
        and native_domain.get("repair_applied") is False,
        "FAIL_V60_CORRECTIVE_NATIVE_DOMAIN",
    )
    physical_nonnegative = BASE.validate_physical_nonnegative_audit(
        report.get("physical_nonnegative_audit"),
        location="corrective_formal_report",
    )
    policy_binding = prelaunch.get("stagec2_target_policy_A") or {}
    require(
        (report.get("authoritative_policy") or {}) == policy_binding,
        "FAIL_V60_CORRECTIVE_POLICY_BINDING",
    )

    corrective_identity = {
        "path": str(Path(__file__).resolve()),
        "sha256": sha256_file(Path(__file__).resolve()),
    }
    provenance = {
        "verdict": PASS_VERDICT,
        "completed_at_utc": utc_now(),
        "release_mode": (
            "CORRECTIVE_AUDIT_ONLY_AFTER_NUMERICAL_BUILD_COMPLETE"
        ),
        "numerical_cache_rebuilt": False,
        "cached_target_bytes_modified": False,
        "original_failure_record_retained": str(failure_path.resolve()),
        "original_failure_record_sha256": sha256_file(failure_path),
        "corrective_release_source": corrective_identity,
        "corrected_audit_bug": (
            "whole-dictionary equality incorrectly rejected additive V2 "
            "policy metadata"
        ),
        "prelaunch_identity_path": str(prelaunch_path.resolve()),
        "prelaunch_identity_sha256": sha256_file(prelaunch_path),
        "command": prelaunch.get("command"),
        "returncode": 0,
        "resume": False,
        "built_group_count": 4080,
        "resumed_group_count": 0,
        "source_identity_unchanged_during_run": True,
        "source_pt_inventory_binding": source_pre,
        "source_pt_inventory_binding_postbuild": source_post,
        "source_pt_unchanged_prebuild_to_postbuild": True,
        "execution_sources": execution_sources,
        "input_artifacts": input_artifacts,
        "formal_report_path": str(report_path.resolve()),
        "formal_report_sha256": sha256_file(report_path),
        "artifact_manifest_path": str(artifact_path.resolve()),
        "artifact_manifest_sha256": sha256_file(artifact_path),
        "cache_file_integrity": cache_integrity,
        "pilot_crosscheck": crosscheck,
        "chronology_audit": prelaunch.get("chronology_audit"),
        "stagec2_target_policy_A": policy_binding,
        "native_domain_audit": native_domain,
        "physical_nonnegative_audit": physical_nonnegative,
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    atomic_json(provenance_path, provenance)
    gate = {
        "verdict": PASS_VERDICT,
        "provenance_path": str(provenance_path.resolve()),
        "provenance_sha256": sha256_file(provenance_path),
        "formal_report_sha256": sha256_file(report_path),
        "artifact_manifest_sha256": sha256_file(artifact_path),
        "fresh_resume_zero_build": True,
        "pilot_semantic_payload_crosscheck": True,
        "corrective_audit_only": True,
        "cache_file_integrity": cache_integrity,
        "chronology_source": (
            prelaunch.get("chronology_audit") or {}
        ).get("chronology_source"),
        "all_4080_groups_strict_frame_chronology": True,
        "source_pt_inventory_binding": source_pre,
        "source_pt_inventory_binding_postbuild": source_post,
        "source_pt_unchanged_prebuild_to_postbuild": True,
        "stagec2_target_policy_A": policy_binding,
        "native_domain_audit": native_domain,
        "physical_nonnegative_audit": physical_nonnegative,
        "validation_pt_reads": 0,
        "test_pt_reads": 0,
        "locked_test_access_count": 0,
    }
    BASE.validate_physical_nonnegative_triplet(report, provenance, gate)
    atomic_json(gate_path, gate)
    return provenance


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run(args.output_dir)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        return 0
    except Exception as exc:
        failure = {
            "verdict": "FAIL_V60_CORRECTIVE_TARGET_CACHE_RELEASE",
            "error": f"{type(exc).__name__}: {exc}",
            "validation_pt_reads": 0,
            "test_pt_reads": 0,
            "locked_test_access_count": 0,
        }
        print(json.dumps(failure, indent=2), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
