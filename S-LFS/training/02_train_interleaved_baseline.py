"""Formal P1-02N interleaved shared-trunk training.

This entry point implements only the already-frozen P1-02S scientific
contract.  It never imports a V62 training checkpoint and it never opens the
formal-test or NCS datasets.  The cursor stored in ``last.pt`` always points
to the next unattempted request, so a successful update is never replayed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import torch


ROOT = Path(r"C:\paper\paperThree\V20\63_clean_sharedtrunk_norouting_interleaved_seed20260727")
OUT = ROOT / "02_training"
CODE = ROOT / "code"
PILOT = Path(r"C:\paper\paperThree\V20\62_clean_sharedtrunk_norouting_seed20260727")
PILOT_CODE = PILOT / "code"
V60 = Path(r"C:\paper\paperThree\V20\60_clean_physics_semantic_rebuild")
P0 = Path(r"C:\paper\paperThree\V20\61_clean_final21_freeze_20260805\02b_final21_full_validation_and_bundle")

for directory in (CODE, PILOT_CODE):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from baseline_runtime import (  # noqa: E402
    MANIFEST,
    SEED,
    atomic_torch_save,
    autocast_context,
    build_data_runtime,
    build_grad_scaler,
    build_losses,
    build_model,
    build_optimizer,
    capture_rng,
    load_rows,
    module_digest,
    restore_rng,
    set_seed,
    sha256_file,
)
from clean_b3_loss import clean_b3_physical_loss  # noqa: E402
from clean_b3_sampler import CleanB3EpochSampler, load_clean_manifest  # noqa: E402
from clean_s6_sampler import CleanS6EpochSampler, load_frozen_s6_protocol  # noqa: E402
from clean_stagec2_data import build_validation_group_targets  # noqa: E402
from clean_stagec2_sampler import CleanStageC2Sampler  # noqa: E402
from p1_02s_common import PATTERN  # noqa: E402


FORMAT = "P1_02N_INTERLEAVED_ATOMIC_CHECKPOINT_V1"
MODEL_NAME = "CleanSharedTrunk_NoRouting_Interleaved_seed20260727"
TOTAL_MICROCYCLES = 5120
TOTAL_ATTEMPTS = {"ULE": 40960, "S6": 40960, "C2": 15360}
MILESTONES = {1024: "M1", 2048: "M2", 3072: "M3", 4096: "M4", 5120: "M5"}
MEMORY_LIMIT_BYTES = int(10 * 1024 ** 3)
LAST = OUT / "last.pt"
BEST = OUT / "best_validation.pt"
THIS_SOURCE = Path(__file__).resolve()
REGISTRATION = ROOT / "00_contract" / "interleaved_schedule_registration.json"
MILESTONE_CONTRACT = ROOT / "00_contract" / "validation_milestone_contract.json"
RESUME_CONTRACT = ROOT / "00_contract" / "schedule_resume_contract.json"
FAMILY_IDENTITY = ROOT / "00_contract" / "family_sampler_identity.json"
P1_02S_GATE = ROOT / "PASS_P1_02S_INTERLEAVED_SCHEDULE_FROZEN.gate"
PARENT_MANIFEST = ROOT / "output_sha256_manifest_postrun.csv"
PLAN = V60 / "00_governance" / "frozen_retraining_plan.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: Any, overwrite: bool = True) -> None:
    path = Path(path)
    if path.exists() and not overwrite:
        raise RuntimeError("refusing to overwrite %s" % path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(str(temporary), str(path))


def atomic_csv(path: Path, fieldnames: List[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def atomic_copy(source: Path, destination: Path) -> None:
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copy2(str(source), str(temporary))
    os.replace(str(temporary), str(destination))


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))


def file_identity(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def output_manifest() -> None:
    rows = []
    destination = OUT / "output_sha256_manifest.csv"
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.resolve() != destination.resolve() and not path.name.endswith(".tmp"):
            rows.append({
                "relative_path": str(path.relative_to(OUT)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    atomic_csv(destination, ["relative_path", "size_bytes", "sha256"], rows)


def verify_frozen_identity() -> Dict[str, Any]:
    if not PARENT_MANIFEST.is_file():
        raise FileNotFoundError(PARENT_MANIFEST)
    mismatches = []
    entries = []
    with PARENT_MANIFEST.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = ROOT / row["relative_path"]
            actual = sha256_file(path) if path.is_file() else "MISSING"
            status = "MATCH" if actual == row["sha256"] else "DRIFT"
            entries.append({"path": str(path), "expected": row["sha256"], "actual": actual, "status": status})
            if status != "MATCH":
                mismatches.append(entries[-1])

    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    bound = []
    for name, item in registration["identity"].items():
        path = Path(item["path"])
        actual = sha256_file(path) if path.is_file() else "MISSING"
        row = {"name": name, "path": str(path), "expected": item["sha256"], "actual": actual,
               "status": "MATCH" if actual == item["sha256"] else "DRIFT"}
        bound.append(row)
        if row["status"] != "MATCH":
            mismatches.append(row)
    for name in ("architecture_source", "runtime_source"):
        item = registration[name]
        path = Path(item["path"])
        actual = sha256_file(path) if path.is_file() else "MISSING"
        row = {"name": name, "path": str(path), "expected": item["sha256"], "actual": actual,
               "status": "MATCH" if actual == item["sha256"] else "DRIFT"}
        bound.append(row)
        if row["status"] != "MATCH":
            mismatches.append(row)

    mandatory = {
        "p1_02s_gate": P1_02S_GATE,
        "p0_gate": P0 / "PASS_P0_CLEAN_FINAL21_FROZEN.gate",
        "registration": REGISTRATION,
        "milestone_contract": MILESTONE_CONTRACT,
        "resume_contract": RESUME_CONTRACT,
        "family_sampler_identity": FAMILY_IDENTITY,
        "parent_manifest": PARENT_MANIFEST,
        "trainer_source": THIS_SOURCE,
    }
    identities = {name: file_identity(path) for name, path in mandatory.items()}
    if mismatches:
        raise RuntimeError("FAIL_P1_02N_PARENT_IDENTITY_DRIFT: %s" % canonical_json(mismatches))
    if registration.get("model_name") != MODEL_NAME or int(registration.get("seed", -1)) != SEED:
        raise RuntimeError("FAIL_P1_02N_REGISTRATION_IDENTITY")
    if list(registration.get("microcycle", [])) != list(PATTERN):
        raise RuntimeError("FAIL_P1_02N_PATTERN_DRIFT")
    if registration.get("total_attempts") != TOTAL_ATTEMPTS:
        raise RuntimeError("FAIL_P1_02N_BUDGET_DRIFT")
    return {
        "status": "MATCH",
        "parent_manifest_entries": len(entries),
        "parent_manifest_sha256": sha256_file(PARENT_MANIFEST),
        "bound_dependencies": bound,
        "mandatory": identities,
        "trainer_sha256": sha256_file(THIS_SOURCE),
        "old_pilot_checkpoint_loaded": False,
        "v60_final_test_data_access_count": 0,
        "ncs_data_access_count": 0,
    }


def cosine(epoch: int, maximum: int) -> float:
    if epoch >= maximum:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * float(epoch) / float(maximum)))


class FrozenDualCosineScheduler:
    """The registered two-clock cosine schedule, advanced by attempted epochs."""

    def __init__(self, optimizer: torch.optim.Optimizer) -> None:
        self.optimizer = optimizer
        self.shared_epoch_completed = 0
        self.c2_epoch_completed = 0
        self.apply()

    def apply(self) -> None:
        self.optimizer.param_groups[0]["lr"] = 1.0e-4 * cosine(self.shared_epoch_completed, 80)
        self.optimizer.param_groups[1]["lr"] = 2.0e-4 * cosine(self.c2_epoch_completed, 30)

    def sync(self, attempted: Mapping[str, int]) -> bool:
        shared = min(int(attempted["ULE"]) // 512, int(attempted["S6"]) // 512)
        c2 = int(attempted["C2"]) // 512
        if shared < self.shared_epoch_completed or c2 < self.c2_epoch_completed:
            raise RuntimeError("FAIL_P1_02N_SCHEDULER_CLOCK_REGRESSION")
        changed = shared != self.shared_epoch_completed or c2 != self.c2_epoch_completed
        self.shared_epoch_completed = shared
        self.c2_epoch_completed = c2
        self.apply()
        return changed

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format": "P1_FROZEN_DUAL_COSINE_BY_ATTEMPTED_VIRTUAL_EPOCH_V1",
            "shared_epoch_completed": self.shared_epoch_completed,
            "c2_epoch_completed": self.c2_epoch_completed,
            "lrs": [float(group["lr"]) for group in self.optimizer.param_groups],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("format") != "P1_FROZEN_DUAL_COSINE_BY_ATTEMPTED_VIRTUAL_EPOCH_V1":
            raise RuntimeError("FAIL_P1_02N_SCHEDULER_FORMAT")
        self.shared_epoch_completed = int(state["shared_epoch_completed"])
        self.c2_epoch_completed = int(state["c2_epoch_completed"])
        self.apply()
        observed = [float(group["lr"]) for group in self.optimizer.param_groups]
        if observed != [float(value) for value in state["lrs"]]:
            raise RuntimeError("FAIL_P1_02N_SCHEDULER_LR_RELOAD")


def request_key(family: str, request: Any) -> str:
    if family == "C2":
        return "%s:%s" % (int(request.source_group_id), int(request.frame_local_idx))
    row = dict(request)
    return "%s:%s" % (int(row.get("source_group_id", row.get("split_group"))), int(row["frame_local_idx"]))


class FrozenFamilyRequests:
    def __init__(self, train_rows: List[Mapping[str, str]], target_cache: Any, audit_root: Optional[Path]) -> None:
        self.b3 = CleanB3EpochSampler(load_clean_manifest(MANIFEST), seed=SEED, graphs_per_epoch=512)
        self.s6 = CleanS6EpochSampler(pd.DataFrame(train_rows), load_frozen_s6_protocol(PLAN))
        self.c2 = CleanStageC2Sampler.from_csv(target_cache.row_buckets_path, seed=SEED, graphs_per_epoch=512)
        self.audit_root = audit_root
        self.cache: Dict[str, Tuple[int, List[Any]]] = {}

    def _write_audit(self, family: str, epoch: int, audit: Any, sequence: List[Any]) -> None:
        if self.audit_root is None:
            return
        self.audit_root.mkdir(parents=True, exist_ok=True)
        payload = {
            "family": family,
            "virtual_epoch": epoch,
            "request_count": len(sequence),
            "request_sha256": hashlib.sha256(
                "\n".join(request_key(family, value) for value in sequence).encode("utf-8")
            ).hexdigest().upper(),
            "sampler_audit": audit,
        }
        path = self.audit_root / ("%s_epoch_%03d.json" % (family.lower(), epoch))
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if canonical_json(existing) != canonical_json(payload):
                raise RuntimeError("FAIL_P1_02N_SAMPLER_AUDIT_DRIFT: %s" % path)
        else:
            atomic_json(path, payload, overwrite=False)

    def _generate(self, family: str, epoch: int) -> List[Any]:
        # Sampler generation is metadata-only and may not perturb training RNG.
        state = capture_rng()
        try:
            if family == "ULE":
                sequence = self.b3.sample_epoch(epoch)
                audit = self.b3.epoch_audit(epoch)
            elif family == "S6":
                frame, audit = self.s6.sample_epoch(epoch)
                sequence = frame.to_dict("records")
            elif family == "C2":
                sequence, audit = self.c2.sample_epoch(epoch)
            else:
                raise KeyError(family)
        finally:
            restore_rng(state)
        if len(sequence) != 512:
            raise RuntimeError("FAIL_P1_02N_FAMILY_EPOCH_SIZE_%s_%s" % (family, len(sequence)))
        self._write_audit(family, epoch, audit, sequence)
        return list(sequence)

    def get(self, family: str, attempted_index: int) -> Any:
        if attempted_index < 0 or attempted_index >= TOTAL_ATTEMPTS[family]:
            raise IndexError("family request outside frozen budget")
        epoch = attempted_index // 512 + 1
        cursor = attempted_index % 512
        cached = self.cache.get(family)
        if cached is None or cached[0] != epoch:
            cached = (epoch, self._generate(family, epoch))
            self.cache[family] = cached
        return cached[1][cursor]


def row_lookup(rows: List[Mapping[str, str]]) -> Dict[Tuple[int, int], Mapping[str, str]]:
    return {(int(row["split_group"]), int(row["frame_local_idx"])): row for row in rows}


def family_loss(family: str, output: Mapping[str, torch.Tensor], sample: Any,
                c2_target: Optional[Mapping[str, torch.Tensor]], losses: Tuple[Any, ...]) -> torch.Tensor:
    u_inverse, le_inverse, s6_loss_fn, c2_loss_fn = losses
    graph_index = torch.zeros(output["U_norm"].shape[0], dtype=torch.long, device=output["U_norm"].device)
    if family == "ULE":
        result = clean_b3_physical_loss(
            {"U": output["U_norm"], "LE": output["LE_node_norm"]},
            {"U": sample.target["U"], "LE": sample.target["LE"]},
            u_inverse=u_inverse,
            le_inverse=le_inverse,
            graph_index=graph_index,
        )
        return result["loss"]
    if family == "S6":
        result = s6_loss_fn.from_normalized(
            output["S6_norm"], sample.target["S"], graph_index,
            s_mean=output["S6_norm"].new_zeros(6),
        )
        return result.loss
    if c2_target is None:
        raise RuntimeError("FAIL_P1_02N_C2_TARGET_MISSING")
    return c2_loss_fn(output, c2_target)["loss_total"]


def rng_probe() -> Dict[str, Any]:
    return {
        "python": [random.random() for _ in range(4)],
        "numpy": np.random.random(4).tolist(),
        "torch_cpu": torch.rand(4).tolist(),
        "torch_cuda": torch.rand(4, device="cuda").cpu().tolist() if torch.cuda.is_available() else [],
    }


def rng_probe_preserving() -> Dict[str, Any]:
    state = capture_rng()
    value = rng_probe()
    restore_rng(state)
    return value


def next_request_identity(runtime: Mapping[str, Any]) -> Dict[str, Any]:
    if int(runtime["microcycle"]) >= TOTAL_MICROCYCLES:
        return {"family": None, "sample_key": None}
    family = PATTERN[int(runtime["intra"])]
    request = runtime["requests"].get(family, int(runtime["family_attempted"][family]))
    return {"family": family, "sample_key": request_key(family, request)}


def elapsed_seconds(runtime: Mapping[str, Any]) -> float:
    return float(runtime.get("prior_elapsed_seconds", 0.0)) + (time.time() - float(runtime["session_started"]))


def checkpoint_payload(runtime: Mapping[str, Any], phase: str) -> Dict[str, Any]:
    next_identity = next_request_identity(runtime)
    return {
        "format": FORMAT,
        "model_name": MODEL_NAME,
        "run_uuid": runtime["run_uuid"],
        "written_at_utc": utc_now(),
        "phase": phase,
        "model": runtime["model"].state_dict(),
        "model_digest": module_digest(runtime["model"]),
        "optimizer": runtime["optimizer"].state_dict(),
        "scheduler": runtime["scheduler"].state_dict(),
        "grad_scaler": runtime["scaler"].state_dict(),
        "rng_states": capture_rng(),
        "rng_probe_after_resume": rng_probe_preserving(),
        "microcycle_index_zero_based": int(runtime["microcycle"]),
        "intra_microcycle_position_zero_based": int(runtime["intra"]),
        "global_attempts": int(sum(runtime["family_attempted"].values())),
        "family_attempted": dict(runtime["family_attempted"]),
        "family_successful": dict(runtime["family_successful"]),
        "family_skipped_nonfinite": dict(runtime["family_skipped"]),
        "family_amp_overflow": dict(runtime["family_overflow"]),
        "family_loss_sum": dict(runtime["family_loss_sum"]),
        "family_loss_count": dict(runtime["family_loss_count"]),
        "consecutive_nonfinite": int(runtime["consecutive_nonfinite"]),
        "history": list(runtime["history"]),
        "validation_history": list(runtime["validation_history"]),
        "best": dict(runtime["best"]),
        "next_pattern_family": next_identity["family"],
        "next_sample_key": next_identity["sample_key"],
        "identity": runtime["identity"],
        "elapsed_wall_seconds": elapsed_seconds(runtime),
        "deadline_epoch_seconds": float(runtime["deadline"]),
        "normalization_depth": 1,
        "batch_size": 1,
        "activation_checkpointing": True,
        "v60_final_test_510_access_count": 0,
        "ncs_access_count": 0,
        "prediction_construction_truth_leakage_count": 0,
        "old_frontloaded_checkpoint_loaded": False,
    }


def commit(runtime: Dict[str, Any], phase: str) -> Dict[str, Any]:
    payload = checkpoint_payload(runtime, phase)
    atomic_torch_save(LAST, payload)
    checkpoint_hash = sha256_file(LAST)
    probe = torch.load(LAST, map_location="cpu", weights_only=False)
    if probe.get("format") != FORMAT or probe.get("identity") != runtime["identity"]:
        raise RuntimeError("FAIL_P1_02N_ATOMIC_CHECKPOINT_RELOAD")
    if probe.get("next_pattern_family") != payload.get("next_pattern_family") or probe.get("next_sample_key") != payload.get("next_sample_key"):
        raise RuntimeError("FAIL_P1_02N_ATOMIC_CURSOR_RELOAD")
    manifest = {
        "path": str(LAST),
        "sha256": checkpoint_hash,
        "size_bytes": LAST.stat().st_size,
        "phase": phase,
        "written_at_utc": probe["written_at_utc"],
        "reload_verified_in_process": True,
        "microcycle_index_zero_based": int(runtime["microcycle"]),
        "intra_microcycle_position_zero_based": int(runtime["intra"]),
        "family_attempted": dict(runtime["family_attempted"]),
        "family_successful": dict(runtime["family_successful"]),
        "family_skipped_nonfinite": dict(runtime["family_skipped"]),
        "next_pattern_family": payload["next_pattern_family"],
        "next_sample_key": payload["next_sample_key"],
    }
    atomic_json(OUT / "last_checkpoint_manifest.json", manifest)
    runtime["last_checkpoint_time"] = time.time()
    return manifest


def progress(runtime: Mapping[str, Any], state: str, checkpoint: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    attempts = int(sum(runtime["family_attempted"].values()))
    elapsed = elapsed_seconds(runtime)
    rate = attempts / elapsed if elapsed > 0 else 0.0
    remaining = sum(TOTAL_ATTEMPTS.values()) - attempts
    payload = {
        "format": "P1_02N_INTERLEAVED_TRAINING_PROGRESS_V1",
        "run_uuid": runtime["run_uuid"],
        "updated_at_utc": utc_now(),
        "state": state,
        "microcycles_completed": int(runtime["microcycle"]),
        "intra_microcycle_position_zero_based": int(runtime["intra"]),
        "attempts": attempts,
        "total_attempts": sum(TOTAL_ATTEMPTS.values()),
        "family_attempted": dict(runtime["family_attempted"]),
        "family_successful": dict(runtime["family_successful"]),
        "family_skipped_nonfinite": dict(runtime["family_skipped"]),
        "family_amp_overflow": dict(runtime["family_overflow"]),
        "family_virtual_epochs_attempted": {name: value / 512.0 for name, value in runtime["family_attempted"].items()},
        "scheduler": runtime["scheduler"].state_dict(),
        "latest_loss": runtime.get("latest_loss"),
        "best_validation_candidate": runtime["best"],
        "elapsed_wall_seconds": elapsed,
        "attempts_per_second": rate,
        "estimated_remaining_seconds_at_observed_rate": remaining / rate if rate > 0 else None,
        "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
        "deadline_epoch_seconds": float(runtime["deadline"]),
        "last_checkpoint": checkpoint,
        "normalization_depth": 1,
        "v60_final_test_510_access_count": 0,
        "ncs_access_count": 0,
        "prediction_construction_truth_leakage_count": 0,
    }
    atomic_json(OUT / "training_progress.json", payload)
    runtime["last_progress_time"] = time.time()
    return payload


def write_summary_artifacts(runtime: Mapping[str, Any], state: str) -> None:
    family_rows = []
    for family in ("ULE", "S6", "C2"):
        count = int(runtime["family_loss_count"][family])
        family_rows.append({
            "family": family,
            "attempted": runtime["family_attempted"][family],
            "successful": runtime["family_successful"][family],
            "skipped_nonfinite": runtime["family_skipped"][family],
            "amp_overflow": runtime["family_overflow"][family],
            "attempted_virtual_epochs": runtime["family_attempted"][family] / 512.0,
            "mean_successful_training_loss": runtime["family_loss_sum"][family] / count if count else None,
        })
    atomic_csv(
        OUT / "family_update_statistics.csv",
        ["family", "attempted", "successful", "skipped_nonfinite", "amp_overflow", "attempted_virtual_epochs", "mean_successful_training_loss"],
        family_rows,
    )
    milestone_rows = []
    for row in runtime["validation_history"]:
        milestone_rows.append({
            "milestone": row["milestone"],
            "microcycles_completed": row["microcycles_completed"],
            "groups": row["groups"],
            "frame_rows": row["frame_rows"],
            "ULE_loss": row["family_losses"]["ULE"],
            "S6_loss": row["family_losses"]["S6"],
            "C2_loss": row["family_losses"]["C2"],
            "J": row["selection_score_J"],
            "elapsed_seconds": row["elapsed_seconds"],
        })
    atomic_csv(
        OUT / "milestone_validation_metrics.csv",
        ["milestone", "microcycles_completed", "groups", "frame_rows", "ULE_loss", "S6_loss", "C2_loss", "J", "elapsed_seconds"],
        milestone_rows,
    )
    memory = {
        "state": state,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
        "peak_allocated_gib": float(torch.cuda.max_memory_allocated()) / 1024 ** 3 if torch.cuda.is_available() else 0.0,
        "peak_reserved_gib": float(torch.cuda.max_memory_reserved()) / 1024 ** 3 if torch.cuda.is_available() else 0.0,
        "limit_allocated_gib": 10.0,
        "passed": (int(torch.cuda.max_memory_allocated()) < MEMORY_LIMIT_BYTES) if torch.cuda.is_available() else False,
    }
    atomic_json(OUT / "baseline_training_runtime_memory.json", memory)
    health = {
        "format": "P1_02N_TRAINING_HEALTH_REPORT_V1",
        "run_uuid": runtime["run_uuid"],
        "state": state,
        "updated_at_utc": utc_now(),
        "family_attempted": dict(runtime["family_attempted"]),
        "family_successful": dict(runtime["family_successful"]),
        "family_skipped_nonfinite": dict(runtime["family_skipped"]),
        "family_amp_overflow": dict(runtime["family_overflow"]),
        "consecutive_nonfinite": int(runtime["consecutive_nonfinite"]),
        "milestones_completed": [row["milestone"] for row in runtime["validation_history"]],
        "best": dict(runtime["best"]),
        "memory": memory,
        "old_frontloaded_checkpoint_loaded": False,
        "v60_final_test_510_access_count": 0,
        "ncs_access_count": 0,
        "prediction_construction_truth_leakage_count": 0,
    }
    atomic_json(OUT / "training_health_report.json", health)


def validate(runtime: Dict[str, Any], val_rows: List[Mapping[str, str]], milestone: str) -> Dict[str, Any]:
    started = time.time()
    grouped: Dict[int, List[Mapping[str, str]]] = {}
    for row in val_rows:
        grouped.setdefault(int(row["split_group"]), []).append(row)
    if len(grouped) != 510 or sum(len(values) for values in grouped.values()) != 1530:
        raise RuntimeError("FAIL_P1_02N_VALIDATION_SCOPE")
    sums = {"ULE": 0.0, "S6": 0.0, "C2": 0.0}
    count = 0
    saved_rng = capture_rng()
    runtime["model"].eval()
    try:
        # no_grad is required by the versioned adapter tensors; targets are
        # built only for loss evaluation and never enter model.forward.
        with torch.no_grad():
            for group_id in sorted(grouped):
                rows = sorted(grouped[group_id], key=lambda item: int(item["frame_local_idx"]))
                samples_cpu = [runtime["bridge"].get(row) for row in rows]
                c2_targets = build_validation_group_targets(samples_cpu, device="cpu")
                for sample_cpu, target_cpu in zip(samples_cpu, c2_targets):
                    sample = sample_cpu.to(runtime["device"])
                    target = {name: value.to(runtime["device"]) for name, value in target_cpu.items()}
                    with autocast_context(runtime["device"], True):
                        output = runtime["model"](sample.graph)
                        for family in ("ULE", "S6", "C2"):
                            value = family_loss(family, output, sample, target, runtime["losses"])
                            sums[family] += float(value.detach())
                    count += 1
                    del sample, target, output
                del samples_cpu, c2_targets
    finally:
        runtime["model"].train()
        restore_rng(saved_rng)
    means = {name: value / count for name, value in sums.items()}
    return {
        "milestone": milestone,
        "microcycles_completed": int(runtime["microcycle"]),
        "groups": len(grouped),
        "frame_rows": count,
        "family_losses": means,
        "null_loss_constants": {"ULE": 1.0, "S6": 1.0, "C2": 1.0},
        "selection_score_J": sum(means.values()) / 3.0,
        "elapsed_seconds": time.time() - started,
        "created_at_utc": utc_now(),
        "prediction_construction_truth_leakage_count": 0,
    }


def acquire_lock(run_uuid: str) -> None:
    path = OUT / "training_process_lock.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("state") == "RUNNING":
            pid = int(existing.get("pid", -1))
            try:
                os.kill(pid, 0)
                raise RuntimeError("FAIL_P1_02N_DUPLICATE_PROCESS_PID_%d" % pid)
            except OSError:
                pass
    atomic_json(path, {"state": "RUNNING", "pid": os.getpid(), "run_uuid": run_uuid, "acquired_at_utc": utc_now()})


def release_lock(run_uuid: str, state: str) -> None:
    atomic_json(OUT / "training_process_lock.json", {
        "state": state, "pid": os.getpid(), "run_uuid": run_uuid, "released_at_utc": utc_now()
    })


def build_runtime(deadline: float, identity_value: Mapping[str, Any], verify_only: bool = False) -> Tuple[Dict[str, Any], List[Any], List[Any]]:
    device = torch.device("cpu" if verify_only else "cuda:0")
    set_seed(SEED)
    model = build_model(device, checkpointing=True).train()
    if int(sum(parameter.numel() for parameter in model.parameters())) != 2304695:
        raise RuntimeError("FAIL_P1_02N_PARAMETER_COUNT")
    optimizer = build_optimizer(model)
    scheduler = FrozenDualCosineScheduler(optimizer)
    # Keep the registered CUDA GradScaler container even for the CPU-only
    # fresh-process structural reload.  This permits exact state restoration
    # without executing a learned CPU forward.
    scaler = build_grad_scaler(True)
    physical, bridge, target_cache = build_data_runtime()
    losses = None if verify_only else build_losses(physical, target_cache, device)
    train_rows, val_rows = load_rows()
    requests = FrozenFamilyRequests(train_rows, target_cache, None if verify_only else OUT / "sampler_audits")
    runtime: Dict[str, Any] = {
        "run_uuid": str(uuid.uuid4()),
        "device": device,
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scaler": scaler,
        "physical": physical,
        "bridge": bridge,
        "target_cache": target_cache,
        "losses": losses,
        "requests": requests,
        "identity": dict(identity_value),
        "deadline": deadline,
        "microcycle": 0,
        "intra": 0,
        "family_attempted": {"ULE": 0, "S6": 0, "C2": 0},
        "family_successful": {"ULE": 0, "S6": 0, "C2": 0},
        "family_skipped": {"ULE": 0, "S6": 0, "C2": 0},
        "family_overflow": {"ULE": 0, "S6": 0, "C2": 0},
        "family_loss_sum": {"ULE": 0.0, "S6": 0.0, "C2": 0.0},
        "family_loss_count": {"ULE": 0, "S6": 0, "C2": 0},
        "consecutive_nonfinite": 0,
        "history": [],
        "validation_history": [],
        "best": {"milestone": None, "selection_score_J": None, "best_path": None, "best_sha256": None},
        "prior_elapsed_seconds": 0.0,
        "session_started": time.time(),
        "last_checkpoint_time": time.time(),
        "last_progress_time": time.time(),
    }
    return runtime, train_rows, val_rows


def load_checkpoint_into_runtime(runtime: Dict[str, Any], checkpoint_path: Path) -> Mapping[str, Any]:
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if state.get("format") != FORMAT or state.get("identity") != runtime["identity"]:
        raise RuntimeError("FAIL_P1_02N_RESUME_IDENTITY_DRIFT")
    runtime["model"].load_state_dict(state["model"])
    runtime["optimizer"].load_state_dict(state["optimizer"])
    runtime["scheduler"].load_state_dict(state["scheduler"])
    runtime["scaler"].load_state_dict(state["grad_scaler"])
    runtime.update({
        "run_uuid": state["run_uuid"],
        "microcycle": int(state["microcycle_index_zero_based"]),
        "intra": int(state["intra_microcycle_position_zero_based"]),
        "family_attempted": dict(state["family_attempted"]),
        "family_successful": dict(state["family_successful"]),
        "family_skipped": dict(state["family_skipped_nonfinite"]),
        "family_overflow": dict(state["family_amp_overflow"]),
        "family_loss_sum": dict(state["family_loss_sum"]),
        "family_loss_count": dict(state["family_loss_count"]),
        "consecutive_nonfinite": int(state["consecutive_nonfinite"]),
        "history": list(state.get("history", [])),
        "validation_history": list(state.get("validation_history", [])),
        "best": dict(state.get("best", runtime["best"])),
        "prior_elapsed_seconds": float(state.get("elapsed_wall_seconds", 0.0)),
        "session_started": time.time(),
    })
    restore_rng(state["rng_states"])
    expected = next_request_identity(runtime)
    if state.get("next_pattern_family") != expected["family"] or state.get("next_sample_key") != expected["sample_key"]:
        raise RuntimeError("FAIL_P1_02N_RESUME_NEXT_SAMPLE_DRIFT")
    if rng_probe_preserving() != state.get("rng_probe_after_resume"):
        raise RuntimeError("FAIL_P1_02N_RESUME_RNG_DRIFT")
    if module_digest(runtime["model"]) != state.get("model_digest"):
        raise RuntimeError("FAIL_P1_02N_RESUME_MODEL_DIGEST")
    if int(sum(runtime["family_attempted"].values())) != int(state["global_attempts"]):
        raise RuntimeError("FAIL_P1_02N_RESUME_ATTEMPT_COUNT")
    return state


def verify_checkpoint_fresh(checkpoint: Path, destination: Path) -> int:
    identity_value = verify_frozen_identity()
    runtime, _, _ = build_runtime(time.time(), identity_value, verify_only=True)
    state = load_checkpoint_into_runtime(runtime, checkpoint)
    report = {
        "format": "P1_02N_FRESH_PROCESS_CHECKPOINT_VERIFICATION_V1",
        "verified_at_utc": utc_now(),
        "pid": os.getpid(),
        "checkpoint": file_identity(checkpoint),
        "run_uuid": state["run_uuid"],
        "model_digest_match": module_digest(runtime["model"]) == state["model_digest"],
        "optimizer_reload": True,
        "scheduler_reload": True,
        "grad_scaler_reload": True,
        "rng_probe_match": rng_probe_preserving() == state["rng_probe_after_resume"],
        "next_request_match": next_request_identity(runtime) == {
            "family": state["next_pattern_family"], "sample_key": state["next_sample_key"]
        },
        "old_frontloaded_checkpoint_loaded": False,
        "v60_final_test_510_access_count": 0,
        "ncs_access_count": 0,
    }
    report["passed"] = all(report[key] for key in (
        "model_digest_match", "optimizer_reload", "scheduler_reload", "grad_scaler_reload",
        "rng_probe_match", "next_request_match",
    ))
    atomic_json(destination, report)
    return 0 if report["passed"] else 2


def run_fresh_checkpoint_verification(checkpoint: Path) -> Dict[str, Any]:
    destination = OUT / "fresh_process_checkpoint_verification.json"
    command = [sys.executable, "-B", str(THIS_SOURCE), "--verify_checkpoint_only", str(checkpoint),
               "--verification_output", str(destination)]
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, timeout=600)
    atomic_json(OUT / "fresh_process_checkpoint_verification_process.json", {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "completed_at_utc": utc_now(),
    })
    if completed.returncode != 0 or not destination.is_file():
        raise RuntimeError("FAIL_P1_02N_FRESH_CHECKPOINT_RELOAD")
    report = json.loads(destination.read_text(encoding="utf-8"))
    if not report.get("passed"):
        raise RuntimeError("FAIL_P1_02N_FRESH_CHECKPOINT_VERIFY_REPORT")
    return report


def pause(runtime: Dict[str, Any], reason: str) -> int:
    checkpoint = commit(runtime, reason)
    progress_payload = progress(runtime, reason, checkpoint)
    write_summary_artifacts(runtime, reason)
    fresh = run_fresh_checkpoint_verification(LAST)
    gate = {
        "gate": "PAUSED_P1_INTERLEAVED_BASELINE_WITH_VALID_CHECKPOINT",
        "not_a_failure": True,
        "resume_required": True,
        "reason": reason,
        "run_uuid": runtime["run_uuid"],
        "created_at_utc": utc_now(),
        "checkpoint": checkpoint,
        "fresh_process_reload": fresh,
        "progress": progress_payload,
        "old_frontloaded_checkpoint_loaded": False,
        "v60_final_test_510_access_count": 0,
        "ncs_access_count": 0,
        "prediction_construction_truth_leakage_count": 0,
    }
    atomic_json(OUT / "PAUSED_P1_INTERLEAVED_BASELINE_WITH_VALID_CHECKPOINT.gate", gate)
    release_lock(runtime["run_uuid"], reason)
    output_manifest()
    print(json.dumps(gate, indent=2, default=str), flush=True)
    return 0


def perform_pending_milestone(runtime: Dict[str, Any], val_rows: List[Mapping[str, str]]) -> None:
    milestone = MILESTONES.get(int(runtime["microcycle"]))
    completed = {row["milestone"] for row in runtime["validation_history"]}
    if milestone is None or milestone in completed:
        return
    validation = validate(runtime, val_rows, milestone)
    runtime["validation_history"].append(validation)
    current = runtime["best"].get("selection_score_J")
    if current is None or float(validation["selection_score_J"]) < float(current):
        runtime["best"] = {
            "milestone": milestone,
            "microcycles_completed": int(runtime["microcycle"]),
            "selection_score_J": float(validation["selection_score_J"]),
            "best_path": str(BEST),
            "best_sha256": None,
        }
        checkpoint = commit(runtime, "MILESTONE_%s_VALIDATION_SELECTED" % milestone)
        atomic_copy(LAST, BEST)
        runtime["best"]["best_sha256"] = sha256_file(BEST)
        runtime["best"]["source_checkpoint_sha256"] = checkpoint["sha256"]
    checkpoint = commit(runtime, "MILESTONE_%s_VALIDATION_COMPLETE" % milestone)
    progress(runtime, "RUNNING", checkpoint)
    write_summary_artifacts(runtime, "RUNNING")


def finalize_complete(runtime: Dict[str, Any]) -> int:
    if len(runtime["validation_history"]) != 5 or runtime["best"].get("best_sha256") is None:
        raise RuntimeError("FAIL_P1_02N_MILESTONE_SELECTION_INCOMPLETE")
    checkpoint = commit(runtime, "TRAINING_COMPLETE")
    fresh = run_fresh_checkpoint_verification(BEST)
    best_identity = {
        "model_name": MODEL_NAME,
        "selected_by": "minimum frozen J over M1-M5; earliest milestone tie-break",
        "best": runtime["best"],
        "checkpoint": file_identity(BEST),
        "fresh_process_reload": fresh,
    }
    atomic_json(OUT / "best_checkpoint_identity.json", best_identity)
    write_summary_artifacts(runtime, "COMPLETE")
    run_report = {
        "format": "P1_02N_FORMAL_TRAINING_COMPLETE_V1",
        "run_uuid": runtime["run_uuid"],
        "completed_at_utc": utc_now(),
        "model_name": MODEL_NAME,
        "microcycles": int(runtime["microcycle"]),
        "family_attempted": runtime["family_attempted"],
        "family_successful": runtime["family_successful"],
        "family_skipped_nonfinite": runtime["family_skipped"],
        "best": runtime["best"],
        "last_checkpoint": checkpoint,
        "old_frontloaded_checkpoint_loaded": False,
        "v60_final_test_510_access_count": 0,
        "ncs_access_count": 0,
        "prediction_construction_truth_leakage_count": 0,
    }
    atomic_json(OUT / "formal_training_run_manifest.json", runtime["formal_run_manifest"])
    atomic_json(OUT / "p1_02n_training_complete_report.json", run_report)
    atomic_json(OUT / "PASS_P1_02N_INTERLEAVED_BASELINE_TRAINING_COMPLETE.gate", run_report)
    release_lock(runtime["run_uuid"], "COMPLETE")
    output_manifest()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deadline_epoch_seconds", type=float)
    parser.add_argument("--verify_checkpoint_only", type=Path)
    parser.add_argument("--verification_output", type=Path)
    args = parser.parse_args()

    if args.verify_checkpoint_only is not None:
        if args.verification_output is None:
            raise ValueError("--verification_output is required")
        return verify_checkpoint_fresh(args.verify_checkpoint_only, args.verification_output)
    if args.deadline_epoch_seconds is None:
        raise ValueError("--deadline_epoch_seconds is required")
    if not torch.cuda.is_available():
        raise RuntimeError("FAIL_P1_02N_CUDA_UNAVAILABLE")

    identity_value = verify_frozen_identity()
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "parent_identity_verification.json", identity_value)
    runtime, train_rows, val_rows = build_runtime(args.deadline_epoch_seconds, identity_value)
    resumed = LAST.is_file()
    if resumed:
        load_checkpoint_into_runtime(runtime, LAST)
    acquire_lock(runtime["run_uuid"])

    formal_manifest_path = OUT / "formal_training_run_manifest.json"
    if formal_manifest_path.exists():
        formal_manifest = json.loads(formal_manifest_path.read_text(encoding="utf-8"))
        if formal_manifest.get("run_uuid") != runtime["run_uuid"]:
            raise RuntimeError("FAIL_P1_02N_FORMAL_RUN_UUID_DRIFT")
    else:
        if resumed:
            raise RuntimeError("FAIL_P1_02N_MISSING_FORMAL_RUN_MANIFEST")
        formal_manifest = {
            "format": "P1_02N_FORMAL_TRAINING_RUN_MANIFEST_V1",
            "run_uuid": runtime["run_uuid"],
            "started_at_utc": utc_now(),
            "model_name": MODEL_NAME,
            "seed": SEED,
            "pid_initial": os.getpid(),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "parameter_count": 2304695,
            "microcycle": list(PATTERN),
            "total_microcycles": TOTAL_MICROCYCLES,
            "total_attempts": TOTAL_ATTEMPTS,
            "identity": identity_value,
            "old_frontloaded_checkpoint_loaded": False,
            "v60_final_test_510_access_count": 0,
            "ncs_access_count": 0,
            "prediction_construction_truth_leakage_count": 0,
        }
        atomic_json(formal_manifest_path, formal_manifest, overwrite=False)
    runtime["formal_run_manifest"] = formal_manifest

    session_id = str(uuid.uuid4())
    atomic_json(OUT / ("training_session_%s.json" % session_id), {
        "session_uuid": session_id,
        "formal_run_uuid": runtime["run_uuid"],
        "started_at_utc": utc_now(),
        "pid": os.getpid(),
        "resumed": resumed,
        "deadline_epoch_seconds": runtime["deadline"],
        "checkpoint_at_start": file_identity(LAST) if resumed else None,
    }, overwrite=False)

    lookup = row_lookup(train_rows)
    torch.cuda.reset_peak_memory_stats()
    progress(runtime, "RUNNING")
    runtime["model"].train()

    while True:
        if time.time() >= runtime["deadline"]:
            return pause(runtime, "PAUSED_BY_SESSION_DEADLINE")
        perform_pending_milestone(runtime, val_rows)
        if runtime["microcycle"] >= TOTAL_MICROCYCLES:
            return finalize_complete(runtime)

        family = PATTERN[int(runtime["intra"])]
        attempted_index = int(runtime["family_attempted"][family])
        request = runtime["requests"].get(family, attempted_index)
        if family == "C2":
            group_id = int(request.source_group_id)
            frame_idx = int(request.frame_local_idx)
            row = lookup[(group_id, frame_idx)]
        else:
            row = dict(request)
            group_id = int(row.get("source_group_id", row.get("split_group")))
            frame_idx = int(row["frame_local_idx"])

        sample_cpu = runtime["bridge"].get(row)
        c2_target = None
        if family == "C2":
            target_cpu = runtime["target_cache"].get(group_id, frame_idx, graph=sample_cpu.graph, device="cpu")
            c2_target = {name: value.to(runtime["device"]) for name, value in target_cpu.items()}
        sample = sample_cpu.to(runtime["device"])
        optimizer = runtime["optimizer"]
        scaler = runtime["scaler"]
        optimizer.zero_grad(set_to_none=True)
        successful = False
        overflow = False
        loss_value = None
        try:
            with autocast_context(runtime["device"], True):
                output = runtime["model"](sample.graph)
                loss = family_loss(family, output, sample, c2_target, runtime["losses"])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite family loss")
            old_scale = float(scaler.get_scale())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gradients_finite = all(
                parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                for parameter in runtime["model"].parameters()
            )
            if not gradients_finite:
                raise FloatingPointError("nonfinite gradient")
            torch.nn.utils.clip_grad_norm_(runtime["model"].parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            overflow = float(scaler.get_scale()) < old_scale
            if not overflow:
                successful = True
                loss_value = float(loss.detach())
        except FloatingPointError as exc:
            optimizer.zero_grad(set_to_none=True)
            runtime["latest_loss"] = {"family": family, "nonfinite": str(exc), "group": group_id, "frame": frame_idx}
            try:
                scaler.update(new_scale=max(float(scaler.get_scale()) / 2.0, 1.0))
            except TypeError:
                scaler.update(max(float(scaler.get_scale()) / 2.0, 1.0))

        # The frozen cursor advances on every attempted request, including a
        # transparent non-finite skip.  This is the no-replay boundary.
        runtime["family_attempted"][family] += 1
        if successful:
            runtime["family_successful"][family] += 1
            runtime["family_loss_sum"][family] += float(loss_value)
            runtime["family_loss_count"][family] += 1
            runtime["consecutive_nonfinite"] = 0
            runtime["latest_loss"] = {"family": family, "value": float(loss_value), "group": group_id, "frame": frame_idx}
        else:
            runtime["family_skipped"][family] += 1
            runtime["consecutive_nonfinite"] += 1
            if overflow:
                runtime["family_overflow"][family] += 1
                runtime["latest_loss"] = {"family": family, "amp_overflow": True, "group": group_id, "frame": frame_idx}

        runtime["intra"] += 1
        if runtime["intra"] == len(PATTERN):
            runtime["intra"] = 0
            runtime["microcycle"] += 1
        runtime["scheduler"].sync(runtime["family_attempted"])

        family_epoch_boundary = runtime["family_attempted"][family] % 512 == 0
        if family_epoch_boundary:
            runtime["history"].append({
                "family": family,
                "virtual_epoch_completed": runtime["family_attempted"][family] // 512,
                "attempted": runtime["family_attempted"][family],
                "successful": runtime["family_successful"][family],
                "skipped_nonfinite": runtime["family_skipped"][family],
                "created_at_utc": utc_now(),
                "scheduler": runtime["scheduler"].state_dict(),
            })
            checkpoint = commit(runtime, "FAMILY_%s_VIRTUAL_EPOCH_COMMITTED" % family)
            progress(runtime, "RUNNING", checkpoint)

        if runtime["consecutive_nonfinite"] >= 5:
            checkpoint = commit(runtime, "FAILED_CONSECUTIVE_NONFINITE")
            progress(runtime, "FAIL_CONSECUTIVE_NONFINITE", checkpoint)
            write_summary_artifacts(runtime, "FAIL_CONSECUTIVE_NONFINITE")
            atomic_json(OUT / "FAIL_P1_02N_INTERLEAVED_BASELINE_TRAINING.gate", {
                "gate": "FAIL_P1_02N_INTERLEAVED_BASELINE_TRAINING",
                "reason": "five_consecutive_nonfinite_attempts",
                "run_uuid": runtime["run_uuid"],
                "checkpoint": checkpoint,
                "created_at_utc": utc_now(),
            })
            release_lock(runtime["run_uuid"], "FAIL_CONSECUTIVE_NONFINITE")
            output_manifest()
            return 2

        if torch.cuda.max_memory_allocated() >= MEMORY_LIMIT_BYTES:
            checkpoint = commit(runtime, "FAILED_MEMORY_CONTRACT")
            progress(runtime, "FAIL_MEMORY_CONTRACT", checkpoint)
            raise RuntimeError("FAIL_P1_02N_PEAK_ALLOCATED_GE_10_GIB")

        now = time.time()
        if now - runtime["last_checkpoint_time"] >= 15 * 60:
            checkpoint = commit(runtime, "TRAINING_IN_PROGRESS")
            progress(runtime, "RUNNING", checkpoint)
        elif now - runtime["last_progress_time"] >= 5 * 60:
            value = progress(runtime, "RUNNING")
            print(json.dumps({
                "microcycles_completed": value["microcycles_completed"],
                "intra": value["intra_microcycle_position_zero_based"],
                "attempts": value["attempts"],
                "family_attempted": value["family_attempted"],
                "family_skipped_nonfinite": value["family_skipped_nonfinite"],
                "latest_loss": value["latest_loss"],
                "peak_gpu_allocated_bytes": value["peak_gpu_allocated_bytes"],
            }), flush=True)

        del sample, sample_cpu
        if c2_target is not None:
            del c2_target
        if "output" in locals():
            del output
        if "loss" in locals():
            del loss


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BaseException as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(OUT / "training_incident.json", {
            "created_at_utc": utc_now(),
            "type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "v60_final_test_510_access_count": 0,
            "ncs_access_count": 0,
            "prediction_construction_truth_leakage_count": 0,
        })
        raise
