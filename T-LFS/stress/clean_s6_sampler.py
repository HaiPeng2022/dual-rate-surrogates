"""Frozen-protocol sampler for CLEAN_EXACT_S6_V1."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import pandas as pd


BRANCH_NAME = "CLEAN_EXACT_S6_V1"
PROTOCOL_ID = "V60_CLEAN_EXACT_S6_TRAINING_PROTOCOL_V1"
FROZEN_SEED = 20260727
FROZEN_HIDDEN_DIM = 136
FROZEN_PROCESSOR_BLOCKS = 3
FROZEN_MAT_EMBEDDING_DIM = 8
FROZEN_NODE_TYPE_EMBEDDING_DIM = 4
FROZEN_PARAMETER_COUNT = 918854
HISTORICAL_BRANCH_PARAMETER_COUNT = 924697
HISTORICAL_CAPACITY_RELATIVE_GAP = 0.006319


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


@dataclass(frozen=True)
class CleanS6TrainingProtocol:
    plan_id: str
    plan_sha256: str
    seed: int
    hidden_dim: int
    processor_blocks: int
    mat_embedding_dim: int
    node_type_embedding_dim: int
    parameter_count_expected: int
    historical_branch_parameter_count: int
    historical_capacity_relative_gap: float
    graphs_per_epoch: int
    base_fraction: float
    last100_fraction: float
    frame0_fraction: float
    frame1_fraction: float
    frame2_fraction: float
    max_epochs: int
    minimum_epochs: int
    full_validation_every_epochs: int
    early_stopping_patience_full_validations: int
    early_stopping_min_delta: float
    optimizer: str
    learning_rate: float
    weight_decay: float
    scheduler: str
    amp: bool
    gradient_clip: float
    batch_size: int
    sample_cache_size: int
    random_initialization: bool
    seed_field_present_in_plan: bool

    def to_dict(self) -> Dict[str, Any]:
        return {"protocol_id": PROTOCOL_ID, **asdict(self)}


def _same_float(observed: Any, expected: float) -> bool:
    return abs(float(observed) - float(expected)) <= 1.0e-12


def _require(label: str, condition: bool, observed: Any = None) -> None:
    if not condition:
        raise RuntimeError(
            f"FAIL_CLEAN_S6_PROTOCOL_DRIFT_{label}: observed={observed!r}"
        )


def load_frozen_s6_protocol(plan_path: str | Path) -> CleanS6TrainingProtocol:
    path = Path(plan_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    plan = json.loads(path.read_text(encoding="utf-8"))
    branches = [
        branch
        for branch in plan.get("branch_sequence", [])
        if branch.get("branch") == BRANCH_NAME
    ]
    _require("BRANCH_COUNT", len(branches) == 1, len(branches))
    branch = branches[0]
    sampling = branch.get("train_sampling", {})
    architecture = branch.get("architecture", {})
    seed_present = "seed" in branch or "seed" in plan
    seed = branch.get("seed", plan.get("seed", FROZEN_SEED))
    expected = {
        "max_epochs": 80,
        "graphs_per_epoch": 512,
        "full_validation_every_epochs": 5,
        "formal_validation_scope": (
            "all_1530_original_validation_rows_natural_distribution"
        ),
        "formal_selection_metric": (
            "graph_balanced_equal_component_S6_loss"
        ),
        "formal_selection_direction": "minimize",
        "minimum_epochs": 30,
        "early_stopping_patience_full_validations": 6,
        "early_stopping_min_delta": 0.0,
        "optimizer": "AdamW",
        "learning_rate": 1.0e-4,
        "weight_decay": 1.0e-6,
        "scheduler": "cosine",
        "amp": True,
        "gradient_clip": 1.0,
        "sample_cache_size": 0,
        "initialization": "random",
    }
    for key, value in expected.items():
        observed = branch.get(key)
        if isinstance(value, float):
            _require(key.upper(), _same_float(observed, value), observed)
        else:
            _require(key.upper(), observed == value, observed)
    expected_architecture = {
        "node_continuous_dim": 9,
        "hidden_dim": FROZEN_HIDDEN_DIM,
        "physical_edge_blocks": FROZEN_PROCESSOR_BLOCKS,
        "mat_category_embedding_dim": FROZEN_MAT_EMBEDDING_DIM,
        "node_type_embedding_dim": FROZEN_NODE_TYPE_EMBEDDING_DIM,
        "parameter_count_expected": FROZEN_PARAMETER_COUNT,
        "historical_branch_parameter_count": HISTORICAL_BRANCH_PARAMETER_COUNT,
        "historical_capacity_relative_gap": HISTORICAL_CAPACITY_RELATIVE_GAP,
    }
    for key, value in expected_architecture.items():
        observed = architecture.get(key)
        if isinstance(value, float):
            _require(
                f"ARCHITECTURE_{key.upper()}",
                _same_float(observed, value),
                observed,
            )
        else:
            _require(
                f"ARCHITECTURE_{key.upper()}",
                observed == value,
                observed,
            )
    expected_sampling = {
        "base_fraction": 0.65,
        "last100_fraction": 0.35,
        "frame0_fraction": 0.15,
        "frame1_fraction": 0.30,
        "frame2_fraction": 0.55,
        "source_group_repeat_limited": True,
    }
    for key, value in expected_sampling.items():
        observed = sampling.get(key)
        if isinstance(value, float):
            _require(key.upper(), _same_float(observed, value), observed)
        else:
            _require(key.upper(), observed == value, observed)
    _require("SEED", int(seed) == FROZEN_SEED, seed)
    _require(
        "OUTPUTS",
        branch.get("outputs")
        == ["S11", "S22", "S33", "S12", "S13", "S23"],
        branch.get("outputs"),
    )
    forbidden = set(branch.get("forbidden_outputs", []))
    _require(
        "FORBIDDEN_OUTPUTS",
        {"U", "LE", "free_Mises", "SDV"}.issubset(forbidden),
        sorted(forbidden),
    )
    _require(
        "MISES_POLICY",
        branch.get("mises") == "analytically derived from predicted S6 only",
        branch.get("mises"),
    )
    data = plan.get("data", {})
    _require("ORIGINAL_ONLY", data.get("original_only") is True, data)
    _require("AUGMENTATION", int(data.get("augmentation", -1)) == 0, data)
    _require(
        "LOCKED_TEST",
        data.get("old_locked_test_allowed") is False
        and int(data.get("old_locked_test_access_count_required", -1)) == 0,
        data,
    )
    return CleanS6TrainingProtocol(
        plan_id=str(plan["plan_id"]),
        plan_sha256=sha256_file(path),
        seed=FROZEN_SEED,
        hidden_dim=FROZEN_HIDDEN_DIM,
        processor_blocks=FROZEN_PROCESSOR_BLOCKS,
        mat_embedding_dim=FROZEN_MAT_EMBEDDING_DIM,
        node_type_embedding_dim=FROZEN_NODE_TYPE_EMBEDDING_DIM,
        parameter_count_expected=FROZEN_PARAMETER_COUNT,
        historical_branch_parameter_count=HISTORICAL_BRANCH_PARAMETER_COUNT,
        historical_capacity_relative_gap=HISTORICAL_CAPACITY_RELATIVE_GAP,
        graphs_per_epoch=512,
        base_fraction=0.65,
        last100_fraction=0.35,
        frame0_fraction=0.15,
        frame1_fraction=0.30,
        frame2_fraction=0.55,
        max_epochs=80,
        minimum_epochs=30,
        full_validation_every_epochs=5,
        early_stopping_patience_full_validations=6,
        early_stopping_min_delta=0.0,
        optimizer="AdamW",
        learning_rate=1.0e-4,
        weight_decay=1.0e-6,
        scheduler="cosine",
        amp=True,
        gradient_clip=1.0,
        batch_size=1,
        sample_cache_size=0,
        random_initialization=True,
        seed_field_present_in_plan=seed_present,
    )


def _bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def validate_development_manifest(
    frame: pd.DataFrame,
    *,
    strict_formal_counts: bool,
) -> pd.DataFrame:
    required = {
        "absolute_path",
        "split",
        "split_group",
        "source_sample_id",
        "frame_local_idx",
        "data_source",
        "is_augmented",
        "include_in_training",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"clean development manifest missing {missing}")
    result = frame.copy()
    result["split"] = result["split"].astype(str).str.strip().str.lower()
    if not set(result["split"]).issubset({"train", "val"}):
        raise PermissionError("ACCESS_DENIED_NONDEVELOPMENT_SPLIT")
    if not result["data_source"].astype(str).str.lower().eq("original").all():
        raise ValueError("clean S6 training requires original-only rows")
    if not pd.to_numeric(result["is_augmented"], errors="raise").eq(0).all():
        raise ValueError("clean S6 training forbids augmentation")
    if not _bool_series(result["include_in_training"]).all():
        raise ValueError("manifest contains excluded rows")
    for name in ("split_group", "source_sample_id", "frame_local_idx"):
        result[name] = pd.to_numeric(result[name], errors="raise").astype(int)
    if not set(result["frame_local_idx"]).issubset({0, 1, 2}):
        raise ValueError("frame_local_idx must be 0/1/2")
    for (_, group), rows in result.groupby(["split", "split_group"]):
        if sorted(rows["frame_local_idx"].tolist()) != [0, 1, 2]:
            raise ValueError(f"group {group} does not contain exactly three frames")
    train_groups = set(result.loc[result["split"].eq("train"), "split_group"])
    val_groups = set(result.loc[result["split"].eq("val"), "split_group"])
    if train_groups & val_groups:
        raise ValueError("train/validation group leakage")
    if strict_formal_counts:
        observed = {
            "train_rows": int(result["split"].eq("train").sum()),
            "val_rows": int(result["split"].eq("val").sum()),
            "train_groups": len(train_groups),
            "val_groups": len(val_groups),
        }
        expected = {
            "train_rows": 12240,
            "val_rows": 1530,
            "train_groups": 4080,
            "val_groups": 510,
        }
        if observed != expected:
            raise ValueError(f"formal manifest counts {observed} != {expected}")
    return result


def _quota(total: int, fractions: Mapping[Any, float]) -> Dict[Any, int]:
    raw = {key: total * float(value) for key, value in fractions.items()}
    result = {key: int(np.floor(value)) for key, value in raw.items()}
    remaining = total - sum(result.values())
    order = sorted(
        fractions,
        # Round the fractional remainder before deterministic key tie-breaking
        # so binary 0.30/0.55 representation cannot change the frozen quota.
        key=lambda key: (-round(raw[key] - result[key], 12), str(key)),
    )
    for key in order[:remaining]:
        result[key] += 1
    return result


class CleanS6EpochSampler:
    """Deterministic family/frame-balanced sampled epochs."""

    def __init__(
        self,
        train_rows: pd.DataFrame,
        protocol: CleanS6TrainingProtocol,
    ) -> None:
        rows = train_rows.copy()
        if not rows["split"].astype(str).str.lower().eq("train").all():
            raise ValueError("CleanS6EpochSampler accepts train rows only")
        rows["split_group"] = pd.to_numeric(
            rows["split_group"], errors="raise"
        ).astype(int)
        rows["source_sample_id"] = pd.to_numeric(
            rows["source_sample_id"], errors="raise"
        ).astype(int)
        rows["frame_local_idx"] = pd.to_numeric(
            rows["frame_local_idx"], errors="raise"
        ).astype(int)
        rows["_graph_family"] = np.where(
            rows["source_sample_id"] < 5000, "base", "last100"
        )
        for group, group_rows in rows.groupby("split_group"):
            if sorted(group_rows["frame_local_idx"].tolist()) != [0, 1, 2]:
                raise ValueError(f"train group {group} lacks three frames")
            if group_rows["_graph_family"].nunique() != 1:
                raise ValueError(f"train group {group} changes graph family")
        if set(rows["_graph_family"]) != {"base", "last100"}:
            raise ValueError("both base and last100 train families are required")
        self.rows = rows
        self.protocol = protocol
        self.lookup = {
            (int(row.split_group), int(row.frame_local_idx)): index
            for index, row in rows.iterrows()
        }
        self.groups = {
            family: np.asarray(
                sorted(
                    rows.loc[rows["_graph_family"].eq(family), "split_group"].unique()
                ),
                dtype=np.int64,
            )
            for family in ("base", "last100")
        }

    @staticmethod
    def _limited_group_sequence(
        groups: np.ndarray,
        count: int,
        rng: np.random.Generator,
    ) -> list[int]:
        selected: list[int] = []
        while len(selected) < count:
            cycle = rng.permutation(groups)
            take = min(len(cycle), count - len(selected))
            selected.extend(int(value) for value in cycle[:take])
        return selected

    def sample_epoch(
        self, epoch: int
    ) -> tuple[pd.DataFrame, Mapping[str, Any]]:
        if int(epoch) <= 0:
            raise ValueError("epoch must be positive")
        rng = np.random.default_rng(
            self.protocol.seed + int(epoch) * 1_000_003
        )
        family_quota = _quota(
            self.protocol.graphs_per_epoch,
            {
                "base": self.protocol.base_fraction,
                "last100": self.protocol.last100_fraction,
            },
        )
        frame_quota = _quota(
            self.protocol.graphs_per_epoch,
            {
                0: self.protocol.frame0_fraction,
                1: self.protocol.frame1_fraction,
                2: self.protocol.frame2_fraction,
            },
        )
        families = np.asarray(
            [
                family
                for family, count in family_quota.items()
                for _ in range(count)
            ],
            dtype=object,
        )
        frames = np.asarray(
            [
                frame
                for frame, count in frame_quota.items()
                for _ in range(count)
            ],
            dtype=np.int64,
        )
        rng.shuffle(families)
        rng.shuffle(frames)
        group_sequences = {
            family: iter(
                self._limited_group_sequence(
                    self.groups[family], family_quota[family], rng
                )
            )
            for family in ("base", "last100")
        }
        indices = []
        selected_groups = []
        for family, frame in zip(families.tolist(), frames.tolist()):
            group = next(group_sequences[family])
            key = (group, int(frame))
            if key not in self.lookup:
                raise KeyError(f"missing train row for group/frame {key}")
            indices.append(self.lookup[key])
            selected_groups.append(group)
        sampled = self.rows.loc[indices].copy().reset_index(drop=True)
        sampled["_sample_epoch_position"] = np.arange(len(sampled))
        repeat_counts = pd.Series(selected_groups).value_counts()
        audit = {
            "protocol_id": PROTOCOL_ID,
            "epoch": int(epoch),
            "seed": int(self.protocol.seed + int(epoch) * 1_000_003),
            "row_count": int(len(sampled)),
            "family_counts": {
                key: int(value)
                for key, value in sampled["_graph_family"].value_counts().items()
            },
            "frame_counts": {
                str(int(key)): int(value)
                for key, value in sampled["frame_local_idx"].value_counts().items()
            },
            "unique_source_groups": int(repeat_counts.size),
            "repeated_exposures": int(len(sampled) - repeat_counts.size),
            "max_group_repeat": int(repeat_counts.max()),
            "source_group_repeat_limited": True,
        }
        if audit["family_counts"] != family_quota:
            raise AssertionError("family quota drift")
        if {
            int(key): value for key, value in audit["frame_counts"].items()
        } != frame_quota:
            raise AssertionError("frame quota drift")
        return sampled, audit


def natural_validation_rows(rows: pd.DataFrame) -> pd.DataFrame:
    validation = rows[
        rows["split"].astype(str).str.lower().eq("val")
    ].copy()
    return validation.sort_values(
        ["split_group", "frame_local_idx"], kind="stable"
    ).reset_index(drop=True)
