"""Deterministic train sampler and natural-distribution validation iterator.

The sampler operates on the frozen V60 development manifest only.  It never
opens a PT file.  A sampled epoch contains exactly 512 graph rows with frozen
family and frame margins.  Source groups remain split-disjoint; oversampling of
the small last100 family is explicit and auditable.
"""

from __future__ import annotations

import csv
import hashlib
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


V60_ROOT = Path(__file__).resolve().parents[1]
GOVERNANCE = V60_ROOT / "00_governance"
if str(GOVERNANCE) not in sys.path:
    sys.path.insert(0, str(GOVERNANCE))

from locked_test_guard import assert_allowed_split, deny_protected_path  # noqa: E402


FAMILY_ORDER = ("base", "last100")
FRAME_ORDER = (0, 1, 2)


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _canonical_family(row: Mapping[str, Any], group_id: str) -> tuple[str, str]:
    declared = str(row.get("graph_family", "")).strip().lower()
    aliases = {
        "base": "base",
        "base_graph": "base",
        "base_graph_5000": "base",
        "last100": "last100",
        "last100_graph": "last100",
    }
    if declared:
        if declared not in aliases:
            raise RuntimeError(f"FAIL_CLEAN_B3_UNKNOWN_GRAPH_FAMILY {declared!r}")
        return aliases[declared], "manifest_graph_family"
    try:
        numeric = int(group_id)
    except ValueError as exc:
        raise RuntimeError(
            "FAIL_CLEAN_B3_GRAPH_FAMILY_MISSING_AND_GROUP_NONNUMERIC"
        ) from exc
    # This is the frozen dataset construction boundary: groups 0..4999 are
    # base_graph_5000 and groups 5000..5099 are last100_graph.
    return (
        ("last100", "source_group_id_cutoff_5000")
        if numeric >= 5000
        else ("base", "source_group_id_cutoff_5000")
    )


@dataclass(frozen=True)
class CleanManifestRow:
    values: dict[str, str]
    split: str
    source_group_id: str
    frame_local_idx: int
    graph_family: str
    graph_family_source: str

    @property
    def absolute_path(self) -> str:
        return str(self.values["absolute_path"])

    def as_training_mapping(self, *, epoch: int, draw_index: int) -> dict[str, Any]:
        result: dict[str, Any] = dict(self.values)
        result.update(
            {
                "split": self.split,
                "source_group_id": self.source_group_id,
                "source_sample_id": self.source_group_id,
                "frame_local_idx": self.frame_local_idx,
                "graph_family": self.graph_family,
                "graph_family_source": self.graph_family_source,
                "_sample_epoch": int(epoch),
                "_draw_index": int(draw_index),
            }
        )
        return result


def load_clean_manifest(path: str | Path) -> list[CleanManifestRow]:
    """Read metadata only and enforce the V60 group/split contract."""

    manifest = deny_protected_path(path)
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    rows: list[CleanManifestRow] = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "absolute_path",
            "source_sample_id",
            "frame_local_idx",
            "split",
            "is_augmented",
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise RuntimeError(
                f"FAIL_CLEAN_B3_MANIFEST_COLUMNS missing={sorted(missing)}"
            )
        for raw in reader:
            split = assert_allowed_split(raw.get("split", ""))
            if _truthy(raw.get("is_augmented", "0")):
                raise RuntimeError("FAIL_CLEAN_B3_AUGMENTED_ROW_IN_CLEAN_MANIFEST")
            if raw.get("include_in_training", "True") and not _truthy(
                raw.get("include_in_training", "True")
            ):
                continue
            group_id = str(
                raw.get("source_sample_id")
                or raw.get("source_group_id")
                or raw.get("group_id")
                or ""
            ).strip()
            if not group_id:
                raise RuntimeError("FAIL_CLEAN_B3_GROUP_ID_MISSING")
            try:
                frame = int(raw["frame_local_idx"])
            except (TypeError, ValueError) as exc:
                raise RuntimeError("FAIL_CLEAN_B3_FRAME_INDEX") from exc
            if frame not in FRAME_ORDER:
                raise RuntimeError(f"FAIL_CLEAN_B3_FRAME_INDEX {frame}")
            family, family_source = _canonical_family(raw, group_id)
            deny_protected_path(raw["absolute_path"])
            rows.append(
                CleanManifestRow(
                    values={str(key): str(value) for key, value in raw.items()},
                    split=split,
                    source_group_id=group_id,
                    frame_local_idx=frame,
                    graph_family=family,
                    graph_family_source=family_source,
                )
            )
    validate_group_split(rows)
    return rows


def validate_group_split(rows: Sequence[CleanManifestRow]) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("FAIL_CLEAN_B3_EMPTY_MANIFEST")
    split_groups: dict[str, set[str]] = {"train": set(), "val": set()}
    group_frames: dict[tuple[str, str], list[int]] = {}
    duplicates: set[tuple[str, str, int]] = set()
    observed: set[tuple[str, str, int]] = set()
    for row in rows:
        split_groups[row.split].add(row.source_group_id)
        key = (row.split, row.source_group_id)
        group_frames.setdefault(key, []).append(row.frame_local_idx)
        row_key = (row.split, row.source_group_id, row.frame_local_idx)
        if row_key in observed:
            duplicates.add(row_key)
        observed.add(row_key)
    overlap = split_groups["train"] & split_groups["val"]
    if overlap:
        raise RuntimeError(
            f"FAIL_CLEAN_B3_GROUP_SPLIT_LEAKAGE count={len(overlap)}"
        )
    if duplicates:
        raise RuntimeError(
            f"FAIL_CLEAN_B3_DUPLICATE_GROUP_FRAME count={len(duplicates)}"
        )
    incomplete = {
        key: sorted(frames)
        for key, frames in group_frames.items()
        if sorted(frames) != list(FRAME_ORDER)
    }
    if incomplete:
        preview = list(incomplete.items())[:3]
        raise RuntimeError(
            f"FAIL_CLEAN_B3_GROUP_FRAME_CONTRACT count={len(incomplete)} preview={preview}"
        )
    return {
        "train_groups": len(split_groups["train"]),
        "validation_groups": len(split_groups["val"]),
        "train_rows": sum(row.split == "train" for row in rows),
        "validation_rows": sum(row.split == "val" for row in rows),
        "group_overlap_count": 0,
        "rows_per_group": 3,
    }


def _largest_remainder_counts(
    labels: Sequence[Any], weights: Sequence[float], total: int
) -> dict[Any, int]:
    if len(labels) != len(weights) or total <= 0:
        raise ValueError("invalid quota inputs")
    weight_sum = float(sum(weights))
    if not math.isfinite(weight_sum) or weight_sum <= 0:
        raise ValueError("invalid quota weights")
    exact = [total * float(weight) / weight_sum for weight in weights]
    counts = [math.floor(value) for value in exact]
    remainder = total - sum(counts)
    order = sorted(
        range(len(labels)),
        key=lambda index: (
            -round(exact[index] - counts[index], 12),
            index,
        ),
    )
    for index in order[:remainder]:
        counts[index] += 1
    return {label: int(count) for label, count in zip(labels, counts)}


def _joint_quota(
    family_counts: Mapping[str, int],
    frame_counts: Mapping[int, int],
) -> dict[tuple[str, int], int]:
    total = sum(family_counts.values())
    if total != sum(frame_counts.values()):
        raise ValueError("family/frame totals differ")
    exact: dict[tuple[str, int], float] = {}
    quota: dict[tuple[str, int], int] = {}
    for family in FAMILY_ORDER:
        for frame in FRAME_ORDER:
            key = (family, frame)
            exact[key] = family_counts[family] * frame_counts[frame] / total
            quota[key] = math.floor(exact[key])
    row_deficit = {
        family: family_counts[family]
        - sum(quota[(family, frame)] for frame in FRAME_ORDER)
        for family in FAMILY_ORDER
    }
    col_deficit = {
        frame: frame_counts[frame]
        - sum(quota[(family, frame)] for family in FAMILY_ORDER)
        for frame in FRAME_ORDER
    }
    while sum(row_deficit.values()):
        choices = [
            (exact[(family, frame)] - quota[(family, frame)], family, frame)
            for family in FAMILY_ORDER
            for frame in FRAME_ORDER
            if row_deficit[family] > 0 and col_deficit[frame] > 0
        ]
        if not choices:
            raise RuntimeError("FAIL_CLEAN_B3_JOINT_QUOTA")
        _, family, frame = max(
            choices,
            key=lambda item: (
                item[0],
                -FAMILY_ORDER.index(item[1]),
                -FRAME_ORDER.index(item[2]),
            ),
        )
        quota[(family, frame)] += 1
        row_deficit[family] -= 1
        col_deficit[frame] -= 1
    return quota


def _epoch_seed(seed: int, epoch: int, family: str, frame: int) -> int:
    payload = f"CLEAN_B3_SAMPLER_V1|{seed}|{epoch}|{family}|{frame}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


class CleanB3EpochSampler:
    """Frozen 512-row sampled epochs and untouched validation ordering."""

    def __init__(
        self,
        rows: Sequence[CleanManifestRow],
        *,
        seed: int = 20260727,
        graphs_per_epoch: int = 512,
        family_weights: tuple[float, float] = (0.65, 0.35),
        frame_weights: tuple[float, float, float] = (0.15, 0.30, 0.55),
    ) -> None:
        self.rows = list(rows)
        self.seed = int(seed)
        self.graphs_per_epoch = int(graphs_per_epoch)
        self.family_weights = tuple(float(value) for value in family_weights)
        self.frame_weights = tuple(float(value) for value in frame_weights)
        self.split_audit = validate_group_split(self.rows)
        if self.graphs_per_epoch != 512:
            raise RuntimeError("FAIL_CLEAN_B3_GRAPHS_PER_EPOCH_DRIFT")
        if self.family_weights != (0.65, 0.35):
            raise RuntimeError("FAIL_CLEAN_B3_FAMILY_RATIO_DRIFT")
        if self.frame_weights != (0.15, 0.30, 0.55):
            raise RuntimeError("FAIL_CLEAN_B3_FRAME_RATIO_DRIFT")
        if self.seed != 20260727:
            raise RuntimeError("FAIL_CLEAN_B3_SEED_DRIFT")
        self._cells: dict[tuple[str, int], list[CleanManifestRow]] = {}
        for family in FAMILY_ORDER:
            for frame in FRAME_ORDER:
                cell = [
                    row
                    for row in self.rows
                    if row.split == "train"
                    and row.graph_family == family
                    and row.frame_local_idx == frame
                ]
                if not cell:
                    raise RuntimeError(
                        f"FAIL_CLEAN_B3_EMPTY_SAMPLING_CELL family={family} frame={frame}"
                    )
                self._cells[(family, frame)] = sorted(
                    cell, key=lambda row: (int(row.source_group_id), row.absolute_path)
                )
        self.family_counts = _largest_remainder_counts(
            FAMILY_ORDER, self.family_weights, self.graphs_per_epoch
        )
        self.frame_counts = _largest_remainder_counts(
            FRAME_ORDER, self.frame_weights, self.graphs_per_epoch
        )
        self.joint_quota = _joint_quota(self.family_counts, self.frame_counts)

    @property
    def sample_cache_size(self) -> int:
        return 0

    def _draw_family_balanced(
        self, family: str, epoch: int
    ) -> list[CleanManifestRow]:
        """Minimise source-group repeats before repeating any group again."""

        rows_by_frame_group = {
            (frame, row.source_group_id): row
            for frame in FRAME_ORDER
            for row in self._cells[(family, frame)]
        }
        groups_by_frame = {
            frame: {row.source_group_id for row in self._cells[(family, frame)]}
            for frame in FRAME_ORDER
        }
        groups = set.intersection(*(groups_by_frame[frame] for frame in FRAME_ORDER))
        if not groups:
            raise RuntimeError(
                f"FAIL_CLEAN_B3_NO_COMPLETE_GROUPS family={family}"
            )
        if any(groups_by_frame[frame] != groups for frame in FRAME_ORDER):
            raise RuntimeError(
                f"FAIL_CLEAN_B3_FAMILY_FRAME_GROUP_MISMATCH family={family}"
            )
        ordered_groups = sorted(groups, key=int)
        total_count = {group: 0 for group in ordered_groups}
        row_count = {
            (group, frame): 0
            for group in ordered_groups
            for frame in FRAME_ORDER
        }
        selected: list[CleanManifestRow] = []
        # Larger cells are allocated first. Subsequent cells prefer groups with
        # fewer total draws, which limits the small last100 family to the
        # mathematical minimum ceiling(total_draws / available_groups).
        frame_schedule = sorted(
            FRAME_ORDER,
            key=lambda frame: (-self.joint_quota[(family, frame)], frame),
        )
        for frame in frame_schedule:
            rng = random.Random(_epoch_seed(self.seed, epoch, family, frame))
            priority = list(ordered_groups)
            rng.shuffle(priority)
            rank = {group: index for index, group in enumerate(priority)}
            for _ in range(self.joint_quota[(family, frame)]):
                group = min(
                    ordered_groups,
                    key=lambda candidate: (
                        row_count[(candidate, frame)],
                        total_count[candidate],
                        rank[candidate],
                    ),
                )
                selected.append(rows_by_frame_group[(frame, group)])
                row_count[(group, frame)] += 1
                total_count[group] += 1
        theoretical_max = math.ceil(
            self.family_counts[family] / len(ordered_groups)
        )
        if max(total_count.values()) > theoretical_max:
            raise RuntimeError(
                f"FAIL_CLEAN_B3_SOURCE_GROUP_REPEAT_LIMIT family={family}"
            )
        return selected

    def sample_epoch(self, epoch: int) -> list[dict[str, Any]]:
        if epoch <= 0:
            raise ValueError("epoch must be one-based and positive")
        selected: list[CleanManifestRow] = []
        for family in FAMILY_ORDER:
            selected.extend(self._draw_family_balanced(family, epoch))
        order_rng = random.Random(
            int.from_bytes(
                hashlib.sha256(
                    f"CLEAN_B3_EPOCH_ORDER|{self.seed}|{epoch}".encode()
                ).digest()[:8],
                "big",
            )
        )
        order_rng.shuffle(selected)
        return [
            row.as_training_mapping(epoch=epoch, draw_index=index)
            for index, row in enumerate(selected)
        ]

    def validation_rows(self) -> list[dict[str, Any]]:
        rows = sorted(
            (row for row in self.rows if row.split == "val"),
            key=lambda row: (int(row.source_group_id), row.frame_local_idx),
        )
        return [
            row.as_training_mapping(epoch=0, draw_index=index)
            for index, row in enumerate(rows)
        ]

    def epoch_audit(self, epoch: int) -> dict[str, Any]:
        rows = self.sample_epoch(epoch)
        family = {
            label: sum(row["graph_family"] == label for row in rows)
            for label in FAMILY_ORDER
        }
        frame = {
            str(index): sum(int(row["frame_local_idx"]) == index for row in rows)
            for index in FRAME_ORDER
        }
        unique_rows = len(
            {
                (row["source_group_id"], int(row["frame_local_idx"]))
                for row in rows
            }
        )
        unique_groups = len({row["source_group_id"] for row in rows})
        row_repeat_counts: dict[tuple[str, int], int] = {}
        group_repeat_counts: dict[str, int] = {}
        for row in rows:
            row_key = (row["source_group_id"], int(row["frame_local_idx"]))
            row_repeat_counts[row_key] = row_repeat_counts.get(row_key, 0) + 1
            group = row["source_group_id"]
            group_repeat_counts[group] = group_repeat_counts.get(group, 0) + 1
        return {
            "epoch": int(epoch),
            "seed": self.seed,
            "row_count": len(rows),
            "family_counts": family,
            "frame_counts": frame,
            "joint_quota": {
                f"{family_name}_frame{frame_index}": count
                for (family_name, frame_index), count in self.joint_quota.items()
            },
            "unique_row_count": unique_rows,
            "unique_group_count": unique_groups,
            "repeat_row_count": len(rows) - unique_rows,
            "max_row_repeat_count": max(row_repeat_counts.values()),
            "max_group_repeat_count": max(group_repeat_counts.values()),
            "source_group_repeat_limited": True,
            "sample_cache_size": 0,
            "train_only": all(row["split"] == "train" for row in rows),
        }


__all__ = [
    "CleanB3EpochSampler",
    "CleanManifestRow",
    "FAMILY_ORDER",
    "FRAME_ORDER",
    "load_clean_manifest",
    "validate_group_split",
]
