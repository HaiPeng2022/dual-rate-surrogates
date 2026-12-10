"""Deterministic row-semantic sampler for the formal clean Stage C2 run.

The frozen protocol samples *rows* from three semantic buckets:

* clean: 20 %
* plastic-only: 30 %
* damage-active: 50 %

Within every bucket it targets 65 % base and 35 % last100 rows.  A selected
row is guaranteed to belong to the requested semantic bucket.  Source-group
reuse is minimized globally and is explicit when the eligible source-group
pool is exhausted; frame/state remains metadata and is never a model input.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


BUCKET_ORDER = ("clean", "plastic-only", "damage-active")
FAMILY_ORDER = ("base", "last100")
BUCKET_FRACTIONS = {
    "clean": 0.20,
    "plastic-only": 0.30,
    "damage-active": 0.50,
}
BASE_FRACTION = 0.65


@dataclass(frozen=True)
class StageC2SampleRequest:
    epoch: int
    draw_index: int
    source_group_id: int
    frame_local_idx: int
    bucket: str
    graph_family: str
    replacement: bool
    source_group_occurrence: int


def _largest_remainder(
    total: int,
    fractions: Mapping[str, float],
    order: Sequence[str],
) -> dict[str, int]:
    if total <= 0:
        raise ValueError("total must be positive")
    raw = {name: total * float(fractions[name]) for name in order}
    counts = {name: int(raw[name]) for name in order}
    remainder = total - sum(counts.values())
    ranking = sorted(
        order,
        key=lambda name: (-(raw[name] - counts[name]), order.index(name)),
    )
    for name in ranking[:remainder]:
        counts[name] += 1
    if sum(counts.values()) != total:
        raise RuntimeError("largest-remainder quota construction failed")
    return counts


def formal_quotas(graphs_per_epoch: int = 512) -> dict[str, dict[str, int]]:
    bucket_counts = _largest_remainder(
        graphs_per_epoch, BUCKET_FRACTIONS, BUCKET_ORDER
    )
    output: dict[str, dict[str, int]] = {}
    for bucket in BUCKET_ORDER:
        output[bucket] = _largest_remainder(
            bucket_counts[bucket],
            {"base": BASE_FRACTION, "last100": 1.0 - BASE_FRACTION},
            FAMILY_ORDER,
        )
    if sum(sum(value.values()) for value in output.values()) != graphs_per_epoch:
        raise RuntimeError("formal Stage C2 quotas do not sum to epoch budget")
    return output


def _canonical_hash(records: Any) -> str:
    payload = json.dumps(
        records, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def load_row_buckets(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    with source.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError("formal Stage C2 row bucket table is empty")
    required = {
        "source_group_id",
        "frame_local_idx",
        "graph_family",
        "bucket",
    }
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"row bucket table missing columns: {sorted(missing)}")

    result: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for row in rows:
        group_id = int(row["source_group_id"])
        frame_local_idx = int(row["frame_local_idx"])
        family = str(row["graph_family"]).strip()
        bucket = str(row["bucket"]).strip()
        key = (group_id, frame_local_idx)
        if key in seen:
            raise ValueError(f"duplicate source row in bucket table: {key}")
        if frame_local_idx not in (0, 1, 2):
            raise ValueError(f"invalid frame_local_idx: {frame_local_idx}")
        if family not in FAMILY_ORDER:
            raise ValueError(f"unsupported graph family {family!r}")
        if bucket not in BUCKET_ORDER:
            raise ValueError(f"unsupported semantic bucket {bucket!r}")
        seen.add(key)
        result.append(
            {
                "source_group_id": group_id,
                "frame_local_idx": frame_local_idx,
                "graph_family": family,
                "bucket": bucket,
            }
        )
    result.sort(
        key=lambda row: (row["source_group_id"], row["frame_local_idx"])
    )
    return result


def load_group_buckets(path: str | Path) -> list[dict[str, Any]]:
    """Compatibility alias; formal code must pass the row-bucket CSV."""

    return load_row_buckets(path)


class CleanStageC2Sampler:
    """Frozen, deterministic sampler with replacement/repeat provenance."""

    def __init__(
        self,
        row_records: Iterable[Mapping[str, Any]],
        *,
        seed: int = 20260727,
        graphs_per_epoch: int = 512,
    ) -> None:
        self.seed = int(seed)
        self.graphs_per_epoch = int(graphs_per_epoch)
        self.quotas = formal_quotas(self.graphs_per_epoch)
        self.pools: dict[
            tuple[str, str], dict[int, tuple[int, ...]]
        ] = {}
        seen_rows: set[tuple[int, int]] = set()
        records: list[tuple[int, int, str, str]] = []
        for raw in row_records:
            group_id = int(raw["source_group_id"])
            frame_local_idx = int(raw["frame_local_idx"])
            bucket = str(raw["bucket"])
            family = str(raw["graph_family"])
            key = (group_id, frame_local_idx)
            if key in seen_rows:
                raise ValueError(f"duplicate source row: {key}")
            if frame_local_idx not in (0, 1, 2):
                raise ValueError(f"invalid frame_local_idx: {frame_local_idx}")
            if bucket not in BUCKET_ORDER or family not in FAMILY_ORDER:
                raise ValueError(
                    f"invalid Stage C2 sampler record: {bucket}/{family}"
                )
            seen_rows.add(key)
            records.append((group_id, frame_local_idx, bucket, family))
        if not records:
            raise ValueError("Stage C2 sampler received no source groups")
        self.row_contract = frozenset(records)
        for bucket in BUCKET_ORDER:
            for family in FAMILY_ORDER:
                grouped: dict[int, list[int]] = {}
                for (
                    group_id,
                    frame_local_idx,
                    observed_bucket,
                    observed_family,
                ) in records:
                    if observed_bucket == bucket and observed_family == family:
                        grouped.setdefault(group_id, []).append(frame_local_idx)
                pool = {
                    group_id: tuple(sorted(frames))
                    for group_id, frames in sorted(grouped.items())
                }
                self.pools[(bucket, family)] = pool
                if self.quotas[bucket][family] > 0 and not pool:
                    raise ValueError(
                        "formal Stage C2 quota has no source groups for "
                        f"{bucket}/{family}"
                    )
        self.row_count = len(records)
        self.group_count = len({record[0] for record in records})

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        seed: int = 20260727,
        graphs_per_epoch: int = 512,
    ) -> "CleanStageC2Sampler":
        return cls(
            load_row_buckets(path),
            seed=seed,
            graphs_per_epoch=graphs_per_epoch,
        )

    def _draw_pool(
        self,
        pool: Mapping[int, Sequence[int]],
        count: int,
        rng: random.Random,
        global_occurrence: Counter[int],
    ) -> list[tuple[int, int, bool]]:
        """Draw exact-bucket rows while minimizing source-group repetition."""

        selected: list[tuple[int, int, bool]] = []
        local_occurrence: Counter[int] = Counter()
        while len(selected) < count:
            candidates = list(pool)
            rng.shuffle(candidates)
            candidates.sort(
                key=lambda group_id: (
                    global_occurrence[group_id],
                    local_occurrence[group_id],
                )
            )
            group_id = candidates[0]
            frames = list(pool[group_id])
            rng.shuffle(frames)
            frame_local_idx = frames[
                local_occurrence[group_id] % len(frames)
            ]
            replacement = local_occurrence[group_id] > 0
            selected.append((group_id, frame_local_idx, replacement))
            local_occurrence[group_id] += 1
            global_occurrence[group_id] += 1
        return selected

    def sample_epoch(
        self, epoch: int
    ) -> tuple[list[StageC2SampleRequest], dict[str, Any]]:
        if epoch <= 0:
            raise ValueError("epoch must be >= 1")
        rng = random.Random(self.seed + 1_000_003 * int(epoch))
        raw: list[tuple[int, int, str, str, bool]] = []
        shortage: list[dict[str, Any]] = []
        global_occurrence: Counter[int] = Counter()
        for bucket in BUCKET_ORDER:
            for family in FAMILY_ORDER:
                quota = self.quotas[bucket][family]
                pool = self.pools[(bucket, family)]
                drawn = self._draw_pool(
                    pool, quota, rng, global_occurrence
                )
                raw.extend(
                    (
                        group_id,
                        frame_local_idx,
                        bucket,
                        family,
                        replacement,
                    )
                    for group_id, frame_local_idx, replacement in drawn
                )
                if quota > len(pool):
                    shortage.append(
                        {
                            "bucket": bucket,
                            "graph_family": family,
                            "source_group_pool_size": len(pool),
                            "quota": quota,
                            "replacement_draw_count": quota - len(pool),
                        }
                    )
        rng.shuffle(raw)
        occurrence: Counter[int] = Counter()
        requests: list[StageC2SampleRequest] = []
        for draw_index, (
            group_id,
            frame_local_idx,
            bucket,
            family,
            replacement,
        ) in enumerate(raw):
            occurrence[group_id] += 1
            requests.append(
                StageC2SampleRequest(
                    epoch=int(epoch),
                    draw_index=int(draw_index),
                    source_group_id=int(group_id),
                    frame_local_idx=int(frame_local_idx),
                    bucket=bucket,
                    graph_family=family,
                    replacement=bool(replacement),
                    source_group_occurrence=int(occurrence[group_id]),
                )
            )
        if len(requests) != self.graphs_per_epoch:
            raise RuntimeError("Stage C2 epoch request count changed")
        observed = Counter((item.bucket, item.graph_family) for item in requests)
        for bucket in BUCKET_ORDER:
            for family in FAMILY_ORDER:
                expected = self.quotas[bucket][family]
                if observed[(bucket, family)] != expected:
                    raise RuntimeError(
                        f"quota mismatch {bucket}/{family}: "
                        f"{observed[(bucket, family)]} != {expected}"
                    )
        for item in requests:
            if (
                item.source_group_id,
                item.frame_local_idx,
                item.bucket,
                item.graph_family,
            ) not in self.row_contract:
                raise RuntimeError(
                    "sampled row does not belong to requested semantic bucket"
                )
        repeated_draw_count = sum(max(0, value - 1) for value in occurrence.values())
        audit = {
            "sampler": "CLEAN_STAGE_C2_ROW_BUCKET_GROUP_LIMITED_SAMPLER_V2",
            "epoch": int(epoch),
            "seed": self.seed,
            "graphs_per_epoch": self.graphs_per_epoch,
            "quotas": self.quotas,
            "pool_sizes": {
                f"{bucket}/{family}": len(self.pools[(bucket, family)])
                for bucket in BUCKET_ORDER
                for family in FAMILY_ORDER
            },
            "unique_source_groups": len(occurrence),
            "repeated_draw_count": int(repeated_draw_count),
            "repeat_ratio": float(repeated_draw_count / self.graphs_per_epoch),
            "explicit_replacement_draw_count": int(
                sum(item.replacement for item in requests)
            ),
            "shortage_and_replacement": shortage,
            "frame_counts": dict(
                sorted(Counter(item.frame_local_idx for item in requests).items())
            ),
            "actual_row_bucket_equals_requested_bucket": True,
            "request_sha256": _canonical_hash(
                [asdict(item) for item in requests]
            ),
        }
        return requests, audit

    def contract_report(self) -> dict[str, Any]:
        return {
            "sampler": "CLEAN_STAGE_C2_ROW_BUCKET_GROUP_LIMITED_SAMPLER_V2",
            "seed": self.seed,
            "graphs_per_epoch": self.graphs_per_epoch,
            "quotas": self.quotas,
            "group_count": self.group_count,
            "row_count": self.row_count,
            "pool_sizes": {
                f"{bucket}/{family}": len(self.pools[(bucket, family)])
                for bucket in BUCKET_ORDER
                for family in FAMILY_ORDER
            },
            "source_group_repeat_policy": (
                "without replacement until bucket/family pool exhaustion; "
                "then explicit shuffled replacement with repeat audit"
            ),
            "frame_policy": (
                "frame is selected only from rows whose actual semantic bucket "
                "equals the requested bucket; frame remains metadata-only"
            ),
            "actual_row_bucket_equals_requested_bucket": True,
            "uses_frame_as_model_input": False,
            "uses_graph_family_as_model_input": False,
        }


__all__ = [
    "BASE_FRACTION",
    "BUCKET_FRACTIONS",
    "BUCKET_ORDER",
    "CleanStageC2Sampler",
    "FAMILY_ORDER",
    "StageC2SampleRequest",
    "formal_quotas",
    "load_group_buckets",
    "load_row_buckets",
]
