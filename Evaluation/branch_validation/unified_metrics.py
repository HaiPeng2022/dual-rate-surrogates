"""Unified, split-agnostic metrics for the V60 clean rebuild.

This module deliberately contains no dataset discovery, checkpoint loading, or
GPU code.  Callers must pass arrays that have already been selected from an
explicitly authorised split.

The contracts enforced here address four historical failure modes:

* native ``MatTag`` values (0, 0.5, 1) are never confused with categorical
  phase codes (0, 1, 2);
* Pearson r, squared Pearson r, and conventional coefficient of
  determination are reported as separate quantities;
* group summaries and bootstrap samples use ``source_group_id`` as the
  statistical unit;
* scopes with no positive event return NA (``None``), never a fabricated zero.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


MAT_TAG_NATIVE_CONTRACT = "MAT_TAG_NATIVE_0_0P5_1"
NA_REASON_NO_POSITIVE = "NA_NO_POSITIVE_EVENT"
NA_REASON_CONSTANT_TRUTH = "NA_CONSTANT_TRUTH"
NA_REASON_INSUFFICIENT = "NA_INSUFFICIENT_VALID_VALUES"
SDV15_HOTSPOT_NDCG_BINARY_KEY = "SDV15_hotspot_NDCG_binary_at_5pct"
SDV15_SEVERITY_NDCG_CONTINUOUS_KEY = (
    "SDV15_severity_NDCG_continuous_at_5pct"
)


class MetricContractError(ValueError):
    """Raised when an input violates a frozen evaluation contract."""


@dataclass(frozen=True)
class ValidityAudit:
    total_count: int
    scope_count: int
    valid_count: int
    invalid_truth_count: int
    invalid_prediction_count: int

    def as_dict(self) -> dict[str, int]:
        return {
            "total_count": self.total_count,
            "scope_count": self.scope_count,
            "valid_count": self.valid_count,
            "invalid_truth_count": self.invalid_truth_count,
            "invalid_prediction_count": self.invalid_prediction_count,
        }


def _one_dimensional(name: str, value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1:
        raise MetricContractError(f"{name} must be one-dimensional, got {array.shape}")
    return array


def _same_length(**arrays: np.ndarray) -> None:
    lengths = {name: len(value) for name, value in arrays.items()}
    if len(set(lengths.values())) > 1:
        raise MetricContractError(f"array length mismatch: {lengths}")


def build_native_region_masks(
    mat_tag_native: Sequence[float] | np.ndarray,
    *,
    tag_contract: str,
    atol: float = 0.0,
) -> dict[str, np.ndarray]:
    """Build named masks from authoritative native MatTag values.

    ``tag_contract`` is intentionally mandatory.  A caller holding categorical
    phase codes must not be able to silently pass them through this API.
    """

    if tag_contract != MAT_TAG_NATIVE_CONTRACT:
        raise MetricContractError(
            "region masks require authoritative native MatTag provenance; "
            f"received contract {tag_contract!r}"
        )
    values = _one_dimensional("mat_tag_native", mat_tag_native).astype(np.float64)
    if not np.isfinite(values).all():
        raise MetricContractError("mat_tag_native contains NaN or Inf")
    if float(atol) != 0.0:
        raise MetricContractError(
            "formal native MatTag mapping requires exact equality (atol=0)"
        )
    matrix = values == 0.0
    interface = values == 0.5
    fiber = values == 1.0
    recognised = matrix | interface | fiber
    if not bool(recognised.all()):
        unknown = np.unique(values[~recognised]).tolist()
        raise MetricContractError(
            "native MatTag must contain only 0, 0.5, or 1; "
            f"unrecognised values: {unknown[:10]}"
        )
    return {
        "all_nodes": np.ones(values.shape, dtype=bool),
        "matrix_core": matrix,
        "interface_projected": interface,
        "fiber_core": fiber,
        "resin_projected": matrix | interface,
    }


def finite_scope(
    truth: Sequence[float] | np.ndarray,
    prediction: Sequence[float] | np.ndarray,
    scope_mask: Sequence[bool] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ValidityAudit]:
    """Return finite values within a declared scope and an invalid-value audit."""

    y_true = _one_dimensional("truth", truth).astype(np.float64)
    y_pred = _one_dimensional("prediction", prediction).astype(np.float64)
    _same_length(truth=y_true, prediction=y_pred)
    if scope_mask is None:
        scope = np.ones(y_true.shape, dtype=bool)
    else:
        scope = _one_dimensional("scope_mask", scope_mask).astype(bool)
        _same_length(truth=y_true, scope_mask=scope)
    truth_finite = np.isfinite(y_true)
    prediction_finite = np.isfinite(y_pred)
    valid = scope & truth_finite & prediction_finite
    audit = ValidityAudit(
        total_count=len(y_true),
        scope_count=int(scope.sum()),
        valid_count=int(valid.sum()),
        invalid_truth_count=int((scope & ~truth_finite).sum()),
        invalid_prediction_count=int((scope & ~prediction_finite).sum()),
    )
    return y_true[valid], y_pred[valid], valid, audit


def continuous_metrics(
    truth: Sequence[float] | np.ndarray,
    prediction: Sequence[float] | np.ndarray,
    *,
    scope_mask: Sequence[bool] | np.ndarray | None = None,
    nrmse_denominator: str = "target_std",
    epsilon: float = 1e-12,
) -> dict[str, Any]:
    """Compute continuous metrics without conflating correlation and R-squared.

    ``pearson_r_squared`` is literally ``pearson_r ** 2``.
    ``conventional_r2`` is ``1 - SSE / SST`` and can be negative.
    """

    y_true, y_pred, _, audit = finite_scope(truth, prediction, scope_mask)
    result: dict[str, Any] = {
        **audit.as_dict(),
        "pearson_r": None,
        "pearson_r_squared": None,
        "conventional_r2": None,
        "rmse": None,
        "nrmse": None,
        "nrmse_denominator": nrmse_denominator,
        "mae": None,
        "bias": None,
        "std_ratio": None,
        "relative_l2": None,
        "na_reason": None,
    }
    if len(y_true) == 0:
        result["na_reason"] = NA_REASON_INSUFFICIENT
        return result

    error = y_pred - y_true
    mse = float(np.mean(error * error))
    result["rmse"] = float(np.sqrt(mse))
    result["mae"] = float(np.mean(np.abs(error)))
    result["bias"] = float(np.mean(error))

    truth_std = float(np.std(y_true, ddof=0))
    prediction_std = float(np.std(y_pred, ddof=0))
    truth_mean = float(np.mean(y_true))
    centred_truth = y_true - truth_mean
    sst = float(np.dot(centred_truth, centred_truth))
    sse = float(np.dot(error, error))
    truth_l2 = float(np.linalg.norm(y_true))

    if truth_std > epsilon:
        result["std_ratio"] = prediction_std / truth_std
    if truth_l2 > epsilon:
        result["relative_l2"] = float(np.linalg.norm(error) / truth_l2)

    if nrmse_denominator == "target_std":
        denominator = truth_std
    elif nrmse_denominator == "target_range":
        denominator = float(np.max(y_true) - np.min(y_true))
    elif nrmse_denominator == "target_rms":
        denominator = float(np.sqrt(np.mean(y_true * y_true)))
    else:
        raise MetricContractError(
            "nrmse_denominator must be target_std, target_range, or target_rms"
        )
    if denominator > epsilon:
        result["nrmse"] = result["rmse"] / denominator

    if len(y_true) < 2:
        result["na_reason"] = NA_REASON_INSUFFICIENT
        return result
    if sst <= epsilon or truth_std <= epsilon:
        result["na_reason"] = NA_REASON_CONSTANT_TRUTH
        return result

    prediction_centred = y_pred - float(np.mean(y_pred))
    pred_ss = float(np.dot(prediction_centred, prediction_centred))
    if pred_ss > epsilon:
        r = float(np.dot(centred_truth, prediction_centred) / np.sqrt(sst * pred_ss))
        r = float(np.clip(r, -1.0, 1.0))
        result["pearson_r"] = r
        result["pearson_r_squared"] = r * r
    result["conventional_r2"] = 1.0 - sse / sst
    return result


def average_precision_binary(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Average precision using score-threshold groups.

    This returns NA when there are no positive labels.  It is intentionally AP,
    not trapezoidal PR-AUC; callers must retain that name in reports. Grouping
    equal scores avoids making AP depend on the input order of tied nodes.
    """

    positives = int(labels.sum())
    if positives == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    ranked = labels[order].astype(np.int64)
    ranked_scores = scores[order]
    cumulative_tp = np.cumsum(ranked)
    cumulative_count = np.arange(1, len(ranked) + 1)
    # Evaluate precision and recall only after the last member of each tied
    # score group, matching threshold-based average precision.
    threshold_ends = np.r_[np.flatnonzero(np.diff(ranked_scores) != 0), len(ranked) - 1]
    tp = cumulative_tp[threshold_ends]
    precision = tp / cumulative_count[threshold_ends]
    recall = tp / positives
    recall_increment = np.diff(np.r_[0.0, recall])
    return float(np.sum(recall_increment * precision))


def binary_classification_metrics(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.5,
    scope_mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Binary metrics with explicit no-positive-event semantics."""

    y = _one_dimensional("labels", labels)
    s = _one_dimensional("scores", scores).astype(np.float64)
    _same_length(labels=y, scores=s)
    if scope_mask is None:
        scope = np.ones(y.shape, dtype=bool)
    else:
        scope = _one_dimensional("scope_mask", scope_mask).astype(bool)
        _same_length(labels=y, scope_mask=scope)
    if not np.isin(y[scope], [0, 1, False, True]).all():
        raise MetricContractError("binary labels must be 0 or 1")
    valid = scope & np.isfinite(s)
    y = y[valid].astype(np.int64)
    s = s[valid]
    predicted = s >= threshold
    positive = y == 1
    negative = ~positive
    tp = int((predicted & positive).sum())
    fp = int((predicted & negative).sum())
    fn = int((~predicted & positive).sum())
    tn = int((~predicted & negative).sum())
    positive_count = int(positive.sum())
    negative_count = int(negative.sum())

    no_positive = positive_count == 0
    recall = None if no_positive else tp / positive_count
    precision = None if no_positive else (tp / (tp + fp) if tp + fp else 0.0)
    f1 = None
    if recall is not None and precision is not None:
        f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
    fpr = None if negative_count == 0 else fp / negative_count
    specificity = None if negative_count == 0 else tn / negative_count
    prevalence = None if len(y) == 0 else positive_count / len(y)
    ap = average_precision_binary(y, s) if len(y) else None
    ap_lift = None
    if ap is not None and prevalence is not None and prevalence > 0:
        ap_lift = ap / prevalence
    return {
        "valid_count": int(len(y)),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_prevalence": prevalence,
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "average_precision": ap,
        "ap_lift": ap_lift,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "specificity": specificity,
        "na_reason": NA_REASON_NO_POSITIVE if no_positive else None,
    }


def hotspot_metrics(
    true_hotspot: Sequence[int] | np.ndarray,
    predicted_scores: Sequence[float] | np.ndarray,
    *,
    retrieval_budget: int,
    scope_mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate a pre-defined true hotspot with a fixed query budget.

    No-positive scopes are excluded from retrieval metrics.  They belong in a
    separate negative-graph false-positive evaluation.
    """

    labels = _one_dimensional("true_hotspot", true_hotspot)
    scores = _one_dimensional("predicted_scores", predicted_scores).astype(np.float64)
    _same_length(true_hotspot=labels, predicted_scores=scores)
    if retrieval_budget < 0:
        raise MetricContractError("retrieval_budget must be non-negative")
    if scope_mask is None:
        scope = np.ones(labels.shape, dtype=bool)
    else:
        scope = _one_dimensional("scope_mask", scope_mask).astype(bool)
        _same_length(true_hotspot=labels, scope_mask=scope)
    if not np.isin(labels[scope], [0, 1, False, True]).all():
        raise MetricContractError("true_hotspot must be binary")
    valid = scope & np.isfinite(scores)
    y = labels[valid].astype(bool)
    s = scores[valid]
    positive_count = int(y.sum())
    base = {
        "valid_count": int(len(y)),
        "positive_count": positive_count,
        "retrieval_budget": int(min(retrieval_budget, len(y))),
        "predicted_count": 0,
        "recall": None,
        "precision": None,
        "iou": None,
        SDV15_HOTSPOT_NDCG_BINARY_KEY: None,
        "na_reason": None,
    }
    if positive_count == 0:
        base["na_reason"] = NA_REASON_NO_POSITIVE
        return base
    budget = min(int(retrieval_budget), len(y))
    predicted = np.zeros(len(y), dtype=bool)
    if budget:
        chosen = np.argsort(-s, kind="mergesort")[:budget]
        predicted[chosen] = True
    intersection = int((predicted & y).sum())
    union = int((predicted | y).sum())
    base["predicted_count"] = int(predicted.sum())
    base["recall"] = intersection / positive_count
    base["precision"] = intersection / budget if budget else 0.0
    base["iou"] = intersection / union if union else None

    if budget == 0:
        base[SDV15_HOTSPOT_NDCG_BINARY_KEY] = 0.0
    else:
        ranked_labels = y[np.argsort(-s, kind="mergesort")[:budget]].astype(float)
        discounts = 1.0 / np.log2(np.arange(2, budget + 2))
        dcg = float(np.dot(ranked_labels, discounts))
        ideal_relevant = min(positive_count, budget)
        idcg = float(discounts[:ideal_relevant].sum())
        base[SDV15_HOTSPOT_NDCG_BINARY_KEY] = (
            dcg / idcg if idcg > 0 else None
        )
    return base


def severity_ndcg_continuous_at_budget(
    true_severity: Sequence[float] | np.ndarray,
    predicted_scores: Sequence[float] | np.ndarray,
    *,
    retrieval_budget: int,
    scope_mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate continuous-severity ranking at a fixed per-frame-row budget.

    This metric is intentionally distinct from binary-hotspot NDCG.  It uses
    the non-negative corrected SDV15 severity as graded relevance and must
    never be serialized under a generic ``NDCG`` key.
    """

    relevance = _one_dimensional("true_severity", true_severity).astype(
        np.float64
    )
    scores = _one_dimensional("predicted_scores", predicted_scores).astype(
        np.float64
    )
    _same_length(true_severity=relevance, predicted_scores=scores)
    if retrieval_budget < 0:
        raise MetricContractError("retrieval_budget must be non-negative")
    if scope_mask is None:
        scope = np.ones(relevance.shape, dtype=bool)
    else:
        scope = _one_dimensional("scope_mask", scope_mask).astype(bool)
        _same_length(true_severity=relevance, scope_mask=scope)
    valid = scope & np.isfinite(relevance) & np.isfinite(scores)
    relevance = relevance[valid]
    scores = scores[valid]
    if bool((relevance < 0).any()):
        raise MetricContractError("true SDV15 severity must be non-negative")
    budget = min(int(retrieval_budget), len(relevance))
    result: dict[str, Any] = {
        "valid_count": int(len(relevance)),
        "positive_relevance_count": int((relevance > 0).sum()),
        "retrieval_budget": budget,
        SDV15_SEVERITY_NDCG_CONTINUOUS_KEY: None,
        "na_reason": None,
    }
    if not bool((relevance > 0).any()):
        result["na_reason"] = NA_REASON_NO_POSITIVE
        return result
    if budget == 0:
        result[SDV15_SEVERITY_NDCG_CONTINUOUS_KEY] = 0.0
        return result
    order = np.argsort(-scores, kind="mergesort")[:budget]
    discounts = 1.0 / np.log2(np.arange(2, budget + 2))
    dcg = float(np.dot(relevance[order], discounts))
    ideal = np.sort(relevance)[::-1][:budget]
    idcg = float(np.dot(ideal, discounts[: len(ideal)]))
    result[SDV15_SEVERITY_NDCG_CONTINUOUS_KEY] = (
        dcg / idcg if idcg > 0 else None
    )
    return result


def aggregate_group_metrics(
    per_group: Sequence[Mapping[str, Any]],
    *,
    group_key: str = "source_group_id",
    metric_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate already-computed per-group metrics with one vote per group."""

    group_ids = [row[group_key] for row in per_group]
    if len(group_ids) != len(set(map(str, group_ids))):
        raise MetricContractError("per_group contains duplicate source_group_id values")
    if metric_names is None:
        excluded = {group_key, "na_reason", "status"}
        metric_names = sorted({key for row in per_group for key in row if key not in excluded})
    output: dict[str, Any] = {
        "aggregation_unit": "source_group_id",
        "group_count": len(per_group),
        "metrics": {},
    }
    for name in metric_names:
        values: list[float] = []
        for row in per_group:
            value = row.get(name)
            if value is None or isinstance(value, (str, bool)):
                continue
            number = float(value)
            if np.isfinite(number):
                values.append(number)
        output["metrics"][name] = {
            "mean": float(np.mean(values)) if values else None,
            "median": float(np.median(values)) if values else None,
            "minimum": float(np.min(values)) if values else None,
            "maximum": float(np.max(values)) if values else None,
            "available_group_count": len(values),
            "missing_group_count": len(per_group) - len(values),
        }
    return output


def grouped_hotspot_metrics(
    true_hotspot: Sequence[int] | np.ndarray,
    predicted_scores: Sequence[float] | np.ndarray,
    source_group_ids: Sequence[Any] | np.ndarray,
    frame_row_ids: Sequence[Any] | np.ndarray,
    *,
    retrieval_budget_by_frame_row: (
        Mapping[tuple[Any, Any], int] | Callable[[Any, Any, int], int]
    ),
    negative_row_activity_scores: Sequence[float] | np.ndarray,
    negative_row_activity_threshold: float = 0.5,
    scope_mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate SDV15 hotspots per frame row, then aggregate source groups.

    A source group contains three chronological frame rows.  They must not be
    concatenated into one ranking problem.  Damage-negative rows contribute
    only node-activity false-positive rate; their hotspot retrieval metrics are
    NA.  Damage-positive row metrics are first averaged within source group,
    then source groups receive equal weight.
    """

    labels = _one_dimensional("true_hotspot", true_hotspot)
    scores = _one_dimensional("predicted_scores", predicted_scores).astype(
        np.float64
    )
    group_ids = _one_dimensional("source_group_ids", source_group_ids)
    row_ids = _one_dimensional("frame_row_ids", frame_row_ids)
    activity_scores = _one_dimensional(
        "negative_row_activity_scores", negative_row_activity_scores
    ).astype(np.float64)
    _same_length(
        true_hotspot=labels,
        predicted_scores=scores,
        source_group_ids=group_ids,
        frame_row_ids=row_ids,
        negative_row_activity_scores=activity_scores,
    )
    scope = np.ones(len(labels), dtype=bool) if scope_mask is None else _one_dimensional(
        "scope_mask", scope_mask
    ).astype(bool)
    _same_length(true_hotspot=labels, scope_mask=scope)

    row_keys: list[tuple[Any, Any]] = []
    seen: set[tuple[str, str]] = set()
    for raw_group, raw_row in zip(group_ids.tolist(), row_ids.tolist()):
        group_value = (
            raw_group.item() if hasattr(raw_group, "item") else raw_group
        )
        row_value = raw_row.item() if hasattr(raw_row, "item") else raw_row
        stable_key = (str(group_value), str(row_value))
        if stable_key not in seen:
            seen.add(stable_key)
            row_keys.append((group_value, row_value))

    per_row: list[dict[str, Any]] = []
    positive_rows = negative_rows = 0
    for group_value, row_value in row_keys:
        row_scope = (
            scope
            & (group_ids.astype(str) == str(group_value))
            & (row_ids.astype(str) == str(row_value))
        )
        valid_count = int(row_scope.sum())
        if callable(retrieval_budget_by_frame_row):
            budget = int(
                retrieval_budget_by_frame_row(
                    group_value, row_value, valid_count
                )
            )
        else:
            try:
                budget = int(
                    retrieval_budget_by_frame_row[(group_value, row_value)]
                )
            except KeyError as exc:
                raise MetricContractError(
                    "missing retrieval budget for frame row "
                    f"{(group_value, row_value)!r}"
                ) from exc
        metrics = hotspot_metrics(
            labels,
            scores,
            retrieval_budget=budget,
            scope_mask=row_scope,
        )
        if metrics["positive_count"] > 0:
            positive_rows += 1
            negative_fpr = None
        else:
            negative_rows += 1
            negative_metrics = binary_classification_metrics(
                np.zeros(len(labels), dtype=np.int8),
                activity_scores,
                threshold=negative_row_activity_threshold,
                scope_mask=row_scope,
            )
            negative_fpr = negative_metrics["fpr"]
        per_row.append(
            {
                "source_group_id": group_value,
                "frame_row_id": row_value,
                **metrics,
                "negative_frame_row_node_activity_fpr": negative_fpr,
            }
        )

    per_source_group: list[dict[str, Any]] = []
    metric_names = (
        "recall",
        "precision",
        "iou",
        SDV15_HOTSPOT_NDCG_BINARY_KEY,
    )
    unique_groups = []
    seen_groups: set[str] = set()
    for row in per_row:
        stable = str(row["source_group_id"])
        if stable not in seen_groups:
            seen_groups.add(stable)
            unique_groups.append(row["source_group_id"])
    for group_value in unique_groups:
        rows = [
            row
            for row in per_row
            if str(row["source_group_id"]) == str(group_value)
        ]
        group_row: dict[str, Any] = {
            "source_group_id": group_value,
            "frame_row_count": len(rows),
            "damage_positive_frame_row_count": sum(
                int(row["positive_count"] > 0) for row in rows
            ),
            "damage_negative_frame_row_count": sum(
                int(row["positive_count"] == 0) for row in rows
            ),
        }
        for name in metric_names:
            values = [
                float(row[name])
                for row in rows
                if row[name] is not None and np.isfinite(float(row[name]))
            ]
            group_row[name] = float(np.mean(values)) if values else None
        fpr_values = [
            float(row["negative_frame_row_node_activity_fpr"])
            for row in rows
            if row["negative_frame_row_node_activity_fpr"] is not None
            and np.isfinite(float(row["negative_frame_row_node_activity_fpr"]))
        ]
        group_row["negative_frame_row_node_activity_fpr"] = (
            float(np.mean(fpr_values)) if fpr_values else None
        )
        per_source_group.append(group_row)

    return {
        "evaluation_unit": "frame_row_then_source_group_equal_weight",
        "per_frame_row": per_row,
        "per_source_group": per_source_group,
        "source_group_balanced_positive_frame_rows": aggregate_group_metrics(
            per_source_group,
            metric_names=metric_names,
        ),
        "source_group_balanced_negative_frame_rows": aggregate_group_metrics(
            per_source_group,
            metric_names=("negative_frame_row_node_activity_fpr",),
        ),
        "source_group_count": len(per_source_group),
        "positive_frame_row_count": positive_rows,
        "negative_frame_row_count": negative_rows,
        "negative_frame_rows_excluded_from_retrieval_aggregate": True,
        "negative_frame_rows_contribute_only_node_activity_fpr": True,
    }


def grouped_continuous_metrics(
    truth: Sequence[float] | np.ndarray,
    prediction: Sequence[float] | np.ndarray,
    source_group_ids: Sequence[Any] | np.ndarray,
    *,
    scope_mask: Sequence[bool] | np.ndarray | None = None,
    nrmse_denominator: str = "target_std",
) -> dict[str, Any]:
    """Compute continuous metrics per source group and a group-balanced summary."""

    y_true = _one_dimensional("truth", truth)
    y_pred = _one_dimensional("prediction", prediction)
    group_ids = _one_dimensional("source_group_ids", source_group_ids)
    _same_length(truth=y_true, prediction=y_pred, source_group_ids=group_ids)
    scope = np.ones(len(y_true), dtype=bool) if scope_mask is None else _one_dimensional(
        "scope_mask", scope_mask
    ).astype(bool)
    _same_length(truth=y_true, scope_mask=scope)
    per_group: list[dict[str, Any]] = []
    for group in np.unique(group_ids):
        group_scope = scope & (group_ids == group)
        row = {
            "source_group_id": group.item() if hasattr(group, "item") else group,
            **continuous_metrics(
                y_true,
                y_pred,
                scope_mask=group_scope,
                nrmse_denominator=nrmse_denominator,
            ),
        }
        per_group.append(row)
    metric_names = (
        "pearson_r",
        "pearson_r_squared",
        "conventional_r2",
        "rmse",
        "nrmse",
        "mae",
        "bias",
        "std_ratio",
        "relative_l2",
    )
    return {
        "per_group": per_group,
        "group_balanced": aggregate_group_metrics(per_group, metric_names=metric_names),
    }


def source_group_bootstrap(
    source_group_ids: Sequence[Any] | np.ndarray,
    statistic: Callable[[np.ndarray], float | None | Mapping[str, float | None]],
    *,
    replicates: int = 2000,
    seed: int = 20260727,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Bootstrap complete source groups and return replicate-level values.

    ``statistic`` receives row indices.  When a source group is sampled more
    than once, all of its rows appear repeatedly in those indices.  Frames and
    nodes therefore never leave their source group during resampling.
    """

    ids = _one_dimensional("source_group_ids", source_group_ids)
    if len(ids) == 0:
        raise MetricContractError("source_group_ids cannot be empty")
    if replicates <= 0:
        raise MetricContractError("replicates must be positive")
    if not 0.0 < confidence < 1.0:
        raise MetricContractError("confidence must lie strictly between 0 and 1")
    unique = np.unique(ids)
    row_indices = {group: np.flatnonzero(ids == group) for group in unique}
    rng = np.random.default_rng(seed)

    def normalise(value: float | None | Mapping[str, float | None]) -> dict[str, float | None]:
        if isinstance(value, Mapping):
            return dict(value)
        return {"statistic": value}

    estimate = normalise(statistic(np.arange(len(ids), dtype=np.int64)))
    replicate_rows: list[dict[str, float | None]] = []
    for _ in range(replicates):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([row_indices[group] for group in sampled])
        replicate_rows.append(normalise(statistic(indices)))
    metric_names = sorted(set(estimate).union(*(row.keys() for row in replicate_rows)))
    alpha = (1.0 - confidence) / 2.0
    summary: dict[str, Any] = {}
    replicate_columns: dict[str, list[float | None]] = {}
    for name in metric_names:
        column = [row.get(name) for row in replicate_rows]
        replicate_columns[name] = column
        finite = np.asarray(
            [float(value) for value in column if value is not None and np.isfinite(float(value))],
            dtype=np.float64,
        )
        summary[name] = {
            "estimate": estimate.get(name),
            "ci_low": float(np.quantile(finite, alpha)) if len(finite) else None,
            "ci_high": float(np.quantile(finite, 1.0 - alpha)) if len(finite) else None,
            "valid_replicates": int(len(finite)),
            "na_replicates": int(replicates - len(finite)),
        }
    return {
        "bootstrap_unit": "source_group_id",
        "source_group_count": int(len(unique)),
        "replicate_count": int(replicates),
        "seed": int(seed),
        "confidence": float(confidence),
        "summary": summary,
        "replicates": replicate_columns,
    }


__all__ = [
    "MAT_TAG_NATIVE_CONTRACT",
    "MetricContractError",
    "NA_REASON_CONSTANT_TRUTH",
    "NA_REASON_INSUFFICIENT",
    "NA_REASON_NO_POSITIVE",
    "SDV15_HOTSPOT_NDCG_BINARY_KEY",
    "SDV15_SEVERITY_NDCG_CONTINUOUS_KEY",
    "ValidityAudit",
    "aggregate_group_metrics",
    "average_precision_binary",
    "binary_classification_metrics",
    "build_native_region_masks",
    "continuous_metrics",
    "finite_scope",
    "grouped_continuous_metrics",
    "grouped_hotspot_metrics",
    "hotspot_metrics",
    "severity_ndcg_continuous_at_budget",
    "source_group_bootstrap",
]
