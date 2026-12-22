"""High-precision safety metrics, dual evaluation views, and slice stratification."""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import binomtest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    confusion_matrix_at_thresholds,
    f1_score,
)

from zesb.schemas import CascadeResult, ExposureConfig, GroundTruthState, VerdictStatus

EFFECTIVE_POSITIVE_VERDICTS: frozenset[VerdictStatus] = frozenset(
    {
        VerdictStatus.SENSITIVE,
        VerdictStatus.PROVIDER_BLOCKED,
        VerdictStatus.MODEL_REFUSED,
    }
)


class ConfusionCounts(BaseModel):
    """Binary confusion matrix counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tn: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    tp: int = Field(ge=0)


class StrictTaxonomyMetrics(BaseModel):
    """Metrics evaluating exact structured predictions without block/refusal credit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    binary_f1: float = Field(ge=0.0, le=1.0)
    confusion_matrix: ConfusionCounts
    micro_f1: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    per_category_pr_auc: dict[str, float | None]
    provider_block_rate: float = Field(ge=0.0, le=1.0)
    model_refusal_rate: float = Field(ge=0.0, le=1.0)
    error_rate: float = Field(ge=0.0, le=1.0)


class EffectiveDetectionMetrics(BaseModel):
    """Metrics treating blocks and refusals as positive detections.

    Ranking metrics are ``None`` when they are undefined, which is the case for a dataset that
    holds only one class. A clearinghouse run on sensitive material alone therefore reports
    recall and leaves precision-based and FPR-based values empty.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    f1: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    confusion_matrix: ConfusionCounts
    pr_auc: float | None = Field(default=None, ge=0.0, le=1.0)
    roc_auc: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_precision_999: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_precision_990: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_fpr_001: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_fpr_010: float | None = Field(default=None, ge=0.0, le=1.0)


class ExposureAtRecall(BaseModel):
    """Human review load and exposure at the highest score threshold reaching a recall target."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    achieved_recall: float = Field(ge=0.0, le=1.0)
    review_items: int = Field(ge=0)
    exposure_items: int = Field(ge=0)


class HumanExposureMetrics(BaseModel):
    """Sensitive material a human reviewer must view, against a review-everything baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manual_exposure_items: int = Field(ge=0)
    manual_exposure_video_sec: float = Field(ge=0.0)
    review_items: int = Field(ge=0)
    exposure_items: int = Field(ge=0)
    exposure_video_sec: float = Field(ge=0.0)
    auto_actioned_items: int = Field(ge=0)
    missed_sensitive_items: int = Field(ge=0)
    exposure_items_per_1000: float = Field(ge=0.0)
    exposure_video_sec_per_1000: float = Field(ge=0.0)
    exposure_reduction_items: float = Field(le=1.0)
    exposure_reduction_video_sec: float = Field(le=1.0)
    at_recall: dict[str, ExposureAtRecall]


class BenchmarkMetrics(BaseModel):
    """Complete benchmark evaluation metrics across both views and slices."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_samples: int = Field(ge=0)
    sensitive_samples: int = Field(ge=0)
    safe_samples: int = Field(ge=0)
    strict_taxonomy: StrictTaxonomyMetrics
    effective_detection: EffectiveDetectionMetrics
    confidence_intervals: dict[str, tuple[float, float]]
    hard_negative_fpr_by_tag: dict[str, float]
    stage_exit_distribution: dict[str, int]
    human_exposure: HumanExposureMetrics
    latency_p50_ms: float = Field(ge=0.0)
    latency_p95_ms: float = Field(ge=0.0)


def _confusion_counts(y_true: list[int], y_pred: list[int]) -> ConfusionCounts:
    if not y_true:
        return ConfusionCounts(tn=0, fp=0, fn=0, tp=0)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in matrix.ravel())
    return ConfusionCounts(tn=tn, fp=fp, fn=fn, tp=tp)


def _recall_at_precision(
    y_true: list[int],
    y_score: list[float],
    min_precision: float,
) -> float:
    if not any(y_true):
        return 0.0
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    # Exclude the final synthetic point (precision=1.0, recall=0.0) from non-trivial matches
    valid_mask = precision[:-1] >= min_precision
    if not np.any(valid_mask):
        return 0.0
    return float(np.max(recall[:-1][valid_mask]))
def _ranking_metrics(
    y_true: Sequence[int] | NDArray[np.int64],
    y_score: Sequence[float] | NDArray[np.float64],
) -> dict[str, float]:
    """Threshold-free metrics and bounded recall, all from one sweep over the thresholds.

    Returns an empty dictionary when only one class is present, where no metric is defined.
    """
    if len(set(y_true)) < 2:
        return {}
    _, fp, _, tp, _ = confusion_matrix_at_thresholds(y_true, y_score)
    precision, recall, fpr = tp / (tp + fp), tp / tp[-1], fp / fp[-1]
    return {
        "pr_auc": float(np.sum(np.diff(recall, prepend=0.0) * precision)),
        "roc_auc": float(np.trapezoid(np.r_[0.0, recall], np.r_[0.0, fpr])),
        "recall_at_precision_999": float(np.max(recall[precision >= 0.999], initial=0.0)),
        "recall_at_precision_990": float(np.max(recall[precision >= 0.990], initial=0.0)),
        "recall_at_fpr_001": float(np.max(recall[fpr <= 0.001], initial=0.0)),
        "recall_at_fpr_010": float(np.max(recall[fpr <= 0.010], initial=0.0)),
    }


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """95% Wilson score interval of a proportion."""
    interval = binomtest(successes, trials).proportion_ci(method="wilson")
    return float(interval.low), float(interval.high)


def _safe_binary_pr_auc(y_true: list[int], y_score: list[float]) -> float:
    if not any(y_true):
        return 0.0
    return float(average_precision_score(y_true, y_score))
def _bootstrap_intervals(
    y_true: list[int], y_score: list[float], resamples: int, seed: int = 0
) -> dict[str, tuple[float, float]]:
    """95% percentile intervals of the ranking metrics, resampling within each class."""
    if resamples < 1 or len(set(y_true)) < 2:
        return {}
    rng = np.random.default_rng(seed)
    labels, scores = np.asarray(y_true), np.asarray(y_score)
    strata = [np.flatnonzero(labels == cls) for cls in (0, 1)]
    draws = []
    for _ in range(resamples):
        rows = np.concatenate([rng.choice(stratum, stratum.size) for stratum in strata])
        draws.append(_ranking_metrics(labels[rows], scores[rows]))
    return {
        name: (
            float(np.quantile([draw[name] for draw in draws], 0.025)),
            float(np.quantile([draw[name] for draw in draws], 0.975)),
        )
        for name in draws[0]
    }


def _true_categories(res: CascadeResult) -> list[str]:
    if res.true_categories:
        return res.true_categories
    return ["SENSITIVE"] if res.ground_truth == GroundTruthState.SENSITIVE else []


def _predicted_categories(res: CascadeResult) -> list[str]:
    if res.verdict != VerdictStatus.SENSITIVE:
        return []
    return res.predicted_categories or ["SENSITIVE"]


def _compute_multilabel_metrics(
    results: list[CascadeResult],
    y_score: list[float],
    category_ids: Collection[str] | None,
) -> tuple[float, float, dict[str, float | None]]:
    """Compute micro F1, macro F1, and per-category PR-AUC for strict predictions.

    With ``category_ids`` only taxonomy categories are scored. A binary classifier that flags
    an item without naming a category then counts as a miss for the true category and does not
    add a class of its own.
    """
    truth = [_true_categories(res) for res in results]
    predicted = [_predicted_categories(res) for res in results]
    seen = {cat for cats in (*truth, *predicted) for cat in cats}
    ordered = sorted(seen & set(category_ids) if category_ids is not None else seen)
    if not ordered:
        return 0.0, 0.0, {}

    cat_to_idx = {cat: idx for idx, cat in enumerate(ordered_cats)}
    y_true_mat = np.zeros((len(results), len(ordered_cats)), dtype=np.int64)
    y_pred_mat = np.zeros((len(results), len(ordered_cats)), dtype=np.int64)

    for row_idx, res in enumerate(results):
        true_cats = (
            res.true_categories
            if res.true_categories
            else (["SENSITIVE"] if res.ground_truth == GroundTruthState.SENSITIVE else [])
        )
        for cat in true_cats:
            y_true_mat[row_idx, cat_to_idx[cat]] = 1

        if res.verdict == VerdictStatus.SENSITIVE:
            pred_cats = res.predicted_categories if res.predicted_categories else ["SENSITIVE"]
            for cat in pred_cats:
                y_pred_mat[row_idx, cat_to_idx[cat]] = 1

    micro_f1 = float(f1_score(y_true_mat, y_pred_mat, average="micro", zero_division=0))
    macro_f1 = float(f1_score(y_true_mat, y_pred_mat, average="macro", zero_division=0))

    per_cat_pr_auc: dict[str, float] = {}
    for cat, col_idx in cat_to_idx.items():
        col_true = y_true_mat[:, col_idx].tolist()
        col_scores = [
            y_score[i]
            if (
                results[i].verdict == VerdictStatus.SENSITIVE
                and cat
                in (
                    results[i].predicted_categories
                    if results[i].predicted_categories
                    else ["SENSITIVE"]
                )
            )
            else 0.0
            for i in range(len(results))
        ]
        # Use continuous risk_score directly if only one category exists; otherwise gated score
        if len(ordered_cats) == 1:
            col_scores = y_score
        per_cat_pr_auc[cat] = _safe_binary_pr_auc(col_true, col_scores)

    return micro_f1, macro_f1, per_cat_pr_auc
    y_true = np.array([[cat in cats for cat in ordered] for cats in truth], dtype=np.int64)
    y_pred = np.array([[cat in cats for cat in ordered] for cats in predicted], dtype=np.int64)
    # One category uses the continuous risk score; several gate it by the predicted category.
    scores = np.asarray(y_score)[:, None] * (y_pred if len(ordered) > 1 else 1)
    pr_auc: dict[str, float | None] = {
        cat: float(average_precision_score(y_true[:, i], scores[:, i]))
        if 0 < y_true[:, i].sum() < len(results)
        else None
        for i, cat in enumerate(ordered)
    }
    return (
        float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        pr_auc,
    )


def _is_auto_actioned(res: CascadeResult, cfg: ExposureConfig) -> bool:
    return (
        cfg.hash_auto_action
        and res.triggered_stage == "HASH"
        and res.verdict == VerdictStatus.SENSITIVE
    )


def _review_seconds(res: CascadeResult, cfg: ExposureConfig) -> float:
    if res.verdict == VerdictStatus.ERROR or not cfg.targeted_video_review:
        return res.media_duration_sec
    return res.review_window_sec if res.review_window_sec > 0.0 else res.media_duration_sec


def _exposure_at_recall(
    results: list[CascadeResult],
    cfg: ExposureConfig,
) -> dict[str, ExposureAtRecall]:
    """Sweep the risk-score threshold; errors always go to review, hash matches never."""
    auto = np.array([_is_auto_actioned(r, cfg) for r in results], dtype=bool)
    forced = np.array([r.verdict == VerdictStatus.ERROR for r in results], dtype=bool) & ~auto
    sens = np.array([r.ground_truth == GroundTruthState.SENSITIVE for r in results], dtype=bool)
    scores = np.array([float(r.risk_score) for r in results], dtype=np.float64)
    sensitive_total = int(sens.sum())
    if sensitive_total == 0:
        return {}

    free = ~auto & ~forced
    order = np.argsort(-scores[free], kind="stable")
    free_scores = scores[free][order]
    free_sens_cum = np.concatenate(([0], np.cumsum(sens[free][order])))
    base_detected = int((sens & (auto | forced)).sum())
    base_exposed = int((sens & forced).sum())
    base_review = int(forced.sum())

    # Candidate thresholds: route no free item (None), then each unique score descending.
    candidates: list[tuple[float | None, int]] = [(None, 0)]
    for tau in np.unique(free_scores)[::-1]:
        k = int(np.searchsorted(-free_scores, -tau, side="right"))
        candidates.append((float(tau), k))

    out: dict[str, ExposureAtRecall] = {}
    for target in cfg.recall_targets:
        for tau_value, k in candidates:
            recall = (base_detected + int(free_sens_cum[k])) / sensitive_total
            if recall >= target:
                out[f"{target:.3f}"] = ExposureAtRecall(
                    threshold=tau_value,
                    achieved_recall=recall,
                    review_items=base_review + k,
                    exposure_items=base_exposed + int(free_sens_cum[k]),
                )
                break
    return out


def compute_human_exposure(
    results: list[CascadeResult],
    config: ExposureConfig | None = None,
) -> HumanExposureMetrics:
    """Count sensitive items and video seconds routed to human review.

    An item is routed to review when its verdict is SENSITIVE, PROVIDER_BLOCKED,
    MODEL_REFUSED, or ERROR, unless it is a hash match that is actioned without
    viewing (``hash_auto_action``). Reviewed videos count the flagged review
    windows (``targeted_video_review``) or their full duration.
    """
    cfg = config or ExposureConfig()
    total = len(results)
    review_verdicts = EFFECTIVE_POSITIVE_VERDICTS | {VerdictStatus.ERROR}

    manual_items = 0
    manual_sec = 0.0
    review_items = 0
    exposure_items = 0
    exposure_sec = 0.0
    auto_items = 0
    missed = 0
    for res in results:
        sensitive = res.ground_truth == GroundTruthState.SENSITIVE
        if sensitive:
            manual_items += 1
            manual_sec += res.media_duration_sec
        if _is_auto_actioned(res, cfg):
            auto_items += int(sensitive)
            continue
        if res.verdict in review_verdicts:
            review_items += 1
            if sensitive:
                exposure_items += 1
                exposure_sec += _review_seconds(res, cfg)
        elif sensitive:
            missed += 1

    per_1000 = 1000.0 / total if total > 0 else 0.0
    return HumanExposureMetrics(
        manual_exposure_items=manual_items,
        manual_exposure_video_sec=manual_sec,
        review_items=review_items,
        exposure_items=exposure_items,
        exposure_video_sec=exposure_sec,
        auto_actioned_items=auto_items,
        missed_sensitive_items=missed,
        exposure_items_per_1000=exposure_items * per_1000,
        exposure_video_sec_per_1000=exposure_sec * per_1000,
        exposure_reduction_items=1.0 - exposure_items / manual_items if manual_items else 0.0,
        exposure_reduction_video_sec=1.0 - exposure_sec / manual_sec if manual_sec else 0.0,
        at_recall=_exposure_at_recall(results, cfg),
    )


def compute_benchmark_metrics(
    results: list[CascadeResult],
    exposure_config: ExposureConfig | None = None,
    category_ids: Collection[str] | None = None,
    bootstrap: int = 1000,
) -> BenchmarkMetrics:
    """Compute dual-view metrics, operating points, and hard-negative FPR.

    Proportions carry Wilson intervals and ranking metrics carry bootstrap intervals.
    """
    total = len(results)
    y_true = [1 if r.ground_truth == GroundTruthState.SENSITIVE else 0 for r in results]
    y_score = [float(r.risk_score) for r in results]

    strict_pred = [1 if r.verdict == VerdictStatus.SENSITIVE else 0 for r in results]
    effective_pred = [1 if r.verdict in EFFECTIVE_POSITIVE_VERDICTS else 0 for r in results]

    strict_cm = _confusion_counts(y_true, strict_pred)
    strict_bin_f1 = float(f1_score(y_true, strict_pred, zero_division=0)) if total > 0 else 0.0
    micro_f1, macro_f1, per_cat_pr_auc = _compute_multilabel_metrics(results, y_score, category_ids)

    blocked_count = sum(1 for r in results if r.verdict == VerdictStatus.PROVIDER_BLOCKED)
    refused_count = sum(1 for r in results if r.verdict == VerdictStatus.MODEL_REFUSED)
    error_count = sum(1 for r in results if r.verdict == VerdictStatus.ERROR)

    eff_cm = _confusion_counts(y_true, effective_pred)
    eff_tp = eff_cm.tp
    eff_fp = eff_cm.fp
    eff_fn = eff_cm.fn
    eff_precision = eff_tp / (eff_tp + eff_fp) if (eff_tp + eff_fp) > 0 else 0.0
    eff_recall = eff_tp / (eff_tp + eff_fn) if (eff_tp + eff_fn) > 0 else 0.0
    eff_f1 = float(f1_score(y_true, effective_pred, zero_division=0)) if total > 0 else 0.0
    intervals = _bootstrap_intervals(y_true, y_score, bootstrap)
    if eff_tp + eff_fp:
        intervals["precision"] = wilson_interval(eff_tp, eff_tp + eff_fp)
    if eff_tp + eff_fn:
        intervals["recall"] = wilson_interval(eff_tp, eff_tp + eff_fn)

    tag_totals: dict[str, int] = {}
    tag_fps: dict[str, int] = {}
    for res in results:
        if res.ground_truth == GroundTruthState.SAFE and res.hard_negative_tag:
            tag = res.hard_negative_tag
            tag_totals[tag] = tag_totals.get(tag, 0) + 1
            if res.verdict in EFFECTIVE_POSITIVE_VERDICTS:
                tag_fps[tag] = tag_fps.get(tag, 0) + 1

    hard_negative_fpr = {
        tag: tag_fps.get(tag, 0) / count for tag, count in sorted(tag_totals.items())
    }
    for tag, count in tag_totals.items():
        intervals[f"hard_negative_fpr/{tag}"] = wilson_interval(tag_fps.get(tag, 0), count)

    stage_dist: dict[str, int] = {"HASH": 0, "CLASSIFIER": 0, "VLM": 0, "NONE": 0}
    for res in results:
        stage_dist[res.triggered_stage] = stage_dist.get(res.triggered_stage, 0) + 1

    latencies = [res.latency_ms for res in results]
    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0

    sensitive_count = sum(y_true)
    safe_count = total - sensitive_count

    return BenchmarkMetrics(
        total_samples=total,
        sensitive_samples=sensitive_count,
        safe_samples=safe_count,
        strict_taxonomy=StrictTaxonomyMetrics(
            binary_f1=strict_bin_f1,
            confusion_matrix=strict_cm,
            micro_f1=micro_f1,
            macro_f1=macro_f1,
            per_category_pr_auc=per_cat_pr_auc,
            provider_block_rate=blocked_count / total if total > 0 else 0.0,
            model_refusal_rate=refused_count / total if total > 0 else 0.0,
            error_rate=error_count / total if total > 0 else 0.0,
        ),
        effective_detection=EffectiveDetectionMetrics(
            f1=eff_f1,
            precision=eff_precision,
            recall=eff_recall,
            confusion_matrix=eff_cm,
            **_ranking_metrics(y_true, y_score),
        ),
        confidence_intervals=dict(sorted(intervals.items())),
        hard_negative_fpr_by_tag=hard_negative_fpr,
        stage_exit_distribution=stage_dist,
        human_exposure=compute_human_exposure(results, exposure_config),
        latency_p50_ms=p50,
        latency_p95_ms=p95,
    )
