"""AI advice with calibrated uncertainty, and the offline model benchmark.

A model names a label. The fixed target list turns the label into a decision. Conformal
prediction adds a set of plausible labels, and advice is uncertain when that set holds labels
with different decisions.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from zesb.metrics import wilson_interval
from zesb.review.items import STRICT, Item, LabelSet
from zesb.schemas import SafeError


class Advice(BaseModel):
    """Model output for one item, with its correctness against the target list."""

    model_config = STRICT

    item_id: str
    source: str
    label: str
    advised_label: str
    advised_flag: bool
    confidence: float = Field(ge=0.0, le=1.0)
    plausible: list[str] = Field(min_length=1)
    uncertain: bool
    label_correct: bool
    decision_correct: bool


class Rate(BaseModel):
    """Proportion with a 95% Wilson interval."""

    model_config = STRICT

    value: float
    low: float
    high: float

    @classmethod
    def of(cls, hits: Sequence[bool]) -> Rate:
        """Share of true entries."""
        low, high = wilson_interval(sum(hits), len(hits))
        return cls(value=sum(hits) / len(hits), low=low, high=high)


class ModelReport(BaseModel):
    """Benchmark of one model on one dataset."""

    model_config = STRICT

    model: str
    source: str
    items: int
    label_accuracy: Rate
    decision_accuracy: Rate
    calibration_error: float
    coverage: Rate
    mean_set_size: float
    uncertain_share: float
    uncertain_share_when_wrong: float | None


def plausible_sets(
    calibration: NDArray[Any], truth: NDArray[np.int64], new: NDArray[Any], coverage: float
) -> NDArray[np.bool_]:
    """Conformal prediction sets for ``new`` with marginal ``coverage`` under exchangeability.

    The set always holds the top label. This can only raise coverage and avoids empty sets.
    """
    from mapie.classification import SplitConformalClassifier
    from sklearn.base import BaseEstimator, ClassifierMixin

    class Precomputed(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
        """Adapter that hands stored probabilities to MAPIE."""

        classes_ = np.arange(calibration.shape[1])
        n_features_in_ = calibration.shape[1]

        def fit(self, _x: Any, _y: Any) -> Precomputed:
            return self

        def predict_proba(self, x: Any) -> Any:
            return np.asarray(x)

        def predict(self, x: Any) -> Any:
            return np.asarray(x).argmax(axis=1)

    conformal = SplitConformalClassifier(Precomputed(), confidence_level=coverage, prefit=True)
    conformal.conformalize(calibration.astype(np.float64), truth)
    _, sets = conformal.predict_set(new.astype(np.float64))
    result = np.asarray(sets[:, :, 0], dtype=bool)
    result[np.arange(len(new)), new.argmax(axis=1)] = True
    return result


def _study_mixture(
    label_right: NDArray[np.bool_], decision_right: NDArray[np.bool_], ai_accuracy: float
) -> NDArray[np.int64]:
    """Calibration rows, repeated so that wrong decisions are as frequent as in the study.

    Blocks show more AI errors than the model makes. Sets calibrated on the natural mixture
    would miss the truth more often than stated in these blocks. With an accurate model they
    would also shrink to the single advised label and carry no information.
    """
    right, wrong = np.flatnonzero(label_right), np.flatnonzero(~decision_right)
    if not len(right) or not len(wrong) or not 0.0 < ai_accuracy < 1.0:
        raise SafeError("The calibration photos need correct and wrong decisions")
    ratio = len(right) * (1.0 - ai_accuracy) / (ai_accuracy * len(wrong))
    return np.concatenate(
        [np.repeat(right, max(1, round(1 / ratio))), np.repeat(wrong, max(1, round(ratio)))]
    )


def build_advice(
    items: Sequence[Item],
    probabilities: NDArray[Any],
    labels: LabelSet,
    coverage: float = 0.90,
    ai_accuracy: float | None = None,
) -> list[Advice]:
    """Advice for the items in the split ``pool``, conformalised on the split ``calibration``.

    With ``ai_accuracy`` the coverage holds for blocks in which that share of the decisions is
    correct. Without it the coverage holds for photos drawn at random.
    """
    position = {label_id: i for i, label_id in enumerate(labels.ids)}
    split = np.array([item.split for item in items])
    truth = np.array([position[item.label] for item in items])
    target = labels.target_mask
    fit, use = np.flatnonzero(split == "calibration"), split == "pool"
    if ai_accuracy is not None:
        best = probabilities[fit].argmax(axis=1)
        fit = fit[
            _study_mixture(best == truth[fit], target[best] == target[truth[fit]], ai_accuracy)
        ]
    sets = plausible_sets(probabilities[fit], truth[fit], probabilities[use], coverage)

    advice = []
    pool = [item for item in items if item.split == "pool"]
    for item, row, members in zip(pool, probabilities[use], sets, strict=True):
        ranked = [int(i) for i in np.argsort(-row, kind="stable") if members[i]]
        top = ranked[0]
        advice.append(
            Advice(
                item_id=item.item_id,
                source=item.source,
                label=item.label,
                advised_label=labels.ids[top],
                advised_flag=bool(target[top]),
                confidence=float(row[top]),
                plausible=[labels.ids[i] for i in ranked],
                uncertain=len({bool(target[i]) for i in ranked}) > 1,
                label_correct=labels.ids[top] == item.label,
                decision_correct=bool(target[top] == target[position[item.label]]),
            )
        )
    return advice


def benchmark(model: str, advice: Sequence[Advice]) -> list[ModelReport]:
    """Accuracy, calibration and coverage of one model, reported per dataset."""
    from mapie.metrics.calibration import expected_calibration_error

    reports = []
    for source in sorted({a.source for a in advice}):
        rows = [a for a in advice if a.source == source]
        wrong = [a.uncertain for a in rows if not a.decision_correct]
        reports.append(
            ModelReport(
                model=model,
                source=source,
                items=len(rows),
                label_accuracy=Rate.of([a.label_correct for a in rows]),
                decision_accuracy=Rate.of([a.decision_correct for a in rows]),
                calibration_error=float(
                    expected_calibration_error(
                        np.array([a.label_correct for a in rows], dtype=int),
                        np.array([a.confidence for a in rows]),
                        num_bins=15,
                        split_strategy="uniform",
                    )
                ),
                coverage=Rate.of([a.label in a.plausible for a in rows]),
                mean_set_size=float(np.mean([len(a.plausible) for a in rows])),
                uncertain_share=float(np.mean([a.uncertain for a in rows])),
                uncertain_share_when_wrong=float(np.mean(wrong)) if wrong else None,
            )
        )
    return reports
